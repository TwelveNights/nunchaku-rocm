"""
Run a Nunchaku SVDQuant SDXL UNet as ComfyUI's SDXL diffusion model.

ComfyUI's ``UNetModel`` and diffusers' ``UNet2DConditionModel`` take the same inputs -- the noisy latent, the
discrete timestep, the ``[CLIP-L | CLIP-G]`` text states -- except for the added conditioning: ComfyUI's
``model_base.SDXL`` already concatenates the pooled CLIP-G embedding with the Fourier features of the size / crop
conditioning into ``y`` (2816 channels), which is exactly the vector diffusers' ``get_aug_embed`` builds before
``add_embedding``. :class:`NunchakuSDXLAdapter` feeds ``y`` straight to ``add_embedding`` and otherwise runs the
Nunchaku UNet (``NunchakuSDXLUNet2DConditionModel``: 4-bit transformer blocks, Triton flash attention).
"""

import logging
import types

import torch
from comfy.ldm.modules.diffusionmodules.openaimodel import UNetModel
from torch import nn

from .lora import LoraMixin

logger = logging.getLogger(__name__)


def _aug_embed_from_y(self, emb, encoder_hidden_states, added_cond_kwargs):
    # replaces UNet2DConditionModel.get_aug_embed: ComfyUI's y is [pooled text embeds | time-id Fourier features]
    return self.add_embedding(added_cond_kwargs["comfy_y"].to(emb.dtype))


def control_kwargs(unet, control, dtype=None):
    if not control:
        return {}
    if any(x is not None for x in control.get("input", ())):
        raise ValueError("SDXL T2I-Adapter input residuals need a native ComfyUI UNet")
    skips = control.get("output") or []
    middle = control.get("middle") or []
    if not skips and not middle:
        return {}
    count = 1 + sum(len(block.resnets) + int(bool(block.downsamplers)) for block in unet.down_blocks)
    if len(skips) != count or len(middle) > 1:
        raise ValueError(f"SDXL ControlNet expects {count} skip residuals and at most one middle residual")

    # ComfyUI pops from the end during upsampling. Diffusers adds them to the skip list before popping.
    def residual(t):
        if t is None:
            return 0
        # Native ControlNet may emit FP16 or FP32. Mixed precision addition promotes
        # BF16 skip features to FP32, breaking the next Diffusers GroupNorm.
        return t.to(dtype=dtype) if dtype is not None else t

    return dict(
        down_block_additional_residuals=tuple(residual(t) for t in skips),
        mid_block_additional_residual=residual(middle[0]) if middle else 0,
    )


class NunchakuSDXLAdapter(LoraMixin, UNetModel):
    """
    ComfyUI ``diffusion_model`` wrapping a Nunchaku SDXL UNet.

    Parameters
    ----------
    unet : NunchakuSDXLUNet2DConditionModel
        The quantized model.
    dtype : torch.dtype
        Compute dtype of the UNet.
    """

    def __init__(self, unet: nn.Module, dtype: torch.dtype):
        # UNetModel.__init__ would allocate the full-precision model
        nn.Module.__init__(self)
        self.dtype = dtype
        unet.get_aug_embed = types.MethodType(_aug_embed_from_y, unet)
        self.unet = unet
        self._warned = set()
        self._init_loras()

    def _lora_model(self) -> nn.Module:
        return self.unet

    def _warn_once(self, key: str, msg: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            logger.warning(msg)

    def _forward(self, x, timesteps=None, context=None, y=None, control=None, transformer_options={}, **kwargs):
        if y is None:
            raise ValueError("Nunchaku SDXL: missing the SDXL added conditioning (y)")
        if transformer_options.get("patches") or transformer_options.get("patches_replace"):
            self._warn_once(
                "patches", "Nunchaku: UNet patches (e.g. from model-patching nodes) are ignored by this model"
            )
        self._sync_loras(transformer_options)
        return self.unet(
            x.to(self.dtype),
            timesteps,
            encoder_hidden_states=context.to(self.dtype),
            added_cond_kwargs={"comfy_y": y},
            return_dict=False,
            **control_kwargs(self.unet, control, self.dtype),
        )[0]
