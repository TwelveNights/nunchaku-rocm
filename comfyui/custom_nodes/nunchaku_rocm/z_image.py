"""
Run a Nunchaku SVDQuant Z-Image transformer as ComfyUI's Z-Image (Lumina 2 ``NextDiT``) diffusion model.

ComfyUI's ``NextDiT`` and diffusers' ``ZImageTransformer2DModel`` implement the same network: both pad the caption
and the image tokens to multiples of 32 with learned pad tokens, number caption positions from 1 and put the image
on the next temporal position, and run the context / noise refiners and the main layers over ``[caption, image]``
(diffusers orders the joint sequence ``[image, caption]``, which attention does not see). They differ in the call
convention: ComfyUI passes a latent batch, ``timesteps`` = sigma and expects ``-velocity``; diffusers takes lists
of per-image ``(C, F, H, W)`` latents and captions and ``t = 1 - sigma``. :class:`NunchakuZImageAdapter` converts
between the two and runs the Nunchaku model (``NunchakuZImageTransformer2DModel``: fused QKV + RMSNorm + RoPE and
fused SwiGLU GEMMs, Triton flash attention).
"""

from contextlib import contextmanager

import comfy.ldm.common_dit
import comfy.model_management as mm
import torch
from comfy.ldm.lumina.model import NextDiT
from torch import nn

from .lora import LoraMixin


@contextmanager
def _control_hooks(transformer, x, options):
    """Expose image slices to ComfyUI's ZImageControlPatch, in Diffusers sequence order."""
    patches = options.get("patches", {})
    if options.get("patches_replace", {}).get("dit") or set(patches) - {
        "noise_refiner",
        "double_block",
    }:
        raise ValueError(
            "Z-Image packed layers support native Fun ControlNet patches only"
        )
    if not patches:
        yield
        return
    controls = tuple(patches.get("noise_refiner", ()))
    if (
        not controls
        or tuple(patches.get("double_block", ())) != controls
        or any(type(p).__name__ != "ZImageControlPatch" for p in controls)
    ):
        raise ValueError("Use Apply Fun ControlNet with a Z-Image model patch")
    handles = []
    state = {}

    def hook(stage, index):
        def apply(layer, inputs, output):
            mm.throw_exception_if_processing_interrupted()
            if index == 0:
                if stage == "noise_refiner":
                    # Includes learned image padding. ZImage_Control does not consume caption features.
                    count = inputs[0].shape[1]
                    state["count"] = count
                    phase = inputs[2][:, :count]
                    c, s = phase.real, phase.imag
                    state["pe"] = (
                        torch.stack((c, -s, s, c), -1)
                        .unflatten(-1, (2, 2))
                        .unsqueeze(2)
                    )
                state["input"] = inputs[0][:, : state["count"]]
            count = state["count"]
            image = output[:, :count]
            for patch in controls:
                args = dict(
                    x=x,
                    img=image,
                    img_input=state["input"],
                    txt=output[:, count:],
                    pe=state["pe"],
                    vec=inputs[3],
                    block_index=index,
                    transformer_options={**options, "block_index": index},
                )
                if stage == "noise_refiner":
                    args["block_type"] = stage
                result = patch(args)
                if "img" in result:
                    image.copy_(result["img"])
            return output

        return apply

    try:
        for stage, layers in (
            ("noise_refiner", transformer.noise_refiner),
            ("double_block", transformer.layers),
        ):
            for index, layer in enumerate(layers):
                handles.append(layer.register_forward_hook(hook(stage, index)))
        yield
    finally:
        for handle in handles:
            handle.remove()
        for patch in controls:
            patch.temp_data = None
        state.clear()


class NunchakuZImageAdapter(LoraMixin, NextDiT):
    """
    ComfyUI ``diffusion_model`` wrapping a Nunchaku Z-Image transformer.

    Parameters
    ----------
    transformer : NunchakuZImageTransformer2DModel
        The quantized model.
    config : dict
        Its diffusers config (from the checkpoint metadata).
    dtype : torch.dtype
        Compute dtype of the transformer.
    """

    def __init__(self, transformer: nn.Module, config: dict, dtype: torch.dtype):
        # NextDiT.__init__ would allocate the full-precision model
        nn.Module.__init__(self)
        self.dtype = dtype
        self.patch_size = 2
        self.in_channels = config.get("in_channels", 16)
        self.out_channels = self.in_channels
        self.transformer = transformer
        self._init_loras()

    def _forward(
        self,
        x,
        timesteps,
        context,
        num_tokens,
        attention_mask=None,
        ref_latents=[],
        ref_contexts=[],
        siglip_feats=[],
        direct_context=None,
        ref_frames=[],
        transformer_options={},
        control=None,
        **kwargs,
    ):
        if (
            ref_latents
            or ref_contexts
            or siglip_feats
            or ref_frames
            or direct_context is not None
        ):
            raise NotImplementedError(
                "Z-Image omni / reference inputs are not supported by Nunchaku models"
            )
        if control:
            raise NotImplementedError(
                "Use Load Model Patch and Apply Fun ControlNet for Z-Image"
            )
        if x.ndim != 4:
            raise NotImplementedError(
                "Nunchaku Z-Image: only image latents (B, C, H, W) are supported"
            )
        self._sync_loras(transformer_options)

        h, w = x.shape[-2:]
        x = comfy.ldm.common_dit.pad_to_patch_size(
            x, (self.patch_size, self.patch_size)
        )
        # ComfyUI's NextDiT runs the full (possibly padded) context and ignores num_tokens / attention_mask; so do we
        with _control_hooks(self.transformer, x, transformer_options):
            out = self._run_transformer(
                [xi.unsqueeze(1) for xi in x.to(self.dtype)],
                1.0 - timesteps.float(),
                list(context.to(self.dtype).unbind(0)),
                return_dict=False,
            )[0]
        out = torch.stack([o.squeeze(1) for o in out])[..., :h, :w]
        return -out
