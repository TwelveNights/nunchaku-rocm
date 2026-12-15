"""
Run a Nunchaku SVDQuant transformer as ComfyUI's FLUX.1 / FLUX.2 diffusion model.

ComfyUI's ``comfy.ldm.flux.model.Flux._forward`` patchifies the latent, appends
reference latents (Kontext / FLUX.2 editing), builds the position ids, and then
calls ``forward_orig(img_tokens, img_ids, txt, txt_ids, timesteps, y, guidance)``
-- the same inputs a diffusers ``FluxTransformer2DModel`` /
``Flux2Transformer2DModel`` takes. :class:`NunchakuFluxAdapter` inherits
everything up to that point and only replaces ``forward_orig`` with a call into
the Nunchaku model, so latent packing, reference handling and RoPE positions are
exactly ComfyUI's.
"""

import logging

import torch
from comfy.ldm.flux.model import Flux, FluxParams
from torch import nn

from .lora import LoraMixin

logger = logging.getLogger(__name__)

_PARAM_FIELDS = set(FluxParams.__dataclass_fields__)


class NunchakuFluxAdapter(LoraMixin, Flux):
    """
    ComfyUI ``diffusion_model`` wrapping a Nunchaku FLUX.1 or FLUX.2 transformer.

    Parameters
    ----------
    transformer : NunchakuFluxTransformer2DModelV2 or NunchakuFlux2Transformer2DModel
        The quantized model (diffusers-style forward).
    unet_config : dict
        ComfyUI's unet config for the model (see ``nodes.comfy_unet_config``).
    dtype : torch.dtype
        Compute dtype of the transformer.
    """

    def __init__(self, transformer: nn.Module, unet_config: dict, dtype: torch.dtype):
        # Flux.__init__ would allocate the full-precision layers; only the attributes
        # that _forward / process_img read are needed
        nn.Module.__init__(self)
        self.params = FluxParams(**{k: v for k, v in unet_config.items() if k in _PARAM_FIELDS})
        self.patch_size = self.params.patch_size
        self.in_channels = self.params.in_channels * self.patch_size**2
        self.out_channels = self.params.out_channels * self.patch_size**2
        self.hidden_size = self.params.hidden_size
        self.num_heads = self.params.num_heads
        self.dtype = dtype
        self.is_flux2 = unet_config["image_model"] == "flux2"
        self.transformer = transformer
        self._warned = set()
        self._init_loras()

    def _warn_once(self, key: str, msg: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            logger.warning(msg)

    def forward_orig(
        self,
        img: torch.Tensor,
        img_ids: torch.Tensor,
        txt: torch.Tensor,
        txt_ids: torch.Tensor,
        timesteps: torch.Tensor,
        y: torch.Tensor,
        guidance: torch.Tensor = None,
        control=None,
        timestep_zero_index=None,
        transformer_options={},
        attn_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        patches = transformer_options.get("patches", {})
        if transformer_options.get("patches_replace", {}).get("dit"):
            raise ValueError("Replacing FLUX transformer blocks is unsupported on packed weights")
        if timestep_zero_index is None and patches:
            raise ValueError("FLUX attention patches require a Klein KV model and reference latents")
        self._sync_loras(transformer_options)

        kwargs = dict(
            hidden_states=img,
            encoder_hidden_states=txt,
            timestep=timesteps,
            # every batch entry shares the same positions
            img_ids=img_ids[0],
            txt_ids=txt_ids[0],
            guidance=guidance if self.params.guidance_embed else None,
            return_dict=False,
        )
        if timestep_zero_index is not None:
            if not self.is_flux2 or control or attn_mask is not None:
                raise ValueError("Zero-time FLUX references require FLUX.2 without control or attention masks")
            return self._reference_forward(kwargs, timestep_zero_index, patches)
        if attn_mask is not None:
            if not self.is_flux2:
                raise ValueError("FLUX.1 does not support joint attention masks")
            kwargs["joint_attention_kwargs"] = {"attention_mask": attn_mask}
        if control:
            if any(value is not None for value in control.get("middle", ())):
                raise ValueError("FLUX ControlNet expects double and single block residuals")
            kwargs["controlnet_block_samples"] = control.get("input")
            kwargs["controlnet_single_block_samples"] = control.get("output")
        if not self.is_flux2:
            if y is None:
                y = torch.zeros(img.shape[0], self.params.vec_in_dim, device=img.device, dtype=img.dtype)
            kwargs["pooled_projections"] = y[:, : self.params.vec_in_dim]
        return self._run_transformer(**kwargs)[0]

    def _reference_forward(self, kwargs, indices, patches):
        """Keep the cache on ComfyUI's FluxKVCache patch so cleanup ends its lifetime."""
        owner = None
        if patches:
            hooks = patches.get("attn1_patch", ())
            if (
                set(patches) - {"attn1_patch", "post_input"}
                or len(hooks) != 1
                or type(hooks[0]).__name__ != "KV_Attn_Input"
                or len(patches.get("post_input", ())) > 1
            ):
                raise ValueError("Klein KV supports only the native FluxKVCache patch")
            owner = hooks[0]

        img, ids = kwargs["hidden_states"], kwargs["img_ids"]
        if len(indices) != 1 or indices[0][1] != img.shape[1] or not 0 < indices[0][0] < img.shape[1]:
            raise ValueError("Expected one trailing range of FLUX.2 reference tokens")
        start = indices[0][0]
        ref, ref_ids = img[:, start:], ids[start:]
        kwargs["timestep"] = kwargs["timestep"][: img.shape[0]]
        # Only the reference stream attends solely to itself. Changes to the target,
        # text or denoising step leave its K/V valid.
        key = (id(self.transformer), self._applied_loras, ref.device, ref.dtype, ref.shape)
        previous = owner.cache.get("quant_rocm") if owner is not None else None
        if (
            previous is not None
            and previous[0] == key
            and torch.equal(previous[1], ref)
            and torch.equal(previous[2], ref_ids)
        ):
            return self._run_transformer(
                **dict(kwargs, hidden_states=img[:, :start], img_ids=ids[:start]),
                kv_cache_mode="cached",
                kv_cache=previous[3],
            )[0]
        if owner is not None:
            owner.cache.pop("quant_rocm", None)
        kwargs.update(hidden_states=torch.cat((ref, img[:, :start]), 1), img_ids=torch.cat((ref_ids, ids[:start])))
        out, cache = self._run_transformer(**kwargs, kv_cache_mode="extract", num_ref_tokens=ref.shape[1])
        if owner is not None:
            owner.cache["quant_rocm"] = key, ref.clone(), ref_ids.clone(), cache
        return out
