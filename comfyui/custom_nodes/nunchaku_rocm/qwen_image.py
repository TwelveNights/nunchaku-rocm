"""
Run a Nunchaku SVDQuant Qwen-Image transformer as ComfyUI's Qwen-Image diffusion model.

:class:`NunchakuQwenImageAdapter` inherits ComfyUI's ``comfy.ldm.qwen_image.model.QwenImageTransformer2DModel``
for the parts around the transformer blocks -- latent patchifying, the text / image position ids and their RoPE
(``EmbedND``), unpatchifying -- and runs the embeddings, the 60 quantized blocks and the output layers of the
Nunchaku model (``NunchakuQwenImageTransformer2DModel``, whose attention runs on the Triton flash-attention kernel).
The rotary embedding ComfyUI builds is converted to the complex ``(cos + i sin)`` form the Nunchaku blocks take, so
positions are exactly ComfyUI's.

Per-block CPU offload (for 16 GB cards): all blocks but the first ``num_blocks_on_gpu`` stay in (pinned) CPU memory
and are streamed through two GPU buffer blocks on a side stream while the previous block computes. The offloaded
blocks are kept out of the module tree, so ComfyUI's model management only sees -- and moves, and counts -- the
resident part (embeddings, output layers, resident blocks and the two buffers).
"""

import copy
import logging

import torch
from comfy.ldm.flux.layers import EmbedND
from comfy.ldm.qwen_image.model import QwenImageTransformer2DModel
from comfy.model_management import throw_exception_if_processing_interrupted
from torch import nn

from .lora import LoraMixin
from .offload import pin

logger = logging.getLogger(__name__)


def _copy_block(src: nn.Module, dst: nn.Module) -> None:
    """Copy an offloaded block into a GPU buffer block. LoRAs make a block's low-rank tensors larger, so a buffer
    tensor is reallocated when its shape differs; LoRA hooks (layers without a low-rank branch) are carried over."""

    def tensors(block):
        yield from block.parameters()
        # Hook tensors are attached separately. Saved SVD branches stay on the CPU.
        for name, value in block.named_buffers():
            if not name.rsplit(".", 1)[-1].startswith("_lora_"):
                yield value

    with torch.no_grad():
        for s, d in zip(tensors(src), tensors(dst), strict=True):
            if d.shape != s.shape:
                d.data = torch.empty(s.shape, dtype=s.dtype, device=d.device)
            d.copy_(s, non_blocking=True)
    for sm, dm in zip(src.modules(), dst.modules()):
        hook = getattr(sm, "_lora_hook", None)
        if hook is not None or hasattr(dm, "_lora_hook"):
            from nunchaku.lora.runtime import attach_lora, detach_lora

            detach_lora(dm)
            if hook is not None:
                attach_lora(dm, hook.pairs(sm))


class NunchakuQwenImageAdapter(LoraMixin, QwenImageTransformer2DModel):
    """
    ComfyUI ``diffusion_model`` wrapping a Nunchaku Qwen-Image transformer.

    Parameters
    ----------
    transformer : NunchakuQwenImageTransformer2DModel
        The quantized model, loaded without offload.
    config : dict
        Its diffusers config (from the checkpoint metadata).
    dtype : torch.dtype
        Compute dtype of the transformer.
    offload : bool
        Stream the transformer blocks from CPU memory (see the module docstring).
    num_blocks_on_gpu : int
        With ``offload``, how many leading blocks stay resident on the GPU.
    use_pin_memory : bool
        With ``offload``, pin the offloaded blocks' CPU memory (faster, asynchronous uploads).
    """

    def __init__(
        self,
        transformer: nn.Module,
        config: dict,
        dtype: torch.dtype,
        offload: bool = False,
        num_blocks_on_gpu: int = 1,
        use_pin_memory: bool = True,
    ):
        # QwenImageTransformer2DModel.__init__ would allocate the full-precision model
        nn.Module.__init__(self)
        self.dtype = dtype
        self.patch_size = config.get("patch_size", 2)
        self.in_channels = config.get("in_channels", 64)
        self.out_channels = config.get("out_channels") or 16
        self.inner_dim = config["num_attention_heads"] * config["attention_head_dim"]
        self.default_ref_method = "index_timestep_zero" if config.get("zero_cond_t") else "index"
        self.pe_embedder = EmbedND(
            dim=config["attention_head_dim"], theta=10000, axes_dim=list(config.get("axes_dims_rope", (16, 56, 56)))
        )
        self.transformer = transformer
        self._warned = set()
        self._init_loras()
        self.use_pin_memory = use_pin_memory

        blocks = list(transformer.transformer_blocks)
        self.offload = offload and num_blocks_on_gpu < len(blocks)
        if not self.offload:
            return
        num_blocks_on_gpu = max(1, num_blocks_on_gpu)
        # resident blocks stay registered (under transformer.transformer_blocks); the rest live in a plain list,
        # invisible to nn.Module.to() and to ComfyUI's model patcher
        transformer.transformer_blocks = nn.ModuleList(blocks[:num_blocks_on_gpu])
        self.offload_buffers = nn.ModuleList([copy.deepcopy(blocks[0]) for _ in range(2)])
        offloaded = blocks[num_blocks_on_gpu:]
        if use_pin_memory:
            pin(offloaded)
        self.__dict__["_offloaded_blocks"] = offloaded
        self.__dict__["_memory_stream"] = None

    def _warn_once(self, key: str, msg: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            logger.warning(msg)

    def _apply_loras(self, requested: tuple) -> None:
        # nunchaku.lora.runtime works on the module tree; register the offloaded blocks while it attaches
        resident = self.transformer.transformer_blocks
        if self.offload:
            self.transformer.transformer_blocks = nn.ModuleList(self._blocks())
        try:
            super()._apply_loras(requested)
        finally:
            self.transformer.transformer_blocks = resident
        if self.offload and self.use_pin_memory:
            pin(self.__dict__["_offloaded_blocks"])

    def _blocks(self):
        resident = list(self.transformer.transformer_blocks)
        return resident + (self.__dict__["_offloaded_blocks"] if self.offload else [])

    def _run_blocks(
        self, hidden_states, encoder_hidden_states, temb, image_rotary_emb, split, mask, control, options, x
    ):
        residuals = (control or {}).get("input") or ()
        patches = options.get("patches", {})
        replacements = options.get("patches_replace", {}).get("dit", {})
        block_kwargs = {}
        if split is not None:
            block_kwargs["timestep_zero_index"] = split
        if mask is not None:
            block_kwargs["joint_attention_kwargs"] = {"attention_mask": mask}

        blocks = self._blocks()
        num_resident = len(self.transformer.transformer_blocks)
        options.update(total_blocks=len(blocks), block_type="double")
        if self.offload:
            compute = torch.cuda.current_stream(hidden_states.device)
            memory = self.__dict__["_memory_stream"]
            if memory is None or memory.device != hidden_states.device:
                memory = torch.cuda.Stream(device=hidden_states.device)
                self.__dict__["_memory_stream"] = memory
            # the previous call's last blocks may still be computing from the buffers
            memory.wait_stream(compute)
            ready = [None, None]  # buffer i holds its block once this event (memory stream) has fired
            free = [None, None]  # buffer i may be overwritten once this event (compute stream) has fired

            def prefetch(j: int) -> None:
                slot = j % 2
                with torch.cuda.stream(memory):
                    if free[slot] is not None:
                        memory.wait_event(free[slot])
                    _copy_block(blocks[j], self.offload_buffers[slot])
                    ready[slot] = torch.cuda.Event()
                    ready[slot].record(memory)

            if num_resident < len(blocks):
                prefetch(num_resident)

        for i, block in enumerate(blocks):
            throw_exception_if_processing_interrupted()
            options["block_index"] = i
            if i >= num_resident:
                if i + 1 < len(blocks):
                    prefetch(i + 1)
                compute.wait_event(ready[i % 2])
                block = self.offload_buffers[i % 2]

            def run(args, block=block):
                txt, img = block(
                    hidden_states=args["img"],
                    encoder_hidden_states=args["txt"],
                    encoder_hidden_states_mask=None,
                    temb=args["vec"],
                    image_rotary_emb=args["pe"],
                    **block_kwargs,
                )
                return {"img": img, "txt": txt}

            args = dict(
                img=hidden_states, txt=encoder_hidden_states, vec=temb, pe=image_rotary_emb, transformer_options=options
            )
            replace = replacements.get(("double_block", i))
            out = run(args) if replace is None else replace(args, {"original_block": run})
            for patch in patches.get("double_block", ()):
                out = patch(dict(**out, x=x, block_index=i, transformer_options=options))
            hidden_states, encoder_hidden_states = out["img"], out["txt"]
            if i < len(residuals) and residuals[i] is not None:
                add = residuals[i]
                hidden_states[:, : add.shape[1]] += add
            if i >= num_resident:
                free[i % 2] = torch.cuda.Event()
                free[i % 2].record(compute)
        return hidden_states

    def _forward(
        self,
        x,
        timesteps,
        context,
        attention_mask=None,
        ref_latents=None,
        additional_t_cond=None,
        transformer_options={},
        control=None,
        **kwargs,
    ):
        ref_method = kwargs.get("ref_latents_method", self.default_ref_method)
        if additional_t_cond is not None:
            raise NotImplementedError("additional timestep conditioning is not supported by this Nunchaku model")
        options = transformer_options.copy()
        patches = options.get("patches", {})
        unsupported = set(patches) - {"post_input", "double_block"}
        if unsupported:
            raise ValueError(f"Unsupported Qwen attention patches: {sorted(unsupported)}")

        self._sync_loras(transformer_options)

        hidden_states, img_ids, orig_shape = self.process_img(x)
        num_embeds = hidden_states.shape[1]
        split = None
        if ref_latents:
            options["reference_image_num_tokens"] = []
            if ref_method == "index_timestep_zero":
                split = num_embeds
                timesteps = torch.cat((timesteps, torch.zeros_like(timesteps)))
            # Qwen-Image-Edit: reference images join the image tokens, placed as in ComfyUI's _forward
            h = w = index = 0
            for ref in ref_latents:
                h_offset = w_offset = 0
                if ref_method in ("index", "index_timestep_zero"):
                    index += 1
                elif ref_method == "negative_index":
                    index -= 1
                else:
                    index = 1
                    if ref.shape[-2] + h > ref.shape[-1] + w:
                        w_offset = w
                    else:
                        h_offset = h
                    h = max(h, ref.shape[-2] + h_offset)
                    w = max(w, ref.shape[-1] + w_offset)
                ref_tokens, ref_ids, _ = self.process_img(ref, index=index, h_offset=h_offset, w_offset=w_offset)
                options["reference_image_num_tokens"].append(ref_tokens.shape[1])
                hidden_states = torch.cat([hidden_states, ref_tokens], dim=1)
                img_ids = torch.cat([img_ids, ref_ids], dim=1)
        txt_start = round(
            max(
                ((x.shape[-1] + (self.patch_size // 2)) // self.patch_size) // 2,
                ((x.shape[-2] + (self.patch_size // 2)) // self.patch_size) // 2,
            )
        )
        txt_len = context.shape[1]
        txt_ids = torch.arange(txt_start, txt_start + txt_len, device=x.device).reshape(1, -1, 1).repeat(1, 1, 3)
        t = self.transformer
        hidden_states = t.img_in(hidden_states)
        encoder_hidden_states = t.txt_in(t.txt_norm(context))
        temb = t.time_text_embed(timesteps.to(hidden_states.dtype), hidden_states)
        for patch in patches.get("post_input", ()):
            out = patch(
                dict(
                    img=hidden_states,
                    txt=encoder_hidden_states,
                    img_ids=img_ids,
                    txt_ids=txt_ids.expand(x.shape[0], -1, -1),
                    transformer_options=options,
                )
            )
            hidden_states, encoder_hidden_states = out["img"], out["txt"]
            img_ids, txt_ids = out["img_ids"], out["txt_ids"]
        # Shared geometry across the batch. Retain fp32 phase precision through the complex conversion.
        pe = self.pe_embedder(torch.cat((txt_ids[:1], img_ids[:1]), dim=1))[0, 0]
        freqs = torch.complex(pe[..., 0, 0], pe[..., 1, 0])
        txt_len = encoder_hidden_states.shape[1]
        image_rotary_emb = (freqs[txt_len:], freqs[:txt_len])
        mask = None
        if attention_mask is not None:
            if attention_mask.ndim != 2 or attention_mask.shape[-1] != txt_len:
                raise ValueError("Qwen text mask must have shape [batch, text tokens]")
            mask = attention_mask.to(device=x.device)
            if not torch.is_floating_point(mask):
                mask = torch.zeros_like(mask, dtype=x.dtype).masked_fill_(mask == 0, torch.finfo(x.dtype).min)
            mask = torch.nn.functional.pad(mask.to(x.dtype), (0, hidden_states.shape[1]))[:, None, None, :]

        try:
            hidden_states = self._run_blocks(
                hidden_states, encoder_hidden_states, temb, image_rotary_emb, split, mask, control, options, x
            )
        except BaseException:
            if self.offload and self._memory_stream is not None:
                self._memory_stream.synchronize()
            raise
        if split is not None:
            temb = temb.chunk(2)[0]
        hidden_states = t.proj_out(t.norm_out(hidden_states, temb))
        hidden_states = hidden_states[:, :num_embeds].view(
            orig_shape[0], orig_shape[-3], orig_shape[-2] // 2, orig_shape[-1] // 2, orig_shape[1], 2, 2
        )
        hidden_states = hidden_states.permute(0, 4, 1, 2, 5, 3, 6)
        return hidden_states.reshape(orig_shape)[:, :, :, : x.shape[-2], : x.shape[-1]]
