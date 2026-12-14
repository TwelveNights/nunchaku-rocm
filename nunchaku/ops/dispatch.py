"""
Backend-dispatching wrappers for the low-level ops.

Each function here forwards to either the compiled CUDA extension or the
Triton backend, chosen by :func:`nunchaku.ops.backend.get_backend`. Call sites
should import from this module rather than reaching into ``nunchaku._C``
directly, so that they keep working on hardware where the extension does not
exist.
"""

import os
from contextvars import ContextVar

import torch
import torch.nn.functional as F

from .backend import get_backend, load_cuda_ops

__all__ = ["gemm_awq", "gemv_awq", "attention_fp16", "scaled_dot_product_attention"]


def gemv_awq(
    in_feats: torch.Tensor,
    kernel: torch.Tensor,
    scaling_factors: torch.Tensor,
    zeros: torch.Tensor,
    m: int,
    n: int,
    k: int,
    group_size: int,
) -> torch.Tensor:
    """AWQ W4A16 GEMV. See :func:`nunchaku.ops.gemv.awq_gemv_w4a16_cuda`."""
    if get_backend() == "triton":
        from .triton.awq import awq_gemv_w4a16

        return awq_gemv_w4a16(in_feats, kernel, scaling_factors, zeros, m, n, k, group_size)
    return load_cuda_ops().gemv_awq(in_feats, kernel, scaling_factors, zeros, m, n, k, group_size)


def gemm_awq(
    in_feats: torch.Tensor,
    kernel: torch.Tensor,
    scaling_factors: torch.Tensor,
    zeros: torch.Tensor,
) -> torch.Tensor:
    """AWQ W4A16 GEMM."""
    if get_backend() == "triton":
        from .triton.awq import awq_gemm_w4a16

        return awq_gemm_w4a16(in_feats, kernel, scaling_factors, zeros)
    return load_cuda_ops().gemm_awq(in_feats, kernel, scaling_factors, zeros)


def attention_fp16(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    scale: float,
) -> None:
    """FP16 attention with an fp16 accumulator."""
    if get_backend() == "triton":
        from .triton.attention import attention_fp16 as _attn

        _attn(q, k, v, o, scale)
        return
    load_cuda_ops().attention_fp16(q, k, v, o, scale)


_attention = ContextVar("nunchaku_attention", default=None)


def attention_status():
    """Last completed call in this execution context, including the fallback reason."""
    return _attention.get()


def _sage_supported(query, key, value):
    return (
        torch.version.hip is not None
        and query.shape == key.shape == value.shape
        and query.shape[-1] == 128
        and torch.cuda.get_device_properties(query.device).gcnArchName.split(":")[0] in ("gfx1100", "gfx1101", "gfx942")
    )


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Drop-in for ``F.scaled_dot_product_attention`` on ``(B, H, T, D)`` inputs (no dropout, not causal).

    On the Triton backend, unmasked fp16/bf16 attention runs on the Triton flash-attention kernel:
    torch's SDPA on ROCm can fall back to a slow math path (~8x slower and run-to-run erratic on
    Windows ROCm / RDNA3). Anything the kernel doesn't cover (a mask, fp32, a non-power-of-two head
    dim, a non-contiguous head dim) falls back to torch.
    """
    policy = os.getenv("NUNCHAKU_ATTENTION", "auto").lower()
    if policy not in ("auto", "sdpa", "triton", "sage"):
        raise ValueError("NUNCHAKU_ATTENTION must be auto, sdpa, triton or sage")
    head_dim = query.shape[-1]
    if (
        policy == "sdpa"
        or get_backend() != "triton"
        or not query.is_cuda
        or attn_mask is not None
        or query.dtype not in (torch.float16, torch.bfloat16)
        or not (key.dtype == value.dtype == query.dtype)
        or head_dim < 16
        or head_dim > 256
        or head_dim & (head_dim - 1)
        or any(t.stride(-1) != 1 for t in (query, key, value))
    ):
        result = F.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)
        reason = "requested" if policy == "sdpa" else ("mask" if attn_mask is not None else "device, dtype or shape")
        _attention.set(("sdpa", reason))
        return result

    reason = "default" if policy == "auto" else "requested"
    if policy == "sage":
        reason = "SageAttention needs tested ROCm hardware and equal HND shapes with head dimension 128"
        if _sage_supported(query, key, value):
            try:
                from sageattention import sageattn
            except (ImportError, OSError):
                reason = "SageAttention-rocm is unavailable"
            else:
                result = sageattn(query, key, value, tensor_layout="HND", is_causal=False)
                _attention.set(("sage", "opt-in INT8 attention"))
                return result

    from .triton.attention import attention_fp16 as _attn

    batch_size, heads, tokens, _ = query.shape
    out = torch.empty(batch_size, tokens, heads * head_dim, dtype=query.dtype, device=query.device)
    _attn(query, key, value, out, head_dim**-0.5)
    _attention.set(("triton", reason))
    return out.view(batch_size, tokens, heads, head_dim).transpose(1, 2)
