"""
Triton implementations of Nunchaku's kernels.

This backend is a portable alternative to the hand-written CUDA kernels in
``src/kernels``. It runs on both NVIDIA and AMD (CDNA/RDNA) GPUs, whereas the
CUDA backend depends on NVIDIA-only ``mma``/``cp.async`` PTX.

The CUDA backend remains the default. Select this one with::

    NUNCHAKU_BACKEND=triton

or programmatically via :func:`nunchaku.ops.backend.set_backend`.
"""

from importlib import import_module

# Packing, inspection and the CLI are CPU-safe. Importing an autotuned kernel
# at package initialization would access the active Triton driver.
_MODULES = {
    "gelu_fast": "activation",
    "gelu_new": "activation",
    "silu": "activation",
    "silu_and_mul": "activation",
    "attention_fp16": "attention",
    "awq_dequantize": "awq",
    "awq_gemm_w4a16": "awq",
    "awq_gemv_w4a16": "awq",
    "gemm_batched_fp16": "gemm_fp16",
    "gemm_fp16": "gemm_fp16",
    "gemm_w4a4": "gemm_w4a4",
    "quantize_w4a4_act": "gemm_w4a4",
    "quantize_w4a4_act_fuse_lora": "gemm_w4a4",
    "quantize_w4a4_wgt": "gemm_w4a4",
    "gemm_w8a8": "gemm_w8a8",
    "quantize_w8a8_act": "gemm_w8a8",
    "layernorm_general": "layernorm",
    "rms_norm": "layernorm",
    "rms_norm_general": "layernorm",
    "add": "misc",
    "argmax_sample": "misc",
    "cast": "misc",
    "embedding": "misc",
    "mul_add": "misc",
    "mul_add_batch": "misc",
    "quant_static": "misc",
    "quant_static_fuse_gelu": "misc",
    "split_mod": "misc",
    "splitqkv": "misc",
    "topk": "misc",
}
__all__ = list(_MODULES)


def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(name)
    module = import_module("." + _MODULES[name], __name__)
    for key, source in _MODULES.items():
        if source == _MODULES[name]:
            globals()[key] = getattr(module, key)
    return globals()[name]
