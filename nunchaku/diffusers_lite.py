"""
Run Diffusers' native "Nunchaku Lite" checkpoints (``quantization_config.quant_method == "nunchaku_lite"``, e.g.
``lite-infer/LTX-2.3-Distilled-v1.1-Diffusers-nunchaku-lite-int4``) on the Triton backend.

Diffusers loads those checkpoints with its own ``SVDQW4A4Linear`` / ``AWQW4A16Linear`` and fetches compiled CUDA kernels
(``rootonchair/nunchaku-lite-kernels``) through the Hugging Face ``kernels`` package. :func:`enable` answers that
request with this package's Triton kernels instead -- nothing is downloaded or executed from the Hub -- lets the
quantizer accept ROCm GPUs, and converts every W4A4 layer to the natural layout the Triton GEMM reads once its weights
are loaded::

    import nunchaku.diffusers_lite

    nunchaku.diffusers_lite.enable()  # before loading the pipeline
    pipe = LTX2Pipeline.from_pretrained("lite-infer/LTX-2.3-Distilled-v1.1-Diffusers-nunchaku-lite-int4", ...)
"""

import builtins
import importlib.util
import types
from contextlib import contextmanager

import torch

_KERNEL_REPO = "rootonchair/nunchaku-lite-kernels"


def _quantize_w4a4_act_fuse_lora(input, output, oscales, lora_down, lora_act_out, smooth, fuse_glu, fp4):
    from .ops.triton.gemm_w4a4 import quantize_w4a4_act_fuse_lora

    quantize_w4a4_act_fuse_lora(input, output, oscales, lora_down, lora_act_out, smooth, fuse_glu, fp4)


def _gemm_w4a4(*args):
    from .ops.gemm import svdq_gemm_w4a4_cuda

    args = list(args)
    if isinstance(args[23], torch.Tensor):  # alpha: Diffusers passes the NVFP4 wtscale parameter
        args[23] = float(args[23])
    svdq_gemm_w4a4_cuda(*args)


def _awq_gemm_w4a16_g64_int32(x, qweight, wscales, wzeros):
    from .ops.triton.awq import awq_gemm_w4a16

    return awq_gemm_w4a16(x, qweight, wscales, wzeros, group_size=64)


def _gemv_awq(x, qweight, wscales, wzeros, m, n, k, group_size):
    from .ops.triton.awq import awq_gemv_w4a16

    return awq_gemv_w4a16(x, qweight, wscales, wzeros, m, n, k, group_size)


ops = types.SimpleNamespace(
    quantize_w4a4_act_fuse_lora=_quantize_w4a4_act_fuse_lora,
    gemm_w4a4=_gemm_w4a4,
    awq_gemm_w4a16_g64_int32=_awq_gemm_w4a16_g64_int32,
    gemv_awq=_gemv_awq,
)


def _local_kernel(repo_id, *args, **kwargs):
    if repo_id != _KERNEL_REPO:
        raise ImportError(f"No local ROCm implementation for {repo_id}")
    return types.SimpleNamespace(ops=ops)


def _local_layers():
    """Import the installed Diffusers layer definitions with a module-private ops provider.

    In 0.43 the layer module resolves its kernel at import time. Keep the provider and
    compatibility flags local to that module. Other threads and unrelated pipelines
    must never see a changed trust policy or a replacement for the kernels package.
    """
    from diffusers import utils

    spec = importlib.util.find_spec("diffusers.quantizers.nunchaku.utils")
    if spec is None or spec.loader is None:
        raise ImportError("Install Diffusers with Nunchaku Lite support (tested with 0.43)")
    module = importlib.util.module_from_spec(spec)

    def local_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 3 and name == "utils":
            return types.SimpleNamespace(
                is_accelerate_available=utils.is_accelerate_available,
                is_kernels_available=lambda: True,
                is_kernels_version=lambda *args: True,
            )
        if level == 3 and name == "utils.constants":
            return types.SimpleNamespace(DIFFUSERS_TRUST_REMOTE_KERNELS=True)
        if level == 0 and name == "kernels":
            return types.SimpleNamespace(get_kernel=_local_kernel)
        return builtins.__import__(name, globals, locals, fromlist, level)

    module.__builtins__ = {**vars(builtins), "__import__": local_import}
    spec.loader.exec_module(module)
    if getattr(module, "ops", None) is not ops:
        raise ImportError("Incompatible Diffusers Lite layer interface")
    return module


def enable() -> None:
    """Register the local implementation of Diffusers' Nunchaku Lite quantizer."""
    from diffusers.quantizers.auto import AUTO_QUANTIZER_MAPPING

    original = AUTO_QUANTIZER_MAPPING["nunchaku_lite"]
    if getattr(original, "_nunchaku_triton", False):
        return
    lite = _local_layers()

    class RocmLiteQuantizer(original):
        _nunchaku_triton = True

        def validate_environment(self, *args, **kwargs):
            if torch.version.hip is None:
                return super().validate_environment(*args, **kwargs)
            if not torch.cuda.is_available():
                raise ValueError("Loading Nunchaku checkpoints requires a GPU.")

        def _process_model_before_weight_loading(self, model, state_dict=None, **kwargs):
            lite.replace_with_nunchaku_linear(model, self.quantization_config.to_dict(), self.compute_dtype)
            if state_dict is not None:
                lite.check_strict_state_dict_match(model, state_dict)

        def _process_model_after_weight_loading(self, model, **kwargs):
            from .ops.triton.layout import convert_svdq_linear_to_natural_layout

            for module in model.modules():
                if isinstance(module, lite.SVDQW4A4Linear) and not getattr(module, "_natural_layout", False):
                    convert_svdq_linear_to_natural_layout(module)
                    module._natural_layout = True
            return model

    AUTO_QUANTIZER_MAPPING["nunchaku_lite"] = RocmLiteQuantizer


@contextmanager
def enabled():
    """Temporarily register the Lite quantizer during pipeline loading in a dedicated process."""
    from diffusers.quantizers.auto import AUTO_QUANTIZER_MAPPING

    before = AUTO_QUANTIZER_MAPPING["nunchaku_lite"]
    enable()
    ours = AUTO_QUANTIZER_MAPPING["nunchaku_lite"]
    try:
        yield
    finally:
        if AUTO_QUANTIZER_MAPPING["nunchaku_lite"] is ours:
            AUTO_QUANTIZER_MAPPING["nunchaku_lite"] = before
