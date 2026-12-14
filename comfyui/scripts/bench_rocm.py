"""Measure real ROCm kernels on the same natural-layout W4A4 tensors. Run in a private process."""

import argparse
import importlib.metadata
import json
import os
import statistics
import time
from unittest.mock import patch

import torch
from torch.nn import functional as F

from nunchaku.models.linear import SVDQW4A4Linear
from nunchaku.ops.dispatch import scaled_dot_product_attention
from nunchaku.ops.triton.native import w4a4
from nunchaku.quantization.int4 import unpack


def measure(name, fn, ref, count):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    first = time.perf_counter() - start
    err = (result.float() - ref).norm() / ref.norm()
    if not torch.isfinite(err) or err > 0.05:
        raise ArithmeticError(f"{name} relative L2 {err.item()}")
    runs = []
    for _ in range(count):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(5):
            fn()
        b.record()
        b.synchronize()
        runs.append(a.elapsed_time(b) / 5)
    print(
        json.dumps(
            dict(
                name=name,
                first_s=first,
                median_ms=statistics.median(runs),
                min_ms=min(runs),
                max_ms=max(runs),
                relative_l2=err.item(),
            )
        ),
        flush=True,
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shape", type=int, nargs=4, default=(4096, 3072, 3072, 32), metavar=("M", "N", "K", "R"))
    parser.add_argument("--runs", type=int, default=7)
    args = parser.parse_args()
    m, n, k, r = args.shape
    props = torch.cuda.get_device_properties(0)
    arch = props.gcnArchName.split(":")[0]
    print(arch, torch.__version__, torch.version.hip, args.shape, flush=True)
    g = torch.Generator(device="cuda").manual_seed(42)

    def rand(*shape):
        return torch.randn(*shape, generator=g, device="cuda", dtype=torch.bfloat16)

    x = rand(m, k)
    layer = SVDQW4A4Linear(k, n, rank=r, device="cuda", bias=True)
    layer.smooth_factor.copy_(rand(k).abs() + 0.5)
    layer.qweight.random_(-128, 128, generator=g)
    layer.wscales.copy_(rand(k // 64, n).abs() * 0.02)
    layer.proj_down.copy_(rand(k, r) * 0.05)
    layer.proj_up.copy_(rand(n, r) * 0.05)
    layer.bias.copy_(rand(n))
    a = (x.float() / layer.smooth_factor).view(m, -1, 64)
    scales = a.abs().amax(-1, keepdim=True).clamp_min(1e-9) / 7
    act = ((a / scales).round().clamp(-7, 7) * scales).flatten(1)
    weight = (unpack(layer.qweight).view(n, -1, 64).float() * layer.wscales.T.unsqueeze(-1)).flatten(1)
    ref = act @ weight.T + (x.float() @ layer.proj_down.float()) @ layer.proj_up.float().T + layer.bias
    for flag, name in [("0", "triton"), ("1", "gfx11")]:
        if flag == "1" and not arch.startswith("gfx11"):
            continue
        with patch.dict(os.environ, NUNCHAKU_NATIVE_GEMM=flag):
            measure(name, lambda: layer(x[None])[0], ref, args.runs)
            print(w4a4.status(), flush=True)
    try:
        import comfy_kitchen as ck

        hip = ck.list_backends().get("hip", {})
        print("kitchen", importlib.metadata.version("comfy-kitchen"), hip.get("unavailable_reason"), flush=True)
        if hip.get("available") and {"quantize_svdquant_w4a4", "scaled_mm_svdquant_w4a4"}.issubset(hip["capabilities"]):
            # Use the actual HIP entry points. The high-level API can fall back to eager.
            from comfy_kitchen.backends import hip as backend

            def kitchen():
                q, scales, low = backend.quantize_svdquant_w4a4(x, layer.smooth_factor, layer.proj_down)
                return backend.scaled_mm_svdquant_w4a4(
                    q, layer.qweight, scales, layer.wscales, low, layer.proj_up, layer.bias
                )[:m]

            measure("kitchen-hip", kitchen, ref, args.runs)
    except ImportError as e:
        print("Kitchen unavailable", e)
    for dt in (torch.bfloat16, torch.float16):
        wt = weight.to(dt)
        inputs = x.to(dt)
        measure(str(dt), lambda: F.linear(inputs, wt), x.float() @ weight.T, args.runs)
    q, key, v = [rand(1, 8, min(m, 4096), 128) for _ in range(3)]
    truth = F.scaled_dot_product_attention(q, key, v).float()
    measure("torch-sdpa", lambda: F.scaled_dot_product_attention(q, key, v), truth, args.runs)
    measure("triton-attention", lambda: scaled_dot_product_attention(q, key, v), truth, args.runs)


if __name__ == "__main__":
    main()
