"""Portable signed symmetric INT4, low nibble first, no zero point.

The stored matrix represents W = dequant(q, scales) / smooth + up @ down.T.
W4A16 is a decompression reference. W4A4 uses the existing SVDQ kernels.
"""

import torch
from torch import nn
from torch.nn import functional as F

FORMAT = "quant_rocm_int4_v1"


def pack(values):
    if values.shape[-1] % 2 or values.dtype != torch.int8:
        raise ValueError("Expected pairs of int8 codes")
    if values.amin() < -8 or values.amax() > 7:
        raise ValueError("Signed INT4 codes must be in [-8, 7]")
    return (values[..., ::2] & 15) | (values[..., 1::2] << 4)


def unpack(data):
    if data.dtype != torch.int8:
        raise ValueError("Expected signed byte storage")
    return torch.stack(((data << 4) >> 4, data >> 4), -1).flatten(-2)


@torch.no_grad()
def quantize(weight, rms, group=64, rank=0, seed=0, rows=256):
    """Smooth by observed channel RMS. Select clipping independently per group by weighted SSE."""
    n, k = weight.shape
    if group < 2 or group % 2 or k % group or rms.shape != (k,) or not 0 <= rank < min(k, n) or rows < 1:
        raise ValueError(f"Incompatible shape {weight.shape}, group {group}, rank {rank}, stats {rms.shape}")
    if weight.dtype not in (torch.bfloat16, torch.float16) or not torch.isfinite(weight).all():
        raise ValueError("Expected finite BF16/FP16 weights")
    rms = rms.to(weight.device, torch.float32)
    if not torch.isfinite(rms).all() or rms.min() < 0 or rms.max() <= 0:
        raise ValueError("Invalid activation calibration")
    # One random range-finder pass, using a local generator (no global RNG mutation).
    dtype = weight.dtype
    down = weight.new_empty((k, rank))
    up = weight.new_empty((n, rank))
    if rank:
        generator = torch.Generator(device=weight.device).manual_seed(seed)
        omega = torch.randn((k, rank), device=weight.device, generator=generator)
        basis = torch.linalg.qr((weight.float() @ (rms[:, None] * omega)), mode="reduced").Q
        down = (weight.float().T @ basis).to(dtype)
        up = basis.to(dtype)
    smooth = (rms / rms.mean()).clamp(0.0625, 16).sqrt().to(dtype)
    importance = (rms / smooth).square().view(1, -1, group)
    codes, scales = [], []
    error = rms.new_zeros(())
    power = rms.new_zeros(())
    for start in range(0, n, rows):
        block = weight[start : start + rows].float()
        power += (block * rms).square().sum()
        if rank:
            block -= up[start : start + rows].float() @ down.float().T
        x = (block * smooth).reshape(len(block), -1, group)
        peak = x.abs().amax(-1, keepdim=True).clamp_min(1e-6)
        best = torch.full_like(peak, float("inf"))
        scale = torch.ones_like(peak)
        for clip in (1.0, 0.95, 0.9, 0.85, 0.8):
            step = (peak * (clip / 7)).to(dtype).float()
            delta = ((x / step).round().clamp(-8, 7) * step - x).square()
            loss = (delta * importance).sum(-1, keepdim=True)
            scale = torch.where(loss < best, step, scale)
            best = torch.minimum(loss, best)
        error += best.sum()
        codes.append((x / scale).round().clamp(-8, 7).to(torch.int8).flatten(1))
        scales.append(scale.squeeze(-1).to(dtype))
    relative = (error / power.clamp_min(1e-30)).sqrt()
    if not torch.isfinite(relative):
        raise ValueError("Nonfinite calibration error")
    return (
        dict(
            qweight=pack(torch.cat(codes)),
            wscales=torch.cat(scales).T.contiguous(),
            smooth_factor=smooth,
            proj_down=down,
            # QR returns a column-major basis. W4A4 reads adjacent rank entries per output row.
            proj_up=up.contiguous(),
        ),
        relative.item(),
    )


class PackedLinear(nn.Module):
    comfy_force_forward = True

    def __init__(self, tensors, group, mode, bias=None):
        super().__init__()
        n, half = tensors["qweight"].shape
        k, rank = half * 2, tensors["proj_down"].shape[1]
        if not isinstance(group, int) or group < 2 or group % 2 or not k or not n or k % group:
            raise ValueError("Expected positive INT4 dimensions and an even group dividing K")
        expected = dict(
            qweight=(n, half), wscales=(k // group, n), smooth_factor=(k,), proj_down=(k, rank), proj_up=(n, rank)
        )
        if mode not in ("w4a4", "w4a16") or set(tensors) != set(expected):
            raise ValueError("Invalid INT4 mode, group or layer keys")
        for key, shape in expected.items():
            t = tensors[key]
            if tuple(t.shape) != shape or t.dtype != (torch.int8 if key == "qweight" else tensors["wscales"].dtype):
                raise ValueError(f"Invalid {key} layout")
        dtype = tensors["wscales"].dtype
        if dtype not in (torch.float16, torch.bfloat16) or (bias is not None and bias.shape != (n,)):
            raise ValueError("Invalid INT4 scale or bias")
        self.in_features, self.out_features = k, n
        self.group = group
        self.mode = mode
        if mode == "w4a4":
            if group != 64 or k % 128 or n % 128 or not rank or rank % 16:
                raise ValueError("W4A4 needs group 64, aligned 128x128 layers, and positive rank divisible by 16")
            from nunchaku.models.linear import SVDQW4A4Linear

            # Callers can also supply sliced views instead of a contiguous safetensors mapping.
            tensors = {key: value.contiguous() for key, value in tensors.items()}
            if bias is not None:
                bias = bias.contiguous()
            self.kernel = SVDQW4A4Linear(k, n, rank=rank, bias=bias is not None, torch_dtype=dtype, device="meta")
            self.kernel.load_state_dict(
                {
                    **tensors,
                    "smooth_factor_orig": tensors["smooth_factor"],
                    **({"bias": bias} if bias is not None else {}),
                },
                assign=True,
            )
        else:
            for name, value in {**tensors, "bias": bias}.items():
                self.register_parameter(name, None if value is None else nn.Parameter(value, requires_grad=False))

    @property
    def weight(self):
        return self.kernel.qweight if self.mode == "w4a4" else self.qweight

    def forward(self, x):
        if self.mode == "w4a4":
            if not x.is_cuda:
                raise RuntimeError("W4A4 requires a GPU. Select w4a16 for CPU verification.")
            return self.kernel(x.reshape(1, -1, self.in_features)).view(*x.shape[:-1], self.out_features)
        # For verification and unsupported hardware, widen only the current layer.
        weight = unpack(self.qweight).view(self.out_features, -1, self.group)
        weight = (weight.to(x.dtype) * self.wscales.T.unsqueeze(-1).to(x.dtype)).flatten(1)
        out = F.linear(
            x / self.smooth_factor.to(x.dtype), weight, self.bias.to(x.dtype) if self.bias is not None else None
        )
        if self.proj_down.numel():
            out = out + (x @ self.proj_down.to(x.dtype)) @ self.proj_up.T.to(x.dtype)
        return out
