"""Lossless byte permutations for Comfy-Org/comfy-quants kitchen_tile_packed_w4a4.

See docs/formats/svdquant_w4a4_kitchen_tilepack.md in comfy-quants. The HIP
entry points consume natural layout. No sign conversion or requantization.
"""

import json

import torch

FORMAT = "svdquant_w4a4"
LAYOUT = "kitchen_tile_packed_w4a4"


def to_tiles(data):
    weight = data["qweight"]
    n, half = weight.shape
    if n % 128 or half % 32 or weight.dtype != torch.int8:
        raise ValueError("Kitchen tile-pack requires signed bytes in 128 x 64 logical tiles")
    blocks, groups = n // 128, half // 32
    packed = weight.reshape(blocks, 128, groups, 32).transpose(1, 2).reshape(blocks, groups, 32, 128)
    scales = data["wscales"].reshape(groups, blocks, 128).transpose(0, 1)
    up = data["proj_up"].reshape(blocks, 128, -1).transpose(1, 2)
    return {
        "weight": packed.contiguous(),
        "weight_scale": scales.contiguous(),
        "smooth_factor": data["smooth_factor"],
        "proj_down": data["proj_down"],
        "proj_up": up.contiguous(),
    }


def from_tiles(data):
    weight = data["weight"]
    if weight.dtype != torch.int8 or weight.ndim != 4 or weight.shape[2:] != (32, 128):
        raise ValueError("Expected signed Kitchen W4A4 weight tiles")
    blocks, groups = weight.shape[:2]
    scales, up = data["weight_scale"], data["proj_up"]
    if (
        scales.shape != (blocks, groups, 128)
        or up.ndim != 3
        or up.shape[0] != blocks
        or up.shape[-1] != 128
        or data["proj_down"].shape != (groups * 64, up.shape[1])
        or data["smooth_factor"].shape != (groups * 64,)
    ):
        raise ValueError("Invalid Kitchen scale, smooth or rank layout")
    n = blocks * 128
    return {
        "qweight": weight.view(blocks, groups, 128, 32).transpose(1, 2).reshape(n, groups * 32).contiguous(),
        "wscales": scales.transpose(0, 1).reshape(groups, n).contiguous(),
        "proj_up": up.transpose(1, 2).reshape(n, -1).contiguous(),
        "proj_down": data["proj_down"],
        "smooth_factor": data["smooth_factor"],
    }


def read_layer(f, name):
    key = name + ".comfy_quant"
    shape = f.get_slice(key).get_shape()
    if len(shape) != 1 or shape[0] > 65536 or f.get_slice(key).get_dtype() != "U8":
        raise ValueError(f"Invalid .comfy_quant metadata at {name}")
    meta = json.loads(bytes(f.get_tensor(key).tolist()))
    if meta.get("format") != FORMAT or meta.get("layout") != LAYOUT:
        raise ValueError(f"{name}: expected {FORMAT} with {LAYOUT}. Mixed formats require their own loader.")
    if (
        meta.get("act_unsigned", False)
        or meta.get("lowrank_branch_input_basis") != "raw"
        or meta.get("proj_down_smooth_folded") is not True
        or meta.get("group_size", 64) != 64
    ):
        raise ValueError(f"{name}: expected signed group-64 tiles explicitly declaring raw input and folded proj_down")
    keys = ("weight", "weight_scale", "smooth_factor", "proj_up", "proj_down")
    data = {part: f.get_tensor(name + "." + part) for part in keys}
    return from_tiles(data), {key, *(name + "." + part for part in keys)}
