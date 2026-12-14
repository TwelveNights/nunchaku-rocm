"""Optional, offline comparison against Comfy Quants' own calibrated solver and reference."""

from dataclasses import asdict

import torch
from comfy_quants.algorithms.int4_svdquant.reference import reference_svdquant_w4a4_linear
from comfy_quants.algorithms.int4_svdquant.stats import activation_amax_from_samples
from comfy_quants.algorithms.int4_svdquant.weight_quant import quantize_linear_weight_to_calibrated_natural_svdquant
from comfy_quants.formats.kitchen_tilepack import to_kitchen_tile_packed_params

from nunchaku.quantization.int4 import PackedLinear, quantize
from nunchaku.quantization.kitchen import from_tiles, to_tiles


@torch.inference_mode()
def main():
    gen = torch.Generator().manual_seed(42)
    weight = (torch.randn(512, 512, generator=gen) * 0.04).bfloat16()
    batches = [torch.randn(1, 128, 512, generator=gen).bfloat16() for _ in range(5)]
    test = batches[-1]
    ref = (test @ weight.T).float()
    stats = activation_amax_from_samples(batches[:-1])
    natural = asdict(quantize_linear_weight_to_calibrated_natural_svdquant(weight, activation_stats=stats, rank=32))
    tiles = to_kitchen_tile_packed_params(natural)
    print("Comfy Quants layout", bytes(tiles.pop("comfy_quant").tolist()).decode())
    print("Scale dtype", natural["weight_scale"].dtype, tiles["weight_scale"].dtype)
    natural["weight_scale"] = natural["weight_scale"].to(tiles["weight_scale"].dtype)
    oracle = reference_svdquant_w4a4_linear(test, **natural)
    torch.testing.assert_close(reference_svdquant_w4a4_linear(test, **tiles), oracle)
    data = from_tiles(tiles)
    assert all(torch.equal(tensor, to_tiles(data)[key]) for key, tensor in tiles.items())
    # The experimental solver emits a post-smoothing correction. Explicitly convert to raw x.
    # Unlike the layout permutation this involves rounding.
    data["proj_down"] = (data["proj_down"].float() / data["smooth_factor"].float()[:, None]).bfloat16()
    actual = PackedLinear(data, 64, "w4a16")(test).float()
    tensors, _ = quantize(weight, stats.input_rms, rank=32)
    ours = PackedLinear(tensors, 64, "w4a16")(test).float()

    def error(a, b):
        return ((a - b).norm() / b.norm()).item()

    print("Comfy Quants calibrated reference relative L2", error(oracle, ref))
    print("Folded W4A16 vs Comfy Quants reference relative L2", error(actual, oracle))
    print("Quant ROCm W4A16 relative L2", error(ours, ref))
    assert error(actual, oracle) < 0.01


if __name__ == "__main__":
    main()
