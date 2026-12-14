"""Opt-in LTX 2.3 Lite AV smoke test. No text encoder or downloads required."""

import argparse
import sys
from pathlib import Path

import torch


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--comfy", required=True, type=Path)
    p.add_argument("--transformer", required=True, type=Path)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--cpu", action="store_true", help="Check strict loading only")
    args = p.parse_args()
    sys.path[:0] = [str(args.comfy.resolve()), str(Path(__file__).resolve().parents[1] / "custom_nodes")]
    import comfy.cli_args

    comfy.cli_args.args.cpu = args.cpu
    from nunchaku_rocm.native import load_native

    model = load_native(str(args.transformer), mode="w4a4", ltx_checkpoint=str(args.checkpoint))
    print(type(model.model), model.model_size(), flush=True)
    if args.cpu:
        return
    dit = model.model.diffusion_model.cuda()
    gen = torch.Generator(device="cuda").manual_seed(123)

    def noise(*shape):
        return torch.randn(shape, generator=gen, device="cuda", dtype=torch.bfloat16)

    inputs = [noise(1, 128, 2, 8, 8), noise(1, dit.num_audio_channels, 12, dit.audio_frequency_bins)]
    context = noise(1, 128, dit.inner_dim + dit.audio_inner_dim)
    for t in [0.85, 0.25]:
        outputs = dit(inputs, torch.tensor([t], device="cuda"), context)
        for a, b in zip(inputs, outputs, strict=True):
            print(t, a.shape, b.shape, b.float().std().item(), flush=True)
            if a.shape != b.shape or not torch.isfinite(b).all():
                raise ArithmeticError("Invalid AV output")


if __name__ == "__main__":
    main()
