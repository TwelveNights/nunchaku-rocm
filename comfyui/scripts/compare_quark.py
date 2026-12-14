"""Small optional AMD Quark 0.14 diffusion SVDQuant comparison on the same seeded input."""

import argparse
import copy
import torch
from quark.torch import ModelQuantizer
from quark.torch.algorithm.svdquant.svdquant import (
    SVDQuantProcessor,
    build_quant_layer_config,
)
from quark.torch.quantization.config.config import QConfig, SVDQuantConfig
from nunchaku.quantization.int4 import PackedLinear, quantize


class Projection(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(512, 512, bias=False)

    def forward(self, hidden_states):
        return self.proj(hidden_states)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = args.device
    gen = torch.Generator().manual_seed(42)
    base = Projection().to(torch.bfloat16).eval()
    base.proj.weight.data.copy_(torch.randn(512, 512, generator=gen) * 0.04)
    base = base.to(device)
    batches = [
        torch.randn(1, 128, 512, generator=gen).to(device, torch.bfloat16)
        for _ in range(5)
    ]
    data = [dict(hidden_states=x) for x in batches[:-1]]
    test = batches[-1]
    ref = base(test).float().detach()

    def report(name, out):
        print(
            name,
            "relative L2",
            ((ref - out.float()).norm() / ref.norm()).item(),
            flush=True,
        )

    rms = torch.cat(batches[:-1]).float().square().mean((0, 1)).sqrt()
    weights, _ = quantize(base.proj.weight, rms, rank=32)
    report("Quant ROCm w4a16", PackedLinear(weights, 64, "w4a16")(test))
    if device == "cuda":
        report("Quant ROCm w4a4", PackedLinear(weights, 64, "w4a4")(test))
    for mode in ("w4a16", "w4a4"):
        model = copy.deepcopy(base)
        cfg = SVDQuantConfig(
            name="svdquant",
            svd_rank=32,
            min_layer_size=256,
            exclude_patterns=[],
            use_gptq=False,
        )
        SVDQuantProcessor(model=model, quant_algo_config=cfg, calib_data=data).apply()
        config = QConfig(
            global_quant_config=build_quant_layer_config(mode), exclude=["*correction*"]
        )
        model = ModelQuantizer(config).quantize_model(model, data)
        print(type(model.proj), flush=True)
        report("Quark " + mode, model(test))


if __name__ == "__main__":
    main()
