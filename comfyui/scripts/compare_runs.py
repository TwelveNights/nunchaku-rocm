"""Summarize matched, fresh-server runs. Compare decoded pixels independently of log messages."""

import argparse
import json
from pathlib import Path
import re
from statistics import geometric_mean, median

import numpy as np
from PIL import Image

WORKLOADS = ("flux.2-klein-4b", "flux.1-schnell", "z-image-turbo", "qwen-image-lightning", "sdxl")


def read(directory, workload):
    timing = (directory / "time.log").read_text(errors="replace")
    records = re.findall(r"run(\d+): ([\d.]+)s, peak GPU memory ([\d.]+) GiB", timing)
    if [int(r[0]) for r in records] != list(range(1, 7)):
        raise ValueError(f"Expected cold and five warm runs at {directory}")
    times = [float(r[1]) for r in records]
    mem = [float(r[2]) for r in records]
    warm = median(times[1:])
    server = (directory / "server.log").read_text(errors="replace")
    metrics = [json.loads(raw) for raw in re.findall(r"QUANT_METRICS (\{[^\r\n]+\})", server)]
    if metrics and (
        len(metrics) != len(times) or any(not any("Sampler" in node for node, _ in m["stages"]) for m in metrics)
    ):
        raise ValueError(f"Check sampler cache and metrics at {directory}")
    return dict(
        workload=workload,
        startup_s=float(re.search(r"up in ([\d.]+)s", timing)[1]),
        wall_s=times,
        warm_s=warm,
        mad_s=round(median(abs(t - warm) for t in times[1:]), 3),
        peak_gib=mem,
        metrics=metrics,
    )


def pixels(path):
    with Image.open(path) as im:
        if im.size != (1024, 1024):
            raise ValueError(f"Expected 1024 square at {path}")
        return np.asarray(im.convert("RGB"), dtype=np.float32)


def compare(baseline, candidate):
    if baseline.resolve() == candidate.resolve():
        raise ValueError("Separate release and candidate results are required")
    for mode in ("default", "high"):
        ratios, memory = [], []
        for name in WORKLOADS:
            dirs = [root / mode / name for root in (baseline, candidate)]
            old, new = [read(d, name) for d in dirs]
            errors = []
            for i in range(1, 7):
                a, b = [pixels(d / f"{name}-run{i}.png") for d in dirs]
                errors.append(float(np.mean((a - b) ** 2)))
            ratio = old["warm_s"] / new["warm_s"]
            ratios.append(ratio)
            memory.append(max(new["peak_gib"]) / max(old["peak_gib"]))
            print(
                mode,
                name,
                *(
                    f"{d['wall_s'][0]:.2f} {d['warm_s']:.2f}±{d['mad_s']:.2f} {max(d['peak_gib']):.2f}"
                    for d in [old, new]
                ),
                f"{ratio:.3f}×",
                f"{errors.count(0)}/6 identical",
            )
            yield dict(mode=mode, baseline=old, candidate=new, speedup=ratio, memory_ratio=memory[-1], pixel_mse=errors)
        print(mode, f"speedup {geometric_mean(ratios):.4f}×, device peak ratio {geometric_mean(memory):.4f}×")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    report = list(compare(args.baseline, args.candidate))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
