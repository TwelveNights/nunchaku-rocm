"""Run one isolated benchmark installation with fresh servers, fixed prompts and changing seeds."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from compare_runs import WORKLOADS

HERE = Path(__file__).resolve().parent
PROMPTS = HERE.parent / "workflows"


def configure(graph, mode):
    if mode in ("enable", "disable", "reserve"):
        graph["1"]["inputs"].update(cpu_offload="enable" if mode == "reserve" else mode, num_blocks_on_gpu=1)
    if mode == "reserve":
        for node in graph.values():
            if node["class_type"] in ("CLIPLoader", "DualCLIPLoader"):
                node["inputs"]["device"] = "cpu"
            if node["class_type"] == "VAEDecode":
                node.update(class_type="VAEDecodeTiled")
                node["inputs"].update(tile_size=512, overlap=64, temporal_size=16, temporal_overlap=4)


def run(args, mode, name):
    out = args.out / mode / name
    out.mkdir(exist_ok=False, parents=True)
    graph = json.loads((PROMPTS / (name + ".json")).read_text(encoding="utf8"))
    configure(graph, mode)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / (name + ".json")
        path.write_text(json.dumps(graph), encoding="utf8")
        cmd = [
            sys.executable,
            str(HERE / "run_workflows.py"),
            "--comfy",
            str(args.comfy.resolve()),
            "--log",
            str(out / "server.log"),
            "--runs",
            "2" if mode == "reserve" else "6",
            "--out",
            str(out),
        ]
        if args.extra_model_paths:
            cmd += ["--extra-model-paths", str(args.extra_model_paths.resolve())]
        if mode != "default":
            cmd.append("--comfy-arg=--highvram" if mode == "high" else "--comfy-arg=--lowvram")
        if mode == "reserve":
            cmd += ["--comfy-arg=--reserve-vram", f"--comfy-arg={args.reserve_gib}"]
        print(mode, name, flush=True)
        with (out / "time.log").open("x", encoding="utf8") as log:
            subprocess.run(
                [*cmd, str(path)],
                stdout=log,
                stderr=subprocess.STDOUT,
                env={**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONUTF8": "1"},
                check=True,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--comfy", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--extra-model-paths", type=Path)
    p.add_argument(
        "--modes",
        choices=["default", "high", "low", "disable", "enable", "reserve"],
        default=["default", "high"],
        nargs="+",
    )
    p.add_argument("--workloads", choices=WORKLOADS, default=WORKLOADS, nargs="+")
    p.add_argument("--reserve-gib", type=float, help="Amount withheld by ComfyUI, not a physical memory cap")
    args = p.parse_args()
    if "reserve" in args.modes and not (args.reserve_gib and args.reserve_gib > 0):
        p.error("reserve requires a positive --reserve-gib")
    for mode in args.modes:
        for name in args.workloads:
            run(args, mode, name)


if __name__ == "__main__":
    main()
