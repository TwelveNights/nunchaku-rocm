"""Collect per-channel activation RMS using a native ComfyUI denoiser and an API prompt."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--comfy", type=Path, required=True)
    p.add_argument("--workflow", type=Path, required=True)
    p.add_argument("--model", required=True, help="Existing diffusion_models filename")
    p.add_argument("--node", default="1", help="DiT loader id")
    p.add_argument("--stats", type=Path, required=True)
    p.add_argument("--calls", type=int, default=4)
    p.add_argument("--include", default=r"^layers\.\d+\.(attention|feed_forward)\.")
    p.add_argument("--prompt", help="Override CLIPTextEncode prompt")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--extra-model-paths")
    args = p.parse_args()
    if args.calls <= 0 or args.stats.exists():
        p.error("Use positive --calls and a new --stats path")
    graph = json.loads(args.workflow.read_text(encoding="utf8"))
    graph[args.node] = dict(class_type="UNETLoader", inputs=dict(unet_name=args.model, weight_dtype="default"))
    for node in graph.values():
        inputs = node["inputs"]
        if inputs.get("model") == [args.node, 0]:
            inputs["model"] = ["quant_capture", 0]
        if args.prompt and node["class_type"] == "CLIPTextEncode" and inputs["text"]:
            inputs["text"] = args.prompt
        if args.prompt and node["class_type"] == "CLIPTextEncodeSDXL":
            for key in ("text_g", "text_l"):
                if inputs.get(key):
                    inputs[key] = args.prompt
    graph["quant_capture"] = dict(class_type="QuantRocmCapture", inputs=dict(model=[args.node, 0]))
    config = dict(
        stats=str(args.stats.resolve()),
        model=args.model,
        seed=args.seed,
        calls=args.calls,
        include=args.include,
        graph=graph,
    )
    args.stats.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "nodes").mkdir()
        from importlib.resources import files

        shutil.copyfile(files("nunchaku.quantization").joinpath("collect.py"), root / "nodes" / "capture.py")
        (root / "source.json").write_text(json.dumps(graph))
        paths = root / "extra.yaml"
        paths.write_text("quant_calibration:\n  custom_nodes: " + (root / "nodes").as_posix() + "\n")
        cmd = [
            sys.executable,
            str(Path(__file__).with_name("run_workflows.py")),
            "--comfy",
            str(args.comfy.resolve()),
            "--runs",
            "1",
            "--seed",
            str(args.seed),
            "--extra-model-paths",
            str(paths),
            "--out",
            str(args.stats.with_suffix(".images")),
            "--log",
            str(args.stats.with_suffix(".log")),
        ]
        if args.extra_model_paths:
            cmd += ["--comfy-arg=--extra-model-paths-config", "--comfy-arg=" + args.extra_model_paths]
        subprocess.run(
            [*cmd, str(root / "source.json")],
            check=True,
            env={**os.environ, "QUANT_ROCM_CAPTURE": json.dumps(config), "HF_HUB_OFFLINE": "1"},
        )
        if not args.stats.is_file():
            p.error("Calibration ended before --calls was reached. Reduce --calls.")


if __name__ == "__main__":
    main()
