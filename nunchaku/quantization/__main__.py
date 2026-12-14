"""Offline, resumable quantization of native ComfyUI diffusion model safetensors."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .int4 import FORMAT, quantize

SDXL_PREFIX = "model.diffusion_model."


def sdxl_keys(source):
    """Match ComfyUI UNETLoader's LDM prefix filtering for standard SDXL epsilon checkpoints."""
    keys = {k.removeprefix(SDXL_PREFIX): k for k in source.keys() if k.startswith(SDXL_PREFIX)}
    anchors = {
        "input_blocks.0.0.weight": [320, 4, 3, 3],
        "label_emb.0.0.weight": [1280, 2816],
        "input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight": [640, 2048],
    }
    if any(name not in keys or source.get_slice(keys[name]).get_shape() != shape for name, shape in anchors.items()):
        raise ValueError("Expected a full native SDXL checkpoint with a four-channel base UNet")
    if (source.metadata() or {}).get("modelspec.prediction_type", "epsilon") != "epsilon" or any(
        key in {"v_pred", "ztsnr", "edm_mean", "edm_std"} or key.startswith("edm_vpred.")
        for key in (*keys, *source.keys())
    ):
        raise ValueError("Only standard epsilon prediction is supported by --sdxl")
    return keys


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export(args):
    start = time.monotonic()
    dest = args.output
    if dest.exists() or dest.resolve() in (args.source.resolve(), args.stats.resolve()):
        raise FileExistsError(dest)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("No accelerator. Use --device cpu to run the reference optimizer.")
    settings = dict(
        format=FORMAT,
        source_sha256=sha256(args.source),
        stats_sha256=sha256(args.stats),
        group=args.group,
        rank=args.rank,
        seed=args.seed,
        rows=args.rows,
        exclude=args.exclude,
        device=args.device,
        torch=str(torch.__version__),
        hip=torch.version.hip,
    )
    if args.sdxl:
        settings["source_prefix"] = SDXL_PREFIX
    work = dest.parent / (dest.name + ".work") / hashlib.sha256(json.dumps(settings).encode()).hexdigest()
    work.mkdir(parents=True, exist_ok=True)
    errors = {}
    with safe_open(str(args.source), framework="pt") as source, safe_open(str(args.stats), framework="pt") as stats:
        calibration = json.loads((stats.metadata() or {}).get("calibration", "{}"))
        if calibration.get("source_sha256") and calibration["source_sha256"] != settings["source_sha256"]:
            raise ValueError("Calibration source SHA-256 differs from this checkpoint")
        if "model" in calibration and Path(calibration["model"]).name != args.source.name:
            raise ValueError("Calibration model and input filename differ")
        selected = sorted(name for name in stats.keys() if not any(re.search(p, name) for p in args.exclude))
        keys = sdxl_keys(source) if args.sdxl else {k: k for k in source.keys()}
        if not selected or any(name + ".weight" not in keys for name in selected):
            raise ValueError("Missing matching activation statistics or non-native checkpoint keys")
        if any(key.endswith((".qweight", ".comfy_quant")) for key in source.keys()):
            raise ValueError("Refusing to requantize an already quantized checkpoint")
        shards = []
        for i, name in enumerate(selected):
            path = work / f"{i}.stage"
            checksum = path.with_suffix(".sha256")
            # Rebuild incomplete or corrupted stages. A valid header alone cannot detect bit flips.
            if not path.is_file() or not checksum.is_file() or checksum.read_text() != sha256(path):
                data, err = quantize(
                    source.get_tensor(keys[name + ".weight"]).to(args.device),
                    stats.get_tensor(name),
                    args.group,
                    args.rank,
                    args.seed + i,
                    args.rows,
                )
                tmp = path.with_suffix(".tmp")
                save_file(
                    {name + "." + k: v.cpu().contiguous() for k, v in data.items()},
                    str(tmp),
                    metadata={"name": name, "relative_rms": str(err)},
                )
                digest = sha256(tmp)
                tmp.replace(path)
                tmp.write_text(digest)
                tmp.replace(checksum)
                del data
            with safe_open(str(path), framework="pt") as f:
                if f.metadata()["name"] != name:
                    raise ValueError("Mismatched resume stage")
                errors[name] = float(f.metadata()["relative_rms"])
            shards.append(path)
            print(f"{i + 1}/{len(selected)} {name} estimated relative RMS {errors[name]:.5f}", flush=True)
        settings.update(layers=selected, calibration=calibration)
        skip = {name + ".weight" for name in selected}
        # mmap source and completed shards. save_file streams their contiguous storages to disk.
        tensors = {name: source.get_tensor(key) for name, key in keys.items() if name not in skip}
        for path in shards:
            with safe_open(str(path), framework="pt") as f:
                for key in f.keys():
                    if key in tensors:
                        raise ValueError(f"Key collision: {key}")
                    tensors[key] = f.get_tensor(key)
        partial = dest.with_suffix(dest.suffix + ".part")
        # Full checkpoint metadata can describe the embedded CLIP/VAE and contain stale hashes or previews.
        metadata = {} if args.sdxl else source.metadata() or {}
        save_file(tensors, str(partial), metadata={**metadata, "quant_rocm": json.dumps(settings)})
        with safe_open(str(partial), framework="pt") as result:
            if set(result.keys()) != set(tensors):
                raise ValueError("Incomplete output")
        digest = sha256(partial)
        partial.replace(dest)
    report = dict(
        **settings,
        sha256=digest,
        bytes=dest.stat().st_size,
        seconds=time.monotonic() - start,
        estimated_relative_rms=errors,
    )
    report_path = dest.with_suffix(dest.suffix + ".json")
    tmp = report_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2), encoding="utf8")
    tmp.replace(report_path)
    print(digest, dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect")
    inspect.add_argument("source", type=Path)
    q = sub.add_parser("export")
    q.add_argument("source", type=Path)
    q.add_argument("stats", type=Path)
    q.add_argument("output", type=Path)
    q.add_argument("--device", default="cuda")
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--group", type=int, default=64)
    q.add_argument("--rank", type=int, default=0)
    q.add_argument("--rows", type=int, default=256)
    q.add_argument("--exclude", action="append", default=[])
    q.add_argument("--sdxl", action="store_true", help="Export only the UNet from a full native SDXL EPS checkpoint")
    args = parser.parse_args()
    if args.command == "inspect":
        with safe_open(str(args.source), framework="pt") as f:
            print(json.dumps(dict(metadata=f.metadata(), tensors=len(f.keys()), sha256=sha256(args.source)), indent=2))
    else:
        export(args)


if __name__ == "__main__":
    main()
