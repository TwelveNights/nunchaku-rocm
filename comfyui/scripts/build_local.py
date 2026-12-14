"""Build sdist, wheel and a Manager-style node.zip locally. Requires uv, never publishes."""

import argparse
import hashlib
import subprocess
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MIRROR = ROOT / "comfyui/custom_nodes/nunchaku_rocm"


def check(paths):
    for name in paths:
        p = Path(name)
        if (
            p.is_absolute()
            or any(part.startswith(".") or part in ("__pycache__", "uv.lock") for part in p.parts)
            or p.suffix.lower() in {".bin", ".safetensors", ".gguf", ".pt", ".pth", ".ckpt", ".onnx"}
        ):
            raise ValueError(f"Unexpected release member {p}")


def build(pack, out):
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Select an empty output directory, found files under {out}")
    out.mkdir(parents=True, exist_ok=True)
    for module in MIRROR.glob("*.py"):
        if module.read_bytes() != (pack / module.name).read_bytes():
            raise ValueError(f"Out-of-sync adapter: {module.name}")
    subprocess.run(["uv", "build", "--out-dir", str(out)], cwd=ROOT, check=True)
    (wheel,) = out.glob("*.whl")
    (source,) = out.glob("*.tar.gz")
    with tarfile.open(source) as archive:
        check(archive.getnames())
    with zipfile.ZipFile(wheel) as archive:
        check(archive.namelist())
        for name in (
            "native/w4a4_gfx11.hip",
            "native/hip_prelude.h",
            "quantization/__main__.py",
            "NOTICE",
            "LICENCE.txt",
        ):
            if not any(path.endswith("/" + name) for path in archive.namelist()):
                raise ValueError(f"Missing wheel member {name}")
    # The Manager archive has no enclosing directory. Exclude developer files, environments and caches.
    node = out / "node.zip"
    with zipfile.ZipFile(node, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for pattern in (
            "*.py",
            "pyproject.toml",
            "requirements.txt",
            "LICENSE",
            "NOTICE",
            "*.md",
            "docs/*.md",
            "docs/sources.json",
            "example_workflows/*.jpg",
            "assets/*.png",
            "assets/*.jpg",
            "example_workflows/*.json",
        ):
            for path in sorted(pack.glob(pattern)):
                if path.is_file() and not path.is_symlink():
                    archive.write(path, path.relative_to(pack))
        check(archive.namelist())
        required = {
            "install.py",
            "__init__.py",
            "LICENSE",
            "pyproject.toml",
            "assets/icon.png",
            "requirements.txt",
            "docs/sources.json",
        }
        required.update("example_workflows/" + p.name for p in (ROOT / "comfyui/workflows").glob("*.json"))
        if missing := required.difference(archive.namelist()):
            raise ValueError(f"Missing node files {missing}")
    with (out / "SHA256SUMS").open("x", encoding="utf8", newline="\n") as report:
        for artifact in (source, wheel, node):
            line = f"{hashlib.sha256(artifact.read_bytes()).hexdigest()}  {artifact.name}"
            print(line)
            print(line, file=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, default=ROOT.parent / "ComfyUI-nunchaku-rocm")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.pack.resolve(), args.out.resolve())
