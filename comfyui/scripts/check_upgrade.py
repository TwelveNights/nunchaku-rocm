"""Rehearse the 1.3.3 to 2.0 Manager folder update in a temporary tree using two trusted local artifact pairs."""

import argparse
import hashlib
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from importlib import metadata, util
from pathlib import Path
from zipfile import ZipFile

PACK = "comfyui-nunchaku-rocm"
OLD = {"NunchakuRocmDiTLoader", "NunchakuRocmLoraLoader"}
NEW = OLD | {"QuantRocmLoader", "QuantRocmLTXLoader", "QuantRocmDiagnostics"}


def probe(comfy, pack, site, version):
    # Each import runs in a fresh child, including the already-installed ROCm dependencies.
    sys.path[:0] = [str(site), str(comfy)]
    import comfy.cli_args
    import torch

    comfy.cli_args.args.cpu = True
    import comfy.model_patcher  # noqa: F401
    import comfy.supported_models  # noqa: F401
    import folder_paths  # noqa: F401

    if os.name == "nt" and torch.version.hip:
        setup = util.spec_from_file_location("setup_check", pack / "windows_setup.py")
        module = util.module_from_spec(setup)
        setup.loader.exec_module(module)
        if missing := module.check():
            raise RuntimeError(missing)
    # Run the Manager hook only on a prepared stack. A missing SDK or headers must fail before any installer runs.
    subprocess.run([sys.executable, "-s", str(pack / "install.py")], check=True)
    spec = util.spec_from_file_location("probe_pack", pack / "__init__.py")
    node = util.module_from_spec(spec)
    sys.modules[spec.name] = node
    before = dict(os.environ), logging.root.level, logging.root.handlers[:]
    rng = torch.get_rng_state().clone()
    spec.loader.exec_module(node)
    if metadata.version("nunchaku-rocm") != version or not Path(util.find_spec("nunchaku").origin).is_relative_to(site):
        raise AssertionError("The wheel did not supply the active backend")
    ids = set(node.NODE_CLASS_MAPPINGS)
    if ids != (OLD if version == "1.3.0" else NEW):
        raise AssertionError(f"Unexpected registration: {ids}")
    if ids == NEW:
        if before != (dict(os.environ), logging.root.level, logging.root.handlers) or not torch.equal(
            rng, torch.get_rng_state()
        ):
            raise AssertionError("Import changed process state")
    print(sys.executable, torch.__version__, version, sorted(ids), flush=True)


def extract(pair, pack, site, version):
    wheel = pair / f"nunchaku_rocm-{version}-py3-none-any.whl"
    for path, target in [(pair / "node.zip", pack), (wheel, site)]:
        print(path.name, hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)
        with ZipFile(path) as archive:
            archive.extractall(target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--comfy", type=Path, required=True)
    p.add_argument("--release", type=Path, required=True, help="Directory with 1.3.3 node.zip and 1.3.0 wheel")
    p.add_argument("--candidate", type=Path, required=True, help="Directory with locally built 2.0 artifacts")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp).resolve()
        pack = root / "custom_nodes" / PACK

        def check(site, version):
            subprocess.run(
                [
                    sys.executable,
                    "-s",
                    str(Path(__file__).resolve()),
                    "--probe",
                    str(args.comfy.resolve()),
                    str(pack),
                    str(site),
                    version,
                ],
                check=True,
                cwd=root,
                env={**os.environ, "HF_HUB_OFFLINE": "1", "PIP_NO_INDEX": "1"},
            )

        old, new = "1.3.0", "2.0.0"
        extract(args.release, pack, root / "old", old)
        check(root / "old", old)
        shutil.copytree(pack, root / "backup")
        originals = list((pack / "example_workflows").glob("*.json"))
        if len(originals) != 10:
            raise ValueError("Expected the ten original workflows")
        extract(args.candidate, pack, root / "new", new)
        check(root / "new", new)
        for graph in originals:
            if graph.read_bytes() != (root / "backup" / graph.relative_to(pack)).read_bytes():
                raise AssertionError(f"Updated original graph {graph.name}")
        pack.rename(root / "candidate")
        (root / "backup").rename(pack)
        check(root / "old", old)
        pack.rename(root / "rollback")
        extract(args.candidate, pack, root / "clean", new)
        check(root / "clean", new)
        print("Upgrade, rollback and clean extraction passed.")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--probe"]:
        probe(*map(Path, sys.argv[2:5]), sys.argv[5])
    else:
        main()
