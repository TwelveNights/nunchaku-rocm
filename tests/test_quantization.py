from argparse import Namespace
import json

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from nunchaku.quantization.__main__ import export
from nunchaku.quantization.int4 import PackedLinear, pack, quantize, unpack


def test_signed():
    values = torch.arange(-8, 8, dtype=torch.int8)
    assert pack(values).view(torch.uint8).tolist() == [0x98, 0xBA, 0xDC, 0xFE, 0x10, 0x32, 0x54, 0x76]
    torch.testing.assert_close(unpack(pack(values)), values)
    with pytest.raises(ValueError):
        pack(torch.tensor([8, 0], dtype=torch.int8))


@pytest.mark.parametrize("rank", [0, 16])
def test_calibrated(rank):
    g = torch.Generator().manual_seed(4)
    x = torch.randn(2, 13, 128, generator=g)
    w = torch.randn(256, 128, generator=g).bfloat16()
    before = torch.random.get_rng_state()
    data, err = quantize(w, x.square().mean((0, 1)).sqrt(), rank=rank, rows=17)
    assert torch.equal(before, torch.random.get_rng_state())
    ref = x @ w.float().T
    real = PackedLinear(data, 64, "w4a16")(x)
    assert (real - ref).norm() / ref.norm() < 0.13
    assert 0 < err < 0.12
    if rank:
        mod = PackedLinear(data, 64, "w4a4")
        torch.testing.assert_close(mod.kernel.qweight, data["qweight"])


def test_resume(tmp_path):
    args = Namespace(
        source=tmp_path / "in.safetensors",
        stats=tmp_path / "rms.safetensors",
        output=tmp_path / "out.safetensors",
        rank=0,
        group=64,
        seed=0,
        device="cpu",
        exclude=["skip"],
        rows=16,
    )
    save_file({"x.weight": torch.ones(32, 64).half(), "skip.weight": torch.ones(1)}, args.source)
    save_file({"x": torch.ones(64), "skip": torch.ones(1)}, args.stats)
    export(args)
    with safe_open(args.output, framework="pt") as f:
        assert "skip.weight" in f.keys() and "x.qweight" in f.keys()
        qweight = f.get_tensor("x.qweight").clone()
    stage = next(tmp_path.rglob("*.stage"))
    corrupt = bytearray(stage.read_bytes())
    corrupt[-1] ^= 1
    stage.write_bytes(corrupt)
    args.output.unlink()
    export(args)
    with safe_open(args.output, framework="pt") as f:
        torch.testing.assert_close(f.get_tensor("x.qweight"), qweight)
    assert stage.read_bytes() != corrupt
    with pytest.raises(FileExistsError):
        export(args)

    args.output.unlink()
    save_file({"x": torch.ones(64)}, args.stats, metadata={"calibration": json.dumps({"source_sha256": "wrong"})})
    with pytest.raises(ValueError, match="SHA-256"):
        export(args)
    assert not args.output.exists()


def test_invalid_group():
    data, _ = quantize(torch.ones(32, 64).half(), torch.ones(64))
    for group in (0, -2, 1, 6):
        with pytest.raises(ValueError, match="group"):
            PackedLinear(data, group, "w4a16")


def test_kitchen_tiles_and_metadata(tmp_path):
    from nunchaku.quantization.kitchen import FORMAT, LAYOUT, read_layer, to_tiles

    data, _ = quantize(torch.randn(384, 256).half(), torch.ones(256), rank=16)
    tiles = to_tiles(data)
    # Independent addressing check for an interior tile.
    torch.testing.assert_close(tiles["weight"][1, 2].reshape(128, 32), data["qweight"][128:256, 64:96])
    torch.testing.assert_close(tiles["weight_scale"][1, 2], data["wscales"][2, 128:256])
    torch.testing.assert_close(tiles["proj_up"][1], data["proj_up"][128:256].T)
    for opts in (
        {},
        {"act_unsigned": True},
        {"format": "nvfp4"},
        {"proj_down_smooth_folded": None},
        {"lowrank_branch_input_basis": None},
        {"lowrank_branch_input_basis": "post_smoothing"},
    ):
        meta = {
            "format": FORMAT,
            "layout": LAYOUT,
            "lowrank_branch_input_basis": "raw",
            "proj_down_smooth_folded": True,
            **opts,
        }
        tiles["comfy_quant"] = torch.tensor(list(json.dumps(meta).encode()), dtype=torch.uint8)
        path = tmp_path / "tile.safetensors"
        save_file({"layer." + key: value for key, value in tiles.items()}, path)
        with safe_open(path, framework="pt") as f:
            if opts:
                with pytest.raises(ValueError):
                    read_layer(f, "layer")
            else:
                out, consumed = read_layer(f, "layer")
                assert consumed == set(f.keys())
                for key in out:
                    assert torch.equal(data[key], out[key])
