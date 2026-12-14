"""Check both the source install and the actual Manager checkout, including CPU-only CI."""

import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "comfyui/custom_nodes/nunchaku_rocm"
MANAGER = Path(os.getenv("QUANT_ROCM_PACK", ROOT.parent / "ComfyUI-nunchaku-rocm"))


@pytest.mark.skipif(not MANAGER.is_dir(), reason="set QUANT_ROCM_PACK")
def test_adapter_parity():
    for path in SOURCE.glob("*.py"):
        assert path.read_bytes() == (MANAGER / path.name).read_bytes(), path.name


@pytest.fixture(scope="module")
def pack():
    if not os.getenv("COMFYUI_PATH") or not MANAGER.is_dir():
        pytest.skip("set COMFYUI_PATH and QUANT_ROCM_PACK")
    sys.path.insert(0, os.environ["COMFYUI_PATH"])
    import comfy.cli_args

    if not torch.cuda.is_available():
        comfy.cli_args.args.cpu = True
    spec = importlib.util.spec_from_file_location("manager_pack", MANAGER / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_saved_schema(pack):
    for name, keys in [
        ("NunchakuRocmDiTLoader", ["model_name", "cpu_offload", "num_blocks_on_gpu"]),
        ("NunchakuRocmLoraLoader", ["model", "lora_name", "strength"]),
    ]:
        cls = pack.NODE_CLASS_MAPPINGS[name]
        fields = cls.INPUT_TYPES()
        assert [*fields["required"], *fields.get("optional", {})] == keys
        assert cls.RETURN_TYPES == ("MODEL",)
    optional = pack.NODE_CLASS_MAPPINGS["NunchakuRocmDiTLoader"].INPUT_TYPES()["optional"]
    assert [v[1]["default"] for v in optional.values()] == ["auto", 1]


def test_qwen_references_mask_and_control(pack):
    from manager_pack.qwen_image import NunchakuQwenImageAdapter

    calls = []

    class Block(nn.Module):
        def forward(self, **kw):
            calls.append(kw)
            return kw["encoder_hidden_states"], kw["hidden_states"].clone()

    transformer = nn.Module()
    transformer.transformer_blocks = nn.ModuleList([Block()])
    transformer.img_in = transformer.txt_in = transformer.txt_norm = transformer.proj_out = nn.Identity()
    transformer.time_text_embed = lambda t, x: t
    transformer.norm_out = lambda x, t: x + t[:, None, None]
    adapter = NunchakuQwenImageAdapter(
        transformer, dict(num_attention_heads=1, attention_head_dim=128, zero_cond_t=True), torch.float32
    )
    image = torch.zeros(2, 16, 1, 4, 4)
    timestep = torch.tensor([0.2, 0.4])
    context = torch.zeros(2, 3, 64)
    options = {}
    for refs in ([], [image], [image, image[..., :2, :]]):
        out = adapter(
            image,
            timestep,
            context,
            ref_latents=refs,
            transformer_options=options,
            attention_mask=torch.tensor([[1, 0, 1]] * 2),
            control={"input": [torch.ones(2, 4, 64)]},
        )
        last = calls[-1]
        assert last.get("timestep_zero_index") == (4 if refs else None)
        assert last["temb"].tolist() == timestep.tolist() + ([0, 0] if refs else [])
        mask = last["joint_attention_kwargs"]["attention_mask"]
        assert mask.shape == (2, 1, 1, 7 + sum(r.shape[-2] for r in refs))
        assert (mask[..., 1] < -1e10).all() and (mask[..., 2:] == 0).all()
        torch.testing.assert_close(out, image + 1 + timestep[:, None, None, None, None])
    assert options == {}
    plain = adapter(image, timestep, context)
    torch.testing.assert_close(plain, out - 1)


def test_klein_cache_scope_and_invalidation(pack):
    from manager_pack.adapter import NunchakuFluxAdapter

    class KV_Attn_Input:
        def __init__(self):
            self.cache = {}

    owner = KV_Attn_Input()
    adapter = NunchakuFluxAdapter.__new__(NunchakuFluxAdapter)
    nn.Module.__init__(adapter)
    adapter._init_loras()
    modes = []
    img = torch.randn(2, 5, 8)
    ids = torch.arange(5)[:, None]

    def transform(hidden_states, timestep, kv_cache_mode, **kw):
        modes.append(kv_cache_mode)
        assert timestep.shape == (2,)
        if kv_cache_mode == "extract":
            torch.testing.assert_close(hidden_states[:, :2], img[:, 3:])
        return hidden_states[:, -3:], object()

    adapter.transformer = transform
    for change in (None, "target", "reference", "position", "lora", "cleanup"):
        if change == "target":
            img[:, :3] += 1
        elif change == "reference":
            img[:, 3:] += 1
        elif change == "position":
            ids[4] += 1
        elif change == "lora":
            adapter._applied_loras = ("new",)
        elif change == "cleanup":
            owner.cache.clear()
        kwargs = dict(hidden_states=img, img_ids=ids, timestep=torch.rand(4))
        out = adapter._reference_forward(kwargs, [[3, 5]], {"attn1_patch": [owner]})
        torch.testing.assert_close(out, img[:, :3])
    assert modes == ["extract", "cached"] + ["extract"] * 4


@pytest.mark.skipif(not MANAGER.is_dir(), reason="set QUANT_ROCM_PACK")
def test_offline_catalog(tmp_path):
    import hashlib
    import json
    import re
    from urllib.parse import unquote

    spec = importlib.util.spec_from_file_location("preflight", MANAGER / "preflight.py")
    preflight = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(preflight)
    catalog = json.loads((MANAGER / "docs/sources.json").read_text(encoding="utf8"))
    seen, local = set(), set()
    for template in (MANAGER / "example_workflows").glob("*.json"):
        for _, name, url in preflight.requirements(template):
            if name.endswith("-amd.safetensors"):
                assert name == template.stem + ".safetensors" and "Create locally" in url
                local.add(template.stem)
                continue
            seen.add(name)
            entry = catalog[name]
            assert url.startswith(f"https://huggingface.co/{entry['repo']}/resolve/")
            assert unquote(url).split("?")[0].endswith("/" + entry["path"])
            assert re.fullmatch("[a-f0-9]{40}", entry["revision"])
            assert re.fullmatch("[a-f0-9]{64}", entry["sha256"])
            assert entry["bytes"] > 0 and entry["license"]
    assert seen == catalog.keys()
    recipes = json.loads((ROOT / "docs/quant-rocm/sdxl-inputs.json").read_text(encoding="utf8"))
    assert local == {"klein-amd", *recipes}

    file = tmp_path / "example"
    info = {"sha256": hashlib.sha256(b"test").hexdigest(), "bytes": 4}
    for data, expected in [(b"test", True), (b"tes", False), (b"tesT", False)]:
        file.write_bytes(data)
        assert preflight.verify_file(file, info) is expected


def test_explicit_nvfp4_emulation(pack, caplog):
    from manager_pack.nodes import validate_precision

    fp4 = {"dtype": "fp4_e2m1_all", "group_size": 16}
    int4 = {"dtype": "int4", "group_size": 64}
    assert validate_precision({"weight": int4}) == "int4"
    assert validate_precision({"weight": fp4, "activation": fp4}) == "nvfp4"
    assert "emulation" in caplog.text
    for config in [
        {"weight": fp4, "activation": int4},
        {"weight": int4, "linear_backend": "w8a16"},
        {"weight": {**int4, "group_size": 16}},
        {"weight": {**fp4, "group_size": 64}},
    ]:
        with pytest.raises(ValueError):
            validate_precision(config)


def test_scoped_windows_headers(pack):
    from types import SimpleNamespace

    from manager_pack.windows_setup import _initialize_with_headers

    driver = SimpleNamespace(include_dirs=["existing"])
    paths = driver.include_dirs

    def activate():
        assert driver.include_dirs == ["existing", "sdk"]

    def fail():
        activate()
        raise RuntimeError("Compilation failed")

    _initialize_with_headers(driver, "sdk", activate)
    assert paths == ["existing"] and paths is driver.include_dirs
    with pytest.raises(RuntimeError, match="Compilation failed"):
        _initialize_with_headers(driver, "sdk", fail)
    assert paths == ["existing"]
    _initialize_with_headers(driver, "existing", fail)
    assert paths == ["existing"]
