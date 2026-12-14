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
        if path.name not in {"nodes.py", "__init__.py"}:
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
        out = adapter(image, timestep, context, ref_latents=refs, transformer_options=options,
                      attention_mask=torch.tensor([[1, 0, 1]] * 2), control={"input": [torch.ones(2, 4, 64)]})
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
