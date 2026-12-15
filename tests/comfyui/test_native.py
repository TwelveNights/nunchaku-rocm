import pytest
import torch

from .test_manager import pack as pack

pytestmark = pytest.mark.usefixtures("pack")


def test_normalization_and_splits():
    from manager_pack.native import FLUX3, QWEN21, _name, _project

    assert _name("mode_blocks.image.2.attn.to_qkv", FLUX3) == "content_mode_blocks.image.2.qkv"
    assert _name("single_transformer_blocks.0.ff.linear_in", FLUX3) == "single_blocks.0.mlp_in"
    assert _name("txt_mode_blocks.1.attn.norm_q.weight", FLUX3) == "txt_mode_blocks.1.norm.query_norm.weight"
    data = {
        "qweight": torch.arange(12).view(6, 2),
        "wscales": torch.arange(6).view(1, 6),
        "proj_up": torch.arange(6).view(6, 1),
        "proj_down": torch.ones(4, 1),
    }
    parts = dict(_project("x.attn.to_qkv", data, QWEN21, "up_gate"))
    assert list(parts) == ["x.attn.to_q", "x.attn.to_k", "x.attn.to_v"]
    assert parts["x.attn.to_k"]["wscales"].tolist() == [[2, 3]]
    assert parts["x.attn.to_v"]["proj_down"] is data["proj_down"]
    _, swapped = next(_project("x.mlp_in", data, FLUX3, "up_gate"))
    assert swapped["wscales"].tolist() == [[3, 4, 5, 0, 1, 2]]
    assert swapped["proj_up"].flatten().tolist() == [3, 4, 5, 0, 1, 2]


def test_streamed_blocks_are_hidden_and_restored(monkeypatch):
    from manager_pack import offload
    from torch import nn

    monkeypatch.setattr(offload, "pin", lambda blocks: None)
    adapter = nn.Module()
    adapter.transformer = nn.Module()
    blocks = nn.ModuleList(nn.Linear(8, 8) for _ in range(7))
    adapter.transformer.layers = blocks
    x = torch.ones(2, 8)
    expected = [layer(x) for layer in blocks]
    offload.stage(adapter, ["layers"], 1)
    assert len(list(adapter.parameters())) == 6
    with offload.complete_blocks(adapter):
        assert all(isinstance(b, nn.Linear) for b in blocks)
    for layer, ref in zip(blocks, expected):
        torch.testing.assert_close(layer(x), ref)
    assert isinstance(blocks[1], offload.Slot)


def test_sdxl_control_order():
    from types import SimpleNamespace

    from manager_pack.sdxl import control_kwargs

    model = SimpleNamespace(down_blocks=[SimpleNamespace(resnets=[1, 2], downsamplers=None)])
    residuals = dict(output=[1, None, 2], middle=[3])
    result = control_kwargs(model, residuals)
    assert result == dict(down_block_additional_residuals=(1, 0, 2), mid_block_additional_residual=3)
    assert residuals["output"] == [1, None, 2]
    x = torch.randn(1, 2, 3, 3, dtype=torch.float16)
    tensors = control_kwargs(model, dict(output=[x, None, x], middle=[x.float()]), torch.bfloat16)
    assert tensors["mid_block_additional_residual"].dtype == torch.bfloat16
    assert tensors["down_block_additional_residuals"][0].dtype == torch.bfloat16
    assert x.dtype == torch.float16


def test_z_control_and_interrupted_cleanup():
    from manager_pack.z_image import _control_hooks

    class Block(torch.nn.Module):
        def forward(self, x, mask, phase, vec):
            return x.clone()

    class ZImageControlPatch:
        def __call__(self, args):
            self.temp_data = args["img"]
            assert args["pe"].shape == (1, 4, 1, 8, 2, 2)
            torch.testing.assert_close(args["pe"][0, 0, 0, 0], torch.eye(2))
            args.pop("img").add_(2)
            return {}

    model = torch.nn.Module()
    model.noise_refiner, model.layers = [Block()], [Block()]
    patch = ZImageControlPatch()
    options = dict(patches=dict(noise_refiner=[patch], double_block=[patch]))
    image = torch.ones(1, 4, 8)
    phases = torch.ones(1, 4, 8, dtype=torch.complex64)
    with pytest.raises(InterruptedError):
        with _control_hooks(model, image, options):
            out = model.noise_refiner[0](image, None, phases, None)
            joint = torch.cat([out, image], dim=1)
            out = model.layers[0](joint, None, phases, None)
            torch.testing.assert_close(out[:, :4], image + 4)
            torch.testing.assert_close(out[:, 4:], image)
            raise InterruptedError
    assert patch.temp_data is None
    assert not model.layers[0]._forward_hooks and not model.noise_refiner[0]._forward_hooks


def test_lazy_windows_linears(monkeypatch):
    import comfy.memory_management
    import comfy.ops
    from manager_pack.native import _assign_weights

    monkeypatch.setattr(comfy.memory_management, "aimdo_enabled", True)
    linear = comfy.ops.disable_weight_init.Linear
    replacement = torch.nn.Linear(4, 3, bias=False)
    dense = {"1.weight": torch.randn(2, 3), "1.bias": torch.randn(2)}

    def model():
        return torch.nn.Sequential(linear(4, 3, False), linear(3, 2, True))

    dit = model()
    assert dit[0].weight is None
    _assign_weights(dit, {"0": replacement}, dense)
    assert dit[0] is replacement
    x = torch.randn(3, 4)
    torch.testing.assert_close(dit(x), replacement(x) @ dense["1.weight"].T + dense["1.bias"])
    with pytest.raises(ValueError, match="Bias mismatch"):
        _assign_weights(model(), {"0": torch.nn.Linear(4, 3)}, dense)
    with pytest.raises(ValueError, match="1.bias"):
        _assign_weights(model(), {"0": replacement}, {"1.weight": dense["1.weight"]})
    with pytest.raises(ValueError, match="Dense projection"):
        _assign_weights(model(), {"0": replacement}, {**dense, "1.weight": torch.randn(3, 2)})


def test_lite_manifest_and_names():
    import json

    from manager_pack.ltx import layers, map_ltx

    assert map_ltx("transformer_blocks.0.audio_attn1.norm_k.weight") == "transformer_blocks.0.audio_attn1.k_norm.weight"
    manifest = dict(schema="nunchaku_lite.runtime_manifest", nunchaku_format_version=1, component="transformer")
    spec = dict(
        method="svdquant",
        runtime_manifest=manifest,
        rank=32,
        weight=dict(dtype="int4", group_size=64),
        activation=dict(dtype="int4"),
    )
    targets = []
    for i in range(48 * 28):
        name = f"transformer_blocks.{i // 28}.projection{i % 28}"
        targets.append(
            dict(name=name, checkpoint_prefix=name, nunchaku_op="svdq_w4a4", precision="int4", group_size=64, rank=32)
        )
    manifest["targets"] = targets

    def read():
        return layers(dict(quantization_config=json.dumps(spec)))

    assert len(read()) == 1344
    manifest["structural_patches"] = [{"op": "input_rotation"}]
    with pytest.raises(ValueError, match="rotation"):
        read()
    manifest["structural_patches"] = []
    targets[0]["precision"] = "fp4"
    with pytest.raises(ValueError, match="mixed"):
        read()


def test_switch_and_unload_staged_lora():
    import copy

    from manager_pack.qwen_image import _copy_block

    from nunchaku.lora.runtime import attach_lora, detach_lora
    from nunchaku.models.linear import SVDQW4A4Linear

    layer = SVDQW4A4Linear(128, 128, rank=32, device="cpu", torch_dtype=torch.float32)
    block = torch.nn.Sequential(layer, torch.nn.Linear(128, 128))
    slot = copy.deepcopy(block)
    down, up = torch.randn(3, 128), torch.randn(128, 3)
    layer.proj_down.data.normal_()
    layer.proj_up.data.normal_()
    original = layer.proj_down.clone(), layer.proj_up.clone()
    x = torch.randn(5, 128)
    base = block[1](x)
    for strength in (-0.5, 1.0, 0):
        for module in block:
            if strength:
                attach_lora(module, [(down, up * strength), (down, up * strength)])
            else:
                detach_lora(module)
        _copy_block(block, slot)
        assert slot[0].proj_down.shape[-1] == (48 if strength else 32)
        torch.testing.assert_close(slot[0].proj_down[:, :32], original[0])
        torch.testing.assert_close(slot[0].proj_up[:, :32], original[1])
        torch.testing.assert_close(slot[1](x), base + 2 * strength * (x @ down.T @ up.T))
        assert not any("_lora" in k for k in block.state_dict())
        if strength:
            block.double()
            assert all(t.dtype == torch.float64 for n, t in block.named_buffers() if "_lora" in n)
            block.float()
    assert not list(block.named_buffers())
