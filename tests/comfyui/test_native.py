import torch

from .test_manager import pack  # noqa: F401


def test_normalization_and_splits(pack):
    from manager_pack.native import FLUX3, QWEN21, _name, _project

    assert _name("mode_blocks.image.2.attn.to_qkv", FLUX3) == "content_mode_blocks.image.2.qkv"
    assert _name("single_transformer_blocks.0.ff.linear_in", FLUX3) == "single_blocks.0.mlp_in"
    assert _name("txt_mode_blocks.1.attn.norm_q.weight", FLUX3) == "txt_mode_blocks.1.norm.query_norm.weight"
    data = {"qweight": torch.arange(12).view(6, 2), "wscales": torch.arange(6).view(1, 6),
            "proj_up":torch.arange(6).view(6,1), "proj_down":torch.ones(4,1)}
    parts = dict(_project("x.attn.to_qkv", data, QWEN21, "up_gate"))
    assert list(parts) == ["x.attn.to_q", "x.attn.to_k", "x.attn.to_v"]
    assert parts["x.attn.to_k"]["wscales"].tolist() == [[2, 3]]
    assert parts["x.attn.to_v"]["proj_down"] is data["proj_down"]
    _, swapped = next(_project("x.mlp_in", data, FLUX3, "up_gate"))
    assert swapped["wscales"].tolist() == [[3, 4, 5, 0, 1, 2]]
    assert swapped["proj_up"].flatten().tolist() == [3, 4, 5, 0, 1, 2]


def test_streamed_blocks_are_hidden_and_restored(pack, monkeypatch):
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


def test_sdxl_control_order(pack):
    from manager_pack.sdxl import control_kwargs
    from types import SimpleNamespace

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


def test_z_control_and_interrupted_cleanup(pack):
    import pytest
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
