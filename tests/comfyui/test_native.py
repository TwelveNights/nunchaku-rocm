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
