import pytest
import torch

from nunchaku.lora.runtime import _split_pairs, attach_lora, detach_lora
from nunchaku.models.transformers.utils import add_control


def test_control_prefix_preserves_reference_and_text():
    states = torch.zeros(2, 9, 8)
    residuals = [None, torch.ones(1, 3, 8)]
    out = add_control(states, residuals, 1, 2)
    assert out[:, 2:5].eq(1).all()
    assert not out[:, :2].any() and not out[:, 5:].any()
    assert not states.any()
    assert add_control(states, residuals, 0) is states
    with pytest.raises(ValueError):
        add_control(states, residuals, 1, 8)


def test_peft_alpha_and_negative_strength():
    k = "base_model.model.transformer.transformer_blocks.1.attn.to_q"
    a, b = torch.randn(2, 4), torch.randn(6, 2)
    scheme, pairs = _split_pairs({k + ".lora_A.default.weight": a, k + ".lora_B.default.weight": b,
                                   k + ".alpha": torch.tensor(1.)})
    assert scheme == "diffusers" and len(pairs) == 1
    w = pairs["transformer.transformer_blocks.1.attn.to_q"]
    assert w.scale == 0.5
    model, x = torch.nn.Linear(4,6), torch.randn(4,4)
    base = model(x)
    for _ in range(2):
        attach_lora(model, [(a, -w.scale*b)])
        torch.testing.assert_close(model(x), base - 0.5 * x @ a.T @ b.T)
    detach_lora(model)
    torch.testing.assert_close(model(x), base)
    with pytest.raises(ValueError, match="DoRA"):
        _split_pairs({k + ".dora_scale": b})


def test_optional_attention_never_drops_mask(monkeypatch):
    from nunchaku.ops.dispatch import attention_status, scaled_dot_product_attention

    q = torch.randn(1, 2, 8, 128)
    mask = torch.tensor([True, False] * 4).view(1, 1, 1, 8)
    expected = torch.nn.functional.scaled_dot_product_attention(q, q, q, attn_mask=mask)
    for policy in ("auto", "triton", "sage", "sdpa"):
        monkeypatch.setenv("NUNCHAKU_ATTENTION", policy)
        torch.testing.assert_close(scaled_dot_product_attention(q, q, q, mask), expected)
        assert attention_status()[0] == "sdpa"
    monkeypatch.setenv("NUNCHAKU_ATTENTION", "invalid")
    with pytest.raises(ValueError, match="NUNCHAKU_ATTENTION"):
        scaled_dot_product_attention(q, q, q)
