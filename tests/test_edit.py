import pytest
import torch

from nunchaku.models.transformers.transformer_qwenimage import NunchakuQwenImageTransformerBlock as Block


@pytest.mark.parametrize("offset", [0, 1])
def test_split_modulation_and_gate(offset):
    block = Block.__new__(Block)
    torch.nn.Module.__init__(block)
    block.scale_shift = offset
    # Two target images followed by the two zero-time conditions, two references each.
    x = torch.arange(2 * 14 * 4, dtype=torch.float32).reshape(2, 14, 4)
    params = torch.arange(48, dtype=torch.float32).reshape(4, 12)
    mod, gate = block._modulate(x, params, 5)
    out = block._gated_update(x, mod, gate, 5)
    for i in range(x.shape[1]):
        shift, scale, gain = (params[:2] if i < 5 else params[2:]).chunk(3, -1)
        torch.testing.assert_close(out[:, i], x[:, i] + gain * (x[:, i] * (scale + offset) + shift))
    with pytest.raises(ValueError):
        block._modulate(x, params[:2], 5)


def test_klein_cached_attention_matches_causal_reference():
    from diffusers.models.transformers.transformer_flux2 import Flux2KVLayerCache

    from nunchaku.models.transformers.transformer_flux2 import _attention

    qkv = torch.randn(3, 2, 11, 32)
    cache = Flux2KVLayerCache()
    out = _attention(*qkv, 2, 16, kv_cache=cache, kv_cache_mode="extract", num_txt_tokens=2, num_ref_tokens=4)
    mask = torch.ones(11, 11, dtype=torch.bool)
    mask[2:6] = False
    mask[2:6, 2:6] = True
    expected = _attention(*qkv, 2, 16, attention_mask=mask)
    torch.testing.assert_close(out, expected)
    keep = [0, 1, *range(6, 11)]
    qkv[:, :, 2:6].zero_()
    reused = _attention(*qkv[:, :, keep], 2, 16, kv_cache=cache, kv_cache_mode="cached", num_txt_tokens=2)
    torch.testing.assert_close(reused, expected[:, keep])
