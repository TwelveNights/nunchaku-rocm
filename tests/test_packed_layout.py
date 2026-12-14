import pytest
import torch

from nunchaku.lora.flux.packer import NunchakuWeightPacker
from nunchaku.ops.triton.layout import unpack_weight_packed_nibbles


@pytest.mark.parametrize("n,k", [(128, 128), (256, 256), (384, 512), (1024, 1536)])
def test_direct_packed_conversion(n, k):
    values = torch.randint(0, 16, (n, k), dtype=torch.int32)
    packed = NunchakuWeightPacker(bits=4).pack_weight(values)
    result = unpack_weight_packed_nibbles(packed, n, k)
    assert result.dtype == torch.uint8 and result.is_contiguous()
    assert torch.equal(result & 15, values[:, ::2])
    assert torch.equal(result >> 4, values[:, 1::2])


def test_scoped_kernel_override(monkeypatch):
    import pytest

    from nunchaku.ops.triton.native import w4a4

    monkeypatch.setenv("NUNCHAKU_NATIVE_GEMM", "0")
    with pytest.raises(InterruptedError):
        with w4a4.override("force"):
            assert w4a4.mode() == "force"
            with w4a4.override("auto"):
                assert w4a4.mode() == "auto"
            assert w4a4.mode() == "force"
            raise InterruptedError
    assert w4a4.dispatch_status()["policy"] == "off"


def test_shared_rotary_batch():
    from nunchaku.models.embeddings import batch_rotemb
    from nunchaku.models.transformers.transformer_flux2 import _pack_rotary_emb

    # Different text and image lengths and non-square 1216 x 832 image tokens.
    positions = torch.arange(19 + 76 * 52, dtype=torch.float32).unsqueeze(-1).expand(-1, 128)
    for span in (slice(None, 19), slice(19, None), slice(None)):
        freq = (positions[span].cos(), positions[span].sin())
        single = _pack_rotary_emb(freq)
        assert batch_rotemb(single, 1) is single
        actual = _pack_rotary_emb(freq, batch=2)
        assert actual.is_contiguous()
        torch.testing.assert_close(actual, torch.cat([single, single]))
