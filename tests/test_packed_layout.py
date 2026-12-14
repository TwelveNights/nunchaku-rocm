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
