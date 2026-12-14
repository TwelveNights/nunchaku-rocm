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
