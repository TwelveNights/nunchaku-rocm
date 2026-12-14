import os
import sys
from types import SimpleNamespace

import pytest
import torch
from diffusers import utils
from diffusers.quantizers.auto import AUTO_QUANTIZER_MAPPING
from diffusers.utils import constants

from nunchaku import diffusers_lite


def test_lite_local_provider():
    before = AUTO_QUANTIZER_MAPPING.copy()
    environment = dict(os.environ)
    policy = constants.DIFFUSERS_TRUST_REMOTE_KERNELS
    available = utils.is_kernels_available
    package = sys.modules.get("kernels")
    with pytest.raises(RuntimeError, match="cancelled"), diffusers_lite.enabled():
        cls = AUTO_QUANTIZER_MAPPING["nunchaku_lite"]
        assert cls is not before["nunchaku_lite"]
        with diffusers_lite.enabled():
            assert AUTO_QUANTIZER_MAPPING["nunchaku_lite"] is cls
        assert constants.DIFFUSERS_TRUST_REMOTE_KERNELS is policy
        assert utils.is_kernels_available is available
        assert sys.modules.get("kernels") is package
        assert environment == dict(os.environ)
        model = torch.nn.Sequential(torch.nn.Linear(128, 128, device="meta"))
        config = {"svdq_w4a4": {"targets": ["0"], "precision": "int4", "group_size": 64, "rank": 32}}
        quantizer = cls(SimpleNamespace(compute_dtype=torch.bfloat16, pre_quantized=True, to_dict=lambda: config))
        quantizer._process_model_before_weight_loading(model)
        assert model[0].qweight.shape == (128, 64)
        with pytest.raises(ImportError, match="No local"):
            diffusers_lite._local_kernel("unrelated")
        raise RuntimeError("cancelled")
    assert AUTO_QUANTIZER_MAPPING == before
