"""CPU checks for private benchmark helpers."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "comfyui/scripts"))


def test_benchmark_graphs(scripts):
    from run_suite import PROMPTS, WORKLOADS, configure

    for name in WORKLOADS:
        data = (PROMPTS / f"{name}.json").read_text(encoding="utf8")
        graph = json.loads(data)
        for mode in ("low", "default", "high"):
            configure(graph, mode)
            assert graph == json.loads(data)
        configure(graph, "reserve")
        assert graph["1"]["inputs"]["cpu_offload"] == "enable"
        assert any(n["class_type"] == "VAEDecodeTiled" for n in graph.values())
        for node in graph.values():
            if node["class_type"] in ("CLIPLoader", "DualCLIPLoader"):
                assert node["inputs"]["device"] == "cpu"


def test_image_measurements(scripts, tmp_path):
    from check_outputs import compare

    before, after, mask = [tmp_path / (n + ".png") for n in ("before", "after", "mask")]
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    Image.fromarray(rgb).save(before)
    rgb[20:44, 20:44] = 255
    Image.fromarray(rgb).save(after)
    Image.fromarray(np.dstack((rgb, 255 - rgb[..., 0]))).save(mask)
    assert compare(before, before)["ssim_y"] == pytest.approx(1)
    scores = compare(before, after, control=after, mask=mask)
    assert scores["mae_inside"] == 1 and scores["mae_outside"] == 0
    assert scores["edge_coverage_sample"] == 1 and scores["ssim_y"] < 1
    with pytest.raises(ValueError, match="nonuniform"):
        compare(before, after, control=before)
