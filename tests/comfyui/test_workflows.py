"""Offline regression checks for the real Registry pack and companion API prompts."""

import json

import pytest

from .test_manager import MANAGER, ROOT

PROMPTS = ROOT / "comfyui/workflows"
TEMPLATES = MANAGER / "example_workflows"
OLD = {"NunchakuRocmDiTLoader", "NunchakuRocmLoraLoader"}
ORIGINALS = {
    "flux.1-schnell",
    "flux.2-klein-4b",
    "flux.2-klein-4b-edit",
    "flux.2-klein-4b-lora",
    "flux.2-klein-9b",
    "qwen-image",
    "qwen-image-lightning",
    "sdxl",
    "sdxl-turbo",
    "z-image-turbo",
}


def stems(directory):
    return {p.stem for p in directory.glob("*.json")}


def test_prompt_set():
    assert ORIGINALS <= stems(PROMPTS)
    if TEMPLATES.is_dir():
        assert stems(PROMPTS) == stems(TEMPLATES)


@pytest.mark.parametrize("name", sorted(stems(PROMPTS)))
def test_prompt_links_and_models(name):
    graph = json.loads((PROMPTS / (name + ".json")).read_text(encoding="utf8"))
    for node in graph.values():
        for value in node["inputs"].values():
            if isinstance(value, list):
                assert len(value) == 2 and value[0] in graph and isinstance(value[1], int)
    if not TEMPLATES.is_dir():
        pytest.skip("set QUANT_ROCM_PACK to check UI metadata")
    template = json.loads((TEMPLATES / (name + ".json")).read_text(encoding="utf8"))
    nodes = {str(n["id"]): n for n in template["nodes"]}
    for i, node in graph.items():
        assert nodes[i]["type"] == node["class_type"]
        props = nodes[i].get("properties", {})
        if nodes[i]["type"].startswith(("QuantRocm", "NunchakuRocm")):
            if name not in ORIGINALS:
                assert props["cnr_id"] == "comfyui-nunchaku-rocm"
            assert nodes[i]["type"] in OLD or nodes[i]["type"].startswith("QuantRocm")
        if name in ORIGINALS:
            continue
        models = {m["name"]: m for m in props.get("models", [])}
        for key, value in node["inputs"].items():
            if not isinstance(value, str) or not value.endswith(".safetensors") or value == "klein-amd.safetensors":
                continue
            assert models[value]["url"].startswith("https://huggingface.co/")
            directory = {
                "ckpt_name": "checkpoints",
                "vae_name": "vae",
                "lora_name": "loras",
                "control_net_name": "controlnet",
                "name": "model_patches",
                "clip_name": "text_encoders",
                "text_encoder": "text_encoders",
                "clip_name1": "text_encoders",
                "clip_name2": "text_encoders",
            }.get(key, "diffusion_models")
            assert models[value]["directory"] == directory, (value, key)
