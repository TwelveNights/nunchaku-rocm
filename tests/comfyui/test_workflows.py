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


@pytest.mark.parametrize(
    "variant,method,images,steps",
    [
        ("lightning", None, ["image"], 4),
        ("2509", "index", ["image1"], 20),
        ("2511-single", "index_timestep_zero", ["image1"], 4),
        ("2511-lightning", "index_timestep_zero", ["image1", "image2"], 4),
        ("2511-two-references", "index_timestep_zero", ["image1", "image2"], 30),
    ],
)
def test_qwen_edit_conditioning(variant, method, images, steps):
    graph = json.loads((PROMPTS / f"qwen-edit-{variant}.json").read_text(encoding="utf8"))
    sampler = next(n["inputs"] for n in graph.values() if n["class_type"] == "KSampler")
    assert sampler["steps"] == steps
    for branch in ("positive", "negative"):
        node = graph[sampler[branch][0]]
        if method:
            assert node["class_type"] == "FluxKontextMultiReferenceLatentMethod"
            assert node["inputs"]["reference_latents_method"] == method
            node = graph[node["inputs"]["conditioning"][0]]
        assert node["class_type"] == ("TextEncodeQwenImageEditPlus" if method else "TextEncodeQwenImageEdit")
        inputs = node["inputs"]
        assert sorted(k for k in inputs if k.startswith("image")) == images
        assert len({inputs[k][0] for k in images}) == len(images)
        assert all(graph[inputs[k][0]]["class_type"] == "LoadImage" for k in images)
        assert graph[inputs["vae"][0]]["inputs"]["vae_name"] == "qwen_image_vae.safetensors"


def test_schnell_fp8_only_changes_t5():
    original = json.loads((PROMPTS / "flux.1-schnell.json").read_text(encoding="utf8"))
    alternate = json.loads((PROMPTS / "flux.1-schnell-fp8-t5.json").read_text(encoding="utf8"))
    clip = next(n["inputs"] for n in original.values() if n["class_type"] == "DualCLIPLoader")
    clip["clip_name2"] = "t5xxl_fp8_e4m3fn_scaled.safetensors"
    assert alternate == original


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
            if not isinstance(value, str) or not value.endswith(".safetensors"):
                continue
            if value.endswith("-amd.safetensors"):
                assert node["class_type"] == "QuantRocmLoader"
                assert name + ".safetensors" == value and value not in models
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
