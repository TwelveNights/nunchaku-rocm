"""Experimental LTX-2.3 distilled 1.1 adapter. ComfyUI owns AV sampling and connectors."""

import json

import folder_paths
import torch
from safetensors import safe_open

NAMES = {
    "proj_in": "patchify_proj",
    "time_embed": "adaln_single",
    "prompt_adaln": "prompt_adaln_single",
    "audio_proj_in": "audio_patchify_proj",
    "audio_time_embed": "audio_adaln_single",
    "audio_prompt_adaln": "audio_prompt_adaln_single",
    "av_cross_attn_audio_scale_shift": "av_ca_audio_scale_shift_adaln_single",
    "av_cross_attn_video_scale_shift": "av_ca_video_scale_shift_adaln_single",
    "av_cross_attn_video_a2v_gate": "av_ca_a2v_gate_adaln_single",
    "av_cross_attn_audio_v2a_gate": "av_ca_v2a_gate_adaln_single",
    "norm_k": "k_norm",
    "norm_q": "q_norm",
    "audio_a2v_cross_attn_scale_shift_table": "scale_shift_table_a2v_ca_audio",
    "video_a2v_cross_attn_scale_shift_table": "scale_shift_table_a2v_ca_video",
}


def map_ltx(key):
    return ".".join(NAMES.get(part, part) for part in key.split("."))


def layers(metadata):
    spec = json.loads(metadata.get("quantization_config", "{}"))
    manifest = spec.get("runtime_manifest", {})
    if (
        manifest.get("schema") != "nunchaku_lite.runtime_manifest"
        or manifest.get("nunchaku_format_version") != 1
        or manifest.get("structural_patches")
        or spec.get("input_rotation")
        or manifest.get("component") != "transformer"
        or spec.get("method") != "svdquant"
        or spec.get("rank") != 32
        or spec.get("weight", {}).get("dtype") != "int4"
        or spec["weight"].get("group_size") != 64
        or spec.get("activation", {}).get("dtype") != "int4"
    ):
        raise ValueError(
            "Expected LTX-2.3 Nunchaku Lite rank-32 W4A4 without rotation or structural patches"
        )
    targets = manifest.get("targets", [])
    names = []
    for t in targets:
        if (
            t.get("nunchaku_op") != "svdq_w4a4"
            or t.get("precision") != "int4"
            or t.get("group_size") != 64
            or t.get("rank") != 32
            or t.get("name") != t.get("checkpoint_prefix")
            or t.get("op_options", {}).get("outer_scale_splits")
        ):
            raise ValueError("Unsupported mixed Nunchaku Lite target")
        names.append(t["checkpoint_prefix"])
    if len(set(names)) != 48 * 28 or len(names) != len(set(names)):
        raise ValueError("Expected 48 LTX-2.3 blocks with 28 packed projections each")
    return names


def connectors(path, dtype):
    """Select 258 connector tensors without loading the full-precision transformer."""
    with safe_open(path, framework="pt") as donor:
        config = json.loads((donor.metadata() or {}).get("config", "{}")).get(
            "transformer", {}
        )
        if (
            config.get("num_layers") != 48
            or config.get("connector_num_layers") != 8
            or not config.get("cross_attention_adaln")
            or config.get("rope_type") != "split"
            or not config.get("apply_gated_attention")
        ):
            raise ValueError(
                "Select the matching native LTX-2.3 distilled 1.1 checkpoint with its embedding connectors"
            )
        dense = {}
        for key in donor.keys():
            if key.startswith(
                (
                    "model.diffusion_model.video_embeddings_connector.",
                    "model.diffusion_model.audio_embeddings_connector.",
                )
            ):
                value = donor.get_tensor(key)
                if value.dtype not in (torch.bfloat16, torch.float16, torch.float32):
                    raise ValueError("Expected dense LTX-2.3 connectors")
                dense[key.removeprefix("model.diffusion_model.")] = value.to(dtype)
    if len(dense) != 258:
        raise ValueError("LTX-2.3 needs both complete audio and video connectors")
    fields = (
        "connector_num_layers",
        "connector_attention_head_dim",
        "connector_num_attention_heads",
        "audio_connector_attention_head_dim",
        "audio_connector_num_attention_heads",
        "connector_apply_gated_attention",
        "apply_gated_attention",
        "caption_proj_before_connector",
        "caption_projection_first_linear",
        "cross_attention_adaln",
        "causal_temporal_positioning",
        "use_middle_indices_grid",
        "rope_type",
        "frequencies_precision",
        "av_ca_timestep_scale_multiplier",
    )
    return dense, {
        "config": json.dumps({"transformer": {k: config[k] for k in fields}})
    }


class LTXLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_name": (folder_paths.get_filename_list("diffusion_models"),),
                "ckpt_name": (folder_paths.get_filename_list("checkpoints"),),
            }
        }

    CATEGORY = "Quant ROCm/Model Loaders"
    RETURN_TYPES = ("MODEL", "VAE")
    FUNCTION = "load"
    DESCRIPTION = "Experimental. LTX-2.3 distilled 1.1 Lite INT4 transformer with the matching native checkpoint's audio and video connectors."

    def load(self, model_name, ckpt_name):
        from .native import load_native

        import comfy.sd

        path = folder_paths.get_full_path_or_raise("checkpoints", ckpt_name)
        model = load_native(
            folder_paths.get_full_path_or_raise("diffusion_models", model_name),
            "w4a4",
            ltx_checkpoint=path,
        )
        # The standard checkpoint loader would also materialize the original dense DiT.
        with safe_open(path, framework="pt") as donor:
            weights = {
                k.removeprefix("vae."): donor.get_tensor(k)
                for k in donor.keys() if k.startswith("vae.")
            }
            if not weights:
                raise ValueError("Missing LTX-2.3 video VAE in the companion checkpoint")
            vae = comfy.sd.VAE(sd=weights, metadata=donor.metadata())
            vae.throw_exception_if_invalid()
        return model, vae
