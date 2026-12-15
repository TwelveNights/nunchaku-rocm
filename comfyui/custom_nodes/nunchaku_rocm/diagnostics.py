"""Header-only format checks. Never download or instantiate a model for diagnostics."""

import json
import sys

import folder_paths
import torch
from safetensors import safe_open


def describe(path):
    with safe_open(path, framework="pt") as f:
        meta = f.metadata() or {}
        keys = f.keys()
        if "quant_rocm" in meta:
            spec = json.loads(meta["quant_rocm"])
            return dict(
                format=spec["format"],
                group=spec["group"],
                rank=spec["rank"],
                layers=len(spec["layers"]),
                source=spec["source_sha256"],
            )
        if "quantization_config" in meta:
            spec = json.loads(meta["quantization_config"])
            return dict(
                format=spec.get("method", "unknown"),
                weight=spec.get("weight"),
                activation=spec.get("activation"),
                rank=spec.get("rank"),
                family=json.loads(meta.get("config", "{}")).get("_class_name"),
                layout=spec.get("weight_layout"),
                backend=spec.get("linear_backend"),
            )
        if "krea2_svdquant_format" in meta:
            return dict(format=meta["krea2_svdquant_format"], family="Krea 2", rank=meta.get("krea2_svdquant_rank"))
        formats = set()
        for key in keys:
            if key.endswith(".comfy_quant"):
                shape = f.get_slice(key).get_shape()
                if len(shape) != 1 or shape[0] > 65536:
                    raise ValueError(f"Invalid quantization metadata size in {key}")
                formats.add(json.loads(bytes(f.get_tensor(key).tolist())).get("format", "unknown"))
        return dict(format=sorted(formats) or meta.get("quantization", "unknown or unquantized"), tensors=len(keys))


class Diagnostics:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model_name": (folder_paths.get_filename_list("diffusion_models"),)}}

    RETURN_TYPES = ("STRING",)
    FUNCTION = "inspect"
    OUTPUT_NODE = True
    CATEGORY = "Quant ROCm/Diagnostics"
    DESCRIPTION = "Read local checkpoint headers, device memory and the live Nunchaku kernel status."

    @classmethod
    def IS_CHANGED(cls, model_name):
        # Device memory and process-wide submission counts can change between prompts.
        return float("nan")

    def inspect(self, model_name):
        path = folder_paths.get_full_path_or_raise("diffusion_models", model_name)
        info = dict(
            file=model_name,
            torch=str(torch.__version__),
            hip=torch.version.hip,
            device="CPU",
            checkpoint=describe(path),
        )
        if torch.cuda.is_available():
            import comfy.model_management as mm

            device = mm.get_torch_device()
            if device.type == "cuda":
                props = torch.cuda.get_device_properties(device)
                info.update(
                    device=props.name,
                    arch=getattr(props, "gcnArchName", None),
                    free_total_bytes=torch.cuda.mem_get_info(device),
                    allocated_bytes=torch.cuda.memory_allocated(device),
                    reserved_bytes=torch.cuda.memory_reserved(device),
                )
        mod = sys.modules.get("nunchaku.ops.triton.native.w4a4")
        info["process_kernels"] = mod.dispatch_status() if mod else "No W4A4 dispatch observed"
        attention = sys.modules.get("nunchaku.ops.dispatch")
        if attention is not None and hasattr(attention, "attention_status"):
            info["last_attention_in_context"] = attention.attention_status()
        info["memory_scope"] = "Device memory at inspection time. Kernel counts cover this process, across files."
        text = json.dumps(info, indent=2)
        return {"ui": {"text": [text]}, "result": (text,)}
