"""Install packed linears in native ComfyUI graphs, keeping native scheduling and conditioning."""

import json
import logging

import comfy.model_detection
import comfy.model_management as mm
import torch
from safetensors import safe_open

logger = logging.getLogger(__name__)

QWEN21 = "QwenImage21Transformer2DModel"
FLUX3 = "Flux3Transformer2DModel"
PARTS = ("qweight", "wscales", "smooth_factor", "proj_down", "proj_up")


def _name(key, family):
    if family == "ltx23":
        from .ltx import map_ltx

        return map_ltx(key)
    if family == QWEN21:
        return key.replace(".img_mlp.net.0.proj", ".img_mlp.gate_up").replace(
            ".img_mlp.net.2", ".img_mlp.out"
        )
    if family != FLUX3:
        return key
    for old, new in (
        ("mode_blocks.", "content_mode_blocks."),
        ("single_transformer_blocks.", "single_blocks."),
        ("x_embedders.", "emb_in."),
        ("context_embedder.", "txt_in."),
        ("timestep_embedder.", "time_in."),
        ("target_timestep_embedder.", "ref_time_in."),
        ("norm_out.linear.", "final_layer.image.adaLN_modulation.1."),
        ("proj_out.", "final_layer.image.linear."),
    ):
        if key.startswith(old):
            key = new + key[len(old) :]
            break
    for old, new in (
        (".attn.to_qkv", ".qkv"),
        (".attn.to_out.0", ".attn_out"),
        (".attn.norm_q.", ".norm.query_norm."),
        (".attn.norm_k.", ".norm.key_norm."),
        (".ff.linear_in", ".mlp_in"),
        (".ff.linear_out", ".mlp_out"),
        (".linear_1.", ".in_layer."),
        (".linear_2.", ".out_layer."),
    ):
        key = key.replace(old, new)
    if "stream_modulations." in key:
        key = key.replace(".linear.", ".lin.")
    return key


def _unpack_svdq(data, rank):
    from nunchaku.models.linear import SVDQW4A4Linear
    from nunchaku.ops.triton.layout import convert_svdq_linear_to_natural_layout

    n, half = data["qweight"].shape
    if data["qweight"].dtype != torch.int8 or data["wscales"].shape != (half // 32, n):
        raise ValueError("Expected signed group-64 Nunchaku W4A4 storage")
    layer = SVDQW4A4Linear(half * 2, n, rank=rank, bias="bias" in data, device="meta")
    layer.load_state_dict(
        {**data, "smooth_factor_orig": data["smooth_factor"]}, assign=True
    )
    convert_svdq_linear_to_natural_layout(layer)
    return {k: getattr(layer, k).detach() for k in data}


def _rows(data, parts):
    """Split output rows after undoing MMA packing. Inputs share smoothing and the down projection."""
    for i in range(parts):
        yield {
            key: (
                value.chunk(parts, 1 if key == "wscales" else 0)[i].contiguous()
                if key in ("qweight", "wscales", "proj_up")
                else value
            )
            for key, value in data.items()
        }


def _project(name, data, family, order):
    if family == QWEN21 and name.endswith(".attn.to_qkv"):
        for letter, tensors in zip("qkv", _rows(data, 3)):
            yield name[:-3] + letter, tensors
        return
    if name.endswith((".mlp_in", ".img_mlp.gate_up")) and order == "up_gate":
        for key, axis in (("qweight", 0), ("proj_up", 0), ("wscales", 1)):
            data[key] = torch.cat(data[key].chunk(2, axis)[::-1], axis)
    yield name, data


def _load_weights(f, metadata, mode, dtype, ltx=False):
    from nunchaku.quantization.int4 import FORMAT, PackedLinear

    kitchen = False
    if ltx:
        from .ltx import layers as ltx_layers

        family, order, group, rank = "ltx23", None, 64, 32
        names = ltx_layers(metadata)
    elif "quant_rocm" in metadata:
        recipe = json.loads(metadata["quant_rocm"])
        if recipe.get("format") != FORMAT:
            raise ValueError("Unknown Quant ROCm format revision")
        group, rank, names = recipe["group"], recipe["rank"], recipe["layers"]
        family, order = None, None
        if mode == "auto":
            mode = "w4a16"
    elif any(key.endswith(".comfy_quant") for key in f.keys()):
        from nunchaku.quantization.kitchen import read_layer

        kitchen = True
        group, family, order = 64, None, None
        names = [
            key.removesuffix(".comfy_quant")
            for key in f.keys()
            if key.endswith(".comfy_quant")
        ]
        if mode == "auto":
            mode = "w4a4"
    else:
        family = json.loads(metadata["config"])["_class_name"]
        quant = json.loads(metadata["quantization_config"])
        if family not in (QWEN21, FLUX3) or quant.get("method") != "svdquant":
            raise ValueError("Expected a Qwen 2.1 or FLUX.3 SVDQuant checkpoint")
        for kind in ("activation", "weight"):
            if quant[kind]["dtype"] != "int4" or quant[kind]["group_size"] != 64:
                raise ValueError("Only group-64 W4A4 INT4 is supported here")
        order = quant.get("swiglu_order", "up_gate")
        if order not in ("gate_up", "up_gate"):
            raise ValueError("Unsupported SwiGLU row order")
        group, rank = 64, quant["rank"]
        names = [k.removesuffix(".qweight") for k in f.keys() if k.endswith(".qweight")]
        if mode == "auto":
            mode = "w4a4"
    if not names or len(set(names)) != len(names):
        raise ValueError("Missing or duplicate packed layers")
    remaining = set(f.keys())
    layers = {}
    for source in names:
        mm.throw_exception_if_processing_interrupted()
        data = {}
        if kitchen:
            data, used = read_layer(f, source)
            remaining.difference_update(used)
        for part in PARTS:
            key = f"{source}.{part}"
            if not kitchen:
                remaining.remove(key)
                data[part] = f.get_tensor(key)
            if part != "qweight":
                if data[part].dtype not in (torch.float16, torch.bfloat16) and not (
                    kitchen and data[part].dtype == torch.float32
                ):
                    raise ValueError(f"Expected FP16/BF16 in {key}")
                data[part] = data[part].to(dtype)
        if not kitchen and data["proj_down"].shape[-1] != rank:
            raise ValueError(f"Rank mismatch in {source}")
        bias = None
        if source + ".bias" in remaining:
            if family and not ltx:
                raise ValueError("Unexpected packed SVDQuant bias")
            remaining.remove(source + ".bias")
            bias = f.get_tensor(source + ".bias").to(dtype)
        if family:
            remaining.discard(source + ".smooth_factor_orig")
            if bias is not None:
                data["bias"] = bias
            data = _unpack_svdq(data, rank)
            bias = data.pop("bias", None)
        for name, tensors in _project(_name(source, family), data, family, order):
            if name in layers:
                raise ValueError(f"Duplicate projection {name}")
            layers[name] = PackedLinear(tensors, group, mode, bias)
    dense = {}
    for key in remaining:
        tensor = f.get_tensor(key)
        if family == FLUX3 and key == "norm_out.linear.weight":
            tensor = torch.cat(tensor.chunk(2)[::-1])
        dense[_name(key, family)] = (
            tensor.to(dtype) if tensor.is_floating_point() else tensor
        )
    if family == FLUX3:
        # The conditioning branch in tonera Klein stays dense with split projections.
        for name in tuple(dense):
            if name.endswith(".attn.to_q.weight"):
                prefix = name.removesuffix("attn.to_q.weight")
                dense[prefix + "qkv.weight"] = torch.cat(
                    [dense.pop(prefix + f"attn.to_{letter}.weight") for letter in "qkv"]
                )
    return layers, dense


def _has_bias(module):
    return module.bias is not None or getattr(module, "comfy_need_lazy_init_bias", False)


def _assign_weights(dit, layers, dense):
    """Validate before assignment, including lazy ComfyUI Linear modules on Windows."""
    modules = dict(dit.named_modules())
    for name, layer in layers.items():
        target = modules.get(name)
        if not isinstance(target, torch.nn.Linear) or (
            target.out_features, target.in_features
        ) != (layer.out_features, layer.in_features):
            raise ValueError(f"Projection mismatch for native {name}")
        packed_bias = getattr(getattr(layer, "kernel", layer), "bias", None)
        if _has_bias(target) != (packed_bias is not None):
            raise ValueError(f"Bias mismatch for {name}")
        parent, _, child = name.rpartition(".")
        modules[parent]._modules[child] = layer

    state = dit.state_dict()
    packed_keys = {
        name + "." + key for name, layer in layers.items() for key in layer.state_dict()
    }
    expected = set(state) - packed_keys
    for name, module in dit.named_modules():
        if isinstance(module, torch.nn.Linear) and module.weight is None:
            # AIMDO defers allocation. These keys are absent from state_dict until assignment.
            key = name + ".weight"
            expected.add(key)
            if key in dense and dense[key].shape != (module.out_features, module.in_features):
                raise ValueError(f"Dense projection mismatch for {name}")
            if _has_bias(module):
                expected.add(name + ".bias")
                if name + ".bias" in dense and dense[name + ".bias"].shape != (module.out_features,):
                    raise ValueError(f"Dense bias mismatch for {name}")
    if set(dense) != expected:
        raise ValueError(
            f"Checkpoint does not match native model: {sorted(set(dense) ^ expected)[:8]}"
        )
    dit.load_state_dict({**state, **dense}, assign=True)
    dit.requires_grad_(False).eval()
    if any(t.is_meta for t in [*dit.parameters(), *dit.buffers()]):
        raise ValueError("Uninitialized tensors in native model")


def load_native(path, mode="auto", dtype=torch.bfloat16, *, ltx_checkpoint=None):
    from .nodes import NunchakuModelPatcher, prepare_windows_driver

    with safe_open(path, framework="pt") as f:
        metadata = f.metadata() or {}
        if mode == "w4a4" or (mode == "auto" and "quant_rocm" not in metadata):
            prepare_windows_driver()
        layers, dense = _load_weights(
            f, metadata, mode, dtype, ltx=ltx_checkpoint is not None
        )
    if ltx_checkpoint is not None:
        from .ltx import connectors

        extra, metadata = connectors(ltx_checkpoint, dtype)
        if extra.keys() & dense.keys():
            raise ValueError("LTX-2.3 checkpoint already contains connectors")
        dense.update(extra)
    shapes = {
        **dense,
        **{
            name + ".weight": torch.empty(
                layer.out_features, layer.in_features, device="meta", dtype=dtype
            )
            for name, layer in layers.items()
        },
    }
    config = comfy.model_detection.model_config_from_unet(shapes, "", metadata=metadata)
    if config is None:
        raise ValueError(
            "Unknown native model architecture. Update ComfyUI and use a standalone diffusion model."
        )
    config.set_inference_dtype(dtype, None)
    config.custom_operations = None
    dense = config.process_unet_state_dict(dense)
    model = config.get_model(shapes, "", device=torch.device("meta"))
    model.device = torch.device("cpu")
    dit = model.diffusion_model
    _assign_weights(dit, layers, dense)
    logger.info(
        "Quant ROCm loaded %d packed projections into %s (%s)",
        len(layers),
        type(dit).__name__,
        next(iter(layers.values())).mode,
    )
    return NunchakuModelPatcher(
        model,
        load_device=mm.get_torch_device(),
        offload_device=mm.unet_offload_device(),
    )
