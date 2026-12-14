"""Optional ComfyUI calibration node for a private, offline profiling process only."""

import hashlib
import json
import os
from pathlib import Path
import re

import folder_paths
import torch
from safetensors.torch import save_file


class Capture:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",)}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "attach"
    CATEGORY = "Quant ROCm/Quantization"

    def attach(self, model):
        out = model.clone()
        if "model_function_wrapper" in out.model_options:
            raise ValueError("Capture activations on the original model before adding wrappers")
        config = json.loads(os.environ["QUANT_ROCM_CAPTURE"])
        output = Path(config["stats"])
        source = folder_paths.get_full_path_or_raise("diffusion_models", config["model"])
        with open(source, "rb") as checkpoint:
            digest = hashlib.sha256()
            for chunk in iter(lambda: checkpoint.read(8 << 20), b""):
                digest.update(chunk)
            config["source_sha256"] = digest.hexdigest()
        config.pop("stats")  # Local absolute paths do not belong in portable metadata.
        pattern = re.compile(config["include"])
        sums, counts = {}, {}
        calls = 0

        def record(name):
            def observe(module, inputs):
                x = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
                # Uniform sampling bounds temporary reduction memory even at high resolution.
                x = x[:: max(1, (len(x) + 1023) // 1024)]
                val = x.float().square().sum(0)
                if name in sums:
                    sums[name].add_(val)
                else:
                    sums[name] = val
                counts[name] = counts.get(name, 0) + len(x)

            return observe

        def call(apply, args):
            nonlocal calls
            hooks = []
            try:
                if calls < config["calls"]:
                    for name, layer in model.model.diffusion_model.named_modules():
                        if isinstance(layer, torch.nn.Linear) and pattern.search(name):
                            hooks.append(layer.register_forward_pre_hook(record(name)))
                value = apply(args["input"], args["timestep"], **args["c"])
            finally:
                for handle in hooks:
                    handle.remove()
            calls += 1
            if calls == config["calls"]:
                if not sums:
                    raise ValueError("No matching linear layers executed")
                rms = {k: (v / counts[k]).sqrt().cpu() for k, v in sums.items()}
                temporary = output.with_suffix(output.suffix + ".tmp")
                save_file(rms, str(temporary), metadata={"calibration": json.dumps(config)})
                temporary.replace(output)
                sums.clear()
            return value

        out.set_model_unet_function_wrapper(call)
        return (out,)


NODE_CLASS_MAPPINGS = {"QuantRocmCapture": Capture}
