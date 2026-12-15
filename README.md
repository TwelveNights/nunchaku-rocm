# Quant ROCm – AMD Quantization & Acceleration

**[nunchaku-rocm 2.0.0](https://pypi.org/project/nunchaku-rocm/2.0.0/)**
Run low-bit image generation and editing on AMD Radeon and Instinct. Create calibrated INT4 checkpoints offline on Linux ROCm. The Python distribution remains `nunchaku-rocm` and the Python import remains `nunchaku`.

**ComfyUI users** can start with the [Quant ROCm node pack](https://github.com/TwelveNights/ComfyUI-nunchaku-rocm), formerly Nunchaku (ROCm). Update the original installation in place. For a local build follow [installation and testing](https://github.com/TwelveNights/nunchaku-rocm/blob/v2.0.0/comfyui/README.md). Install one copy.

[Models and hardware](https://github.com/TwelveNights/nunchaku-rocm/blob/v2.0.0/docs/quant-rocm/status.md) · [Create INT4](https://github.com/TwelveNights/nunchaku-rocm/blob/v2.0.0/docs/quant-rocm/calibration.md) · [Benchmarks and visual comparisons](https://github.com/TwelveNights/nunchaku-rocm/blob/v2.0.0/docs/quant-rocm/benchmarks.md) · [Changes](https://github.com/TwelveNights/nunchaku-rocm/blob/v2.0.0/CHANGELOG.md)

![Klein 4B results on Instinct, with BF16 and two calibrated INT4 execution modes](https://raw.githubusercontent.com/TwelveNights/nunchaku-rocm/v2.0.0/docs/quant-rocm/klein.jpg)

The same 4B BF16 model went from 7.75 GB to a 2.44 GB rank-32 INT4 file. The measured MI300X example used less peak device memory and ran slower than BF16. The sign, fur and background can change. Check your own prompts before choosing a format.

## Install

Start from a working AMD PyTorch, torchvision and Triton environment. Python 3.12 was used for validation. Use the same interpreter for all commands. The package shares an import namespace with upstream Nunchaku. Keep the two in separate environments. ROCm builds expose accelerators through `torch.cuda`.

```sh
python -c "import torch, torchvision, triton; print(torch.__version__, torch.version.hip, triton.__version__); print(torch.cuda.get_device_properties(0))"
```

For Diffusers, install into the prepared ROCm environment. Check the dry run first. If pip proposes replacing GPU packages, use the constraints procedure below.

```sh
python -m pip install --dry-run nunchaku-rocm==2.0.0
python -m pip install nunchaku-rocm==2.0.0
python -m pip check
```

For ComfyUI, use the [paired release files](https://github.com/TwelveNights/ComfyUI-nunchaku-rocm/releases/tag/v2.0.0) or build from both repositories as shown below.

### Build from source

From this checkout with the standalone pack alongside it, create an audited local source archive, Python wheel and node ZIP. The output directory must be empty. The standalone preflight helper can produce constraints protecting the existing GPU stack.

```sh
python comfyui/scripts/build_local.py --out ../quant-rocm-dist
(cd ../quant-rocm-dist && sha256sum -c SHA256SUMS)
python ../ComfyUI-nunchaku-rocm/preflight.py --constraints ../quant-rocm-pins.txt
python -m pip install -c ../quant-rocm-pins.txt ../quant-rocm-dist/nunchaku_rocm-2.0.0-py3-none-any.whl
python -m pip check
```

The build uses [uv](https://docs.astral.sh/uv/). For development install `-e .` under those same constraints. Resolve environment conflicts before proceeding. This version targets Diffusers 0.43 or newer. We observed a missing `patch_scale_key` on an older Diffusers installation. Quark, DeepCompressor, AITER and SageAttention are optional. For Windows use the [portable instructions](https://github.com/TwelveNights/ComfyUI-nunchaku-rocm/blob/main/docs/installation.md).

## Diffusers

Use the familiar model classes. The following example accesses public model repositories. Review the model terms and supply local paths to use an offline cache.

```python
import torch
from diffusers import Flux2KleinPipeline
from nunchaku import NunchakuFlux2Transformer2DModel

transformer = NunchakuFlux2Transformer2DModel.from_pretrained(
    "tonera/FLUX.2-klein-4B-Nunchaku/svdq-int4_r32-FLUX.2-klein-4B-Nunchaku.safetensors",
    torch_dtype=torch.bfloat16,
)
pipe = Flux2KleinPipeline.from_pretrained(
    "black-forest-labs/FLUX.2-klein-4B",
    transformer=transformer,
    torch_dtype=torch.bfloat16,
)
pipe.enable_model_cpu_offload()
image = pipe(
    "A cat holding a sign that says hello world",
    num_inference_steps=4,
    height=1024,
    width=1024,
    generator=torch.Generator().manual_seed(0),
).images[0]
image.save("klein-int4.png")
```

The package also provides `NunchakuFluxTransformer2DModelV2`, `NunchakuQwenImageTransformer2DModel`, `NunchakuZImageTransformer2DModel` and the SDXL UNet. See [Diffusers examples](https://github.com/TwelveNights/nunchaku-rocm/tree/v2.0.0/examples/v1/). The newer FLUX.3, Qwen 2.1 and local exports in this release use **native ComfyUI** models. The legacy Diffusers offload API remains available.

For [LTX-2.3 Lite](https://huggingface.co/lite-infer/LTX-2.3-Distilled-v1.1-Diffusers-nunchaku-lite-int4), load in a dedicated process with the appropriate video dependencies. The temporary registration selects local kernels for Lite layers. Existing callers can still use `nunchaku.diffusers_lite.enable()` for the process lifetime.

```python
import torch
from diffusers import LTX2Pipeline
from nunchaku import diffusers_lite

with diffusers_lite.enabled():
    pipe = LTX2Pipeline.from_pretrained(
        "lite-infer/LTX-2.3-Distilled-v1.1-Diffusers-nunchaku-lite-int4",
        torch_dtype=torch.bfloat16,
    )
```

## Execution and tuning

The backend converts standard Nunchaku register packing to natural layout when loading. Eligible RDNA3 W4A4 layers use a HIP kernel built by hipRTC with native INT4 WMMA. Other targets can use Triton, which widens integer operands to INT8 for the dot product. AWQ layers, floating-point projections, low-rank updates and W4A16 references have different costs. An INT4 filename alone says nothing about the instructions a device actually executed.

- Use `NUNCHAKU_NATIVE_GEMM=0` to isolate Triton, `auto` for normal operation or `1` for a forced diagnostic on compatible gfx11. Inspect actual submissions and fallback reasons with the ComfyUI diagnostic node or `nunchaku.ops.triton.native.w4a4.dispatch_status()`.
- `NUNCHAKU_ATTENTION=auto` uses Triton for eligible unmasked inputs. Compare `sdpa`, `triton` and optional `sage` in separate processes. Masks and incompatible shapes go through PyTorch. Other ComfyUI models have their own dispatch.
- First use can compile or tune kernels. Reuse `TRITON_CACHE_DIR` and `NUNCHAKU_CACHE_DIR` within compatible installations. See [kernel details](https://github.com/TwelveNights/nunchaku-rocm/blob/v2.0.0/nunchaku/ops/triton/README.md). Keep overrides local to the launching shell.

## Credits and license

Independent AMD derivative of [Nunchaku](https://github.com/nunchaku-ai/nunchaku) by MIT HAN Lab and collaborators, based on [SVDQuant](https://arxiv.org/abs/2411.05007). See [Apache 2.0](https://github.com/TwelveNights/nunchaku-rocm/blob/v2.0.0/LICENCE.txt), [NOTICE](https://github.com/TwelveNights/nunchaku-rocm/blob/v2.0.0/NOTICE) and the preserved [upstream README](https://github.com/TwelveNights/nunchaku-rocm/blob/v2.0.0/README_upstream.md). Third-party applications, optional optimizers and models carry separate licenses. These artifacts contain no model weights.
