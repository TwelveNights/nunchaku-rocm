# Create a portable INT4 diffusion model on Linux ROCm

Start with FLUX.2 Klein 4B. This path learns from the inputs of the actual denoiser, writes a standalone safetensors file, and reloads it with the **Quant ROCm · Calibrated INT4 Loader**. Keep it in an isolated Python environment with the same ROCm PyTorch, ComfyUI, node pack and backend as the inference test. For this recipe neither a CUDA extension nor a separate quantizer package is needed.

## Inputs

Use a private copy of ComfyUI with the [local pair installed](../../comfyui/README.md). Run commands from the backend source root. Use ComfyUI's Python throughout. Get the [BF16 model](https://huggingface.co/Comfy-Org/vae-text-encorder-for-flux-klein-4b/tree/5f526678002e43af5551dadb73ce2e8c91b43afe/split_files/diffusion_models) under its terms and the Qwen3 4B text encoder and FLUX.2 VAE from the [Klein template](../../comfyui/workflows/flux.2-klein-4b.json). Provide local caches, including tokenizers. Use `--extra-model-paths /absolute/path/to/paths.yaml` with the capture and runner scripts for external model directories.

```sh
C=/absolute/path/to/ComfyUI
D="$C/models/diffusion_models"
SRC=flux-2-klein-4b.safetensors
export HF_HUB_OFFLINE=1
python -m nunchaku.quantization inspect "$D/$SRC"
python comfyui/scripts/calibrate.py --comfy "$C" \
  --workflow comfyui/workflows/flux.2-klein-4b.json --model "$SRC" \
  --calls 4 --seed 0 --include '^(double_blocks|single_blocks)\..*(qkv|proj|mlp\.[02]|linear[12])$' \
  --stats klein.stats
python -m nunchaku.quantization export "$D/$SRC" klein.stats "$D/klein-amd.safetensors" \
  --device cuda --group 64 --rank 32 --rows 256 --seed 0
python -m nunchaku.quantization inspect "$D/klein-amd.safetensors"
python comfyui/scripts/run_workflows.py --comfy "$C" --runs 6 --out results \
  --log klein.log comfyui/workflows/klein-amd.json
python comfyui/scripts/check_outputs.py klein.images/source-run1.png results/klein-amd-run1.png
```

On ROCm, PyTorch spells the accelerator `cuda`. Check `torch.version.hip` before running. The capture script substitutes a native UNETLoader for node 1, adds a temporary model wrapper and launches a private ComfyUI process. It removes hooks even if interrupted. The example uses the prompt “A cat holding a sign that says hello world, photo”, seed 0, 1024², Euler, Flux2Scheduler and four model calls. Use `--prompt` to replace nonempty CLIPTextEncode or CLIPTextEncodeSDXL strings, or edit a copy of the API prompt. One graph supplies the calibration set. Pick a representative input and check other seeds and prompts afterwards. Keep local prompts private. The graph and seed are embedded in the stats and final metadata.

## Export a full SDXL fine-tune

Use an original FP16 safetensors checkpoint with native `model.diffusion_model.` names and standard epsilon prediction. The recipes below use the same standalone `clip_l.safetensors`, `clip_g.safetensors` and `sdxl_vae.safetensors` on both runs. The checkpoint's embedded encoders and VAE are outside the comparison. Save the chosen original in the diffusion model directory for this UNETLoader procedure, or expose its directory through extra model paths. Keep the original intact. Check [pinned inputs and SHA-256](sdxl-inputs.json) and the upstream terms.

| Original                                                                                       | Workflow name                  | Sampler, schedule, steps and CFG |
| ---------------------------------------------------------------------------------------------- | ------------------------------ | -------------------------------- |
| [RealVisXL V5.0 Lightning FP16](https://huggingface.co/SG161222/RealVisXL_V5.0_Lightning)      | `sdxl-realvisxl-lightning-amd` | DPM++ SDE, Karras, 5, 1.5        |
| [Juggernaut XL v9 RunDiffusion Photo v2](https://huggingface.co/RunDiffusion/Juggernaut-XL-v9) | `sdxl-juggernaut-xl-amd`       | DPM++ 2M, Karras, 30, 5          |
| [Animagine XL 3.1](https://huggingface.co/cagliostrolab/animagine-xl-3.1)                      | `sdxl-animagine-xl-amd`        | Euler ancestral, normal, 25, 6   |

Set `C`, `D` and `HF_HUB_OFFLINE` as in the Klein recipe. Select a row by workflow name. This example checks the full input digest before capture. It uses a separate stats path, output file and ComfyUI process for each model.

```sh
WF=sdxl-realvisxl-lightning-amd
SRC=$(python -c 'import json,sys; print(json.load(open("docs/quant-rocm/sdxl-inputs.json"))[sys.argv[1]]["path"])' "$WF")
DIGEST=$(python -c 'import json,sys; print(json.load(open("docs/quant-rocm/sdxl-inputs.json"))[sys.argv[1]]["sha256"])' "$WF")
printf '%s  %s\n' "$DIGEST" "$D/$SRC" | sha256sum -c - || exit 1
python comfyui/scripts/calibrate.py --comfy "$C" --model "$SRC" --calls 4 --seed 0 \
  --include '\.transformer_blocks\.[0-9]+\.(attn[12]|ff)\.' \
  --workflow "comfyui/workflows/$WF.json" --stats "$WF.stats"
python -m nunchaku.quantization export "$D/$SRC" "$WF.stats" "$D/$WF.safetensors" \
  --sdxl --device cuda --group 64 --rank 32 --seed 0
python comfyui/scripts/run_workflows.py --comfy "$C" --runs 1 --out "$WF" "comfyui/workflows/$WF.json"
python comfyui/scripts/check_outputs.py "$WF.images/source-run1.png" "$WF/$WF-run1.png"
```

`--sdxl` checks the input, conditioning and cross-attention dimensions and rejects explicit velocity and EDM markers. It strips the UNet prefix during export. It records the original file digest and excludes the full checkpoint's thumbnails, merge history, unrelated weights and stale hashes. Retain the original license and credit. The recipe targets the 700 attention and feed-forward linear layers in the inspected models. Convolutions and unselected tensors stay dense. The output is a private **diffusion model** for the calibrated loader. The template expects the exact `$WF.safetensors` name. These cases do not validate arbitrary merged checkpoints, alternative prediction types, VAE variants or LoRA merging on the packed model.

## Bounds and recovery

- The capture stores per-channel sums over at most 1,024 tokens per layer call. The count is a denoiser-call limit, which can differ from sampler steps under guidance. Reduce `--calls` for shorter graphs. Capture needs room for the original model. Use a fresh stats path on retry.
- Export memory maps the original checkpoint and completed shards. It processes one matrix at a time. The optional rank correction uses a full FP32 matrix temporarily. Reduce `--rows` for the clipping search or set `--rank 0` for the weight-only reference. Reserve disk for shards and the finished file, plus the original. `--device cpu` runs the reference optimizer. Repeat `--exclude REGEX` to keep selected tensors dense. Unobserved weights, bias and other model tensors are copied.
- After an interrupted export rerun the same command. A sibling `.work` directory is keyed by hashes and recipe. Each stage is checksum-verified and incomplete stages are rebuilt. Keep one writer per destination. The final file is checked and renamed from `.part` within the destination directory. An existing output is refused. Compare the digest from `inspect` to the adjacent `.safetensors.json` report before removing the work directory. Check the original weights independently. A checksum cannot grant rights to use or redistribute a model.

## How the file runs

`quant_rocm_int4_v1` stores native ComfyUI tensor names. Capture uses input RMS to smooth channels. A seeded randomized range finder and QR factorization produce an optional low-rank correction. The residual uses a per-group search over five clipping thresholds with squared error weighted by channel importance. This is a separate optimizer from the original DeepCompressor recipe.

For a projection with N outputs and K inputs, pack the even signed code into the low nibble of an int8 byte and the odd code into the high nibble. The range is −8 to 7, zero point zero. The shape of `qweight` is [N, K/2], `wscales` is [K/group, N], `smooth_factor` is [K], `proj_down` is [K, rank] and `proj_up` is [N, rank]. Apply the bias once. The reference computes

```text
(x / smooth_factor) @ dequant(qweight, wscales).T + (x @ proj_down) @ proj_up.T + bias
```

- **auto** for a local export selects W4A16. It reconstructs one layer at a time and multiplies in the input floating-point dtype. Even group sizes must divide K.
- **w4a4** in the supplied graph quantizes activations and uses the existing SVDQuant kernels. K and N must be multiples of 128, group 64, rank a positive multiple of 16. The correction uses raw activations. Eligible gfx11 layers run INT4 WMMA. Triton unpacks into INT8 for the dot product on gfx942.
- Standard Nunchaku checkpoints have a different MMA permutation. The existing loader handles these, including mixed AWQ layers. Lite checkpoints require their own architecture and metadata. No FP4, GPTQ, TensorWise, ConvRot, GGUF, ONNX or TorchAO file can be made compatible by relabeling. Requantizing a reconstructed weight is lossy.

## Reproduce the numerical checks

The Klein BF16 Diffusers repository must also be cached locally for these comparisons. Use a separate output directory per run. To compare standard Nunchaku, omit `--execution` and supply the original SVDQuant file.

```sh
STD="$D/svdq-int4_r32-FLUX.2-klein-4B-Nunchaku.safetensors"
for mode in w4a4 w4a16; do
  python comfyui/scripts/check_against_bf16.py --comfy "$C" --kind flux2 \
    --ref "$D/$SRC" --repo black-forest-labs/FLUX.2-klein-4B --vae "$C/models/vae/flux2-vae.safetensors" \
    --nunchaku "$D/klein-amd.safetensors" --execution "$mode" --out "checks/$mode"
done
python comfyui/scripts/check_lora.py --comfy "$C" --kind flux2 --ref "$D/$SRC" \
  --repo black-forest-labs/FLUX.2-klein-4B --vae "$C/models/vae/flux2-vae.safetensors" \
  --nunchaku "$STD" --lora "$C/models/loras/flux2-klein-4b-lora-old-gods.safetensors" --out checks/lora
```

The [measurements](benchmarks.md) include the original and exported SHA-256, timing, paired generations and fixed-latent errors. Source digest binding and resume verification were tightened after the first GPU export. Changes to metadata, device, QR implementation and PyTorch can change the output hash.

## Other optimizers

Run each comparison in a separate disposable environment. Keep the host ROCm stack pinned. Each test uses a 512 × 512 BF16 matrix, rank 32, seed 42, four 128-token batches for calibration and a fifth for error measurement. Values below are relative L2 against the held-out BF16 projection on CPU.

| Implementation       |   Error | Interpretation                                                                      |
| -------------------- | ------: | ----------------------------------------------------------------------------------- |
| Quant ROCm W4A16     | 0.08947 | Calibrated group-64 residual and rank correction                                    |
| AMD Quark 0.14 W4A16 | 0.09222 | SVDQuantProcessor and ModelQuantizer with the correction excluded from quantization |
| AMD Quark 0.14 W4A4  | 0.12948 | Quantize/dequantize reference                                                       |
| Comfy Quants         | 0.09765 | Upstream calibrated reference with the tile export's scale precision                |

```sh
python comfyui/scripts/compare_quark.py --device cpu
PYTHONPATH=/path/to/comfy-quants/src python comfyui/scripts/compare_comfy_quants.py
```

[Quark 0.14](https://github.com/amd/Quark/tree/release/0.14/examples/torch/diffusers) also has an [SD3 example](https://quark.docs.amd.com/latest/pytorch/svdquant.html). A Quark QDQ graph does not establish hardware MXFP4 execution. Native acceleration needs matching hardware, residual representation and kernels. A separate W7900 comparison used `python comfyui/scripts/compare_quark.py --device cuda` under Linux ROCm 7.2.2 with AMD Quark 0.14, Ninja, the local HIP compiler and `PYTORCH_ROCM_ARCH=gfx1100`. The optional emulation extension built in 11.36 s. On the held-out projection, relative L2 was 0.09010 for Quant ROCm W4A16, 0.13420 for Quant ROCm W4A4, 0.09221 for Quark W4A16 and 0.12950 for Quark W4A4. Quark used ErrorCorrectedModule with quantize/dequantize operations. No MXFP4 execution was observed.

The comparison exposed an in-memory layout bug. A column-major QR basis produced W4A4 error 0.51188 before `47adbb6`. Normalizing the projection strides reduced it to 0.13420 with both Triton and the gfx11 override at 128 tokens and 0.13377 at 256 tokens. The existing file writer already serialized contiguous matrices. The W7900 quantization suite then passed all eight tests, including a transposed projection input.

The MI300X test environment lacked a working default extension compiler and libicuuc.so.70. No end-to-end Quark SD3 or Windows exporter claim is made.

[Comfy Quants](https://github.com/Comfy-Org/comfy-quants/blob/main/docs/formats/svdquant_w4a4_kitchen_tilepack.md) emits Kitchen tiles. The test verifies a bit-exact tile round trip and compares the upstream reference with a converted raw-input correction (relative L2 0.00319). Folding smoothing into the correction can round values. The production reader requires signed group-64 tiles explicitly declaring the raw basis and folded down projection. It refuses ambiguous, unsigned and mixed layouts. A full tile-packed image export is experimental. The tested ComfyUI quantization registry has no automatic SVDQuant tile loader. Kitchen HIP activation packing and matrix multiplication alone cannot calibrate a checkpoint.

The full [Qwen Edit flow](https://github.com/Comfy-Org/comfy-quants/blob/main/docs/quantization/int4.md) delegates to [DeepCompressor](https://github.com/nunchaku-ai/deepcompressor) and Nunchaku. Its eager CUDA extension import failed with missing CUDA_HOME. The build uses .cu sources and NVCC flags including --ptxas-options and --use_fast_math, with additional xFormers dependencies. The [community HIP patch](https://github.com/thefahien/svdquant-rocm) passed a dry application check against the inspected tree. That check alone establishes neither functional parity nor checkpoint quality. No patch was vendored.
