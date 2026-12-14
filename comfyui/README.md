# Quant ROCm in ComfyUI

Use the [standalone node pack](https://github.com/TwelveNights/ComfyUI-nunchaku-rocm) for Manager, manual and Windows portable installation. It is the same listing as Nunchaku (ROCm), with ID `comfyui-nunchaku-rocm` and publisher `twelvenights`. This directory mirrors the runtime adapters for development and provides [API workflows](workflows/). Do not install both copies.

## Install the local build

1. [Build the local artifacts](../README.md#install) or select the supplied wheel and node ZIP. Save a backup outside custom_nodes before replacing an existing installation. Keep models, additional model paths, directory names and workflow files intact.
2. Follow the [Linux and portable installation guide](https://github.com/TwelveNights/ComfyUI-nunchaku-rocm/blob/main/docs/installation.md) in the standalone repository. Extract node.zip directly into the existing node directory and install the wheel and requirements into ComfyUI's interpreter with GPU constraints. Run install.py there. On Windows use `python_embeded\python.exe -s`.
3. Restart. Check for one **Quant ROCm** category and search for the original **Nunchaku DiT Loader (ROCm)**. Load [Klein 4B](workflows/flux.2-klein-4b.json) through the API or open its corresponding UI template. Original node IDs, serialized inputs and MODEL outputs stay unchanged.
4. For rollback stop the server, restore the saved folder and the prior wheel together, run the restored hook, restart and open an original graph.

The [model guide](https://github.com/TwelveNights/ComfyUI-nunchaku-rocm/blob/main/docs/models.md) identifies the files, conditioning, terms and memory presets. Use `preflight.py --template NAME --verify` in the pack to check downloads against pinned digests. The kernel inspector reports process counters, not a per-file profiler. Use an isolated process for attribution.

## Run prompts locally

Run from the backend checkout. Use absolute paths. This runner starts a private server on loopback and stops it when the test finishes. It requires all models locally. The server still saves normal outputs under ComfyUI. The runner's copies go to the chosen output directory.

```sh
C=/absolute/path/to/ComfyUI
export HF_HUB_OFFLINE=1
python comfyui/scripts/run_workflows.py --comfy "$C" --runs 2 --interrupt --out recovery \
  comfyui/workflows/flux.2-klein-4b.json
python comfyui/scripts/run_workflows.py --comfy "$C" --runs 1 --out edits \
  --input 11=subject.png --input 12=style.png comfyui/workflows/qwen-edit-2511-two-references.json
python comfyui/scripts/run_workflows.py --comfy "$C" --runs 1 --out controlled \
  --image subject.png comfyui/workflows/sdxl-canny.json
python comfyui/scripts/check_ltx_av.py --comfy "$C" \
  --transformer "$C/models/diffusion_models/ltx23-lite.safetensors" \
  --checkpoint "$C/models/checkpoints/ltx-2.3-22b-distilled-1.1.safetensors"
```

Use `--extra-model-paths /absolute/path/to/paths.yaml` or additional `--comfy-arg=--highvram` flags. `--image` replaces all Load Image inputs. For multiple references use separate `--input` assignments. For LTX use `--cpu` to check loading only. See [performance measurements](../docs/quant-rocm/benchmarks.md) and the [offline export recipe](../docs/quant-rocm/calibration.md).

## Regression checks

Set `QUANT_ROCM_PACK` if the standalone checkout is elsewhere. Install pytest in the test environment. For the UI check also install Playwright and Chromium and start a private ComfyUI instance with the standalone pack. The script fetches the installed template listing and opens each UI graph in Chromium. It converts each back to an API prompt and checks all expected types and inputs.

```sh
COMFYUI_PATH="$C" python -m pytest -q tests/test_*.py tests/comfyui
python comfyui/scripts/check_templates.py --url http://127.0.0.1:8188
# Use an idle, dedicated ROCm device for these tests.
COMFYUI_PATH="$C" python -m pytest -q tests/comfyui/test_adapters.py tests/triton
python comfyui/scripts/bench_rocm.py --optional
```

For an offline rehearsal, put the released Registry archive named `node.zip` and the PyPI 1.3.0 wheel in one directory and the new artifacts in another. Verify their hashes first. Use a disposable ComfyUI interpreter with existing ROCm dependencies and any Windows headers already present. The test extracts wheel contents to temporary import paths. It exercises install hooks, checks registration in fresh interpreters, compares original workflows byte for byte and checks that the new pack preserves logging, RNG and environment variables on import. Run the [installation procedure](https://github.com/TwelveNights/ComfyUI-nunchaku-rocm/blob/main/docs/installation.md) separately for dependency resolution and actual GPU generation.

```sh
python comfyui/scripts/check_upgrade.py --comfy "$C" --release /path/to/released-pair --candidate /path/to/local-pair
```

A CPU-only run skips device tests. The opt-in benchmark node in scripts/benchmark_metrics.py wraps the private server's executor. Keep it out of shared and normal installations.
