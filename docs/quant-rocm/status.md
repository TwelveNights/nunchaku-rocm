# Compatibility and release evidence

**15 December 2026.** “Rendered” means a private server saved at least one image on the named configuration. “Graph” means ComfyUI discovered the UI template and round-tripped it to its API prompt. A graph check does not require the weights or execute sampling. “Experimental” indicates partial validation. See [measurements and failures](benchmarks.md), [calibration](calibration.md) and the [model and license guide](https://github.com/TwelveNights/ComfyUI-nunchaku-rocm/blob/main/docs/models.md).

## Platforms

| OS and device | Execution observed | Scope and gaps |
| --- | --- | --- |
| Linux Radeon PRO W7900 dual slot, gfx1100, 48 GB class | gfx11 INT4 WMMA, Triton, Kitchen HIP, SDPA and optional Sage. ComfyUI reported 46,064 MiB | Two full inference modes, low-VRAM comparisons, edits and controls. Simulated 8 and 12 GiB budgets only. |
| Windows RX 7800 XT, gfx1101, 16 GB | ROCm PyTorch 2.15.0, SDK 10.2, triton-windows 3.9.0.post30. INT4 WMMA, Triton and Kitchen HIP 0.2.42 | Five-model suite and in-place private upgrade. Embedded CPython 3.12.10 with matching include/libs, ROCm packages supplied by an existing read-only environment. Portable local exports, LoRA, scaled T5, two edit variants and outpainting. Windows calibration unverified. |
| Linux Instinct MI300X VF, gfx942, 192 GB class | Triton integer dot with INT8 widening, floating-point reference. ComfyUI reported 196,288 MiB | All ten original prompts, controls, BF16 capture, INT4 export and reload. Later GPU tests deferred while another workload occupied the VF. |
| RDNA 3.5, RDNA 4, gfx950 and physical 8/12 GB | Unverified | Check backend capabilities and counter output on the actual card. A HIP installation or an FP4 file cannot establish native MXFP4. |

ComfyUI capacity is the runtime's view. For Linux device totals and usage check the DRM device corresponding to the selected GPU under `/sys/class/drm/cardN/device/mem_info_vram_total` and `mem_info_vram_used` in bytes. A scheduling reserve and allocator telemetry are separate measurements.

## Image paths

| Family | Storage and loader | Evidence and boundary |
| --- | --- | --- |
| FLUX.1 Schnell, Dev, Krea, Kontext | Standard Nunchaku group-64 INT4 | MI300X rendered all four. Schnell also ran Windows and Linux Radeon. |
| FLUX.1 Fill, Canny, Depth | Three dedicated Nunchaku models | MI300X rendered all three, including alpha-mask Fill. Windows extended a 1024² canvas to 1280 × 1024. External FLUX ControlNet residual routing is implemented. Dedicated models do not validate a third-party ControlNet. |
| FLUX.2 Klein 4B, 9B, 9B KV | Standard INT4, native FluxKVCache for KV | MI300X rendered text, 4B editing, 4B LoRA and 9B KV. W7900 batched 4B and streamed LoRA. Tests invalidate on reference, positions, LoRA and owner cleanup. Separate base checkpoints remain unverified. No verified accessible Nunchaku FLUX.2 Dev from the inspected source (HTTP 401). |
| FLUX.2 Klein 4B local | quant_rocm_int4_v1, W4A16 or W4A4 | MI300X rendered both. Windows rendered the same file in W4A4. Avoid the legacy LoRA node on these native packed layers. |
| FLUX.3 Klein | tonera W4A4 injected into native Flux3 | W7900 generated and edited. [BFL base](https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy) is gated, including its 5.41 GiB INT8 file. [ROCmFPX](https://huggingface.co/Harsha001/flux-3-image-klein-ROCmFPX) requires patched stable-diffusion.cpp and the card warns about file retirement. |
| Qwen-Image and Lightning | Standard INT4, native Qwen2.5-VL scaled FP8 | MI300X rendered both, Lightning also on both Radeons. Windows rendered the original Edit Lightning and 2509 with native index timing. The older MI300X 2509 run used a different timing override. |
| Edit 2511, Image 2512 | QuantFunc balance INT4, optional lightx2v LoRA | W7900 rendered single, dual and Lightning edits and both 2512 routes. Zero-time reference modulation and attention masks have CPU tests. The inspected tonera 2511 Lightning file mixes plain W8A16 projections and is rejected. |
| Qwen 2.1 and Turbo | tonera W4A4 or native Turbo INT8 ConvRot | W7900 rendered both INT4 variants, both CPU-vision edits, Turbo INT8 and Union Canny and pose controls. GPU vision crashed. Standard INT8 comparison unverified. Use Qwen3-VL 8B and the dedicated VAE. |
| Krea 2 | Native Comfy-Org INT8 ConvRot | MI300X rendered Turbo and style reference. W7900 rendered Raw. [AlperKTS](https://huggingface.co/AlperKTS/Krea-2-SVDQuant-ComfyUI) uses convrot_w4a4 group 256 and rotated inputs. [PuppetVision](https://huggingface.co/PuppetVision/krea-2-amd-rocm-optimized-comfy-triton) TensorWise INT8 has independent scaling and runtime requirements. Neither is a standard Nunchaku projection. |
| Z-Image | Turbo Nunchaku INT4, native Base INT8 ConvRot | All three cards rendered Turbo. MI300X rendered Base and Turbo Fun Canny. Native Fun patch hooks are scoped. Packed Omni and arbitrary reference streams require extra embedding and token paths. |
| SDXL | Nunchaku INT4, native CLIP-L/G | All three cards rendered base. MI300X rendered Turbo, WAI Illustrious v14, Noob and Canny ControlNet. The public RealVisXL SVDQ lead was FP4. No verified public Pony INT4 file. |
| SDXL local exports | Calibrated INT4 denoisers, native SDXL with external CLIP and VAE | W7900 converted and rendered RealVisXL V5.0 Lightning, Juggernaut XL v9 and Animagine XL 3.1 from full FP16 originals. One prompt per model. Inspect [quality drift](benchmarks.md#three-sdxl-exports-on-w7900). |
| Anima | Native base and wingbrother Turbo INT8 ConvRot | Both rendered on MI300X. The separate tonera INT8 rank-zero release does not implement the W4A4 contract. |
| SD3.5, SD3, SD 1.5 | Native SD3.5 Large FP8 | MI300X rendered SD3.5. Quark's SD3 recipe still needs a compatible export and matching reference model. SD 1.5 has a different cross-attention width and convolution-heavy UNet. The SDXL adapter requires 2048 context and 2816 added conditioning. No speed claim for SD 1.5. |

## Additional results and limitations

* [MiniMax-H3 Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) has separate native pruned W4A8 and INT8 graphs, a dedicated Qwen3-VL 32B encoder, FP16 VAE and distilled schedule. The W4A8 header records six PDD steps. W7900 rendered both at 2048². These cases needed a large card. No MI300X generation test. W4A8 storage is no evidence of native 4-bit math. The video model's conditioning and experts are not interchangeable with the image transformer.
* [Chroma1-HD](https://huggingface.co/Comfy-Org/Chroma1-HD) rendered with native FP8 mixed precision on W7900. The tonera SVDQ header names ChromaTransformer2DModel, with distinct modulation and guidance paths. [SANA](https://huggingface.co/nunchaku-ai/nunchaku-sana) supplies a legacy 1.6B file with no quantization_config, padded 2240-to-2304 projections, depthwise convolution and a PAG branch. The old CUDA SANA adapter is absent. Sprint needs its own architecture and schedule.
* [LTX-2.3 Lite](https://huggingface.co/lite-infer/LTX-2.3-Distilled-v1.1-Diffusers-nunchaku-lite-int4) loaded 1,344 packed projections and matching donor connectors. Two MI300X fixed AV forwards at σ 0.85 and 0.25 produced finite video [1,128,2,8,8] and audio [1,8,12,16] tensors. The validation donor contained selected checkpoint tensors. Full standard donor loading, decoded clip, identity, audio sync and temporal consistency remain unverified. [2.5 Lite](https://huggingface.co/rootonchair/nunchaku-lite-ltx-2.5-distilled) uses v2 input rotation and is rejected. [Wan 2.2](https://huggingface.co/Comfy-Org/Wan-2.2) has a native FP8 high/low T2V expert graph. I2V needs separate weights and vision conditioning. No measured video generation claim.
* LoRA tests cover split and fused names, PEFT, alpha, negative and zero scaling, switching, chaining and disposal. The adapter maintains model-only corrections. Ordinary convolutional pairs have limited support. DoRA and unsupported LyCORIS variants need different update rules. Use native CLIP tooling for encoder LoRAs. A native CLIP-L LoRA isolation test passed on Windows alongside scaled FP8 T5. The tested encoders include Qwen2.5-VL FP8, Qwen3 FP8 mixed and Qwen3-VL INT8 ConvRot. Image and text tokens were exercised through native nodes. Standalone tonera Qwen text packing, trained encoder LoRA quality, independent Qwen embedding errors and edit reference-strength sweeps remain unverified.
* PuLID and IP-Adapter need compatible attention modifications. TeaCache skips evaluations and needs model-specific error thresholds and cache invalidation for reference, control and LoRA changes. No packed-path equivalence or quality data justifies enabling them. Keep these features disabled. Generic attention replacement is unsupported.

## Additional families

Ranking reflects public file availability, licensing and native graph reuse alongside Hugging Face download counts observed on 14 December. Counts are rounded repository snapshots. File sizes are storage, excluding activations, scratch and additional encoders.

| Priority | Model and approximate downloads | Route and decision |
| --- | --- | --- |
| 1 | [P-Image OSS](https://huggingface.co/PrunaAI/P-Image-OSS-Comfy) 794k | Added native PH3 INT8 ConvRot graph and sigma shift. DiT, encoder and VAE total about 27.5 GiB. MiniMax community terms. Browser verified, GPU pending. |
| 2 | [Fibo 2.0](https://huggingface.co/Comfy-Org/Fibo-2.0) 231k | Native Dev and Edit Turbo INT8 7.83 GiB with Qwen3-VL 4.52 GiB. CC BY-NC 4.0. Separate edit conditioning and no verified SVDQuant mapping. |
| 3 | [HiDream](https://huggingface.co/Comfy-Org/HiDream) 139k and [O1](https://huggingface.co/Comfy-Org/HiDream-O1-Image) 124k | MIT cards. I1 FP8 15.93 GiB plus multiple encoders. O1 FP8 7.51 GiB with distinct native architecture. Routing and multimodal inputs need separate references. |
| 4 | [Lumina Image 2](https://huggingface.co/Comfy-Org/Lumina-Image-2) 267k | Apache 2.0. Native BF16 NextDiT 4.86 GiB and Gemma 4.87 GiB. No verified Z-Image-compatible packed projection set. |
| 5 | [Hunyuan Video 1.5](https://huggingface.co/Comfy-Org/Hunyuan-Video-1.5) 994k | Tencent community terms. Native 7.76 GiB FP8 expert options. Video VAE, I2V conditioning, temporal activations and optional super-resolution need a clip-level comparison. |
| 6 | [Ideogram 4.6](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy) 352k | Native Ideogram46. Gated non-commercial 8.93 GiB INT8 and 8.71 GiB encoder. No gated download attempted. |
| 7 | [PixArt Sigma](https://huggingface.co/PixArt-alpha/PixArt-Sigma-XL-2-1024-MS) 6k | OpenRAIL++. Reuse Diffusers. Transformer 2.28 GiB, text encoder shards 17.74 GiB. Quantizing only the transformer would leave most of the storage untouched. |

## Installation scope

The CPU suite passed 97 tests with five device skips. Playwright opened all 54 installed templates in ComfyUI frontend 1.61.20. The MI300X adapter and Triton run passed 197 tests with 128 skips and five warnings. The W7900 native GEMM and epilogue run passed 148 tests with one skip. The separate W7900 exporter suite passed all eight tests. The [optional Quark 0.14 comparison](calibration.md#other-optimizers) ran on this card. These are separate suites on development revisions, with overlapping tests. An interrupted staged Klein sampler on MI300X reported progress and a targeted interruption, then completed a same-seed retry and the next seed.

Tested local Registry-style archives, install hooks and direct API execution. A local isolated upgrade, rollback and clean reinstall preserves the original files and GPU package versions. The live listing returned NodeVersionStatusFlagged for the earlier Registry release during inspection. Live Manager delivery of 2.0 and Registry icon rendering require an authorized publication and remain unverified. No Registry, Git remote or model publication is part of these tests.
