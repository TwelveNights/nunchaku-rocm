# Quant ROCm 2.0 measurements

**14–15 December 2026 · development builds · local tests**. Results depend on device, workflow and ComfyUI memory mode. The 15% warm speed objective was reached in one of four configurations. The 20% constrained peak allocation objective was reached on two streamed W7900 workloads. Both came with higher CPU memory use. These samples cannot establish a universal performance or quality improvement.

| Host       | Memory mode | Geometric mean speed ratio | Geometric mean polled device peak ratio |
| ---------- | ----------- | -------------------------: | --------------------------------------: |
| W7900      | default     |                    1.0772× |                                  0.9937 |
| W7900      | high        |                    1.1651× |                                  0.9932 |
| RX 7800 XT | default     |                    1.0508× |                                  1.0041 |
| RX 7800 XT | high        |                    0.9254× |                                  1.0038 |

## Protocol

The release ran before the candidate on each card. The isolated baseline used the downloaded 1.3.3 Registry archive and 1.3.0 Python wheel. Source references are node pack `41eb2a7` and backend `a4e7abf`. The matched candidate is the early 2.0 build at the block-staging and packed-layout change (`ffcf72d` and `ab941ee` development series). The new feature tests below use later changes. Final packages include subsequent fixes. The timing tables do not represent a second full run on the final archives.

- Registry ZIP SHA-256 `48b6adc2a831b99f4bd96d94c149e3497db992752586fb2c33d51fca992877b6`.
- PyPI wheel SHA-256 `2e28e884aea55b6f82b5803f9f1ccc8fb46104330691d93c0961d4d6938d7cd3`.
- The two hosts used matching early candidate archives. ZIP SHA-256 `4c96598374537b87bbf12e2bb1d7256341b055232911a6f6a44c17f7366775f0`, wheel SHA-256 `b0ea3ca0157163b294f9d3baccd62d652b7489b7e29d93a06bf8fa5d31680f08`.
- [ComfyUI 6ad0654](https://github.com/Comfy-Org/ComfyUI/tree/6ad0654248be5e807a0dfb4416651b7ab2aa617c), Diffusers 0.43.0, Transformers 5.24.1. The Linux cards used PyTorch 2.14.1+rocm7.2, HIP 7.2.53211, Triton ROCm 3.8 and Kitchen 0.2.44. Windows used PyTorch 2.15.0+rocm10.2.0 and triton-windows 3.9.0.post30. See [hardware and limitations](status.md).
- Five preselected [API graphs](../../comfyui/workflows/) at 1024 × 1024, batch 1, same model paths on each host. The [file catalog](https://github.com/TwelveNights/ComfyUI-nunchaku-rocm/blob/main/docs/sources.json) pins the public sources for reproduction. Installed cache snapshots were reused. We did not rehash every historical host file.
- All five use “A cat holding a sign that says hello world, photo”. Klein 4B uses Euler and Flux2Scheduler, four steps. Schnell and Qwen Lightning use Euler simple with four and eight steps. Z-Image Turbo uses res_multistep simple with eight steps. All use CFG 1 except SDXL with CFG 5, Euler normal and 30 steps.
- One fresh server per model and mode, first request with seed 0, then seeds 1 through 5 to force sampling. Startup is separate. Each entry shows release → candidate. Warm time is the median of five and variability is median absolute deviation. Speed is release divided by candidate. Memory ratios are candidate divided by release. The maximum includes the first request. Exact counts compare decoded RGB across six seeds.
- The runner checks history every 250 ms and polls ComfyUI's free-memory estimate about every 100 ms. Small differences and zero MAD can reflect timer granularity. Free memory includes unused cached blocks. Polling misses brief peaks and some Windows allocations are outside PyTorch. The allocator counters in the expandable tables are a different measurement. RSS is sampled at prompt end, not peak host memory.
- File and compilation caches were left intact between processes. Cold includes model loading, register reordering, initial transfers, tuning and compilation when needed. Node wall times attribute asynchronous GPU work to the node that waits for it. They cannot isolate transfer time or separate a first compilation from autotuning. The first three default W7900 and first two high Windows baseline workloads predate the optional stage recorder. Subsequent metrics include a sampler stage on every request.

### W7900 on Linux

[Individual samples and stage data](w7900.json)

| Mode and model           |       First, s |       Warm median ± MAD, s |  Speed | Polled peak, GiB | Exact | Min SSIM |
| ------------------------ | -------------: | -------------------------: | -----: | ---------------: | ----: | -------: |
| default · Klein 4B       |  70.34 → 20.22 |  2.02 ± 0.01 → 2.26 ± 0.01 | 0.894× |    11.74 → 11.74 |   6/6 |    1.000 |
| default · Schnell        |  66.31 → 32.26 |  3.78 ± 0.01 → 4.02 ± 0.07 | 0.940× |    16.95 → 17.45 |   6/6 |    1.000 |
| default · Z-Image Turbo  |  59.26 → 38.78 |  6.28 ± 0.07 → 6.28 ± 0.07 | 1.000× |    12.02 → 12.30 |   6/6 |    1.000 |
| default · Qwen Lightning | 109.47 → 35.05 | 10.80 ± 0.04 → 8.54 ± 0.05 | 1.265× |    20.64 → 20.14 |   0/6 |    0.616 |
| default · SDXL           | 115.77 → 30.11 | 11.31 ± 0.05 → 8.29 ± 0.00 | 1.364× |      5.73 → 5.40 |   0/6 |    0.652 |
| high · Klein 4B          |  34.86 → 17.53 |  2.77 ± 0.13 → 2.27 ± 0.00 | 1.220× |    11.74 → 11.26 |   0/6 |    0.874 |
| high · Schnell           |  58.81 → 26.42 |  5.03 ± 0.23 → 3.77 ± 0.00 | 1.334× |    16.95 → 17.46 |   0/6 |    0.734 |
| high · Z-Image Turbo     |  57.37 → 39.10 |  8.29 ± 0.00 → 6.28 ± 0.00 | 1.320× |    12.24 → 12.02 |   0/6 |    0.843 |
| high · Qwen Lightning    |  88.41 → 33.45 |  8.52 ± 0.02 → 8.54 ± 0.04 | 0.998× |    20.13 → 20.13 |   0/6 |    0.671 |
| high · SDXL              |  38.27 → 33.27 |  8.30 ± 0.12 → 8.29 ± 0.00 | 1.001× |      5.23 → 5.21 |   4/6 |    0.942 |

<details>
<summary>Startup, stages and memory</summary>

Maximum allocated / reserved / end-of-prompt host RSS in GiB. Stage columns give candidate node wall times in seconds. Load includes CPU construction and layout conversion. Text sums encoding nodes. Sampler and VAE are warm medians.

| Mode and model           |  Startup, s |       Release A/R/RSS |     Candidate A/R/RSS |  Load | Text | Sampler | Decode |
| ------------------------ | ----------: | --------------------: | --------------------: | ----: | ---: | ------: | -----: |
| default · Klein 4B       | 6.00 → 5.00 |           unavailable |  11.18 / 11.59 / 4.70 |  8.18 | 2.77 |    1.57 |   0.33 |
| default · Schnell        | 5.00 → 5.00 |           unavailable |  21.56 / 24.62 / 8.49 | 14.39 | 3.19 |    3.28 |   0.40 |
| default · Z-Image Turbo  | 7.00 → 5.00 |           unavailable |  16.93 / 20.30 / 4.47 | 21.96 | 3.09 |    5.56 |   0.40 |
| default · Qwen Lightning | 5.00 → 5.00 | 23.06 / 25.78 / 13.12 | 23.06 / 25.78 / 13.07 | 15.79 | 5.36 |    7.90 |   0.31 |
| default · SDXL           | 6.00 → 5.00 |   9.89 / 13.43 / 4.38 |   9.89 / 13.43 / 4.31 | 12.33 | 1.17 |    7.69 |   0.40 |
| high · Klein 4B          | 6.00 → 5.00 |  11.18 / 11.59 / 3.71 |  11.18 / 11.59 / 4.71 |  6.05 | 3.29 |    1.60 |   0.33 |
| high · Schnell           | 5.00 → 5.00 |  21.56 / 24.62 / 8.70 |  21.56 / 24.62 / 8.49 | 12.61 | 3.34 |    3.25 |   0.39 |
| high · Z-Image Turbo     | 6.00 → 5.00 |  16.93 / 20.30 / 4.47 |  16.93 / 20.30 / 4.47 | 22.35 | 3.01 |    5.54 |   0.39 |
| high · Qwen Lightning    | 6.00 → 5.00 | 23.06 / 25.78 / 13.12 | 23.06 / 25.78 / 13.07 | 13.98 | 5.58 |    7.89 |   0.31 |
| high · SDXL              | 5.00 → 5.00 |   9.89 / 13.43 / 4.37 |   9.89 / 13.43 / 4.26 | 15.52 | 1.17 |    7.66 |   0.40 |

</details>

### RX 7800 XT on Windows

[Individual samples and stage data](rx7800.json)

| Mode and model           |        First, s |        Warm median ± MAD, s |  Speed | Polled peak, GiB | Exact | Min SSIM |
| ------------------------ | --------------: | --------------------------: | -----: | ---------------: | ----: | -------: |
| default · Klein 4B       |   73.08 → 66.41 |   3.15 ± 0.03 → 2.91 ± 0.02 | 1.082× |    11.04 → 11.50 |   0/6 |    0.876 |
| default · Schnell        | 184.60 → 174.01 |  11.91 ± 0.16 → 9.33 ± 0.09 | 1.277× |    13.63 → 13.58 |   6/6 |    1.000 |
| default · Z-Image Turbo  |  121.26 → 96.75 | 12.57 ± 0.16 → 12.86 ± 0.01 | 0.977× |    11.94 → 11.74 |   6/6 |    1.000 |
| default · Qwen Lightning | 308.49 → 278.62 | 11.98 ± 0.01 → 12.07 ± 0.01 | 0.993× |    12.59 → 12.59 |   6/6 |    1.000 |
| default · SDXL           |   71.61 → 70.07 | 13.42 ± 0.03 → 14.04 ± 0.14 | 0.956× |      9.50 → 9.50 |   6/6 |    1.000 |
| high · Klein 4B          |  139.13 → 52.56 |   2.89 ± 0.01 → 2.89 ± 0.02 | 1.000× |    10.99 → 11.01 |   6/6 |    1.000 |
| high · Schnell           | 179.58 → 157.68 |   6.14 ± 0.03 → 7.95 ± 0.58 | 0.772× |    13.09 → 13.09 |   5/6 |    0.969 |
| high · Z-Image Turbo     |   97.53 → 91.39 |   8.47 ± 0.02 → 9.13 ± 0.16 | 0.928× |    11.74 → 11.74 |   1/6 |    0.827 |
| high · Qwen Lightning    | 313.72 → 281.48 | 11.74 ± 0.01 → 12.35 ± 0.06 | 0.951× |    13.04 → 13.04 |   5/6 |    0.986 |
| high · SDXL              |  120.37 → 68.99 | 11.54 ± 0.30 → 11.58 ± 0.08 | 0.997× |      9.15 → 9.31 |   3/6 |    0.869 |

<details>
<summary>Startup, stages and memory</summary>

Maximum allocated / reserved / end-of-prompt host RSS in GiB. Stage columns give candidate node wall times in seconds. Load includes CPU construction and layout conversion. Text sums encoding nodes. Sampler and VAE are warm medians.

| Mode and model           |   Startup, s |       Release A/R/RSS |     Candidate A/R/RSS |   Load |  Text | Sampler | Decode |
| ------------------------ | -----------: | --------------------: | --------------------: | -----: | ----: | ------: | -----: |
| default · Klein 4B       | 9.10 → 10.20 |    3.44 / 3.61 / 9.26 |    3.44 / 3.61 / 9.26 |  43.78 | 16.87 |    2.26 |   0.40 |
| default · Schnell        |  9.10 → 8.10 |  8.62 / 11.43 / 17.07 |  8.62 / 11.43 / 17.11 | 117.39 | 19.86 |    5.91 |   3.12 |
| default · Z-Image Turbo  | 11.10 → 8.10 |  8.80 / 12.13 / 12.54 |  8.80 / 12.13 / 12.54 |  71.75 |  6.80 |    8.18 |   4.37 |
| default · Qwen Lightning |  8.10 → 9.20 |   4.75 / 6.97 / 24.12 |   4.75 / 6.97 / 24.12 | 207.57 | 54.28 |   10.98 |   0.77 |
| default · SDXL           | 8.10 → 10.70 |   7.42 / 10.99 / 3.93 |   7.42 / 10.99 / 3.93 |  47.23 |  4.29 |   11.23 |   2.47 |
| high · Klein 4B          | 15.20 → 8.20 |           unavailable |  11.14 / 11.58 / 1.44 |  41.84 |  3.22 |    2.22 |   0.37 |
| high · Schnell           |  8.20 → 8.10 |           unavailable | 12.88 / 15.48 / 13.33 | 115.62 |  2.96 |    5.06 |   1.69 |
| high · Z-Image Turbo     |  8.10 → 8.20 |  11.48 / 12.51 / 8.92 |  11.48 / 12.51 / 9.75 |  69.50 |  2.28 |    8.27 |   0.56 |
| high · Qwen Lightning    |  8.10 → 9.10 | 12.70 / 15.39 / 18.58 | 12.70 / 15.31 / 19.14 | 207.50 | 44.66 |   11.12 |   0.67 |
| high · SDXL              |  8.10 → 9.10 |   9.12 / 13.20 / 2.51 |   9.12 / 13.20 / 3.02 |  46.37 |  0.75 |   10.55 |   0.65 |

</details>

The historical Windows high-VRAM values were 2.9, 5.5–5.7, 8.4–8.5, 11.6 and 10.6–10.7 seconds respectively. Fresh release medians were 2.89, 6.14, 8.47, 11.74 and 11.54. The largest candidate regression was Schnell in high mode. Its 7.95 s median also varied more. W7900 default Klein and Schnell slowed down. Run order, tuning, clock state and driver differences are possible contributors. These measurements alone cannot attribute the changes to a single optimization.

## Constrained memory on the W7900

Matched `--lowvram` tests used identical original graph settings. The candidate was also measured with offload explicitly disabled, then enabled with one resident block and bounded transfer slots. See [raw measurements](staging.json). Each cell gives release → disabled → enabled.

| Workload      | Warm median, s     | Max allocated, GiB   | Max reserved, GiB    | Highest recorded RSS, GiB | Allocated reduction vs release |
| ------------- | ------------------ | -------------------- | -------------------- | ------------------------- | -----------------------------: |
| Schnell       | 3.77 → 3.77 → 4.02 | 12.46 → 12.46 → 6.84 | 15.52 → 15.52 → 9.88 | 17.60 → 17.37 → 26.66     |                          45.1% |
| Z-Image Turbo | 6.28 → 6.03 → 6.28 | 9.38 → 9.38 → 6.67   | 12.75 → 12.75 → 9.90 | 11.10 → 11.70 → 16.29     |                          28.9% |

Schnell matched all six release images exactly. Z-Image matched five with 0.968 luminance SSIM on the remaining seed. The paired Klein LoRA test with and without streaming matched both seeds. Streaming uses pinned CPU blocks where possible and prefetches one block while the previous block runs. The resident layers and transfer slots still load whole. This avoids per-layer casting of packed bytes. The reported device free estimate during low-VRAM operation can seriously understate the maximum, for example 1.86 GiB polled versus 6.84 GiB allocated for Schnell.

**Simulated headroom only.** ComfyUI reported 46,064 MiB on this W7900. With `--lowvram`, 37 GiB reserved (33 for Qwen), CPU text encoding, one resident block and 512-pixel tiled VAE decode, these 1024² runs succeeded. ComfyUI reserves scheduling headroom and cannot enforce a hard device cap. Only two requests were made per configuration.

| Approximate available budget | Model          | Second request, s | Max allocated / reserved, GiB | Max sampled RSS, GiB |
| ---------------------------- | -------------- | ----------------: | ----------------------------: | -------------------: |
| 8 GiB                        | SDXL           |              9.04 |                   4.02 / 5.22 |                 5.54 |
| 8 GiB                        | Klein 4B       |              3.27 |                   1.62 / 2.01 |                14.20 |
| 8 GiB                        | Z-Image Turbo  |              7.03 |                   2.34 / 3.28 |                16.29 |
| 12 GiB                       | Qwen Lightning |              9.04 |                   1.91 / 2.82 |                36.78 |

## Calibration, output quality and portability

[Offline recipe](calibration.md) · [paired scores](comparisons.json) · [cross-device results](portability.json)

The MI300X captured four model calls across 80 Klein projections. The initial calibration prompt took 15.74 s excluding server startup. The rank-32 export took 16.33 s. Estimated channel-weighted layer RMS errors ranged from 0.0465 to 0.1122 with median 0.0952. One prompt gives limited coverage. A fresh server loaded the result and rendered the images below.

| File                                                           |         Bytes | SHA-256                                                            |
| -------------------------------------------------------------- | ------------: | ------------------------------------------------------------------ |
| Native BF16, revision 5f526678002e43af5551dadb73ce2e8c91b43afe | 7,751,105,712 | `ec3d4e733a771f61c052fb4856c48b336c55eaf2c65487c2a1faeb9bbda7a343` |
| Local INT4, rank 32                                            | 2,438,797,304 | `1d323ee1656226942ee8df250c5265b74d7675f7a905286bdb9d1c8e8488eeb7` |

| Device and route                            | First, s | Warm ± MAD, s | Polled peak, GiB | SSIM range against first row of each pair |
| ------------------------------------------- | -------: | ------------: | ---------------: | ----------------------------------------: |
| MI300X Klein BF16                           |    14.18 |      0.76 ± 0 |            16.67 |                                 reference |
| Same model, calibrated W4A4                 |    21.38 |      1.01 ± 0 |            11.62 |                               0.753–0.817 |
| Same file, W4A16 reference                  |    15.38 |      1.01 ± 0 |            12.40 |                               0.766–0.847 |
| W7900 Qwen 2.1 Turbo Comfy-Org INT8 ConvRot |    20.45 |      9.04 ± 0 |            18.18 |                                 reference |
| W7900 Qwen 2.1 Turbo tonera INT4            |    21.01 |   7.47 ± 0.12 |            15.29 |                               0.837–0.902 |

![Klein 4B, same prompt and seed, BF16 and calibrated INT4](klein.jpg)

![Qwen 2.1 Turbo, INT8 and W4A4](qwen21.jpg)

Both Windows environments loaded the MI300X export after the lazy Linear fix. Embedded Python took 32.81 and 3.96 s and regular Python took 9.99 and 3.93 s. The two Windows outputs matched exactly per seed. Against Linux MI300X, the Windows pair had 15.46 / 19.54 dB PSNR and 0.775 / 0.880 SSIM. The portable Old Gods LoRA graph completed in 51.79 and 3.10 s.

A separate fixed-noise test with real text embeddings and Euler simple compared each prediction to the native BF16 denoiser. Relative L2 is sensitive to low target norms. Even the independent Diffusers BF16 path differed by 0.2489 at sigma 0.95 and 0.0147 / 0.0138 at lower noise levels. The high-sigma discrepancy remains unresolved.

| Route                  | σ 0.95 | σ 0.60 | σ 0.30 | Four-step PSNR |
| ---------------------- | -----: | -----: | -----: | -------------: |
| Standard Nunchaku INT4 | 0.8159 | 0.3703 | 0.4781 |       14.26 dB |
| Local W4A4             | 0.5818 | 0.3428 | 0.4425 |       16.71 dB |
| Local W4A16            | 0.4928 | 0.2188 | 0.2367 |       16.36 dB |

With Old Gods, standard INT4 vs BF16 output PSNR was 16.94 dB. Effect-vector cosines of 0.354 and 0.258 at sigma 0.6 and 0.3 show weak agreement in the LoRA delta. On W7900, changing a staged model through strengths −0.6, 0, 1 and 0 changed both nonzero outputs. The two zero-strength results were pixel identical.

## Editing and control

![Canny control comparisons on Linux ROCm](control.jpg)

The controls were scored by the fraction of the reference's strongest 5% Sobel edges within three pixels of generated edges. SDXL improved from 15.0% to 87.6%, Z-Image Turbo from 33.8% to 70.2% and Qwen 2.1 Turbo from 26.9% to 87.4%. Setting strength to zero reproduced SDXL and Z-Image exactly. Separate Qwen runs at zero strength and without control differed (SSIM 0.816). A matched rerun of all three conditions in one server reproduced the baseline exactly at zero strength and increased edge coverage from 28.1% to 88.5% at full strength. FLUX.1 Fill used a transparent ellipse from (220,12) to (810,340). Mean absolute RGB change on a 0–1 scale was 0.1774 inside and 0.0107 outside. The dedicated Depth test used a synthetic grayscale depth map. Reference controls were generated locally from the Klein cat and Z-Image style prompts, with separate inputs for each host.

On W7900, Edit 2511 with one reference and Lightning took 54.18 s, two with Lightning 81.46 s, and two at 30 steps 328.42 s on first request. The latter included 22.19 s loader, 6.75 s combined vision/text encoding, 296.83 s sampler and 0.32 s decode. The edits show a red hat and preserve the cat in several samples. The lettering on the sign and the cat's appearance can drift with the second reference. No identity benchmark was run.

Standard Qwen 2.1 generated in 35.75 s and edited in 205.65 s. The CPU text and vision node took 174.91 s of the edit, with 26.15 s sampling. Turbo editing took 112.36 s using CPU vision after a GPU vision process crashed. FLUX.3 Klein took 23.74 s for generation and 39.22 s for editing. These are single runs. SSIM here uses an 11 × 11 Gaussian luminance window. PSNR and SSIM measure differences, not prompt accuracy or legibility.

A second prompt used a red bicycle beside a stone bridge at 1216 × 832, batch two. The initial Klein runs failed on shared rotary positions. After `4b6d5a6`, resident and streamed runs produced both images and matched each other pixel for pixel. First requests took 14.61 and 14.47 seconds.

## Further validation on 15 December

[Samples, stage times, projection errors and digests](followup.json) · [Offline SDXL procedure](calibration.md#export-a-full-sdxl-fine-tune) · [Encoder and control commands](../../comfyui/README.md#check-encoders-and-controls)

These are individual functionality and quality checks, excluded from the five-model speed ratios. The new Edit and T5 templates used `9297f83` and `733ff48`. The SDXL checks used the exporter in `aeaaffe` and the graphs in `e775c9a`. These follow-ups used the previously tested private 2.0 runtime before the final Windows SDK scope change. Times exclude server startup. Each model used seed 0 unless indicated.

### Three SDXL exports on W7900

For each public full FP16 checkpoint the native ComfyUI UNet ran with the same external CLIP pair, VAE and sampling parameters as its INT4 counterpart. We collected four calls on one prompt, packed 700 attention and feed-forward projections with rank 32 and group 64, saved the diffusion model and reloaded it in a fresh process. Each diffusion file was 2.098 GB. The original full files also contain encoders and VAE, so comparing total file sizes directly would overstate compression. Test files on the shared host used temporary storage. The recipes and full input/output hashes are retained.

| Model                    | Export, s | Median estimated layer error | W4A4 first image, s | Peak allocated GiB, capture → W4A4 | PSNR, dB |  SSIM |
| ------------------------ | --------: | ---------------------------: | ------------------: | ---------------------------------: | -------: | ----: |
| RealVisXL V5.0 Lightning |     13.90 |                       0.0874 |                8.33 |                       12.34 → 9.47 |    17.92 | 0.623 |
| Juggernaut XL v9         |     13.82 |                       0.0857 |               13.50 |                       12.34 → 9.47 |    21.35 | 0.822 |
| Animagine XL 3.1         |     13.74 |                       0.0847 |               12.27 |                       12.34 → 9.47 |    16.50 | 0.517 |

![FP16 capture and local INT4 generations for three SDXL models](sdxl.jpg)

Capture included hooks and hashing. The W4A4 runtime used BF16 for its floating-point operations. Images compare the calibration prompt itself and include this precision change. Juggernaut preserved the subject well. RealVis shifted the bridge and bicycle. Animagine changed the color, shape and position of the train. Use additional prompts and seeds before choosing an export for production.

### Native ComfyUI on W7900

| Graph                                | Resolution | Steps | First image, s | Polled device peak, GiB |
| ------------------------------------ | ---------- | ----: | -------------: | ----------------------: |
| Krea 2 Raw INT8 ConvRot              | 1024²      |    28 |         115.74 |                   18.40 |
| Chroma1-HD FP8 mixed                 | 1024²      |    26 |          93.27 |                   18.76 |
| MiniMax-H3 Image pruned W4A8         | 2048²      |     6 |          41.85 |                   38.78 |
| MiniMax-H3 Image pruned INT8 ConvRot | 2048²      |     6 |          45.65 |                   42.85 |

Krea produced the yellow teapot and flowers. Chroma and both MiniMax variants produced the requested orange cat with green scarf in a snowy forest, with different compositions. MiniMax's text encoder alone loaded 25,884 MiB. The native loader reported mixed precision and listed support for asymmetric W4A8 with INT8 compute. These logs cannot establish instruction selection for each projection.

### Editing and encoders on the Windows RX 7800 XT

The single-reference original Qwen Edit Lightning took 162.54 s with a polled peak of 11.24 GiB. The 20-step Edit 2509 run took 219.87 s with 11.26 GiB. Both added the red hat and retained the sign's original spelling error. The 2509 graph now uses `index`. The earlier MI300X trial had overridden it with 2511's `index_timestep_zero`, so it is excluded from validation of this correction.

Schnell with scaled FP8 T5 produced legible signs at seeds 0 and 1. First and second requests took 93.08 and 11.12 s. The peak was 12.12 GiB. SSIM versus the earlier FP16 T5 candidate outputs was 0.810 and 0.840. The older run used an earlier build, so a separate native encoder test isolated the precision change. The cat, bicycle and empty prompts gave sequence embedding relative L2 of 0.0786, 0.0702 and 0.0953, with cosine similarity above 0.995. Token IDs, padding, weights and pooled CLIP-L outputs matched exactly. A synthetic rank-four CLIP-L LoRA changed the first pooled vector by 0.227 relative L2, left T5 unchanged and restored both exactly when removed. This check used the native text encoder path.

FLUX.1 Fill extended the same 1024² Klein source with 128 transparent pixels on each side. The 1280 × 1024 output took 157.84 s with 13.27 GiB polled peak. Mean absolute RGB change was 0.5934 in the new area against its black starting pixels and 0.0134 over the retained center. The generated room continues into the side margins. This score measures localization, not seam quality.

### Qwen 2.1 Turbo Union pose on W7900

![Synthetic pose, zero, half and full strength](pose.jpg)

In one server, zero strength matched the baseline pixel for pixel. Both half and full strength placed the arm on the left of the image above the head and spread the legs as requested. SSIM versus baseline was 0.706 and 0.672. The background, face and hands also changed. This is a visual check on one synthetic pose.

## Kernel measurements

[First call, minimum, maximum and error](kernels.json). Each value below is a median in ms over seven groups of five launches timed by device events. Shape M/N/K = 4096/3072/3072, rank 32. Whole W4A4 layers include activation quantization, correction and bias. Dense linear timings isolate the multiply. Component timings are independent and should not be summed. The random inputs use a local generator with seed 42.

| Path                  | W7900 gfx1100 |                    MI300X VF gfx942 |
| --------------------- | ------------: | ----------------------------------: |
| W4A4 HIP WMMA         |         0.679 |                         unavailable |
| W4A4 Triton, INT8 dot |         1.379 |                               0.398 |
| W4A4 Kitchen HIP      |        10.342 | absent from wheel's target manifest |
| PyTorch BF16 linear   |         1.687 |                               0.149 |
| PyTorch FP16 linear   |         1.662 |                               0.147 |
| Rank-up               |         0.027 |                               0.018 |
| RMSNorm               |         0.030 |                               0.018 |
| 3 × 3 convolution     |         0.044 |                               0.041 |
| Rotary embedding      |         0.141 |                               0.068 |
| SDPA                  |         1.181 |                               0.224 |
| Triton attention      |         1.307 |                               0.237 |
| SageAttention ROCm    |         0.996 |                               0.290 |

On the Windows RX 7800 XT, the same benchmark counted 36 Triton and 36 gfx1101 WMMA submissions. W4A4 medians were 2.093 ms WMMA, 3.707 ms Triton and 18.294 ms direct Kitchen HIP 0.2.42. The SDPA attention shape took 35.477 ms against 1.738 ms Triton, so forcing SDPA by default on Windows would risk a large regression. The Windows PyTorch build tag is rocm10.2.0 and torch.version.hip reported 7.17.26434.

W7900 reported successful gfx11 submissions using the hipRTC INT4 WMMA implementation. The gfx942 run counted 36 Triton submissions. For Kitchen 0.2.44 both HIP capabilities were checked and the HIP functions were called directly with natural-layout weights. Relative L2 on W7900 was 0.00396 for WMMA and 0.00387 for Kitchen against the quantized reference. The tiled file layout requires its own permutation. Kitchen was slower on this shape, so normal dispatch remains unchanged. PyTorch BLAS and Triton were timed through their public APIs. An ISA trace distinguishing rocBLAS from hipBLASLt and identifying individual MFMA instructions was not captured.

[SageAttention ROCm](https://github.com/TwelveNights/SageAttention-rocm) was tested using the ROCm fork at `1d71a30852a7ceead7fe5fc907ff493ed163cfae`. Its relative L2 was about 0.013 versus SDPA. On W7900 Klein 4B the [six-run comparison](portability.json) showed warm sampler medians of 1.577, 1.591 and 1.492 s for Triton, SDPA and Sage. Wall medians were 2.01, 2.26 and 2.01 s respectively. Minimum SSIM vs Triton was 0.823 for SDPA and 0.819 for Sage. Leave Sage opt-in. AITER was absent on both Linux installations. No native MXFP4 result was measured.

## Reproduction

Use the [test guide](../../comfyui/README.md), two isolated installs with identical GPU packages and the same model paths. The archived releases must be locally available. Only in these private copies, place [benchmark_metrics.py](../../comfyui/scripts/benchmark_metrics.py) directly in each custom_nodes folder. It wraps the executor until process exit. From the backend checkout run each suite with the Python belonging to that installation. Use a new output directory each time.

```sh
"$OLD_PY" comfyui/scripts/run_suite.py --comfy "$OLD" --out release
"$NEW_PY" comfyui/scripts/run_suite.py --comfy "$NEW" --out candidate
"$NEW_PY" comfyui/scripts/compare_runs.py release candidate --json comparison.json
"$OLD_PY" comfyui/scripts/run_suite.py --comfy "$OLD" --out constrained-old \
  --workloads flux.1-schnell z-image-turbo --modes low
"$NEW_PY" comfyui/scripts/run_suite.py --comfy "$NEW" --out constrained-new \
  --workloads flux.1-schnell z-image-turbo --modes disable enable
"$NEW_PY" comfyui/scripts/run_suite.py --comfy "$NEW" --out reserve8 \
  --workloads sdxl flux.2-klein-4b z-image-turbo --modes reserve --reserve-gib 37
"$NEW_PY" comfyui/scripts/run_suite.py --comfy "$NEW" --out reserve12 \
  --workloads qwen-image-lightning --modes reserve --reserve-gib 33
"$NEW_PY" comfyui/scripts/check_outputs.py baseline.png controlled.png --control reference.png
"$NEW_PY" comfyui/scripts/check_outputs.py reference.png filled.png --mask masked.png
"$NEW_PY" comfyui/scripts/bench_rocm.py --optional
```

The reserve values above are specific to the tested W7900. For high mode first, pass `--modes high default`, the order used on Windows. To repeat the attention comparison, set `NUNCHAKU_ATTENTION` per process with `--workloads flux.2-klein-4b --modes default`. To separate cache misses use new private TRITON_CACHE_DIR and NUNCHAKU_CACHE_DIR locations and record the first run separately. Do not clear a shared cache.
