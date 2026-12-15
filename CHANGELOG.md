# Changes

## 2.0.0 · local candidate · 2026-12-15

- Paired with Quant ROCm 2.0.0, formerly Nunchaku (ROCm). Preserved the nunchaku import, standard INT4 layouts, Diffusers model classes and existing node schemas. Raised the Diffusers floor to 0.43 and aligned dependency pins.
- Normalized direct W4A4 correction strides and added offline observation, calibrated signed INT4 export, stage recovery, inspection and device-independent storage. Added reversible Kitchen tile permutations with explicit correction-basis checks. See [calibration](docs/quant-rocm/calibration.md).
- Added Qwen 2511 reference timesteps and masks, Klein KV reference attention and native integration for Qwen 2.1, FLUX.3 Klein and experimental LTX-2.3 Lite. Routed supported residual controls. Added 44 API prompts for the corresponding node templates.
- Reordered packed INT4 bytes directly, bounded staged FLUX and Z-Image transfers and fixed LoRA switching and unloading. Added launch counters, attention overrides and scoped optional Diffusers Lite registration.
- Added SDXL UNet export from full epsilon checkpoints, three calibration recipes, a portable upgrade rehearsal and text encoder isolation checks. Scoped Windows SDK headers to driver startup.
- Added browser, numerical, offline packaging, cancellation and profiling tools. [Measurements](docs/quant-rocm/benchmarks.md) include regressions and device limitations. See [status](docs/quant-rocm/status.md) before choosing experimental models.

## 1.3.0

Previous backend used with the 1.3.3 node pack. Retain a local copy of both for rollback.
