"""
Quant ROCm – AMD Quantization & Acceleration, formerly Nunchaku (ROCm).

Needs nunchaku-rocm installed in ComfyUI's Python environment: https://github.com/TwelveNights/nunchaku-rocm
"""

import importlib.util
import os
from importlib.machinery import PathFinder

if importlib.util.find_spec("nunchaku") is None:
    raise ImportError(
        "ComfyUI-nunchaku-rocm needs nunchaku-rocm in ComfyUI's Python environment, installed on top of a ROCm "
        "PyTorch: see https://github.com/TwelveNights/nunchaku-rocm#install"
    )

if PathFinder.find_spec("nunchaku.quantization", importlib.util.find_spec("nunchaku").submodule_search_locations) is None:
    raise ImportError("Quant ROCm needs nunchaku-rocm 2.x. Check for an upstream nunchaku package "
                      "or an old editable install shadowing the backend in ComfyUI's Python.")


def _use_rocm_sdk() -> None:
    """Supply missing headers to Triton without changing process or child process environments."""
    if any(os.environ.get(k) for k in ("ROCM_HOME", "HIP_PATH", "ROCM_PATH")):
        return
    try:
        from rocm_sdk import _devel
        from triton.backends.amd import driver

        include = os.path.join(_devel.get_devel_root(), "include")
    except (ImportError, OSError, RuntimeError, AttributeError):
        # Missing packages are reported by windows_setup. Keep diagnostics accessible.
        return
    # Triton normally uses the rocm-sdk executable. Portable Python may lack Scripts on PATH.
    if os.path.isdir(include) and include not in getattr(driver, "include_dirs", [include]):
        driver.include_dirs.append(include)


if os.name == "nt":
    import torch

    if torch.version.hip:
        from . import windows_setup

        windows_setup.check()
        _use_rocm_sdk()

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS  # noqa: E402

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
