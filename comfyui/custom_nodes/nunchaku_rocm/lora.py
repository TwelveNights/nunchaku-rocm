"""
LoRAs for the Nunchaku adapters. :class:`NunchakuLoraLoader` (nodes.py) only records ``(path, strength)`` in the
``MODEL``'s ``transformer_options``, so ``MODEL`` branches with and without LoRAs share one loaded model; each adapter
applies the requested set lazily, when it changes, with ``nunchaku.lora.runtime``.
"""

from pathlib import Path

import comfy.utils
from torch import nn

from .offload import complete_blocks


class LoraMixin:
    """Adds :meth:`_sync_loras`; call :meth:`_init_loras` in ``__init__``."""

    def _init_loras(self) -> None:
        self._applied_loras: tuple = ()
        self._lora_cache: dict[tuple, dict] = {}

    def _lora_model(self) -> nn.Module:
        return self.transformer

    def _sync_loras(self, transformer_options: dict) -> None:
        def version(path):
            stat = Path(path).stat()
            return stat.st_mtime_ns, stat.st_size, stat.st_ino

        requested = tuple(
            (path, strength, version(path))
            for path, strength in transformer_options.get("nunchaku_loras", ())
            if strength != 0
        )

        if requested != self._applied_loras:
            with complete_blocks(self):
                self._apply_loras(requested)

    def _run_transformer(self, *args, **kwargs):
        try:
            return self.transformer(*args, **kwargs)
        finally:
            for pool in getattr(self, "staging_pools", {}).values():
                pool.finish()

    def _apply_loras(self, requested: tuple) -> None:
        from nunchaku.lora.runtime import load_lora, lora_model_info, set_loras

        model = self._lora_model()
        try:
            info = lora_model_info(model)
        except TypeError as e:
            raise RuntimeError(
                f"{e}: LoRAs for this model need a newer nunchaku-rocm (update it with git pull and reinstall)"
            ) from e
        loras = []
        cache = {}
        for path, strength, stamp in requested:
            key = (path, stamp)
            if key not in cache:
                cache[key] = self._lora_cache.get(key) or load_lora(
                    comfy.utils.load_torch_file(path, safe_load=True), info
                )
            loras.append((cache[key], strength))
        try:
            set_loras(model, loras)
        except Exception:
            # A target or shape error may occur after the previous branch was detached.
            set_loras(model, [])
            self._applied_loras = ()
            self._lora_cache.clear()
            raise
        self._applied_loras = requested
        self._lora_cache = cache
