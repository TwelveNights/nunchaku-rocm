"""Bounded block staging. The registered model contains only resident blocks and staging buffers."""

import copy
import logging
from contextlib import contextmanager

import comfy.model_management as mm
import torch
from torch import nn

logger = logging.getLogger(__name__)


def should_stream(transformer, device, policy, *, reserve_gib=4):
    if policy not in ("enable", "disable", "auto"):
        raise ValueError(f"Invalid offload policy {policy!r}")
    if policy != "auto":
        return policy == "enable"
    if device.type != "cuda":
        return False
    size = sum(t.numel() * t.element_size() for t in transformer.state_dict().values())
    total = mm.get_total_memory(device)
    reserve = max(reserve_gib * 1024**3, mm.minimum_inference_memory())
    # The text encoder and VAE are independently unloadable. Avoid deciding based on cached encoders alone.
    constrained = mm.vram_state in (mm.VRAMState.LOW_VRAM, mm.VRAMState.NO_VRAM)
    return constrained or size + reserve > total


def pin(blocks):
    try:
        with torch.no_grad():
            for block in blocks:
                for value in (*block.parameters(), *block.buffers()):
                    if value.device.type == "cpu" and not value.is_pinned():
                        value.data = value.data.pin_memory()
    except RuntimeError as exc:
        logger.warning("Quant ROCm could not pin all CPU blocks, using pageable transfers: %s", exc)


class Slot(nn.Module):
    """A call site in the Diffusers block list. No ownership of the CPU weight or shared GPU buffer."""

    def __init__(self, pool, index):
        super().__init__()
        self.__dict__["pool"] = pool
        self.index = index

    @property
    def attention(self):
        # Z-Image installs its RoPE hook once per distinct attention module.
        return self.pool.staging[self.index % 2].attention

    def forward(self, *args, **kwargs):
        return self.pool.run(self.index, *args, **kwargs)


class Pool(nn.Module):
    def __init__(self, blocks, keep):
        super().__init__()
        self.first = keep
        self.tail = list(blocks)[keep:]
        self.staging = nn.ModuleList(copy.deepcopy(b) for b in self.tail[:2])
        self.stream = None
        self.pending = {}
        pin(self.tail)
        for i in range(len(self.tail)):
            blocks[keep + i] = Slot(self, i)

    def run(self, index, *args, **kwargs):
        from .qwen_image import _copy_block

        mm.throw_exception_if_processing_interrupted()
        slot = self.staging[index % 2]
        device = next(slot.parameters()).device
        if device.type == "cpu":
            return self.tail[index](*args, **kwargs)
        compute = torch.cuda.current_stream(device)
        if self.stream is None or self.stream.device != device:
            self.stream = torch.cuda.Stream(device=device)
        if index not in self.pending:
            _copy_block(self.tail[index], slot)
        else:
            compute.wait_event(self.pending.pop(index))
        if index + 1 < len(self.tail):
            # Before reusing a slot, wait for the previous block in that slot to retire.
            self.stream.wait_stream(compute)
            with torch.cuda.stream(self.stream):
                _copy_block(self.tail[index + 1], self.staging[(index + 1) % 2])
                self.pending[index + 1] = self.stream.record_event()
        return slot(*args, **kwargs)

    def finish(self):
        if self.pending:
            self.stream.synchronize()
            self.pending.clear()


def stage(adapter, keys, keep):
    adapter.staging_pools = nn.ModuleDict()
    for key in keys:
        blocks = getattr(adapter.transformer, key)
        # Avoid increasing memory for lists too short to amortize the two buffers.
        if len(blocks) > keep + 2:
            adapter.staging_pools[key] = Pool(blocks, keep)


@contextmanager
def complete_blocks(adapter):
    """Expose logical CPU blocks at the correct indices while matching/attaching LoRAs."""
    restore = []
    try:
        for key, pool in getattr(adapter, "staging_pools", {}).items():
            blocks = getattr(adapter.transformer, key)
            for j, block in enumerate(pool.tail, pool.first):
                restore.append((blocks, j, blocks[j]))
                blocks[j] = block
        yield
    finally:
        for blocks, j, slot in restore:
            blocks[j] = slot
        for pool in getattr(adapter, "staging_pools", {}).values():
            pin(pool.tail)
