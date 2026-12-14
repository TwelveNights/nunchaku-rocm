"""Optional measurement node for an isolated benchmark installation only. Copy into custom_nodes/."""

import json
import time

import execution
import psutil
import torch

NODE_CLASS_MAPPINGS = {}
_run = execution.PromptExecutor.execute_async
_node = execution.execute
_stages = []


async def measure_node(*args, **kwargs):
    start = time.perf_counter()
    result = await _node(*args, **kwargs)
    name = args[1].get_node(args[3])["class_type"]
    _stages.append([name, round(time.perf_counter() - start, 5)])
    return result


async def measure_prompt(self, *args, **kwargs):
    _stages.clear()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = await _run(self, *args, **kwargs)
    print(
        "QUANT_METRICS",
        json.dumps(
            dict(
                wall=time.perf_counter() - start,
                stages=_stages,
                allocated=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved(),
                rss=psutil.Process().memory_info().rss,
            )
        ),
        flush=True,
    )
    return result


execution.execute = measure_node
execution.PromptExecutor.execute_async = measure_prompt
