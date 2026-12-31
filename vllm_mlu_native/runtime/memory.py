# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""TorchMLU allocator metrics and cleanup helpers for native vLLM."""

from __future__ import annotations

import gc
import time
from collections.abc import Callable

import torch
from vllm.utils.mem_utils import MemorySnapshot


def mlu_memory_snapshot(device: torch.device) -> MemorySnapshot:
    snapshot = MemorySnapshot(device=device, auto_measure=False)
    stats = torch.mlu.memory_stats(device)
    snapshot.torch_peak = stats["allocated_bytes.all.peak"]
    snapshot.torch_allocated = stats["allocated_bytes.all.current"]
    snapshot.free_memory, snapshot.total_memory = torch.mlu.mem_get_info(device)
    snapshot.cuda_memory = snapshot.total_memory - snapshot.free_memory
    snapshot.torch_memory = torch.mlu.memory_reserved(device)
    snapshot.non_torch_memory = snapshot.cuda_memory - snapshot.torch_memory
    snapshot.timestamp = time.time()
    return snapshot


def profile_non_kv_memory(
    baseline: MemorySnapshot, device: torch.device, profile_run: Callable[[], None]
) -> int:
    gc.collect()
    torch.mlu.empty_cache()
    torch.mlu.reset_peak_memory_stats(device)
    profile_run()
    torch.mlu.synchronize(device)
    gc.collect()
    torch.mlu.empty_cache()
    after = mlu_memory_snapshot(device)
    # Match vLLM 0.34: account for actual device consumption plus transient
    # allocator peak above current allocations during profiling.
    peak_activation = max(0, after.torch_peak - after.torch_allocated)
    consumed = max(0, baseline.free_memory - after.free_memory)
    return consumed + peak_activation


def release_accelerator_memory() -> None:
    if torch.mlu.is_initialized():
        torch.mlu.synchronize()
        torch.mlu.empty_cache()
