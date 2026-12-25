# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""MLU physical KV storage; native vLLM owns all logical block allocation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig

_SUPPORTED_BLOCK_SIZES = (16, 32, 64, 128)


def _validate_group_layout(config: KVCacheConfig) -> AttentionSpec:
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode

    if len(config.kv_cache_groups) != 1:
        raise NotImplementedError("MLU V2 requires one homogeneous KV cache group")
    group = config.kv_cache_groups[0]
    specs = group.kv_cache_specs
    spec = next(iter(specs.values()), None)
    if (
        group.manager_cls is not FullAttentionManager
        or group.host_resident
        or type(spec) is not AttentionSpec
        or spec.cache_role is not None
        or spec.tokens_per_state != 1
        or spec.kv_quant_mode != KVQuantMode.NONE
        or spec.num_head_slots is not None
        or spec.state_content_bytes is not None
        or any(layer != spec for layer in specs.values())
    ):
        raise NotImplementedError("MLU V2 supports full decoder attention only")
    if (
        spec.head_size_v != spec.head_size
        or spec.block_size not in _SUPPORTED_BLOCK_SIZES
        or group.block_size != spec.block_size
    ):
        raise NotImplementedError(
            f"MLU V2 requires equal K/V head sizes and block_size in {_SUPPORTED_BLOCK_SIZES}"
        )
    return spec


class PagedKVCache:
    """One homogeneous full-attention group in TMO [2, B, H_kv, N, D] layout."""

    def __init__(
        self, config: KVCacheConfig, device: torch.device, *, extra_blocks: int = 0
    ) -> None:
        spec = _validate_group_layout(config)
        group = config.kv_cache_groups[0]
        self.num_blocks = config.num_blocks
        self.block_size = spec.block_size
        self.device = device
        # Matches KVCacheLayout.LBHNC and torch_mlu_ops paged cache ABI:
        # k_cache / v_cache each have shape [num_blocks, num_kv_heads, block_size, head_size].
        shape = (
            2,
            self.num_blocks + extra_blocks,
            spec.num_kv_heads,
            spec.block_size,
            spec.head_size,
        )
        planned_bytes = sum(tensor.size for tensor in config.kv_cache_tensors)
        expected_bytes = config.num_blocks * spec.page_size_bytes * len(group.layer_names)
        if planned_bytes != expected_bytes:
            raise NotImplementedError("MLU V2 requires the homogeneous native KV memory plan")
        self.caches = {
            name: torch.zeros(shape, dtype=spec.dtype, device=device) for name in group.layer_names
        }

    def apply_scheduler_updates(self, output: SchedulerOutput) -> None:
        """Zero newly allocated pages, then apply native partial-prefix CoW copies."""
        zero_ids = output.new_block_ids_to_zero
        copies = output.kv_cache_block_copies
        if zero_ids:
            indices = torch.tensor(zero_ids, dtype=torch.long, device=self.device)
            for cache in self.caches.values():
                cache.index_fill_(1, indices, 0)
        if copies:
            src = torch.tensor(
                [copy.src_block_id for copy in copies], dtype=torch.long, device=self.device
            )
            dst = torch.tensor(
                [copy.dst_block_id for copy in copies], dtype=torch.long, device=self.device
            )
            for cache in self.caches.values():
                # Snapshot all sources before writes, including overlapping
                # copy endpoints. Cache ownership remains with the scheduler.
                cache.index_copy_(1, dst, cache.index_select(1, src))
