# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Worker-owned MLU Graphs for GR Beam Decode."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from ..attention.backend import BeamDecodeMetadata, MLUAttentionMetadata
from ..beam.state import PackedSuffixKV

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheLayerConfig

    from ..worker.model_runner import MLUModelRunner


@contextmanager
def _cleanup_on_graph_error(cleanup: Callable[..., Any], *args: Any) -> Iterator[None]:
    try:
        yield
    except BaseException as error:
        try:
            cleanup(*args)
        except BaseException as cleanup_error:
            error.add_note(f"MLU GR graph cleanup also failed: {cleanup_error!r}")
        raise


@dataclass(frozen=True)
class MLUGraphSettings:
    """Native MLU Graph capture policy translated from GR configuration."""

    max_batch: int
    batch_sizes: tuple[int, ...]
    prefill_kv_bound: int | None
    steps: int
    widths: tuple[int, ...]
    decode_graphs: bool
    width: int | None


@dataclass
class DecodeGraph:
    ids: torch.Tensor
    positions: torch.Tensor
    metadata: BeamDecodeMetadata
    suffix_bank: PackedSuffixKV
    graph: Any = None
    output: torch.Tensor | None = None

    @property
    def ready(self) -> bool:
        return self.graph is not None and self.output is not None


class MLUGraphManager:
    """Startup MLU Graph capture and runtime replay-only for GR Beam Decode."""

    def __init__(
        self,
        runner: MLUModelRunner,
        settings: MLUGraphSettings,
        options: Mapping[str, Any],
    ) -> None:
        self.runner = runner
        self.device = runner.device
        self.settings = settings
        self.options = options
        config = runner.vllm_config
        max_context = config.model_config.max_model_len
        block_size = config.cache_config.block_size
        max_tokens = config.scheduler_config.max_num_batched_tokens
        self.max_batch = settings.max_batch
        self.batch_sizes = tuple(b for b in settings.batch_sizes if b <= self.max_batch)
        self.max_kvlen = min(max_context, settings.prefill_kv_bound or max_context)
        self.steps = max(0, settings.steps)
        widths = set(settings.widths)
        if settings.decode_graphs and settings.width is not None:
            widths.add(settings.width)
        self.decode_shapes = tuple(
            (batch, width)
            for batch in reversed(self.batch_sizes)
            for width in sorted(widths, reverse=True)
            if settings.decode_graphs and self.steps and batch * width <= max_tokens
        )
        self.cols = (max_context + block_size - 1) // block_size
        self.decode: dict[tuple[int, int], DecodeGraph] = {}
        self.pool = None
        self.capture_stream = None
        self.replays = {"decode": 0}
        self.misses = 0
        self.decode_fallbacks = 0
        self.captured = False
        self._profile_cache_restore: ExitStack | None = None

    def _has_capture_shapes(self) -> bool:
        return bool(self.decode_shapes)

    def _has_graph_resources(self) -> bool:
        return (
            self.pool is not None
            or self.capture_stream is not None
            or bool(self.decode)
            or self._profile_cache_restore is not None
        )

    @torch.inference_mode()
    def reserved_bytes(self, configs: Mapping[str, KVCacheLayerConfig]) -> int:
        """Measure decode graph and suffix-bank device memory before KV allocation."""
        if not self._has_capture_shapes():
            return 0
        if self.runner.kv_cache is not None or self.captured or self._has_graph_resources():
            raise RuntimeError("MLU graph profiling requires unallocated KV and no live graphs")

        from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup

        from ..attention.kv_cache import PagedKVCache

        if not configs:
            raise ValueError("MLU graph profiling requires KV layers")
        first = next(iter(configs.values()))
        if any(layer != first for layer in configs.values()):
            raise NotImplementedError("MLU graph profiling requires homogeneous KV layers")
        group = KVCacheGroup.from_layers(configs)
        config = KVCacheConfig(
            num_blocks=0,
            kv_cache_tensors=[],
            kv_cache_groups=[group],
            kv_cache_layout=self.runner.vllm_config.cache_config.kv_cache_layout,
        )
        layers = self.runner.vllm_config.compilation_config.static_forward_context
        restore = self._profile_cache_restore = ExitStack()
        restore.callback(setattr, self.runner, "kv_cache", None)
        with _cleanup_on_graph_error(self.close):
            self.runner.kv_cache = PagedKVCache(config, self.device, extra_blocks=1)
            for name in configs:
                layer = layers[name]
                restore.callback(layer.bind_kv_cache, layer.kv_cache)
                layer.bind_kv_cache(self.runner.kv_cache.caches[name])
            self.runner.synchronize()
            torch.mlu.empty_cache()
            before = torch.mlu.mem_get_info(self.device)[0]
            self._capture_graphs()
            self.runner.synchronize()
            graph_bytes = max(0, before - torch.mlu.mem_get_info(self.device)[0])
        self.close()
        return int(graph_bytes)

    @torch.inference_mode()
    def capture_startup(self) -> bool:
        if self.captured:
            return bool(self.decode)
        if self._has_graph_resources():
            self.close()
        if not self._has_capture_shapes():
            self.captured = True
            return False
        if self.runner.kv_cache is None:
            raise RuntimeError("MLU graph capture requires persistent KV")
        with _cleanup_on_graph_error(self.close):
            self._capture_graphs()
        self.captured = True
        return bool(self.decode)

    def _capture_graphs(self) -> None:
        self.pool = torch.mlu.graph_pool_handle()
        self.capture_stream = torch.mlu.Stream(device=self.device)
        for batch, width in self.decode_shapes:
            self._capture_decode(batch, width)

    def _capture_decode(self, batch: int, width: int) -> None:
        cache = self.runner.kv_cache
        assert cache is not None and self.capture_stream is not None
        rows = batch * width
        bank = PackedSuffixKV.from_cache(cache.caches, batch, width, self.steps, self.device)
        table = torch.zeros((batch, self.cols), dtype=torch.int32, device=self.device)
        prefix = max(1, min(cache.block_size, max(1, self.max_kvlen - self.steps)))
        lengths = torch.full((batch,), prefix, dtype=torch.int32, device=self.device)
        cu_q = torch.arange(0, (batch + 1) * width, width, dtype=torch.int32, device=self.device)
        cu_kv = torch.arange(
            0, (batch + 1) * prefix, prefix, dtype=torch.int32, device=self.device
        )
        step_tensor = torch.zeros(1, dtype=torch.long, device=self.device)
        suffix_bt = torch.arange(rows, dtype=torch.int32, device=self.device).unsqueeze(1)
        suffix_lens = torch.ones(rows, dtype=torch.int32, device=self.device)
        metadata = BeamDecodeMetadata(
            block_table=table,
            prefix_lens=lengths,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_kv,
            max_prefix_len=self.max_kvlen,
            suffix_caches=bank.caches,
            decode_step=0,
            step_tensor=step_tensor,
            suffix_block_table=suffix_bt,
            suffix_context_lens=suffix_lens,
        )
        entry = DecodeGraph(
            ids=torch.zeros(rows, dtype=torch.long, device=self.device),
            positions=torch.full((rows,), prefix, dtype=torch.long, device=self.device),
            metadata=metadata,
            suffix_bank=bank,
        )
        self.decode[(batch, width)] = entry
        self.runner.synchronize()
        with torch.mlu.stream(self.capture_stream):
            self.runner._forward_hidden(entry.ids, entry.positions, metadata)
        self.runner.synchronize()
        graph = torch.mlu.MLUGraph()
        with torch.mlu.graph(graph, pool=self.pool, stream=self.capture_stream):
            entry.output = self.runner._forward_hidden(entry.ids, entry.positions, metadata)
        self.runner.synchronize()
        entry.graph = graph

    def decode_bank(self, batch: int, width: int, steps: int) -> PackedSuffixKV | None:
        entry = self.decode.get((batch, width))
        if entry is not None and entry.ready and entry.suffix_bank.steps == steps:
            return entry.suffix_bank
        return None

    @torch.inference_mode()
    def replay(
        self,
        ids: torch.Tensor,
        positions: torch.Tensor,
        metadata: BeamDecodeMetadata | MLUAttentionMetadata,
    ) -> torch.Tensor | None:
        if not isinstance(metadata, BeamDecodeMetadata):
            return None
        batch = metadata.prefix_lens.shape[0]
        width = ids.numel() // batch
        entry = self.decode.get((batch, width))
        if (
            entry is None
            or not entry.ready
            or metadata.suffix_caches is not entry.suffix_bank.caches
            or metadata.block_table.shape[1] > self.cols
            or metadata.max_prefix_len > self.max_kvlen
            or not 0 <= metadata.decode_step < self.steps
        ):
            self.misses += 1
            self.decode_fallbacks += 1
            return None
        target = entry.metadata
        entry.ids.copy_(ids)
        entry.positions.copy_(positions)
        target.block_table.zero_()
        target.block_table[:, : metadata.block_table.shape[1]].copy_(metadata.block_table)
        target.prefix_lens.copy_(metadata.prefix_lens)
        target.cu_seqlens_kv.copy_(metadata.cu_seqlens_kv)
        assert target.step_tensor is not None and target.suffix_context_lens is not None
        target.step_tensor.fill_(metadata.decode_step)
        target.suffix_context_lens.fill_(metadata.decode_step + 1)
        entry.graph.replay()
        self.replays["decode"] += 1
        return entry.output

    def status(self) -> dict[str, Any]:
        decode_shapes = sorted(shape for shape, entry in self.decode.items() if entry.ready)
        return {
            "mode": "mlu_graph" if decode_shapes else "eager",
            "decode_shapes": decode_shapes,
            "full_dispatches": self.replays["decode"],
            "fallbacks": self.decode_fallbacks,
            "decode_mode": "mlu_cascade",
            "max_kvlen": self.max_kvlen,
            "replays": dict(self.replays),
            "misses": self.misses,
        }

    def close(self) -> None:
        if self._has_graph_resources():
            self.runner.synchronize()
        try:
            with ExitStack() as cleanup:
                for entry in self.decode.values():
                    if entry.graph is not None:
                        cleanup.callback(entry.graph.reset)
        finally:
            self.decode.clear()
            self.pool = None
            self.capture_stream = None
            self.captured = False
            if self._profile_cache_restore is not None:
                restore, self._profile_cache_restore = self._profile_cache_restore, None
                restore.close()
                torch.mlu.empty_cache()
