# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Batched MLU Beam execution using native forward and Torch ops."""

from __future__ import annotations

import math
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from vllm_gr.config.models import ConstraintMode, configured_constraint_mode
from vllm_gr.logger import init_logger
from vllm_gr.ops.npu.unconstrained_topk import select_unconstrained_candidates
from vllm_gr.v1.beam.attention_pool import BeamAttentionPool
from vllm_gr.v1.beam.batch_contracts import (
    BeamBatchFailure,
    BeamBatchOutput,
    BeamBatchResult,
    BeamOutputSequence,
    BeamRequestOutput,
    validate_terminal_beam_batch_result,
)
from vllm_gr.v1.beam.dispatch import (
    GR_RETIRE_OUTPUT_ATTR,
    GR_RETIRE_RESULT_ATTR,
    GR_STAGE_OUTPUT_ATTR,
    GR_WORKER_RESULT_ATTR,
    GRRetireMetadata,
    GRRetireResult,
    GRStageKind,
    GRWorkerResult,
    validate_dispatch,
    validate_dispatch_session,
)
from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView
from vllm_gr.v1.worker.mlu.beam_decode_graph import MLUBeamDecodeGraph

logger = init_logger(__name__)


class _PrefillMatmulMode(TorchDispatchMode):
    """Use the same CNNL reduction for a prompt row on cache hits and misses."""

    def __init__(self) -> None:
        super().__init__()
        self.matmul = torch.ops.torch_mlu_ops.matmul_aot_inductor.default
        self.arg_names = tuple(arg.name for arg in self.matmul._schema.arguments)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is self.matmul:
            named = dict(zip(self.arg_names, args))
            named.update(kwargs or {})
            a, b = named["a"], named["b"]
            # TMO supports invariant 2D floating-point products without
            # activation fusion or a transpose of the left operand.
            if (
                a.ndim == b.ndim == 2
                and a.dtype in (torch.float16, torch.bfloat16)
                and b.dtype == a.dtype
                and not named["trans_a"]
                and named["act_mode"] == "none"
            ):
                named["batch_invariant"] = True
                return func(**named)
        return func(*args, **(kwargs or {}))


class _DecodeMatmulMode(TorchDispatchMode):
    """Preserve each prompt's native GEMM geometry within a Beam batch."""

    def __init__(self, batch_size: int, width: int) -> None:
        super().__init__()
        self.rows = batch_size * width
        self.width = width
        self.matmul = torch.ops.torch_mlu_ops.matmul_aot_inductor.default
        self.arg_names = tuple(arg.name for arg in self.matmul._schema.arguments)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is self.matmul:
            named = dict(zip(self.arg_names, args))
            named.update(kwargs or {})
            a, b = named["a"], named["b"]
            if (
                a.ndim == b.ndim == 2
                and a.shape[0] == self.rows
                and a.dtype in (torch.float16, torch.bfloat16)
                and b.dtype == a.dtype
                and not named["trans_a"]
                and named.get("a_scale_tensor") is None
                and named.get("b_scale_tensor") is None
            ):
                outputs = []
                for start in range(0, self.rows, self.width):
                    part = dict(named, a=a[start : start + self.width])
                    for key in ("bias", "c"):
                        value = named.get(key)
                        if value is not None and value.ndim == 2 and value.shape[0] == self.rows:
                            part[key] = value[start : start + self.width]
                    outputs.append(func(**part))
                return torch.cat(outputs)
        return func(*args, **(kwargs or {}))


class _RequestNormMode(TorchDispatchMode):
    """Keep native normalization reductions independent of other prompts."""

    def __init__(self, sizes: tuple[int, ...] | None = None) -> None:
        super().__init__()
        self.sizes = sizes
        self.norms = {
            op: tuple(arg.name for arg in op._schema.arguments)
            for op in (
                torch.ops.torch_mlu_ops.fused_layernorm_alloc.default,
                torch.ops.torch_mlu_ops.fused_layernorm.default,
            )
        }

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func not in self.norms:
            return func(*args, **(kwargs or {}))
        named = dict(zip(self.norms[func], args))
        named.update(kwargs or {})
        if self.sizes is None:
            from vllm.forward_context import get_forward_context
            from vllm_mlu.v1.attention.backends.utils import COMMON_METADATA_STR

            # Native Prefill can reorder requests and has variable query
            # lengths on prefix-cache hits. Use its actual physical layout.
            common: Any = get_forward_context().attn_metadata[COMMON_METADATA_STR]
            offsets = common.query_start_loc_cpu.tolist()
            self.sizes = tuple(end - start for start, end in zip(offsets, offsets[1:]))
        x = named["input"]
        if (
            x.shape[0] != sum(self.sizes)
            or named.get("quant_scale") is not None
            or named.get("dynamic_quant", False)
            or named.get("mx_quant", False)
        ):
            return func(*args, **(kwargs or {}))
        results = []
        start = 0
        for size in self.sizes:
            if not size:
                continue
            part = dict(named)
            for key in ("input", "residual", "out", "residual_out", "normed_out", "z_gated"):
                value = named.get(key)
                if value is not None:
                    part[key] = value[start : start + size]
            results.append(func(**part))
            start += size
        # The allocating variant returns a tensor list; the out variant
        # writes the sliced destination buffers and returns None.
        if results and results[0] is not None:
            return [torch.cat(parts) for parts in zip(*results)]
        return None


@dataclass
class MLUBeamSession:
    """Attention state for one active batch of MLU beams."""

    beam_width: int
    max_decode_steps: int
    pools: list[Any]
    batch_size: int = 1
    decode_step: int = 0
    slot: int = 0
    is_active: bool = True
    graph_inputs: MLUBeamDecodeGraph | None = None

    @property
    def context(self) -> MLUBeamSession:
        return self

    @property
    def attention_width(self) -> int:
        return self.batch_size * self.beam_width


class MLUBeamState:
    """Device-resident scores/history with the shared stable parent-order rule."""

    def __init__(self) -> None:
        self.tokens: torch.Tensor | None = None
        self.scores: torch.Tensor | None = None
        self.parents: torch.Tensor | None = None

    def advance(
        self, candidates: Any, width: int, *, batch_size: int = 1, final: bool
    ) -> torch.Tensor:
        # Keep each request's selection independent. Physical candidate rows
        # are request-major: one row at Prefill, then W rows at Decode.
        input_width = 1 if self.scores is None else self.scores.shape[1]
        if candidates.logprobs.shape[0] != batch_size * input_width:
            raise ValueError("MLU Beam candidates do not match the request batch")
        scores = candidates.logprobs.masked_fill(~candidates.valid_mask, -torch.inf)
        scores = scores.reshape(batch_size, input_width, -1)
        if self.scores is not None:
            scores = scores + self.scores[:, :, None]
        # Flattened order is (parent, candidate rank); stable sorting preserves
        # the CPU reference's tie rule. Group surviving nonterminal rows by
        # parent, as CUDA/NPU do, before preparing the next physical batch.
        flat_scores = scores.flatten(1)
        selected = torch.argsort(flat_scores, dim=1, descending=True, stable=True)[:, :width]
        parents = selected // scores.shape[2]
        if not final:
            order = torch.argsort(parents, dim=1, stable=True)
            selected, parents = selected.gather(1, order), parents.gather(1, order)
        tokens = candidates.token_ids.reshape(batch_size, -1).gather(1, selected).to(torch.int64)
        self.scores = flat_scores.gather(1, selected)
        history = self.tokens
        parent_history = self.parents
        self.tokens = (
            tokens[:, :, None]
            if history is None
            else torch.cat(
                (
                    history.gather(1, parents[:, :, None].expand(-1, -1, history.shape[2])),
                    tokens[:, :, None],
                ),
                dim=2,
            )
        )
        self.parents = (
            parents[:, :, None]
            if parent_history is None
            else torch.cat(
                (
                    parent_history.gather(
                        1, parents[:, :, None].expand(-1, -1, parent_history.shape[2])
                    ),
                    parents[:, :, None],
                ),
                dim=2,
            )
        )
        return parents


def _consume_native_state(worker: Any, output: Any) -> None:
    # CUDA V2's persistent Decode/retirement bookkeeping, using vendor methods.
    worker.finish_requests(output)
    worker.free_states(output)
    if output.scheduled_new_reqs:
        worker.add_requests(output)
    worker.update_requests(output)
    worker.block_tables.apply_staged_writes()


def _build_decode_common_metadata(
    *,
    width: int,
    seq_lens: tuple[int, ...],
    positions: torch.Tensor,
    prefix_blocks: torch.Tensor,
    slots: torch.Tensor,
) -> Any:
    """Describe physical one-token Beam rows to the vendor forward context."""
    from vllm_mlu.v1.attention.backends.utils import (
        MLUCommonAttentionMetadata,
        MLUInferMode,
    )

    device = positions.device
    rows = len(seq_lens) * width
    query_cpu = torch.arange(rows + 1, dtype=torch.int32, device="cpu")
    lengths_cpu = torch.tensor(seq_lens, dtype=torch.int32, device="cpu").repeat_interleave(width)
    query = query_cpu.to(device)
    # This is forward-context metadata, not a native paged-attention plan:
    # each row shares the native prefix, while GR's layer metadata owns the
    # separate suffix pools. PAD slots prevent native writes to shared KV.
    return MLUCommonAttentionMetadata(
        query_start_loc=query,
        query_start_loc_cpu=query_cpu,
        seq_lens=lengths_cpu.to(device),
        seq_lens_cpu_upper_bound=lengths_cpu,
        num_reqs=rows,
        num_actual_tokens=rows,
        max_query_len=1,
        max_seq_len=max(seq_lens),
        block_table_tensor=prefix_blocks.repeat_interleave(width, dim=0),
        slot_mapping=slots,
        causal=True,
        positions=positions,
        is_prefilling=torch.zeros(rows, dtype=torch.bool, device=device),
        seq_start_loc=torch.cat(
            (lengths_cpu.new_zeros(1), lengths_cpu.cumsum(0, dtype=torch.int32))
        ).to(device),
        num_prefill_query_tokens=0,
        num_prefill_kv_tokens=0,
        infer_mode=MLUInferMode.DECODE_ONLY,
    )


def _validate_capabilities(worker: Any, metadata: Any) -> None:
    from vllm_gr.config import GRConfig

    config = worker.vllm_config
    model, parallel = worker.model_config, worker.parallel_config
    if worker.device.type != "mlu":
        raise NotImplementedError("MLU Beam execution requires an MLU device")
    if not model.enforce_eager and (
        not GRConfig.from_vllm_config(config).beam_graph_enabled
        or model.hf_text_config.model_type != "qwen3"
    ):
        raise NotImplementedError("MLU graph execution requires Qwen3 and beam_graph_enabled")
    if not worker.use_async_scheduling or any(
        getattr(parallel, name, 1) != 1
        for name in (
            "tensor_parallel_size",
            "pipeline_parallel_size",
            "data_parallel_size",
            "decode_context_parallel_size",
            "prefill_context_parallel_size",
        )
    ):
        raise NotImplementedError("MLU eager Beam requires async scheduling and TP/PP/DP/CP=1")
    if (
        worker.speculative_config is not None
        or worker.lora_config is not None
        or model.is_encoder_decoder
        or getattr(model, "is_hybrid", False)
        or getattr(model, "is_multimodal_model", False)
        or config.kv_transfer_config is not None
        or getattr(config, "ec_transfer_config", None) is not None
        or (
            getattr(config, "aux_output_config", None)
            and config.aux_output_config.enable_return_routed_experts
        )
    ):
        raise NotImplementedError("MLU eager Beam currently requires a plain text decoder")
    if model.dtype not in (
        torch.float16,
        torch.bfloat16,
    ) or worker.cache_config.cache_dtype not in ("auto", "float16", "bfloat16"):
        raise NotImplementedError("MLU eager Beam requires unquantized FP16/BF16 KV")
    params = metadata.beam_params
    view = BeamBatchExecutionView.from_stage_metadata(metadata)
    gr = GRConfig.from_vllm_config(config)
    if (
        params.dynamic_beam_widths is not None
        or params.per_parent_beam_widths is not None
        or view.candidate_top_k < view.beam_width
        or not params.ignore_stop_tokens
        or configured_constraint_mode(gr) is not ConstraintMode.NONE
        or gr.beam_sid_stage_vocab
    ):
        raise NotImplementedError(
            "MLU eager Beam currently supports fixed widths, "
            "full-vocabulary unconstrained candidates and ignore_stop_tokens=True"
        )
    groups = worker.kv_cache_config.kv_cache_groups
    from vllm.v1.kv_cache_interface import FullAttentionSpec

    if len(groups) != 1 or not isinstance(groups[0].kv_cache_spec, FullAttentionSpec):
        raise NotImplementedError("MLU eager Beam requires one full-attention KV group")
    spec = groups[0].kv_cache_spec
    if getattr(spec, "head_size_v", spec.head_size) != spec.head_size:
        raise NotImplementedError("MLU Beam requires equal key/value head dimensions")


class MLUEagerBeamStageRunner:
    def __init__(self, worker: Any) -> None:
        self.worker = worker
        self.previous: Any = None
        self.dispatch_session: Any = None
        self.request: Any = None
        self.pending: Any = None
        self.logits: torch.Tensor | None = None
        self.state = MLUBeamState()
        self.attention_session: MLUBeamSession | None = None
        self.execution_error: Exception | None = None
        self.closed = False
        self.captured_graph = False
        self.graph_key: tuple[tuple[int, ...], int, int, int, tuple[int, ...]] | None = None

    def execute(self, scheduled: Any, original: Any, *args: Any, **kwargs: Any) -> None:
        if self.execution_error is not None:
            raise RuntimeError(
                "MLU Beam owner failed; retirement is required"
            ) from self.execution_error
        if self.closed or self.pending is not None:
            raise RuntimeError("MLU Beam sampling must consume the previous dispatch")
        session = self.dispatch_session or validate_dispatch_session(scheduled)
        (metadata,) = validate_dispatch(scheduled, previous=self.previous, session=session)
        _validate_capabilities(self.worker, metadata)
        if self.previous is None and metadata.session_init is None:
            raise ValueError("MLU Beam Prefill requires session_init")
        # Native v0.33 retains mutable request containers. This eager adapter
        # owns a complete host copy; it does not alter EngineCore's output.
        local = deepcopy(scheduled)
        self.dispatch_session = session
        if self.previous is None:
            self.request = metadata.session_init
        self.pending = metadata
        try:
            if metadata.kind is GRStageKind.PREFILL:
                with _PrefillMatmulMode(), ExitStack() as modes:
                    if len(metadata.request_ids) > 1:
                        modes.enter_context(_RequestNormMode())
                    result = original(self.worker, local, *args, **kwargs)
                native = self.worker.execute_model_state
                if result is not None or native is None or native.hidden_states is None:
                    raise RuntimeError("MLU Prefill did not publish native hidden states")
                batch = native.input_batch
                if len(batch.req_ids) != len(metadata.request_ids) or set(batch.req_ids) != set(
                    metadata.request_ids
                ):
                    raise RuntimeError("MLU Prefill requests differ from Beam metadata")
                # Native scheduling can reorder cached/uncached prompts. GR
                # state and result order always follow the submitted batch.
                native_rows = {req_id: index for index, req_id in enumerate(batch.req_ids)}
                order = [native_rows[req_id] for req_id in metadata.request_ids]
                hidden = native.hidden_states[batch.logits_indices][order]
                self.logits = self._compute_logits(hidden, rows_per_request=1)
                self.worker.postprocess_num_computed_tokens(batch)
                self.worker.execute_model_state = None
            else:
                _consume_native_state(self.worker, local)
                self.logits = self._decode(metadata)
        except Exception as error:
            self.execution_error = error
            self.worker.execute_model_state = None
            raise

    def _compute_logits(self, hidden: torch.Tensor, *, rows_per_request: int) -> torch.Tensor:
        # Native vocabulary projection can choose a different reduction for
        # different matrix heights. Keep each prompt's projection geometry
        # equal to its individual-request execution (1 row or W Beam rows).
        if hidden.shape[0] == rows_per_request:
            return self.worker.model.compute_logits(hidden)
        return torch.cat(
            [self.worker.model.compute_logits(part) for part in hidden.split(rows_per_request)]
        )

    def _decode(self, metadata: Any) -> torch.Tensor:
        from vllm.forward_context import BatchDescriptor, set_forward_context
        from vllm.model_executor.models.utils import extract_layer_index
        from vllm_mlu.model_executor.models.sp_utils import set_sp_forward_context
        from vllm_mlu.v1.attention.backends.utils import COMMON_METADATA_STR

        from vllm_gr.v1.attention.backends.beam_attn_metadata import (
            BeamAttentionMetadata,
        )

        worker = self.worker
        group = worker.kv_cache_config.kv_cache_groups[0]
        spec = group.kv_cache_spec
        width = metadata.beam_params.beam_width
        view = BeamBatchExecutionView.from_stage_metadata(metadata)
        batch_size, rows = view.batch_size, view.num_execution_rows
        if (
            self.state.tokens is None
            or metadata.kv_blocks is None
            or len(metadata.kv_blocks) != batch_size
        ):
            raise RuntimeError("MLU Decode requires previous winners and published KV blocks")
        prompts = view.num_prompt_tokens_by_request
        steps = metadata.beam_params.max_tokens - 1
        max_blocks = max(len(blocks) for blocks in metadata.kv_blocks)
        use_graph = not worker.model_config.enforce_eager
        if self.attention_session is None and use_graph:
            # Only one active GR session owns the runner. Retain one geometry
            # between calls and evict it before allocating a different shape.
            self.graph_key = (
                tuple(prompts),
                width,
                steps,
                max_blocks,
                tuple(cache.data_ptr() for cache in worker.kv_caches),
            )
            cached = getattr(worker, "_gr_mlu_decode_graph", None)
            worker._gr_mlu_decode_graph = None
            if cached is not None and cached[0] == self.graph_key:
                _, graph, cached_pools = cached
                graph.replays = 0
                self.attention_session = MLUBeamSession(
                    width, steps, cached_pools, batch_size=batch_size, graph_inputs=graph
                )
            del cached
        if self.attention_session is None:
            indices = [extract_layer_index(name) for name in group.layer_names]
            if len(set(indices)) != len(indices):
                raise NotImplementedError("MLU Beam requires one attention layer per model layer")
            pools: list[Any] = [None] * (max(indices) + 1)
            for index in indices:
                pools[index] = BeamAttentionPool(
                    1,
                    rows,
                    spec.num_kv_heads,
                    steps,
                    spec.head_size,
                    worker.device,
                    worker.dtype,
                )
            # The shared attention facade writes one flat request-major row
            # range. Each request owns W consecutive rows in this MLU pool.
            self.attention_session = MLUBeamSession(width, steps, pools, batch_size=batch_size)
        session = self.attention_session
        session.decode_step = metadata.decode_step
        positions_by_request = tuple(prompt + metadata.decode_step for prompt in prompts)
        seq_lens = tuple(position + 1 for position in positions_by_request)
        device = worker.device
        ids = self.state.tokens[:, :, -1].reshape(rows).contiguous()
        # Native MLU RoPE consumes int32 positions; preserve its buffer contract.
        positions = worker.input_buffers.positions.new_tensor(
            positions_by_request
        ).repeat_interleave(width)
        blocks = torch.tensor(
            [list(blocks) + [0] * (max_blocks - len(blocks)) for blocks in metadata.kv_blocks],
            dtype=torch.int32,
            device=device,
        )
        graph = None
        if use_graph:
            if session.graph_inputs is None:
                session.graph_inputs = MLUBeamDecodeGraph(
                    ids, positions, blocks, tuple(prompts), width, session.max_decode_steps
                )
            graph = session.graph_inputs
            if graph.prompts != tuple(prompts) or graph.blocks.shape != blocks.shape:
                raise RuntimeError("MLU Beam prefix geometry changed during a session")
            graph.update(ids, positions, blocks, metadata.decode_step)
            if graph.graph is not None:
                return graph.replay()
            ids, positions, blocks = graph.ids, graph.positions, graph.blocks
        query = torch.arange(batch_size + 1, dtype=torch.int32, device=device) * width
        lengths = torch.tensor(seq_lens, dtype=torch.int32, device=device)
        slots = torch.full((rows,), -1, dtype=torch.int64, device=device)
        attention = BeamAttentionMetadata(
            num_actual_tokens=rows,
            max_query_len=width,
            query_start_loc=query,
            max_seq_len=max(seq_lens),
            seq_lens=lengths,
            block_table=blocks,
            slot_mapping=slots,
            is_beam_decode=True,
            beam_session=session,
            prefix_indices=torch.arange(rows, dtype=torch.int64, device=device),
            num_prefix_indices=rows,
            prefix_cu_seqlens_q_device=query,
            prefix_seqlens_kv_device=torch.tensor(prompts, dtype=torch.int32, device=device),
            prefix_block_table=blocks,
            prefix_max_q_len=width,
            prefix_max_seq_len=max(prompts),
            suffix_max_q_len=1,
            block_size=spec.block_size,
            incremental_suffix_kv_len=metadata.decode_step + 1,
        )
        by_layer: dict[str, Any] = dict.fromkeys(group.layer_names, attention)
        by_layer[COMMON_METADATA_STR] = _build_decode_common_metadata(
            width=width,
            seq_lens=seq_lens,
            positions=positions,
            prefix_blocks=blocks,
            slots=slots,
        )
        # Match each prompt's W-row reductions while attention sees B * W rows.
        with ExitStack() as modes:
            if batch_size > 1:
                modes.enter_context(_DecodeMatmulMode(batch_size, width))
                modes.enter_context(_RequestNormMode((width,) * batch_size))
            with (
                set_forward_context(
                    by_layer,
                    worker.vllm_config,
                    num_tokens=rows,
                    batch_descriptor=BatchDescriptor(num_tokens=rows),
                    slot_mapping=dict.fromkeys(group.layer_names, slots),
                    skip_compiled=True,
                ),
                set_sp_forward_context(
                    by_layer,
                    worker.vllm_config,
                    rows,
                    positions=positions,
                    model=worker.model,
                ),
            ):
                hidden = worker.model(input_ids=ids, positions=positions)
                if graph is not None:
                    # Warm lazy vendor kernels before capturing the fixed forward.
                    # KV writes overwrite this step's slots and are idempotent.
                    self._compute_logits(hidden, rows_per_request=width)
                    # External metadata (notably the gathered row indices) must
                    # outlive all replays, including replays in later sessions.
                    graph.metadata = by_layer
                    from torch_mlu import mlu

                    graph.graph = mlu.MLUGraph()
                    self.captured_graph = True
                    with mlu.graph(graph.graph):
                        hidden = worker.model(input_ids=ids, positions=positions)
                        graph.logits = self._compute_logits(hidden, rows_per_request=width)
                    return graph.replay()
        return self._compute_logits(hidden, rows_per_request=width)

    def sample(self, grammar_output: Any = None) -> Any:
        if self.execution_error is not None:
            raise RuntimeError("MLU Beam execution failed") from self.execution_error
        if grammar_output is not None or self.pending is None or self.logits is None:
            raise RuntimeError("MLU Beam sampling requires one pending stage and no grammar")
        metadata = self.pending
        try:
            view = BeamBatchExecutionView.from_stage_metadata(metadata)
            if self.logits.ndim != 2 or self.logits.shape[0] != view.num_execution_rows:
                raise RuntimeError("MLU logits do not match the Beam execution rows")
            candidates = select_unconstrained_candidates(
                self.logits,
                torch.tensor([metadata.beam_params.temperature], device=self.logits.device),
                view.candidate_top_k,
            )
            parents = self.state.advance(
                candidates,
                view.beam_width,
                batch_size=view.batch_size,
                final=metadata.is_last_stage,
            )
            if self.attention_session is not None and not metadata.is_last_stage:
                # Read each parent's complete valid suffix before overwriting.
                # Device index_select materializes a separate tensor, so repeated
                # parents and cycles cannot overwrite data needed by another row.
                extent = metadata.decode_step + 1
                # Parent indices are local to each prompt. Offset them before
                # gathering the flat [B * W, ...] suffix storage.
                offsets = (
                    torch.arange(view.batch_size, device=parents.device)[:, None] * view.beam_width
                )
                parent_rows = (parents + offsets).flatten()
                for pool in self.attention_session.pools:
                    if pool is not None:
                        for cache in (pool.unshared_key, pool.unshared_value):
                            valid = cache[0, :, :, :extent]
                            valid.copy_(valid.index_select(0, parent_rows))
            terminal = self._terminal_result() if metadata.is_last_stage else None
            if metadata.is_last_stage:
                self.close()
                # The terminal receipt replaces the scheduler's retirement
                # dispatch. Release native request slots before acknowledging
                # completion, after device work and result copies have drained.
                from vllm.v1.core.sched.output import SchedulerOutput

                cleanup = SchedulerOutput.make_empty()
                cleanup.finished_req_ids.update(metadata.request_ids)
                _consume_native_state(self.worker, cleanup)

            from vllm.v1.outputs import ModelRunnerOutput

            output = ModelRunnerOutput(
                req_ids=list(metadata.request_ids),
                req_id_to_index={
                    req_id: index for index, req_id in enumerate(metadata.request_ids)
                },
                sampled_token_ids=[[0] for _ in metadata.request_ids],
            )
            setattr(
                output,
                GR_WORKER_RESULT_ATTR,
                {
                    metadata.session_id: GRWorkerResult(
                        metadata.session_id,
                        metadata.dispatch_id,
                        metadata.stage_index,
                        1,
                        metadata.output_device_state,
                        metadata.is_last_stage,
                        terminal_result=terminal,
                        resources_released=metadata.is_last_stage,
                        owner_generation=metadata.owner_generation,
                    )
                },
            )
            self.previous = metadata
            self.pending = self.logits = None
            self.worker.execute_model_state = None
            return output
        except Exception as error:
            self.execution_error = error
            raise

    def _terminal_result(self) -> BeamBatchResult:
        request = self.request
        options = request.output_options
        if self.state.tokens is None or self.state.scores is None or self.state.parents is None:
            raise RuntimeError(
                "Terminal MLU Beam result requires tokens, scores and parent history"
            )
        tokens = self.state.tokens.cpu().tolist()
        scores = self.state.scores.cpu().tolist()
        parents = self.state.parents.cpu().tolist()
        outputs = []
        failure = None
        for item_index, item in enumerate(request.items):
            sequences = tuple(
                BeamOutputSequence(
                    tuple(tokens[item_index][index]),
                    score if options.include_cumulative_logprob else None,
                    tuple(parents[item_index][index])
                    if options.include_parent_beam_indices
                    else (),
                    "length",
                    None,
                )
                for index, score in enumerate(scores[item_index])
                if math.isfinite(score)
            )[: options.num_return_sequences]
            if not sequences:
                failure = BeamBatchFailure(
                    "no_valid_beams", "No finite Beam candidates", item_index
                )
                break
            outputs.append(BeamRequestOutput(item_index, item.request.request_id, sequences))
        # All admitted paths have equal length and ignore stop tokens, so length
        # normalization cannot change the final score ordering.
        result = BeamBatchResult(
            request.protocol_version,
            request.batch_id,
            BeamBatchOutput(tuple(outputs)) if failure is None else None,
            failure,
        )
        validate_terminal_beam_batch_result(request, result)
        return result

    def close(self) -> None:
        # Finish device reads/writes on the current stream
        # before acknowledging release of the owner or dropping its KV buffers.
        getattr(torch, "mlu").current_stream(self.worker.device).synchronize()
        if self.attention_session is not None:
            if self.attention_session.graph_inputs is not None:
                graph = self.attention_session.graph_inputs
                logger.info(
                    "MLU Beam decode graph: captures=%d replays=%d",
                    int(self.captured_graph),
                    graph.replays,
                )
                if (
                    self.pending is not None
                    and self.pending.is_last_stage
                    and self.execution_error is None
                ):
                    self.worker._gr_mlu_decode_graph = (
                        self.graph_key,
                        graph,
                        list(self.attention_session.pools),
                    )
                self.attention_session.graph_inputs = None
            self.attention_session.is_active = False
            self.attention_session.pools.clear()
        self.attention_session = None
        self.state = MLUBeamState()
        self.logits = None
        self.closed = True


def execute_retirement(worker: Any, scheduled: Any) -> Any:
    metadata = getattr(scheduled, GR_RETIRE_OUTPUT_ATTR)
    if (
        not isinstance(metadata, GRRetireMetadata)
        or scheduled.total_num_scheduled_tokens
        or scheduled.num_scheduled_tokens
        or getattr(scheduled, GR_STAGE_OUTPUT_ATTR, None)
        or metadata.session_id not in scheduled.finished_req_ids
    ):
        raise ValueError("Invalid MLU Beam retirement frame")
    previous = getattr(worker, "_gr_mlu_retirement", None)
    if previous is not None and previous[0] == metadata:
        return previous[1]
    owner = getattr(worker, "_gr_mlu_stage_runner", None)
    if (
        owner is None
        or owner.closed
        or owner.pending is not None
        or owner.previous is None
        or owner.previous.session_id != metadata.session_id
        or owner.previous.owner_generation != metadata.owner_generation
    ):
        raise RuntimeError("MLU retirement has no matching drained Beam owner")
    cleanup = deepcopy(scheduled)
    cleanup.finished_req_ids.update(owner.previous.request_ids)
    _consume_native_state(worker, cleanup)
    owner.close()
    from vllm.v1.outputs import ModelRunnerOutput

    output = ModelRunnerOutput(req_ids=[], req_id_to_index={}, sampled_token_ids=[])
    setattr(
        output,
        GR_RETIRE_RESULT_ATTR,
        GRRetireResult(
            metadata.session_id,
            metadata.owner_generation,
            metadata.retire_id,
            True,
        ),
    )
    worker._gr_mlu_retirement = (metadata, output)
    return output


def close_stage_runner(worker: Any) -> None:
    owner = getattr(worker, "_gr_mlu_stage_runner", None)
    if owner is not None and not owner.closed:
        owner.close()
    worker._gr_mlu_decode_graph = None
    worker._gr_mlu_stage_runner = None
    worker._gr_mlu_retirement = None
    worker._gr_mlu_execution_error = None
