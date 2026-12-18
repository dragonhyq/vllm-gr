# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Owned Eager MLU Beam stages; native Scheduler retains logical request accounting."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import torch
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput

from vllm_gr.constraints.backend import ConstraintMetadata
from vllm_gr.v1.beam.admission import beam_execution_batch_limit
from vllm_gr.v1.beam.batch_contracts import (
    BEAM_BATCH_PROTOCOL_VERSION,
    BeamBatchFailure,
    BeamBatchResult,
)
from vllm_gr.v1.beam.dispatch import (
    GR_RETIRE_OUTPUT_ATTR,
    GR_RETIRE_RESULT_ATTR,
    GR_STAGE_OUTPUT_ATTR,
    GRDispatchSession,
    GRRetireMetadata,
    GRRetireResult,
    GRStageKind,
    GRStageMetadata,
    validate_dispatch_session,
    validate_dispatch_step,
)
from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView
from vllm_gr.v1.worker.model_runner_contracts import UserKVGraphReplayRejected

from .async_output import MLUAsyncBeamOutput, attach_stage_receipt
from .attention import BeamDecodeMetadata
from .beam_state import BeamState, PackedSuffixKV, advance_beams
from .candidates import (
    MLUConstraintBackend,
    StageProjection,
    StageVocabulary,
    build_sid_stage_vocab,
    select_sid_stage_candidates,
    select_unconstrained_candidates,
)

if TYPE_CHECKING:
    from vllm.config import SchedulerConfig
    from vllm.v1.core.sched.output import SchedulerOutput

    from vllm_gr.config import GRConfig
    from vllm_gr.constraints.versioned_table import VersionedConstraintTable

    from .model_runner import MLUModelRunner


def beam_capacity(gr: GRConfig, scheduler: SchedulerConfig) -> tuple[int, int]:
    """Size logical Beam state separately from the physical Decode input rows."""
    budget = scheduler.max_num_batched_tokens
    limit = min(beam_execution_batch_limit(scheduler), budget)
    sizes = gr.deployment.beam_batch_sizes
    batch = max((size for size in sizes if size <= limit), default=0)
    if not batch:
        raise ValueError(f"No gr.beam_batch_sizes={list(sizes)} fit the scheduler limit {limit}")
    return batch, min(batch * gr.beam_max_width, budget)


def prepare_constraint_backend(
    runner: MLUModelRunner,
    backend: MLUConstraintBackend,
    *,
    stage_lm_head: bool,
) -> None:
    """Prepare compact data and projection only for the selected plan."""
    backend.prepare_stage_vocab(stage_lm_head)
    if stage_lm_head and backend.stage_vocab is not None:
        backend.refresh_stage_projection(runner.get_model())


def _retire_bound(runner: MLUModelRunner, frame: SchedulerOutput) -> ModelRunnerOutput:
    execution = runner.beam_execution
    assert execution is not None
    metadata = getattr(frame, GR_RETIRE_OUTPUT_ATTR)
    owns_active = (
        execution.session is not None
        and execution.session.session_id == metadata.session_id
        and execution.owner_generation == metadata.owner_generation
    )
    result = execution.retire(frame)
    if owns_active and isinstance(runner._gr_pending_stage_sample, Exception):
        runner._gr_pending_stage_sample = False
    return result


def _logical_output(ids: Iterable[str] = (), *, rejected: bool = False) -> ModelRunnerOutput:
    req_ids = list(ids)
    output = ModelRunnerOutput(
        req_ids=req_ids, sampled_token_ids=[[] if rejected else [0] for _ in req_ids]
    )
    output.req_id_to_index = {rid: index for index, rid in enumerate(req_ids)}
    return output


def _validation_frame(frame: SchedulerOutput) -> SimpleNamespace:
    """View the 0.34 native schedule through GR's shared stage validator."""
    cached = frame.scheduled_cached_reqs
    return SimpleNamespace(
        gr_stage_metadata=getattr(frame, GR_STAGE_OUTPUT_ATTR),
        num_scheduled_tokens=frame.num_scheduled_tokens,
        total_num_scheduled_tokens=frame.total_num_scheduled_tokens,
        scheduled_new_reqs=frame.scheduled_new_reqs,
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=cached.req_ids,
            num_computed_tokens=cached.num_computed_tokens,
            resumed_req_ids=(),
        ),
    )


class MLUBeamExecution:
    def __init__(
        self,
        runner: MLUModelRunner,
        gr_config: GRConfig,
        options: Mapping[str, Any],
        constraint_backend: MLUConstraintBackend | VersionedConstraintTable | None = None,
        tokenizer: Any = None,
    ) -> None:
        self.runner = runner
        self.gr_config = gr_config
        self.constraint_backend = constraint_backend
        self.stage_lm_head = bool(options.get("stage_lm_head"))
        self.sid_vocab: StageVocabulary | None = None
        self.projection: StageProjection | None = None
        if gr_config.beam_sid_stage_vocab:
            if tokenizer is None:
                raise ValueError("SID stage vocabulary requires the model tokenizer")
            self.sid_vocab = build_sid_stage_vocab(
                tokenizer, runner.vllm_config.model_config.hf_config.vocab_size, runner.device
            )
        if constraint_backend is not None:
            from vllm_gr.constraints.versioned_table import VersionedConstraintTable

            if not isinstance(constraint_backend, VersionedConstraintTable):
                prepare_constraint_backend(
                    runner, constraint_backend, stage_lm_head=self.stage_lm_head
                )
        elif self.stage_lm_head:
            if self.sid_vocab is None:
                raise ValueError("Stage LM Head needs an available stage vocabulary")
            self.projection = StageProjection.from_model(runner.get_model(), self.sid_vocab)

        self.session: GRDispatchSession | None = None
        self.owner_generation: int | None = None
        self.previous: GRStageMetadata | None = None
        self.pending: tuple[GRStageMetadata, BeamBatchExecutionView, torch.Tensor | None] | None = (
            None
        )
        self.beams: BeamState | None = None
        self.suffix: PackedSuffixKV | None = None
        self._suffix_scratch: torch.Tensor | None = None
        self._temperatures: torch.Tensor | None = None
        self._prefix_lens: torch.Tensor | None = None
        self._prefix_cu_kv: torch.Tensor | None = None
        self._max_prefix_len = 0
        self._decode_positions: tuple[torch.Tensor, ...] = ()
        self._prompt_block_rows: tuple[tuple[int, ...], ...] = ()
        self._decode_block_table: torch.Tensor | None = None
        self.trie_ids: tuple[int, ...] = ()
        self.request_ids: tuple[str, ...] = ()
        self.last_retirement: GRRetireMetadata | None = None
        self._failed = False
        self._active_version: int | None = None
        self._active_backend: MLUConstraintBackend | None = None
        self._terminal_pending: MLUAsyncBeamOutput | None = None
        self._terminal_copy_stream: Any = None
        self._terminal_host_buffer: torch.Tensor | None = None
        self._terminal_source: torch.Tensor | None = None
        self._rejected_stage: tuple[int, BeamBatchResult] | None = None

    def assert_drained(self) -> None:
        if (
            self.session is not None
            or self.pending is not None
            or self._terminal_pending is not None
        ):
            raise RuntimeError("Weight reload requires a drained GR session")

    def refresh_projection_weights(self) -> None:
        """Rebuild derived LM-head rows for every retained table after reload."""
        from vllm_gr.constraints.versioned_table import VersionedConstraintTable

        self.assert_drained()
        if not self.stage_lm_head:
            return
        if isinstance(self.constraint_backend, VersionedConstraintTable):
            for backend in self.constraint_backend.tables.values():
                prepare_constraint_backend(self.runner, backend, stage_lm_head=True)
        elif self.constraint_backend is not None:
            prepare_constraint_backend(self.runner, self.constraint_backend, stage_lm_head=True)
        elif self.sid_vocab is not None:
            projection = StageProjection.from_model(self.runner.get_model(), self.sid_vocab)
            if self.projection is not None:
                self.projection.close()
            self.projection = projection

    def suffix_memory_bytes(self) -> int:
        """Budget the active suffix plus a second bank during parent reorder."""
        model = self.runner.vllm_config.model_config
        hf = model.hf_config
        _, rows = beam_capacity(self.gr_config, self.runner.vllm_config.scheduler_config)
        steps = max(0, self.gr_config.beam_max_decode_steps - 1)
        return (
            4
            * hf.num_hidden_layers
            * rows
            * hf.num_key_value_heads
            * steps
            * hf.head_dim
            * torch.empty((), dtype=model.dtype).element_size()
        )

    def execute(self, frame: SchedulerOutput) -> None:
        from vllm_gr.constraints.versioned_table import VersionedConstraintTable

        if self._failed:
            raise RuntimeError("Failed GR stage requires retirement")
        if self._terminal_pending is not None:
            raise RuntimeError("GR terminal output must be consumed before a new stage")
        if self.pending is not None:
            raise RuntimeError("GR sample must consume the previous stage")
        validation = _validation_frame(frame)
        session = self.session or validate_dispatch_session(validation)
        (metadata,) = validate_dispatch_step(validation, session, previous=self.previous)
        view = BeamBatchExecutionView.from_stage_metadata(metadata)
        if self.session is None:
            self.session = session
            self.owner_generation = metadata.owner_generation
            self.request_ids = view.request_ids
        try:
            if self._rejected_stage is not None:
                self.pending = metadata, view, None
                return None
            if metadata.kind is GRStageKind.PREFILL:
                if metadata.session_init is None:
                    raise ValueError("GR Prefill requires session_init")
                if isinstance(self.constraint_backend, VersionedConstraintTable):
                    self._active_version, self._active_backend = self.constraint_backend.acquire()
                else:
                    self._active_backend = self.constraint_backend
                self.trie_ids = tuple(item.trie_id for item in metadata.session_init.items)
                self._prepare_session_inputs(metadata, view)
                result = self.runner.execute_step(
                    frame,
                    decode_token_ids={},
                    logits_projection=self._projection(metadata.stage_index),
                    output_request_ids=view.request_ids,
                    prepare_prefix_table=(
                        self._prepare_prefix_table if self._prefix_lens is not None else None
                    ),
                )
                logits = result.logits
            else:
                logits = self._decode(frame, metadata, view)
            self.pending = metadata, view, logits
            return None
        except UserKVGraphReplayRejected as error:
            self._rejected_stage = (
                metadata.dispatch_id,
                BeamBatchResult(
                    BEAM_BATCH_PROTOCOL_VERSION,
                    metadata.session_id,
                    None,
                    BeamBatchFailure("user_kv_replay_rejected", str(error), None),
                ),
            )
            self.pending = metadata, view, None
            return None
        except BaseException:
            self._failed = True
            raise

    def _prepare_session_inputs(
        self, metadata: GRStageMetadata, view: BeamBatchExecutionView
    ) -> None:
        params = metadata.beam_params
        device = self.runner.device
        self._temperatures = torch.tensor([params.temperature], dtype=torch.float32, device=device)
        if params.max_tokens == 1:
            return
        lengths = view.num_prompt_tokens_by_request
        self._prefix_lens = torch.tensor(lengths, dtype=torch.int32, device=device)
        cu_kv = [0]
        for length in lengths:
            cu_kv.append(cu_kv[-1] + length)
        self._prefix_cu_kv = torch.tensor(cu_kv, dtype=torch.int32, device=device)
        self._max_prefix_len = max(lengths)
        widths = params.dynamic_beam_widths or (params.beam_width,) * params.max_tokens
        positions = [
            tuple(p + step for p in lengths for _ in range(width))
            for step, width in enumerate(widths[: params.max_tokens - 1])
        ]
        self._decode_positions = torch.tensor(
            tuple(p for stage in positions for p in stage), dtype=torch.long, device=device
        ).split(tuple(map(len, positions)))

    def _prepare_prefix_table(
        self,
        req_ids: tuple[str, ...],
        rows: tuple[tuple[int, ...], ...],
        table: torch.Tensor,
    ) -> None:
        if req_ids == self.request_ids:
            self._prompt_block_rows = rows
            self._decode_block_table = table
        else:
            order = tuple(req_ids.index(rid) for rid in self.request_ids)
            self._prompt_block_rows = tuple(rows[i] for i in order)
            self._decode_block_table = table.index_select(
                0, torch.tensor(order, dtype=torch.long, device=table.device)
            )

    def _refresh_prompt_table(self, rows: tuple[tuple[int, ...], ...]) -> torch.Tensor:
        if rows != self._prompt_block_rows:
            max_blocks = max(map(len, rows))
            self._decode_block_table = torch.tensor(
                [row + (0,) * (max_blocks - len(row)) for row in rows],
                dtype=torch.int32,
                device=self.runner.device,
            )
            self._prompt_block_rows = rows
        assert self._decode_block_table is not None
        return self._decode_block_table

    def _projection(self, stage_index: int) -> Callable[[torch.Tensor], torch.Tensor] | None:
        if not self.stage_lm_head:
            return None
        projection = (
            self._active_backend.stage_projection
            if self._active_backend is not None
            else self.projection
        )
        if projection is None:
            if self._active_backend is not None and self._active_backend.stage_vocab is None:
                return None
            raise RuntimeError("Stage LM Head projection has not been prepared")
        return lambda hidden: projection.compute_logits(hidden, stage_index)

    def _suffix_bank(self, batch: int, width: int, steps: int) -> PackedSuffixKV:
        graph = getattr(self.runner, "graph_manager", None)
        if graph is not None:
            bank = graph.decode_bank(batch, width, steps)
            if bank is not None:
                return bank
        return PackedSuffixKV.from_cache(
            self.runner.kv_cache.caches, batch, width, steps, self.runner.device
        )

    def _decode(
        self,
        frame: SchedulerOutput,
        metadata: GRStageMetadata,
        view: BeamBatchExecutionView,
    ) -> torch.Tensor:
        runner = self.runner
        cache = runner.kv_cache
        if self.beams is None or self.beams.width != view.input_width:
            raise RuntimeError("GR Decode has no matching previous device state")
        states, _ = runner.prepare_inputs(
            frame, decode_token_ids=dict.fromkeys(view.request_ids, 0)
        )
        cache.apply_scheduler_updates(frame)
        step = metadata.decode_step
        batch, width = view.batch_size, view.input_width
        if self.suffix is None:
            steps = metadata.beam_params.max_tokens - 1
            graph = getattr(runner, "graph_manager", None)
            if graph is not None and graph.decode and steps <= graph.steps:
                steps = graph.steps
            self.suffix = self._suffix_bank(batch, width, steps)
            self.suffix.reset()
        if (
            not metadata.is_last_stage
            and view.output_width == width
            and self._suffix_scratch is None
        ):
            self._suffix_scratch = self.suffix.new_scratch()
        rows = tuple(
            states[req_id].block_ids[: (prompt_len + cache.block_size - 1) // cache.block_size]
            for req_id, prompt_len in zip(view.request_ids, view.num_prompt_tokens_by_request)
        )
        table = self._refresh_prompt_table(rows)
        cu_q = torch.arange(0, (batch + 1) * width, width, dtype=torch.int32, device=runner.device)
        attn = BeamDecodeMetadata(
            block_table=table,
            prefix_lens=self._prefix_lens,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=self._prefix_cu_kv,
            max_prefix_len=self._max_prefix_len,
            suffix_caches=self.suffix.caches,
            decode_step=step,
        )
        tokens = self.beams.latest_token_ids.reshape(-1).contiguous()
        positions = self._decode_positions[step]
        logits = runner._forward(
            tokens,
            positions,
            tuple(range(batch * width)),
            attn,
            logits_projection=self._projection(metadata.stage_index),
        )
        runner.requests = states
        return logits

    def sample(self) -> ModelRunnerOutput | AsyncModelRunnerOutput:
        try:
            return self._sample_stage()
        except BaseException:
            if self.session is not None:
                self._failed = True
                self.pending = None
            raise

    def _sample_stage(self) -> ModelRunnerOutput | AsyncModelRunnerOutput:
        if self.pending is None:
            raise RuntimeError("GR sample has no corresponding execute stage")
        metadata, view, logits = self.pending
        self.pending = None
        if self._rejected_stage is not None:
            failed_dispatch, failure = self._rejected_stage
            self.previous = metadata
            return attach_stage_receipt(
                _logical_output(view.request_ids, rejected=True),
                metadata,
                failure if metadata.dispatch_id == failed_dispatch else None,
                rejected=True,
            )
        temperatures = self._temperatures
        if self._active_backend is not None:
            prefixes = torch.zeros(
                (view.num_execution_rows, 3), dtype=torch.int32, device=logits.device
            )
            if self.beams is not None:
                prefixes[:, : metadata.stage_index].copy_(
                    self.beams.sequences.reshape(view.num_execution_rows, -1).to(torch.int32)
                )
            candidates = self._active_backend.select_for_rows(
                logits.contiguous(),
                ConstraintMetadata(
                    prefixes, temperatures, metadata.stage_index, view.candidate_top_k
                ),
                view.expand_per_request(self.trie_ids),
            )
        elif self.sid_vocab is not None:
            candidates = select_sid_stage_candidates(
                logits,
                temperatures,
                view.candidate_top_k,
                metadata.stage_index,
                self.sid_vocab,
                compact_logits=self.projection is not None,
            )
        else:
            candidates = select_unconstrained_candidates(
                logits,
                temperatures,
                view.candidate_top_k,
            )

        state, parents = advance_beams(
            self.beams,
            candidates.token_ids,
            candidates.logprobs,
            candidates.valid_mask,
            batch_size=view.batch_size,
            output_width=view.output_width,
        )
        self.beams = state
        self.previous = metadata
        output = _logical_output(view.request_ids)
        if metadata.is_last_stage:
            return self._terminal(metadata, view, output)
        if metadata.kind is GRStageKind.DECODE:
            self._reorder_suffix(view, parents)
        return attach_stage_receipt(output, metadata)

    def _reorder_suffix(
        self, view: BeamBatchExecutionView, parent_indices: torch.Tensor
    ) -> None:
        assert self.suffix is not None
        target = self.suffix
        if view.input_width != view.output_width:
            self._suffix_scratch = None
            target = self._suffix_bank(view.batch_size, view.output_width, self.suffix.steps)
        self.suffix.reorder_to(target, parent_indices, self._suffix_scratch)
        self.suffix = target

    def _pack_terminal(self, metadata: GRStageMetadata) -> tuple[torch.Tensor, int]:
        options = metadata.output_options
        assert self.beams is not None
        params = metadata.beam_params
        stop_aware = not params.ignore_stop_tokens and bool(params.stop_token_ids)
        result = (
            self.beams
            if stop_aware
            else self.beams.results(min(options.num_return_sequences, self.beams.width))
        )
        fields = [result.sequences.to(torch.int32)]
        if options.include_parent_beam_indices:
            assert result.parent_history is not None
            fields.append(result.parent_history.to(torch.int32))
        if options.include_cumulative_logprob or stop_aware:
            fields.append(result.scores.view(torch.int32).unsqueeze(-1))
        fields.append(result.valid_mask.to(torch.int32).unsqueeze(-1))
        return torch.cat(fields, dim=-1), result.steps

    def _copy_terminal(self, packed: torch.Tensor) -> tuple[torch.Tensor, Any]:
        if packed.device.type != "mlu":
            return packed.to(device="cpu", copy=True), None
        if self._terminal_copy_stream is None:
            self._terminal_copy_stream = torch.mlu.Stream(device=packed.device)
        if self._terminal_host_buffer is None or self._terminal_host_buffer.shape != packed.shape:
            self._terminal_host_buffer = torch.empty(
                packed.shape, dtype=torch.int32, device="cpu", pin_memory=True
            )
        stream = self._terminal_copy_stream
        serving = torch.mlu.current_stream(packed.device)
        event = torch.mlu.Event()
        with torch.mlu.stream(stream):
            stream.wait_stream(serving)
            self._terminal_host_buffer.copy_(packed, non_blocking=True)
            event.record(stream)
        return self._terminal_host_buffer, event

    def _terminal(
        self,
        metadata: GRStageMetadata,
        view: BeamBatchExecutionView,
        output: ModelRunnerOutput,
    ) -> MLUAsyncBeamOutput:
        packed, steps = self._pack_terminal(metadata)
        self._terminal_source = packed
        payload, event = self._copy_terminal(packed)
        result = MLUAsyncBeamOutput(
            self, output, metadata, view.request_ids, steps, packed, payload, event
        )
        self._terminal_pending = result
        self._terminal_source = None
        return result

    def _complete_terminal(self, output: MLUAsyncBeamOutput) -> None:
        if self._terminal_pending is not output:
            raise RuntimeError("GR terminal output no longer owns its session")
        try:
            self._release_after_fence()
        finally:
            self._terminal_pending = None

    def _release(self) -> None:
        terminal = self._terminal_pending
        if terminal is not None:
            terminal.get_output()
            return
        self.runner.synchronize()
        self._release_after_fence()

    def _release_after_fence(self) -> None:
        self._terminal_source = None
        for rid in self.request_ids:
            self.runner.requests.pop(rid, None)
        self.request_ids = ()
        self.session = self.previous = self.pending = self.beams = None
        self.owner_generation = None
        self._failed = False
        self._rejected_stage = None
        self.suffix = None
        self._suffix_scratch = None
        self._temperatures = None
        self._prefix_lens = None
        self._prefix_cu_kv = None
        self._max_prefix_len = 0
        self._decode_positions = ()
        self._prompt_block_rows = ()
        self._decode_block_table = None
        self.trie_ids = ()
        version, self._active_version = self._active_version, None
        self._active_backend = None
        if version is not None:
            self.constraint_backend.release(version)

    def retire(self, frame: SchedulerOutput) -> ModelRunnerOutput:
        metadata = getattr(frame, GR_RETIRE_OUTPUT_ATTR)
        if frame.total_num_scheduled_tokens or getattr(frame, GR_STAGE_OUTPUT_ATTR, None):
            raise ValueError("Retirement must not contain model work")
        if metadata != self.last_retirement:
            terminal = self._terminal_pending
            if terminal is not None:
                if terminal.metadata.session_id != metadata.session_id:
                    raise ValueError("Retirement does not own the active session")
                if terminal.metadata.owner_generation != metadata.owner_generation:
                    raise ValueError("Retirement owner generation changed")
                terminal.get_output()
            elif self.session is not None:
                if self.session.session_id != metadata.session_id:
                    raise ValueError("Retirement does not own the active session")
                if self.owner_generation != metadata.owner_generation:
                    raise ValueError("Retirement owner generation changed")
                if self.pending is not None and not self._failed:
                    raise RuntimeError("Retirement requires a drained GR stage")
                self._release()
            self.last_retirement = metadata
        output = _logical_output()
        setattr(
            output,
            GR_RETIRE_RESULT_ATTR,
            GRRetireResult(
                metadata.session_id, metadata.owner_generation, metadata.retire_id, True
            ),
        )
        return output

    def cancel_finished(self, ids: Iterable[str]) -> None:
        if set(ids).intersection(self.request_ids):
            raise RuntimeError("Active Beam resources require a retirement frame")
        for rid in ids:
            self.runner.requests.pop(rid, None)

    def close(self) -> None:
        if self.session is not None or self._terminal_pending is not None:
            self._release()
        self._terminal_host_buffer = None
        self._terminal_copy_stream = None
        if self.projection is not None:
            self.projection.close()
            self.projection = None
