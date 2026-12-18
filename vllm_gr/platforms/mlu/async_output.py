# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Event-fenced native async output for a completed MLU Beam session."""

from __future__ import annotations

from threading import Lock
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput

from vllm_gr.v1.beam.batch_contracts import (
    BEAM_BATCH_PROTOCOL_VERSION,
    BeamBatchFailure,
    BeamBatchOutput,
    BeamBatchResult,
    BeamOutputOptions,
    BeamOutputSequence,
    BeamRequestOutput,
    BeamSequenceColumns,
)
from vllm_gr.v1.beam.dispatch import GR_WORKER_RESULT_ATTR, GRStageMetadata, GRWorkerResult

if TYPE_CHECKING:
    from .beam_runner import MLUBeamExecution


def attach_stage_receipt(
    output: ModelRunnerOutput,
    metadata: GRStageMetadata,
    terminal: BeamBatchResult | None = None,
    *,
    resources_released: bool = False,
    rejected: bool = False,
) -> ModelRunnerOutput:
    receipt = GRWorkerResult(
        metadata.session_id,
        metadata.dispatch_id,
        metadata.stage_index,
        0 if rejected else 1,
        metadata.output_device_state,
        rejected or metadata.is_last_stage,
        terminal,
        resources_released,
        metadata.owner_generation,
    )
    setattr(output, GR_WORKER_RESULT_ATTR, {metadata.session_id: receipt})
    return output


def _format_stopped_rows(
    tokens: np.ndarray,
    parents: np.ndarray | None,
    scores: np.ndarray,
    stop_ids: set[int],
    prompt_len: int,
    penalty: float,
    options: BeamOutputOptions,
) -> tuple[BeamOutputSequence, ...]:
    ranked = []
    for index, (row, raw_score) in enumerate(zip(tokens, scores, strict=True)):
        stop = next((i for i, token in enumerate(row) if token in stop_ids), None)
        length = len(row) if stop is None else stop + 1
        score = float(raw_score)
        rank = score / (float(prompt_len + length) ** penalty)
        ranked.append((rank, score, index, length, stop))
    ranked.sort(key=lambda item: (item[0], item[1], -item[2]), reverse=True)
    outputs = []
    for _, score, index, length, stop in ranked[: options.num_return_sequences]:
        end = length - (stop is not None and not options.include_stop_token)
        outputs.append(
            BeamOutputSequence(
                tuple(tokens[index, :end].tolist()),
                score if options.include_cumulative_logprob else None,
                tuple(parents[index, :end].tolist()) if parents is not None else (),
                "length" if stop is None else "stop",
                None if stop is None else int(tokens[index, stop]),
            )
        )
    return tuple(outputs)


def format_terminal(
    payload: torch.Tensor,
    metadata: GRStageMetadata,
    request_ids: tuple[str, ...],
    steps: int,
) -> BeamBatchResult:
    """Materialize owned terminal columns/rows after the D2H event completes."""
    options = metadata.output_options
    params = metadata.beam_params
    stop_ids = set(params.stop_token_ids) if not params.ignore_stop_tokens else set()
    prompt_lens = (
        metadata.num_prompt_tokens_by_request or (metadata.num_prompt_tokens,) if stop_ids else ()
    )
    packed = payload.numpy()
    items = []
    for i, rid in enumerate(request_ids):
        rows = packed[i, packed[i, :, -1] != 0]
        count = len(rows)
        if not count:
            return BeamBatchResult(
                BEAM_BATCH_PROTOCOL_VERSION,
                metadata.session_id,
                None,
                BeamBatchFailure("no_valid_beams", "No valid Beam candidates", i),
            )
        tokens = rows[:, :steps]
        parents = rows[:, steps : 2 * steps] if options.include_parent_beam_indices else None
        scores = (
            rows[:, -2].view(np.float32) if options.include_cumulative_logprob or stop_ids else None
        )
        sequences: BeamSequenceColumns | tuple[BeamOutputSequence, ...]
        if stop_ids:
            assert scores is not None
            sequences = _format_stopped_rows(
                tokens, parents, scores, stop_ids, prompt_lens[i], params.length_penalty, options
            )
        elif count >= 64:
            sequences = BeamSequenceColumns(
                count,
                steps,
                tokens.astype("<i4", copy=False).tobytes(),
                scores.astype("<f4", copy=False).tobytes() if scores is not None else None,
                parents.astype("<i4", copy=False).tobytes() if parents is not None else None,
            )
        else:
            sequences = tuple(
                BeamOutputSequence(
                    tuple(tokens[j].tolist()),
                    float(scores[j]) if scores is not None else None,
                    tuple(parents[j].tolist()) if parents is not None else (),
                    "length",
                    None,
                )
                for j in range(count)
            )
        items.append(BeamRequestOutput(i, rid, sequences))
    return BeamBatchResult(
        BEAM_BATCH_PROTOCOL_VERSION, metadata.session_id, BeamBatchOutput(tuple(items)), None
    )


class MLUAsyncBeamOutput(AsyncModelRunnerOutput):
    """Only the native output consumer waits and publishes the final receipt."""

    def __init__(
        self,
        owner: MLUBeamExecution,
        output: ModelRunnerOutput,
        metadata: GRStageMetadata,
        request_ids: tuple[str, ...],
        steps: int,
        source: torch.Tensor,
        payload: torch.Tensor,
        event: Any,
    ) -> None:
        self.owner = owner
        self.metadata = metadata
        self.request_ids = request_ids
        self.steps = steps
        self._model_output = output
        self._source: torch.Tensor | None = source
        self._payload: torch.Tensor | None = payload
        self._event = event
        self._output: ModelRunnerOutput | None = None
        self._error: BaseException | None = None
        self._lock = Lock()

    def get_kv_connector_output(self) -> None:
        return None

    def get_output(self) -> ModelRunnerOutput:
        with self._lock:
            if self._output is not None:
                return self._output
            if self._error is not None:
                raise self._error
            try:
                if self._event is not None:
                    self._event.synchronize()
            except BaseException as error:
                self.owner._failed = True
                self._error = error
                raise
            try:
                try:
                    assert self._payload is not None
                    terminal = format_terminal(
                        self._payload, self.metadata, self.request_ids, self.steps
                    )
                finally:
                    self.owner._complete_terminal(self)
                self._output = attach_stage_receipt(
                    self._model_output, self.metadata, terminal, resources_released=True
                )
                return self._output
            except BaseException as error:
                self._error = error
                raise
            finally:
                self._source = self._payload = None
