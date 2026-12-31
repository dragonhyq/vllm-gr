# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Event-fenced native async output for a completed MLU Beam session."""

from __future__ import annotations

from threading import Lock
from typing import Any, Protocol

import torch
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput


class BeamOutputHandler(Protocol):
    """Caller-owned formatting and receipt attachment after the D2H fence."""

    def format_terminal(
        self,
        payload: torch.Tensor,
        metadata: Any,
        request_ids: tuple[str, ...],
        steps: int,
    ) -> Any: ...

    def attach_stage_receipt(
        self,
        output: ModelRunnerOutput,
        metadata: Any,
        terminal: Any = None,
        *,
        resources_released: bool = False,
        rejected: bool = False,
    ) -> ModelRunnerOutput: ...


class MLUAsyncBeamOutput(AsyncModelRunnerOutput):
    """Only the native output consumer waits and publishes the final receipt."""

    def __init__(
        self,
        owner: Any,
        output: ModelRunnerOutput,
        metadata: Any,
        request_ids: tuple[str, ...],
        steps: int,
        source: torch.Tensor,
        payload: torch.Tensor,
        event: Any,
        output_handler: BeamOutputHandler,
    ) -> None:
        self.owner = owner
        self.metadata = metadata
        self.request_ids = request_ids
        self.steps = steps
        self._model_output = output
        self._source: torch.Tensor | None = source
        self._payload: torch.Tensor | None = payload
        self._event = event
        self._output_handler = output_handler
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
                    terminal = self._output_handler.format_terminal(
                        self._payload, self.metadata, self.request_ids, self.steps
                    )
                finally:
                    self.owner._complete_terminal(self)
                self._output = self._output_handler.attach_stage_receipt(
                    self._model_output, self.metadata, terminal, resources_released=True
                )
                return self._output
            except BaseException as error:
                self._error = error
                raise
            finally:
                self._source = self._payload = None
