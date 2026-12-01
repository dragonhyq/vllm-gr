# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Method wrappers used by the explicit MLU GR ModelRunner subclass."""

from __future__ import annotations

from functools import wraps
from typing import Any

from vllm_gr.v1.beam.dispatch import GR_RETIRE_OUTPUT_ATTR, GR_STAGE_OUTPUT_ATTR
from vllm_gr.v1.worker.runner import close_gr_attention, require_gr_runner


def _guard_execute(original: Any) -> Any:
    @wraps(original)
    def execute(self: Any, scheduler_output: Any, *args: Any, **kwargs: Any) -> Any:
        from .beam_stage_runner import MLUEagerBeamStageRunner, execute_retirement

        try:
            if getattr(scheduler_output, "beam_data", None):
                raise NotImplementedError("MLU V2 does not support legacy beam_data frames")
            if getattr(scheduler_output, GR_RETIRE_OUTPUT_ATTR, None) is not None:
                require_gr_runner(self)
                output = execute_retirement(self, scheduler_output)
                self._gr_mlu_execution_error = None
                return output
            if getattr(scheduler_output, GR_STAGE_OUTPUT_ATTR, None):
                require_gr_runner(self)
                owner = getattr(self, "_gr_mlu_stage_runner", None)
                if owner is None or owner.closed:
                    owner = MLUEagerBeamStageRunner(self)
                    self._gr_mlu_stage_runner = owner
                output = owner.execute(scheduler_output, original, *args, **kwargs)
                self._gr_pending_stage_sample = True
                return output
            return original(self, scheduler_output, *args, **kwargs)
        except Exception as error:
            # Async workers may sample after an execute failure. Never let that
            # consume stale native logits from an earlier request.
            self._gr_mlu_execution_error = error
            self._gr_pending_stage_sample = error
            raise error

    return execute


def _guard_sample(original: Any) -> Any:
    @wraps(original)
    def sample(self: Any, *args: Any, **kwargs: Any) -> Any:
        self._gr_pending_stage_sample = False
        error = getattr(self, "_gr_mlu_execution_error", None)
        if error is not None:
            raise error
        owner = getattr(self, "_gr_mlu_stage_runner", None)
        if owner is not None and (owner.pending is not None or owner.execution_error is not None):
            return owner.sample(*args, **kwargs)
        return original(self, *args, **kwargs)

    return sample


def _close_on_shutdown(original: Any) -> Any:
    @wraps(original)
    def shutdown(self: Any, *args: Any, **kwargs: Any) -> Any:
        from .beam_stage_runner import close_stage_runner

        try:
            close_stage_runner(self)
            return original(self, *args, **kwargs)
        finally:
            close_gr_attention(self)

    return shutdown
