# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host contracts for native request lifetime in the eager MLU Beam adapter."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.core.sched.output import SchedulerOutput

from vllm_gr.v1.beam.dispatch import (
    GR_RETIRE_OUTPUT_ATTR,
    GR_STAGE_OUTPUT_ATTR,
    GR_WORKER_RESULT_ATTR,
    GRRetireMetadata,
)
from vllm_gr.v1.worker.mlu import beam_stage_runner as mlu

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def make_worker() -> SimpleNamespace:
    live = {"unrelated-request"}

    def finish(scheduled: Any) -> None:
        live.difference_update(scheduled.finished_req_ids)

    worker = SimpleNamespace(
        live=live,
        finish_requests=Mock(side_effect=finish),
        free_states=Mock(),
        update_requests=Mock(),
        block_tables=SimpleNamespace(apply_staged_writes=Mock()),
        execute_model_state=None,
    )
    return worker


def make_owner(
    worker: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    request_ids: tuple[str, ...],
    *,
    terminal: bool,
) -> Any:
    owner = mlu.MLUEagerBeamStageRunner(worker)
    owner.logits = torch.zeros((len(request_ids), 4))
    owner.pending = SimpleNamespace(
        session_id="session",
        request_ids=request_ids,
        beam_params=SimpleNamespace(temperature=0.0),
        is_last_stage=terminal,
        dispatch_id=0,
        stage_index=0,
        owner_generation=1,
        output_device_state=None,
    )
    monkeypatch.setattr(
        mlu.BeamBatchExecutionView,
        "from_stage_metadata",
        lambda _: SimpleNamespace(
            num_execution_rows=len(request_ids),
            candidate_top_k=2,
            beam_width=2,
            batch_size=len(request_ids),
        ),
    )
    monkeypatch.setattr(owner, "_terminal_result", lambda: object())

    def drain() -> None:
        owner.closed = True

    monkeypatch.setattr(owner, "close", drain)
    return owner


@pytest.mark.parametrize("batch_size", [1, 4])  # type: ignore[misc]
def test_terminal_results_release_native_capacity_before_acknowledging(
    monkeypatch: pytest.MonkeyPatch,
    batch_size: int,
) -> None:
    worker = make_worker()
    # Keep an unrelated resident request while repeatedly reusing every
    # batch member's slot. A missing cleanup fails on the next iteration.
    for number in range(5):
        assert len(worker.live) == 1
        request_ids = tuple(f"native-{number}-{index}" for index in range(batch_size))
        worker.live.update(request_ids)
        owner = make_owner(worker, monkeypatch, request_ids, terminal=True)
        output = owner.sample()
        receipt = getattr(output, GR_WORKER_RESULT_ATTR)["session"]
        assert receipt.resources_released
        assert owner.closed
        assert worker.live == {"unrelated-request"}
        assert output.req_ids == list(request_ids)
        assert output.req_id_to_index == {
            request_id: index for index, request_id in enumerate(request_ids)
        }
    assert worker.finish_requests.call_count == 5


def test_nonterminal_result_keeps_native_request(monkeypatch: pytest.MonkeyPatch) -> None:
    worker = make_worker()
    worker.live.add("native")
    owner = make_owner(worker, monkeypatch, ("native",), terminal=False)
    output = owner.sample()
    assert not getattr(output, GR_WORKER_RESULT_ATTR)["session"].resources_released
    assert worker.live == {"unrelated-request", "native"}
    worker.finish_requests.assert_not_called()


@pytest.mark.parametrize("request_ids", [("native",), ("native-0", "native-1", "native-2")])  # type: ignore[misc]
def test_explicit_retirement_uses_native_id_without_mutating_scheduler_frame(
    request_ids: tuple[str, ...],
) -> None:
    worker = make_worker()
    worker.live.update(request_ids)
    owner = SimpleNamespace(
        closed=False,
        pending=None,
        previous=SimpleNamespace(session_id="session", owner_generation=1, request_ids=request_ids),
        close=Mock(),
    )
    worker._gr_mlu_stage_runner = owner
    scheduled = SchedulerOutput.make_empty()
    scheduled.finished_req_ids.add("session")
    setattr(scheduled, GR_RETIRE_OUTPUT_ATTR, GRRetireMetadata("session", 1, 2))
    first = mlu.execute_retirement(worker, scheduled)
    assert worker.live == {"unrelated-request"}
    assert scheduled.finished_req_ids == {"session"}
    assert mlu.execute_retirement(worker, scheduled) is first
    worker.finish_requests.assert_called_once()
    owner.close.assert_called_once()


def test_reload_waits_for_mlu_stage_sampling() -> None:
    from vllm_gr.v1.worker.mlu.model_runner_patch import _guard_execute, _guard_sample
    from vllm_gr.v1.worker.runner import load_gr_model

    owner = SimpleNamespace(
        closed=False,
        pending=object(),
        execution_error=None,
        execute=Mock(return_value=None),
        sample=Mock(return_value="sampled"),
    )
    worker = SimpleNamespace(_gr_ready=True, _gr_mlu_stage_runner=owner)
    scheduled = SimpleNamespace(**{GR_STAGE_OUTPUT_ATTR: object()})
    _guard_execute(Mock())(worker, scheduled)
    load_native = Mock()
    with pytest.raises(RuntimeError, match="before model reload"):
        load_gr_model(load_native)(worker)
    load_native.assert_not_called()
    assert _guard_sample(Mock())(worker) == "sampled"
    assert worker._gr_pending_stage_sample is False
