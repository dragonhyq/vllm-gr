# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""MLU batch selection against the independent CPU Beam reference."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from tests.helpers.beam_requests import make_multi_batch_request
from vllm_gr.constraints.backend import ConstraintOutput
from vllm_gr.v1.beam.cpu_reference import (
    normalize_constraint_candidates,
    select_final_sequences,
    select_initial_beams,
    select_next_beams,
)
from vllm_gr.v1.beam.dispatch import GRStageKind
from vllm_gr.v1.worker.mlu import beam_stage_runner as mlu

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.mark.parametrize("row_bias", [False, True])
def test_decode_projection_keeps_request_rows_and_residuals_together(row_bias):
    # Exercise dispatch without importing the vendor runtime on host tests.
    # A row-dependent residual/bias catches accidental reuse of prompt 0.
    calls = []

    def matmul(a, b, bias, c, trans_a=False):
        calls.append(a.shape[0])
        return (a.float() @ b.float().T + bias.float() + c.float()).to(a.dtype)

    mode = object.__new__(mlu._DecodeMatmulMode)
    mode.matmul = matmul
    mode.arg_names = ("a", "b", "bias", "c", "trans_a")
    mode.rows, mode.width = 6, 2
    a = torch.arange(18, dtype=torch.bfloat16).reshape(6, 3)
    b = torch.arange(12, dtype=torch.bfloat16).reshape(4, 3)
    c = torch.arange(24, dtype=torch.bfloat16).reshape(6, 4)
    bias = c + 100 if row_bias else torch.arange(4, dtype=torch.bfloat16)
    expected = matmul(a, b, bias, c)
    calls.clear()
    actual = mode.__torch_dispatch__(matmul, (), (a, b, bias, c, False))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert calls == [2, 2, 2]
    # Products whose rows are not the physical Beam batch pass through.
    calls.clear()
    mode.__torch_dispatch__(matmul, (), (a[:1], b, bias[:1] if row_bias else bias, c[:1], False))
    assert calls == [1]


@pytest.mark.parametrize("inplace", [False, True])
def test_request_norm_preserves_variable_lengths_and_residual_outputs(inplace):
    sizes = (2, 0, 3)
    x = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    residual = torch.ones_like(x) * 10
    out, residual_out = torch.empty_like(x), torch.empty_like(x)
    calls = []

    def norm(input, residual, out=None, residual_out=None):
        x = input
        calls.append(len(x))
        summed = x + residual
        normalized = summed / summed.square().mean(-1, keepdim=True).sqrt()
        if out is not None:
            out.copy_(normalized)
            residual_out.copy_(summed)
            return None
        return [normalized, summed]

    mode = object.__new__(mlu._RequestNormMode)
    mode.sizes = sizes
    mode.norms = {norm: ("input", "residual", "out", "residual_out")}
    expected = norm(x, residual)
    calls.clear()
    actual = mode.__torch_dispatch__(
        norm, (), (x, residual, out if inplace else None, residual_out if inplace else None)
    )
    if inplace:
        assert actual is None
        actual = [out, residual_out]
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    assert calls == [2, 3]


def test_prefill_restores_submitted_order_after_native_cache_reordering(monkeypatch):
    batch = SimpleNamespace(req_ids=["b", "a"], logits_indices=torch.tensor([2, 0]))
    native = SimpleNamespace(
        input_batch=batch, hidden_states=torch.tensor([[10.0], [11.0], [20.0]])
    )
    worker = SimpleNamespace(
        execute_model_state=native,
        model=SimpleNamespace(compute_logits=lambda hidden: hidden * 2),
        postprocess_num_computed_tokens=Mock(),
    )
    metadata = SimpleNamespace(
        kind=GRStageKind.PREFILL, session_init=object(), request_ids=("a", "b")
    )
    monkeypatch.setattr(mlu, "validate_dispatch_session", lambda _: object())
    monkeypatch.setattr(mlu, "validate_dispatch", lambda *args, **kwargs: (metadata,))
    monkeypatch.setattr(mlu, "_validate_capabilities", lambda *args: None)
    monkeypatch.setattr(mlu, "_PrefillMatmulMode", nullcontext)
    monkeypatch.setattr(mlu, "_RequestNormMode", nullcontext)
    owner = mlu.MLUEagerBeamStageRunner(worker)
    owner.execute(SimpleNamespace(), lambda *args: None)
    assert owner.logits.tolist() == [[20.0], [40.0]]
    assert worker.execute_model_state is None
    worker.postprocess_num_computed_tokens.assert_called_once_with(batch)


@pytest.mark.parametrize("batch_size", [1, 2, 8, 32])
@pytest.mark.parametrize("steps", [1, 3])
def test_batched_selection_matches_cpu_reference(batch_size, steps):
    width, top_k = 4, 6
    rng = np.random.default_rng(412)
    actual, reference = mlu.MLUBeamState(), None
    for step in range(steps):
        input_width = 1 if step == 0 else width
        shape = (batch_size, input_width, top_k)
        tokens = np.arange(np.prod(shape), dtype=np.int32).reshape(shape) + 100 * step
        # Binary fractions force exact ties and strongly different request
        # scores. A global TopK would starve all but the first request.
        scores = -rng.integers(0, 12, shape).astype(np.float32) / 4
        scores -= np.arange(batch_size, dtype=np.float32)[:, None, None] * 10
        valid = np.ones(shape, dtype=np.bool_)
        valid[:, :, -1] = False
        candidates = tuple(
            normalize_constraint_candidates(
                item_index=item,
                parent_beam_indices=np.arange(input_width),
                token_ids=tokens[item],
                logprobs=scores[item],
                valid_mask=valid[item],
            )
            for item in range(batch_size)
        )
        final = step == steps - 1
        output = ConstraintOutput(
            torch.from_numpy(tokens.reshape(-1, top_k)),
            torch.from_numpy(scores.reshape(-1, top_k)),
            torch.from_numpy(valid.reshape(-1, top_k)),
        )
        actual.advance(output, width, batch_size=batch_size, final=final)
        if final:
            expected = select_final_sequences(
                reference,
                candidates,
                beam_width=width,
                num_return_sequences=width,
                ignore_stop_tokens=True,
            )
            beams = [item.sequences for item in expected.items]
        else:
            reference = (
                select_initial_beams(candidates, beam_width=width, ignore_stop_tokens=True)
                if reference is None
                else select_next_beams(reference, candidates, ignore_stop_tokens=True)
            )
            beams = [item.beams for item in reference.items]
        assert actual.tokens.tolist() == [[list(beam.token_ids) for beam in item] for item in beams]
        assert actual.parents.tolist() == [
            [list(beam.parent_beam_indices) for beam in item] for item in beams
        ]
        np.testing.assert_array_equal(
            actual.scores.numpy(), [[beam.cumulative_logprob for beam in item] for item in beams]
        )


def test_terminal_result_preserves_each_item_and_reports_failed_item():
    owner = mlu.MLUEagerBeamStageRunner(SimpleNamespace())
    owner.request = make_multi_batch_request(max_tokens=1)
    owner.state.tokens = torch.tensor([[[10], [11], [12], [13]], [[20], [21], [22], [23]]])
    owner.state.parents = torch.zeros((2, 4, 1), dtype=torch.int64)
    owner.state.scores = torch.tensor([[-1.0, -2.0, -3.0, -4.0], [-11.0, -12.0, -13.0, -14.0]])
    result = owner._terminal_result()
    assert result.failure is None
    assert [item.request_id for item in result.output.items] == ["session-0", "session-0:1"]
    assert [item.item_index for item in result.output.items] == [0, 1]
    assert [item.sequences[0].token_ids for item in result.output.items] == [(10,), (20,)]
    owner.state.scores[1].fill_(-torch.inf)
    failure = owner._terminal_result()
    assert failure.output is None
    assert failure.failure.item_index == 1


def test_suffix_reorder_stays_with_its_prompt(monkeypatch):
    worker = SimpleNamespace(execute_model_state=None)
    owner = mlu.MLUEagerBeamStageRunner(worker)
    # The second prompt must copy its own row 0, never prompt 0's row 0.
    owner.state.tokens = torch.tensor([[[10], [11]], [[20], [21]]])
    owner.state.parents = torch.zeros((2, 2, 1), dtype=torch.int64)
    owner.state.scores = torch.tensor([[-10.0, 0.0], [0.0, -10.0]])
    cache = torch.arange(4 * 3, dtype=torch.float32).reshape(1, 4, 1, 3, 1)
    pool = SimpleNamespace(unshared_key=cache.clone(), unshared_value=cache.clone() + 100)
    owner.attention_session = mlu.MLUBeamSession(2, 3, [pool], batch_size=2)
    owner.logits = torch.zeros((4, 4))
    owner.pending = SimpleNamespace(
        session_id="batch",
        request_ids=("a", "b"),
        beam_params=SimpleNamespace(temperature=0.0),
        is_last_stage=False,
        decode_step=1,
        dispatch_id=2,
        stage_index=2,
        owner_generation=1,
        output_device_state=None,
    )
    monkeypatch.setattr(
        mlu.BeamBatchExecutionView,
        "from_stage_metadata",
        lambda _: SimpleNamespace(
            num_execution_rows=4, candidate_top_k=2, beam_width=2, batch_size=2
        ),
    )
    output = owner.sample()
    expected = cache[:, [1, 1, 2, 2], :, :2]
    torch.testing.assert_close(pool.unshared_key[:, :, :, :2], expected, rtol=0, atol=0)
    torch.testing.assert_close(pool.unshared_value[:, :, :, :2], expected + 100, rtol=0, atol=0)
    torch.testing.assert_close(pool.unshared_key[:, :, :, 2:], cache[:, :, :, 2:], rtol=0, atol=0)
    assert output.req_ids == ["a", "b"]
    assert output.sampled_token_ids == [[0], [0]]
