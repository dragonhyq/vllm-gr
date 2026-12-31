# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""MLU Graph capture/replay and live weight reload integration tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm_gr.platforms.mlu.gr.graph import build_graph_manager


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_mlu_graph_manager_shape_selection_and_status_cpu() -> None:
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        kv_cache=None,
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(max_model_len=256),
            cache_config=SimpleNamespace(block_size=128),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=64, max_num_seqs=4),
        ),
        synchronize=lambda: None,
    )
    gr = SimpleNamespace(
        deployment=SimpleNamespace(beam_batch_sizes=(1, 2), prefill_kv_bound=None),
        beam_max_width=4,
        beam_max_decode_steps=3,
        beam_graph_active=True,
        beam_graph_widths=(2, 4),
    )
    manager = build_graph_manager(runner, gr, {})
    assert manager.steps == 2
    assert manager.cols == 2
    assert manager.decode_shapes == ((2, 4), (2, 2), (1, 4), (1, 2))
    assert manager.decode_bank(1, 4, 2) is None
    status = manager.status()
    assert status["mode"] == "eager"
    assert status["decode_shapes"] == []
    assert status["decode_mode"] == "mlu_cascade"
    assert status["replays"] == {"decode": 0}
    assert status["misses"] == 0
    manager.close()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_runner_reload_weights_recaptures_graphs_only_on_storage_change() -> None:
    from unittest.mock import Mock, patch

    from vllm_gr.platforms.mlu.gr import runner as gr_runner
    from vllm_mlu_native.worker.model_runner import MLUModelRunner

    model = torch.nn.Linear(4, 4, bias=False)
    runner = MLUModelRunner(SimpleNamespace(), torch.device("cpu"), stage_adapter=gr_runner)
    runner.model = model
    runner._weights_valid = True
    runner.synchronize = Mock()  # type: ignore[method-assign]
    graphs = Mock()
    graphs.status.return_value = {"mode": "mlu_graph", "decode_shapes": [(1, 4)]}
    runner.graph_manager = graphs

    assert runner.gr_graph_status()["captured_shapes"] == [(1, 4)]

    # In-place copy keeps the same weight storage pointer -> no graph recapture needed.
    with patch.dict(
        sys.modules,
        {
            "vllm.model_executor.model_loader.reload.inplace": SimpleNamespace(
                reload_weights=lambda *args: model.weight.data.zero_()
            )
        },
    ):
        runner.reload_weights()
    graphs.close.assert_not_called()
    graphs.capture_startup.assert_not_called()

    # Replacing the parameter tensor changes storage pointer -> closes & recaptures graphs.
    def _replace_storage(*_args: object) -> None:
        model.weight = torch.nn.Parameter(torch.ones_like(model.weight))

    with patch.dict(
        sys.modules,
        {
            "vllm.model_executor.model_loader.reload.inplace": SimpleNamespace(
                reload_weights=_replace_storage
            )
        },
    ):
        runner.reload_weights()
    graphs.close.assert_called_once_with()
    graphs.capture_startup.assert_called_once_with()


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.mlu_test  # type: ignore[misc]
@pytest.mark.model_test  # type: ignore[misc]
def test_onerec_mlu_graph_parity_reload_and_autodiscovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify MLU Graph parity vs eager, live reload, and plugin discovery."""
    model_path = os.environ.get("ONEREC_MODEL")
    if not model_path or not Path(model_path).is_dir():
        pytest.skip("Set ONEREC_MODEL to a local OneRec-1.7B checkpoint")
    # Native MLU must auto-discover without setting VLLM_PLUGINS.
    monkeypatch.delenv("VLLM_PLUGINS", raising=False)
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    pytest.importorskip("torch_mlu")
    pytest.importorskip("torch_mlu_ops")
    if not torch.mlu.is_available():
        pytest.skip("No usable MLU device")

    from vllm_gr import GRLLM
    from vllm_gr.sampling_params import BeamSearchParams

    prompts = [
        {"prompt_token_ids": list(range(1, 33))},
        {"prompt_token_ids": list(range(1, 25))},
    ]
    params = BeamSearchParams(beam_width=4, max_tokens=3, temperature=1.0, ignore_eos=True)
    common_kwargs = dict(
        model=model_path,
        dtype="bfloat16",
        max_model_len=256,
        max_num_batched_tokens=256,
        max_num_seqs=4,
        enable_chunked_prefill=False,
        enable_prefix_caching=True,
        block_size=128,
        gpu_memory_utilization=0.5,
    )

    # 1. Eager baseline (auto-discovered native MLU without VLLM_PLUGINS).
    with GRLLM(
        **common_kwargs,
        enforce_eager=True,
        gr={
            "beam_width": [4, 4, 4],
            "candidate_width": [4, 4, 4],
            "beam_batch_sizes": [1, 2],
            "beam_graph_enabled": False,
            "worker_decision": True,
            "constraint_mode": "none",
        },
    ) as llm_eager:
        eager_stats = llm_eager.collective_rpc("get_gr_beam_graph_runtime_stats")[0]
        assert eager_stats["mode"] == "eager"
        eager_outputs = llm_eager.beam_search(prompts, params)
        eager_single = llm_eager.beam_search([prompts[0]], params)

    # 2. MLU Graph capture & replay + in-place weight reload parity.
    with GRLLM(
        **common_kwargs,
        enforce_eager=False,
        gr={
            "beam_width": [4, 4, 4],
            "candidate_width": [4, 4, 4],
            "beam_batch_sizes": [1, 2],
            "beam_graph_enabled": True,
            "worker_decision": True,
            "constraint_mode": "none",
        },
    ) as llm_graph:
        before = llm_graph.collective_rpc("get_gr_beam_graph_runtime_stats")[0]
        assert before["mode"] == "mlu_graph"
        assert [tuple(s) for s in before["decode_shapes"]] == [(1, 4), (2, 4)]

        graph_outputs = llm_graph.beam_search(prompts, params)
        after = llm_graph.collective_rpc("get_gr_beam_graph_runtime_stats")[0]
        assert after["replays"]["decode"] - before["replays"]["decode"] == 2
        assert after["fallbacks"] == 0

        # Exact token sequence and tight logprob parity vs eager baseline.
        assert len(graph_outputs) == len(eager_outputs)
        for eager_item, graph_item in zip(eager_outputs, graph_outputs, strict=True):
            assert len(graph_item.sequences) == len(eager_item.sequences) == 4
            for seq_e, seq_g in zip(eager_item.sequences, graph_item.sequences, strict=True):
                assert seq_g.tokens == seq_e.tokens
                assert abs(seq_g.cum_logprob - seq_e.cum_logprob) < 1e-2, (
                    seq_g.cum_logprob,
                    seq_e.cum_logprob,
                )

        # Also exercise B=1 graph replay shape (1, 4) after B=2.
        single_outputs = llm_graph.beam_search([prompts[0]], params)
        after_b1 = llm_graph.collective_rpc("get_gr_beam_graph_runtime_stats")[0]
        assert after_b1["replays"]["decode"] - after["replays"]["decode"] == 2
        assert after_b1["fallbacks"] == 0
        assert [s.tokens for s in single_outputs[0].sequences] == [
            s.tokens for s in eager_single[0].sequences
        ]

        # Exercise live in-place reload_weights on the worker and replay again.
        llm_graph.collective_rpc("reload_weights", kwargs={"weights_path": model_path})
        reloaded_outputs = llm_graph.beam_search([prompts[0]], params)
        after_reload = llm_graph.collective_rpc("get_gr_beam_graph_runtime_stats")[0]
        assert after_reload["replays"]["decode"] - after_b1["replays"]["decode"] == 2
        assert [s.tokens for s in reloaded_outputs[0].sequences] == [
            s.tokens for s in eager_single[0].sequences
        ]

    assert "vllm_mlu" not in sys.modules
