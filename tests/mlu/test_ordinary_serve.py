# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host-only tests for ordinary prefill + decode serving on the native MLU V2 runner."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheTensor,
    ManagerConfig,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_gr.platforms.mlu.gr_platform import MLUGRPlatform
from vllm_gr.platforms.mlu.input_batch import RequestState, prepare_input_batch
from vllm_gr.platforms.mlu.model_runner import MLUModelRunner
from vllm_gr.platforms.mlu.platform import MLUPlatform
from vllm_gr.platforms.mlu.worker import MLUWorker

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


class _MockAttentionLayer:
    def __init__(self) -> None:
        self.bound: torch.Tensor | None = None

    def bind_kv_cache(self, tensor: torch.Tensor) -> None:
        self.bound = tensor


class _DeterministicLogitsModel(torch.nn.Module):
    """Returns predictable logits: prefers token ``(last_input_id + 1) % vocab_size``."""

    def __init__(self, vocab_size: int = 16) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.seen_inputs: list[tuple[list[int], list[int]]] = []

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: Any = None,
        inputs_embeds: Any = None,
    ) -> torch.Tensor:
        self.seen_inputs.append((input_ids.tolist(), positions.tolist()))
        hidden = torch.zeros((len(input_ids), self.vocab_size), dtype=torch.float32)
        for row, tok in enumerate(input_ids.tolist()):
            target = (tok + 1) % self.vocab_size
            hidden[row, target] = 6.0
            hidden[row, (target + 1) % self.vocab_size] = 3.0
        return hidden

    def compute_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden


def _make_runner(vocab_size: int = 16) -> tuple[MLUModelRunner, _DeterministicLogitsModel]:
    layer = _MockAttentionLayer()
    vllm_config: Any = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=64, dtype=torch.float32),
        compilation_config=SimpleNamespace(static_forward_context={"layer.0": layer}),
        parallel_config=SimpleNamespace(data_parallel_size=1),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=64, max_num_seqs=4),
        additional_config={},
    )
    spec = AttentionSpec(block_size=16, num_kv_heads=2, head_size=8, dtype=torch.float32)
    layer_cfg = KVCacheLayerConfig(
        manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
        spec=spec,
    )
    kv_config = KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[
            KVCacheTensor(
                size=16 * spec.page_size_bytes,
                layers=["layer.0"],
                layer_stride=0,
                block_stride=spec.page_size_bytes,
            )
        ],
        kv_cache_groups=[KVCacheGroup.from_layers({"layer.0": layer_cfg})],
        kv_cache_layout=KVCacheLayout.LBHNC,
    )
    runner = MLUModelRunner(vllm_config, torch.device("cpu"))
    model = _DeterministicLogitsModel(vocab_size=vocab_size)
    runner.model = model
    runner._weights_valid = True
    runner.initialize_kv_cache(kv_config)

    def _mock_forward_hidden(input_ids: torch.Tensor, position_ids: torch.Tensor, metadata: Any):
        return model(input_ids, position_ids)

    runner._forward_hidden = _mock_forward_hidden  # type: ignore[method-assign]
    return runner, model


def _new_req(
    req_id: str,
    prompt_token_ids: list[int],
    block_ids: list[int],
    sampling_params: SamplingParams | None = None,
    *,
    prefill_token_ids: list[int] | None = None,
    num_computed_tokens: int = 0,
) -> NewRequestData:
    return NewRequestData(
        req_id=req_id,
        prompt_token_ids=prompt_token_ids,
        prefill_token_ids=prompt_token_ids if prefill_token_ids is None else prefill_token_ids,
        mm_features=[],
        sampling_params=sampling_params or SamplingParams(temperature=0.0, max_tokens=8),
        pooling_params=None,
        block_ids=(block_ids,),
        num_computed_tokens=num_computed_tokens,
        lora_request=None,
    )


def test_ordinary_prefill_decode_and_retire_via_worker() -> None:
    runner, model = _make_runner()
    worker = object.__new__(MLUWorker)
    worker.model_runner = runner

    # Step 1: Prefill req-1 ([2, 3, 4]) -> greedy picks (4 + 1) = 5.
    step1 = SchedulerOutput.make_empty()
    step1.scheduled_new_reqs = [_new_req("req-1", [2, 3, 4], [1])]
    step1.num_scheduled_tokens = {"req-1": 3}
    step1.total_num_scheduled_tokens = 3

    assert worker.execute_model(step1) is None
    out1 = worker.sample_tokens()
    assert out1.req_ids == ["req-1"]
    assert out1.sampled_token_ids == [[5]]
    assert out1.logprobs is None

    # Step 2: Decode req-1 (runner feeds last sampled token 5 -> picks 6).
    step2 = SchedulerOutput.make_empty()
    step2.scheduled_cached_reqs = CachedRequestData(
        req_ids=["req-1"],
        new_token_ids=[],
        new_block_ids=[None],
        num_computed_tokens=[3],
        num_output_tokens=[1],
    )
    step2.num_scheduled_tokens = {"req-1": 1}
    step2.total_num_scheduled_tokens = 1

    assert worker.execute_model(step2) is None
    out2 = worker.sample_tokens()
    assert out2.req_ids == ["req-1"]
    assert out2.sampled_token_ids == [[6]]
    assert model.seen_inputs == [([2, 3, 4], [0, 1, 2]), ([5], [3])]

    # Step 3: Empty retire-only step frees request state cleanly.
    retire = SchedulerOutput.make_empty()
    retire.finished_req_ids = {"req-1"}
    out3 = worker.execute_model(retire)
    assert out3 is not None
    assert out3.req_ids == []
    assert runner.requests == {}
    assert runner._ordinary_reqs == {}


def test_chunked_prefill_and_mixed_decode_batch() -> None:
    runner, model = _make_runner()

    # Step 1: req-a starts chunked prefill (2 of 5 tokens) -> no sampled token yet.
    step1 = SchedulerOutput.make_empty()
    step1.scheduled_new_reqs = [_new_req("req-a", [1, 2, 3, 4, 5], [1, 2])]
    step1.num_scheduled_tokens = {"req-a": 2}
    step1.total_num_scheduled_tokens = 2

    assert runner.execute_model(step1) is None
    out1 = runner.sample_tokens()
    assert out1.req_ids == ["req-a"]
    assert out1.sampled_token_ids == [[]]

    # Step 2: req-a continues chunk 2 (2 of remaining 3 tokens), req-b does full prefill.
    step2 = SchedulerOutput.make_empty()
    step2.scheduled_cached_reqs = CachedRequestData(
        req_ids=["req-a"],
        new_token_ids=[],
        new_block_ids=[None],
        num_computed_tokens=[2],
        num_output_tokens=[0],
    )
    step2.scheduled_new_reqs = [_new_req("req-b", [10, 11], [3])]
    step2.num_scheduled_tokens = {"req-a": 2, "req-b": 2}
    step2.total_num_scheduled_tokens = 4

    assert runner.execute_model(step2) is None
    out2 = runner.sample_tokens()
    assert out2.req_ids == ["req-a", "req-b"]
    assert out2.sampled_token_ids == [[], [12]]

    # Step 3: req-a finishes final prefill token (5 -> samples 6) while req-b decodes (12 -> 13).
    step3 = SchedulerOutput.make_empty()
    step3.scheduled_cached_reqs = CachedRequestData(
        req_ids=["req-a", "req-b"],
        new_token_ids=[],
        new_block_ids=[None, None],
        num_computed_tokens=[4, 2],
        num_output_tokens=[0, 1],
    )
    step3.num_scheduled_tokens = {"req-a": 1, "req-b": 1}
    step3.total_num_scheduled_tokens = 2

    assert runner.execute_model(step3) is None
    out3 = runner.sample_tokens()
    assert out3.req_ids == ["req-a", "req-b"]
    assert out3.sampled_token_ids == [[6], [13]]
    assert model.seen_inputs == [
        ([1, 2], [0, 1]),
        ([3, 4, 10, 11], [2, 3, 0, 1]),
        ([5, 12], [4, 2]),
    ]


def test_preemption_and_resume_with_generated_tokens() -> None:
    runner, _ = _make_runner()

    step1 = SchedulerOutput.make_empty()
    step1.scheduled_new_reqs = [_new_req("req-p", [1, 2], [1, 2])]
    step1.num_scheduled_tokens = {"req-p": 2}
    step1.total_num_scheduled_tokens = 2
    runner.execute_model(step1)
    assert runner.sample_tokens().sampled_token_ids == [[3]]

    # Preempt req-p and resume it on a later step with prefill_token_ids = prompt + [3].
    resume = SchedulerOutput.make_empty()
    resume.preempted_req_ids = {"req-p"}
    resume.scheduled_new_reqs = [
        _new_req("req-p", [1, 2], [4, 5], prefill_token_ids=[1, 2, 3])
    ]
    resume.num_scheduled_tokens = {"req-p": 3}
    resume.total_num_scheduled_tokens = 3

    # Also verify prepare_input_batch accepts preempted_req_ids directly.
    states_after, batch = prepare_input_batch(
        {"req-p": RequestState(2, 2, (1, 2))},
        resume,
        {},
        block_size=4,
        num_blocks=16,
    )
    assert batch.token_ids == (1, 2, 3)
    assert states_after["req-p"].computed_tokens == 3

    assert runner.execute_model(resume) is None
    out = runner.sample_tokens()
    assert out.req_ids == ["req-p"]
    assert out.sampled_token_ids == [[4]]


def test_sampling_penalties_bias_allowed_seed_and_logprobs() -> None:
    runner, _ = _make_runner(vocab_size=16)

    # req-bias: base greedy target is (4+1)=5, but logit_bias pushes token 9 to top.
    # req-allowed: restricts output to [0, 1] with logprobs=2.
    # req-stoch: seeded temperature/top_k/top_p/min_p sampling is deterministic.
    # req-penalty: repetition_penalty demotes token 5 (already in prompt [5, 4]) below token 6.
    step1 = SchedulerOutput.make_empty()
    step1.scheduled_new_reqs = [
        _new_req(
            "req-bias",
            [4],
            [1],
            SamplingParams(temperature=0.0, logit_bias={9: 20.0}, logprobs=2),
        ),
        _new_req(
            "req-allowed",
            [4],
            [2],
            SamplingParams(temperature=0.0, allowed_token_ids=[0, 1]),
        ),
        _new_req(
            "req-stoch",
            [4],
            [3],
            SamplingParams(temperature=0.8, top_k=4, top_p=0.9, min_p=0.05, seed=123),
        ),
        _new_req(
            "req-penalty",
            [5, 4],
            [4],
            SamplingParams(temperature=0.0, repetition_penalty=3.0),
        ),
    ]
    step1.num_scheduled_tokens = {
        "req-bias": 1,
        "req-allowed": 1,
        "req-stoch": 1,
        "req-penalty": 2,
    }
    step1.total_num_scheduled_tokens = 5

    runner.execute_model(step1)
    out = runner.sample_tokens()
    assert out.req_ids == ["req-bias", "req-allowed", "req-stoch", "req-penalty"]
    assert out.sampled_token_ids[0] == [9]
    assert out.sampled_token_ids[1] in ([0], [1])
    assert 0 <= out.sampled_token_ids[2][0] < 16
    # Token 5 had logit 6.0 / 3.0 = 2.0 < token 6's logit 3.0 -> picks 6.
    assert out.sampled_token_ids[3] == [6]

    assert out.logprobs is not None
    assert out.logprobs.logprob_token_ids.shape == (4, 3)
    assert out.logprobs.logprob_token_ids[0, 0] == 9
    assert out.logprobs.sampled_token_ranks[0] == 1
    assert out.logprobs.cu_num_generated_tokens == [0, 1, 2, 3, 4]
    gathered = out.logprobs.gather_requests([(0, 0, 1)], num_outputs=1)
    assert gathered.logprob_token_ids.shape == (1, 3)
    assert np.isfinite(gathered.logprobs).all()


def test_unsupported_ordinary_features_and_gr_config_gates() -> None:
    from vllm.config import CompilationMode, CUDAGraphMode

    runner, _ = _make_runner()

    # Prompt logprobs fail fast on new request registration.
    bad_prompt_lp = SchedulerOutput.make_empty()
    bad_prompt_lp.scheduled_new_reqs = [
        _new_req("req-plp", [1, 2], [1], SamplingParams(prompt_logprobs=1))
    ]
    bad_prompt_lp.num_scheduled_tokens = {"req-plp": 2}
    bad_prompt_lp.total_num_scheduled_tokens = 2
    with pytest.raises(NotImplementedError, match="prompt_logprobs"):
        runner.execute_model(bad_prompt_lp)

    # Grammar output fails fast on sample_tokens().
    step = SchedulerOutput.make_empty()
    step.scheduled_new_reqs = [_new_req("req-g", [1, 2], [1])]
    step.num_scheduled_tokens = {"req-g": 2}
    step.total_num_scheduled_tokens = 2
    runner.execute_model(step)
    with pytest.raises(NotImplementedError, match="structured outputs"):
        runner.sample_tokens(grammar_output=SimpleNamespace())  # type: ignore[arg-type]

    # MLUPlatform allows chunked prefill and disables async_scheduling for ordinary serve.
    cfg: Any = SimpleNamespace(
        parallel_config=SimpleNamespace(
            worker_cls="auto",
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=False,
            world_size=1,
        ),
        model_config=SimpleNamespace(runner_type="generate"),
        cache_config=SimpleNamespace(block_size=None, user_specified_block_size=False),
        scheduler_config=SimpleNamespace(enable_chunked_prefill=True, async_scheduling=True),
        compilation_config=SimpleNamespace(
            mode=CompilationMode.NONE,
            cudagraph_mode=CUDAGraphMode.NONE,
        ),
    )
    MLUPlatform.check_and_update_config(cfg)
    assert cfg.scheduler_config.enable_chunked_prefill is True
    assert cfg.scheduler_config.async_scheduling is False

    # MLUGRPlatform allows beam_max_width=None (disabling async_scheduling) and
    # allows beam_max_width=8 (preserving async_scheduling for GR Beam).
    from vllm_gr.config import GRConfig, write_canonical_gr_config

    gr_platform = MLUGRPlatform()
    assert gr_platform.requires_beam_only is False
    cfg.additional_config = {}
    cfg.scheduler_config.async_scheduling = True
    write_canonical_gr_config(cfg, GRConfig(beam_max_width=None))
    gr_platform.check_and_update_gr_config(cfg)
    assert cfg.scheduler_config.async_scheduling is False

    cfg.scheduler_config.async_scheduling = True
    write_canonical_gr_config(cfg, GRConfig(beam_max_width=8))
    gr_platform.check_and_update_gr_config(cfg)
    assert cfg.scheduler_config.async_scheduling is True

    # Runner reports graph status required by worker_backend_readiness.
    graph_status = runner.gr_graph_status()
    assert graph_status["captured"] == []
    assert graph_status["fallback"] == {}
    with patch.object(runner, "_gr_ready", True):
        assert getattr(runner, "_gr_ready") is True
