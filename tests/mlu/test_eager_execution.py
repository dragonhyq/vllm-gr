# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host-only contract tests for MLU native input preparation and eager step execution."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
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

from vllm_mlu_native.worker.input_batch import RequestState, prepare_input_batch
from vllm_mlu_native.worker.model_runner import MLUModelRunner

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def _new_req(
    req_id: str,
    prompt_token_ids: list[int],
    block_ids: list[int],
    num_computed_tokens: int = 0,
) -> NewRequestData:
    return NewRequestData(
        req_id=req_id,
        prompt_token_ids=prompt_token_ids,
        prefill_token_ids=prompt_token_ids,
        mm_features=[],
        sampling_params=None,
        pooling_params=None,
        block_ids=(block_ids,),
        num_computed_tokens=num_computed_tokens,
        lora_request=None,
    )


def test_prepare_input_batch_prefill_prefix_hit_and_decode() -> None:
    states: dict[str, RequestState] = {}

    # 1. Cold prefill of 5 tokens on block 2 (block_size=4 -> blocks [2, 3]).
    frame1 = SchedulerOutput.make_empty()
    frame1.scheduled_new_reqs = [_new_req("r1", [10, 11, 12, 13, 14], [2, 3], 0)]
    frame1.num_scheduled_tokens = {"r1": 5}
    frame1.total_num_scheduled_tokens = 5

    states, batch1 = prepare_input_batch(states, frame1, {}, block_size=4, num_blocks=8)
    assert batch1.req_ids == ("r1",)
    assert batch1.token_ids == (10, 11, 12, 13, 14)
    assert batch1.positions == (0, 1, 2, 3, 4)
    assert batch1.query_start_loc == (0, 5)
    assert batch1.seq_lens == (5,)
    assert batch1.logits_indices == (4,)
    assert batch1.slot_mapping == (8, 9, 10, 11, 12)
    assert batch1.block_tables == ((2, 3),)
    assert states["r1"].computed_tokens == 5

    # 2. Decode step for r1 with explicit caller-supplied token ID, plus a prefix-cached r2.
    frame2 = SchedulerOutput.make_empty()
    frame2.scheduled_new_reqs = [
        _new_req("r2", [10, 11, 12, 13, 99], [2, 4], num_computed_tokens=4)
    ]
    frame2.scheduled_cached_reqs = CachedRequestData(
        req_ids=["r1"],
        new_token_ids=[],
        new_block_ids=[None],
        num_computed_tokens=[5],
        num_output_tokens=[1],
    )
    frame2.num_scheduled_tokens = {"r1": 1, "r2": 1}
    frame2.total_num_scheduled_tokens = 2

    states, batch2 = prepare_input_batch(states, frame2, {"r1": 42}, block_size=4, num_blocks=8)
    assert batch2.req_ids == ("r1", "r2")
    assert batch2.token_ids == (42, 99)
    assert batch2.positions == (5, 4)
    assert batch2.query_start_loc == (0, 1, 2)
    assert batch2.seq_lens == (6, 5)
    assert batch2.logits_indices == (0, 1)
    assert batch2.slot_mapping == (13, 16)
    assert states["r1"].computed_tokens == 6
    assert states["r2"].computed_tokens == 5

    # 3. Decode without explicit token ID must fail loudly.
    frame3 = SchedulerOutput.make_empty()
    frame3.scheduled_cached_reqs = CachedRequestData(
        req_ids=["r1"],
        new_token_ids=[],
        new_block_ids=[None],
        num_computed_tokens=[6],
        num_output_tokens=[2],
    )
    frame3.num_scheduled_tokens = {"r1": 1}
    frame3.total_num_scheduled_tokens = 1
    with pytest.raises(KeyError):
        prepare_input_batch(states, frame3, {}, block_size=4, num_blocks=8)

    # 4. Retire both requests cleanly.
    retire = SchedulerOutput.make_empty()
    retire.finished_req_ids = {"r1", "r2"}
    states, batch4 = prepare_input_batch(states, retire, {}, block_size=4, num_blocks=8)
    assert states == {}
    assert batch4.req_ids == ()


def test_runner_execute_step_end_to_end_cpu_mock() -> None:
    class _MockAttentionLayer:
        def __init__(self) -> None:
            self.bound: torch.Tensor | None = None

        def bind_kv_cache(self, tensor: torch.Tensor) -> None:
            self.bound = tensor

    class _MockModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.seen_inputs: list[tuple[list[int], list[int]]] = []

        def forward(
            self,
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            intermediate_tensors: Any = None,
            inputs_embeds: Any = None,
        ) -> torch.Tensor:
            self.seen_inputs.append((input_ids.tolist(), positions.tolist()))
            return input_ids.to(torch.float32).unsqueeze(-1).repeat(1, 8)

        def compute_logits(self, hidden: torch.Tensor) -> torch.Tensor:
            return hidden * 2.0

    layer = _MockAttentionLayer()
    vllm_config: Any = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=32, dtype=torch.float32),
        compilation_config=SimpleNamespace(static_forward_context={"layer.0": layer}),
        parallel_config=SimpleNamespace(data_parallel_size=1),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=32, max_num_seqs=4),
    )
    spec = AttentionSpec(block_size=16, num_kv_heads=2, head_size=8, dtype=torch.float32)
    layer_cfg = KVCacheLayerConfig(
        manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
        spec=spec,
    )
    kv_config = KVCacheConfig(
        num_blocks=6,
        kv_cache_tensors=[
            KVCacheTensor(
                size=6 * spec.page_size_bytes,
                layers=["layer.0"],
                layer_stride=0,
                block_stride=spec.page_size_bytes,
            )
        ],
        kv_cache_groups=[KVCacheGroup.from_layers({"layer.0": layer_cfg})],
        kv_cache_layout=KVCacheLayout.LBHNC,
    )

    runner = MLUModelRunner(vllm_config, torch.device("cpu"))
    model = _MockModel()
    runner.model = model
    runner._weights_valid = True
    runner.initialize_kv_cache(kv_config)
    assert layer.bound is not None
    assert layer.bound.shape == (2, 6, 2, 16, 8)

    frame = SchedulerOutput.make_empty()
    frame.scheduled_new_reqs = [_new_req("req-a", [3, 5, 7], [1], 0)]
    frame.num_scheduled_tokens = {"req-a": 3}
    frame.total_num_scheduled_tokens = 3

    # Patch _forward_hidden directly so this host contract test does not need full VllmConfig
    # for vLLM's set_forward_context.
    def _mock_forward_hidden(input_ids, position_ids, metadata):
        assert metadata.query_start_loc == (0, 3)
        assert metadata.seq_lens == (3,)
        assert metadata.slot_mapping.tolist() == [16, 17, 18]
        return model(input_ids, position_ids)

    runner._forward_hidden = _mock_forward_hidden  # type: ignore[method-assign]
    out = runner.execute_step(frame, decode_token_ids={})
    assert out.req_ids == ("req-a",)
    assert out.logits is not None
    assert out.logits.shape == (1, 8)
    assert torch.allclose(out.logits, torch.full((1, 8), 14.0))
    assert model.seen_inputs == [([3, 5, 7], [0, 1, 2])]

    runner.shutdown()
    assert runner.model is None
    assert runner.kv_cache is None
    assert layer.bound.numel() == 0
