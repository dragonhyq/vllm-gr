# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Native MLU worker lifecycle test; does not run model forward or access a model hub."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.l2, pytest.mark.mlu_test]


def test_native_worker_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_PLUGINS", "vllm_gr_mlu")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    pytest.importorskip("torch_mlu")
    pytest.importorskip("torch_mlu_ops")
    import torch

    if not torch.mlu.is_available():
        pytest.skip("No usable MLU device")

    from transformers import Qwen3Config
    from vllm.config import (
        CacheConfig,
        DeviceConfig,
        LoadConfig,
        ModelConfig,
        SchedulerConfig,
        VllmConfig,
    )
    from vllm.platforms import current_platform
    from vllm.utils.network_utils import get_distributed_init_method, get_open_port
    from vllm.v1.worker.workspace import is_workspace_manager_initialized

    from vllm_gr.platforms.mlu.native_platform import MLUPlatform
    from vllm_gr.platforms.mlu.worker import MLUWorker

    assert isinstance(current_platform, MLUPlatform)
    Qwen3Config(
        architectures=["Qwen3ForCausalLM"],
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=128,
        max_position_embeddings=64,
    ).save_pretrained(tmp_path)
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path),
            skip_tokenizer_init=True,
            dtype="float16",
            enforce_eager=True,
            max_model_len=64,
        ),
        device_config=DeviceConfig(),
        cache_config=CacheConfig(gpu_memory_utilization=0.1),
        load_config=LoadConfig(load_format="dummy"),
        scheduler_config=SchedulerConfig(
            max_model_len=64,
            is_encoder_decoder=False,
            max_num_batched_tokens=64,
            max_num_seqs=1,
            enable_chunked_prefill=False,
        ),
    )
    assert config.parallel_config.worker_cls == "vllm_gr.platforms.mlu.worker.MLUWorker"
    worker = MLUWorker(
        config,
        local_rank=0,
        rank=0,
        distributed_init_method=get_distributed_init_method("127.0.0.1", get_open_port()),
        is_driver_worker=True,
    )
    try:
        worker.init_device()
        assert worker.device.type == "mlu"
        assert torch.distributed.get_backend() == "cncl"
        assert torch.distributed.get_world_size() == 1
        assert is_workspace_manager_initialized()
        assert worker.requested_memory > 0
        assert "vllm_mlu" not in sys.modules
    finally:
        worker.shutdown()
    assert not torch.distributed.is_initialized()
    assert not is_workspace_manager_initialized()
