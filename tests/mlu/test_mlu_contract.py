# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host-only contract tests for the vllm_mlu-independent native MLU backend."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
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

from vllm_gr.platforms.mlu import register, require_v2_model_runner
from vllm_gr.platforms.mlu.gr.runtime import SUPPORTED_VLLM_VERSION, check_runtime
from vllm_mlu_native.attention.backend import MLUAttentionBackend, MLUAttentionImpl
from vllm_mlu_native.attention.kv_cache import PagedKVCache
from vllm_mlu_native.platform import WORKER_CLS, MLUPlatform, require_single_rank

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def _make_fake_torch_mlu(*, available: bool = True) -> ModuleType:
    mod = ModuleType("torch_mlu")
    mod.__version__ = "1.35.1"  # type: ignore[attr-defined]
    return mod


def test_register_auto_discovers_mlu_and_stays_isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLLM_PLUGINS", raising=False)
    fake_mlu = SimpleNamespace(device_count=lambda: 1)
    with (
        patch.dict(sys.modules, {"torch_mlu": _make_fake_torch_mlu()}),
        patch.object(torch, "mlu", fake_mlu, create=True),
    ):
        assert register() == "vllm_mlu_native.platform.MLUPlatform"

    fake_unavail = SimpleNamespace(device_count=lambda: 0)
    with (
        patch.dict(sys.modules, {"torch_mlu": _make_fake_torch_mlu()}),
        patch.object(torch, "mlu", fake_unavail, create=True),
    ):
        assert register() is None

    assert "vllm_mlu" not in sys.modules


def test_register_rejects_missing_torch_mlu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLLM_PLUGINS", raising=False)
    with patch.dict(sys.modules, {"torch_mlu": None}):
        assert register() is None


def test_require_v2_and_single_rank_guards() -> None:
    cfg_v1 = SimpleNamespace(model_config=SimpleNamespace(runner_type="generate"))
    require_v2_model_runner(cfg_v1)  # type: ignore[arg-type]

    require_single_rank(
        SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=False,
        )
    )  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="single-rank"):
        require_single_rank(
            SimpleNamespace(
                tensor_parallel_size=2,
                pipeline_parallel_size=1,
                data_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
                enable_expert_parallel=False,
            )
        )  # type: ignore[arg-type]


def test_mlu_platform_metadata_and_attention_resolution() -> None:
    assert MLUPlatform.device_type == "mlu"
    assert MLUPlatform.device_name == "mlu"
    assert MLUPlatform.dispatch_key == "MLU"
    assert MLUPlatform.dist_backend == "cncl"
    assert MLUPlatform.device_control_env_var == "CN_VISIBLE_DEVICES"

    selector_cfg = SimpleNamespace(
        use_mla=False,
        use_non_causal=False,
        head_size=128,
        dtype=torch.bfloat16,
        kv_cache_dtype="auto",
        block_size=128,
        use_sparse=False,
    )
    resolved = MLUPlatform.get_attn_backend_cls(
        selected_backend=None,
        attn_selector_config=selector_cfg,  # type: ignore[arg-type]
    )
    assert resolved == "vllm_mlu_native.attention.backend.MLUAttentionBackend"

    with pytest.raises(NotImplementedError):
        MLUPlatform.get_attn_backend_cls(
            selected_backend=None,
            attn_selector_config=SimpleNamespace(  # type: ignore[arg-type]
                use_mla=True,
                use_non_causal=False,
                head_size=128,
                dtype=torch.bfloat16,
                kv_cache_dtype="auto",
                block_size=128,
                use_sparse=False,
            ),
        )


def test_mlu_platform_check_and_update_config_sets_native_worker() -> None:
    from vllm.config import CompilationMode, CUDAGraphMode

    config: Any = SimpleNamespace(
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
        model_config=SimpleNamespace(
            enforce_eager=True,
            runner_type="generate",
            hf_config=SimpleNamespace(model_type="qwen3"),
            dtype=torch.bfloat16,
            quantization=None,
        ),
        cache_config=SimpleNamespace(
            block_size=None,
            user_specified_block_size=False,
            kv_cache_dtype="auto",
        ),
        scheduler_config=SimpleNamespace(enable_chunked_prefill=False),
        compilation_config=SimpleNamespace(
            mode=CompilationMode.NONE,
            cudagraph_mode=CUDAGraphMode.NONE,
            pass_config=SimpleNamespace(enable_fusion=False),
        ),
        speculative_config=None,
    )
    MLUPlatform.check_and_update_config(config)
    assert config.parallel_config.worker_cls == WORKER_CLS
    assert config.cache_config.block_size == 128

    # Reject legacy vllm_mlu worker classes explicitly.
    config.parallel_config.worker_cls = "vllm_mlu.v1.worker.mlu_worker.MLUWorker"
    with pytest.raises(ValueError, match="Legacy MLU worker_cls"):
        MLUPlatform.check_and_update_config(config)


def test_check_runtime_reports_versions_with_mocks() -> None:
    import vllm

    fake_tmo = ModuleType("torch_mlu_ops")
    fake_tmo.__version__ = "1.15.1"  # type: ignore[attr-defined]
    fake_mlu = SimpleNamespace(is_available=lambda: True, device_count=lambda: 2)
    with (
        patch.dict(
            sys.modules,
            {"torch_mlu": _make_fake_torch_mlu(), "torch_mlu_ops": fake_tmo},
        ),
        patch.object(vllm, "__version__", SUPPORTED_VLLM_VERSION),
        patch.object(torch, "mlu", fake_mlu, create=True),
        patch.object(torch.distributed, "is_backend_available", return_value=True),
    ):
        info = check_runtime()
    assert info["platform"] == "mlu"
    assert "Torch" in info
    assert "torch-mlu" in info
    assert "torch_mlu_ops" in info


def test_paged_kv_cache_lbhnc_layout_zero_and_cow_copy() -> None:
    spec = AttentionSpec(
        block_size=16,
        num_kv_heads=4,
        head_size=64,
        dtype=torch.bfloat16,
    )
    num_blocks = 8
    page_bytes = spec.page_size_bytes
    layer_cfg = KVCacheLayerConfig(
        manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
        spec=spec,
    )

    kv_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=num_blocks * page_bytes,
                layers=["layer.0"],
                layer_stride=0,
                block_stride=page_bytes,
            ),
            KVCacheTensor(
                size=num_blocks * page_bytes,
                layers=["layer.1"],
                layer_stride=0,
                block_stride=page_bytes,
            ),
        ],
        kv_cache_groups=[KVCacheGroup.from_layers({"layer.0": layer_cfg, "layer.1": layer_cfg})],
        kv_cache_layout=KVCacheLayout.LBHNC,
    )
    cache = PagedKVCache(kv_config, torch.device("cpu"))
    assert cache.block_size == 16
    assert cache.num_blocks == 8
    assert set(cache.caches) == {"layer.0", "layer.1"}
    for tensor in cache.caches.values():
        assert tensor.shape == (2, 8, 4, 16, 64)
        assert tensor.dtype == torch.bfloat16

    cache.caches["layer.0"][:, 2].fill_(3.5)
    cache.caches["layer.1"][:, 2].fill_(-1.25)

    frame = SimpleNamespace(
        new_block_ids_to_zero=[5],
        kv_cache_block_copies=[SimpleNamespace(src_block_id=2, dst_block_id=6)],
    )
    cache.caches["layer.0"][:, 5].fill_(9.0)
    cache.apply_scheduler_updates(frame)  # type: ignore[arg-type]

    zero_block = torch.zeros_like(cache.caches["layer.0"][:, 5])
    assert torch.equal(cache.caches["layer.0"][:, 5], zero_block)
    assert torch.equal(cache.caches["layer.0"][:, 6], cache.caches["layer.0"][:, 2])
    assert torch.equal(cache.caches["layer.1"][:, 6], cache.caches["layer.1"][:, 2])


def test_attention_backend_contracts() -> None:
    assert MLUAttentionBackend.get_name() == "MLU_EAGER"
    assert MLUAttentionBackend.supported_kv_cache_layouts() == (KVCacheLayout.LBHNC,)
    assert 128 in MLUAttentionBackend.get_supported_head_sizes()
    assert 128 in MLUAttentionBackend.get_supported_kernel_block_sizes()

    with pytest.raises(NotImplementedError):
        MLUAttentionImpl(16, 128, 128**-0.5, 8, sliding_window=64)
    with pytest.raises(NotImplementedError):
        MLUAttentionImpl(16, 128, 128**-0.5, 8, kv_cache_dtype="fp8")


def test_mlu_gr_platform_probe_and_discovery() -> None:
    import vllm.platforms as vllm_platforms

    from vllm_gr.platforms import BUILTIN_PROBES, mlu_platform_plugin
    from vllm_gr.platforms.mlu.gr.platform import MLUGRPlatform

    assert BUILTIN_PROBES["mlu"] is mlu_platform_plugin
    with patch.object(vllm_platforms, "current_platform", MLUPlatform()):
        assert mlu_platform_plugin() == "vllm_gr.platforms.mlu.gr.platform.MLUGRPlatform"

    gr_platform = MLUGRPlatform()
    assert gr_platform.backend_id == "mlu"
    assert gr_platform.native_platform_type is MLUPlatform
    assert gr_platform.default_use_v2_model_runner is True
    assert gr_platform.requires_beam_only is True
    assert gr_platform.get_gr_worker_cls() == "vllm_gr.platforms.mlu.gr.worker.MLUGRWorker"


def test_check_env_mlu_flag_and_setup_mlu_routing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from vllm_gr.entrypoints.cli.check_env import CheckEnvSubcommand

    fake_platform = SimpleNamespace(check_cli_environment=lambda: {"platform": "mlu"})
    with (
        patch("vllm_gr.platforms.mlu_platform_plugin", return_value="mlu_plugin"),
        patch("vllm_gr.platforms.get_current_gr_platform", return_value=fake_platform),
    ):
        CheckEnvSubcommand.cmd(argparse.Namespace(npu=False, mlu=True))
    assert "platform: mlu" in capsys.readouterr().out

    with (
        patch("vllm_gr.platforms.mlu_platform_plugin", return_value=None),
        pytest.raises(RuntimeError, match="--mlu requires the native MLU platform"),
    ):
        CheckEnvSubcommand.cmd(argparse.Namespace(npu=False, mlu=True))

    repo_root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("vllm_gr_setup_mlu", repo_root / "setup.py")
    assert spec and spec.loader
    setup_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(setup_mod)
    assert "mlu" in setup_mod._VALID_DEVICES
    monkeypatch.setattr(setup_mod, "_cached_device", None)
    monkeypatch.setenv("VLLM_GR_TARGET_DEVICE", "mlu")
    assert setup_mod.detect_target_device() == "mlu"
    reqs = setup_mod.get_install_requires()
    assert any(r.startswith("vllm==") for r in reqs)
    assert not any("vllm-mlu" in r or "vllm_mlu" in r for r in reqs)
