# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""MLU-only discovery, configuration transport, and native selector compatibility."""

from dataclasses import asdict
from functools import cache
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import vllm.platforms
from vllm.v1.attention import selector
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from tests.helpers.mlu_platform import MLUGRPlatform
from tests.helpers.native_platform import native_platform
from vllm_gr import platforms
from vllm_gr.config import GRConfig
from vllm_gr.platforms.admission import BeamLimits
from vllm_gr.v1.attention import selector_patch

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_mlu_discovery_preserves_native_platform_and_publishes_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native = MLUGRPlatform.native_platform_type()
    monkeypatch.setattr(vllm.platforms, "current_platform", native)
    selected = platforms.get_current_gr_platform()
    assert isinstance(selected, MLUGRPlatform)
    assert vllm.platforms.current_platform is native
    assert selected.get_gr_worker_cls() == "vllm_gr.v1.worker.mlu.worker.MLUGRWorker"
    limits = selected.get_beam_limits(SimpleNamespace(use_v2_model_runner=True))
    assert BeamLimits(**asdict(limits)) == limits
    assert limits.device_type == "mlu"
    assert limits.runner_generation == "v2"
    assert limits.supports_unconstrained
    assert not limits.supports_dynamic_width
    assert not limits.supports_sid_stage_vocab
    assert limits.constraint_backend is None
    for enum, device in (("CUDA", "cuda"), ("OOT", "npu"), ("CPU", "cpu")):
        monkeypatch.setattr(vllm.platforms, "current_platform", native_platform(enum, device))
        assert platforms.mlu_platform_plugin() is None


def test_mlu_configuration_reasserts_vendor_entry_and_scheduler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.platforms.mlu import engine_core_patch, scheduler_patch

    entry = Mock()
    scheduler = Mock()
    monkeypatch.setattr(engine_core_patch, "install_mlu_engine_core_entry", entry)
    monkeypatch.setattr(scheduler_patch, "install_mlu_scheduler_patch", scheduler)
    config = SimpleNamespace(additional_config={}, use_v2_model_runner=True)
    GRConfig().write_to_vllm_config(config)
    MLUGRPlatform().check_and_update_gr_config(config)
    entry.assert_called_once_with()
    scheduler.assert_called_once_with(config)
    config.use_v2_model_runner = False
    with pytest.raises(ValueError, match="requires ModelRunner V2"):
        MLUGRPlatform().check_and_update_gr_config(config)


def test_mlu_selector_keeps_native_cache_dtype_and_shared_custom_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.platforms.mlu.attention import install_mlu_attention_selector

    calls = Mock(return_value=dict)
    monkeypatch.setattr(selector, "_cached_get_attn_backend", cache(calls))
    choose = Mock(return_value="builtins.list")
    monkeypatch.setattr(
        platforms,
        "get_current_gr_platform",
        lambda **kw: SimpleNamespace(get_gr_attention_backend_cls=choose),
    )
    enabled = [False]
    monkeypatch.setattr(selector_patch, "_gr_attention_is_custom", lambda: enabled[0])
    selector_patch.install_gr_attention_selector()
    install_mlu_attention_selector()
    installed = selector._cached_get_attn_backend
    install_mlu_attention_selector()
    selector_patch.install_gr_attention_selector()
    assert selector._cached_get_attn_backend is installed
    for dtype in ("auto", "fp8", "auto"):
        assert installed(None, 64, num_heads=8, _run_kv_cache_dtype=dtype) is dict
    assert calls.call_count == 2
    enabled[0] = True
    assert installed(None, 64, num_heads=8, _run_kv_cache_dtype="auto") is list
    choose.assert_called_once_with(None, 64, num_heads=8)
    assert installed(AttentionBackendEnum.FLASH_ATTN, 64, _run_kv_cache_dtype="fp8") is dict
    calls.assert_called_with(
        AttentionBackendEnum.FLASH_ATTN, 64, num_heads=None, _run_kv_cache_dtype="fp8"
    )


@pytest.mark.parametrize("fail", [False, True])  # type: ignore[misc]
def test_mlu_config_filter_restores_gr_snapshot_and_limits(
    monkeypatch: pytest.MonkeyPatch,
    fail: bool,
) -> None:
    import sys
    from types import ModuleType

    from vllm_gr.platforms.mlu.config_patch import install_mlu_config_filter

    vendor = ModuleType("vllm_mlu")
    config_module = ModuleType("vllm_mlu.mlu_config")
    config = SimpleNamespace(
        additional_config={
            "vllm_gr": {"beam_max_width": 3},
            "vllm_gr_limits": {"device_type": "mlu"},
            "native_setting": True,
        }
    )
    original_mapping = config.additional_config

    def init(native: SimpleNamespace) -> str:
        assert native is config
        assert native.additional_config == {"native_setting": True}
        if fail:
            raise ValueError("native failure")
        return "native result"

    setattr(config_module, "init_mlu_config", init)
    setattr(vendor, "mlu_config", config_module)
    monkeypatch.setitem(sys.modules, vendor.__name__, vendor)
    monkeypatch.setitem(sys.modules, config_module.__name__, config_module)
    assert install_mlu_config_filter() == 1
    assert install_mlu_config_filter() == 0
    if fail:
        with pytest.raises(ValueError, match="native failure"):
            getattr(config_module, "init_mlu_config")(config)
    else:
        assert getattr(config_module, "init_mlu_config")(config) == "native result"
    assert config.additional_config is original_mapping
