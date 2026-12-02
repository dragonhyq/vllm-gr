# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""The MLU subclass uses the native runner factory without replacing vendor methods."""

import subprocess
import sys

import pytest

from tests.helpers.paths import REPO_ROOT

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_mlu_subclass_preserves_native_initialization_and_factory() -> None:
    code = """
import importlib
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

events = []
class NativeWorker:
    def __init__(self):
        events.append("native_init")
        self.vllm_config = SimpleNamespace(is_mm_encoder_only=False)
        self.use_v2_model_runner = True
    def init_device(self):
        events.append("native_device")
        self.device = "mlu:0"
        events.append("native_workspace")
        self.model_runner = self._make_model_runner()
    def _make_model_runner(self):
        raise AssertionError("native runner selected for GR")
native = ModuleType("vllm_mlu.v1.worker.gpu_worker")
native.MLUWorker = NativeWorker
sys.modules[native.__name__] = native
utils = ModuleType("vllm_mlu._mlu_utils")
utils.VLLM_MLU_DP_AR_OVERLAP = False
sys.modules[utils.__name__] = utils
runner_module = ModuleType("vllm_gr.v1.worker.mlu.model_runner")
def make_runner(config, device):
    events.append("gr_runner")
    assert device == "mlu:0"
    return SimpleNamespace(vllm_config=config)
runner_module.MLUGRModelRunner = make_runner
sys.modules[runner_module.__name__] = runner_module
original = NativeWorker.init_device
factory = NativeWorker._make_model_runner
worker_module = importlib.import_module("vllm_gr.v1.worker.mlu.worker")
with patch("vllm_gr.platforms.mlu.config_patch.install_mlu_config_filter",
           side_effect=lambda: events.append("filter")), \\
     patch("vllm_gr.v1.worker.mlu.numpy_staging.install_numpy_staging",
           side_effect=lambda: events.append("staging")):
    worker = worker_module.MLUGRWorker()
    worker.init_device()
    assert events == ["filter", "native_init", "staging", "native_device",
                      "native_workspace", "gr_runner"], events
    assert worker.model_runner.vllm_config is worker.vllm_config
    assert NativeWorker.init_device is original
    assert NativeWorker._make_model_runner is factory
    events.clear()
    worker.use_v2_model_runner = False
    try:
        worker.init_device()
    except ValueError as exc:
        assert "requires ModelRunner V2" in str(exc)
    else:
        raise AssertionError("unsupported V1 accepted")
    assert not events
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
