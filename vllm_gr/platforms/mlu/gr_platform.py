# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""GR platform integration for the independently owned MLU V2 runner."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

from vllm_gr.platforms.interface import GRPlatform

from . import require_v2_model_runner
from .platform import MLUPlatform
from .runtime import check_runtime, install_mlu_triton_compat

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class MLUGRPlatform(GRPlatform, MLUPlatform):
    native_platform_type = MLUPlatform
    backend_id = "mlu"
    beam_attention_backend_cls = "vllm_gr.platforms.mlu.attention.MLUAttentionBackend"
    default_use_v2_model_runner = True

    def get_gr_worker_cls(self) -> str:
        return "vllm_gr.platforms.mlu.worker.MLUWorker"

    def check_and_update_gr_config(self, config: VllmConfig) -> None:
        from vllm_gr.config import GRConfig

        require_v2_model_runner(config)
        if GRConfig.from_vllm_config(config).beam_max_width is not None:
            raise NotImplementedError("Native MLU GR Beam execution is not enabled yet")

    def check_environment(self) -> dict[str, str]:
        return check_runtime()

    def prepare_gr_engine(self) -> int:
        key = "VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS"
        value = os.environ.get(key, "").strip() or "15"
        if not value.isdecimal():
            raise ValueError(f"{key} must be a non-negative integer")
        os.environ[key] = value
        self.worker_shutdown_timeout = int(value)
        return int(install_mlu_triton_compat())

    def release_accelerator_memory(self) -> None:
        if torch.mlu.is_initialized():
            torch.mlu.synchronize()
            torch.mlu.empty_cache()
