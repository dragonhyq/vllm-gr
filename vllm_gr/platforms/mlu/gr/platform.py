# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""GR platform integration for the independently owned MLU V2 runner."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_gr.platforms.interface import GRPlatform
from vllm_mlu_native import require_v2_model_runner
from vllm_mlu_native.platform import WORKER_CLS, MLUPlatform
from vllm_mlu_native.runtime.runtime import prepare_runtime

from .runtime import check_runtime

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class MLUGRPlatform(GRPlatform, MLUPlatform):
    native_platform_type = MLUPlatform
    backend_id = "mlu"
    beam_attention_backend_cls = "vllm_mlu_native.attention.backend.MLUAttentionBackend"
    default_use_v2_model_runner = True
    requires_beam_only = True

    def get_gr_worker_cls(self) -> str:
        return WORKER_CLS

    def check_and_update_gr_config(self, config: VllmConfig) -> None:
        require_v2_model_runner(config)

    def check_environment(self) -> dict[str, str]:
        return check_runtime()

    def prepare_gr_engine(self) -> int:
        patch_count, self.worker_shutdown_timeout = prepare_runtime()
        return patch_count

    def release_accelerator_memory(self) -> None:
        from vllm_mlu_native.runtime.memory import release_accelerator_memory

        release_accelerator_memory()
