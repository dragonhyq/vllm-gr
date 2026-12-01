# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Native MLU platform extensions for eager GR Beam execution."""

from dataclasses import replace
from typing import cast

from vllm_mlu.platforms.mlu import MLUPlatform

from ..interface import BeamAttentionExecution, GRPlatform


class MLUGRPlatform(GRPlatform, MLUPlatform):
    native_platform_type = MLUPlatform
    backend_id = "mlu"
    vendor_distribution = "vllm-mlu"
    beam_attention_layout = "mlu"
    default_use_v2_model_runner = True
    supports_unconstrained = True

    def get_gr_worker_cls(self) -> str:
        return "vllm_gr.v1.worker.mlu.worker.MLUGRWorker"

    def check_environment(self) -> dict[str, str]:
        from .. import mlu_platform_plugin
        from ..compat import (
            SUPPORTED_VLLM_MLU_VERSION,
            installed_version,
            require_runtime_version,
        )

        if mlu_platform_plugin() is None:
            raise RuntimeError("MLU integration requires the native MLU platform")
        report = {
            "platform": "mlu",
            "vllm": require_runtime_version("vllm", SUPPORTED_VLLM_MLU_VERSION),
        }
        vendor = installed_version(self.vendor_distribution)
        if vendor is not None:
            report[self.vendor_distribution] = vendor
        return report

    def prepare_gr_engine(self) -> int:
        from .attention import install_mlu_attention_selector
        from .config_patch import install_mlu_config_filter

        install_mlu_attention_selector()
        return install_mlu_config_filter()

    def check_and_update_gr_config(self, config) -> None:
        from vllm_gr.config import GRConfig
        from vllm_gr.config.models import runtime_constraint_table

        from .engine_core_patch import install_mlu_engine_core_entry
        from .scheduler_patch import install_mlu_scheduler_patch

        gr = GRConfig.from_vllm_config(config)
        if not getattr(config, "use_v2_model_runner", False):
            raise ValueError("MLU GR runner integration requires ModelRunner V2")
        table = runtime_constraint_table(gr)
        if table is not None and table.enabled:
            raise NotImplementedError("MLU GR constraint-table execution is not implemented")
        if gr.npu_decode_execution == "xllm":
            raise ValueError("MLU does not support npu_decode_execution='xllm'")
        if gr.beam_sid_stage_vocab:
            raise ValueError("MLU does not support beam.sid_stage_vocab")
        install_mlu_engine_core_entry()
        install_mlu_scheduler_patch(config)

    def get_beam_limits(self, config):
        return replace(super().get_beam_limits(config), constraint_backend=None)

    def get_attention_execution(self) -> BeamAttentionExecution:
        from vllm_gr.v1.attention.backends import beam_attn_mlu

        return cast(BeamAttentionExecution, beam_attn_mlu)
