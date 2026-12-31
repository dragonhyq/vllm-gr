# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""GR platform integration for the independently owned MLU V2 runner."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from vllm_gr.config import GRConfig, resolve_candidate_width
from vllm_gr.config.beam_widths import stage_candidate_width
from vllm_gr.config.models import runtime_constraint_table
from vllm_gr.platforms.errors import GRDeviceRequestError
from vllm_gr.platforms.interface import GRPlatform
from vllm_mlu_native import require_v2_model_runner
from vllm_mlu_native.platform import WORKER_CLS, MLUPlatform
from vllm_mlu_native.runtime.runtime import prepare_runtime

from .config import needs_stage_adapter, resolve_options
from .runtime import check_runtime

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_gr.constraints.table import ConstraintTable
    from vllm_gr.v1.beam.admission import BeamLimits
    from vllm_gr.v1.beam.batch_contracts import BeamBatchRequest
    from vllm_mlu_native.worker.model_runner import StageAdapter

    from .beam.candidates import MLUConstraintBackend


class MLUGRPlatform(GRPlatform, MLUPlatform):
    native_platform_type = MLUPlatform
    backend_id = "mlu"
    canonical_constraint_backend = "platform"
    beam_attention_backend_cls = "vllm_mlu_native.attention.backend.MLUAttentionBackend"
    default_use_v2_model_runner = True
    default_worker_decision = True
    requires_beam_only = True
    requires_custom_beam_attention = True
    supports_unconstrained = True
    supports_dynamic_width = True
    supports_sid_stage_vocab = True
    supports_online_trie_reload = True

    def get_gr_worker_cls(self) -> str:
        return "vllm_gr.platforms.mlu.gr.worker.MLUGRWorker"

    def get_stage_adapter(self) -> StageAdapter:
        from . import runner

        return runner

    def check_and_update_gr_config(self, config: VllmConfig) -> None:
        require_v2_model_runner(config)
        resolve_options(config)
        parallel = getattr(config, "parallel_config", None)
        if (
            parallel is not None
            and parallel.worker_cls == WORKER_CLS
            and needs_stage_adapter(config)
        ):
            parallel.worker_cls = self.get_gr_worker_cls()

    def validate_gr_request(self, config: VllmConfig, request: BeamBatchRequest | None) -> None:
        if request is None:
            return
        params = request.beam_params
        widths = params.per_parent_beam_widths
        if (
            widths is None
            and params.dynamic_beam_widths is None
            and params.candidate_width not in (None, params.beam_width)
        ):
            raise GRDeviceRequestError(
                "For fixed-width Prefill, candidate_width must equal beam_width"
            )
        gr = GRConfig.from_vllm_config(config)
        table = runtime_constraint_table(gr)
        constrained = table is not None and table.enabled
        assert gr.beam_max_width is not None
        capacity = max(gr.beam_max_width, resolve_candidate_width(gr))
        retained = params.dynamic_beam_widths or (params.beam_width,) * (
            len(widths) if widths else 1
        )
        for stage, width in enumerate(retained):
            k = stage_candidate_width(width, params.candidate_width, widths, stage)
            if k > capacity:
                raise GRDeviceRequestError(
                    f"Stage {stage} candidate_width={k} exceeds Beam workspace capacity {capacity}"
                )
        if not constrained:
            return
        assert table is not None
        if widths is None:
            widths = (
                (params.candidate_width,)
                if params.candidate_width is not None
                else params.dynamic_beam_widths or (params.beam_width,)
            )
        assert table.max_top_k is not None
        if max(widths) > table.max_top_k:
            raise GRDeviceRequestError(
                f"candidate_width={max(widths)} exceeds "
                f"constraint_table.max_top_k={table.max_top_k}"
            )

    def get_beam_limits(self, config: VllmConfig) -> BeamLimits:
        heads, size = self.beam_kv_geometry(config)
        return replace(
            super().get_beam_limits(config),
            runner_generation="v2",
            retain_candidate_widths=True,
            max_decode_rows=config.scheduler_config.max_num_batched_tokens,
            local_kv_heads=heads,
            head_size=size,
        )

    def check_environment(self) -> dict[str, str]:
        return check_runtime()

    def prepare_gr_engine(self) -> int:
        patch_count, self.worker_shutdown_timeout = prepare_runtime()
        return patch_count

    def beam_kv_geometry(self, config: VllmConfig) -> tuple[int, int]:
        hf = config.model_config.hf_config
        return hf.num_key_value_heads, hf.head_dim

    def validate_constraint_backend(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype,
        max_rows: int,
        max_top_k: int,
    ) -> None:
        if device.type not in ("mlu", "cpu") or dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("MLU constraints require MLU FP16/BF16")
        if max_top_k < 1 or max_rows < 1:
            raise ValueError("MLU Constraint Top-K requires positive max_top_k and max_rows")

    def create_constraint_backend(
        self,
        table: ConstraintTable,
        *,
        device: torch.device,
        dtype: torch.dtype,
        max_rows: int,
        max_top_k: int,
    ) -> MLUConstraintBackend:
        from .beam.candidates import MLUConstraintBackend

        self.validate_constraint_backend(
            device=device, dtype=dtype, max_rows=max_rows, max_top_k=max_top_k
        )
        return MLUConstraintBackend(
            table,
            device=device,
            dtype=dtype,
            max_rows=max_rows,
            max_top_k=max_top_k,
        )

    def release_accelerator_memory(self) -> None:
        from vllm_mlu_native.runtime.memory import release_accelerator_memory

        release_accelerator_memory()
