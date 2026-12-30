# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""GR platform integration for the independently owned MLU V2 runner."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import torch

from vllm_gr.config import GRConfig, resolve_candidate_width
from vllm_gr.config.beam_widths import stage_candidate_width
from vllm_gr.config.models import ConstraintBackendKind, runtime_constraint_table
from vllm_gr.platforms.errors import GRDeviceRequestError
from vllm_gr.platforms.interface import GRPlatform

from . import require_v2_model_runner
from .platform import MLUPlatform
from .runtime import check_runtime, install_mlu_triton_compat

if TYPE_CHECKING:
    from torch.nn import Module
    from vllm.config import VllmConfig

    from vllm_gr.constraints.table import ConstraintTable
    from vllm_gr.v1.beam.admission import BeamLimits
    from vllm_gr.v1.beam.batch_contracts import BeamBatchRequest

    from .candidates import MLUConstraintBackend

OPTIONS_KEY = "mlu_gr"


def resolve_options(config: VllmConfig, *, model: Module | None = None) -> dict[str, Any]:
    """Resolve MLU-only options from native additional_config."""
    gr = GRConfig.from_vllm_config(config)
    options = (config.additional_config or {}).get(OPTIONS_KEY, {})
    if not isinstance(options, Mapping) or options.keys() - {"stage_lm_head"}:
        raise ValueError("Unknown MLU GR backend option")
    for key in ("stage_lm_head",):
        if type(options.get(key, False)) is not bool:
            raise ValueError(f"MLU {key} must be a boolean")
    if (
        gr.deployment.beam_width is None
        and gr.beam_max_width is not None
        and gr.beam_candidate_width not in (None, gr.beam_max_width)
    ):
        raise ValueError("For fixed-width Prefill, beam_candidate_width must equal beam_max_width")
    table = runtime_constraint_table(gr)
    canonical = table is not None and table.enabled
    if canonical:
        assert table is not None
        if table.backend not in (ConstraintBackendKind.AUTO, ConstraintBackendKind.PLATFORM):
            raise ValueError("Native MLU constraints require backend: auto or platform")
        assert table.max_top_k is not None
        candidate_width = resolve_candidate_width(gr)
        if candidate_width > table.max_top_k:
            raise ValueError(
                f"candidate_width={candidate_width} exceeds "
                f"constraint_table.max_top_k={table.max_top_k}"
            )
    if options.get("stage_lm_head") and not (canonical or gr.beam_sid_stage_vocab):
        raise ValueError("Stage LM Head needs a constraint or SID vocabulary")
    resolved = dict(options)
    if canonical or gr.beam_sid_stage_vocab:
        enabled = options.get("stage_lm_head", True)
        if model is not None and enabled:
            from .candidates import StageProjection

            enabled = StageProjection.supports(model)
        resolved["stage_lm_head"] = enabled
    return resolved


class MLUGRPlatform(GRPlatform, MLUPlatform):
    native_platform_type = MLUPlatform
    backend_id = "mlu"
    canonical_constraint_backend = "platform"
    beam_attention_backend_cls = "vllm_gr.platforms.mlu.attention.MLUAttentionBackend"
    default_use_v2_model_runner = True
    default_worker_decision = True
    requires_beam_only = False
    requires_custom_beam_attention = True
    supports_unconstrained = True
    supports_dynamic_width = True
    supports_sid_stage_vocab = True
    supports_online_trie_reload = True

    def get_gr_worker_cls(self) -> str:
        return "vllm_gr.platforms.mlu.worker.MLUWorker"

    def check_and_update_gr_config(self, config: VllmConfig) -> None:
        require_v2_model_runner(config)
        resolve_options(config)
        if GRConfig.from_vllm_config(config).beam_max_width is None:
            scheduler = config.scheduler_config
            if getattr(scheduler, "async_scheduling", False):
                scheduler.async_scheduling = False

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
        key = "VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS"
        value = os.environ.get(key, "").strip() or "15"
        if not value.isdecimal():
            raise ValueError(f"{key} must be a non-negative integer")
        os.environ[key] = value
        self.worker_shutdown_timeout = int(value)
        return int(install_mlu_triton_compat())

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
        from .candidates import MLUConstraintBackend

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
        if torch.mlu.is_initialized():
            torch.mlu.synchronize()
            torch.mlu.empty_cache()
