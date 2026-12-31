# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Translate GR configuration into native MLU Beam execution options."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from vllm_gr.config import GRConfig, resolve_candidate_width
from vllm_gr.config.models import ConstraintBackendKind, runtime_constraint_table
from vllm_gr.v1.beam.admission import beam_execution_batch_limit

if TYPE_CHECKING:
    from torch.nn import Module
    from vllm.config import SchedulerConfig, VllmConfig

OPTIONS_KEY = "mlu_gr"


def needs_stage_adapter(config: VllmConfig) -> bool:
    if "vllm_gr" not in (config.additional_config or {}):
        return False
    gr = GRConfig.from_vllm_config(config)
    return gr.beam_max_width is not None


def beam_capacity(gr: GRConfig, scheduler: SchedulerConfig) -> tuple[int, int]:
    """Size logical Beam state separately from the physical Decode input rows."""
    assert gr.beam_max_width is not None
    budget = scheduler.max_num_batched_tokens
    limit = min(beam_execution_batch_limit(scheduler), budget)
    sizes = gr.deployment.beam_batch_sizes
    batch = max((size for size in sizes if size <= limit), default=0)
    if not batch:
        raise ValueError(f"No gr.beam_batch_sizes={list(sizes)} fit the scheduler limit {limit}")
    return batch, min(batch * gr.beam_max_width, budget)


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
            from .beam.candidates import StageProjection

            enabled = StageProjection.supports(model)
        resolved["stage_lm_head"] = enabled
    return resolved
