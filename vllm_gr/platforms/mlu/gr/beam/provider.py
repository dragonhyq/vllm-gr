# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Translate GR settings and bind a single Beam session to the native MLU runner."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..config import beam_capacity


def close_attention(runner: Any) -> None:
    from vllm_gr.v1.worker.runner import close_gr_attention

    close_gr_attention(runner)


def initialize_beam(
    runner: Any,
    gr: Any,
    options: Mapping[str, Any],
    *,
    output_handler: Any,
    sid_token_ids: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None,
) -> None:
    from vllm_gr.config.models import runtime_constraint_table
    from vllm_gr.constraints.loader import load_constraint_backend
    from vllm_gr.v1.worker.hot_update import versioned_constraint_table

    from .runner import MLUBeamExecution, prepare_constraint_backend

    assert gr.beam_max_width is not None
    model = runner.vllm_config.model_config
    _, rows = beam_capacity(gr, runner.vllm_config.scheduler_config)
    table = runtime_constraint_table(gr)
    versioned_table = None
    if table is not None and table.enabled:
        runner.constraint_backend = load_constraint_backend(
            table,
            device=runner.device,
            vocab_size=model.get_vocab_size(),
            dtype=model.dtype,
            max_rows=rows,
        )
        versioned_table = versioned_constraint_table(
            runner,
            runner.constraint_backend,
            prepare_backend=lambda runner, backend: prepare_constraint_backend(
                runner, backend, stage_lm_head=bool(options.get("stage_lm_head"))
            ),
        )
        runner.constraint_backend = versioned_table
    runner.beam_execution = MLUBeamExecution(
        runner,
        gr,
        options,
        versioned_table,
        sid_token_ids=sid_token_ids,
        output_handler=output_handler,
    )
    if not model.enforce_eager:
        from ..graph import build_graph_manager

        runner.graph_manager = build_graph_manager(runner, gr, options)
