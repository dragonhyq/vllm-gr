# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Translate GR configuration into native MLU Graph settings."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from vllm_mlu_native.graph.manager import MLUGraphManager, MLUGraphSettings

from .config import beam_capacity


def build_graph_manager(runner: Any, gr: Any, options: Mapping[str, Any]) -> MLUGraphManager:
    config = runner.vllm_config
    deployment = gr.deployment
    settings = MLUGraphSettings(
        max_batch=beam_capacity(gr, config.scheduler_config)[0],
        batch_sizes=tuple(deployment.beam_batch_sizes),
        prefill_kv_bound=deployment.prefill_kv_bound,
        steps=max(0, gr.beam_max_decode_steps - 1),
        widths=tuple(gr.beam_graph_widths or ()),
        decode_graphs=bool(gr.beam_graph_active),
        width=gr.beam_max_width,
    )
    return MLUGraphManager(runner, settings, options)
