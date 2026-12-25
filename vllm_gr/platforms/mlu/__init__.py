# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Native MLU platform support for vLLM-GR."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def register() -> str | None:
    """Auto-discover MLU without initializing a device context."""
    try:
        import torch_mlu  # noqa: F401 - registers torch.mlu
    except ModuleNotFoundError as exc:
        if exc.name == "torch_mlu":
            return None
        raise

    import torch

    if torch.mlu.device_count() > 0:
        from .runtime import install_mlu_triton_compat

        install_mlu_triton_compat()
        return "vllm_gr.platforms.mlu.platform.MLUPlatform"
    return None


def require_v2_model_runner(config: VllmConfig) -> None:
    """The native MLU worker only implements the ModelRunner V2 protocol."""
    value = os.environ.get("VLLM_USE_V2_MODEL_RUNNER")
    if getattr(config, "use_v2_model_runner", True) is False or (
        value is not None and value.strip().lower() in ("0", "false", "no", "off", "")
    ):
        raise ValueError("MLU requires ModelRunner V2; unset VLLM_USE_V2_MODEL_RUNNER")
