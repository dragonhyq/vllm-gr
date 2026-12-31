# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Independent Cambricon MLU runtime and ModelRunner V2 backend."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def require_v2_model_runner(config: VllmConfig) -> None:
    """The native MLU worker only implements the ModelRunner V2 protocol."""
    value = os.environ.get("VLLM_USE_V2_MODEL_RUNNER")
    if getattr(config, "use_v2_model_runner", True) is False or (
        value is not None and value.strip().lower() in ("0", "false", "no", "off", "")
    ):
        raise ValueError("MLU requires ModelRunner V2; unset VLLM_USE_V2_MODEL_RUNNER")
