# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""GR integration adapter for the independent native MLU backend."""

from __future__ import annotations

import os

from vllm_mlu_native import require_v2_model_runner as require_v2_model_runner


def register() -> str | None:
    """Discover an explicitly selected MLU without initializing a device context."""
    if "vllm_gr_mlu" not in os.environ.get("VLLM_PLUGINS", "").split(","):
        return None
    try:
        import torch_mlu  # noqa: F401 - registers torch.mlu
    except ModuleNotFoundError as exc:
        if exc.name == "torch_mlu":
            return None
        raise

    import torch

    if torch.mlu.device_count() > 0:
        from vllm_mlu_native.runtime.runtime import install_mlu_triton_compat

        install_mlu_triton_compat()
        return "vllm_mlu_native.platform.MLUPlatform"
    return None
