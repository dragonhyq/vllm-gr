# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Shared accelerator detection helpers for multi-backend tests (CUDA / NPU / MLU)."""

from __future__ import annotations

from typing import Literal

import pytest
import torch

AcceleratorType = Literal["cuda", "npu", "mlu"]


def detect_accelerator_type() -> AcceleratorType | None:
    """Return the active accelerator backend type, or None on CPU-only hosts."""
    if torch.cuda.is_available():
        return "cuda"
    try:
        import torch_npu
    except ModuleNotFoundError as exc:
        if exc.name != "torch_npu":
            raise
    else:
        if hasattr(torch_npu, "npu") and torch_npu.npu.is_available():
            return "npu"
    try:
        import torch_mlu
    except ModuleNotFoundError as exc:
        if exc.name != "torch_mlu":
            raise
    else:
        if hasattr(torch_mlu, "mlu") and torch_mlu.mlu.is_available():
            return "mlu"
    return None


def require_accelerator(
    *allowed: AcceleratorType,
    allow_module_level: bool = False,
) -> AcceleratorType:
    """Skip cleanly unless one of the allowed accelerators is available."""
    supported = allowed or ("cuda", "npu", "mlu")
    detected = detect_accelerator_type()
    if detected not in supported:
        names = " / ".join(s.upper() for s in supported)
        pytest.skip(
            f"Test requires {names} accelerator (detected={detected or 'cpu'})",
            allow_module_level=allow_module_level,
        )
    assert detected is not None
    return detected
