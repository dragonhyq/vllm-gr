# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""MLU device operators and their native vLLM adapters."""

from __future__ import annotations


def register_ir_ops() -> str:
    from ..runtime.runtime import install_mlu_triton_compat

    install_mlu_triton_compat()
    # Importing layers installs both IR providers and native OOT layers.
    from .layers import IR_PROVIDER

    return IR_PROVIDER


def register_model_ops(*, unquantized_moe: bool) -> None:
    """Register the model's operators before native model construction."""
    register_ir_ops()
    if unquantized_moe:
        from . import moe  # noqa: F401 - register the native OOT MoE method
