# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""MLU device operators and their native vLLM adapters."""


def register_ir_ops() -> str:
    from ..runtime import install_mlu_triton_compat

    install_mlu_triton_compat()
    # Importing layers installs both IR providers and native OOT layers.
    from .layers import IR_PROVIDER

    return IR_PROVIDER


def register_model_ops(model_type: str) -> None:
    """Register the model's operators before native model construction."""
    from vllm_gr.models import model_features

    register_ir_ops()
    if model_features(model_type).unquantized_moe:
        from . import moe  # noqa: F401 - register the native OOT MoE method
