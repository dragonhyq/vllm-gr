# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compatibility checks for the independent MLU runtime stack."""

from __future__ import annotations

import sys
import types
from importlib import metadata
from importlib.util import find_spec
from typing import Any

from packaging.version import Version

SUPPORTED_VLLM_VERSION = "0.34.0"


def install_mlu_triton_compat() -> bool:
    """Install placeholders for triton.experimental.gluon on Triton 3.4 MLU stacks.

    Upstream vLLM 0.34 unconditionally imports ``triton.experimental.gluon`` inside
    ``vllm.triton_utils`` whenever ``HAS_TRITON`` is True, while Cambricon's
    Triton 3.4 MLU build does not ship the experimental Gluon module.
    """
    if "triton.experimental.gluon" in sys.modules:
        return False
    if find_spec("triton") is None or find_spec("triton.experimental") is not None:
        return False

    def _dummy_decorator(*args: Any, **kwargs: Any) -> Any:
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda fn: fn

    experimental = types.ModuleType("triton.experimental")
    gluon = types.ModuleType("triton.experimental.gluon")
    gluon.jit = _dummy_decorator  # type: ignore[attr-defined]
    language = types.ModuleType("triton.experimental.gluon.language")
    language.constexpr = lambda value: value  # type: ignore[attr-defined]
    gluon.language = language  # type: ignore[attr-defined]
    experimental.gluon = gluon  # type: ignore[attr-defined]
    sys.modules["triton.experimental"] = experimental
    sys.modules["triton.experimental.gluon"] = gluon
    sys.modules["triton.experimental.gluon.language"] = language
    return True


def _dist_version(dist_name: str, fallback: str | None = None) -> str:
    try:
        return metadata.version(dist_name)
    except metadata.PackageNotFoundError:
        if fallback is not None:
            return fallback
        raise RuntimeError(f"MLU native runtime requires installed package {dist_name}") from None


def check_runtime() -> dict[str, str]:
    import torch
    import torch_mlu
    import torch_mlu_ops
    import vllm

    vllm_version = vllm.__version__
    if Version(vllm_version).public != SUPPORTED_VLLM_VERSION:
        raise RuntimeError(
            f"MLU native backend requires vLLM {SUPPORTED_VLLM_VERSION}, found {vllm_version}"
        )
    if not torch.mlu.is_available():
        raise RuntimeError("No Cambricon MLU device is available")
    if not torch.distributed.is_backend_available("cncl"):
        raise RuntimeError("The MLU runtime does not provide the CNCL backend")

    torch_mlu_version = _dist_version("torch-mlu", getattr(torch_mlu, "__version__", None))
    tmo_version = _dist_version("torch_mlu_ops", getattr(torch_mlu_ops, "__version__", None))
    return {
        "platform": "mlu",
        "vLLM": vllm_version,
        "Torch": torch.__version__,
        "torch-mlu": torch_mlu_version,
        "torch_mlu_ops": tmo_version,
    }


def check_device(device_id: int = 0) -> None:
    """Validate the bound device against supported MLU500+ architectures."""
    import torch

    major, minor = torch.mlu.get_device_capability(device_id)
    if major < 5:
        raise RuntimeError(
            f"The independent MLU backend requires compute capability >= 5.0, "
            f"found {major}.{minor}"
        )
