# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compatibility checks for the independent MLU runtime stack."""

from __future__ import annotations

import os
import sys
import types
from importlib import import_module, metadata
from importlib.util import find_spec
from typing import Any


def _install_mlu_triton_noinline_compat() -> bool:
    """Allow importing upstream vLLM 0.36 CUDA Triton kernels using noinline=True.

    Upstream vLLM 0.36 imports ``vllm.v1.sample.ops.topk_topp_triton`` during
    distributed shutdown, which decorates helper kernels with
    ``@triton.jit(noinline=True)``. Cambricon's Triton MLU build raises
    ``RuntimeError`` at import time when ``noinline=True``.
    """
    if find_spec("triton") is None:
        return False
    try:
        triton_jit = import_module("triton.runtime.jit")
    except Exception:
        return False
    jit_cls = getattr(triton_jit, "JITFunction", None)
    if jit_cls is None or getattr(jit_cls.__init__, "_vllm_mlu_noinline_compat", False):
        return False
    orig_init = jit_cls.__init__

    def _mlu_compat_init(self: Any, *args: Any, **kwargs: Any) -> None:
        try:
            orig_init(self, *args, **kwargs)
        except RuntimeError as exc:
            if "noinline" not in str(exc):
                raise
            if kwargs.get("noinline") is True:
                kwargs = dict(kwargs, noinline=False)
                orig_init(self, *args, **kwargs)
                return
            if len(args) >= 6 and args[5] is True:
                fixed = list(args)
                fixed[5] = False
                orig_init(self, *fixed, **kwargs)
                return
            raise

    _mlu_compat_init._vllm_mlu_noinline_compat = True  # type: ignore[attr-defined]
    jit_cls.__init__ = _mlu_compat_init  # type: ignore[method-assign]
    return True


def install_mlu_triton_compat() -> bool:
    """Install compatibility shims for Cambricon Triton 3.4 stacks on vLLM 0.36.

    Upstream vLLM unconditionally imports ``triton.experimental.gluon`` inside
    ``vllm.triton_utils`` whenever ``HAS_TRITON`` is True, and imports
    ``@triton.jit(noinline=True)`` kernels during shutdown, while Cambricon's
    Triton 3.4 MLU build lacks Gluon and rejects ``noinline=True`` at import time.
    """
    installed = _install_mlu_triton_noinline_compat()
    if "triton.experimental.gluon" in sys.modules:
        return installed
    if find_spec("triton") is None or find_spec("triton.experimental") is not None:
        return installed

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


def prepare_runtime() -> tuple[int, int]:
    """Configure MLU process defaults and Triton shims before worker startup."""
    key = "VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS"
    value = os.environ.get(key, "").strip() or "15"
    if not value.isdecimal():
        raise ValueError(f"{key} must be a non-negative integer")
    os.environ[key] = value
    return int(install_mlu_triton_compat()), int(value)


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

    if not torch.mlu.is_available():
        raise RuntimeError("No Cambricon MLU device is available")
    if not torch.distributed.is_backend_available("cncl"):
        raise RuntimeError("The MLU runtime does not provide the CNCL backend")

    torch_mlu_version = _dist_version("torch-mlu", getattr(torch_mlu, "__version__", None))
    tmo_version = _dist_version("torch_mlu_ops", getattr(torch_mlu_ops, "__version__", None))
    return {
        "platform": "mlu",
        "vLLM": vllm.__version__,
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
