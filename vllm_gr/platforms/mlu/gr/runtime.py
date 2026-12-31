# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Runtime version policy for the GR MLU distribution."""

from __future__ import annotations

from vllm_gr.platforms import compat
from vllm_mlu_native.runtime import runtime

SUPPORTED_VLLM_VERSION = compat.SUPPORTED_VLLM_VERSION


def check_runtime() -> dict[str, str]:
    import vllm

    vllm_version = vllm.__version__
    if not compat.matches_public_version(vllm_version, SUPPORTED_VLLM_VERSION):
        raise RuntimeError(
            f"MLU native backend requires vLLM {SUPPORTED_VLLM_VERSION}, found {vllm_version}"
        )
    return runtime.check_runtime()
