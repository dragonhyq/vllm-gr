# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Load the GR MLU platform against a vendor base double on host-only CI."""

from importlib import import_module
from importlib.util import find_spec
from types import ModuleType

from vllm.platforms.interface import Platform, PlatformEnum

if find_spec("vllm_mlu") is None:
    import sys

    vendor = ModuleType("vllm_mlu.platforms.mlu")

    class MLUPlatform(Platform):  # type: ignore[misc]
        _enum = PlatformEnum.OOT
        device_type = "mlu"

    MLUPlatform.__module__ = vendor.__name__
    vars(vendor)["MLUPlatform"] = MLUPlatform
    sys.modules[vendor.__name__] = vendor
    try:
        MLUGRPlatform = import_module("vllm_gr.platforms.mlu.platform").MLUGRPlatform
    finally:
        del sys.modules[vendor.__name__]
else:
    MLUGRPlatform = import_module("vllm_gr.platforms.mlu.platform").MLUGRPlatform
