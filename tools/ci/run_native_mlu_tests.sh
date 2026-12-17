#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

set -euo pipefail

phase=${1:-ready}
case "$phase" in
    ready|merge|nightly) ;;
    *) echo "Usage: $0 [ready|merge|nightly]" >&2; exit 2 ;;
esac

export VLLM_GR_TARGET_DEVICE=mlu
export VLLM_WORKER_MULTIPROC_METHOD=spawn

# Native MLU runs directly on upstream vLLM without vllm_mlu.
# Do not select physical devices here: CI or the caller sets MLU_VISIBLE_DEVICES.
python3 -c 'import importlib.util, torch, torch_mlu, torch_mlu_ops; assert importlib.util.find_spec("vllm_mlu") is None; assert torch.mlu.is_available()'

if [[ "$phase" == ready ]]; then
    exec python3 -m pytest -c tests/mlu_native/pytest.ini \
        --durations=10 -sv -m 'l1 or (l2 and not model_test)' tests/mlu_native
fi

if [[ -z "${ONEREC_MODEL:-}" || ! -d "${ONEREC_MODEL}" ]]; then
    echo "Set ONEREC_MODEL to a local OneRec-1.7B checkpoint for $phase phase." >&2
    exit 1
fi
export ONEREC_MODEL HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

levels='l2'
if [[ "$phase" == nightly ]]; then
    levels='l1 or l2'
fi

exec python3 -m pytest -c tests/mlu_native/pytest.ini \
    --durations=10 -sv -m "$levels" tests/mlu_native
