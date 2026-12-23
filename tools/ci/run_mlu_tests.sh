#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

set -euo pipefail

phase=${1:-ready}
if [[ $# -gt 0 ]]; then
    shift
fi

case "$phase" in
    ready|merge|nightly) ;;
    *) echo "Usage: $0 [ready|merge|nightly] [pytest args...]" >&2; exit 2 ;;
esac

export VLLM_GR_TARGET_DEVICE=mlu
export VLLM_WORKER_MULTIPROC_METHOD=spawn

# Verify Cambricon MLU runtime and device visibility before running tests.
python3 -c 'import torch, torch_mlu, vllm_mlu; assert torch.mlu.is_available()'

if [[ "$phase" == ready || "$phase" == merge ]]; then
    exec python3 -m pytest --strict-test-levels --durations=10 -sv \
        -m '(l1 or l2) and mlu_test' tests "$@"
fi

# Nightly: E2E OneRec-1.7B eager constrained beam search on MLU.
# Fail loudly if the model snapshot is missing instead of silently skipping.
if [[ -z "${VLLM_GR_TEST_MODEL:-}" || ! -d "${VLLM_GR_TEST_MODEL}" ]]; then
    echo "ERROR: VLLM_GR_TEST_MODEL must point to the OneRec-1.7B snapshot directory." >&2
    exit 1
fi
export VLLM_GR_TEST_MODEL HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

exec python3 -m pytest --run-slow --strict-test-levels --durations=10 -sv \
    -m 'l3 and mlu_test' \
    tests/mlu/e2e/test_beam_reorder_mlu.py "$@"
