# Native MLU backend

The vLLM-GR wheel ships `vllm_mlu_native` alongside `vllm_gr`. Native modules
can import their runtime dependencies (`torch`, `torch_mlu`, `torch_mlu_ops`,
and upstream `vllm`) and each other. They must load with the entire `vllm_gr`
package unavailable. The [boundary tests](../tests/platforms/test_runtime_boundaries.py)
check imports and exercise worker startup and shutdown in an isolated process.

The GR adapter lives under [vllm_gr/platforms/mlu/gr](../vllm_gr/platforms/mlu/gr)
and extends the native [platform](platform.py) and [worker](worker/worker.py).
GR supplies model capabilities, a constraint provider, and a stage adapter to
the single [native runner](worker/model_runner.py).

## Upstream contracts and local changes

| Upstream source or interface | Local adaptation |
| --- | --- |
| vLLM `platforms/interface.py` and `v1/worker/worker_base.py` | [Platform](platform.py) selects the native worker and rejects legacy `vllm_mlu` paths. [Worker](worker/worker.py) initializes one MLU rank with CNCL and owns device teardown. |
| vLLM `v1/core/sched/output.py` and `v1/outputs.py` | [Model runner](worker/model_runner.py) builds native empty outputs and delegates GR stages through `StageAdapter`. |
| vLLM `v1/attention/backend.py` and `v1/kv_cache_interface.py` | [Attention](attention/backend.py) and [KV cache](attention/kv_cache.py) use `KVCacheLayout.LBHNC` with `torch_mlu_ops` paged kernels. |
| vLLM IR and OOT custom ops | [Operators](ops/) register TMO RMSNorm, SiLU-and-Mul, RoPE, and unquantized MoE. |

## Verification

From the repository root, run the host boundary and contract suites:

```bash
python -m pytest --strict-test-levels tests/platforms/test_runtime_boundaries.py
python -m pytest -c tests/mlu_native/pytest.ini -m 'cpu_test and l1' tests/mlu_native
```
