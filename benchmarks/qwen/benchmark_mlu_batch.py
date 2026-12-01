# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Offline MLU Beam/greedy benchmark with exact prompt and output lengths.

Run each mode in a separate process. Repeated token-ID prompts and prefix
caching intentionally match the supplied warm-cache customer workload.
"""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import statistics
import subprocess
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("gr-beam", "native-beam", "greedy"), default="gr-beam")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--beam-width", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--cases", nargs="+", default=["300:50", "400:100", "500:150"])
    parser.add_argument("--memory-utilization", type=float, default=0.9)
    parser.add_argument(
        "--decode-graph",
        action="store_true",
        help="Replay MLU decode using the GR Beam or native greedy runner",
    )
    args = parser.parse_args()
    if args.decode_graph and args.mode == "native-beam":
        parser.error("--decode-graph supports gr-beam and greedy")
    cases = [tuple(map(int, case.split(":"))) for case in args.cases]
    if (
        args.iterations < 1
        or args.warmup < 0
        or any(len(case) != 2 or min(case) < 1 for case in cases)
    ):
        parser.error("require positive lengths/iterations and nonnegative warmup")

    if args.decode_graph and args.mode == "gr-beam":
        # Let vllm-mlu honor compilation_config instead of forcing its native
        # decode graph. The GR runner owns the graph measured by this mode.
        os.environ["VLLM_V1_COMPILE"] = "1"

    import torch
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import BeamSearchParams

    from vllm_gr.entrypoints.llm import GRLLM

    args.output.mkdir(parents=True, exist_ok=True)
    engine_kwargs = dict(
        model=args.model,
        tensor_parallel_size=1,
        dtype="bfloat16",
        max_model_len=2048,
        max_num_seqs=args.batch_size,
        max_num_batched_tokens=max(16384, args.batch_size * max(c[0] for c in cases)),
        gpu_memory_utilization=args.memory_utilization,
        trust_remote_code=True,
        enforce_eager=not args.decode_graph,
        enable_prefix_caching=True,
        disable_log_stats=True,
        seed=0,
    )
    if args.mode == "gr-beam":
        engine_kwargs.update(
            attention_backend="CUSTOM",
            gr=dict(
                beam_width=[args.beam_width],
                candidate_width=[args.beam_width],
                max_decode_steps=max(c[1] for c in cases),
                beam_batch_sizes=[args.batch_size],
                beam_graph_enabled=args.decode_graph,
                prefill_graph_enabled=False,
                constraint_mode="none",
            ),
        )
    if args.decode_graph:
        if args.mode == "gr-beam":
            engine_kwargs["compilation_config"] = {"mode": 0, "cudagraph_mode": "NONE"}
        else:
            engine_kwargs["compilation_config"] = {
                "mode": 0,
                "cudagraph_mode": "FULL_DECODE_ONLY",
                "cudagraph_capture_sizes": [args.batch_size],
            }
    metadata = dict(
        arguments={**vars(args), "output": str(args.output)},
        engine_kwargs=engine_kwargs,
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        versions={
            name: importlib.metadata.version(name)
            for name in ("vllm", "vllm-mlu", "torch", "torch-mlu")
        },
        environment={
            name: os.environ.get(name)
            for name in (
                "CN_VISIBLE_DEVICES",
                "VLLM_USE_V2_MODEL_RUNNER",
                "VLLM_V1_COMPILE",
                "PYTHONPATH",
            )
        },
        workload="identical token-ID 1 prompts; prefix caching enabled; warmed per case",
        timing="synchronized wall clock around full offline API including output materialization",
        ttft_tpot="unavailable: offline Beam exposes only finalized outputs; no estimates",
    )
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    llm = (GRLLM if args.mode == "gr-beam" else LLM)(**engine_kwargs)
    submissions = []
    if args.mode == "gr-beam":
        submit = llm.llm_engine.submit_gr_session

        def record_submission(request):
            submissions.append((request.batch_id, len(request.items)))
            return submit(request)

        llm.llm_engine.submit_gr_session = record_submission
    results = []
    try:
        for input_len, output_len in cases:
            prompts = [{"prompt_token_ids": [1] * input_len} for _ in range(args.batch_size)]
            is_beam = args.mode != "greedy"
            params = (
                BeamSearchParams(
                    beam_width=args.beam_width,
                    max_tokens=output_len,
                    temperature=0.0,
                    ignore_eos=True,
                )
                if is_beam
                else SamplingParams(max_tokens=output_len, temperature=0.0, ignore_eos=True)
            )
            latencies, digests = [], []
            for iteration in range(args.warmup + args.iterations):
                submissions.clear()
                torch.mlu.synchronize()
                start = time.perf_counter()
                outputs = (
                    llm.beam_search(prompts, params, use_tqdm=False)
                    if is_beam
                    else llm.generate(prompts, params, use_tqdm=False)
                )
                torch.mlu.synchronize()
                elapsed = time.perf_counter() - start
                if args.mode == "gr-beam":
                    assert len(submissions) == 1 and submissions[0][1] == args.batch_size
                assert len(outputs) == args.batch_size
                tokens = []
                for output in outputs:
                    if is_beam:
                        assert len(output.sequences) == args.beam_width
                        tails = []
                        for sequence in output.sequences:
                            assert sequence.tokens[:input_len] == [1] * input_len
                            tails.append(sequence.tokens[input_len:])
                    else:
                        assert len(output.outputs) == 1
                        tails = [list(output.outputs[0].token_ids)]
                    assert all(len(tail) == output_len for tail in tails)
                    tokens.append(tails)
                digest = hashlib.sha256(json.dumps(tokens).encode()).hexdigest()
                warmup = iteration < args.warmup
                print(
                    json.dumps(
                        dict(
                            case=[input_len, output_len],
                            iteration=iteration,
                            warmup=warmup,
                            elapsed_s=elapsed,
                            output_sha256=digest,
                            gr_submissions=submissions.copy(),
                        )
                    ),
                    flush=True,
                )
                if not warmup:
                    latencies.append(elapsed)
                    digests.append(digest)
            median = statistics.median(latencies)
            returned_tokens = args.batch_size * output_len * (args.beam_width if is_beam else 1)
            record = dict(
                mode=args.mode,
                input_len=input_len,
                output_len=output_len,
                batch_size=args.batch_size,
                beam_width=args.beam_width if is_beam else 1,
                median_e2e_ms=median * 1000,
                best_beam_equivalent_tokens_per_s=args.batch_size * output_len / median,
                all_returned_tokens_per_s=returned_tokens / median,
                requests_per_s=args.batch_size / median,
                ttft_ms=None,
                tpot_ms=None,
                measured_latencies_s=latencies,
                output_sha256=digests,
                repeat_outputs_identical=len(set(digests)) == 1,
            )
            results.append(record)
            (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
            with (args.output / "results.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(record))
                writer.writeheader()
                writer.writerows(results)
            (args.output / f"outputs_{input_len}_{output_len}.json").write_text(json.dumps(tokens))
            print(json.dumps(record), flush=True)
    finally:
        if args.mode == "gr-beam":
            llm.shutdown()


if __name__ == "__main__":
    main()
