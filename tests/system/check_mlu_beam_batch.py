# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compare online MLU Beam batches with individual requests and saved baseline outputs.

Run a width-128 eager server with gr.beam_batch_sizes containing the tested
sizes and sufficient Prefill capacity. Use --batch-size 32 for the MLU
extension. Use --singles-only on the previous revision
to record the baseline, then --baseline on the changed server. This checks
functional parity, not dataset Recall or performance.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--singles-only", action="store_true")
    parser.add_argument("--batch-size", type=int, choices=(8, 32), default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    prompts = [
        "Video history: "
        + " ".join(
            f"<|sid_begin|><s_a_{346 + item + i}><s_b_{6566 - i}><s_c_{5603 + i}><|sid_end|>"
            for i in range(length)
        )
        + ". Recommend the next video."
        for item, length in enumerate((1, 2, 3, 5, 8, 12, 18, 25) * (args.batch_size // 8))
    ]
    baseline = None
    if args.baseline:
        baseline = json.loads(args.baseline.read_text())
        assert baseline["prompts"] == prompts
    calls = []

    def infer(indices, name, *, single=False):
        payload = dict(
            model=args.model,
            prompt=prompts[indices[0]] if single else [prompts[i] for i in indices],
            use_beam_search=True,
            n=128,
            temperature=0.0,
            max_tokens=5,
            ignore_eos=True,
            return_token_ids=True,
            vllm_xargs=dict(begin_token="<|sid_begin|>", end_token="<|sid_end|>"),
        )
        if not single and len(indices) == 1:
            payload["vllm_xargs"]["trie_ids"] = [0]
        (args.output / f"{name}-request.json").write_text(json.dumps(payload, indent=2) + "\n")
        request = Request(
            args.base_url.rstrip("/") + "/v1/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=300) as response:
            assert response.status == 200
            data = json.load(response)
        (args.output / f"{name}-response.json").write_text(json.dumps(data, indent=2) + "\n")
        assert data["model"] == args.model
        choices = data["choices"]
        assert len(choices) == 128 * len(indices)
        assert [choice["index"] for choice in choices] == list(range(len(choices)))
        assert all(
            len(choice["token_ids"]) == 5 and choice["finish_reason"] == "length"
            for choice in choices
        )
        ranked = []
        for position, index in enumerate(indices):
            part = choices[position * 128 : (position + 1) * 128]
            assert len({tuple(choice["token_ids"]) for choice in part}) == 128
            result = [[choice["text"], choice["token_ids"]] for choice in part]
            if baseline:
                assert result == baseline["singles"][index], (
                    f"{name}: prompt {index} differs from baseline"
                )
            ranked.append(result)
        assert data["usage"]["completion_tokens"] == len(indices) * 128 * 5
        assert (
            data["usage"]["total_tokens"]
            == data["usage"]["prompt_tokens"] + data["usage"]["completion_tokens"]
        )
        calls.append(dict(name=name, id=data["id"], batch_size=len(indices), grouped=not single))
        print(f"{name}: {len(indices)} prompts, {len(choices)} ranked sequences passed", flush=True)
        return ranked

    # A fresh server sees the largest batch first, before prefix-cache hits.
    count = args.batch_size
    cold = None if args.singles_only else infer(list(range(count)), f"cold-batch-{count}")
    singles = [infer([i], f"single-{i}", single=True)[0] for i in range(count)]
    if cold is not None:
        assert cold == singles, "cold batch differs from individual requests"
        sizes = range(1, 9) if count == 8 else (1, 2, 4, 8, 9, 16, 31, 32)
        for size in sizes:
            indices = list(reversed(range(size)))
            actual = infer(indices, f"cached-batch-{size}")
            assert actual == [singles[i] for i in indices]
        with ThreadPoolExecutor(max_workers=2) as executor:
            plans = ([0, 2], [1, 3, 5, 7])
            futures = [
                executor.submit(infer, indices, f"concurrent-{len(indices)}") for indices in plans
            ]
            for indices, future in zip(plans, futures):
                assert future.result() == [singles[i] for i in indices]
        # Repeated prompts still represent distinct batch members.
        assert infer([2, 2, 2, 2], "duplicate-prompts") == [singles[2]] * 4
        if count == 32:
            assert infer([2] * count, "duplicate-prompts-32") == [singles[2]] * count
    assert len({call["id"] for call in calls}) == len(calls)
    summary = dict(prompts=prompts, singles=singles, calls=calls, passed=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
