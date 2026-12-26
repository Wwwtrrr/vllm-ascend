# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run once per setting in fresh processes on the same card with the same prompt IDs."""

import argparse
import hashlib
import json
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--draft", required=True)
    parser.add_argument("--prompts", type=Path, required=True, help="JSON list or mapping of pretokenized prompts")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=6)
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--steps", type=int, choices=(7, 15), default=15, help="Draft tokens per round")
    parser.add_argument("--l2", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()

    from vllm import LLM, SamplingParams

    cases = [(1, 256), (4, 256), (4, 1280), (4, 2176), (8, 1152)]
    data = json.loads(args.prompts.read_text())
    if isinstance(data, dict):
        data = list(data.values())
    if args.repeat < 1 or args.tokens < 1:
        parser.error("repeat and tokens must be positive")
    pools = {(b, n): [ids[:n] for ids in data if len(ids) >= n] for b, n in cases}
    if any(len(ids) < b for (b, _), ids in pools.items()):
        parser.error("provide enough prompts for every batch and length")
    max_batch = max(batch for batch, _ in cases)
    decode_query_len = args.steps + 1
    llm = LLM(
        model=args.model,
        tensor_parallel_size=1,
        dtype="bfloat16",
        skip_tokenizer_init=True,
        max_num_seqs=max_batch,
        max_model_len=4096,
        max_num_batched_tokens=12288,
        enable_prefix_caching=False,
        gpu_memory_utilization=0.7,
        seed=42,
        additional_config={"enable_leagle_draft_l2_reuse": args.l2},
        compilation_config={
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [decode_query_len * batch for batch in range(1, max_batch + 1)],
        },
        speculative_config={
            "method": "leagle",
            "model": args.draft,
            "num_speculative_tokens": args.steps,
            "draft_sample_method": "greedy",
            "leagle_use_candidate_head": False,
            "leagle_lm_head_quantization": "w8a8",
        },
    )

    def run(batch, length, index, tokens):
        pool = pools[batch, length]
        prompts = [{"prompt_token_ids": pool[(index * batch + j) % len(pool)]} for j in range(batch)]
        sampling = SamplingParams(temperature=0, max_tokens=tokens, ignore_eos=True, detokenize=False)
        start = time.perf_counter()
        generated = llm.generate(prompts, sampling, use_tqdm=False)
        elapsed = time.perf_counter() - start
        llm.collective_rpc("check_health")
        outputs = [list(r.outputs[0].token_ids) for r in generated]
        if len(outputs) != batch or any(len(ids) != tokens for ids in outputs):
            raise RuntimeError("Unexpected output length")
        return {"seconds": elapsed, "hashes": [hashlib.sha256(str(ids).encode()).hexdigest() for ids in outputs]}

    for b, n in cases:
        run(b, n, -1, 16)
    results = []
    for b, n in cases:
        samples = [run(b, n, i, args.tokens) for i in range(args.repeat)]
        rate = args.repeat * args.tokens * b / sum(row["seconds"] for row in samples)
        print(f"batch={b} length={n} output tokens/s={rate:.2f}", flush=True)
        results.append({"batch": b, "length": n, "tokens_per_second": rate, "samples": samples})
        args.output.write_text(
            json.dumps(
                dict(l2_requested=args.l2, num_speculative_tokens=args.steps, tokens=args.tokens, results=results),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
