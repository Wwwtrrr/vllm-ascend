# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run once per setting in fresh processes on the same card with the same prompt IDs."""

import argparse
import hashlib
import json
import time
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--draft", required=True)
    parser.add_argument("--prompts", type=Path, required=True, help="JSON list or mapping of pretokenized prompts")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=6)
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--steps", type=int, default=15, help="Draft tokens per verification round")
    parser.add_argument("--head-dtype", choices=("bf16", "w8a8"), default="w8a8", help="Draft scoring precision")
    parser.add_argument(
        "--head",
        choices=("auto", "candidate", "dense"),
        default="auto",
        help="Use checkpoint settings, direct trained candidate scores, or the dense draft head",
    )
    parser.add_argument("--batch-size", type=int, help="Run one case instead of the suite (default single case BS=1)")
    parser.add_argument("--prompt-length", type=int, help="Prompt tokens per request for one case (default 256)")
    parser.add_argument("--async-scheduling", action=argparse.BooleanOptionalAction, help="Disable for fast dispatch")
    args = parser.parse_args()
    if min(args.repeat, args.tokens, args.steps) < 1:
        parser.error("repeat, tokens and steps must be positive")
    cases = [(1, 256), (4, 256), (4, 1280), (4, 2176), (8, 1152)]
    if args.batch_size is not None or args.prompt_length is not None:
        batch = args.batch_size if args.batch_size is not None else 1
        length = args.prompt_length if args.prompt_length is not None else 256
        if min(batch, length) < 1:
            parser.error("batch size and prompt length must be positive")
        cases = [(batch, length)]
    data = json.loads(args.prompts.read_text())
    if isinstance(data, dict):
        data = list(data.values())
    pools = {(b, n): [ids[:n] for ids in data if len(ids) >= n] for b, n in cases}
    for (batch, length), ids in pools.items():
        if len(ids) < batch:
            parser.error(f"need at least {batch} prompts with {length} or more tokens")
    return args, pools


def main():
    args, pools = parse_args()

    from vllm import LLM, SamplingParams

    from vllm_ascend import envs

    spec = {
        "method": "leagle",
        "model": args.draft,
        "num_speculative_tokens": args.steps,
        "draft_sample_method": "greedy",
    }
    if args.head_dtype == "w8a8":
        spec["leagle_lm_head_quantization"] = "w8a8"
    if args.head != "auto":
        spec["leagle_use_candidate_head"] = args.head == "candidate"
        spec["leagle_candidate_rerank"] = False

    # Each target verification includes an anchor token in addition to the draft.
    max_batch = max(b for b, _ in pools)
    capture_sizes = [(args.steps + 1) * b for b in range(1, max_batch + 1)]
    warmup_tokens = max(16, args.steps + 1)
    longest = max(n for _, n in pools) + max(args.tokens, warmup_tokens) + args.steps
    max_model_len = max(4096, longest)
    llm = LLM(
        model=args.model,
        tensor_parallel_size=1,
        dtype="bfloat16",
        language_model_only=True,
        skip_tokenizer_init=True,
        max_num_seqs=max_batch,
        max_model_len=max_model_len,
        max_num_batched_tokens=max(capture_sizes[-1], min(12288, max_batch * max_model_len)),
        enable_prefix_caching=False,
        async_scheduling=args.async_scheduling,
        gpu_memory_utilization=0.7,
        seed=42,
        compilation_config={
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": capture_sizes,
        },
        speculative_config=spec,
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

    for b, n in pools:
        run(b, n, -1, warmup_tokens)
    report = {
        "model": args.model,
        "draft": args.draft,
        "steps": args.steps,
        "tokens": args.tokens,
        "head": args.head,
        "head_dtype": args.head_dtype,
        "async_scheduling": llm.llm_engine.vllm_config.scheduler_config.async_scheduling,
        "capture_sizes": capture_sizes,
        "l2_requested": envs.VLLM_ASCEND_LEAGLE_L2,
        "l2_head_requested": envs.VLLM_ASCEND_LEAGLE_L2_HEAD,
        "fast_dispatch_requested": envs.VLLM_ASCEND_LEAGLE_FAST_DISPATCH,
        "flat_kv_requested": envs.VLLM_ASCEND_LEAGLE_FLAT_KV,
        "qk_rope_requested": envs.VLLM_ASCEND_LEAGLE_QK_ROPE,
        "results": [],
    }
    for b, n in pools:
        samples = [run(b, n, i, args.tokens) for i in range(args.repeat)]
        rate = args.repeat * args.tokens * b / sum(row["seconds"] for row in samples)
        print(f"batch={b} length={n} output tokens/s={rate:.2f}", flush=True)
        report["results"].append({"batch": b, "length": n, "tokens_per_second": rate, "samples": samples})
        args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
