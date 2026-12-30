# SPDX-License-Identifier: Apache-2.0
"""Measure LEAGLE disaggregated prefill on four local Ascend NPUs.

Run from the vllm-ascend checkout after installing the paired branches and
configuring Mooncake as in examples/disaggregated_prefill_v1/launch_leagle_pd.py.

    python benchmarks/leagle/benchmark_leagle_pd.py --pd --dry-run
    python benchmarks/leagle/benchmark_leagle_pd.py --pd --dataset prompts.jsonl --num-prompts 5

JSONL rows may use turns[0], prompt or question. Use --projected-prefix for
the baseline and --decode-graph to run FULL_DECODE_ONLY on the decoder.
Logs, responses and metrics are saved in a separate directory for each run.
"""

import argparse
import asyncio
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import time
from contextlib import asynccontextmanager, suppress
from itertools import islice
from pathlib import Path

PD_LAUNCHER = Path(__file__).resolve().parents[2] / "examples/disaggregated_prefill_v1/launch_leagle_pd.py"
PD_TARGET = "/home/data/Qwen3.6-35B-A3B/Qwen3.6-35B-A3B"
PD_DRAFT = "/home/data/leagle-qwen3.6-35b-long"
PD_STEPS = 7  # Matches launch_leagle_pd.py.
PD_PORTS = {"prefill": 8100, "decode": 8200, "proxy": 9000}


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    rank = (len(ordered) - 1) * (p / 100.0)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def ms_distribution(values_s: list[float]) -> dict | None:
    if not values_s:
        return None
    return {
        "mean_ms": sum(values_s) / len(values_s) * 1000.0,
        "min_ms": min(values_s) * 1000.0,
        "p50_ms": percentile(values_s, 50) * 1000.0,
        "p90_ms": percentile(values_s, 90) * 1000.0,
        "p99_ms": percentile(values_s, 99) * 1000.0,
        "max_ms": max(values_s) * 1000.0,
        "n": len(values_s),
    }


def print_table(title: str, headers: list[str], rows: list[list[str]]) -> None:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt_row(cells: list[str]) -> str:
        parts = []
        for i, cell in enumerate(cells):
            parts.append(cell.ljust(widths[i]) if i == 0 else cell.rjust(widths[i]))
        return "  ".join(parts)

    print()
    print(title)
    print(fmt_row(headers))
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print(fmt_row(row))


def _fmt_ms(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.2f}"


def _latency_row(name: str, stats: dict | None, mean_ms: float | None = None) -> list[str]:
    if stats is not None:
        return [
            name,
            _fmt_ms(stats["mean_ms"]),
            _fmt_ms(stats["min_ms"]),
            _fmt_ms(stats["p50_ms"]),
            _fmt_ms(stats["p90_ms"]),
            _fmt_ms(stats["p99_ms"]),
            _fmt_ms(stats["max_ms"]),
            str(stats["n"]),
        ]
    return [name, _fmt_ms(mean_ms), "-", "-", "-", "-", "-", "-"]


def _record_values(records: list[dict], key: str) -> list[float]:
    return [row[key] for row in records if row.get(key) is not None]


def compute_throughput_metrics(records: list[dict], wall_time: float) -> dict:
    n = len(records)
    input_tokens = sum(row["num_input_tokens"] for row in records)
    output_tokens = sum(row["num_output_tokens"] for row in records)
    elapsed = max(wall_time, 1e-9)
    return {
        "wall_time_s": wall_time,
        "n": n,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "requests_per_second": n / elapsed,
        "input_throughput": input_tokens / elapsed,
        "output_throughput": output_tokens / elapsed,
        "total_token_throughput": (input_tokens + output_tokens) / elapsed,
    }


def compute_latency_metrics(records: list[dict], engine: dict) -> dict:
    return {
        "tpot": ms_distribution(_record_values(records, "tpot_s")),
        "ttft": ms_distribution(_record_values(records, "ttft_s")),
        "prefill": ms_distribution(_record_values(records, "prefill_s")),
        "tpot_hist_mean_ms": engine["tpot_hist_mean_ms"],
        "tpot_hist_n": engine["tpot_hist_n"],
        "ttft_hist_mean_ms": engine["ttft_hist_mean_ms"],
        "ttft_hist_n": engine["ttft_hist_n"],
        "prefill_hist_mean_ms": engine["prefill_hist_mean_ms"],
        "prefill_hist_n": engine["prefill_hist_n"],
        "itl_mean_ms": engine["itl_mean_ms"],
        "itl_n": engine["itl_n"],
        "decode_mean_s": engine["decode_mean_s"],
        "decode_n": engine["decode_n"],
    }


def compute_spec_decode_metrics(engine: dict) -> dict:
    drafts = engine["num_drafts"]
    tokens = engine["num_draft_tokens"]
    accepted = engine["num_accepted_tokens"]
    return {
        "num_speculative_tokens": PD_STEPS,
        "num_drafts": drafts,
        "num_draft_tokens": tokens,
        "num_accepted_tokens": accepted,
        "num_verified_tokens": engine["num_verified_tokens"],
        "acceptance_length": 1 + accepted / drafts if drafts else None,
        "draft_token_acceptance_rate": accepted / tokens if tokens else None,
        "draft_counts": engine["draft_counts"],
        "acceptance_counts": engine["acceptance_counts"],
        "acceptance_by_pos": [
            round(hits / attempts, 2) if attempts else None
            for hits, attempts in zip(engine["acceptance_counts"], engine["draft_counts"], strict=True)
        ],
    }


def print_throughput_metrics(tp: dict) -> None:
    print_table(
        "THROUGHPUT",
        ["Metric", "Value"],
        [
            ["Wall time", f"{tp['wall_time_s']:.2f} s"],
            ["Requests/s", f"{tp['requests_per_second']:.2f}"],
            ["Input tokens", str(tp["input_tokens"])],
            ["Output tokens", str(tp["output_tokens"])],
            ["Input throughput", f"{tp['input_throughput']:.2f} tok/s"],
            ["Output throughput", f"{tp['output_throughput']:.2f} tok/s"],
            ["Total token throughput", f"{tp['total_token_throughput']:.2f} tok/s"],
        ],
    )


def print_latency_metrics(lat: dict) -> None:
    decode_mean_ms = lat["decode_mean_s"] * 1000.0 if lat["decode_mean_s"] is not None else None
    print_table(
        "LATENCY (ms)",
        ["Metric", "mean", "min", "p50", "p90", "p99", "max", "n"],
        [
            _latency_row("TPOT", lat["tpot"]),
            _latency_row("ITL", None, lat["itl_mean_ms"]),
            _latency_row("TTFT", lat["ttft"]),
            _latency_row("Prefill", lat["prefill"], lat.get("prefill_hist_mean_ms")),
            _latency_row("Decode", None, decode_mean_ms),
        ],
    )


def print_spec_decode_metrics(spec: dict | None) -> None:
    if spec is None:
        return

    def fmt(value):
        return "-" if value is None else f"{value:.2f}"

    print_table(
        "SPECULATIVE DECODING",
        ["Metric", "Value"],
        [
            ["num_speculative_tokens", str(spec["num_speculative_tokens"])],
            ["Drafts", str(spec["num_drafts"])],
            ["Draft tokens", str(spec["num_draft_tokens"])],
            ["Accepted tokens", str(spec["num_accepted_tokens"])],
            ["Acceptance length", fmt(spec["acceptance_length"])],
            ["Average acceptance rate", fmt(spec["draft_token_acceptance_rate"])],
        ],
    )
    print_table(
        "ACCEPTANCE BY POSITION",
        ["Pos", "Rate"],
        [[str(i), fmt(rate)] for i, rate in enumerate(spec["acceptance_by_pos"])],
    )
    print("[" + ", ".join(fmt(rate) for rate in spec["acceptance_by_pos"]) + "]")


def read_jsonl(path: str):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_prompts(dataset, count):
    prompts = []
    for index, row in enumerate(islice(read_jsonl(dataset), count)):
        text = row.get("turns") or row.get("prompt") or row.get("question")
        if isinstance(text, list):
            text = text[0] if text else None
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Row {index} needs a non-empty turns[0], prompt or question")
        prompts.append(text)
    if len(prompts) != count:
        raise ValueError(f"Requested {count} prompts but found {len(prompts)}")
    return prompts


def pd_commands(args):
    """Use the paired repository's CLI for validation and all three processes."""
    if not PD_LAUNCHER.is_file():
        raise FileNotFoundError(f"Missing PD launcher at {PD_LAUNCHER}")
    base = [sys.executable, str(PD_LAUNCHER)]
    options = [
        "--model",
        args.model,
        "--draft",
        args.draft,
        "--prefill-npus",
        args.prefill_npus,
        "--decode-npus",
        args.decode_npus,
        "--max-model-len",
        str(args.max_model_len),
        "--max-num-batched-tokens",
        str(args.max_num_batched_tokens),
        "--max-num-seqs",
        str(args.max_num_seqs),
    ]
    if args.decode_graph:
        options.append("--decode-graph")
    # Always specify the mode so an older launcher cannot silently run the other path.
    options.append("--projected-prefix" if args.projected_prefix else "--no-projected-prefix")
    preview = subprocess.run(base + ["dry-run"] + options, check=False)
    if preview.returncode:
        raise SystemExit(preview.returncode)
    return {
        "prefill": base + ["prefill"] + options,
        "decode": base + ["decode"] + options,
        "proxy": base + ["proxy"],
    }


def pd_url(role):
    return f"http://127.0.0.1:{PD_PORTS[role]}"


def pd_env():
    env = os.environ.copy()
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    env["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    # Prefer the console entry point installed alongside this interpreter.
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    # Each server creates a separate metrics directory even under a shared shell.
    for key in ("PROMETHEUS_MULTIPROC_DIR", "prometheus_multiproc_dir", "ASCEND_RT_VISIBLE_DEVICES"):
        env.pop(key, None)
    # The proxy sends OPENAI_API_KEY to both local engines. Never forward a user's real key.
    env["VLLM_API_KEY"] = env["OPENAI_API_KEY"] = secrets.token_urlsafe(32)
    for name in ("NO_PROXY", "no_proxy"):
        env[name] = "127.0.0.1,localhost," + env.get(name, "")
    env["PYTHONUNBUFFERED"] = "1"
    return env


def check_pd_processes(processes, log_dir):
    for role, process in processes.items():
        if process.poll() is not None:
            raise RuntimeError(f"{role} exited with {process.returncode}. See {log_dir / (role + '.log')}")


def stop_pd_processes(processes):
    # Each child starts a new session. Workers may outlive their group leader.
    children = list(reversed(processes.values()))
    for process in children:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
    deadline = time.monotonic() + 20
    for process in children:
        with suppress(subprocess.TimeoutExpired):
            process.wait(timeout=max(0, deadline - time.monotonic()))
    for process in children:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def start_pd_process(command, env, path):
    with path.open("wb") as log:
        return subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


@asynccontextmanager
async def pd_services(client, commands, log_dir, startup_timeout):
    import httpx

    if os.name != "posix":
        raise RuntimeError("Run PD on the Linux Ascend server. Use --pd --dry-run for local inspection.")
    for role, port in PD_PORTS.items():
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("127.0.0.1", port))
            except OSError as exc:
                raise RuntimeError(f"Cannot start {role} on port {port}: {exc}") from exc

    processes = {}
    env = pd_env()
    log_dir.mkdir(parents=True, exist_ok=False)
    print(f"PD service logs: {log_dir}", flush=True)
    try:
        for roles in (("prefill", "decode"), ("proxy",)):
            for role in roles:
                processes[role] = start_pd_process(commands[role], env, log_dir / f"{role}.log")
            pending = set(roles)
            deadline = time.monotonic() + startup_timeout
            while pending:
                check_pd_processes(processes, log_dir)
                for role in list(pending):
                    health = "/healthcheck" if role == "proxy" else "/health"
                    try:
                        response = await client.get(pd_url(role) + health, timeout=3)
                    except httpx.TransportError:
                        continue
                    if response.status_code == 200:
                        if role == "proxy":
                            state = response.json()
                            if not state.get("prefill_instances") or not state.get("decode_instances"):
                                continue
                        pending.remove(role)
                        print(f"{role} ready", flush=True)
                if pending:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"PD startup timed out waiting for {sorted(pending)}. See {log_dir}")
                    await asyncio.sleep(2)
        check_pd_processes(processes, log_dir)
        yield
        check_pd_processes(processes, log_dir)
    finally:
        stop_pd_processes(processes)


def pd_metric_values(text):
    from prometheus_client.parser import text_string_to_metric_families

    values = {}
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            labels = sample.labels
            if labels.get("model_name") != "leagle-pd" or labels.get("engine") != "0":
                continue
            name = sample.name.removeprefix("vllm:")
            if name == "prompt_tokens_by_source_total":
                if labels["source"] == "external_kv_transfer":
                    values["external_kv_tokens"] = sample.value
            elif name.startswith("spec_decode_num_") and name.endswith("_total"):
                key = name.removeprefix("spec_decode_").removesuffix("_total")
                if "position" in labels:
                    key += "_" + labels["position"]
                values[key] = sample.value
            elif name.endswith(("_seconds_sum", "_seconds_count", "mooncake_bytes_transferred_sum")):
                values[name] = sample.value
    return values


async def pd_snapshot(client, expected):
    # Wait for both engines to publish the finished requests before taking deltas.
    metrics = {}
    for role, phase in (("prefill", "prefill"), ("decode", "decode")):
        deadline = time.monotonic() + 15
        while True:
            response = await client.get(pd_url(role) + "/metrics", timeout=10)
            response.raise_for_status()
            values = pd_metric_values(response.text)
            count = values.get(f"request_{phase}_time_seconds_count", -1)
            if count == expected:
                break
            if count > expected or time.monotonic() >= deadline:
                if count < 0:
                    raise RuntimeError(f"{role} /metrics missing request_{phase}_time_seconds_count for leagle-pd")
                raise RuntimeError(f"{role} /metrics recorded {count} requests, expected {expected}")
            await asyncio.sleep(0.2)
        metrics[role] = values
    return metrics


def pd_engine_delta(before, after, decode_log, offset):
    def delta(role, key):
        if key not in after[role]:
            raise RuntimeError(f"{role} /metrics missing {key}. Check the installed vLLM version.")
        value = after[role][key] - before[role].get(key, 0)
        if value < 0:
            raise RuntimeError(f"{role} counter reset during benchmark: {key}")
        return value

    engine = {
        k: int(delta("decode", k))
        for k in ("num_drafts", "num_draft_tokens", "num_accepted_tokens", "num_verified_tokens")
    }
    for key, name in (("acceptance_counts", "accepted"), ("draft_counts", "draft")):
        engine[key] = [int(delta("decode", f"num_{name}_tokens_per_pos_{i}")) for i in range(PD_STEPS)]
    for phase, name, scale in (
        ("prefill_hist", "request_prefill_time", 1000),
        ("tpot_hist", "request_time_per_output_token", 1000),
        ("ttft_hist", "time_to_first_token", 1000),
        ("itl", "inter_token_latency", 1000),
        ("decode", "request_decode_time", 1),
    ):
        role = "prefill" if phase == "prefill_hist" else "decode"
        count = int(delta(role, name + "_seconds_count"))
        total = delta(role, name + "_seconds_sum")
        unit = "s" if scale == 1 else "ms"
        engine[f"{phase}_n"] = count
        engine[f"{phase}_mean_{unit}"] = total * scale / count if count else None

    transfer = {"external_kv_tokens": int(delta("decode", "external_kv_tokens"))}
    byte_key = "mooncake_bytes_transferred_sum"
    reported = int(delta("decode", byte_key)) if byte_key in after["decode"] else 0
    # Mooncake pull workers can log successful reads without updating their histogram.
    if reported:
        transfer.update(bytes_transferred=reported, bytes_source="decode_metrics")
    else:
        with decode_log.open("rb") as log:
            log.seek(offset)
            sizes = []
            for line in log:
                if b"KV cache transfer for requests " in line:
                    size, separator, _ = line.partition(b" ranges, ")[2].partition(b" bytes)")
                    if separator and size.isdigit():
                        sizes.append(int(size))
        transfer.update(bytes_transferred=sum(sizes) if sizes else None, bytes_source="decode_log" if sizes else None)
    return engine, transfer


async def pd_generate(client, question, max_tokens):
    payload = {
        "model": "leagle-pd",
        "messages": [{"role": "user", "content": question}],
        "chat_template_kwargs": {"enable_thinking": False},
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
    }
    first = last = finish = final_usage = None
    tokens = 0
    pieces = []
    start = time.perf_counter()
    async with client.stream("POST", pd_url("proxy") + "/v1/chat/completions", json=payload) as response:
        if response.status_code != 200:
            body = (await response.aread()).decode(errors="replace")
            raise RuntimeError(f"PD HTTP {response.status_code}: {body[:500]}")
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError(f"PD stream error: {event['error']}")
            usage = event.get("usage")
            if not event.get("choices"):
                if usage:
                    final_usage = usage
                continue
            choice = event["choices"][0]
            if choice.get("stop_reason") == "recomputed" or choice.get("finish_reason") == "error":
                raise RuntimeError("PD request failed or restarted during generation. Check the service logs.")
            pieces.append(choice["delta"].get("content") or "")
            finish = choice.get("finish_reason") or finish
            # One speculative step may deliver several tokens. Ignore the role-only frame.
            if usage and usage["completion_tokens"] > tokens:
                last = time.perf_counter()
                if first is None:
                    first = last
                tokens = usage["completion_tokens"]
        else:
            raise RuntimeError("PD stream ended before [DONE]")
    if not finish or not final_usage or first is None or final_usage["completion_tokens"] != tokens:
        raise RuntimeError("Incomplete PD stream. Expected finish_reason and continuous/final token usage.")
    return {
        "text": "".join(pieces),
        "finish_reason": finish,
        "num_input_tokens": final_usage["prompt_tokens"],
        "num_output_tokens": tokens,
        "ttft_s": first - start,
        "tpot_s": (last - first) / (tokens - 1) if tokens > 1 and last > first else None,
        "prefill_s": None,
        "meta_info": {"usage": final_usage},
    }


async def pd_benchmark(client, args, questions, decode_log):
    semaphore = asyncio.Semaphore(args.max_num_seqs)

    async def request(question):
        async with semaphore:
            return await pd_generate(client, question, args.max_tokens)

    warmup = min(args.warmup, len(questions))
    print(f"START PD WARMUP  n={warmup}", flush=True)
    await asyncio.gather(*(request(q) for q in questions[:warmup]))
    before = await pd_snapshot(client, warmup)
    offset = decode_log.stat().st_size
    print(f"START PD GENERATION  n={len(questions)} concurrency={args.max_num_seqs}", flush=True)
    t0 = time.perf_counter()
    records = await asyncio.gather(*(request(q) for q in questions))
    wall_time = time.perf_counter() - t0
    after = await pd_snapshot(client, warmup + len(questions))
    engine, transfer = pd_engine_delta(before, after, decode_log, offset)
    return records, wall_time, engine, transfer


async def run_pd(args, commands):
    import httpx

    questions = read_prompts(args.dataset, args.num_prompts)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    log_dir = Path(args.results_dir) / f"pd_{stamp}"
    limits = httpx.Limits(max_connections=max(4, args.max_num_seqs))
    async with (
        httpx.AsyncClient(timeout=1800, trust_env=False, limits=limits) as client,
        pd_services(client, commands, log_dir, args.startup_timeout),
    ):
        records, wall_time, engine, transfer = await pd_benchmark(client, args, questions, log_dir / "decode.log")

    tp = compute_throughput_metrics(records, wall_time)
    tp["kv_transfer"] = transfer
    lat = compute_latency_metrics(records, engine)
    spec = compute_spec_decode_metrics(engine)
    run_config = {
        "mode": "leagle_pd",
        "leagle_transfer_draft_kv": not args.projected_prefix,
        "options": vars(args),
        "tp_per_engine": 2,
        "num_speculative_tokens": PD_STEPS,
        "temperature": 0,
        "enable_thinking": False,
        "score_accuracy": False,
        "log_dir": str(log_dir),
        "latency_sources": {
            "ttft": "client to first generated token via proxy",
            "tpot": "client first to last token time divided by output_tokens - 1",
            "prefill_hist": "prefill server",
            "other_histograms": "decode server",
        },
    }

    answer_file = log_dir / f"answer_{stamp}.jsonl"
    metrics_file = log_dir / f"metrics_{stamp}.json"
    with answer_file.open("w", encoding="utf-8") as stream:
        for i, row in enumerate(records):
            row.update(idx=i, question=questions[i], model=args.model, draft_model=args.draft)
            row["prefill_time_s"] = row.pop("prefill_s")
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    metrics = {
        "run_config": run_config,
        "accuracy": None,
        "throughput": tp,
        "latency": lat,
        "speculative_decoding": spec,
    }
    metrics_file.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print_throughput_metrics(tp)
    print_latency_metrics(lat)
    print_spec_decode_metrics(spec)
    print("KV transfer:", transfer)
    if not transfer["external_kv_tokens"] and not transfer["bytes_transferred"]:
        print("WARNING: No external KV transfer observed. Check decode.log before using these results.")
    if not engine["num_drafts"]:
        print("WARNING: No speculative drafts recorded.")
    print(f"Wrote: {answer_file}")
    print(f"Wrote: {metrics_file}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pd", action="store_true", help="Accepted for compatibility. This benchmark always runs PD.")
    parser.add_argument("--dry-run", action="store_true", help="Print launch commands without loading models")
    parser.add_argument("--model", default=PD_TARGET)
    parser.add_argument("--draft", default=PD_DRAFT)
    parser.add_argument("--prefill-npus", default="0,1")
    parser.add_argument("--decode-npus", default="2,3")
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-num-batched-tokens", type=int, default=1024)
    parser.add_argument("--max-num-seqs", type=int, default=1)
    parser.add_argument("--decode-graph", action="store_true", default=False)
    parser.add_argument(
        "--projected-prefix",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Rebuild draft KV on decode from projected features. Default transfers draft KV directly.",
    )
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--num-prompts", type=int, default=100)
    parser.add_argument("--results-dir", default="./pd_results")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--startup-timeout", type=int, default=1800)
    args = parser.parse_args()

    if not args.dataset and not args.dry_run:
        parser.error("--dataset is required unless --dry-run is set")
    if args.num_prompts < 1 or args.warmup < 0 or args.startup_timeout < 1:
        parser.error("Use positive prompt count and startup timeout, and nonnegative warmup.")
    if not 0 < args.max_tokens < args.max_model_len:
        parser.error("Leave room for the prompt: 0 < --max-tokens < --max-model-len.")
    commands = pd_commands(args)
    if args.dry_run:
        return
    previous_handler = signal.signal(signal.SIGTERM, handle_termination)
    try:
        asyncio.run(run_pd(args, commands))
    finally:
        signal.signal(signal.SIGTERM, previous_handler)


def handle_termination(signum, frame):
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    main()
