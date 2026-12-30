# SPDX-License-Identifier: Apache-2.0
r"""Run Qwen3.6-35B-A3B with a matching LEAGLE checkpoint on four local Ascend NPUs.

Install the paired vLLM/vLLM-Ascend branches and Mooncake built with
-DUSE_ASCEND_DIRECT=ON. Source CANN, expose the Mooncake libraries, and configure
the node's HCCL interface and VLLM_HOST_IP for local transfer. The HTTP servers
listen on loopback. Keep the Mooncake network on a trusted interface. The
proxy needs FastAPI, HTTPX, regex and Uvicorn. Exclude loopback from HTTP proxies.

From this directory, inspect the commands, then run each service in its own
terminal. Use identical checkpoint paths and limits on both engines.

    python launch_leagle_pd.py dry-run --model /models/Qwen3.6-35B-A3B --draft /models/leagle
    python launch_leagle_pd.py prefill --model /models/Qwen3.6-35B-A3B --draft /models/leagle
    python launch_leagle_pd.py decode  --model /models/Qwen3.6-35B-A3B --draft /models/leagle

Wait for both HTTP health endpoints, then start the proxy.

    curl -fsS http://127.0.0.1:8100/health && curl -fsS http://127.0.0.1:8200/health
    python launch_leagle_pd.py proxy

Send requests through the proxy. Check for a successful answer and increases
in the decoder's Mooncake byte count and draft counters across requests.

    curl -fsS http://127.0.0.1:9000/v1/chat/completions -H 'Content-Type: application/json' \
        -d '{"model":"leagle-pd","messages":[{"role":"user","content":"Count to 20."}],
             "temperature":0,"max_tokens":128}'
    curl -fsS http://127.0.0.1:8200/metrics | grep -E 'mooncake_bytes_transferred_sum|spec_decode_num_drafts_total'

Start in eager mode. To test graph replay, restart decode with --decode-graph.
For longer inputs, raise --max-model-len on both engines, allowing room for
generation (e.g. 131072 for a 64K prompt). Test a prompt longer than
--max-num-batched-tokens to cover chunked prefill. Check memory headroom
before increasing --max-num-seqs. Stop each process with Ctrl-C.
"""

import argparse
import json
import os
import shlex
import sys
from dataclasses import dataclass

from launch_single_node_pd import DEFAULT_PROXY_SCRIPT, EngineConfig

HOST = "127.0.0.1"
TP_SIZE = 2
DRAFT_STEPS = 7
PREFILL_PORT = 8100
DECODE_PORT = 8200
PROXY_PORT = 9000


@dataclass
class LeagleEngineConfig(EngineConfig):
    leagle_transfer_draft_kv: bool = True

    def build_kv_transfer_config(self) -> str:
        config = json.loads(super().build_kv_transfer_config())
        config.update(kv_buffer_device="npu", kv_port=int(self.kv_port), kv_load_failure_policy="fail")
        # The ordinary proxy sends prefill first, then decode pulls the pages.
        config["kv_connector_extra_config"].update(
            use_layerwise=False, leagle_transfer_draft_kv=self.leagle_transfer_draft_kv
        )
        return json.dumps(config)


def engine_command(args: argparse.Namespace, role: str) -> tuple[list[str], dict[str, str]]:
    prefill = role == "prefill"
    graph = args.decode_graph and not prefill
    config = LeagleEngineConfig(
        role=role,
        visible_devices=args.prefill_npus if prefill else args.decode_npus,
        host=HOST,
        port=PREFILL_PORT if prefill else DECODE_PORT,
        tp_size=TP_SIZE,
        kv_role="kv_producer" if prefill else "kv_consumer",
        kv_port="30000" if prefill else "30100",
        engine_id=f"leagle-{role}",
        model=args.model,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=args.max_num_seqs,
        trust_remote_code=False,
        enable_prefix_caching=False,
        leagle_transfer_draft_kv=not args.projected_prefix,
        compilation_config=json.dumps({"cudagraph_mode": "FULL_DECODE_ONLY"}) if graph else None,
    )
    spec = {
        "method": "leagle",
        "model": args.draft,
        "num_speculative_tokens": DRAFT_STEPS,
        "draft_sample_method": "greedy",
    }
    cmd = config.build_command() + [
        "--served-model-name",
        "leagle-pd",
        "--language-model-only",
        "--dtype",
        "bfloat16",
        "--data-parallel-size",
        "1",
        "--pipeline-parallel-size",
        "1",
        "--enable-chunked-prefill",
        "--no-async-scheduling",
        "--speculative-config",
        json.dumps(spec),
    ]
    if not graph:
        cmd.append("--enforce-eager")
    # Runner V2 is the only runner on this branch. TP=2 needs head-major KV pages.
    return cmd, {"ASCEND_RT_VISIBLE_DEVICES": config.visible_devices, "VLLM_KV_CACHE_LAYOUT": "HND"}


def proxy_command() -> list[str]:
    return [
        sys.executable,
        DEFAULT_PROXY_SCRIPT,
        "--host",
        HOST,
        "--port",
        str(PROXY_PORT),
        "--workers",
        "1",
        "--prefiller-hosts",
        HOST,
        "--prefiller-ports",
        str(PREFILL_PORT),
        "--decoder-hosts",
        HOST,
        "--decoder-ports",
        str(DECODE_PORT),
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("role", choices=("dry-run", "prefill", "decode", "proxy"))
    parser.add_argument("--model", help="Local BF16 target checkpoint")
    parser.add_argument("--draft", help="Local LEAGLE checkpoint trained with this target")
    parser.add_argument("--prefill-npus", default="0,1")
    parser.add_argument("--decode-npus", default="2,3")
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-num-batched-tokens", type=int, default=4096)
    parser.add_argument("--max-num-seqs", type=int, default=1)
    parser.add_argument("--decode-graph", action="store_true", help="Use FULL_DECODE_ONLY on the decoder")
    parser.add_argument(
        "--projected-prefix",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Transfer projected hidden states and rebuild draft KV on decode. Default transfers draft KV directly. "
        "Use the same mode for prefill and decode.",
    )
    args = parser.parse_args()
    if args.role == "proxy":
        return args
    if not args.model or not args.draft:
        parser.error("both --model and --draft are required")
    if (
        args.max_num_seqs < 1
        or not (DRAFT_STEPS + 1) * args.max_num_seqs <= args.max_num_batched_tokens <= args.max_model_len
    ):
        parser.error(
            "expected positive --max-num-seqs and 8 * --max-num-seqs <= --max-num-batched-tokens <= --max-model-len"
        )
    devices = args.prefill_npus.split(",") + args.decode_npus.split(",")
    if any(not chip.isascii() or not chip.isdecimal() for chip in devices):
        parser.error("NPU IDs must be comma-separated non-negative integers")
    if args.prefill_npus.count(",") != TP_SIZE - 1 or args.decode_npus.count(",") != TP_SIZE - 1:
        parser.error("each engine needs exactly two NPU IDs")
    if len(set(map(int, devices))) != len(devices):
        parser.error("prefill and decode require four distinct NPU IDs")
    return args


def main() -> None:
    args = parse_args()
    roles = ("prefill", "decode", "proxy") if args.role == "dry-run" else (args.role,)
    for role in roles:
        cmd, env = (proxy_command(), {}) if role == "proxy" else engine_command(args, role)
        if args.role == "dry-run":
            print(shlex.join([f"{k}={v}" for k, v in env.items()] + cmd))
        else:
            os.execvpe(cmd[0], cmd, os.environ.copy() | env)


if __name__ == "__main__":
    main()
