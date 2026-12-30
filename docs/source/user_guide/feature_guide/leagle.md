# LEAGLE

Install the corresponding modified vLLM and vLLM Ascend checkouts together.
`method="leagle"` selects `AscendLEagleSpeculator`, which shares the upstream
LEAGLE checkpoint loader and token/state/loop recurrence and executes PyTorch
SDPA on the NPU. It does not reuse the EAGLE3 proposer.

```bash
ASCEND_RT_VISIBLE_DEVICES=0 \
vllm serve /path/to/Qwen3-4B \
  --no-enable-prefix-caching \
  --compilation-config '{"cudagraph_mode":"FULL"}' \
  --tensor-parallel-size 1 --max-num-seqs 1 --max-model-len 4096 \
  --speculative-config '{"method":"leagle","model":"/path/to/leagle/checkpoints/checkpoint_best","num_speculative_tokens":7,"draft_sample_method":"greedy"}'
```

The checkpoint must be trained with `--speculator-type leagle`. Its saved config
controls decoder layers, shared loops, auxiliary target features, attention and
vocabulary mapping. A matching verifier is required. No extra architecture flags
or checkpoint conversion are needed.

The shared drafter reads `loop_mode` from the checkpoint for eager execution
and native ACL graph capture. `full` repeats the stack, `attn` repeats attention
within each physical layer, and `ffn` repeats its FFN. Older checkpoints default
to `full`. Each attention call keeps its own draft KV history.

Omit `num_speculative_tokens` to use the saved proposal length, including 15-step
checkpoints. Set it explicitly to override that length. For a target running
with `FULL_DECODE_ONLY`, BS=1 and 15 draft tokens, a target verification batch
uses a capture bucket of 16 tokens.

Trained candidate-head checkpoints (`candidate_head=true`) are supported through
the shared LEAGLE model in eager and native FULL ACL graphs. Low-rank retrieval
selects Top-K rows of the original LM head, followed by exact candidate scoring
and greedy selection without full-vocabulary logits. The checkpoint's rank and
Top-K are preserved, including the two trained candidate projection weights.
Dense checkpoints continue using the original dense head. Missing or non-finite
candidate weights fail loading rather than falling back to random retrieval.

For dense A/B evaluation of a candidate checkpoint, set
`leagle_use_candidate_head=false` in `speculative_config`. To adjust retrieval
width, use `leagle_candidate_top_k` with the candidate path enabled. These
settings take effect before capture. Greedy proposal verification remains the
framework's one-hot rejection path. Candidate retrieval can miss the dense best
token; measure acceptance and TPOT on the real checkpoint. Hardware tests cover
candidate eager/FULL output parity and replay counters but must be run on NPU.

## INT8 full-vocabulary draft head

Set `leagle_lm_head_quantization="w8a8"` in `speculative_config` to create a
private online INT8 head from the loaded BF16 draft weights. It keeps all draft
vocabulary rows, uses per-row weight scales and per-token activation scales,
then calls native `npu_dynamic_quant` and `npu_quant_matmul` for BF16 logits.
The original target/draft weights are retained; no training or checkpoint
conversion is required. Native operator references:
[dynamic quant](https://github.com/Ascend/op-plugin/blob/master/docs/zh/custom_APIs/torch_npu/torch_npu-npu_dynamic_quant.md)
and [quantized matmul](https://github.com/Ascend/op-plugin/blob/master/docs/zh/custom_APIs/torch_npu/torch_npu-npu_quant_matmul.md).

This is an Ascend LEAGLE implementation of the private low-precision proposal
head idea, not a direct port of PR #59973's FP8/NVFP4 kernels. Initial support
requires BF16, hidden/vocabulary shard sizes divisible by 32 and the LEAGLE
greedy proposal restrictions. An enabled trained candidate head quantizes its
own up-projection. Disable candidate scoring to quantize the full LM head.
Default is disabled; use `None`/omit the option for the BF16 baseline.

Weights are quantized in bounded FP32 chunks during model loading, and NZ
packing follows the existing Ascend weight-format policy. Private buffers are
nonpersistent and add memory on top of the retained BF16 weights. They are
allocated before profiling/capture. Both eager and FULL use the same operators;
hot reload requires engine restart and recapture. No unsupported-kernel CPU
fallback or automatic acceptance-preserving promise is made.

To release unused BF16 source weights after successful quantization, add
`"leagle_release_quantized_source": True` to the Python speculative config
(use lowercase `true` in JSON). Default is false, preserving existing behavior.
Full-head W8A8 releases the dense draft head. Candidate W8A8 releases the BF16
up-projection; the dense original head stays for candidate reranking, and is
released only when reranking is disabled. The BF16 trained down-projection and
target weights remain unchanged.

For vocabulary 151936, hidden 2560 and trained rank 640, this frees about
742 MiB (full head), 185 MiB (candidate reranking), or 927 MiB (direct candidate
scoring), relative to retaining both representations. Release occurs before
profiling/capture, does not reduce quantization-time peak memory, and does not
guarantee avoiding OOM. Allocator-reserved storage may remain visible but is
reusable. Restart to switch modes; no hot reload or BF16 fallback afterwards.
The figures above are for TP=1; per-rank savings with TP follow the local shard
size, approximately divided by TP with vocabulary padding overhead.
Checkpoint files are not modified. Isolated benchmarks keep their BF16 baseline.

### Trained candidate-r640 with W8A8

```python
speculative_config = {
    "method": "leagle",
    "model": "/path/to/leagle-candidate-r640",
    "num_speculative_tokens": 7,
    "leagle_use_candidate_head": True,
    "leagle_candidate_rerank": False,
    "leagle_lm_head_quantization": "w8a8",
    "leagle_release_quantized_source": True,
}
```

Rank comes from the checkpoint's `candidate_head_rank`. The trained
down-projection stays BF16, while the trained rank-to-vocab
up-projection uses the same native dynamic INT8 quantization and matmul as the
other W8A8 paths. Direct scoring takes ArgMax of the resulting BF16 logits.
For TopK/exact rescoring, use `leagle_candidate_rerank=True` and optionally set
`leagle_candidate_top_k`. Omit TopK when rerank is false.

Source release defaults to false. When enabled, it removes the BF16 trained
up-projection after successful quantization; direct scoring also releases the
unused dense draft head. Exact rescoring keeps that dense head. For vocab
151936/rank 640, the up-projection source is about 185 MiB at TP=1; the dense
head is about 742 MiB at hidden size 2560. These are freed source bytes, not
total memory or peak-memory savings. With TP, each worker quantizes/releases
its own vocabulary shard. No checkpoint conversion or retraining is required.
Runtime scoring changes and weight reload require restart/recapture.

The existing BF16/rank alignment constraints apply. Native tests cover trained
candidate W8A8 with both rerank settings, source release, TP=1/2 eager/FULL, and
width-640 INT8 graph replay. Hardware tests still require actual NPUs; evaluate
real-checkpoint candidate recall, acceptance and TPOT before deployment.

Run the isolated benchmark before serving:

```bash
ASCEND_RT_VISIBLE_DEVICES=7 python benchmarks/leagle/benchmark_leagle_lm_head.py \
  --steps 7 --try-int8 --int8-format nz \
  --warmup 5 --repeats 20 --trials 5 --output lm_head_int8.json
```

The benchmark uses the same head implementation, with explicit NZ format;
`--int8-format nd` provides a layout comparison. It reports random-input top-1
agreement/error separately from eager/FULL timings, not model acceptance or
quality. Quantization can change draft token choices. Compare real-checkpoint
acceptance, output quality and TPOT against BF16. Native hardware tests are
provided, but cannot be replaced by CPU emulation tests.

This implementation requires Model Runner V2 and PP=DCP=PCP=1.
For Qwen3 targets, it supports eager execution and FULL target/draft ACL graphs. Use
`--enforce-eager` without the compilation option above for eager execution.
`FULL_DECODE_ONLY` captures target verification while leaving prefill eager.

For Qwen3.6-35B-A3B with a matching LEAGLE checkpoint, enable
`language_model_only=True` in `LLM` or pass `--language-model-only` when serving.
The hybrid target supports eager execution and `FULL_DECODE_ONLY` for LEAGLE.
For optional FA3 on the full-attention layers, see
[Hybrid Qwen3.6 targets](#hybrid-qwen36-targets).

It supports greedy draft proposals with the framework's
normal target verification. Prefix caching, target LoRA,
watermarking, quantized drafts, parallel drafting and adaptive verification are
not supported. It reserves a dense projected target-feature buffer sized by
`max_num_seqs * max_model_len * hidden_size`; it rebuilds draft KV each proposal
round. Target FULL reuses the existing ModelAclGraphManager, including its
auxiliary-state outputs and attention-parameter updates. Draft FULL uses a
separate native NPUGraph pool and capture stream with fixed buffers. It captures
feature projection plus the complete K-token shared-loop rollout in shape
buckets. Each replay reads the current device context length; stale rejected
features and padding are masked, and draft KV starts fresh. Runtime-resizing
RoPE variants are rejected for draft FULL. There is no paged FIA integration.

FULL adds padded batch workspaces, feature projection buffers and
graph memory. These inputs are allocated before memory profiling. Profiling
graphs are released and recaptured through the framework's graph-manager
lifecycle. Requests are drafted in batch/context buckets, each batch using one
K-token rollout replay. Verdict/position copies and request staging remain
outside graphs and still synchronize once per batch. No graph or speedup claim is established by
the CPU tests alone.

In the optimized FULL path, projection graphs write their outputs into
persistent feature/KV buffers. A separate native ACL cache-update graph scatters
all verified suffixes in a batch into request slots in one replay, including
partial prefills without draft proposals. Empty updates skip replay. CPU
validation packs source/destination indices once and rejects duplicate slots,
gaps and overflow before device writes. Capture and padding target private sink rows, protecting
live prefixes. The rollout graph gathers anchors by device slot indices;
slot/length metadata is staged together. Host request validation, grouping,
input copies and verdict synchronization remain outside graphs. Sixteen valid
requests now require one cache-update replay rather than sixteen. K/V storage
layout is unchanged, so generic IndexPut transpose costs are not eliminated.
Measure native NPU replay and TPOT before claiming a speedup. Sink storage grows
to `ceil(max_num_batched_tokens / max_model_len)` rows, and update buckets cover
the batch token capacity; account for that extra memory when sizing the engine.

The optimized executor enables these `speculative_config` options by default:
`leagle_reuse_context_kv`, `leagle_static_draft_kv`, `leagle_batch_drafts`,
`leagle_fused_projections` and `leagle_fused_rmsnorm`. The last option dispatches
to native NPU RMSNorm. Packed Q/K/V and gate/up projections retain the original
checkpoint names and require no retraining. Set all five options to `false` for
the reference path when measuring acceptance, TPOT and profiling differences.

New verified target features are projected into persistent per-request K/V by
the projection graph; subsequent rounds reuse that prefix. Rejections, rewinds
and request-slot reuse update the valid prefix rather than promoting synthetic
draft states. The rollout graph batches requests, copies context into reusable
attention workspaces once per round and updates short logical-layer draft KV
in place. Seven draft tokens still require seven autoregressive steps.

Persistent K/V, packed weights, batched workspaces and graph buckets consume
additional memory. Start with small request/length limits and check available
memory before increasing them. Cached K/V requires fixed runtime RoPE scaling.
These changes do not add paged FIA attention. Training chunked loss and DDP
remain training-repository settings, not vLLM/Ascend serving options.

## Experimental disaggregated prefill

Use the paired vLLM and Ascend branches and a Mooncake build with Ascend
Direct support. The single-node example uses four NPUs for Qwen3.6-35B-A3B.
Prefill uses devices 0 and 1 and decode uses 2 and 3. Both load the same BF16
target and LEAGLE checkpoint, with seven speculative tokens and one request
at a time. Configure CANN, HCCL and Mooncake as described by the launcher's
`--help`. Start with the default 8192-token limit.

For a single command that starts both engines and the proxy, runs the benchmark
and stops all three services, run the following from the Ascend repository.
The JSONL input should contain a `question`, `prompt` or `turns` field per row.

```bash
python benchmarks/leagle/benchmark_leagle_pd.py --pd --dry-run
python benchmarks/leagle/benchmark_leagle_pd.py --pd \
  --model /models/Qwen3.6-35B-A3B --draft /models/leagle \
  --dataset prompts.jsonl --num-prompts 5
```

The benchmark writes service logs, answers and metrics under `./pd_results`.
Pass `--decode-graph` to enable decode graphs or `--projected-prefix` to run
the previous transfer mode. For manual serving, start each service in its
own terminal and use the same checkpoint arguments on both engines.

```bash
cd examples/disaggregated_prefill_v1
python launch_leagle_pd.py dry-run --model /models/Qwen3.6-35B-A3B --draft /models/leagle
python launch_leagle_pd.py prefill --model /models/Qwen3.6-35B-A3B --draft /models/leagle
python launch_leagle_pd.py decode --model /models/Qwen3.6-35B-A3B --draft /models/leagle
python launch_leagle_pd.py proxy
```

Send requests to the proxy at `http://127.0.0.1:9000/v1/chat/completions`.
Check the decode workers for `LEAGLE PD restored the transferred draft prefix (direct KV)`
after the first real transfer. Verify that transferred bytes and draft counts
increase on the decoder. The launcher
includes a sample request and metric queries. After verifying eager execution,
add `--decode-graph` to the decode command for `FULL_DECODE_ONLY`. Initial
draft KV restoration runs outside the replayed graphs.

The default mode transfers the draft keys and values that prefill already
computed. Each decode rank pulls its own shard, including the rotated keys,
and copies the verified prefix into the local draft cache. The decode worker
still computes the final prompt token if the scheduler leaves it out of the
transfer. Both engines must use the same mode and matching draft weights.

For an A/B test, restart both engines with `--projected-prefix`. This sets
`leagle_transfer_draft_kv` to `false` in `kv_connector_extra_config` on both
sides. The decoder then rebuilds draft KV from projected features. Check the
log for `(projected features)`. Compare time to first token, transferred bytes,
output tokens per second and acceptance length on the same prompts.

The adapter requires MooncakeConnectorV2 pull, separate producer and consumer
roles, equal TP, DP=PP=PCP=DCP=1, synchronous scheduling, real KV transfers,
and `kv_load_failure_policy="fail"`. Keep `leagle_reuse_context_kv` enabled.
Leave prefix caching, KVPP, `leagle_target_input_full_graph` and
`leagle_target_device_fa3` disabled. The producer needs the draft checkpoint
in both modes.

For long prompts, increase `--max-model-len` on both engines to cover the prompt
and generated tokens. To test concurrency, set the same `--max-num-seqs`
on both services. The extra cache layer uses the KV cache budget. For BF16,
the draft KV payload per token per rank is `4 × local KV heads × head dimension`
bytes summed over physical draft layers. Repeated visits to a layer share
one copy. The projected mode uses `2 × hidden size` bytes per token per rank.
Allow for page padding and the local draft buffers in both modes.

## Target input preparation in the FULL graph

For a dense Qwen3 target using BF16/FP16 FIA on Model Runner V2, set
`additional_config={"leagle_target_input_full_graph": True}` on `LLM`.
Use `enforce_eager=False`, `async_scheduling=False`, and a compilation mode
with FULL target graphs. This switch is off by default and is independent of
the draft LM-head dtype, the candidate head, and the L2 option. Use
`block_size=128` with FIA so the metadata can use the captured block table directly.

The target graph gathers the dense block table and fills the KV slot mapping
before model forward, including when a replay contains padded requests. For
native text-only Qwen3, the same graph also prepares positions, device sequence
lengths, sampled/draft input IDs, and logits indices and mappings. Qwen3's
per-layer RoPE uses its own cache, so this path skips the runner's shared RoPE
buffer update. Prompt token loading and FIA's CPU sequence lengths, metadata
transfers, and replay parameter updates remain outside the graph. Batches
that use eager or PIECEWISE execution keep their ordinary preparation path.
For hybrid Qwen3.6, see the [decode-only path](#hybrid-qwen36-targets).
Adaptive verification, PP, CP, and KV transfer/offload remain unsupported.

The worker logs `LEAGLE target input preparation captured in the FIA FULL target graph.`
after capturing a supported target graph.

## Target device-length FA3

For A2/A3 Qwen3 targets using LEAGLE and a supported graph mode, set
`additional_config={"leagle_target_device_fa3": True}` on `LLM` or pass
`--additional-config '{"leagle_target_device_fa3":true}'` when serving. Use
matching BF16 or FP16 query and KV dtypes, 128-token KV blocks and a compatible
`flash-attn-npu` installation at version `0.5.1.post1` or later.

### Dense Qwen3 targets

FA3 consumes the verified sequence lengths on the device. The target graph uses
FA3 scheduling metadata, and native Qwen3 uses its per-layer RoPE cache.
With `max_num_seqs=1` and synchronous scheduling, also set
`leagle_target_input_full_graph=True` to capture verification inputs, KV slot
mappings, and the FA3 scheduler update in the same FULL target graph. FA3
requires a fixed active request count in this graph. Eager and PIECEWISE
batches prepare inputs and scheduling metadata as usual. The worker logs
`LEAGLE target input preparation and FA3 tiling captured in the FULL graph.`
after capturing a supported graph.

To compare target FA3 with and without the combined graph, keep
`leagle_target_device_fa3=True` and vary `leagle_target_input_full_graph`.
Compare target replay, output token agreement, accepted draft length, and TPOT
on the same prompts. Use `leagle_target_device_fa3=False` for a FIA run or
omit the key to use automatic backend selection.

### Hybrid Qwen3.6 targets

On Qwen3.6-35B-A3B (`Qwen3_5MoeForConditionalGeneration`), FA3 reads device
lengths for full attention. Gated DeltaNet (GDN) keeps its existing backend.
With synchronous scheduling and one batch in flight, the scheduler has already
subtracted rejected draft tokens. GDN reuses these host counts and the runner
skips the extra device-to-host snapshot and wait. Asynchronous scheduling
retains the snapshot and requires the target input graph to be off.

Set `leagle_target_input_full_graph=True` for synchronous text-only decode.
The target graph assembles sampled and draft token IDs, expands logits
indices, writes the three text M-RoPE axes and computes KV slots. With
`leagle_target_device_fa3=True` and `max_num_seqs=1`, it also updates FA3
scheduling metadata. Larger batches keep FA3 scheduling outside the graph
because the active request count varies. With FIA, the same input graph
works without the FA3 extension and FIA retains its per-layer updates.
The runner still prepares scalar positions, sequence lengths, block tables
and GDN state before replay. For hybrid Qwen with FA3, omit `block_size`
or set it to `128`. KV planning may combine several 128-token attention
blocks into a larger page for GDN alignment. Keep the launch setting at
128 even if the engine reports a larger page.

This example uses two devices, one request and 15 draft tokens. The verification
graph handles 16 tokens per request. For seven draft tokens, use `[8]` and
`num_speculative_tokens=7`. GDN supports uniform decode graphs. Prefill
runs eagerly.

```python
from vllm import LLM

llm = LLM(
    model="/path/to/Qwen3.6-35B-A3B",
    language_model_only=True,
    tensor_parallel_size=2,
    max_num_seqs=1,
    enable_prefix_caching=False,
    enforce_eager=False,
    async_scheduling=False,
    block_size=128,
    compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [16]},
    speculative_config={
        "method": "leagle",
        "model": "/path/to/matching-leagle-checkpoint",
        "num_speculative_tokens": 15,
    },
    additional_config={
        "leagle_target_device_fa3": True,
        "leagle_target_input_full_graph": True,
    },
)
```

For this example, look for `GDN uses corrected scheduler lengths` and
`LEAGLE hybrid target decode graph captured token assembly and KV slots. FA3 scheduler in graph=True.`
If FA3 is unavailable, set `leagle_target_device_fa3=False` to use FIA.
Compare identical prompts and seeds with the input graph off and on. Check
generated token IDs, acceptance length and TPOT before enabling optional
draft optimizations. For the draft, see [host dispatch](#experimental-host-dispatch-for-the-drafter)
and [contiguous KV updates](#experimental-contiguous-kv-updates).

## Experimental host dispatch for the drafter

With the matching LEAGLE vLLM changes, `VLLM_ASCEND_LEAGLE_FAST_DISPATCH=1`
opts into the host scheduling experiment. It defaults to off and requires V2,
synchronous scheduling, pinned memory support and the optimized FULL draft
executor. Set the flag before the worker starts. This option does not change
the target compilation mode.

Before capture the worker checks pinned copies in both directions and the
event API on its own device. A failed check leaves the original schedule
active. A batch with metadata on a different device, a different current
device, or a non-vector or non-integer input uses synchronous readback.
The scheduler and runtime checks run again when rebuilding a graph manager.

The current stream queues rejection counts, sample counts and target positions
for transfer to pinned host memory before submitting the projection. The host
waits on the copy event before validating the prefix. Each update packs only
the captured metadata bucket, with unused positions directed to private
padding rows. Consecutive output rows share one copy. Nonconsecutive rows
retain individual writes. Check token agreement and wall time for the actual
device and workload before deployment.

## Experimental contiguous KV updates

`VLLM_ASCEND_LEAGLE_FLAT_KV=1` enables a separate BF16 optimization for
the V2 draft graph. Set it before capture. It defaults to off and requires
context KV reuse, the matching vLLM worker and `torch_npu.npu_scatter_nd_update_`.

The draft cache keeps its existing physical order of request, local KV
head, position and head dimension. For each accepted position the worker
computes the corresponding rows of the source and destination, gathers those
rows, and updates the cache in place. Layers with the same local head count
share indices. When a rank has just one KV head, the destination row is
`slot * capacity + position` and the worker uses the source row directly.
This covers both sharded heads (e.g. a two-KV-head draft with TP=2) and
replicated heads. Buffers reserved for padding keep their distinct addresses.

The worker probes a reordered scatter into scratch memory for each distinct
head width. It checks the unchanged row as well. A missing operator or failed
check leaves the reference update in place for all layers. The same applies
to missing KV storage, incompatible strides or offsets and non-dense formats.
The largest padded bucket retains the reference update even if the valid
token count is smaller.
These checks are independent of the L2 and RoPE options.

This path has been measured on one A3
with Qwen3-4B and a BF16 rank-320 draft head. Recheck other configurations,
especially large prompt batches.

## Tensor-parallel LEAGLE

Target and draft use the same TP group. For two NPUs:

```python
llm = LLM(
    model="/path/to/Qwen3-4B",
    tensor_parallel_size=2,
    enable_prefix_caching=False,
    enforce_eager=False,
    compilation_config={
        "cudagraph_mode": "FULL",
    },
    speculative_config={
        "method": "leagle",
        "model": "/path/to/leagle/checkpoint",
        "draft_tensor_parallel_size": 2,
        "num_speculative_tokens": 7,
    },
)
```

Select both devices with `ASCEND_RT_VISIBLE_DEVICES=0,1` and enable Model Runner
V2 as in the examples above. Draft TP can be omitted to inherit target TP;
target TP=2 with draft TP=1 is rejected. Eager uses the same sharded model.

Full training checkpoints are sliced on loading; no sharded checkpoint export
or retraining is needed. Attention Q heads and MLP intermediate channels split
across ranks. KV heads split when possible, and replicate when TP exceeds the
KV head count. Embedding/LM head/candidate up-projections partition vocabulary
rows, padding each local shard to multiples of 32. Normalization, auxiliary
feature/recurrent projections, low-rank down-projections and token maps remain
replicated. Static/context/draft KV buffers use local KV heads; projected hidden
context buffers retain the full hidden dimension.

Attention/MLP row outputs use the framework TP reductions. Full/coarse logits
are gathered before selection; TopK candidate IDs are broadcast from rank zero,
and exact scores are reduced from the owning original-head shards. W8A8 quantizes each local full-head or
trained candidate up-projection shard; the opt-in source release flag continues to work. This does not gather BF16
weight matrices on each draft step.

PP/DCP/PCP must remain one, sequence parallel target features are rejected,
and target/draft TP must match. Attention head and MLP sizes must be compatible
with TP. FULL captures the sharded SDPA rollout and its collective operations.
HCCL capture and replay require validation on the installed CANN/torch_npu
stack. CPU TP=2/4 algebra and real two-process Gloo tests establish CPU
correctness, not native graph correctness or performance. Small-batch TP can
be slower due to communication; compare acceptance and TPOT before deployment.

The native serving tests below include TP=1 and TP=2 for dense, candidate,
W8A8 and trained candidate+W8A8 paths. TP=2 cases skip without two visible NPUs. Run with
`ASCEND_RT_VISIBLE_DEVICES=0,1` to validate both workers' shard dimensions,
proposal agreement and target/draft FULL replay counters.

Run output-parity and acceptance evaluations on an NPU with the actual trained
checkpoint before measuring serving performance. The CPU factory test is:

```bash
python -m pytest --confcutdir=tests/standalone -o addopts='' \
  tests/standalone/test_leagle_dispatch.py -q
```

Real NPU tests use a small local Qwen3 target/drafter (no model download):

```bash
pytest -s \
  tests/e2e/pull_request/one_card/aclgraph/test_leagle_full.py
```

They exercise native ACL replay with shrinking contexts, compare target-only,
LEAGLE eager, FULL and FULL_DECODE_ONLY outputs, and assert that both target FULL
and draft projection/rollout replay counters advance. Run a further acceptance
and latency evaluation with the actual trained checkpoint before deployment.

Inference-time decomposition has been removed. Delete the obsolete
`leagle_candidate_svd_rank` option from existing launch configurations.

## Experimental L2 reuse for LEAGLE draft graphs

This experiment lets repeated draft steps reuse more of the decoder weights.
The scoring head uses its native kernels unless the separate head option is enabled.
Both options default to off. Use an editable
checkout and source the CANN 9.2 environment before building the optional
projection kernel.

```bash
bash csrc/leagle_l2/build.sh
export VLLM_ASCEND_LEAGLE_L2=1
```

Start a fresh V2 worker with FULL decode graphs and the default fused
projections, context KV reuse and static draft KV. The decoder uses the
same single-token projections at every step. Use any positive proposal
length supported by your checkpoint and engine. The worker checks the
actual draft batch buckets from 1 to 8 before capture. Larger batches,
eager execution and missing kernel builds keep native projections.
Set the variable to 0 and restart to restore native decoder capture.

### Rank-local attention for Qwen3.6-35B-A3B and TP drafts

For a matching LEAGLE draft with a 2,048-wide decoder, or a draft split
across TP ranks, each rank can stream its own fused QKV and attention output
weights past L2. The worker retains native input and MLP projections.
Token scoring, KV head replication and the TP reductions after attention
and the MLP are unchanged. The attention option works independently of
the vocabulary head precision and reranking policy.

The worker reads the draft hidden width `H`, local query head count `Q`,
local KV head count `V` and head dimension `D` from the loaded draft.
The two bias-free BF16 weights must be contiguous ND matrices with
shapes `[(Q + 2*V)*D, H]` and `[H, Q*D]`. For example, TP=2 with
8 local query heads, one local KV head, D=256 and H=2,048 needs
`[2560, 2048]` and `[2048, 2048]`. The kernel needs multiples of 16 output
channels and 256 input channels. Each physical layer gets extra NZ copies
of both weights. During capture, only contiguous, 16-element-aligned BF16
activations in ND or NCHW format with one token per request use the kernel.

Before capture, each rank compares the streamed and native BF16 outputs on
three random inputs per batch bucket for each projection in every physical
layer. A mismatch keeps that bucket native on that rank. Check each worker
for `LEAGLE L2 local attention enabled on TP rank` and `batches=(...)`.
These checks cannot establish equivalence on every input or predict speed.
Compare generated tokens, acceptance length and throughput on the same
device and checkpoint with L2 off and on.

### Single-device Qwen3-4B placement

Both dense vocabulary
heads and direct trained candidate heads support BF16 and W8A8. For a
candidate head, set `leagle_candidate_rerank=False` and use the checkpoint's
trained rank, for example 320 or 640. For BF16 scoring, omit both
`leagle_lm_head_quantization` and `leagle_release_quantized_source`. Use
`leagle_lm_head_quantization="w8a8"` to quantize the vocabulary projection.
The worker checks the active weights against the draft vocabulary and hidden
width. W8A8 requires dimensions divisible by 32 and uses NZ layout. BF16
uses ND layout. Decoder L2 alone does not copy the dense vocabulary matrix.

The specialized placement policy supports one physical draft layer with the Qwen3-4B
projection shapes, including repeated visits to that layer. Its BF16 decoder
has hidden width 2,560, fused QKV width 6,144, an output projection from
4,096 to 2,560 and FFN width 9,728. The cache estimate counts shared weights once
and includes separate draft histories for repeated attention visits.
A numerical mismatch in a required projection keeps that bucket native.
Look for `LEAGLE L2 draft projections enabled` and `batches=(...)` at startup.
Reranking disables this specialized placement policy.

### Optional single-token Q/K rotation and low-rank head placement

With the matching vLLM LEAGLE attention hook, the Ascend C rotation kernel
processes normalized Q and K together. It reads per-request cosines and sines
from the current draft step, including slices of the full rollout. It rounds
each product to BF16 before adding. It leaves the attention mask, GQA head
order and KV cache writes to vLLM. Build and select it independently of L2.

```bash
bash csrc/leagle_rope/build.sh
export VLLM_ASCEND_LEAGLE_QK_ROPE=1
```

The worker checks the hardware and compares both rotated tensors with the
reference for each local head shape and draft batch bucket before graph
capture. It uses the configured step count for the cosine and sine row
strides. A failed check or a probe exceeding 16 MiB of BF16 inputs leaves
that bucket on the native path. Unsupported device architectures, absent
libraries and unsupported layouts keep the PyTorch operations. This experimental
path requires single-token, contiguous BF16 Q/K, a multiple of 32 elements per
head in the range 32 to 256, and aligned BF16 cosine/sine rows. It uses the
local head counts and the device's reported vector core count.

For the single-device A3 profile with a trained rank-320 candidate head, 151,936
vocabulary entries and no reranking, an additional setting lets L2 placement
account for how the vocabulary weight is read. Build the L2 library as above.

```bash
export VLLM_ASCEND_LEAGLE_L2=1
export VLLM_ASCEND_LEAGLE_L2_HEAD=1
```

For BF16, the worker creates an extra 92.73 MiB NZ copy of the up-projection.
Both native packed and streaming outputs must match the original before use.
Single requests and buckets too large to free enough L2 space by streaming
one MLP weight stream the vocabulary projection instead. Other buckets use
native packed multiplication. For W8A8, the vocabulary multiplication remains
native. The small-batch CANN 9.2 policy budgets space for the scales and the
down-projection, treating the INT8 vocabulary weight as streaming. This cache
estimate does not guarantee residency. Unsupported heads retain their previous
placement. Accuracy and speed measurements cover A3 only.

### Native BF16 scoring on other shapes

With `VLLM_ASCEND_LEAGLE_L2_HEAD=1`, a direct BF16 candidate head can use
the native CANN prepacked linear path independently of the specialized L2
decoder. This path also works with `VLLM_ASCEND_LEAGLE_L2=0`. It does not
invoke the custom streaming kernel. The worker keeps the original weights
and may allocate one extra copy of the local up-projection. Include TP
padding when budgeting that copy.

The worker reads the actual rank, hidden width, local vocabulary size and
capture buckets. It checks consistency of the two matrices. The local
vocabulary and rank must be divisible by 16. For each eligible batch, one
eager probe and three graph replays on new inputs must agree exactly.
At least five of six interleaved NPU event comparisons must favor the
packed graph, with a reduction of at least 15% in median replay time. These
checks add startup cost. Timing is only a screening test for this linear
operation. Model throughput can differ under cache pressure.

The original weight stays active on uncertain, slower or numerically
different batches. A sampled comparison cannot establish universal bitwise
identity. Recheck representative generated tokens and acceptance on the
actual checkpoint, especially after changing the runtime or TP degree.
Changing the checkpoint or device requires rebuilding the graph manager.
Restart and recapture after changing either option.

### Device-specific L2 profiles

The measured A3 profile uses 20 Cube cores and a 192 MiB L2 budget.
When the runtime exposes an architecture, it must match the dav-2201
binary. A conflicting architecture takes precedence over the device name.
Other compatible profiles require a reported Cube core count and L2 size.
On older runtimes without architecture metadata, only the existing
910B and measured A3 profiles are considered.

The following cache budget and MLP placement apply only to the specialized
single-device Qwen3-4B policy. Its conservative path keeps
native weights for projections that do not stream. It enables the
attention projections after exact BF16 checks against the native projections in
each selected batch bucket. It includes each MLP projection in the cache policy
only if its reordered kernel also passes those checks. The startup log reports
the selected device and L2 budget. Measure replay accuracy and throughput on the
installed runtime before relying on the optimization.

The attention projection weights stream past L2. Before capturing each bucket,
the worker estimates the space needed by the input projection, MLP, output
scales and compact KV. It reserves 8 MiB for competing traffic. Under pressure
it can also stream the down projection or the larger gate/up matrix. The estimate
cannot guarantee a hit rate. Near the
capacity boundary the extra gather can cost more than it saves.

The A3 path keeps the original weights and about 360 MiB of extra packed
decoder weights. The A2 path skips an MLP weight copy when streaming it
could not free enough L2 even before accounting for KV. Both paths can allocate
activation indices, graph storage and temporary packing buffers. To preserve
BF16 results the MLP paths reorder
both operands to follow the native K reduction order. The worker checks
sample projections against the installed CANN kernels during setup. Treat
the profile as specific to the tested layout and runtime. Check accuracy,
acceptance and latency on your checkpoint before deployment.

### Compare on the same device

Use a JSON list or mapping of token ID arrays from a held-out prompt set.
For the default suite, include at least four sequences of length 2,176 and eight of length 1,152.
Run the commands from the plugin repository. Compare the throughput and
per-request output hashes between the two JSON files. The benchmark times
offline generation, including prefill and target verification, after warmup.

```bash
for mode in 0 1; do
  VLLM_ASCEND_LEAGLE_L2=$mode \
    python benchmarks/leagle/benchmark_leagle_l2.py \
      --model /path/to/Qwen3-4B --draft /path/to/LEAGLE \
      --prompts /path/to/prompts.json --output "leagle-l2-$mode.json"
done
```

The default suite requests 15 draft steps and W8A8. To compare a trained
BF16 candidate head with seven draft steps and one request, append these
arguments to each run. This case needs one token ID array of length at
least 256. The benchmark uses FULL_DECODE_ONLY and derives target capture
sizes from the step count and batch size.

```bash
--steps 7 --head candidate --head-dtype bf16 --batch-size 1 --prompt-length 256 --no-async-scheduling
```

Use `--head dense` for the dense vocabulary head or `--head auto` to follow
the checkpoint. The report records requested options. Check the worker
logs to see which batches actually passed validation.
