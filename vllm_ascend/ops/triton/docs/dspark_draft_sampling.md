# DSpark proposal log probabilities

The v2 Ascend DSpark speculator computes the DeepInfer proposal distribution
after the Markov head when DeepInfer sampling is enabled. It uses the shared
vLLM temperature and stable Top-P then Top-K cutoff. The Triton kernel takes
float32 scaled logits, the last retained score and token ID, the row maximum
and the log of retained mass. It applies the mask and writes normalized
float32 log probabilities in original token-ID order. The kernel supports
non-multiple block sizes and ACLGraph replay with changing per-request
sampling parameters.

The kernel fuses the mask and normalization stages. The shared cutoff keeps
the stable sort and the framework continues to use its existing random stream
and rejection sampler. This is a separate implementation from DeepInfer's
TileLang sampling kernel.

The one-card test compares eager and graph replay against the shared CPU
implementation with the DeepSeek V4.1 vocabulary size:
`tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_dspark_draft_sampling.py`.
