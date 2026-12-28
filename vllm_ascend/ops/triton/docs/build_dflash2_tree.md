# build_dflash2_tree

## Description

- **Functions**: [`build_dflash2_tree` and `build_dflash2_tree_layout`](../spec_decode/tree/mega_tree.py) share DFlash2 transition scoring and search. The first writes tokens and a root-inclusive parent table. The second also writes the branch visibility and traversal links used by GLM DSA.
- **Formula**: For parent ID `p`, candidate ID `c` and projection `h`, compute `bias = dot(BF16(pred[p] * h), succ[c])`. Add the BF16 bias to the unary logit in FP32 and apply log-softmax over candidates.
- **Algorithm flow**: Gather the sampled root or the previous level’s candidates. Pack groups of 16 operands for batched matrix multiplication. Rank up to the configured budget for the generic tree, or use the candidate count and compilation bucket to share ranked widths across GLM layout builds. Pass the ranked transitions to [best-first expansion](build_tree_from_sorted_child_scores.md).
- **Supported modes**: Ascend NPU, BF16 [DFlash2 MegaTree](../../../../docs/source/user_guide/configuration/additional_config.md#experimental-megatree-decoding) draft inference in eager execution and ACL graphs.

## Parameters

`R` counts requests and `B` is the per-request draft budget. `build_dflash2_tree` takes `tokens` and `parents`, and `build_dflash2_tree_layout` takes and returns the supplied [TreeLayout](../../../worker/v2/spec_decode/tree/layout.py). `D=15` and `C=16` denote the GLM draft depth and candidates per level. Synthetic operator tests also exercise a 64-candidate lattice.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `candidate_ids` | Input | Token IDs indexing both codebooks | INT32 or INT64 | `[R,D,C]` |
| `unary_logits` | Input | Candidate logits before transition scoring | BF16 or FP32 | `[R,D,C]` |
| `projected_hidden` | Input | Rank-256 projection at each level | BF16 | `[R,D,256]` |
| `root_token_ids` | Input | Parent for the initial level | INT32 or INT64 | `[R]` |
| `predecessor_codebook`, `successor_codebook` | Input | Learned transition factors | BF16 | `[vocab,256]` each |
| `tokens`, `parents` | Output | Generic proposal tokens and a parent table with its root column preserved | INT32 | `[R,B]`, `[R,B+1]` |
| `layout` | Output | Caller-owned proposal buffers returned in place | `TreeLayout` | The following fields share the request axis |
| `layout.tokens`, `layout.depths`, `layout.parents` | Output | Selected IDs, depths and parent node IDs | INT32 | `[R,B]` each |
| `layout.num_nodes` | Output | Number of selected draft nodes | INT32 | `[R]` |
| `layout.visibility` | Output | Draft ancestor and self mask | BOOL | `[R,B,B]` |
| `layout.first_child`, `layout.next_sibling` | Output | Node links including the root, with `-1` for absent links | INT32 | `[R,B+1]` each |

## Constraints

- Use `1 <= B <= 128`. Node 0 is the root. Draft node `i` occupies column `i-1` in the draft-only tensors and column `i` in the link tables.
- Use contiguous inputs on one NPU. Each parent ID must address the predecessor codebook and each candidate must address the successor codebook. The caller projects hidden states before this call.
- Reuse the captured layout for graph replay. The token output can have a padded leading stride. All other output fields must be dense.

## Origin and Differences

- **Origin**: Developed for the DFlash2 candidate selector in the [V2 tree speculator](../../../worker/v2/spec_decode/tree/speculator.py). The [GLM speculator](../../../worker/v2/spec_decode/tree/glm_speculator.py) uses the layout variant.
- **Differences**: The Ascend implementation packs codebook rows for a BF16 matrix product and ranks transitions independently for every possible parent.

## Test Cases

For synthetic budgets 7 and 33 and GLM budget 15 with the original transition and unary scores, compare both requests with a CPU codebook gather, dot product, log-softmax and full-width heap search. All selected tokens, links, counts, depths and visibility bits must match exactly.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_build_dflash2_tree.py
```

## Example

For two W16 requests the input contains `[2,15,16]` candidate IDs. The product yields `[2,15,16,16]` transition biases. Each request produces 15 draft IDs, a `[15,15]` visibility mask and 16 entries per link table.
