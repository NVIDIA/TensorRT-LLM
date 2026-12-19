# `qwen3_5_27b_fp8__sm_120__tp4`

Qwen3.5/3.6-27B (family `qwen3_5`, architecture `Qwen3_5ForConditionalGeneration`), the FP8
block-scale checkpoint (128x128) on four RTX PRO 4500 Blackwell GPUs (tensor parallel 4, no
attention DP, pp=cp=1), with or without speculative decoding (MTP or DFlash, linear draft
chains up to 7 tokens). It serves text only.

Hardware scope: the target is tuned and measured on RTX PRO 4500 (sm_120). CI runs its tests on
RTX PRO 6000, which has the same architecture. The routing checks the compute capability
(sm_120), not the GPU model, so the target also loads on other sm_120 GPUs. Speed and acceptance
length are not measured on RTX PRO 6000 or on other sm_120 GPUs.

The target is off while `modeling_v2` is left at its default: the built-in model serves. Set
`modeling_v2: require` to build the target, or `modeling_v2: auto` to build it when it claims the
deployment and fall back to the built-in model when it does not.

## Routing declines

`route()` names the first fact that rules the target out, before any weight loads. Examples:
another topology, a non-FP8-block-scale checkpoint, a dynamic draft tree
(`use_dynamic_tree=True`), `max_batch_size >= 16` with speculative decoding (a verify step
of 16 or more generation requests needs the partitioned replay, which the target does not
implement), MTP on a checkpoint with `mtp_num_hidden_layers=0`, a DFlash drafter trained with
blocks smaller than `max_draft_len + 1`, a model dtype other than bf16, and an enabled prefill
CUDA-graph backend. Under `auto` the built-in model serves instead; under `require` the reason
is raised. Options you set that the target cannot honour (unknown keys, bad values, an option with
no claiming target, a `draft_vocab_file` with fewer ids than TP ranks) raise `ValueError` rather
than being ignored. Default options never cause a decline.

## Options

The target serves one model on one hardware target, so its optimizations are on by default. Only
`ba_kernel` and `reduced_draft_head` are off (the first changes the numerics slightly, the second restricts the draft vocabulary; both can lower the draft acceptance). With no options key, the target
runs the optimized path. Set an option in `LLM(model_kwargs={"sm120_tp4_options": {...}})` or in the
YAML under `model_kwargs`. Every option can be switched off there.

| Option | Default | Turn off | Fallback when a default cannot run | Lossy |
|---|---|---|---|---|
| `replay_value_tile` | `32` | `replay_value_tile: null` | none needed: it only applies to the speculative replay | no (bitwise identical to the untiled kernel) |
| `ba_kernel` | `false` | n/a | n/a | slightly (not bit-identical) |
| `keep_fp8_qkvz` | `true` | `keep_fp8_qkvz: false` | the unfused bf16 q/k/v/z projection, when the checkpoint layout does not allow the FP8 one | yes |
| `host_allreduce` (+ `host_allreduce_max_tokens` 16, `host_allreduce_num_blocks` 32) | `true` | `host_allreduce: false` | the NCCL all-reduce, when the GPU has fewer SMs than `host_allreduce_num_blocks`, the JIT build fails, `/dev/shm` is unusable, or the setup is not TP4 | no (fixed summation order) |
| `reduced_draft_head` (+ `draft_vocab_size` 32768, `draft_vocab_file` none) | `false` | `reduced_draft_head: true` turns it on | n/a: when on, it raises if it cannot run (no MTP or DFlash, no lm_head shard) | affects draft acceptance only, not target outputs; can lower it |

Notes:

- The GDN prefill runs on FlashInfer, as in Modeling V1. Set the environment variable
  `TLLM_USE_FLASHINFER_GDN_PREFILL=0` to run the Triton chunk kernels instead. The target also uses
  the Triton kernels, with one warning, when FlashInfer is not installed.
- `host_allreduce` is a host-memory all-reduce for up to `host_allreduce_max_tokens` rows. It sums in
  rank order. A peer that misses the poll budget traps the step. A startup failure on any rank
  fails the start on every rank, so the ranks always agree.
- `reduced_draft_head` restricts the drafter's `lm_head` (the MTP head or the DFlash drafter) to a
  subset of the vocabulary. Up to 64 rows per step use it. Greedy steps above that keep the stock
  sharded argmax. The target verifies every draft against its full vocabulary, so the output tokens
  do not change.
- `ba_kernel` is a split-K kernel for the tiny `in_proj_ba` GEMM (up to 64 rows). `ba_kernel: true`
  turns it on. `ba_kernel` and `keep_fp8_qkvz` select the unfused projections.

### Draft vocabulary

The reduced draft head is off by default: the drafter uses the full-vocabulary head. Set
`reduced_draft_head: true` to restrict it. Without a `draft_vocab_file`, the subset is the lowest
32768 token ids (`draft_vocab_size`). Byte-level BPE gives the earliest merges, the most frequent
pieces of the tokenizer's training text, the lowest ids, so this generic list comes from the
tokenizer alone. It can lower the draft acceptance. A list derived from your own workload is
better: set `draft_vocab_file` to a JSON list of token ids (at least 4, unique, below the model
vocabulary), together with `reduced_draft_head: true`. Rank 0 reads the file and shares the list.
`draft_vocab_file` or `draft_vocab_size` with the head off raises `ValueError`.

### Default or explicit

The loader treats an option you set and an option left at its default differently.

- An option you set explicitly that the deployment cannot honor raises `ValueError` (for example
  `host_allreduce: true` on a GPU with too few SMs, or `replay_value_tile: 32` without speculative
  decoding). The same holds for unknown keys, bad values and `draft_vocab_file` with the head off.
- A default option that cannot run falls back to the unoptimized path and logs one warning line on
  rank 0, for example `qwen3_5 fp8 sm120 tp4 default option host_allreduce is off: ...`. A default
  never makes `route()` decline a deployment, and never fails a load.
- Without speculative decoding, `replay_value_tile` does not apply and logs nothing. An explicit
  `reduced_draft_head: true` without speculative decoding raises.

At load the target logs one INFO line, `qwen3_5 fp8 sm120 tp4 options (optimized|default
path): ...`, that lists which options are active. The label is `optimized` when at least one option
is active and `default` when all of them are off.

## Example

The default needs no options key. To switch options, for example:

```yaml
modeling_v2: require
tensor_parallel_size: 4
max_batch_size: 8                # must stay below 16 with speculative decoding
speculative_config:
  decoding_type: MTP
  max_draft_len: 3
# DFlash instead:
#   decoding_type: DFlash
#   max_draft_len: 7
#   speculative_model: /path/to/Qwen3.6-27B-DFlash
#   attention_backend: VANILLA
model_kwargs:
  sm120_tp4_options:
    host_allreduce: false        # example: use NCCL for the all-reduce
    ba_kernel: true              # example: opt in to the BA kernel
    draft_vocab_file: /path/to/draft_vocab.json   # example: your own draft vocabulary
```
