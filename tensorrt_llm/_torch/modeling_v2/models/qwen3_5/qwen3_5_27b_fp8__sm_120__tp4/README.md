# `qwen3_5_27b_fp8__sm_120__tp4`

Qwen3.5/3.6-27B (family `qwen3_5`, architecture `Qwen3_5ForConditionalGeneration`), the FP8
block-scale checkpoint (128x128) on four RTX PRO 6000 Blackwell GPUs (tensor parallel 4, no
attention DP, pp=cp=1), with or without speculative decoding (MTP or DFlash, linear draft
chains up to 7 tokens). It serves text only. Enable it with `modeling_v2: require` (or `auto`,
which falls back to the built-in model when the target does not claim the deployment).

## Routing declines

`route()` names the first fact that rules the target out, before any weight loads. Examples:
another topology, a non-FP8-block-scale checkpoint, a dynamic draft tree
(`use_dynamic_tree=True`), `max_batch_size >= 16` with speculative decoding (a verify step
of 16 or more generation requests needs the partitioned replay, which the target does not
implement), MTP on a checkpoint with `mtp_num_hidden_layers=0`, a DFlash drafter trained with
blocks smaller than `max_draft_len + 1`, a model dtype other than bf16, and an enabled prefill
CUDA-graph backend. Under `auto` the built-in model serves instead; under `require` the reason
is raised. Options the target cannot honour (unknown keys, bad values, an option with no
claiming target, a `draft_vocab_file` with fewer ids than TP ranks) raise `ValueError` rather
than being ignored.

## Opt-in options

Everything below is off by default; the default path equals the built-in numerics. Options are
passed as `LLM(model_kwargs={"sm120_tp4_options": {...}})` or in the YAML under `model_kwargs`.

| Option | Default | Constraint | Lossy |
|---|---|---|---|
| `replay_value_tile` | none | only `32` | no (bitwise identical to the default) |
| `ba_kernel` | false | split-K kernel for the tiny `in_proj_ba` GEMM (<= 64 rows); selects unfused projections | slightly (not bit-identical) |
| `keep_fp8_qkvz` | false | keeps the q/k/v/z projection FP8 with fp32 block scales; selects unfused projections | yes |
| `host_allreduce` (+ `host_allreduce_max_tokens` 16, `host_allreduce_num_blocks` 32) | false | host-memory all-reduce for <= max_tokens rows, sums in rank order; a peer that misses the poll budget traps the step; a startup failure on any rank fails every rank | no (fixed summation order) |
| `draft_vocab_file` | none | JSON list of token ids (>= TP size) restricting the drafter's lm_head (MTP head or DFlash); rank 0 reads it and shares the list; up to 64 rows per step use the reduced head, greedy steps above that keep the stock sharded argmax | affects draft acceptance only, not target outputs |

At load the target logs one INFO line, `qwen3_5 fp8 sm120 tp4 options (optimized|default
path): ...`, listing which options are active.

## Example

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
    replay_value_tile: 32
    ba_kernel: true
    keep_fp8_qkvz: true
    host_allreduce: true
    draft_vocab_file: /path/to/draft_vocab_32k.json
```
