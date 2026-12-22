# `qwen3_5_27b_fp8__sm_120__tp4`

Qwen3.5/3.6-27B (family `qwen3_5`, architecture `Qwen3_5ForConditionalGeneration`), the FP8
block-scale checkpoint (128x128) on four RTX PRO 4500 Blackwell GPUs (tensor parallel 4, no
attention DP, pp=cp=1), with or without speculative decoding (MTP or DFlash, linear draft
chains up to 7 tokens). It serves text only.

Hardware scope: the target is tuned and measured on RTX PRO 4500 (sm_120). CI runs its tests on
RTX PRO 6000, which has the same architecture. The routing checks the compute capability
(sm_120), not the GPU model, so the target also loads on other sm_120 GPUs. Speed is not measured
on RTX PRO 6000 or on other sm_120 GPUs. The DFlash acceptance-length reference in
`acceptance_length.yaml` was measured on four RTX PRO 6000 GPUs.

The target is off while `modeling_v2` is left at its default: the built-in model serves. Set
`modeling_v2: require` to build the target, or `modeling_v2: auto` to build it when it claims the
deployment and fall back to the built-in model when it does not.

## Routing declines

`route()` names the first fact that rules the target out, before any weight loads. Under `auto`
the built-in model serves instead; under `require` the reason is raised. Declines:

- another topology, a non-FP8-block-scale checkpoint, a model dtype other than bf16
- the Ray orchestrator (`orchestrator_type='ray'`) or `TLLM_DISABLE_MPI=1` (the target's collectives run on the MPI session)
- a dynamic draft tree (`use_dynamic_tree=True`)
- `draft_len_schedule` or the acceptance-rate cutoff (`acceptance_rate_window_size` with `acceptance_rate_threshold`), even a schedule that never shortens the draft (the target verifies a fixed draft length)
- `max_batch_size >= 16` with speculative decoding (a verify step of 16 or more generation requests needs the partitioned replay, which the target does not implement)
- `TRTLLM_USE_GDN_REPLAY=0` with speculative decoding (no replay history)
- MTP on a checkpoint with `mtp_num_hidden_layers=0`, or with replacement heads in `speculative_model`
- a DFlash drafter trained with blocks smaller than `max_draft_len + 1`, of another hidden size than the target, a DFlash 2 or LiLiCorr drafter, or a `config.json` the drafter cannot be built from (read when `speculative_model` is a local directory)
- DFlash with guided decoding (`guided_decoding_backend`)
- an enabled prefill CUDA-graph backend, `torch_compile_config`, or a `load_format` other than `auto`

Options you set that the target cannot honour (an unknown `TRTLLM_QWEN36_` variable, a bad value,
a `TRTLLM_QWEN36_DRAFT_VOCAB_FILE` with fewer ids than TP ranks) raise `ValueError` rather than
being ignored. Default options never cause a decline.

## Options

The target serves one model on one hardware target, so its optimizations are on by default. Only
`ba_kernel` and `reduced_draft_head` are off (the first changes the numerics slightly, the second restricts the draft vocabulary; both can lower the draft acceptance).

Like the other Modeling V2 targets, the target takes its options from environment variables. The
name of an option is its name in upper case with the prefix `TRTLLM_QWEN36_`. A variable that is not
set, or empty, leaves the default. A boolean takes `0` or `1`. Set the variables for the whole
launch, so that every rank sees the same values. The target reads them when it routes the deployment
and when it builds the model. They have no effect on any other model.

| Environment variable | Default | Fallback when a default cannot run | Lossy |
|---|---|---|---|
| `TRTLLM_QWEN36_BA_KERNEL` | `0` | n/a | slightly (not bit-identical) |
| `TRTLLM_QWEN36_HOST_ALLREDUCE` | `1` | the NCCL all-reduce, when a GPU of the group has fewer SMs than the kernel's 32 blocks, the JIT build fails, `/dev/shm` is unusable, or the setup is not TP4. `0` turns it off. | no (fixed summation order) |
| `TRTLLM_QWEN36_REDUCED_DRAFT_HEAD` (+ `TRTLLM_QWEN36_DRAFT_VOCAB_SIZE` 32768, `TRTLLM_QWEN36_DRAFT_VOCAB_FILE` none) | `0` | n/a: when `1`, it raises if it cannot run (no MTP or DFlash, no lm_head shard) | affects draft acceptance only, not target outputs; can lower it |

Some kernel settings have one verified value and are not options: the GDN replay value tile (32,
bitwise identical to the untiled kernel), the row limit of the host all-reduce (16) and its block count
(32). The q/k/v/z projection of the linear-attention layers always runs in FP8 with fp32 block scales
and is not bit-identical to a bf16 projection. A checkpoint whose per-rank sizes are not multiples of
128 fails at load.

Notes:

- The GDN prefill runs on FlashInfer, as in Modeling V1. Set the environment variable
  `TLLM_USE_FLASHINFER_GDN_PREFILL=0` to run the Triton chunk kernels instead. The target also uses
  the Triton kernels, with one warning, when FlashInfer is not installed.
- The host all-reduce (`TRTLLM_QWEN36_HOST_ALLREDUCE`) is a host-memory all-reduce for up to 16 rows. It sums in
  rank order. A peer that misses the poll budget traps the step. A startup failure on any rank,
  the SM-count check included, makes every rank fall back together, so the ranks always agree. It builds a small CUDA extension at
  start, so each serving node needs `nvcc`, `ninja`, a writable build cache directory and a usable
  `/dev/shm`. When one of them is missing, the default option falls back to NCCL.
- `reduced_draft_head` restricts the drafter's `lm_head` (the MTP head or the DFlash drafter) to a
  subset of the vocabulary. Up to 64 rows per step use it. Greedy steps above that keep the stock
  sharded argmax. The target verifies every draft against its full vocabulary, so the output tokens
  do not change.
- `ba_kernel` is a split-K kernel for the tiny `in_proj_ba` GEMM (up to 64 rows).
  `TRTLLM_QWEN36_BA_KERNEL=1` turns it on.

### Draft vocabulary

The reduced draft head is off by default: the drafter uses the full-vocabulary head. Set
`TRTLLM_QWEN36_REDUCED_DRAFT_HEAD=1` to restrict it. Without a `TRTLLM_QWEN36_DRAFT_VOCAB_FILE`, the
subset is the lowest 32768 token ids (`TRTLLM_QWEN36_DRAFT_VOCAB_SIZE`). Byte-level BPE gives the earliest merges, the most frequent
pieces of the tokenizer's training text, the lowest ids, so this generic list comes from the
tokenizer alone. It can lower the draft acceptance. A list derived from your own workload is
better: set `TRTLLM_QWEN36_DRAFT_VOCAB_FILE` to a JSON list of token ids (at least 4, unique, below the
model vocabulary), together with `TRTLLM_QWEN36_REDUCED_DRAFT_HEAD=1`. Rank 0 reads the file and shares
the list. The file or the size variable with the head off raises `ValueError`.

### Default or explicit

The loader treats an option you set and an option left at its default differently.

- An option you set explicitly that the deployment cannot honor raises `ValueError` (for example
  `TRTLLM_QWEN36_HOST_ALLREDUCE=1` on a GPU with too few SMs, or `TRTLLM_QWEN36_REDUCED_DRAFT_HEAD=1`
  without speculative decoding). The same holds for an unknown `TRTLLM_QWEN36_` variable, a bad value
  and a vocabulary file with the head off.
- A default option that cannot run is turned off and logs one warning line on
  rank 0, for example `qwen3_5 fp8 sm120 tp4 default option host_allreduce is off: ...`. A default
  never makes `route()` decline a deployment, and never fails a load.

At load the target logs one INFO line, `qwen3_5 fp8 sm120 tp4 options: ...`, that lists which
options are active, as the built target holds them.

## Example

The default needs no environment variable. To switch options, set the variables for the launch, for
example:

```bash
TRTLLM_QWEN36_HOST_ALLREDUCE=0 \
TRTLLM_QWEN36_BA_KERNEL=1 \
TRTLLM_QWEN36_REDUCED_DRAFT_HEAD=1 \
TRTLLM_QWEN36_DRAFT_VOCAB_FILE=/path/to/draft_vocab.json \
trtllm-serve <checkpoint> --config config.yaml
```

The `config.yaml` has no option key:

```yaml
modeling_v2: require
tensor_parallel_size: 4
max_batch_size: 8                # must stay below 16 with speculative decoding
kv_cache_config:
  mamba_ssm_cache_dtype: float32  # required by the target
speculative_config:
  decoding_type: MTP
  max_draft_len: 3
# DFlash instead:
#   decoding_type: DFlash
#   max_draft_len: 7
#   speculative_model: /path/to/Qwen3.6-27B-DFlash
#   attention_backend: VANILLA
```
