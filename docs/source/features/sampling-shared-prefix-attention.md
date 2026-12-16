<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Shared-Prefix Attention for n-Sample Requests (Prototype)

When a request sets `n > 1` in `SamplingParams` (see [Sampling](sampling.md)), TensorRT-LLM
generates `n` samples from the same prompt, for use cases such as best-of-n sampling. With
KV cache block reuse (on by default), the samples share the prompt's KV cache pages. During
decode, however, the attention kernel still reads the prompt's KV cache from GPU memory once
per sample at every step. These redundant reads add GPU time that grows with prompt length,
`n`, and KV cache size per token, especially for models with full multi-head attention.

**Shared-prefix attention** addresses this by reading the shared prompt once per group of
samples and combining the result with each sample's own tokens. Prefill is unaffected. For
small groups with short prompts, where sharing does not pay off, a size gate (see
[Usage](#usage)) attends the samples without sharing.

This feature is a prototype: its settings and metrics may change.

## Support

- H100 (SM90) and GB200/B200 (SM100) GPUs run FlashAttention-4 kernels. Other NVIDIA GPUs with bf16
  tensor cores (SM80 and newer, such as RTX PRO 6000 Blackwell, SM120) run a Triton paged-attention
  kernel, with split-KV for the shared prefix and none for each sample's own tokens. The kernel
  is chosen automatically from the GPU, the head size and the data type: FlashAttention-4 where
  it supports them, the Triton kernel otherwise.
- PyTorch backend, KV cache manager V2 (`use_kv_cache_manager_v2: true`), KV cache block
  reuse, bf16 KV cache.
- Dense MHA/GQA models with head size 64 or 128 and no sliding window, such as Qwen2 and Qwen3.
- Linear speculative decoding (for example EAGLE-3) with at least 3 draft tokens per step. With
  one-model speculative decoding on the Triton kernels, the draft layer's single-token steps also
  share the prompt when the draft model has its own V2 KV cache manager with the same page size as
  the target's and its layer has the same number of query heads, number of KV heads and head size
  as the target's layers. In an eager step they also need a target batch with at least one sharing
  group; a CUDA graph step does not. Otherwise they use the regular kernel.
- CUDA graphs and the overlap scheduler.
- Decode-only steps. A step that also carries a prefill does not use shared-prefix attention.

The Triton kernel has no split-KV for the tokens a sample attends on its own. Samples without a
group to share with, and the samples of a CUDA graph step in which nothing shares, attend their
whole KV cache in one program per query head, where the regular decode kernels split it. This
cost has only been measured on RTX PRO 6000 Blackwell, at the batch sizes of the benchmarks that
accompany the feature; on other GPUs without FlashAttention-4, compare against the regular
kernels for long sequences at small batch sizes before enabling the library.

## Usage

Set the environment variable before starting `trtllm-serve` or creating the `LLM`:

```bash
export TLLM_FMHA_LIBS=+sampling_shared_prefix
```

`+sampling_shared_prefix` enables shared-prefix attention on every supported GPU. On H100 (SM90) and
GB200/B200 (SM100), add `+flash_attn4_generation` to run the remaining decode batches through
FlashAttention-4 as well:

```bash
export TLLM_FMHA_LIBS=+sampling_shared_prefix,+flash_attn4_generation
```

No per-request setting is needed: the samples of each `n > 1` request are grouped
automatically. Samples without a group to share with, including `n = 1` requests, are
attended on their own. In a decode step without groups, the regular attention runs unless
the step replays a CUDA graph; such a step runs through shared-prefix attention, with every
sample attended on its own.

| Variable | Default | Meaning |
|---|---|---|
| `TLLM_SAMPLING_SHARED_PREFIX_MIN_GROUP` | `2` | Fewest samples in a group. |
| `TLLM_SAMPLING_SHARED_PREFIX_MIN_SHARED_TOKENS` | unset | Fewest shared prefix tokens of a group, counted in full KV pages. When unset, a group with full multi-head attention shares only if it saves enough KV reads; a GQA group always shares. |
| `TLLM_SAMPLING_SHARED_PREFIX_MAX_GROUPS` | `8` | Most groups that share in one step; further groups are attended as usual. |
| `TLLM_SAMPLING_SHARED_PREFIX_TRITON_SPLITS` | unset | Triton kernels only: the runs (1 to 8) each group's shared pages are cut into, to balance the programs of one step. Unset, blank or `0` chooses them from the batch; a value above 8 uses 8. |

## Metrics

Three counters show how often shared-prefix attention runs. Each counts request-steps: one
sample decoded in one decode step. The counters are cumulative and exclude warm-up.

| Prometheus counter | Iteration-stats field | Counts samples that... |
|---|---|---|
| `trtllm_shared_prefix_attn_request_steps_total` | `requestSteps` | were decoded |
| `trtllm_shared_prefix_attn_shareable_request_steps_total` | `shareableRequestSteps` | share at least one full KV page with another sample in the step, in steps shared-prefix attention plans |
| `trtllm_shared_prefix_attn_shared_request_steps_total` | `sharedRequestSteps` | were decoded with shared-prefix attention |

To enable them, add to the `trtllm-serve` config file:

```yaml
enable_iter_perf_stats: true
return_perf_metrics: true
```

The counters then appear in two places:

- `/prometheus/metrics`: the Prometheus counters above, one series per `dp_rank`.
- `/metrics`: the `sharedPrefixAttnStats` field of each iteration record.

To read them:

- `shared / request_steps` is the fraction of decoded samples that used shared-prefix
  attention. In Prometheus:

  ```
  rate(trtllm_shared_prefix_attn_shared_request_steps_total[5m])
    / rate(trtllm_shared_prefix_attn_request_steps_total[5m])
  ```

- `shareable - shared` counts samples that had a prefix to share but did not use it,
  because the size gate rejected their group or the step already had `MAX_GROUPS` groups.
- `request_steps - shareable` counts samples with nothing to share, or in steps that
  shared-prefix attention does not plan (for example, a step that also ran a prefill or
  has no draft tokens).
