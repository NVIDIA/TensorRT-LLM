<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Engine features in Modeling V2

A Modeling V2 target serves the engine features its deployment turns on, such as
the decode CUDA graph, chunked prefill, speculative decoding, or LoRA.
`_features.py` records which step targets serve which features, and
`modeling_v2_resolve` checks that record once `route` has returned a target.
This page explains why the contract is structured this way, describes the two
feature kinds (`BasicFeature` and `AdvancedFeature`, including what happens when
a target omits declarations), lists implemented and planned features, and
records what every routed target does today.

## Why declare features on innermost step targets

Modeling V2 targets are intentionally narrow: each target (often authored or
maintained by coding agents) specializes for a small set of checkpoints,
hardware capabilities, and execution paths rather than handling every engine
feature. Without an explicit feature contract, turning on an unimplemented
engine feature for a routed target causes silent wrong results, runtime crashes
mid-forward, or missed optimizations.

Scattering ad-hoc feature checks across every family's `route()` does not scale
as targets and features grow, and hides partial support (for example, a target
whose `PrefillTarget` handles breakable prefill graphs while its `DecodeTarget`
only runs uncompiled). Moving feature declarations directly onto the innermost
step targets via `@Feature.supported` / `@Feature.unsupported` and `step_targets`:

- **Co-locates support claims with implementation:** each step target
  (`PrefillTarget`, `DecodeTarget`, or the deployment class itself when
  `step_targets` is not set) declares only the features its own code runs,
  reviewed alongside that code. Decorating an outer deployment class that
  defines `step_targets` raises `TypeError`, keeping a single unambiguous place
  for every feature annotation.
- **Gives agents and tooling a uniform contract:** when a coding agent brings up
  a new target or adds a feature, `_features.py` enforces consistent diagnostics
  without touching shared routing logic or duplicating checks across `route()`.
- **Applies uniformly whether or not a fallback exists:** a feature refusal
  declines the target cleanly (`NoTarget`) instead of assuming a built-in
  fallback exists—which matters both for V2-only architectures and for
  `modeling_v2='require'`.

## Feature kinds

Features are **basic** or **advanced** based on whether every target is expected
to serve them:

- **Basic** features (`BasicFeature`) are the foundational capabilities every
  target is expected to serve, so a step target serves them by default. A target
  that does not is the exception and opts out explicitly with
  `@Feature.unsupported(when=...)`; turning the feature on for it raises
  `ValueError` in every mode (`auto` and `require`).
- **Advanced** features (`AdvancedFeature`) are capabilities some users need
  but not every target is required to implement, so a step target serves one
  only once it declares `@Feature.supported(when=..., warning_if_not_support=...)`.
  - When a step target does not serve it and `warning_if_not_support` resolves
    to `False` (the default), the target is declined with `NoTarget` (under
    `auto`, the resolver falls back to a built-in implementation if the
    architecture has one, or fails with `NoTarget` for a V2-only architecture;
    under `require`, it raises `ValueError`).
  - When `warning_if_not_support=True` is set on the feature class or passed to
    `@Feature.supported(..., warning_if_not_support=True)` on that step target,
    the target is built anyway and one resolve-time warning is logged.

| Kind | A step target serves it | Declared with | When a step target does not serve it |
|---|---|---|---|
| `BasicFeature` | unless it declares otherwise | `@Feature.unsupported(when=...)` | `ValueError` in every mode |
| `AdvancedFeature` (`warning_if_not_support=False`, default) | only once it declares it | `@Feature.supported(when=...)` | target declined (`NoTarget`): `auto` uses a built-in fallback if one exists (or fails if V2-only), `require` raises |
| `AdvancedFeature` (`warning_if_not_support=True`) | only once it declares it | `@Feature.supported(when=..., warning_if_not_support=True)` | target is built anyway, with one warning |

### What happens when a target omits declarations

If a new or existing target has no `@Feature.supported` / `@Feature.unsupported`
decorators yet, every feature kind still has deterministic behavior:

| Kind | Default when omitted | Worst case if omitted |
|---|---|---|
| `BasicFeature` | Assumed **supported** | Target runs normally; if it actually lacks the feature, there is no resolve-time check and it fails or misbehaves at runtime instead of raising a clear `ValueError` upfront. |
| `AdvancedFeature` (`warning_if_not_support=False`) | Assumed **unsupported** (deny-by-default) | Target is safely declined whenever the feature is enabled; worst case is false refusal (even if the target implemented the feature) rather than silent crash or wrong results. |
| `AdvancedFeature` (`warning_if_not_support=True`) | Assumed **unsupported** (warn-and-run) | Target still **runs without blocking**; worst case is a single resolve-time warning (`...; building it anyway`) with no error or fallback. |

For V2-only architectures (`preference_cls is None`), `ModelLoader.load_config_with_defaults`
resolves the target once before `get_model_defaults()` and Mamba snapshot
adjustments run, solely to read the target's defaults; `_features` validation is
deferred to `ModelLoader.load_config` (`modeling_v2_resolve_on_all_ranks`), so a
target whose `get_model_defaults()` disables a default-on basic feature (such as
`enable_block_reuse=False`) is not rejected prematurely.

`from_args` / `from_deployment` inspect only static engine and model settings,
so a feature turned on per request (multimodal input, per-request context
logits) is checked through the engine argument that enables it, or handled by
the target itself.

## Feature list

Status: **in code** features exist in `_features.py`; **planned** ones are
proposed and not implemented yet.

### Basic features

| Feature | Turned on by | Status | Targets that do not serve it today |
|---|---|---|---|
| `DecodeCudaGraph` | `cuda_graph_config` | in code | none. Serving it includes running the dummy rows that `cuda_graph_config.enable_padding` adds to a batch; a `PrefillTarget` serves it without doing anything, since the graph captures only steps without context rows. |
| `ChunkedPrefill` | `enable_chunked_prefill` | in code | none (MiniMax-M3.1 refuses a windowed DSpark drafter with chunked prefill and no host KV cache in `route`) |
| `OverlapScheduler` | `disable_overlap_scheduler=False` | in code | none (GLM-5.2 sm103 tp8 fast paths fall back without it) |
| `KvCacheBlockReuse` | `kv_cache_config.enable_block_reuse` | in code | Kimi K3 MXFP4 sm100 tp16 (both) declare `unsupported`; the Kimi K3 NVFP4 sm107 targets serve it. DeepSeek-V4.1 (`dep2`, `dep`, SM107 `dep16`, `tep8`), Qwen3.8-Flash-Next (NVFP4 and FP8), and MiniMax-M3.1 (`tp2`, `tp4`, `tp8`, `tp2ctx`, `dep2ctx`, `dep`) serve it. |

### Advanced features

`ReturnRoutedExperts` and `Sleep` are checked only on deployments that list them
in `opt_in_feature_checks`: GLM-5.2 sm107 `high_throughput`, Kimi K3 sm107
`dep16` and MiniMax-M3.1 sm107 `dep`. This selects which checks apply, not
which features are supported. Each step target still needs `@Feature.supported`
to pass an enabled check. Other deployments keep their existing behavior.
`MoeLoadBalancer` and `PrefillCudaGraph` are checked on all deployments.
MiniMax-M3.1 `dep` also rejects a requested placement when the engine cannot
create a balancer for its architecture.

| Feature | Turned on by | Status | Today |
|---|---|---|---|
| `SpeculativeDecoding` | `speculative_config` | planned | Every target serves one mode, checked in `route`: one-model MTP-Eagle (DeepSeek R1, Qwen3.8-Flash-Next NVFP4 and FP8, Qwen3.6-27B FP8 sm120 tp4 (also standalone DFlash), the four GLM-5.2 targets, GLM-5.3-Flash mtp_fused), one-model Eagle3 (MiniMax-M3), one-model DSpark (DeepSeek-V4.1 `dep`, SM107 `dep16`, `tep8` and SM107 `dep2`; standalone DSpark on Ergo and MiniMax-M3.1 `tp2`/`tp4`/`tp8`/`tp2ctx`/`dep2ctx`/`dep`), SA/DFlash/DSpark (Kimi K3 moetp4ep4), MTP or SA (GLM-5.3-Flash default), none (GPT-OSS, Kimi K3 moetp16ep1, DeepSeek-V4.1 SM103 `dep2`). Dynamic trees, `draft_len_schedule` and two-model drafting are refused on Eagle3/MTP targets (Qwen3.6-27B FP8 sm120 tp4 also refuses the acceptance-rate cutoff, in MTP and DFlash); DeepSeek-V4.1 refuses `enable_confidence_scheduling` and caps draft tokens at the Engram look-back ring; MiniMax-M3.1 refuses Eagle3, embedded DSpark, and windowed DSpark drafters without a host KV cache (with chunked prefill) or on disaggregated generation workers (`tp2`/`tp4`/`tp8`/`dep`); GLM-5.2 sm103 tp8 requires MTP. The feature would carry the `SpeculativeDecodingMode` (`speculative_config.spec_dec_mode`), linearity and draft length so targets state these limits with `when`, including the `cuda_graph_config.sampling_variants` a target's own draft loop samples with. |
| `LoRA` | `enable_lora` / `lora_config` | planned | No target serves it. DeepSeek-V4.1 (`dep2`, `dep`, SM107 `dep16`, `tep8`) refuses `lora_config` in `route` (and raises `NotImplementedError` at runtime); Qwen3.8-Flash-Next (NVFP4 and FP8) asserts and MiniMax-M3 / MiniMax-M3.1 `tp2`/`tp4`/`tp8` raise `ValueError` at runtime; DeepSeek R1, GPT-OSS, GLM-5.2 sm103 tep4, and MiniMax-M3.1 `tp2ctx`/`dep2ctx`/`dep` (in attention) ignore `lora_params` without a check. Qwen3.8-27B NVFP4 sm120 tp1 and Qwen3.6-27B FP8 sm120 tp4 decline it in `route`. |
| `BeamSearch` | `max_beam_width > 1` | planned | No target serves it. Qwen3.8-Flash-Next (NVFP4 and FP8) asserts width 1; MiniMax-M3 and MiniMax-M3.1 fail at runtime in MSA metadata (`NotImplementedError`), and DeepSeek-V4.1 (`dep2`, `dep`, SM107 `dep16`, `tep8`) fails at runtime in CSA2 (`ValueError`); DeepSeek R1 and GLM-5.2 sm103 tep4 assume width 1 without a check. Qwen3.8-27B NVFP4 sm120 tp1 and Qwen3.6-27B FP8 sm120 tp4 decline it in `route`. |
| `ReturnRoutedExperts` | `enable_return_routed_experts` | in code | The three deployments do not capture logical expert IDs for Router Replay. The per-request `return_routed_experts` flag only selects which outputs include them. |
| `Sleep` | `sleep_config` | in code | The MegaMoE symmetric workspace cannot checkpoint its synchronization state. GLM prefill and decode serve sleep when the truncated decoder has no routed layers and the draft is absent or BF16. |
| `GuidedDecoding` | `guided_decoding_backend` | planned | GLM-5.3-Flash mtp_fused refuses it in `route`. |
| `ReturnGenerationLogits` | `gather_generation_logits` | planned | |
| `MoeLoadBalancer` | `moe_config.load_balancer` (the EPLB mode the engine runs) | in code | Ergo supports static replicas on aggregate `tep8` and `tep16` deployments and on paged `tep8` generation workers. DeepSeek R1 and Nemotron Shortcut declare static and online EPLB on their `PrefillTarget` and `DecodeTarget`. Shortcut restricts online EPLB in `route` to selected SM100 and SM103 MXFP8/NVFP4 layouts at MoE TP 1, and refuses it with `prefill_cuda_graph_backend='breakable'`. SM90, SM107, BF16, and MXFP8 with attention DP support static EPLB only. DeepSeek-V4.1 `dep` (MegaMoE; TRTLLM-runner MoE refuses it in `route`) and SM107 `dep16` declare static EPLB. DeepSeek-V4.1 SM107 `dep2` learns placement during warmup with one slot per expert and `min_pos=0`. SM107 `dep16` and `dep2` reject supplied assignments. DeepSeek-V4.1 SM103 `dep2` and all `tep8` deployments, and Qwen3.8-Flash-Next (NVFP4 and FP8, at EP > 1), refuse `load_balancer` in `route`; any undecorated target is declined with `NoTarget`. |
| `PrefillCudaGraph` | `prefill_cuda_graph_backend` (`warning_if_not_support=False`) | in code | Ergo supports `breakable` with standalone DSpark in `tep8` and with aggregate mixed KV in `default` (TP4), `tep8` and `tep16`. Disaggregated mixed KV uses `breakable` only on TP4 context workers. `dep8` and `dep16` use eager prefill. Declared by: GLM-5.2 sm103 tp8 and sm107 low_latency (all backends); GLM-5.2 sm107 high_throughput (`breakable`; decode left uncompiled); Kimi K3 sm100 tp16 and sm107 `tp1`/`dep16`/`helix8_moeep8`/`helix8_moetp2ep4` (`breakable`); DeepSeek-V4.1 `dep2` (`breakable`; decode left uncompiled); MiniMax-M3 sm103 tp4 and sm107 `tp4`/`tp8` (`piecewise`; decode left uncompiled via `use_fx_for_pcg_fallback=False`); MiniMax-M3 sm107 tp2 (`breakable` and `piecewise`, with `fuse_qkv_index_projection` checked in `route` for `breakable`; decode left uncompiled); MiniMax-M3.1 sm107 tp2 (`breakable` with `fuse_qkv_index_projection` checked in `route`; decode left uncompiled) and sm107 `tp2ctx`/`dep2ctx`/`dep` (`breakable` and `piecewise`; `dep` leaves decode uncompiled via `use_fx_for_pcg_fallback=False`); Nemotron Shortcut (`breakable`; decode left uncompiled; online EPLB, LoRA, enabled multimodal encoders with `pp_size > 1`, and `FORCE_DETERMINISTIC=1` refused in `route`); Qwen3.8-Flash-Next NVFP4 and FP8 (`breakable` under attention TP; decode left uncompiled). DeepSeek-V4.1 `dep`, SM107 `dep16` and `tep8` set `supports_prefill_cuda_graph = False` (eager prefill) and pass `warning_if_not_support=True` so `breakable` warns and runs eager while `piecewise` is refused in `limits.py`. All undecorated targets (including MiniMax-M3 sm103 tp8 and MiniMax-M3.1 sm107 `tp4`/`tp8`) are automatically declined with `NoTarget`. |

### Kept in `route`

These are not features: a target is named after them, or they are part of the
numerics a checkpoint is served with. `route` keeps checking them.

- Parallel layout: pipeline parallelism, context parallelism and helix,
  attention DP, `enable_lm_head_tp_in_adp`, MoE TP×EP.
- Numerics: KV cache dtype, `mamba_ssm_cache_dtype`, model dtype, quantization
  format, `sparse_attention_config`, `kv_cache_compression_config`.
- Router overrides: GLM-5.2 sm107 `high_throughput`, Kimi K3 sm107 `dep16` and
  MiniMax-M3.1 sm107 `dep` require the checkpoint router. They decline
  `ENABLE_PERFECT_ROUTER=1` and `expert_ids`, taking worker `env_overrides`
  before the process environment.

The engine settings the model never sees (scheduler policy, `batch_wait_*`,
`stream_interval`, `attention_dp_config`, statistics, tokenizer, the sampler's
`batched_logits_processor`, `watermark_config` and `enable_in_graph_sampling`,
and the KV cache transfers behind `cache_transceiver_config` and
`kv_connector_config`) are neither features nor checked in `route`. A target
that fuses sampling into its draft loop bypasses the sampler;
`SpeculativeDecoding` states that limit with `when`.

Nor are the kernel choices a target makes for itself, such as
`allreduce_strategy`, `moe_config.tactic`, `moe_config.backend`,
`use_cute_dsl_blockscaling_mm/bmm`, `enable_min_latency` and
`torch_compile_config.enable_userbuffers`: they are Modeling V1 settings, and a
Modeling V2 target picks its own kernels.

## Known gaps

Found while recording the targets above; each is a change of its own.

- **Hard errors that `auto` cannot fall back from.** These are assertions or
  runtime exceptions (`ValueError` / `NotImplementedError`) at construction or
  first step, not `NoTarget` in `route`: Kimi K3 moetp16ep1 with any speculative
  decoding; Kimi K3 moetp4ep4 with MTP, Eagle3 or NGram; Kimi K3 with a KV cache
  other than bf16; MiniMax-M3 sm107 with a sparse attention or Eagle3
  configuration it does not serve; MiniMax-M3 / MiniMax-M3.1 `tp2`/`tp4`/`tp8`
  with LoRA, Qwen3.8-Flash-Next (NVFP4 and FP8) with LoRA or beam search,
  MiniMax-M3 / MiniMax-M3.1 with beam search in MSA metadata, and DeepSeek-V4.1
  with beam search in CSA2.
- **Silent wrong results.** LoRA and beam search on the targets listed above
  that ignore them without a check (including MiniMax-M3.1 `tp2ctx`, `dep2ctx`,
  and `dep`, which ignore `lora_params` in attention); the planned `LoRA` and
  `BeamSearch` features close them. GLM-5.3-Flash mtp_fused drops a request's
  `return_context_logits`; a request sets it, so no feature sees it, and the
  target has to refuse the request itself.
