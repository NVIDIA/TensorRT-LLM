<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# Kimi K3 (`KimiK3ForConditionalGeneration`)

`routing.py` decides which target a deployment builds; read it first.

## Targets

| Target | GPU | Checkpoint | Layout |
|---|---|---|---|
| `kimi_k3_mxfp4__sm_100__tp16_moetp16ep1` | sm_100 | MXFP4 | TP16, MoE TP16 |
| `kimi_k3_mxfp4__sm_100__tp16_moetp4ep4` | sm_100 | MXFP4 | TP16, MoE TP4 x EP4 |
| `kimi_k3_nvfp4__sm_107__tp1` | sm_107 | NVFP4 | disaggregated context server: one rank, DWDP, `moe_config.backend: CUTEDSL` |
| `kimi_k3_nvfp4__sm_107__dep16` | sm_107 | NVFP4 | generation: attention DP over 16 ranks, MoE EP16, `MEGAMOE_CUTEDSL` |
| `kimi_k3_mxfp4__sm_107__dep16` | sm_107 | MXFP4 | attention DP over 16 ranks, MoE EP16, BF16 latent KV, fine-grained sync in decode; aggregated or disaggregated |
| `kimi_k3_nvfp4__sm_107__helix8_moeep8` | sm_107 | NVFP4 | generation: Helix CP8 (TP1, no attention DP, NCCL off for the all-to-all), MoE EP8, `CUTEDSL_FC12` |
| `kimi_k3_nvfp4__sm_107__helix8_moetp2ep4` | sm_107 | NVFP4 | generation: Helix CP8 as above, MoE TP2 x EP4, `CUTEDSL_FC12` |
| `kimi_k3_nvfp4__sm_107__helix16_moetp16ep1` | sm_107 | NVFP4 | ultra-low-latency generation: Helix CP16 (TP1, no attention DP, NCCL off for the all-to-all), MoE TP16, `CUTEDSL_FC12`, DSpark 7, at most 4 requests |

## Blackwell targets (sm_100)

The MXFP4 checkpoint runs on sm_100 on two targets, TP16 with the experts split MoE TP4 x EP4 or MoE TP16.

- The layers both targets share are family modules: `mla.py`, `moe.py`, `norm.py`, `attn_res.py`, `step.py` and the
  weight loader `weights.py`. Each target keeps its own KDA layer and decode modules.
- `routing.py` and the target constructors call the same checks in `engine_settings.py`, `drafter_config.py` and
  `environment.py`.
- Their kernels are `kernels/k3_*`, and their OpWrappers are in `ops/`. Where an SM107 target and these targets need
  different kernels for one op, these targets' OpWrapper has the `k3_` prefix (`ops/activation/k3_situ_and_mul.py`,
  `ops/norm/k3_rms_norm_gated_token_major.py`, `ops/norm/k3_attn_res_fwd.py`).
- These targets read the environment switches in `environment.py`, and the engine-wide `TRTLLM_ENABLE_PDL`. The SM107
  targets import none of these modules.

## Rubin targets (sm_107)

The NVFP4 checkpoint runs on sm_107 only, on five specialized targets, each one layout of the
recipe below. Routing admits exactly these layouts; anything else raises `NoTarget` with the facts
it saw (`modeling_v2="require"` turns that into an error).

Set `modeling_v2: require` explicitly on the Helix16 ULL generation worker. This layout requires
an explicit MoE TP16 split (`moe_tensor_parallel_size: 16`), a KV cache transceiver, MNNVL
all-reduce (`AUTO` or `MNNVL`), and a standalone MLA DSpark drafter with Markov head weights
and a fixed draft length of seven tokens. Set
`kv_cache_config.enable_kv_pool_rebalance` to `false` so KDA checkpoint slot bindings stay fixed.
The target declines an explicit non-generation role, guided decoding, or GEN slot preemption.

The recipe:

- the NVFP4 checkpoint as stored (NVFP4 routed experts; the vision tower is left unread), with its
  `text_config` shape checked by routing;
- an NVFP4 latent KV cache in KV cache manager V2, the Python NIXL transceiver for disaggregated
  serving;
- DSpark speculative decoding (the drafter is part of the family, `dspark/`);
- programmatic dependent launch: the family's SM107 kernels launch with PDL as a constant
  (`ops/common/sm107_launch.py`), so routing declines a deployment whose workers see
  `TRTLLM_ENABLE_PDL` other than `1` (`llm_args.env_overrides` first, then the environment).

### MXFP4 on Rubin (`kimi_k3_mxfp4__sm_107__dep16`)

The MXFP4 checkpoint runs on sm_107 on one target. The target serves text only, as an
aggregated server or as either server of a disaggregated deployment. Routing admits only the
layout below for an MXFP4 checkpoint on sm_107 and declines all other deployments with `NoTarget`.
The target is off by default: set `modeling_v2: require` to use it.

The recipe:

- attention DP over 16 ranks and MoE EP16 (MoE TP1), `moe_config.backend` `TRTLLM` or unset;
- the MXFP4 checkpoint as stored (compressed-tensors `mxfp4-pack-quantized` routed experts, which
  the loader packs into the TRTLLM-Gen W4A8_MXFP4_MXFP8 layout); the vision tower is left unread;
- a BF16 latent KV cache in KV cache manager V2 with 64 tokens per block and no block reuse, and
  the Python NIXL transceiver for disaggregated serving;
- no speculative decoding, no CUDA graph in prefill, PDL on as for the NVFP4 targets.

Fine-grained sync (FGS) overlaps adjacent decode kernels of the KDA, MLA, attention-residual mix
and MoE chains. A consumer kernel starts before its producer ends and reads each input chunk
when the producer has written it. The producer arms its output slot with BF16 `-0.0` and never
stores `-0.0`. The consumer waits on that sentinel with a TMA validity check or a software poll.
`fgs.py` holds the edges, their row windows and the slot re-arm order. Prefill does not use FGS.

`TRTLLM_KIMI_K3_FGS` (default `1`) is the one switch of this target. Routing reads it
(`llm_args.env_overrides` first, then the environment) and gives it to the core in
`model_config.extra_attrs`. Set it to `0` to run the same kernels without FGS edges, for an A/B
measurement or to isolate a correctness problem. Routing declines other values.

Unlike the NVFP4 targets, this target keeps its blocks, kernels and OpWrappers in its own
directory: `mla.py`, `moe.py`, `fgs.py`, `kv_cache.py`, `kernels/<kind>/` and `ops/<kind>/`. It
uses the family ops for KDA prefill, the norms and the dense MLP.

### Code layout

- A specialized target directory holds `__init__.py`, `modeling.py` and `weights.py`, nothing
  else. `modeling.py` starts with the target's constants (`K3Sm107Constants`, `CONSTANTS`), then
  the text config, the blocks (attention residual, KDA, MLA, MoE runtime), and the core and the
  shell with the engine hooks. `weights.py` holds the weight table and its transforms. The two
  helix8 targets each carry their own copy of the helix8 model.
- The ultra-low-latency target (`helix16_moetp16ep1`) has the same three files. Its constants
  are its feature profile (`ops/common/k3_ull_features.py`, `K3Features`). Its kernels and
  OpWrappers are in the family directories, named `*_ull.py` where a family file of the same name
  differs; its runtime pieces are `ops/common/k3_ull_runtime.py` (the step shell and `device_copy.CopyPlan`
  with one-launch `kernels/k3r_step/copy_plan_prologue.py`),
  `ops/cache/k3_ull_cache_manager.py` and `ops/cache/k3_ull_kda_checkpoints.py` (its KV cache
  manager and KDA checkpoints) and `ops/attention/k3_ull_helix_tail_workspace.py`; its specialized
  decode kernels live under `kernels/k3r_*/ull/` and `kernels/k3r_comm/`, with
  source and local changes recorded in `kernels/SOURCE.json`.
- The targets share code only through the family directories:
  - `kernels/<kind>/`: the kernels. The SM107 ones are `k3r_*`; `k3_*` are the sm_100 targets'.
  - `ops/<kind>/`: their OpWrappers and the runtime pieces several targets and the drafter use
    (the SM107 linear, norm, embedding, MLP, short-conv and all-reduce layers, `sm107_*.py`), and
    `ops/cache/k3_sm107_cache_manager.py`, the KV cache manager the SM107 targets declare
    through `RuntimeHooks.kv_cache_manager_cls`.
  - `common/` (layout-independent glue, the KDA step metadata) and `dspark/` (the drafter).
- Kernels register their torch ops (`torch.library`), as the generic native-code guide describes;
  OpWrappers in `ops/` call them.

### Environment

Constants determine what the SM107 targets run. Engine-wide decisions the targets follow
(forced MNNVL all-reduce, the MNNVL test override) come from the engine's helpers
(`use_mnnvl_fabric_handle`, `MNNVLAllReduce.is_mnnvl`).
Of the code the SM107 targets use, `routing.py` reads the deployment's environment to decline
unsupported deployments. The ultra-low-latency target's step shell reads `CUDA_VISIBLE_DEVICES`
to map its CUDA device to a physical GPU index and choose a core from the worker's CPU affinity
mask. Set `TLLM_NUMA_AWARE_WORKER_AFFINITY=1` for the launcher to bind the worker to the GPU's
NUMA node. Set it to `0` to disable the ULL executor pin.
`routing.py` also reads `TRTLLM_KIMI_K3_FGS` for `kimi_k3_mxfp4__sm_107__dep16`.
`test_kimi_k3_no_env_switches.py` checks these exceptions.

### Log lines

Each rank logs, at INFO, the target it builds and its constants (the ultra-low-latency target:
its feature profile):

```
Kimi K3 SM107 constants: kimi_k3_<nvfp4|mxfp4>__sm_107__<layout> (<n>): <field>=<value>, ...
```

### Gates

- **Unit tests** under `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/`, by the code they
  cover; the single-GPU ones run in the GR100 stage, the CPU ones in `l0_cpu`.
- **Multi-node disaggregated perf.** QA runs 8k1k disaggregated deployments under
  `tests/scripts/perf/disaggregated/vr200_kimi-k3-nvfp4-dspark_8k1k_*.yaml` (context servers on
  `tp1`, generation on `dep16`, `helix8_moetp2ep4`, `helix8_moeep8`, or `helix16_moetp16ep1`),
  listed in `tests/integration/test_lists/qa/perf/llm_perf_multinode.yml`. These perf deployments set
  `TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS`, so their output is not an accuracy signal.
  GSM8K accuracy of the DEP16 and Helix16 ULL deployments is covered by
  `vr200_kimi-k3-nvfp4-dspark_accuracy_gsm8k_ctx16_dwdp16_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml`
  and
  `vr200_kimi-k3-nvfp4-dspark_accuracy_gsm8k_ctx12_dwdp12_gen1_helix16_moetp16ep1_eplb0_dspark7_ccb-NIXL.yaml`
  in the same list: both drop that variable, run only lm_eval (`only_run_accuracy: true`), and QA
  grades the score against `metadata.accuracy.datasets`. The five SM107 targets stay in
  `_WAIVED_ACCURACY_TARGETS` in `test_modeling_v2_ci_selection.py` because no CI stage runs their
  standalone ModelingV2 accuracy tests.
