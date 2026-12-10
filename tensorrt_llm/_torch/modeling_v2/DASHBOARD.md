<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Modeling V2 Optimization Dashboard

Cross-model inventory of optimization techniques across all Modeling V2 implementations (`models/`), grouped into four categories and ranked by adoption score:

$$\text{Score} = \frac{\text{Models using it}}{\text{Total Models (13)}} + \frac{\text{Targets using it}}{\text{Total Targets (49)}}$$

**Inventory snapshot** (`models/`): **13 model families**, **49 target directories** (`models/<family>/<target>/modeling.py`, including the currently unrouted `inkling2/inkling_2_small_nvfp4__sm_103__tep4`; 12 families / 48 targets are routed via `routing.py`).

| Family | Targets |
|---|---:|
| `beam` | 1 |
| `deepseek_v3` | 1 |
| `deepseek_v41` | 3 |
| `glm5_next` | 4 |
| `glm_moe_dsa` | 4 |
| `gpt_oss` | 1 |
| `inkling2` | 1 |
| `kimi_k31` | 7 |
| `kimi_k3_vl` | 7 |
| `minimax_m3` | 11 |
| `mistral_large4` | 6 |
| `qwen3_5` | 1 |
| `qwen4_exp` | 2 |

---

## 1. Target Partitioning & Parallelism Strategies

| Rank | Optimization | Model Coverage | Target Coverage | Score |
|---:|---|---|---|---:|
| 1 | Specialized ModelCore partitioning (by topology / serving role) | 10/13 (76.9%) | 41/49 (83.7%) | 1.606 |
| 2 | Level-2 step dispatch (`PrefillTarget` / `DecodeTarget` classes) | 11/13 (84.6%) | 36/49 (73.5%) | 1.581 |
| 3 | `default` adaptive ModelCore (derived from `Mapping`) | 5/13 (38.5%) | 8/49 (16.3%) | 0.548 |
| 4 | Helix Context Parallelism (KV sharding & partial combine) | 2/13 (15.4%) | 6/49 (12.2%) | 0.276 |
| 5 | Pure IPC collectives without `torch.distributed` (`Tp2ctxIpcWorkspace`) | 1/13 (7.7%) | 2/49 (4.1%) | 0.118 |
| 6 | DWDP (context-server expert weight data parallelism) | 1/13 (7.7%) | 1/49 (2.0%) | 0.097 |
| 7 | Peer-memory one-sided exchange (`EngramAdpExchange`) | 1/13 (7.7%) | 1/49 (2.0%) | 0.097 |

### Implementation Differences

- **Target partitioning granularity**:
  - *Topology / role-specialized ModelCores* (`kimi_k3_vl`, `minimax_m3`, `glm_moe_dsa`, `deepseek_v41`, `mistral_large4`, `beam`, `inkling2`, `qwen3_5`, `kimi_k31` SM103/SM107, `glm5_next` TP4): separate directories per TP/TEP/DEP/Helix layout and per disaggregated role (`tp1`, `tp2ctx`, `dep2ctx`, `dep2`, `low_latency` vs. `high_throughput`).
  - *`default` adaptive ModelCores* (`deepseek_v3`, `gpt_oss`, `qwen4_exp`, `glm5_next/sm_100`, `kimi_k31/default`): derive head/expert sharding from `Mapping` at load time. `kimi_k31` and `glm5_next` combine both patterns—routing tuned deployments to specialized targets while falling back to `default` for general layouts.
- **Level-2 step dispatch**:
  - Most families split `PrefillTarget` and `DecodeTarget` classes to vary kernel selection and graphs per step; `glm5_next/glm_5_3_flash_fp8__sm_10x__tp4` goes further by running **sequence parallelism** in `PrefillTarget` (sharding rows across ranks for mHC and MLA) while keeping **full-row TP** in `DecodeTarget`.
  - `kimi_k3_vl` (5 SM107 targets) and `glm5_next/sm_100__default_mtp_fused` keep a single forward class and branch inline on `attn_metadata.num_contexts == 0`.
- **Helix Context Parallelism**:
  - `kimi_k3_vl` dedicates `helix8` and `helix16` targets using `HelixAllToAllNative` with DSpark.
  - `kimi_k31` shares `ops/attention/helix.py` across `helix8` and its two `default` targets, pairing Helix attention/Top-K merge with DFlash2 rejection sampling (`supports_helix_rejection_sampling=True`).

---

## 2. Kernel Optimizations (Fusion, Custom Dispatch, Megakernels, Streams & PDL)

| Rank | Optimization | Model Coverage | Target Coverage | Score |
|---:|---|---|---|---:|
| 1 | Norm / Residual / SSM / AttnRes fusion (`Add+RMSNorm`, GDN, mHC) | 11/13 (84.6%) | 43/49 (87.8%) | 1.724 |
| 2 | Attention preprocessing fusion (QKNorm + RoPE + KV / Index-K append) | 11/13 (84.6%) | 42/49 (85.7%) | 1.703 |
| 3 | Aux CUDA Stream (concurrency / SM isolation / PDL-preserving copy forks) | 10/13 (76.9%) | 42/49 (85.7%) | 1.626 |
| 4 | Programmatic Dependent Launch (PDL, explicit) | 9/13 (69.2%) | 43/49 (87.8%) | 1.570 |
| 5 | Row-count / token-bucket kernel dispatch | 9/13 (69.2%) | 41/49 (83.7%) | 1.529 |
| 6 | Epilogue pre-quantization fusion (Norm / Act / GEMM / Index-K -> FP8 / NVFP4) | 9/13 (69.2%) | 40/49 (81.6%) | 1.509 |
| 7 | Communication-compute fusion (AllReduce + Residual + Norm / mHC / Lamport) | 10/13 (76.9%) | 33/49 (67.3%) | 1.443 |
| 8 | MoE Finalize / Post-Attention multi-stage megakernels | 5/13 (38.5%) | 16/49 (32.7%) | 0.711 |
| 9 | Producer direct write to comm buffer (`AR_PUSH` / exchange push) | 4/13 (30.8%) | 18/49 (36.7%) | 0.675 |
| 10 | MegaMoE (`MEGAMOE_CUTEDSL` single-roundtrip all-to-all + experts) | 5/13 (38.5%) | 7/49 (14.3%) | 0.527 |
| 11 | Router + TopK + Quant fusion | 4/13 (30.8%) | 9/49 (18.4%) | 0.491 |
| 12 | Spec Step Fold (sampler scatter + next-step gather in forward tail) | 2/13 (15.4%) | 10/49 (20.4%) | 0.358 |
| 13 | Decode Prologue fusion (metadata prep + embedding / head selection) | 3/13 (23.1%) | 6/49 (12.2%) | 0.353 |
| 14 | Embedding + first RMSNorm fusion | 2/13 (15.4%) | 9/49 (18.4%) | 0.338 |
| 15 | Green Context SM partitioning (184 / 28 SM split) | 1/13 (7.7%) | 1/49 (2.0%) | 0.097 |
| 16 | Deferred Top-K Reduce + Co-Run Band | 1/13 (7.7%) | 1/49 (2.0%) | 0.097 |

### Implementation Differences

- **Epilogue pre-quantization hand-offs (4 distinct patterns)**:
  - *Global slot hand-off* (`minimax_m3` `m3_prequant.SLOT`): fused boundary/norm kernels write MXFP8 beside BF16 and register the slot keyed by the BF16 tensor; downstream `_linear` pops and consumes it without signature changes.
  - *Explicit `(quant, scale)` tuple returns* (`qwen4_exp` `hc_up_gate_mean_fp4`, `deepseek_v41` `csa2_rms_norm_mxfp8`, `qwen3_5` `gemma_add_rmsnorm_nvfp4` / `nvfp4GateUpSwigluSm120`): ops return quantized operands directly.
  - *Configurable GEMM epilogue* (`kimi_k3_vl` `k3_latent_fp8_gemm` `EPI_NVFP4`, `mistral_large4/sm_107__tp` `cute_dsl_fused_fp8_block_scale_linear`): switches output format per call site.
  - *Inline KV / Index-K cache quantization* (`mistral_large4` `cute_dsl_indexer_k_cache_update`, `qwen4_exp` `qsa_paged_kv_store_nvfp4`).
- **Multi-stage megakernels & `AR_PUSH`**:
  - `glm_moe_dsa` fuses post-attention `o_proj` + all-reduce + norm + router (`post_attention_hop`, `glmMegakernel`).
  - `minimax_m3` fuses routed MoE finalize + shared expert add + one-shot Lamport all-reduce + residual/RMSNorm + next QKV MXFP8 quantization (`m3_mc_finalize_allreduce_norm`, `tailGlueOp`, or `megamoe_topk_reduce_add_rmsnorm` on `m3_1/dep`).
  - `qwen4_exp/nvfp4` fuses grouped GEMM + finalize on `tp1` (`moe_fold`); `kimi_k3_vl/sm_100` and `kimi_k31/sm_107` fuse latent MoE reduce + norm; `kimi_k3_vl/sm_107`, `minimax_m3`, and `glm_moe_dsa/tp8` have GEMV/MoE producers push outputs straight into communication buffers (`ar_push`).
- **Aux CUDA Stream**:
  - `maybe_execute_in_parallel` (`multi_stream_utils.py`) is used by most families (`kimi_k31`, `glm5_next/sm_100`, `glm_moe_dsa/low_latency`, `minimax_m3`, `mistral_large4`, `qwen3_5` decode);
  - `kimi_k3_vl` uses split `fork` / delayed `join` (`sm107_streams.py`); `qwen3_5` prefill and `minimax_m3` `_m3_fc_fork` use raw CUDA events; `minimax_m3` also adds Green Context SM isolation (`se_side.py`) and a `cudaMemcpy2DAsync` capture fork (`m31_capture_fork.py`) to keep PDL edges intact.
- **PDL**:
  - *Hardcoded target constant* (`kimi_k3_vl` SM107 `USE_PDL = True`, enforced in `routing.py`);
  - *Runtime env gated* (`TRTLLM_ENABLE_PDL` / `get_env_enable_pdl` in `qwen4_exp`, `deepseek_v41`, `mistral_large4`, `glm5_next`, `qwen3_5`);
  - *Early trigger & pre-wait prefetch* (`qwen4_exp/bf16_gemv_pdl.py`, `qwen3_5/_gemma_add_rmsnorm_early_trigger.py`, `minimax_m3/idx_pdl.py`) and custom release policies to prevent collective deadlocks (`mistral_large4/_lamport.py`).
- **Row-count kernel dispatch**: `minimax_m3` enforces explicit row bands via `FAST_PATHS` + `FastPathUnavailable`; `qwen3_5` / `qwen4_exp` / `glm5_next(fp8)` / `mistral_large4` switch between GEMV, Marlin/split-K, W4A4, and one-shot/two-shot Lamport by row count; `glm5_next(nvfp4_tp4)` dispatches internally in C++ `StepProgram`.

---

## 3. Runtime Optimizations (Graphs, H2D, Custom KV Cache, Prefix Hit-Rate, Hooks & Speculation)

| Rank | Optimization | Model Coverage | Target Coverage | Score |
|---:|---|---|---|---:|
| 1 | Decode CUDA Graph (static capture + padding) | 11/13 (84.6%) | 44/49 (89.8%) | 1.744 |
| 2 | `RuntimeHooks` step-loop adoption (incl. `loop_on_execution_stream`, D2H/timing side streams, tactic merge) | 9/13 (69.2%) | 37/49 (75.5%) | 1.447 |
| 3 | Custom KV cache format & layout (manager subclasses / `extra_attrs` / cross-layer sharing / quantized pools) | 8/13 (61.5%) | 27/49 (55.1%) | 1.166 |
| 4 | Custom `SpecWorker` / worker-side draft pipeline | 5/13 (38.5%) | 31/49 (63.3%) | 1.017 |
| 5 | Breakable / Piecewise Prefill CUDA Graph | 5/13 (38.5%) | 20/49 (40.8%) | 0.793 |
| 6 | Warmup / build-time kernel prewarming (`prime` / `prewarm`) | 4/13 (30.8%) | 11/49 (22.4%) | 0.532 |
| 7 | Custom H2D — Legacy `StepInputPack` / `stage_decode_inputs` | 3/13 (23.1%) | 14/49 (28.6%) | 0.516 |
| 8 | `torch_mem_safety_margin` (reserve driver/IPC memory outside PyTorch cap) | 2/13 (15.4%) | 11/49 (22.4%) | 0.378 |
| 9 | Custom H2D — In-Graph `StepInputPack` & `EarlyCopy` | 1/13 (7.7%) | 7/49 (14.3%) | 0.220 |
| 10 | KV prefix reuse — `UnifiedDraftCacheMixin` (shared drafter cache reuse) | 1/13 (7.7%) | 7/49 (14.3%) | 0.220 |
| 11 | `ExecutorEvents` lifecycle hooks (post-warmup page retention / core pinning / hop checks) | 2/13 (15.4%) | 2/49 (4.1%) | 0.195 |
| 12 | Fused Speculative Decoding (`self.spec_worker = None` verify + draft in `forward`) | 1/13 (7.7%) | 2/49 (4.1%) | 0.118 |
| 13 | Host offload + `SCM_RIGHTS` multi-process FD sharing (`chunk_broker`) | 1/13 (7.7%) | 2/49 (4.1%) | 0.118 |
| 14 | Full-step native C++ `StepProgram` | 1/13 (7.7%) | 1/49 (2.0%) | 0.097 |
| 15 | KV prefix hit-rate — KDA midchunk snapshots + low eviction priority + `exact_context_demotion` | 1/13 (7.7%) | 1/49 (2.0%) | 0.097 |
| 16 | KV prefix reuse — `defer_gen_reuse_commit` (defer reuse commit past forward launch) | 1/13 (7.7%) | 1/49 (2.0%) | 0.097 |
| 17 | OS page-table retention (`host_page_retention`) | 1/13 (7.7%) | 1/49 (2.0%) | 0.097 |
| 18 | Custom H2D — `CopyPlan` (`device_copy.py`) | 0/13 (0.0%) | 0/49 (0.0%) | 0.000 |

### Implementation Differences

- **Custom H2D strategies (three generations in tree)**:
  - `deepseek_v41`: `RuntimeHooks.stage_decode_inputs=True` (private copy stream + per-call staging).
  - `minimax_m3`: full legacy `StepInputPack` stack (`pack_in_graph`, `pack_early_copy`, C++ `pack_prologue_op`, `pack_step_epoch`, `h2d_changed_span`) plus `MsaRuntimePolicy` metadata skip/view reuse.
  - `kimi_k3_vl/helix16`: custom `step_input_pack_factory=InputCommitPack` for single-kernel arena input commit.
  - `CopyPlan` (`tensorrt_llm/_torch/pyexecutor/device_copy.py`): implemented in `DecoderRunner` and `dwdp`, **0/49 Modeling V2 targets migrated yet**.
- **Custom KV Cache formats & prefix hit-rate optimizations**:
  - *Manager subclasses (`kv_cache_manager_cls`)*: `mistral_large4` (owner-only cross-layer sharing of 656B `fp8_ds_mla` latent pages), `kimi_k31` (`UnifiedDraftCacheMixin` unifying DFlash2 context KV into `KVCacheManagerV2` for prefix reuse and disagg transfer), `kimi_k3_vl/tp1` (`KimiK3Sm107Tp1CacheManager` taking mid-chunk KDA snapshots, lowering eviction priority for short prompts' recurrent pages, and enabling `exact_context_demotion=True`), `qwen3_5` (packing int16 codes + fp32 scales into an `int8` SSM pool), `inkling2` (conv window storage).
  - *Config / metadata overrides*: `glm5_next` (`extra_attrs["glm_kpool_index_state_dim"]=288` + `_SlotTablesMetadata` double-buffered pinned staging), `glm_moe_dsa/ht` and `qwen4_exp` (`supports_nvfp4_kv_cache=True`).
  - *Prefix reuse timing*: `minimax_m3_1/dep` uses `defer_gen_reuse_commit=True` to move radix-tree commit after forward launch; basic `KvCacheBlockReuse` is supported across targets except `kimi_k3_vl/sm_100` (which declares `@KvCacheBlockReuse.unsupported`).
- **Prefill CUDA Graph**:
  - `breakable` (`eager_on_graph`) only: `qwen4_exp`, `kimi_k3_vl` (6 targets), `glm_moe_dsa/ht`, `minimax_m3_1/tp2`.
  - Dual-pass shared `PassGraphPool` (largest-bucket-first capture): `deepseek_v41/dep2`.
  - `piecewise` (`torch.compile`) only with uncompiled decode (`use_fx_for_pcg_fallback=False`): `minimax_m3` `sm103_tp4`, `sm107_tp4`/`tp8`; both `breakable` and `piecewise` on `m3_1` `tp2ctx`/`dep2ctx`/`dep` and `m3_sm107_tp2`.
- **`RuntimeHooks` profiles**:
  - `minimax_m3`: full zero-bubble profile (`loop_on_execution_stream`, D2H side stream, one-event timing, `merge_tuned_tactics_across_ranks`, `late_compile_detect`, `first_content_emit_iters`, `runtime_hooks_compat.build` fallback);
  - `deepseek_v41`: ADP overhead reduction (`loop_on_execution_stream`, `prompts_to_owners`, `prioritize_decode_graphs`, `skip_adp_count_gather`, `skip_verify_row_gather`);
  - `glm_moe_dsa/sm_103__tp8` & `kimi_k3_vl/helix16`: use `ExecutorEvents` for OS-level `host_page_retention` / `post_moe_hop` checks or executor CPU-core pinning + Python GIL switch tuning.
- **Speculative Decoding**:
  - 31/49 targets customize `SpecWorker` subclasses (with `SpecStepFold`, vocab-parallel draft argmax, or `UnifiedDraftCacheMixin`).
  - Only `glm5_next` fuses speculation inside `ModelCore.forward` (`self.spec_worker = None`): `sm_100__default_mtp_fused` uses PyTorch (`Glm5NextMtpStep`), while `sm_10x__tp4` runs verify, in-kernel greedy/Gumbel-max sampling, and the 3-token MTP chain inside its C++ `StepProgram`, returning empty `logits`.

---

## 4. LoadBalance (DP LoadBalance & EP LoadBalance)

| Rank | Optimization | Model Coverage | Target Coverage | Score |
|---:|---|---|---|---:|
| 1 | **DP LoadBalance** (`kv_balanced_admission_planner`) | 2/13 (15.4%) | 8/49 (16.3%) | **0.317** |
| 2 | **EP LoadBalance** (Static / Online EPLB) | 2/13 (15.4%) | 2/49 (4.1%) | **0.195** |

### Implementation Differences

- **DP LoadBalance (Attention-DP admission planners)**:
  - **`kimi_k31` (all 7 targets via `K31CountFirstAdmission`)**: uses a **count-first** policy—caps each rank's post-admission KV within `1.1x` of the per-rank mean, then picks the rank with the **fewest active requests** (breaking ties by least KV), while supporting `candidate_groups` priority and longest-first placement when all candidates fit.
  - **`kimi_k3_vl/dep16` (`K3Dep16KvBalancedAdmission`)**: uses a fixed `WINDOW = 32` without `candidate_groups`, delegating directly to the engine's `plan_kv_balanced_admission` to balance **KV token load** across ranks (which also governs cross-rank KV prefix affinity).
- **EP LoadBalance (EPLB)**:
  - **`deepseek_v3/r1_0528_nvfp4__sm_10x__default`**: supports both **`static` and `online` EPLB** through shared `catalog/moe/eplb.py` (`EplbLayer.register` with `repeat_count` for MTP + `eplb_call` slot remapping).
  - **`deepseek_v41/flash_nvfp4__sm_103__dep`**: supports **`static` EPLB only** (and warmup placement) exclusively on its `MEGAMOE_CUTEDSL` path via `ops/moe/megamoe_placement.py`, while declining EPLB in `routing.py` for the TRTLLM-runner MoE path.
