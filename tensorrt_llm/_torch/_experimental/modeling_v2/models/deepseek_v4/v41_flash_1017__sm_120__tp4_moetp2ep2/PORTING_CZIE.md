<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Port of the cz-inference-engine DeepSeek-V4.1 work (c8 / c32 / c128)

This target was tuned on TensorRT-LLM for c1/c2/c4. Most decode fast paths stop at M <= 8, and the
CUDA graphs are captured at 1/2/4/8. The higher-concurrency work then moved to cz-inference-engine
(czie), a small engine built for fast iteration. On the 32k-cached-prefix, 2k-unique, 256-output
workload at TP4 on four RTX PRO 6000, czie main 217fcdc4 serves:

| | c8 | c32 | c128 |
|---|---|---|---|
| TPOT (ms) | 8.45 | 19.4 | 44.4 |
| TTFT (s) | 0.49 | 1.45 | 5.52 |

GSM8K-200 is 197/200. (The first port, from czie 04989526, served 9.57 / 20.2 / 48.2 ms TPOT.)

This file records how that work comes back into this target. Kernels are grafted op by op behind
gates that fall back to the existing path. czie's engine-level features (scheduler, admission,
step composition) are listed, not ported.

Batch ranges: every TensorRT-LLM fast path at M <= 8 (the c1/c2/c4 tuning, the M = 8 graph) stays as it was.
The czie decode paths serve 9 <= M <= 128 (the 16 / 32 / 128 graphs); the czie prefill MoE serves
T * top_k > 2048. Routed MoE calls of 129..341 rows keep CUTLASS `fused_moe`.

The source is czie commit 217fcdc4, the final main of the c8/c32/c128 optimization run (`czeo-dsv41`,
session 9, 2026-12-01). The first port took 04989526; the second pass added the kernel landings since
then (see "Second pass"). Kernel provenance is in each ported file's header.

## What is ported, and where

| Area | czie source | Here | Replaces / extends |
|---|---|---|---|
| Routed MoE, decode (9 <= T <= 128) | `kernels/moe_fp4_decode_persist.py`, `moe_pairs.py`, `moe_pdl.py`, route/reduce | `ops/moe/` | FlashInfer SM12x fc12 chain (M 9..32) and CUTLASS `fused_moe` (M 33..128, incl. the c128 decode graph) |
| Routed MoE, prefill (T >= 342) | `kernels/moe_fp4_mx.py`, `moe_fp4_native*.cu` | `ops/moe/`, `csrc/` | CUTLASS `fused_moe` |
| Router | gate `bf16_f32out`, `gate_route.py` | `ops/moe/` | `dsv3_router_gemm` + `gate_forward` at 9..128 |
| Shared expert TP split | `kernels/shared_tp.py` | `ops/moe/` | full shard x 0.5 (9..128; the block split keeps M <= 8) |
| Dense FP8 / BF16 linears, M <= 128 | `linear_fp8_smallm.py`, `linear_epi.py`, `linear_bf16_smallm.py`, `wo_a_smallm.py`, `kv_prologue.py`, `attn_prologue.py`, mid-M arms | `ops/linear/` | b12x / CUTLASS MXFP8 above M = 8 |
| Decode collectives over CUDA IPC | `ipc_ar.cu`, `ipc_bf16.cu`, `ipc_proto.cuh` | `ops/comm/`, `csrc/` | BF16 one-shot / NCCL all-reduce in decode graphs |
| Indexer | row-parallel scoring over packed FP4 keys, `index_select.cu` | `ops/indexer/`, `csrc/` | all four ranks scoring every row (DeepGEMM + CuTe top-k) |
| Hyper-connection boundaries | `hc.py`, `boundary.py`, `hc_split.py`, `stream.py` | `ops/mhc/` (new files) | `mhc_fused_hc` at 9..128 |
| Engram, L2 prefetch | `engram.py` onepass gate, `l2_prefetch.py` | `ops/engram/`, `ops/prefetch/` | where they fit this target's head-sharded Engram |

Each area has an integration note next to its code (`ops/<area>/INTEGRATION*.md`) with entry
points, gates, weight preparation, graph-capture needs and the numerics class. Classes:
- *exact*: bitwise;
- *reordered*: FP32 summation order only;
- *precision*: an added or moved rounding.

## Wiring

Every hook asks its port first and keeps the existing code when the port returns None. Gates are shapes,
dtypes, capture state and process-wide setup only, so every TP rank takes the same branch.

| Hook | Where | Gate | Fallback |
|---|---|---|---|
| IPC init + self-check | `modeling.py` `DeepseekV41ForCausalLM._prepare_czie_ports` | TP 2/4/8, single node, no attention DP, P2P on every rank, library carries the ops | route off: every entry returns None |
| `note_forward()` | top of `DeepseekV41Model.forward` | (records the capture stream of a decode-graph forward) | n/a |
| wo_b combine | `DeepseekV41DecoderLayer.forward` (`_split_attn_combine`): `o_b_proj.reduce_output = False`, then `ipc_combine(y, "attn")` | 9..128 rows, IPC ready or L2 sites active, plain `o_b_proj` all-reduce | `o_b_proj.all_reduce(y)` |
| Decode MoE (router, routed, shared split) | `_v4.py` `DeepseekV4MoE._czie_decode_partial`, first thing in `forward` | `prepare_czie_decode` ran (SM120, TP4, W4A8 CUTLASS leaf, FP8 GatedMLP, uniform clamp, no EPLB), BF16 contiguous [9..128, H], no FP4 input / image mask / K1 fold, `decode.available` and `shared_tp.supported` | the existing forward (FlashInfer / CUTLASS, GatedMLP) |
| MoE combine | `DeepseekV4MoE._combine_partial` | 9..128 rows, plain all-reduce params; FP32 partial from the decode MoE (czie branches 174 + 327) or the BF16 `shared + routed` | `bf16(partial)` + `self.allreduce(..., final_all_reduce_params)` |
| Prefill MoE | `DeepseekV4MoE.compute_routed_output` | `takes_prefill` (T * top_k > 2048, layer gate), no FP4 input / image mask / DP | `self.experts(...)` (CUTLASS) |
| Attention projections | `attention/csa2_module.py` `_project_inputs` / `_project_output` | M 9..128, native MXFP8, rows seen eagerly when capturing | low-M chain / existing GEMMs |
| Indexer BF16 GEMVs | `csa2_module.py` `_prepare_global` / `_prepare_auxiliary` | M 9..16 at (32, 5120) / (128, 512) | `small_n_linear` |
| Shared expert (dense) | `DeepseekV4MoE.forward` `_compute_shared_output` | M 9..128, BF16 input (only reached when the decode MoE hook declines) | `GatedMLP` |
| mHC boundary | `DeepseekV41DecoderLayer._mhc_boundary` (after the M <= 8 split) | `_CZIE_BOUNDARY`, 9..128 rows, no K1 deferral, weight split cached | `mHC.fused_hc_lagged` |
| mHC resolved entry | `DeepseekV41DecoderLayer.forward` (`pre_mapping_lagged` branch) | same | `pre_mapping_lagged` |
| Final collapse | `DeepseekV41Model._finalize_hc_state` | 9..128 rows (deferred state: `post_collapse`; else `final_collapse`) | `mhc_final_collapse` (M <= 8) / `mHC.collapse` |
| Engram gate | `DeepseekV41Engram.forward` | `_CZIE_ENGRAM_GATE`, 9..128 rows, no GB300 norm product | `engram_gate` |
| Engram decode hash | shared `EngramHashProvider.decode_hash_hook` = `ops/engram/engram_hash.AllLayersDecodeHashHook` | two or more Engram layers; stacked outputs set up eagerly | the per-layer launches |
| Row-parallel indexer, decode | shared `csa2/indexer.py` `sparse_attn_indexer` via `CSA2Params.indexer_override` = `ops/indexer/rowpar.RowParIndexerOverride` (set in `DeepseekV41Attention.__init__`, SM120, no attention DP) | 9..128 decode rows, exact radix TopK, no GVR prior, fused key geometry, native select op | the SM120 split decode (consumers of row-sharded candidates raise instead) |
| BF16-score indexer, prefill | shared `csa2/indexer.py` `forward_prepared` via the same override | prefill tile on a shared prefix, no sparse indices / GVR prior, not the short-sequence skip | the stock chunk path |
| L2 prefetch sites | `DeepseekV41Model.forward` (`begin` / `join`), decoder layer (site A), `DeepseekV4MoE` (site M, routing record) | captured pure decode, 9..128 rows, TP > 1 | no prefetch |

Shared files touched (minimal, default-off hooks): `attention/backends/sparse/csa2/params.py` (`indexer_override`
field, default None, excluded from equality), `attention/backends/sparse/csa2/indexer.py` (two calls into the
override when set), `modules/engram/engram.py` (`decode_hash_hook`, default None). None of them imports target code.

## Warm-up before capture

`DeepseekV41ForCausalLM.post_load_weights` (before the KV-cache budget and any capture) calls
`_prepare_czie_ports`, in this order:
1. IPC collectives (collective over TP, eager self-check on every rank);
2. the routed backend's and the shared GatedMLP's `transform_weights` (idempotent; the loader runs this model's
   `post_load_weights` before its submodules');
3. per MoE layer: routed-expert weight / scale views (no copy) + native TMA descriptors (`prepare_czie_prefill`),
   then one prefill warmup (`warmup_routed_moe_prefill`, shared by every layer);
4. per layer: `ops/linear` attention projections and dense shared expert (each warms M 9/16/17/32/33/128),
   then `linear_bf16_smallm.warm`;
5. per MoE layer: `prepare_czie_decode` (decode MoE, router, gate-route fold, shared-expert split) warmed at the
   graph sizes in 9..128 (`ModelConfig.cuda_graph_batch_sizes`, i.e. `cuda_graph_config.batch_sizes`; the served
   default `(1, 2, 4, 8, 16, 32, 128)` when the engine lists none);
6. mHC: `czie_hc_mixes.prepare` per weight, `czie_boundary.warm`, `warm_hc_mixes` at the same sizes;
7. L2 prefetch tables and stream (`L2PrefetchSites.build`).
The row-parallel indexer needs the KV pages, so it warms on its first eager decode call per index-page owner
(`warmup_decode` for `ceil(b / tp)` of every graph size in 9..128); the CUDA-graph runner's eager warmup run at
each batch size makes that call before capturing.

## Costs and follow-ups

- **Routed-expert scales: read in place, no copy.** czie's kernels read raw `[E, N, K/32]` UE8M0 scales;
  TensorRT-LLM stores each expert's scales 128x4-swizzled (`block_scale_interleave`). The first port kept one raw
  copy per MoE layer and rank (101.25 MiB, ~4.3 GiB per rank over the model: weights 81.3 GiB per rank vs 77.0 GiB
  before the port on the GPU run, and the server ran out of memory at startup with `max_batch_size` 128). Every
  routed-MoE port now addresses the swizzled bytes directly (`ops/moe/weights.py` module note): the Triton decode
  and prefill kernels through `helpers.sf_off` / `sf_blk` + `sf_kstep`, the native prefill kernels through
  `sf128x4Word` (one 4-byte word per weight row and K step, `+ kt * 512`). The same scale bytes reach every MMA, so
  outputs are bitwise the raw-copy path's (tests: decode persist / pairs raw == swizzled, prefill every bucket raw
  == swizzled, Triton and native; CPU: the addressing inverts TensorRT-LLM's swizzle). Weights per rank are back to
  the pre-port ~77 GiB; the operands are views (`RoutedExpertWeights.from_module`, `MoeFp4Weights`). The access
  pattern differs from what czie measured (scale words 16 B apart within a 32-row group instead of K/32 B apart:
  fewer sectors per warp, but unmeasured): check decode / prefill MoE times in the first GPU sweep.
- **FlashInfer decode chain: scales read in place, no copy.** The SM12x FlashInfer chain (the M <= 8 decode graphs
  and its captured-prefill use) kept its own re-laid scale copy of the same size (FlashInfer's (E, K/128, rows)
  int32 packs, 101.25 MiB per MoE layer and rank, ~4.3 GiB per rank, which kept the c128 KV cache from fitting).
  Its kernels (in-tree fc1 split-K and fused fc1+fc2, FlashInfer's fc1 32/64-row tiles and fc2_finalize) now take
  TensorRT-LLM's swizzled tensors:
  `_torch/moe/fused_moe/cutlass/sm12x_mxfp8_mxfp4/sf128x4*` give the kernels' SF config the swizzle as the gmem
  layout (((32, 4), rows / 128), K / 128, E) : (((4, 1), K), 128, rows * K / 128) in int32 words and a smem ring
  in the same 128-word order, so each 128-row TMA box is one contiguous 512-byte copy and every MMA reads the same
  4-byte scale word as from the copy (tests: bitwise == the FlashInfer-layout path for fc1 / fc2 / fused at
  M 1, 2, 4, 8 and two prefill tile pairs; CPU: the layout equals get_sf_out_offset_128x4).
  `Sm12xW4a8DecodeState.extra_bytes` is 0; weights per rank drop by those ~4.3 GiB (77.3 -> ~73 GiB, unmeasured).
- mHC coefficient weight split: `[3, 20480, 32]` BF16 per weight, about 0.31 GB per rank for 40 layers.
- IPC slabs: two of about 8-10 MiB per rank. Counter pool: one 2 MiB pool per device (`ops/common/counters.py`,
  also used by `ops/linear`).
- Not wired yet: the T = 8 pair-reduce fold (`ipc_moe_pair_combine`, czie serves it at 8 rows only; M = 8 stays
  on TensorRT-LLM), the IPC one-owner sum / all-gather at the Engram combine sites, the KV-row L2 prefetch,
  `tail_moe_graph`'s 128-row window on the IPC route, the final layer's deferred post update (`post_collapse`
  is wired but the last layer still resolves its stream), the prefill FlashInfer arms (`mm_arms.mm`).
- Untuned shapes: the dense shared expert ((1152, 5120) / (5120, 1152)) and index_wq_b at M 17..32 run the
  split-K kernel's default config; FlashInfer 0.7.2 drops every `b12x_fixed` arm (sha gate).

## Precision-class changes

czie shipped four precision-class changes, each with an off switch there. Ported ones keep their
class and are named in their area note.

| czie branch | Change | Evidence in czie | Here |
|---|---|---|---|
| 103 | eager MoE combine with a BF16 wire | rel_l2 at BF16 floor; GSM8K 194 vs 195 | not ported (needs a TP all-to-all) |
| 146 | TP2 x EP2 expert halves summed as FP32 partials | GSM8K 194 vs 195 | on: decode (`ops/moe/persist.py`, `pairs.py`) and prefill (`prefill_mx.py`) |
| 174 | shared expert split over the four ranks, FP32 w2 partials | closer to FP64 than the reference | on: `ops/moe/shared_tp.py`, 9..128 rows |
| 327 | decode MoE combine: FP32 partials rounded once to BF16 on the wire | GSM8K 197 = 197 | on: `ipc_combine(y, "moe")`, 9..128 rows |

The row-parallel indexer's BF16 score chain (`ops/indexer`, czie's served scores) is also a precision-class
change against this target's FP32 DeepGEMM logits; it is on for decode at 9..128 rows and for prefill tiles.

## Second pass: czie landings 04989526..217fcdc4

Session 9 of `czeo-dsv41` landed 13 branches after the first port (443 landed and was reverted). Kernel
landings that reach this target:

| czie branch | Change | Here | Serves | Numerics |
|---|---|---|---|---|
| 410 | Device routing as a 2-launch counting sort | `ops/moe/prefill_mx.py` `route_device_count` | prefill MoE (T * 6 > 2048) | exact |
| 447 | Persistent decode MoE TMA weight tiles up to captured T = 128 (was 32) | `ops/moe/persist.py` `TMA_MAX_T` | decode 33..128 | exact |
| 439 | BM = 32 split-K fold for the (576, 5120) shared-expert w1/w3 slice | `ops/linear/linear_fp8_smallm.py`, `linear_epi.py`, one line in `ops/moe/shared_tp.py` | shared expert at M 17..32 | exact |
| 430 | Warp-specialized MXFP8 GEMM (`czie_mxfp8_ws_mm`) | `csrc/czieMxfp8Ws*`, `ops/linear/mxfp8_ws.py`, `api.engram_wkv_prefill` | Engram WKV (25600, 6144) at eager prefill M 2049..2112 only | exact vs the CUTLASS / b12x arms |
| 404 | Compacted-candidate FP4 index scoring (`dsv41_index_scores_cand`) | `csrc/dsv41IndexCand*`, `ops/indexer/cand.py`, in `prefill_shared_select` | prefill indexer, prefix >= 28672 | exact (relies on the FP32 index weights being `bf16 * 2^-6`) |

Ported, not wired: 415 (router GEMM wave-tail split, `ops/moe/router.py`). The ported router serves decode
9..128 only; prefill routing is this target's `dsv3_router_gemm_op` / cuBLAS, and moving it to czie's kernel
would change routing numerics. czie measured the split only against its own kernel.

Not applicable:
- **421 (fused decode compressor pool):** `CSA2Compressor` already writes state, pool and BF16 latent in one
  native launch.
- **437 (indexer side-stream mode):** `csa2_module.py` already forks the compressor before `wq_a` and runs the
  indexer on main after the join, at every M and in graphs.

Engine-level (listed below): 400, 419, 423, 435. 445 is a sparse-attention change (below).

## Not ported: different KV-cache layout

**Sparse attention** (czie `sparse_attn_cluster.cu`, `sparse_attn_dsplit.cu`, Triton 1-pass and 3-launch).
- czie keeps dequantized BF16 rows: window ring `[S, 128, 512]` and `comp_kv` `[S, L/r+1, 512]`.
- This target keeps the packed pools: SWA FP8 at 528 B per row and main FP4 at 288 B per row. Cake
  decodes them in-kernel.
- Grafting czie's kernels would mean either re-laying out the KV cache or rewriting their loads for
  the packed rows. The ideas worth carrying into Cake are the 10-CTA cluster with DSMEM reductions at
  bucket <= 12 and the warp-private D-split for prefill. Both stay future work.
- Branch 445 (cluster sparse attention: L2 prefetch of the next call's KV rows before the PDL wait,
  relaxed barrier arrive) is a change to those same kernels, so it stays with them.

**Compressor fused writes** (`compress_decode.py`, `decode_index.py`). This target writes all rows in
one CuTe `QuantizeScatterKernel`. czie's `compress_pool` itself has no fast implementation.

## Not ported: engine-level features

These live in czie's scheduler, server and step composition. A modeling_v2 target does not own them;
each would need TensorRT-LLM scheduler or executor work.

| Feature | Settings in czie | Effect in czie | What it would take here |
|---|---|---|---|
| Admission coalescing (branch 369) | `admit-coalesce-ms 20`, `burst-active-seqs 2` | When a request wakes an idle engine, wait up to 20 ms so queued uncached prompt rows fill one step (8192 rows once 2+ sequences are active). c8 TPOT 10.03 -> 8.83 ms in its pair. | A capacity-scheduler policy that delays context admission while prompts are arriving |
| Riders exempt + tail fold | `riders-exempt`, `tail-fold 256` | Decode rows don't consume the prompt budget. A <= 256-row prompt tail folds into the current step so the next step replays a graph. | Scheduler token-budget rules |
| Burst data-parallel attention (`burst_dp.py`, branch 318 and follow-ups) | `>= 4` prompt pieces and `>= 2048` rows | Whole-head attention per rank on its rows; FP8-packed MoE input all-gather; all-to-all back. TTFT about 11% faster. | Attention-DP for prefill steps only, inside one TP group |
| Two-microbatch overlap (`tbo.py`) | `>= 2560` rows, second NCCL group | Overlaps two microbatches' attention and FFN on two streams. 4096-row steps about 18% faster. | Executor-level microbatching with a second communicator |
| Admission relay (`relay.py`) | always | Rank 0 sends prefix-shared prompt deltas; follower skew at c128 245 -> 12 ms | TRT-LLM broadcasts requests differently; measure before porting |
| Prefix snapshots every 1024 tokens | `DSV41_PREFIX_BLOCK 1024` | Model-side restore of comp_kv / index-K / window rows | KV block reuse already covers this here |
| Decode lookahead | `CZIE_PREPARE_AHEAD` | Launch graph N+1 from N's device tokens | Overlap scheduler covers part of this |
| Last-layer pruning on eager steps | `DSV41_PRUNE_LAST` | Last layer's post-attention work only on sampled rows | A model hook on context steps |
| Burst-DP follow-ups (branches 400, 419, 423, 435) | `DSV41_WO_A_PREFILL`, `DSV41_DP_GEMM_OVERLAP w`, `DSV41_BURST_DP_CE ag`, `DSV41_BURST_DP_CE_COMBINE 1d` | wo_a over all 8 groups on 2 side streams; independent FP8 GEMMs on side streams; MoE-input all-gather and combine as copy-engine pushes into IPC buffers. Burst steps 3-6 ms faster each. | Comes with burst-DP attention; 435's `boundary.py` / `moe_fp4_mx.py` changes are hooks only burst-DP sets |

## Serving at c8 / c32 / c128

The README's served config targets batch 8. For the czie workload, serve with:
- `max_batch_size: 128`;
- `cuda_graph_config: {batch_sizes: [1, 2, 4, 8, 16, 32, 64, 128], enable_padding: true}`.

The ported decode paths serve 9..128 rows and are warmed at those graph sizes before capture (see Warm-up).

## Verification (2026-12-02, commit 1a1f4527c)

Four RTX PRO 6000 (SM120), TP4 with MoE TP2 x EP2, the README's c8 / c32 / c128 block, `max_num_tokens` 8192,
KV fraction 0.5.

- **Unit tests:** the target's 248 pass; each new kernel is bitwise against its reference.
- **GSM8K:** full test split 1276 / 1319 (96.7%). czie's seeded 200 sample (seed 0) is 195 / 200, the same as
  czie 217fcdc measured with the same client on the same night. Both use czie's zero-shot client, token-id
  prompts and greedy decoding.
- **Needle retrieval:** held-out set at the workload shape, 24 / 24.

Serving: the 32k-cached-prefix / 2k-unique / 256-output workload on smc521ge-0051, alone on the node.
Mean over measured requests in ms:

| | c1 | c2 | c4 | c8 | c16 | c32 | c64 | c128 |
|---|---|---|---|---|---|---|---|---|
| TPOT | 4.88 | 5.97 | 7.28 | 10.02 | 14.07 | 22.37 | 35.25 | 63.84 |
| TTFT | 164 | 333 | 446 | 735 | 998 | 1328 | 2266 | 4688 |

Against the previous head (11-17, `max_batch_size` 16, EP4): c8 TPOT 12.53 -> 10.02 ms (20% faster), c16
20.88 -> 14.07 ms (33% faster). c32 and above queued at batch 16 there, so there is no comparable number.

Against czie 217fcdc (same workload, czie's own client, c8 / c32 / c128 TPOT 8.46 / 19.42 / 43.89 ms, TTFT
484 / 1462 / 5477 ms):
- TPOT is 18% / 15% / 45% slower.
- TTFT is slower at c8 and faster at c32 / c128.

The c128 gap is mostly czie's engine-level step composition (burst DP, admission coalescing, TBO; see
above), which a modeling_v2 target does not own.

Memory: the GPU run found three per-rank costs that this port removed:
- the czie ports' raw expert-scale copy (-4.3 GiB, now read swizzled in place);
- the SM12x FlashInfer chain's re-laid scale copy (-4.3 GiB, same);
- the shared CSA2 backend's per-layer, per-shape Cake decode scratch: 6.6 GiB at c32, now one bounded
  cache for all layers.

The CSA2 indexer's short-sequence select-all now runs in bounded row chunks. Weights are 73.4 GiB per rank.
