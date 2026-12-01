<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# czie L2 prefetch: integration note

Source: cz-inference-engine 04989526:
- `kernels/l2_prefetch.py`;
- `recipes/deepseek_v41/model.py:724-932` (settings, buckets, streams) and `:2072-2266` (sites,
  tables, speculative experts, KV rows).

Nothing here has run on a GPU.

## Idea

In a captured decode step at TP > 1, every in-graph all-reduce moves only `[T, hidden]` and leaves
DRAM idle for its duration. A dedicated prefetch stream uses that window. It issues
`prefetch.global.L2` for the weights the main stream reads next. The kernels write nothing, so
every output is bitwise unchanged (class **exact**); only L2 hit rates change. The prefetch stream
joins the capture stream once, at the end of the forward.

czie measured, per layer:

| Configuration | Saved per layer |
|---|---|
| M = 8, all-reduce window W = 10 / 25 / 40 us | 11.9 / 14.3 / 15.1 us |
| M = 32, same W | 8.7 / 10.2 / 11.5 us |
| M = 128, 54.8 MB table, W = 75 us | 11.3 us |
| Speculative experts, b = 8, P = 3 | 5.5 us |
| Speculative experts, b = 32, P = 6 | 5.7 us |

## Files and entry points

| File | Entry point | What it does |
|---|---|---|
| `l2_prefetch.py` | `build_table(tensors, device)` / `prefetch(table, grid)` | weight tables in first-use order; 64 KB chunks; row-strided K slices as whole rows |
| | `prefetch_experts(rec, n_pairs, e0, first, P, second=())` | the P local experts most used by `rec` (int32 router ids, previous step), tie to the lower id; generalized to <= 4 + 2 per-expert tensors so the fused `w3_w1` layout fits |
| | `prefetch_rows(segments, grid)`, `rows_segment(pool, idx)`, `warm_rows(...)` | rows of a `[R, row_bytes]` pool by an int32 index list (idx < 0 skipped, clamped) |
| | `first_use_tensors(module, exclude)` | a module's CUDA params / buffers in registration order (table helper) |
| `sites.py` | `L2PrefetchSites(device, tp_size, top_k)`: `build(attn, gate, gate_shared, n_layers, experts)`, `begin(T, decode_only)`, `site_a(i, T, e0, shared_slice)`, `note_routing(i, ids)`, `site_m(i)`, `rows(segments)`, `join()` | czie's site policy and shipped constants |

Shipped constants, from czie's defaults:
- buckets `32,128:16`: prefetch at T <= 128, grid 16;
- speculative experts `4:0,8:3,31:0,32:6`: P = 3 at T 5..8, P = 6 at T = 32, first-stage weights only;
- KV rows at the T <= 32 bucket only (T 17..32);
- variant 0 (`prefetch.global.L2`).

**One implementation.** The linear port's table-only copy (`ops/linear/l2_prefetch.py`) was deleted at
integration; nothing imported it.

## Sites in this target

**Site A**, after layer i's wo_b GEMM and before its all-reduce: the router gate (+ bias), then the
speculative experts.
- `o_b_proj` reduces inside the Linear: attention/csa2_module.py:657 / :706,
  attention/sparse_output.py:67, attention/lowm_wo.py:174.
- The prefill AR pipeline already splits GEMM and all-reduce (modeling.py:851-873:
  `o_b.reduce_output = False`, then `o_b.all_reduce`). Do the same for captured decode when the
  sites are active:
  ```python
  o_b.reduce_output = False
  y = self.self_attn(..., all_reduce_params=AllReduceParams(enable_allreduce=False))
  o_b.reduce_output = True
  self._l2pf.site_a(self.layer_idx, y.shape[0], e0=first_local_expert_id)  # EP rank x local experts
  y = o_b.all_reduce(y, all_reduce_params=...)     # the call o_b_proj would have made
  ```
- If the attention port fuses GEMM + AR (`use_fused_gemm_allreduce`) or uses an IPC AR, call
  `site_a` before the AR launch inside that path instead.

**Site M**, after layer i's routed MoE and before the MoE all-reduce: layer i + 1's attention table
(Engram q / k weights first when i + 1 is an Engram layer), and the routing record.
- The all-reduce is `_v4.py:2571-2574`, `final_hidden_states = self.allreduce(...)` in
  `DeepseekV4MoE`. Call `sites.site_m(self.layer_idx)` right before it, under the same condition.
- The router ids for `note_routing` are inside `self.experts` (FusedMoE) here. The MoE port
  (`ops/moe/`, czie's route kernel) exposes them. Without them, run with `experts=None` and only
  the weight tables prefetch.

**Join.** Call `sites.join()` at the end of the model forward (before `_finalize_hc_state`) on every
path that called `begin()`. A capture must not end with the prefetch stream unjoined.

## Building the tables (eager, after `post_load_weights`, before any capture)

| Table | Tensors |
|---|---|
| `attn[j]` | `first_use_tensors(layers[j].self_attn)` (wq_a, wq_b, wkv, compressor, indexer, wo_a, wo_b and their scales, in registration order; check against the forward order). For an Engram layer, prepend `[engram.query_norm_weight, engram.key_norm_weight]`, plus the WKV weight / scale only when the projection is not precomputed. **Never the host tables** (`multi_head_embedding`: pinned host memory). |
| `gate[i]` | `[layers[i].mlp.gate.weight, layers[i].mlp.gate.e_score_correction_bias]` |
| `gate_shared[i]` | the same plus this rank's shared-expert slice, when the shared-expert TP split runs |
| `experts[i]` | the routed experts' first-stage tensors of this rank, each `[n_local, ...]` contiguous (e.g. `experts.w3_w1_weight`, `experts.w3_w1_weight_scale`). Verify the names and that dim 0 is the local expert. |

czie's table at T = 128 was 54.8 MB per rank for one layer's attention, prefetched while the MoE
all-reduce is the only other traffic. Check the L2 budget before widening the tables.

## Requirements

- Captured pure-decode steps at TP > 1 only. `begin()` checks `is_current_stream_capturing()`;
  eager steps, prefill and TP 1 never prefetch.
- The tables are device int64 lists of raw addresses. Rebuild them (`build`) if any listed tensor
  is reallocated (weight reload, a lazily built cache).
- One prefetch stream per model and device, separate from the MhcCoeffs, MoE-shared and Engram
  streams. No collective ever runs on it.
- `build()` compiles every launch class. `warm_rows` covers the KV row classes once the row sizes
  are known.

## Not ported

**KV row prefetch wiring (czie idea 529).** The kernel is ported and takes this target's packed
pools as uint8 `[R, 528]` (SWA FP8) / `[R, 288]` (main FP4) views. Two things are missing:
- the per-step flat row indices of layer i + 1's sparse-attention gather, which Cake computes
  inside its kernels;
- czie's split of site M's table around the rows (pre-attention entries, rows, then wo_a / wo_b).

Wire it in the attention port when it exposes the gather indices. czie gained 1.9-2.9 us of ~330
at T = 32 only.

## Tests

`tests/unittest/.../test_modeling_v2_dsv41_czie_engram_prefetch.py`: all three kernels run eagerly
and inside a CUDA graph, and leave every tensor unchanged. Still owed: a graph-replay A/B at
c8 / c32 / c128 with the sites wired.
