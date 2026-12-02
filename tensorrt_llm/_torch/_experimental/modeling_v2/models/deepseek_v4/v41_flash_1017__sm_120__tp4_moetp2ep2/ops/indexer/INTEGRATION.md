<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Indexer: row-parallel FP4 scoring + exact radix select (from czie 04989526)

The source is cz-inference-engine `recipes/deepseek_v41`:
- `model.py`: `indexer_decode` (2654-2745), `_rowpar_decode_rows`, `indexer_rowpar` (2945-2972), `_index_topk`, `select_candidate_blocks`;
- `fast_ops.py`: `_index_paged_kernel` / `_index_scores_kernel` with `PACKED`;
- `kernels/fp4_rows.py`: `fp4_rows_tile`;
- `kernels/index_select.cu` / `.py`;
- from czie 217fcdc4 (idea 742, landing 404): `kernels/index_cand.cu` / `.py` and `model.py` `_prefill_scores`
  (see "Candidate prefill scoring" below).

The entry points are wired through `CSA2Params.indexer_override` (PORTING_CZIE.md, Wiring). Every entry point returns `None` when its gate fails, and then nothing has been launched or published.

## Files

| File | What |
|---|---|
| `csrc/dsv41IndexSelect.{h,cu}`, `csrc/dsv41IndexSelectOp.cpp` | `native_ops.dsv41_index_select(score, out, lens=None, positions=None, pos_row0=0, cluster=1, threads=512, pdl=False)`: czie's served v3 kernel (coarse pick, 512/1024 threads, 1/2/4/8-CTA clusters, PDL twin) plus its v1 global re-read kernel |
| `ops/indexer/scores.py` | Triton kernels. `paged_decode_scores`: in-place reads of the native index pages. `prefill_scores`: reads a gathered prefix. `unpack_index_rows` |
| `csrc/dsv41IndexCand.{h,cu}`, `csrc/dsv41IndexCandOp.cpp` | `native_ops.dsv41_index_scores_cand(q, k_data, k_scale, w, mask, out, nbc=512)`: czie's compacted-candidate prefill scorer (v2: 16-B staging, prmt sign-replicate decode, bf16x2 epilogue) over TensorRT-LLM's gathered prefix layout |
| `ops/indexer/select.py` | launch plan, gate, `index_select`, `warmup` |
| `ops/indexer/cand.py` | `prefill_candidate_scores` (gate `CAND_MIN_KEYS = 28672`, heads 8/16/32), `candidate_mask` |
| `ops/indexer/rowpar.py` | the entry points `rowpar_decode_select`, `prefill_shared_select` and `warmup_decode` |
| `ops/indexer/reference.py` | PyTorch references used by the tests |
| `ops/indexer/fakes.py` | fakes for `dsv41_index_select` and (when the library defines it) `dsv41_index_scores_cand`. Imported by `select.native_op()` / `cand.native_op()` and by `fake_ops.py` once `dsv41_index_select` exists |
| `tests/.../test_modeling_v2_dsv41_flash_indexer.py` | GPU-only tests against the references |

Build: the family CMake globs `*.cu` / `*.cpp` (`ARCHS 120f`). The select uses integer arithmetic only, so it needs no `--use_fast_math` and no `set_source_files_properties` entry. czie built it with `-O3 -use_fast_math`; that changes nothing in this kernel. The kernels need sm_90+ features (clusters, DSMEM, `griddepcontrol`) and are guarded on `__CUDA_ARCH__ >= 900`. The candidate scorer (czie built it with `-O3`, no fast math) uses explicit RN intrinsics (`__fadd_rn`, `cvt.rn`, `mul.rn.bf16x2`), so it needs no compile flag either; `mul.rn.bf16x2` is the sm_90+ feature it is guarded for. It is a plain `<<<>>>` launch with at most 28 KiB of dynamic shared memory (no attribute call, no PDL).

## What maps to what

| czie | here |
|---|---|
| index_k `[S, n, 80]` slots, 68 B used | native pages `[P, 64, 1, 68]` from `get_index_pages`: each page holds 64 x 64 code bytes, then 64 x 4 UE8M0 bytes. A logical position resolves through the owner page table: `slot = table[req, pos // page_size] * page_size + pos % page_size`, then `page = slot // 64`, `row = slot % 64`. This is `IndexKeyGatherKernel`'s mapping. Code rows are 64-B aligned, so the loads are 16-B vectors, as czie's 80-B pitch gave |
| BF16 `rope_qdq_fp4` query rows | the packed `index_q` (int8 [n, 32, 64] + UE8M0 [n, 32, 4]) decoded in-kernel to the same BF16 values. Prefill decodes the queries once to BF16 |
| `c_max` from host batch ints | decode width `max_positions` (`max_seq_len / ratio`, static for graphs). Columns at or past `visible[row]`, unmapped columns and holes score -inf. A tile with no valid column reads no keys, so the static width costs scoring time only for visible tiles |
| candidate gating (`DSV41_INDEXER_CAND_GATE`, a `[m, c_max]` mask) | candidate consumers score only the published candidate positions (`csa2_candidates[source]`, int32 `[count, cw]`, ascending, -1 tail). The select emits `positions[row][col]`. It picks the same set as czie's masked select (ties fall to the lowest column, which is also the lowest position) |
| `index_select` int64 output, -1 only where `col >= lens` | int32 output with a row stride. Ascending positions, then -1 for every selected -inf entry. This is the `finalize_selection_` contract |
| `_small_all_gather_rows("idx", ...)` int64 (mode-3 IPC) / NCCL int32 eager | `gather(local)` hook. The default is TRT-LLM `allgather(local, mapping, dim=0)` on int32 |

TRT-LLM facts confirmed:
- `index_wq_b` is `Linear(q_lora_rank, 32*128)` with no mapping or TP mode, so the full [4096, 1280] is on every rank (`attention/csa2_module.py:285`). `index_weights_proj` is full as well.
- The packed queries and FP32 weights cover every row on every rank.
- Row parallelism therefore needs no weight gather: the scoring and the select split by rows.

## Decode hook (`csa2/indexer.py`, `sparse_attn_indexer`)

The SM120 decode chain today, lines 1685-1696 and 1825-1856:

```python
        # SM120 has no paged decode indexer: score every decode row in one
        # split-key launch, then mask, select and finalize once for all rows.
        split_width = 0
        if paged is None and decode_start < count:
            split_width = candidates.shape[1] if candidates is not None else max_positions
        split_decode = (
            split_width > 0
            and (candidates is None or candidates.dtype in (torch.int32, torch.int64))
            and (split_width > self.index_topk or not self.options.skip_indexer_for_short_seqs)
            and self._split_decode_supported(q_fp8, q_scale)
            and fused_keys() is not None
        )
```

followed later by `if split_decode: ... gather_owner_index_keys(...) ... self.select_split_decode(...)`.

Replacement: run the row-parallel path first and skip `split_decode` when it ran. The override object is the integrator's choice. One option is a `CSA2Params` field the target sets (default `None` keeps stock), for example `indexer_override`, exposing `decode` = `ops.indexer.rowpar_decode_select` and `prefill` = `ops.indexer.prefill_shared_select`:

```python
        split_width = 0
        if paged is None and decode_start < count:
            split_width = candidates.shape[1] if candidates is not None else max_positions
        rowpar_decode = False
        override = getattr(self.options, "indexer_override", None)
        if (
            override is not None
            and split_width > 0
            and prior is None
            and self._plain_exact_decode_topk()
            and q_scale is not None
            and fused_keys() is not None
        ):
            pages, table, page_size, owner_positions = fused_keys()
            rowpar_decode = (
                override.decode(
                    q_fp8,
                    q_scale,
                    weights,
                    pages=pages,
                    table=table,
                    requests=metadata.csa2_token_requests,
                    visible=visible,
                    page_size=page_size,
                    max_positions=owner_positions,
                    top_k=self.index_topk,
                    row_start=decode_start,
                    row_end=count,
                    mapping=metadata.mapping,
                    candidates=candidates,
                    score_hook=score_hook,  # (scores, first, last): the candidate source's publication
                    out=logical,
                )
                is not None
            )
        split_decode = (
            not rowpar_decode
            and split_width > 0
            and ...  # unchanged
        )
```

In the chunk loop, the two `if not is_prefill and (paged is not None or split_decode):` lines (1726 and 1774) become `... or split_decode or rowpar_decode):`. The decode rows need no radix scratch when `rowpar_decode` is set (line 1804 keys on `split_decode`, so that already holds).

What the op needs from CSA2, all already in scope at that point:

| Argument | Source |
|---|---|
| `q_fp8`, `q_scale`, `weights` | full batch: int8 [count, 32, 64], UE8M0 [count, 32, 4] or int32 words, FP32 [count, 32] |
| `pages`, `table`, `page_size`, `max_positions` | `fused_keys()`: `get_index_pages(kv_source)`, `csa2_global_page_tables[owner]` (int32), `csa2_global_page_sizes[owner]`, `csa2_global_max_positions[owner]` |
| `requests` | `metadata.csa2_token_requests` (int64 [count]) |
| `visible` | `metadata.csa2_visible_lengths[layer_idx]` (int64 [count]) |
| `candidates` | `metadata.csa2_candidates[layer.candidate_source]`. Consumers only: int32 [count, cw], ascending, -1 tail (`_publish_candidates`) |
| `score_hook` | at the candidate source, the existing closure. It is called once per rank with that rank's own rows `[first, last)` as FP32 masked scores (BF16 values) |
| `mapping` | `metadata.mapping` (`tp_size`, `tp_rank`; attention-DP disables the split) |

**Candidate rows stay row-sharded**, as in czie. At the source layer each rank publishes candidates only for its own decode rows. Consumers on the same rank read only those rows, because the split depends on (b, tp, rank) only. This requires that, within a forward, either every indexer layer takes `override.decode` or none does. The gates depend on geometry only, so they agree across layers, but the integrator should decide once per forward (for example a metadata flag set at the candidate source) so that a consumer never falls back to `split_decode` over other ranks' unpublished (-1) rows. The alternative is to all-gather the published candidates too. That costs `m * cw * 4` B per rank (b=128, cw=16384: 2 MiB), so czie does not do it.

## Prefill hook (`forward_prepared`)

Insert before line 615 (`if candidate_columns is not None and score_hook is None and sparse_indices is None:`):

```python
        override = getattr(self.options, "indexer_override", None)
        if (
            override is not None
            and shared_columns
            and sparse_indices is None
            and logical_positions is not None
            and q_scale is not None
            and gvr_prior_indices is None
        ):
            done = override.prefill(
                q_data,
                q_scale,
                weights,
                k_data=k_data,
                k_scale=k_scale,
                logical_positions=logical_positions,
                visible=visible_lengths,
                out=output_indices,
                score_hook=score_hook,
                candidate_columns=candidate_columns,
            )
            if done is not None:
                return output_indices
```

This covers:
- the shared-prefix tiles (`shared_keys`), including the candidate source's prefill, where `score_hook` publishes from the BF16 scores;
- the dense candidate consumers (`load_dense`). Their candidate columns are gathered from the BF16 prefix scores, as `_select_candidate_columns` does from FP32.

The per-query candidate gathers (`candidate_tile`, at most 16 queries per tile) keep the stock path.

### Candidate prefill scoring (czie 217fcdc4, idea 742)

At a dense candidate consumer (`load_dense`: prefill, not graph mode, no hook, int candidates wider than top-k;
on SM120 DeepGEMM's sparse candidate logits are off, so this is the consumers' prefill route) `prefill_shared_select`
used to score the whole prefix and gather each row's candidate columns. From `cand.CAND_MIN_KEYS = 28672` prefix
columns it now calls `cand.prefill_candidate_scores` first:
1. `candidate_mask`: bool [n, C] (rows padded to 8 bytes): the row's candidate columns that are backed
   (`logical_positions >= 0`) and visible (`< visible[r]`). Out-of-range / -1 entries fall into a spare column.
2. `dsv41_index_scores_cand`: per row, 8-key blocks with no mask bit are written -inf without being read; the
   others are decoded and multiplied (czie's swap-AB mma.sync kernel), masked-off columns inside a live block -inf.
3. The gather and the select are unchanged.

The layouts map without a cache change. czie's index keys are 68-B rows (64 code bytes then 4 scale bytes, pitch
68 or 80). Here the gathered prefix (`gather_owner_index_keys`) is `[C, 64]` codes plus int32 `[C]` scale words. The
kernel stages each row's codes with four 16-B `cp.async` and its scale word with one 4-B `cp.async` into the same
80-B shared row czie used, so the decode, MMA and epilogue are czie's code unchanged. The candidate blocks are
`candidate_block_size = 8` positions aligned to multiples of 8, the kernel's block, so a row's live blocks are
exactly its 2048 candidate blocks (density 16384 / C).

Gate: `candidate_columns` given, no `score_hook`, C >= 28672, heads 8/16/32, the op in the library, Triton (the
queries are decoded to BF16 by the same `_unpack` launch `prefill_scores` uses). Otherwise the dense
`prefill_scores` runs as before. czie serves it from `c_end >= 28672` (`DSV41_IDX_PREFILL_CAND`, default on); its
stage-0 table (job 4996, H 32): 0.70x the dense Triton kernel at C 34816 for m 512..2048 (density 0.47);
1.2-1.4x at C 4096 / 17408 (density 0.75-0.94); crossover near C 24k. The dense kernel there is this port's
`prefill_scores` (same arithmetic and config). The mask costs four small launches and n * C bytes (n <= 512 rows
per tile: 16 MiB at C 32k), which czie's figures do not include. Not measured here.

Numerics: **exact** against the path it replaces. Every gathered column carries `prefill_scores`' bits; the
columns the gather never reads are -inf instead of their scores. The kernel multiplies by BF16 weights: this
target's FP32 index weights are `bf16(projection) * 2^-6` (`_index_weight_scale = 128^-0.5 * 32^-0.5`), so the cast
is exact, and the product of two BF16 values rounded once to BF16 equals the Triton kernel's FP32 product rounded
to BF16. If the weight scale ever stops being a power of two, that cast becomes a rounding: gate it off then.
The dot is an FP32 mma chain over K in ascending k16 steps, as `tl.dot`; both equal the exact sum whenever it fits
FP32 (czie checked its kernel bitwise against the Triton one on every case of its stage 0).

The prefill row split is TRT-LLM's own: `_run_csa2_chunks` splits prefill queries over the TP ranks and all-gathers from `indexer_q_split_threshold` queries on (`sparse_metadata_params.q_split_threshold`, default 8192). czie splits every prefill sequence (`DSV41_INDEXER_ROWPAR`). Matching that is a config change: lower the threshold. It is not code in this target.

## All-gather

`rowpar_decode_select` builds `local` [m, top_k] int32 (m = ceil(b / tp)) and all-gathers it to [tp * m, top_k] in rank order. It then copies rows `[:b]` into `out[decode_start:count]`. The first route that answers wins:
1. `gather(local)` if the caller passes one; it may return `None`.
2. `use_ipc=True` (the default): `ops/comm/ipc.py` `ipc_all_gather_rows(local, b, pdl=pdl)`. This is the collectives port's byte all-gather (czie `ipc_bf16.cu` mode 3, czie's decode choice), and it can be captured in graphs. It returns `None` before `init_ipc_collectives`, outside its `SMALL_BAND` of batches, or when the payload does not fit the slab. The payload is m * 2 KiB per rank (b=128: 64 KiB).
3. `tensorrt_llm._torch.distributed.ops.allgather(local, mapping, dim=0)`: NCCL with equal sizes and no host sync. NCCL all-gather can be captured, but verify that the TRT-LLM torch op records cleanly inside the decode graphs before relying on it there.

The route depends on shapes and process-wide setup only, so every rank picks the same one. `ops/comm/INTEGRATION.md` lists this site as "N/A". With this port it now applies, and it needs no change there. With `tp == 1` the select writes straight into `out`.

## Graph capture and warmup

- Every launch decision uses host ints from shapes (`plan(m, c)`, the gates). There are no device syncs.
- Scratch (`scores` [m, max_positions] BF16, `local`) comes from the graph pool. At `max_seq_len / 4 = 32768` and m = 32 that is 2 MiB.
- Triton compiles on first use, so call `warmup_decode(pages, table, page_size, max_positions, top_k, heads=32, rows=<ceil(b / tp) for every captured b>, candidate_width=<cw>)` once per owner before capture. It reads no keys (nothing is visible), compiles the dense and candidate variants, probes the e2m1 decode mode (`dec_mode`, a tiny eager check), and sets the select's shared-memory attribute for each class, plain and PDL.
- The row offset, the table rows and columns, and the request and visibility pointers are `do_not_specialize`. A different rank, batch or `csa2_visible_lengths[layer]` view therefore does not recompile inside a capture.
- Prefill is eager and compiles at the first prefill. `prefill_shared_select` on a small tile can warm it.
- `pdl=True` launches the select's PDL twin with the programmatic edge (it waits on `griddepcontrol` before reading). The Triton scoring kernel does not trigger early (czie's A1 trigger is not ported), so the gain is launch overlap only. The default is `False`.

## Numerics

Precision class: **precision** (moved roundings), czie's served arithmetic.
- Scores: `bf16(sum_h bf16(relu(bf16(q_h . k)) * w_h))`, summed in FP32 in head order. Today the SM120 path uses DeepGEMM `fp8_fp4_mqa_logits`, which keeps FP32 logits with no per-head BF16 rounding, and the CuTe top-k runs over those FP32 logits. The port therefore changes the scores themselves. Ties become more frequent, and they break toward the lowest column, which is the oldest position.
- The candidate source publishes block maxima of the BF16 scores, as czie's `select_candidate_blocks` does.
- Bitwise guarantees, enforced by the tests:
  - the select equals the radix rule (ATen's top-k set) on every launch class;
  - decode and prefill scores equal a PyTorch decode of the packed rows with czie's roundings whenever each dot's exact sum fits FP32. Products are exact; the tests use scales of 2^-2 to 2^2;
  - the candidate prefill scores equal that reference at every valid candidate column and are -inf elsewhere, and the consumer prefill route at C >= 28672 selects what the dense scores' gather selects.
- Row parallelism itself changes no bit here. Every rank already scores all 32 heads, and the split only partitions rows. czie's own rounding difference was against its head-split MP=1 indexer, which does not exist in this target.
- UE8M0 byte 0 decodes to scale 0.0 here (czie) and to 2^-127 in `quantization.unpack_rows`. The CSA2 writers never emit byte 0 (the amax is clamped at 6 * 2^-126).
- NaN scores (not produced by finite inputs) rank first under the radix map. `finalize_selection_` would drop them.

## Not ported

- The PDL trigger inside czie's paged scores kernel (idea 641 A1) and the select-to-all-gather PDL edge (A2). Only the select's PDL twin is here.
- czie's mask-gated dense candidate scoring over `c_max` columns. It is replaced by scoring the published candidate positions, which selects the same set over fewer columns.
- The side-stream indexer (`CZ_IDX_SIDE`: indexer on a second stream joined before the attention): engine step composition.
  czie 217fcdc4 (idea 741, landing 437) made it `auto`: mode 2 at T = 8, mode 1 elsewhere. Mode 2 forks only the
  compressor at x, before `wq_a`, at the KV sources and runs the indexer q-prep, scores, select and all-gather on
  the main stream after the join. `attention/csa2_module.py` already schedules it this way at every M:
  `_prepare_start` is recorded before `_project_inputs`, the aux stream (`AuxStreamType.MlaCompressor`, on in graph
  capture through `with_multi_stream(True)`) runs `_prepare_auxiliary` (the compressor, `index_wk` and
  `index_weights_proj`), and the main stream joins after the index-q projection, before the backend's cache writes
  and the indexer. Mode 1 (the indexer scores, select and all-gather on the side, beside `wq_b` and the prologue)
  would move `sparse_attn_indexer` out of the backend's forward, ahead of the cache writes it follows. That is a
  backend change, not a scheduling edit in `csa2_module.py`. Mode 2's index-only variant (`CZ_IDX_SIDE_IO=q`,
  q-prep on the side) has nothing to move here: `index_wq_b` is fused into the `wq_b||index_wq_b` GEMM. Stream
  placement changes no value (same kernels, same inputs), so there is no numerics change either way.
- `dsv41.compress_pool_slots` (czie 217fcdc4, landing 421: the decode compressor's two FP32 state gathers, ratio-2
  softmax pool and BF16 cast in one Triton launch). It fuses czie's own compressor chain. TensorRT-LLM's
  `CSA2Compressor` already runs the state store, the pool and the BF16 latent write in one native launch
  (`compressor_prefill_reduction`, paged FP32 state with its own page tables, online softmax) for prefill and
  decode, so the launches it removes do not exist here. Porting the kernel would mean re-addressing TensorRT-LLM's
  paged state, and would replace that kernel's softmax arithmetic with torch's (a numerics change against this
  target). Not applicable.
- The row split of the index-query projection. czie runs `wq_b`, RoPE and qdq on its m rows only; here `index_wq_b` is fused into the `wq_b||index_wq_b` GEMM on all rows, and at decode that GEMM is weight-bound.
- czie's v2 (non-coarse) select, its warp-aggregated pass 1 and `ISEL_TIMING`, none of which were served. Neither was `decode_index.py`: the CSA2 QuantizeScatter kernel already writes the rows.
- Wider select clusters (4 / 8 CTAs) for slices past the 88 KiB budget are new here and unmeasured. czie fell back to its v1 global kernel. Prefill decodes the queries to BF16 in a separate launch before scoring, and the decode kernel decodes them in-kernel. Neither layout has been benchmarked against DeepGEMM on this target. The launch configurations are czie's sweeps (decode BC 64 / 2 warps; prefill BM 32 / BN 128 / 4 warps, integer decode).
