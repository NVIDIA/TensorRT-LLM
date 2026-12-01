<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# czie hyper-connection kernels: integration note

Source: cz-inference-engine 04989526, `recipes/deepseek_v41/kernels/{hc,boundary,hc_split,stream}.py`
and the hc side-stream wiring in `recipes/deepseek_v41/model.py` (`_hc_mixes_async`, `attn_half`,
`ffn_half`, `next_attn_norm`). Nothing here has run on a GPU. Existing files under `ops/mhc/` are
unchanged; the new files are `czie_*.py` plus `ops/common/counters.py`.

## What czie does differently

TensorRT-LLM's lagged boundary (`mHC.fused_hc_lagged`, `mhc_fused_hc`) does post update + coefficient
GEMM + Sinkhorn + lagged collapse + RMSNorm in two launches on one stream. Above M = 8 all of it
runs serially. At M <= 8 under capture, `fused_hc_lagged_split` runs K1 (the `layer_input` only) on
the main stream and the whole fused op again (K2) on the `MhcCoeffs` aux stream.

czie splits the same math along a different line:

- **Main stream, one launch** (`czie_boundary.boundary`): post update, then the stream `h` is
  stored. The BF16 lagged collapse and the RMSNorm then produce `layer_input`. `h` is never
  re-read.
- **hc side stream, two launches** (`czie_hc_mixes.hc_mixes_fused`): the coefficients of `h`:
  - front: one pass over `h`, 3-way BF16-split weight on tensor cores, K split 160 ways at decode;
  - tail: 16 lanes per token for RMS, sigmoid, softmax and 20 Sinkhorn passes.

  The side stream forks right after the boundary and joins before the next boundary reads
  `post` / `comb`. czie does this in captured decode up to T = 128.

So the side stream reads `h` once and does no post update and no `layer_input`. TensorRT-LLM's K2
re-does both. The main-stream boundary also writes `h`, which TensorRT-LLM's K1 does not.

## Files and entry points

| File | Entry point | Replaces |
|---|---|---|
| `czie_hc_mixes.py` | `hc_mixes_fused(h, fn, scale, base, norm_eps, iters, eps, post_mult=2.0, pdl=None)` -> `(pre [M,4], post [M,4], comb [M,4,4])` or None | the coefficient half of `mhc_fused_hc` |
| | `hc_mixes_for(mhc, h)` | the same, in `mHC`'s shapes (`[M,4,1]`, `[M,4,1]`, `[M,4,4]`) |
| | `prepare(fn)` | eager fill of the weight-split cache (required before capture) |
| `czie_boundary.py` | `boundary(x, residual, post, comb, pre_lag, norm_w, eps, prologue=0, a=None, arith=ARITH_TRT, trigger_first=False)` -> `(h, layer_input)` or None | the post-update + collapse + norm half |
| | `lagged_boundary(mhc, x_prev, residual_prev, post_prev, comb_prev, pre_mix, norm_w, norm_eps, aux_stream=None, events=None, ...)` -> `((residual_cur, pre_cur, post_cur, comb_cur, layer_input), join or None)` | `mHC.fused_hc_lagged` and `fused_hc_lagged_split` (same arguments and return contract) |
| | `lagged_pre(mhc, residual, pre_mix, norm_w, norm_eps, aux_stream=None, events=None)` -> `((pre_own, post, comb, layer_input), join or None)` | `mHC.pre_mapping_lagged(..., norm_weight=...)` |
| | `warm(device, hidden, eps)`, `warm_hc_mixes(device, hidden, sizes)` | eager JIT of the capture-only forms |
| `czie_stream.py` | `hc_post(...)` | `mHC.post_mapping` (bitwise with ARITH_TRT) |
| | `hc_pre_norm(h, mix, w, eps)` | `layer_input` of `pre_mapping_lagged` |
| | `post_collapse(x, residual, post, comb, pre)` -> `(h or None, out)` | `_resolve_hc_state` + `_finalize_hc_state` (bitwise) |
| | `final_collapse(x, pre_mix)` | `mhc_final_collapse` without its M <= 8 cap (bitwise `mHC.collapse`) |
| | `rmsnorm(x, w, eps)`, `rmsnorm_fp8_swz(x, w, eps)` | for the linear / attention-input port (q_norm -> MXFP8 wq_b); see below |
| `../common/counters.py` | `counters(device, n, tag)`, `ensure_pool(device)`, `counters_all_zero()` | int32 counter pool (none existed) |

Every entry point returns None for inputs it does not take. Callers then keep their current path.

## Numerical compatibility with TensorRT-LLM's mhc

Both engines implement the same reference math with the same constants:

- RMS eps: `norm_eps` = `rms_norm_eps`.
- `hc_eps` is used both for the pre offset and for the Sinkhorn eps. `mHC.eps` and `mHC.sinkhorn_eps` are both `hc_eps` in `_make_mhc`; `hc_mixes_for` refuses a module where they differ.
- Sinkhorn: `hc_sinkhorn_iters` iterations, ending on a column normalize.
- `post_mult` = 2.
- Layouts: `comb[t, src, dst]`, collapse with the *previous* sublayer's `pre`.

They are not bitwise identical. The table states where they differ. Numerics classes are as in
PORTING_CZIE.md.

| Quantity | TensorRT-LLM (`mhcKernels`, `--use_fast_math`) | czie port | Class vs TensorRT-LLM |
|---|---|---|---|
| stream `h` (`residual_cur`) | `post*x`, then `fmaf(comb[j][k], r_j, acc)` for j = 0..3, one BF16 round | ARITH_TRT: the same expressions | **exact** |
| | | ARITH_CZIE: `mul.rn` / `add.rn`, no FMA | reordered (rare 1-ulp BF16) |
| BF16 lagged collapse | `fma(pre_j, h_j, acc)` from 0 | ARITH_TRT: the same | **exact** |
| | | ARITH_CZIE: `((0+p0)+p1)+p2)+p3`, products rounded | reordered |
| `layer_input` (norm) | sum of squares in the tactic's thread/warp order; `rsqrt.approx(fma(ss, rcp.approx(D), eps))`; `bf16((x*r)*w)` | ARITH_TRT: same formula, Triton `tl.sum` tree (BLOCK 8192, 16 warps) | reordered: only `r` can differ by an ulp, so rare 1-ulp BF16 |
| pre / post / comb | FP32 FMA GEMM split-K (or TF32 MMA by tactic); `__expf`; multiply by approximate reciprocals; row sum `((a+b)+c)+d`, column sum `(a+b)+(c+d)` | 3-way BF16 split MMA with FP32 accumulation; libdevice `exp`; `div_rn`; row `(a+c)+(b+d)`, column `((a+b)+c)+d` | reordered + approximation: ~1e-6 rel on pre/post, ~1e-5 on comb, inside TensorRT-LLM's own reference tolerances (1e-4 / 1e-3) |
| final collapse | `mHC.collapse`: separate products, `((p0+p1)+p2)+p3` | `final_collapse` reuses `mhc_final_collapse`; `post_collapse` uses that order | **exact** |

`ARITH_TRT` is the default here. With it, swapping in the czie boundary leaves the residual stream
and the pre-norm collapse bitwise. Only the RMSNorm's sum order and the coefficients change. FP32
denormal intermediates are the one exception: mhcKernels flush them (FTZ), Triton does not. Values
of the stream's magnitude never produce them.

Use `ARITH_CZIE` to compare against czie bit for bit. `hc_mixes_fused` has only czie's arithmetic.
Its bitwise oracle in czie was the `triton` impl (cuBLAS hi/lo GEMV + torch ops), which is not
ported. `hc_mixes_reference` is the torch body, for tests.

## Call sites and replacement snippets

`T` = this target. Line numbers are `T/modeling.py` at this branch's head.

### 1. Boundaries: `_mhc_boundary` (modeling.py:660-692)

The current code:

```python
        if self._mhc_split_stream is not None:
            ev0, ev1 = self._mhc_split_events[which]
            split = mhc.fused_hc_lagged_split(
                ...
            if split is not None:
                return split
        outputs = mhc.fused_hc_lagged(
```

Insert the czie path after the split attempt. The M <= 8 split stays first: it carries K1 fold into
the router (M <= 2) and K1 trigger-first, both measured in this target. The czie path then covers
8 < M <= 128 in captured decode, and any M once measured:

```python
        from .ops.mhc import czie_boundary as _czb

        m = residual.reshape(-1, mhc.mult, mhc.hidden_size).shape[0]
        if _CZIE_BOUNDARY and 8 < m and not defer_k1:          # gate: decide after the c8/c32/c128 sweep
            ev = self._mhc_split_events[which] if self._mhc_split_events is not None else None
            hit = _czb.lagged_boundary(
                mhc, x_prev, residual, post_mix, comb_mix, pre, norm.weight, norm.variance_epsilon,
                aux_stream=self._mhc_split_stream, events=ev,
                trigger_first=which == 0,   # czie ships the split form's entry trigger on at both sites
            )
            if hit is not None:
                return hit
```

The callers need no change. `(residual, attn_pre, post_mix, comb_mix, layer_input), attn_join` at
:831 and the ffn boundary at :915 already treat `join` as optional and join it where they do now
(:881 after `self_attn`, :958 after the MoE). That is where czie joins too: right before the next
boundary reads `post` / `comb`.

`residual_cur` and `layer_input` are valid at once on the main stream. In TensorRT-LLM's split,
`residual_cur` comes from K2 and is valid only after the join. Nothing reads it earlier, so the
contract is a superset.

`_CZIE_BOUNDARY` is a module constant, not an environment variable.

### 2. Resolved entry: `pre_mapping_lagged` (modeling.py:842-847)

This covers layer 0, and every layer after Engram or a DSpark capture:

```python
            attn_pre, post_mix, comb_mix, layer_input = self.hc_attn.pre_mapping_lagged(
                residual, pre_mix, norm_weight=..., norm_eps=...)
```

becomes

```python
            hit = _czb.lagged_pre(self.hc_attn, residual, pre_mix, self.input_layernorm.weight,
                                  self.input_layernorm.variance_epsilon,
                                  aux_stream=self._mhc_split_stream,
                                  events=self._mhc_split_events[0] if self._mhc_split_events else None)
            if hit is not None:
                (attn_pre, post_mix, comb_mix, layer_input), attn_join = hit
            else:
                attn_pre, post_mix, comb_mix, layer_input = self.hc_attn.pre_mapping_lagged(...)
```

`attn_join` is then joined at :881 like the deferred case. Today that branch leaves `attn_join = None`.

### 3. Engram / DSpark resolve (modeling.py:764-769)

`self.hc_attn.post_mapping(...)` can become
`czie_stream.hc_post(hc_state.reduced_x_prev().reshape(B, H), residual, post.reshape(B, 4), comb.reshape(B, 4, 4))`.
With ARITH_TRT it is bitwise `mhcPostMappingKernel`. Grid (T, 5) at 4 warps; the CUDA kernel is
one CTA per token. Only worth it if measured.

### 4. Final collapse: `_finalize_hc_state` (modeling.py:1495-1511) and `_resolve_hc_state` (:1456-1466)

```python
        hc_state = self._resolve_hc_state(hc_state)
        if final_collapse_supported(hc_state.residual, hc_state.pre_mix):
            return mhc_final_collapse(hc_state.residual, hc_state.pre_mix)
        return mHC.collapse(hc_state.residual, hc_state.pre_mix)
```

becomes

```python
        from .ops.mhc import czie_stream as _czs
        if hc_state.is_deferred:
            b = hc_state.residual.shape[0]
            hit = _czs.post_collapse(hc_state.reduced_x_prev().reshape(b, -1), hc_state.residual,
                                     hc_state.post_mix.reshape(b, 4), hc_state.comb_mix.reshape(b, 4, 4),
                                     hc_state.pre_mix.reshape(b, 4))
            if hit is not None:
                return hit[1]
        hc_state = self._resolve_hc_state(hc_state)
        out = _czs.final_collapse(hc_state.residual, hc_state.pre_mix)   # any M, bitwise mHC.collapse
        return out if out is not None else mHC.collapse(hc_state.residual, hc_state.pre_mix)
```

`post_collapse` is bitwise `post_mapping` followed by `mHC.collapse`. It only pays off when the last
layer defers its `hc_ffn.post_mapping`. Today `post_load_weights` (:2653-2660) excludes the final
layer (`and next_layer is not None`); allow it when `_finalize_hc_state` takes this path. Every
other `_resolve_hc_state` caller keeps working, since the state stays an ordinary deferred `HCState`.

The final collapse has no norm: `DeepseekV4LogitsProcessor` applies `norm` after it.

### 5. Weight preparation and warmup (`post_load_weights`, before any capture)

```python
        from .ops.mhc import czie_boundary as _czb, czie_hc_mixes as _czm
        for layer in self._post_load_decoder_layers():
            _czm.prepare(layer.hc_attn.fn)
            _czm.prepare(layer.hc_ffn.fn)
        dev, hid = self.model.layers[0].hc_attn.fn.device, self.config.hidden_size
        _czb.warm(dev, hid, self.config.rms_norm_eps)                      # split / two-launch forms + counter pool
        _czb.warm_hc_mixes(dev, hid, sizes=cuda_graph_batch_sizes)         # e.g. (1, 2, 4, 8, 16, 32, 128)
```

`prepare` caches `[3, 20480, 32]` BF16 per weight: 3.9 MB per weight, ~0.31 GB for 40 layers x 2.
Drop TensorRT-LLM's `fn` copies only if nothing else reads them; `pre_mapping_lagged` and the C++
op still do. After an in-place weight reload, call `_czm.clear_cache()`, then `prepare` again.

## Side-stream and capture requirements

- **Aux stream.** Reuse `AuxStreamType.MhcCoeffs` (`self._mhc_split_stream`) and
  `self._mhc_split_events[which]`. One boundary's fork never overlaps the next one, because the
  join precedes the next boundary. czie used a dedicated hc stream, separate from its shared-expert
  and prefetch streams. Do not put the MoE shared expert on this stream.
- **When it forks.** `_side_ok` forks only when `aux_stream` and `events` are given, `do_multi_stream()`
  is on (TensorRT-LLM's capture/warmup switch) and 1 <= M <= 128. Otherwise everything runs on the
  current stream with the same kernels and the same bits.
- **Eager first.** `hc_mixes_fused` never fills its weight cache inside a capture.
  `lagged_boundary` / `lagged_pre` check the cache before launching anything and return None if it
  is missing.
- **No first JIT inside a capture.** The split-row and two-launch forms run only under capture, so
  the CUDA-graph runner's eager warmup never compiles them. Call `warm()`. Also `warm_hc_mixes()` at
  the graph batch sizes: the tail and front specialize on M (1 / multiple of 16 / other) and on the
  BM / S / NL classes.
- **Allocations** are `torch.empty` of shapes only. Outputs of the aux-stream launches are
  `record_stream`ed eagerly. Under capture they are left to the graph pool, like `maybe_execute_in_parallel_deferred_join`.
- **PDL.**
  - `hc_mixes_fused` (M <= 32): the front triggers at entry; the tail launches with the attribute
    and `griddepcontrol.wait` first (czie "hc_tail"). This follows TensorRT-LLM's `TRTLLM_ENABLE_PDL`
    switch (`get_env_enable_pdl`); no new variable.
  - Split boundary: an entry trigger only, never the attribute or a wait. Its predecessor is the
    all-reduce. Pass `trigger_first=True` when its PDL successor stages only constant weights
    before its own wait (czie: the wq_a / FFN GEMV), as idea 208 does for K1.
- **No torch.compile path.** These are plain Triton launches. The modeling path runs eagerly and
  under CUDA graphs, so no `fake_ops.py` entries are needed. Add them if a compiled region ever
  includes these calls.

## int32 counter pool

`ops/linear/counters.py` did not exist when this port finished, so the pool is
`ops/common/counters.py`. It is the same design as czie's `linear_fp8_smallm._counters`:

- one zeroed `[256, 2048]` int32 pool per device, allocated eagerly;
- rows keyed by (device, capturing, stream, tag);
- tagged regions of 8 rows;
- self-resetting protocol: acq_rel +1, the last arriver finishes and stores 0, no spin.

The split boundary takes T counters with tag `hc_split`.

State of the other ports at hand-off:
- `ops/moe/router.py` already takes its counters from `ops/common/counters.py`
  (`counters(dev, 2, "moe_route")`).
- `ops/linear/linear_fp8_smallm.py` keeps its own copy of the pool (`_counters`,
  `ensure_counter_pool`, `counters_all_zero`). It has the same signature and key scheme,
  `_counters(dev, n, tag)`, and `linear_epi`, `linear_bf16_smallm` and `wo_a_smallm` use it.

Done at integration: the linear module's three names now point at `ops.common.counters` (one pool per
device). The one-line form:

```python
from ..common.counters import counters as _counters, counters_all_zero, ensure_pool as ensure_counter_pool
```

With no pool during a capture, or a full pool, the split form degrades to the two-launch form.
The bits are the same.

## Interfaces to other ports

- **Shared-expert TP (`ops/moe/`, czie `shared_tp.boundary_f32`).** Reduce the FP32 routed +
  shared-slice partial, then call `boundary(y_fp32, residual, post, comb, pre_lag, norm_w, eps, prologue=1)`.
  For the BF16-wire sum (czie ideas 327 / 599), call it with `prologue=0` on the BF16 sum, or with
  `prologue=2, a=shared_bf16` for czie's form i.
- **IPC all-reduce (`ops/comm/`).** Its BF16 output is `x_prev` with `prologue=0`. A fused AR +
  boundary epilogue can reuse the jit pieces (`czie_stream._post_prologue`, `_post4`,
  `_collapse4`, `_norm_store`), as czie's split kernel was designed for.
- **Linear / attention-input port.** `rmsnorm_fp8_swz` is czie's q_norm with the MXFP8 activation
  quantize of wq_b fused in. Its scale rule is DeepSeek's UE8M0 `2^ceil(log2(max(amax, 1e-4)/448))`
  with RNE codes. Its layout is the 128x4-interleaved E8M0 layout, padded to 128 rows and 4 blocks.
  Check both against the consuming GEMM before wiring it.

## Not ported

- czie `hc_mixes` "triton" (bitwise oracle: cuBLAS hi/lo GEMVs + torch ops + lane Sinkhorn) and
  `sinkhorn4_serial`. Only the lane Sinkhorn (`sinkhorn4`) is kept, as a test hook.
- `boundary._overlap_rows` / `_launch_row_map`: eager split combines that run this rank's own rows
  while the in-place all-gather is in flight. They depend on czie's split combine (`combine.py`),
  which this target does not have.
- `hc_post_norm_parts` (burst-DP W-partial prologue): engine-level burst DP (PORTING_CZIE.md).
- The combine routes around the boundary: idea 528 `wob_peers`, idea 550 `wob_rowa2a`, idea 695
  `moe_pr_fold`, `ipc_ar.moe_bf16_sum`. These belong to the comm / MoE ports; they reach this
  boundary through `prologue` 0 / 1 / 2.
- `rmsnorm` / `hc_pre_norm` "exact" (3-launch, bitwise torch): a reference tool only.
- **Prologue (`kernels/prologue.py`: embed + hc_expand).** This target is already ahead.
  `embedding_gather_hc` (modules/embedding.py:82, called at _v4.py:3363) reads a replicated table
  in one launch and writes the 4-stream seed and the one-hot `pre_mix`. czie's embed is
  vocab-parallel: lookup, then an all-reduce, then `hc_expand`, which is 2 launches plus a
  collective. Skipped.
- Head extras: `greedy_from_shards` (argmax over vocab shards without gathering logits) is
  sampler-level. `DSV41_PRUNE_LAST` (the last layer's post-attention chain on sampled rows) is
  engine-level and listed in PORTING_CZIE.md.

## Tests

`tests/unittest/_torch/modeling_v2/models/deepseek_v4/v41_flash_1017__sm_120__tp4_moetp2ep2/test_modeling_v2_dsv41_czie_mhc.py`
(SM120-skipped):

- lane Sinkhorn bitwise torch;
- `hc_mixes_fused` vs czie's reference body and vs `pre_mapping_lagged`'s coefficients;
- the three boundary forms bitwise equal, counters back at zero;
- ARITH_TRT `h` bitwise `fused_hc_lagged`'s `residual_cur`, `layer_input` within rare 1-ulp;
- ARITH_CZIE `h` bitwise czie's torch `hc_post` for prologues 0 / 1 / 2;
- `post_collapse` / `final_collapse` bitwise;
- `lagged_boundary` with the side stream inside a CUDA graph equals the eager call;
- `rmsnorm_fp8_swz` y / codes / swizzled scales.

Still owed: graph-replay timing of `_mhc_boundary` at M = 8 / 16 / 32 / 128, czie path vs TensorRT-LLM's
fused op (and vs the K1/K2 split at M = 8), then GSM8K-200 with the gate on.
