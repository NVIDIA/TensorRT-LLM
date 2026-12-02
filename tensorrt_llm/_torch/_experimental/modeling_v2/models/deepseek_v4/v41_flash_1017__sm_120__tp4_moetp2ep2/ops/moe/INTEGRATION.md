<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Decode routed MoE, router and shared-expert TP split: integration

Port of the cz-inference-engine (czie) DeepSeek-V4.1 decode MoE at engine main 04989526 (plus landings 415 / 447 from main 217fcdc4, below): the router
(`gate 'bf16_f32out'`, the gate-route fold), the routed experts at decode sizes (`moe_experts 'auto'`:
`pairs` for T * 6 <= 47, `fp4_decode_persist` for 48 .. 2048 pairs) and the shared expert split over the four TP
ranks (`shared_tp`). Nothing is wired in yet; this note gives the hooks. Prefill-size routed MoE (T * 6 > 2048)
is the sibling port in `prefill*.py` (INTEGRATION_PREFILL.md); both share `weights.py` (views of TensorRT-LLM's
expert weights and swizzled scales, no copies) and `ops/common/counters.py`.

| File | From czie (recipes/deepseek_v41/...) | What |
|---|---|---|
| `router.py` | `kernels/ffn.py:259-421`, `kernels/gate_route.py`, `fast_ops.gate_bf16_f32out` | `gate_bf16`, `gate_route` |
| `route.py` | `kernels/moe_fp4_decode.py` (route_decode_q, decode_plan), `moe_fp4_mx.py` ('small' tiles, tile_fallback) | one-launch routing + activation quant |
| `persist.py` | `kernels/moe_fp4_decode_persist.py`, `moe_fp4.py` (`_pair_reduce_kernel`), `moe_pr_fold.py` (deferral only) | persistent w13 + SwiGLU + w2, pair reduce |
| `pairs.py` | `kernels/moe_pairs.py`, `quant_kernels.qdq_fp8` | expert-major GEMV path, T <= 7 |
| `decode.py` | `fast_ops.py:1203-1284` (moe_experts_auto, moe_auto_impl) | dispatch, pre-check, warm-up |
| `pdl.py` | `kernels/moe_pdl.py`, `kernels/pdl.py` | PDL edge table of the chain |
| `shared_tp.py` | `kernels/shared_tp.py` (+ `ops/linear` = the port of `linear_fp8_smallm.py` / `linear_epi.py`) | shared-expert column slice, FP32 partial |
| `combine.py` | (new) | `bf16(routed + shared)` for the existing BF16 all-reduce |
| `weights.py` | (new) | `RoutedExpertWeights`, `MoeFp4Weights` (prefill), `SharedTPWeights` load-time views; the 128x4 swizzle helpers |
| `helpers.py` | `quant_kernels.py`, `ffn.py`, `moe_fp4_mx.py` Triton helpers | + `sf_off` / `sf_blk` / `sf_kstep` (128x4-swizzled or raw scale address) |

Tests: `tests/unittest/_torch/modeling_v2/models/deepseek_v4/v41_flash_1017__sm_120__tp4_moetp2ep2/`
`test_modeling_v2_dsv41_flash_moe_decode.py` and `test_modeling_v2_dsv41_flash_shared_tp.py` (SM120-skipped).
Local checks done: `py_compile` on every file. Nothing has run on a GPU.

Engine switches are module constants at the shipped values (cited in each file): `CZIE_MOE_PERSIST=1`,
`CZIE_MOE_PAIRS_MAX=47`, `CZIE_PERSIST_PREFETCH=0`, `CZIE_PERSIST_CPS=0`, `CZIE_PERSIST_TMA=1` (TMA_MAX_T 128),
`DSV41_MOE_PAD_MASK=on`, `DSV41_GATE_FOLD=8,16,32,128`, `CZIE_PDL=1` / `_TRIGGER=1` / `_MOE=1`, `CZIE_PDL_OFF`
empty, `DSV41_MOE_PR_FOLD=auto` (band 8..8, see "Not ported"). Nothing in this package reads the environment;
PDL is a parameter (`enable_pdl`) the caller reads once.

### Later czie landings (main 217fcdc4)

| Landing | czie change | Here | Served range | Class |
|---|---|---|---|---|
| 447 (idea 658) | persist TMA weight tiles at captured T <= 128 (`TMA_MAX_T` 32 -> 128, host policy only) | `persist.TMA_MAX_T = 128` | captured persist calls at 33..128 rows (the 128 graph; padded 33..64 sizes too) | exact (bitwise the pointer path) |
| 415 (idea 711) | router GEMM wave-tail split (`_gate_gemm_tail_kernel`) | `router._partials` | gate_bf16 at M > 1536, non-PDL, even >= 2 whole SM waves; no caller here (see below) | exact |
| 410 (idea 685) | `route_device` as a 2-launch counting sort | `prefill_mx.route_device_count` (INTEGRATION_PREFILL.md) | prefill MoE, T * 6 > 2048 | exact |

czie's 447 pair: T = 128 -0.65 / -0.81 % (about 3 us per layer, ~0.13 ms per c128 decode step), T = 64 -0.45 %,
T = 32 unchanged. 415 is ported for parity only: this target's prefill router is `DeepseekV4Gate.forward`
(`dsv3_router_gemm_op`, a cuBLAS GEMM above 16 rows) + the routing method, and `gate_bf16` runs only from the decode
hook (9..128 rows). No prefill hook was added: it would change prefill routing from TensorRT-LLM's to czie's
(precision class, possible tie-break differences in the selected experts), and czie measured the split only against
its own kernel (47..153 us per call at 2048..8314 rows), never against cuBLAS. Decide it with a GPU A/B (gate_bf16
vs `dsv3_router_gemm_op` + `routing_method.apply` at 2k..8k rows) and GSM8K, not blind.

## Entry points

Every entry returns `None` (and launches nothing) when its call does not apply; the caller keeps its existing path.

### `router.gate_bf16(x, w, bias, topk, route_scale, *, enable_pdl=True, capturing=None)`
-> `(weights [T, k] FP32, indices [T, k] int64)` or None.
* Gate: x BF16 contiguous [T, D], T >= 1; w BF16 contiguous [E, D], E <= 512; bias FP32 contiguous [E];
  1 <= topk <= 8; D a multiple of every config's SPLIT x BK (5120: yes); SM12x.
* Two launches: promoted-FP32 split-K GEMM (`GATE_GEMM_CONFIGS` by T), then the fused epilogue (sum of partials
  in index order, softplus threshold 20, sqrt_rn, + bias, top-k lowest-index ties, normalize with the exact
  torch.sum tree, x route_scale).
* Numerics: **reordered** vs the reference FP32 router (czie check: index sets equal except near-ties, weights
  within FP32 rounding). Vs TensorRT-LLM's `dsv3_router_gemm_op` + `gate_forward`: precision (another GEMM
  summation; different tie-breaking possible on exact ties).
* Not for hashed layers (`gate.is_hashed`) or the vision-bias path: the caller keeps TensorRT-LLM's routing.

### `router.gate_route(x, w, bias, topk, route_scale, *, e0, n_local, enable_pdl=True, pad=None, capturing=None)`
-> `(weights, indices, RouteDecode)` or None.
* Gate (czie `gate_route.arm`): capturing, `enable_pdl`, 8 <= T <= 128, T * topk > 47 (persist range), the decode
  plan exists (BM13 == BM2), plus gate_bf16's gate and a counter region (tag "moe_route").
* Two launches: the same GEMM, then one kernel that runs the epilogue per token, route_decode_q's activation quant,
  and (last token's CTA) the routing tables. Pass the `RouteDecode` to `routed_moe_decode(..., routing=...)`.
* Numerics: **exact** vs `gate_bf16` + `route_decode_q` (tested bitwise). czie stage 0: 10.41 / 10.48 / 11.98 /
  14.25 -> 7.27 / 7.60 / 9.33 / 13.28 us per layer at T = 8 / 16 / 32 / 128.
* x must be the MoE input (TensorRT-LLM: the same `hidden_states` the router reads).

### `decode.available(x, topk, w) -> 'pairs' | 'persist' | None` (host only)
Pre-check before routing (shape, arch, plan, tiles, counter region on this stream). Call it first so a step never
routes twice.

### `decode.routed_moe_decode(x, indices, weights, w, *, enable_pdl=True, routing=None, pad=None, add=None, out_dtype=torch.float32, capturing=None)`
-> this rank's routed partial `y [T, H]` (FP32) or None.
* x BF16 [T, 5120] contiguous; indices [T, 6] global expert ids (int32 or int64); weights [T, 6] FP32 (already
  x routed_scaling_factor); `w` a `RoutedExpertWeights`.
* T * 6 <= 47 (T <= 7) -> `pairs.routed_decode_pairs` (5 launches); 48 .. 2048 (T 8 .. 341) ->
  `persist.routed_decode_persist` (route_decode_q + one persistent launch + pair reduce = 3 launches, 2 with
  `routing`); above -> None (prefill port).
* `pad = (row_tag [T] int32 contiguous, pad_tag)`: rows whose tag equals pad_tag are routed nowhere (y rows 0; the
  other rows bitwise the call with those rows' ids = -1). Persist only (pairs ignore it, as in czie).
* `add`: FP32 [T, H] added once to y in the reduce (the engine's `y += part`, same rounding). It must already be
  ordered on this stream; with `add`, the reduce takes no PDL edge.
* `out_dtype=torch.bfloat16`: the reduce stores one RNE of the FP32 sum.
* Numerics: **reordered** vs czie's reference `moe_experts` with FP32 w2 rows (czie bound rel_l2 <= 1e-3; persist is
  bitwise czie `fp4_decode`; pairs is bitwise its ALU-decode config). Because each rank holds a 1152-column half of
  every expert (moe_tp 2), y is a K-partial summed by the all-reduce: **precision** vs the reference's BF16
  per-expert output (czie branch 146, 'layout=half' gate 2.5e-3; GSM8K 194 vs 195). Vs TensorRT-LLM's CUTLASS /
  FlashInfer chain: precision (same MXFP8 x MXFP4 products; the route weight scales the SwiGLU output before the
  second quant, as the reference does, instead of in the finalize).

### `persist.routed_decode_persist_rows(...)` / `persist.reduce_rows(rows, add=None, out_dtype=...)`
The persist path without its pair reduce -> `PersistRows(c [P, H] FP32, pos [P] int32, t, ktop)` for the comm
port's `ipc_moe_pair_combine(c, pos, ktop, t, pre=shared_part)` (czie idea 695, served at T = 8 only). If that
returns None, `reduce_rows(rows, add=shared_part)` gives bitwise the reduce.

### `shared_tp.shared_tp_partial(x, sw, y=None)` -> FP32 `[M, H]` (or y += partial in place) or None
* Gate: x BF16 contiguous [M, 5120], 0 < M <= 128, SM12x, y None or FP32 [M, H] contiguous, slice 576 (multiple
  of 64, 32-aligned).
* M <= 16: 2 launches (folded w1+w3+SwiGLU via `ops/linear/linear_epi.fold_swiglu`, then w2); M > 16: 4 (two
  split-K GEMMs, `reduce_swiglu`, w2). The w1 / w3 GEMMs are this target's `ops/linear` port of czie's
  `linear_fp8_smallm` with czie's `W13_CFG` overrides; w2 is czie's `_w2_part_kernel` (unsplit at the served
  configs).
* Numerics: **precision** vs the reference (S not rounded to BF16, w2 K split 4 ways and summed in FP32 by the
  all-reduce; czie: closer to FP64 than the reference). Vs TensorRT-LLM's GatedMLP (1x128 activation quant,
  BF16 output, x 0.5 on two ranks): precision.

### `combine.partials_to_bf16(routed, shared=None)` -> BF16 `[T, H]` or None
`bf16(routed + shared)`, one FP32 add and one RNE: the per-rank partial for the existing BF16 all-reduce.
Precision class at the same place as czie's idea 599 (each rank's FP32 partial rounded once to BF16).

### `decode.warmup(w, *, topk, token_counts, enable_pdl, gate_weight, gate_bias, route_scale, shared)`
Eager, once, before the first capture (see "CUDA graphs and PDL").

## Weight preparation at load

All of it is eager, after `load_weights`, before the KV-cache budget and before warm-up / capture, i.e. in
`DeepseekV41ForCausalLM.post_load_weights` (`modeling.py:2642`; `ModelLoader.load` calls it on every rank before
the KV sizing). Memory per MoE layer and rank:

| Object | Built by | Memory |
|---|---|---|
| routed scales `s13` [192, 2304 * 160] + `s2` [192, 5120 * 36] uint8 | `RoutedExpertWeights.from_module`: views of `w3_w1_weight_scale` / `w2_weight_scale` (TensorRT-LLM's 128x4 swizzle, read in place) | 0 |
| routed weights | views of `w3_w1_weight` / `w2_weight` | 0 |
| shared raw 32x32 scales | `ops/linear/weights.raw32_from_block128` | 11.25 + 5.6 KiB |
| counter pool (per device, all ports) | `ops/common/counters.ensure_pool` | 2 MiB |
| TMA descriptors | host objects, lazily | 0 device |

The kernels read TensorRT-LLM's 128x4-swizzled scales in place (`helpers.sf_off` builds each tile's offsets once,
`helpers.sf_kstep` advances them per K step; layout in `weights.py`): every MMA gets the same scale byte as with
czie's raw `[E, rows, K/32]` copy, which is gone (it cost 101.25 MiB per layer and rank, ~4.3 GiB per rank). The raw
layout stays accepted (`RoutedExpertWeights.from_raw(swizzle=False)`) for the tests' bitwise raw == swizzled check.
The swizzled access pattern (a tile's rows 16 B apart within each 32-row group, the next 4 K/32 columns 512 B on)
was not measured in czie; compare the decode MoE time in the first GPU sweep. The SM12x FlashInfer decode chain
keeps its own re-laid scale copy of the same size (`Sm12xW4a8DecodeState.extra_bytes`); if this port replaces that
chain for every decode size it serves and the chain's captured-prefill use (`fi_prefill_takes`) is also retired,
that copy can be dropped.

Add to `DeepseekV4MoE` (`_v4.py`, next to `_setup_shared_decode_split`, ~line 2120):

```python
    # czie decode MoE (ops/moe, INTEGRATION.md): served for 8 <= T <= 128 decode steps (the c8..c128 graphs).
    # T < 8 keeps the tuned c1..c4 path (K1 fold, fused router + route, FlashInfer chain, block-split shared).
    _CZIE_DECODE_MIN_T = 8
    _CZIE_DECODE_MAX_T = 128
    _czie = None

    def prepare_czie_decode(self, token_counts=(8, 16, 32, 64, 128)) -> None:
        """Eager, after load_weights, before KV sizing / warm-up / capture. token_counts: the CUDA-graph batch
        sizes this layer will be captured at, within [_CZIE_DECODE_MIN_T, _CZIE_DECODE_MAX_T]."""
        from .ops import moe as czmoe  # noqa: F401  (package)
        from .ops.moe import decode as czdec
        from .ops.moe import weights as czw

        self._czie = None
        backend = getattr(self.experts, "backend", None)
        se = self.shared_experts
        if (not is_sm_120f() or self.use_dp or self.mapping.tp_size != 4 or backend is None
                or type(backend).__name__ != "TrtllmCutlassW4a8Mxfp4Mxfp8Impl"
                or backend._fi_decode_layer_reason() or type(se) is not GatedMLP
                or not (se.gate_up_proj.has_fp8_block_scales and se.down_proj.has_fp8_block_scales)
                or self._per_layer_dynamic_eplb_enabled or torch.cuda.is_current_stream_capturing()):
            return
        limit = backend._fi_swiglu_limit()
        if limit is False:                      # per-expert clamps differ
            return
        routed = czw.RoutedExpertWeights.from_module(backend, swiglu_limit=limit)
        parts, index, shard = shared_expert_row_split_layout(
            self.mapping.tp_rank, self.mapping.tp_size, se.down_proj.tp_size)
        assert se.down_proj.tp_rank == shard
        shared = czw.SharedTPWeights.from_gated_mlp(
            se.gate_up_proj.weight, se.gate_up_proj.weight_scale, se.down_proj.weight, se.down_proj.weight_scale,
            part_index=index, parts=parts, swiglu_limit=se.swiglu_limit)
        enable_pdl = os.environ.get("TRTLLM_ENABLE_PDL", "1") != "0"     # an upstream name, already read here
        gate = self.gate
        czdec.warmup(routed, topk=self.top_k, token_counts=token_counts, enable_pdl=enable_pdl,
                     gate_weight=None if gate.is_hashed else gate.weight,
                     gate_bias=gate.e_score_correction_bias, route_scale=float(gate.routed_scaling_factor),
                     shared=shared)
        self._czie = SimpleNamespace(routed=routed, shared=shared, enable_pdl=enable_pdl)
```

(`SimpleNamespace` from `types`; `os`, `GatedMLP`, `is_sm_120f`, `shared_expert_row_split_layout` are already in
`_v4.py`.) Then in `DeepseekV41ForCausalLM.post_load_weights` (`modeling.py:2642`), after the existing body:

```python
        # czie decode MoE (ops/moe/INTEGRATION.md): weight / scale views + slices + warm-up, before KV sizing / capture.
        graph_sizes = (8, 16, 32, 128)      # the served cuda_graph_config.batch_sizes within [8, 128]
        for layer in layers:
            mlp = getattr(layer, "mlp", None)
            if hasattr(mlp, "prepare_czie_decode"):
                mlp.prepare_czie_decode(token_counts=graph_sizes)
```

Use the configured `cuda_graph_config.batch_sizes` (PORTING_CZIE.md serves `[1, 2, 4, 8, 16, 32, 128]`) restricted
to `[8, 128]`: Triton specializes on T, so a size that was not warmed compiles during capture. A later in-place
weight update must call `weights.invalidate(backend)` (the prefill views) and `prepare_czie_decode` again.

## Call-site hook in `_v4.py`

`DeepseekV4MoE.forward` (`_v4.py:2434`), existing start:

```python
    def forward(
        self,
        hidden_states: torch.Tensor,
        hidden_states_fp4: Optional[Fp4QuantizedTensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        all_rank_num_tokens: Optional[list[int]] = None,
        final_all_reduce_params: Optional[AllReduceParams] = None,
        do_finalize: Optional[bool] = True,
        image_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not do_finalize:
            assert not self.use_dp

        # Eager prefill (M >= SHARED_ROW_SPLIT_MIN_TOKENS, never under CUDA-graph
```

Replacement (insert between the `assert` and the row-split comment; the rest of `forward` is unchanged):

```python
        if not do_finalize:
            assert not self.use_dp

        czie = self._czie_decode_partial(hidden_states, hidden_states_fp4, input_ids, do_finalize, image_mask)
        if czie is not None:
            final_hidden_states = czie            # BF16: this rank's routed + shared-slice partial
            if not self.use_dp and self.mapping.tp_size > 1:
                final_hidden_states = self.allreduce(
                    final_hidden_states, all_reduce_params=final_all_reduce_params
                )
            return final_hidden_states

        # Eager prefill (M >= SHARED_ROW_SPLIT_MIN_TOKENS, never under CUDA-graph
```

and the new method on `DeepseekV4MoE`:

```python
    def _czie_decode_partial(self, x, hidden_states_fp4, input_ids, do_finalize, image_mask):
        """bf16(routed FP32 partial + shared FP32 partial) of a czie-served decode step, or None."""
        cz = self._czie
        if (cz is None or not do_finalize or hidden_states_fp4 is not None or image_mask is not None
                or x.dim() != 2 or x.dtype != torch.bfloat16 or not x.is_contiguous()
                or not self._CZIE_DECODE_MIN_T <= x.shape[0] <= self._CZIE_DECODE_MAX_T
                or getattr(self, "_k1_fold", None) is not None or torch.compiler.is_compiling()):
            return None
        from .ops.moe import combine as czc
        from .ops.moe import decode as czdec
        from .ops.moe import router as czr
        from .ops.moe import shared_tp as czs

        if czdec.available(x, self.top_k, cz.routed) is None or not czs.supported(x, cz.shared):
            return None
        gate, routing, r = self.gate, None, None
        if not gate.is_hashed:
            args = (x, gate.weight, gate.e_score_correction_bias, self.top_k, float(gate.routed_scaling_factor))
            r = czr.gate_route(*args, e0=cz.routed.e0, n_local=cz.routed.num_local, enable_pdl=cz.enable_pdl)
            if r is not None:
                weights, ids, routing = r
            else:
                r = czr.gate_bf16(*args, enable_pdl=cz.enable_pdl)
                if r is not None:
                    weights, ids = r
        if r is None:                                   # hashed layer / unsupported router shape
            ids, weights = gate.apply(gate(x), input_ids)

        def _routed():
            return czdec.routed_moe_decode(x, ids, weights, cz.routed, enable_pdl=cz.enable_pdl, routing=routing)

        def _shared():
            return czs.shared_tp_partial(x, cz.shared)

        y, part = maybe_execute_in_parallel(
            _routed, _shared, self.event_dict[EventType.Main], self.event_dict[EventType.MoeShared],
            self.aux_stream,
        )
        assert y is not None and part is not None     # available() / supported() were checked above
        return czc.partials_to_bf16(y, part)
```

All-reduce options (the call site above takes the first; switch when the collectives port lands):

1. **Now:** `partials_to_bf16(y, part)` then TensorRT-LLM's BF16 `self.allreduce` unchanged (incl. its
   `AllReduceParams`: `enable_allreduce`, fusion, `trigger_completion_at_end`). One RNE per rank of the FP32
   partial, then TensorRT-LLM's BF16 sum: precision class.
2. **With `ops/comm` (ipc_combine):** `y.add_(part)` (one FP32 add, the engine's `y += part`) and
   `ipc_combine(y, "moe")` with the FP32 partial (czie: FP32 sum + one RNE below 4 rows, the idea-599 BF16 wire at
   4..128 rows); fall back to option 1 when it returns None. See ops/comm/INTEGRATION.md "Call site 2".
3. **T == 8 with ops/comm:** `rows = persist.routed_decode_persist_rows(...)` instead of `routed_moe_decode`, then
   `ipc_moe_pair_combine(rows.c, rows.pos, rows.ktop, rows.t, pre=part)`; on None,
   `partials_to_bf16(persist.reduce_rows(rows, add=part))` (czie idea 695: -0.064 ms at b = 8 in situ, a loss
   above 8, so czie serves it only at 8).

What the hook replaces at 8 <= T <= 128: the native fused router at T = 8 (`dsv4_fused_router`) and
`dsv3_router_gemm_op` + `gate_forward` above it; the FlashInfer fc12 chain (T <= 32) and CUTLASS `fused_moe`
(T 33..128); the decode block split (T = 8) and the full-shard GatedMLP x 0.5 (T 9..128); the BF16
`shared + routed` add. T = 129..341 can be admitted by raising `_CZIE_DECODE_MAX_T` once the shared expert there
is handled (shared_tp's czie gate is T <= 128: keep `self.shared_experts(x) * shared_output_scale` converted to
FP32 as `part`, or extend shared_tp's configs). `tail_moe_graph.py`'s 128-row prefill replay calls this forward
inside its own capture too: the hook serves it (any 128 rows are valid), with its own counter region; exclude it
by checking a flag there if the A/B says otherwise.

## CUDA graphs and PDL

* **Counters.** The persistent kernel (control words: ticket, exit counter, hready[mt], split-K cell counters
  [mt x 18]; tag "moe_persist", up to 6112 int32 at T = 341), the gate-route fold (2, tag "moe_route") and the
  shared w13 fold (ops/linear's pool) use self-resetting int32 counters from a pool allocated once eagerly. Regions
  are keyed (device, capturing, stream, tag): a capture carves its own region from the existing pool (no
  allocation in capture), so the pool must exist before the first capture: `decode.warmup` (or
  `ops/common/counters.ensure_pool`) in `prepare_czie_decode`. Two graphs captured on one stream share a region;
  they never replay concurrently (TensorRT-LLM's runner). No memset nodes; every launch leaves its counters 0
  (`counters_all_zero()` is the test hook).
* **Warm-up before capture.** `decode.warmup` compiles the captured variants (PDL constexprs, TMA) by running them
  eagerly with `capturing=True`, and records the persistent kernel's occupancy (`_CPS`) so the captured grid is
  `SMs x cps` (until measured it is `SMs x 2`; correct at any residency, only slower). Without it, Triton would
  compile inside the capture.
* **Persistent-kernel residency.** Deadlock-free under any residency (a w2 item waits only on lower tickets held by
  running programs), so concurrent kernels on the MoeShared aux stream are safe.
* **PDL edges** (`pdl.TABLE`, captured launches at T in 8..128 with `enable_pdl`): gate GEMM -> epilogue (E_EPI),
  epilogue -> route_decode_q (E_ROUTE), route -> persist (E_PERSIST), persist -> pair reduce (E_REDUCE). The gate
  GEMM itself never takes the attribute (E_GATE off), and the reduce's successor (the all-reduce / add) gets none
  from us. Every successor waits (`griddepcontrol.wait`) first in every CTA. Requirement on TensorRT-LLM kernels
  between two MoE layers: any of them launched with the programmatic attribute must execute
  `griddepcontrol.wait` in every CTA before it completes; that keeps persist(i) ordered before persist(i + 1),
  which reads the control words persist(i)'s last program reset.
* **TMA.** On captured launches at T <= 128 (`TMA_MAX_T`; czie landing 447, was 32) the persistent kernel reads the
  FP4 weight tiles through host `TensorDescriptor`s (encoded at capture, replayed by value; ~25 us host per eager
  call, so eager calls never use it). Bitwise the pointer path. `decode.warmup(capturing=True)` compiles the TMA
  variant at every graph size, so the 128 graph needs nothing new.
* Shapes and allocations depend on T only; no host syncs on the decode path.

## Not ported

* **Pair-reduce fold into the combine (czie `moe_pr_fold.py`, idea 695).** Its arm / take / raise machinery is
  model-boundary state tied to czie's boundary kernels; the fold itself is `ipc_moe_pair_combine` in ops/comm.
  What is ported is the stand-alone part: `routed_decode_persist_rows` / `reduce_rows` (option 3 above).
* **The two-launch fallback of the persistent kernel** (czie `mx_grouped_gemm` w13 + w2 when no counter region):
  here the pre-check returns None instead and the caller keeps TensorRT-LLM's path (the prefill port carries
  `mx_grouped_gemm` if it is ever wanted).
* **czie diagnostics and A/B arms:** persist MODE 1/2, L2-prefetch arm (`CZIE_PERSIST_PREFETCH`, measured slower),
  `.cg` hq loads (cg False served), maxnreg, CPS override, the gate GEMM's E_GATE pre-wait prefetch (off in
  czie's TABLE), `FOLD_GEMM` (gate GEMM CTAs inside the route kernel: not served), STAMP probes, the
  `ffn.gate_epilogue` SPLIT == 1 path (every config splits).
* **czie's stateful arming** (`gate_route.CTX` / `_STASH`, `moe_pr_fold._ARM`): replaced by explicit arguments
  (`routing=`, `PersistRows`).
* **Pad mask wiring.** `pad=` is implemented (czie idea 307) but TensorRT-LLM's padded graph rows are dummy
  requests; wiring it needs a per-row tag tensor from the attention metadata. Optional (padded rows only waste
  work).
* **Shared-expert PDL.** czie launches the shared side stream's GEMVs with PDL; this port inherits whatever
  `ops/linear` does for `linear_fp8_smallm` / `linear_epi`, and the w2 slice kernel launches plainly.

## Open items for review

* Duplicated Triton helpers: `helpers.py` and `prefill_mx.py` each carry `_swiglu_math`, `_e2m1x2_to_e4m3`,
  `_swiglu_q_tile`, `_pow2_ceil_exp` and a `_pair_reduce_kernel` (same expressions). Consolidate into one module
  once both ports have run.
* (Resolved at integration) `ops/linear/linear_fp8_smallm.py`'s `_counters` / `ensure_counter_pool` /
  `counters_all_zero` now re-point to `ops/common/counters.py`: one pool per device.
* (Integration) The hook is wired with `_CZIE_DECODE_MIN_T = 9` (M = 8 keeps TensorRT-LLM's tuned path) and the
  MoE combine takes option 2 (`y += part`, `ipc_combine(y, "moe")`, fallback option 1); see PORTING_CZIE.md.
