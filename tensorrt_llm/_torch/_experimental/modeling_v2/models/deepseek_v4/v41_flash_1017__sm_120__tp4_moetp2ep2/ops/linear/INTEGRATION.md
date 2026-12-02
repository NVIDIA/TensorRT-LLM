<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# ops/linear: integration notes

Dense FP8 / BF16 linears at decode and mid batch sizes (M 9..128) ported from cz-inference-engine main
`04989526` (`recipes/deepseek_v41`: `fast_ops.py` dispatch, `kernels/linear_fp8_smallm.py`, `linear_epi.py`,
`wo_a_smallm.py`, `linear_bf16_smallm.py`, `mx_kstep.py`, `b12x_mxfp8_fixed.py`, `stream.py` rmsnorm, `ffn.py`
swiglu, `quant_kernels.py`; shared `kernels/pdl.py`, `kernels/l2_prefetch.py`). Every tuning constant is the
engine's shipped value; no environment variable is read. Nothing outside `ops/linear/` was edited: the snippets
below are for the integrator.

Later czie landings ported on top (sources at czie main `217fcdc4`): **439** (idea 178 stage B, the BM = 32 split-K fold
at `FOLD_LIN32`, see "CUDA graphs") and **430** (idea 761, the persistent MXFP8 GEMM `mxfp8_ws` on the prefill Engram
WKV, see "Prefill: mxfp8_ws"). The one call site added outside `ops/linear/` is `modeling.py`
`DeepseekV41Engram._project_kv` (below); `ops/moe/shared_tp.swiglu_slice` got landing 439's one-line fold gate.

Target graph buckets: 1, 2, 4, 8, 16, 32, 128.

| M | inputs (wq_a, q_norm, wq_b, index_wq_b, wkv) | output (wo_a, wo_b) | shared expert | indexer BF16 |
|---|---|---|---|---|
| 1..8 | TRT-LLM native low-M chain (kept) | `LowMWOProjection` (kept) | `fp8_shared_decode` block split (kept) | `small_n_gemv` (kept) |
| 9..32 (graphs 16, 32) | split-K GEMVs, q_norm in wq_a's reduce | wo_a split-K, wo_b split-K | w1/w3 split-K + swiglu in the reduce, w2 split-K | `linear_bf16_smallm` (9..16) |
| 33..128 (graph 128) | x quantized once, q_norm writes wq_b's codes, FlashInfer arms | wo_a quant_act + MX GEMM, wo_b quant + arm | x quantized once, swiglu writes w2's codes, arms | existing |
| > 128 | existing (optional prefill arms below) | existing | existing | existing |

Why M <= 8 stays on TRT-LLM's kernels: the engine's split-K covers M 1..32 and its own notes give, at M = 8,
wq_a 7.19 + wkv 4.90 us and wq_b 9.53 us (single-GEMV graph replay, weights streamed from DRAM); TRT-LLM's
wq_a||wkv low-M GEMM is 13.4 us at M = 8 and its fused q_norm + quant + wq_b kernel was tuned with PDL weight
staging and L2 prefetch inside a 40-layer cold-L2 chain (low_m_gemm.py notes). The harnesses are not comparable and
TRT-LLM's chain also fuses q_norm into wq_b, so I would keep it; `api.MIN_M` (9) is the single constant to move for an
A/B at M 5..8 in TRT-LLM's own chain bench.

## Entry points (all return None to fall back)

`api.py`:

* `build_attention_projections(module) -> AttnProjections | None` (eager, after load; warms itself)
  * `project_inputs(x, want_index_query) -> (qr, q, swa, index_query | None) | None`
  * `project_output(output, positions) -> result | None` (all-reduced exactly as `LowMWOProjection.__call__`;
    `output` is inverse-RoPE'd in place only after every gate passed)
* `build_shared_expert(gated_mlp) -> SharedExpertProjection | None`; `__call__(x) -> unscaled output | None`
* `linear_bf16_decode(x, weight) -> BF16 | None` (indexer `weights_proj` [32, 5120] and `wk` [128, 512], M 9..16)
* `linear_fp8(x, Fp8Weight) -> BF16 | None`, `mm_codes(xq, xs, Fp8Weight)` (generic)
* `engram_wkv_prefill(kv_proj, x) -> BF16 | None` (prefill Engram WKV on `mxfp8_ws`, M 2049..2112; wired)

Gates: SM120; BF16 2-D activations; M in [9, 128]; the shapes the split-K kernel serves (N % 32, K % 64, raw scales
[N/32, K/32]); plain RMSNorm for q_norm; grouped 128x128 FP8 wo_a with power-of-two scales and interleaved RoPE;
while capturing, only row counts already run eagerly.

### Call site 1: `attention/csa2_module.py` `_project_inputs` (431)

Existing (437-440):

```python
        if not self._shared_mxfp8_active(hidden_states):
            qr = self.q_norm(self.wq_a(hidden_states))
            return qr, self.wq_b(qr), self.wkv(hidden_states), None
        q_rank = self.wq_a.weight.shape[0]
```

Replacement (insert between the early return and `q_rank = ...`):

```python
        if not self._shared_mxfp8_active(hidden_states):
            qr = self.q_norm(self.wq_a(hidden_states))
            return qr, self.wq_b(qr), self.wkv(hidden_states), None
        proj = self._linear_projections()
        if proj is not None:
            want_index = hasattr(self, "index_wq_b") and not (self._fuse_index_q and hidden_states.shape[0] <= 16)
            outs = proj.project_inputs(hidden_states, want_index)
            if outs is not None:
                return outs
        q_rank = self.wq_a.weight.shape[0]
```

Helper on `DeepseekV41Attention` (and in `__init__`, next to `self._lowm_wo_built = False` at line 256:
`self._linear_proj = None` / `self._linear_proj_built = False`):

```python
    def _linear_projections(self):
        """ops.linear's M 9..128 projections, built from the loaded weights on the first eager call."""
        if not self._linear_proj_built and not torch.cuda.is_current_stream_capturing():
            from ..ops.linear.api import build_attention_projections

            self._linear_proj = build_attention_projections(self)
            self._linear_proj_built = True
        return self._linear_proj
```

If weights are ever reloaded in place after the first forward, reset `self._linear_proj_built = False` (the raw
scale copies are built once). `swa` comes back contiguous (TRT-LLM's was a strided view; both are accepted by the
SWA row writer); `qr` is contiguous BF16 as `csa2_indexer_q_gemm_rope_fp4` reads it at M <= 16.

Shapes vs the engine's tables: wq_a (1280, 5120), wkv (512, 5120), wq_b (8192, 1280) and o_b_proj (5120, 2048) are
the engine's TP4 rows (TUNED split-K configs, MIDM arms). The replicated index_wq_b (4096, 1280), needed at M 17..32
(`_fuse_index_q` covers M <= 16), has engine arms at 33..128 (MIDM_FIXED; MIDM_OTHER CUTLASS without the b12x fix)
but no split-K TUNED row (the engine ran the indexer q TP-split at 1024 rows): it uses the kernel's untuned default
(BF16 mainloop, split 3). A sweep row for (4096, 1280, 32) is the first tuning to add.

### Call site 2: `attention/csa2_module.py` `_project_output` (646)

Existing (658-668):

```python
        if self._o_a_fp8_block128 and not inverse_rope_applied:
            ...
            lowm_wo = self._lowm_wo
            if lowm_wo is not None and lowm_wo.accepts(output):
                return lowm_wo(output, positions)
```

Replacement (append inside the same `if` block, after the LowM return):

```python
            lowm_wo = self._lowm_wo
            if lowm_wo is not None and lowm_wo.accepts(output):
                return lowm_wo(output, positions)
            proj = self._linear_projections()
            if proj is not None:
                result = proj.project_output(output, positions)
                if result is not None:
                    return result
```

`project_output` runs `torch.ops.trtllm.mla_rope_inplace(output, positions, inverse_rotary_emb.rotary_cos_sin, heads,
nope, rope, True, False)` (the exact call of the non-128-block path at 678-687), then the grouped wo_a with o's 1x32
FP8 quant in the prologue, then wo_b and `o_b_proj.all_reduce(result)` (the default all-reduce params, as
`LowMWOProjection` does at M > 4), or `o_b_proj(o_lora)` when `_direct_wo_b_supported(o_b_proj)` is false or the
NCCL symmetric-window output is on. `_lowm_wo_follows` stays False at M >= 9 (its `accepts` is M <= 8), so the last
attention kernel keeps its end trigger: the first consumer here is `mla_rope_inplace`, not a waiting kernel.

### Call site 3: indexer BF16 projections, `attention/csa2_module.py`

`_prepare_auxiliary` (595) and `_prepare_global` (531):

```python
            projected = small_n_linear(self.index_weights_proj, hidden_states)
            ...
                index_k = small_n_linear(self.index_wk, latent)
```

Replacement:

```python
            from ..ops.linear.api import linear_bf16_decode

            projected = linear_bf16_decode(hidden_states, self.index_weights_proj.weight)
            if projected is None:
                projected = small_n_linear(self.index_weights_proj, hidden_states)
            ...
                index_k = linear_bf16_decode(latent, self.index_wk.weight)
                if index_k is None:
                    index_k = small_n_linear(self.index_wk, latent)
```

(`small_n_gemv` keeps M <= 8; this adds M 9..16. Warm it with `linear_bf16_smallm.warm(device)` once, eagerly.)

### Call site 4: shared expert, `_v4.py` `DeepseekV4MoE.forward` `_compute_shared_output` (2468)

Existing (2469-2493):

```python
            if k1_fold is not None:
                shared_in = k1_fold.run_copy()
                if use_decode_split:
                    return self._shared_decode_split_output(shared_in)
                shared_output = self.shared_experts(shared_in)
                ...
            shared_output = self.shared_experts(
                hidden_states_fp4 if hidden_states_fp4 is not None else hidden_states
            )
            if self.shared_output_scale is not None:
                shared_output *= self.shared_output_scale
            return shared_output
```

Replacement for both `self.shared_experts(...)` calls on BF16 input (the FP4 input keeps GatedMLP):

```python
                fast = self._linear_shared_expert()
                shared_output = fast(shared_in) if fast is not None else None
                if shared_output is None:
                    shared_output = self.shared_experts(shared_in)
            ...
            fast = self._linear_shared_expert() if hidden_states_fp4 is None else None
            shared_output = fast(hidden_states) if fast is not None else None
            if shared_output is None:
                shared_output = self.shared_experts(
                    hidden_states_fp4 if hidden_states_fp4 is not None else hidden_states
                )
            if self.shared_output_scale is not None:
                shared_output *= self.shared_output_scale   # unchanged: our output is unscaled, scale 0.5 is exact
```

Helper (class attributes `_linear_shared = None`, `_linear_shared_built = False` beside `_shared_decode_split`):

```python
    def _linear_shared_expert(self):
        if not self._linear_shared_built and not torch.cuda.is_current_stream_capturing():
            from .ops.linear.api import build_shared_expert

            ok = (is_sm_120f() and not self.use_dp and type(self.shared_experts) is GatedMLP
                  and not self._per_layer_dynamic_eplb_enabled)
            self._linear_shared = build_shared_expert(self.shared_experts) if ok else None
            self._linear_shared_built = True
        return self._linear_shared
```

The row-split prefill path (`use_row_split`) and the M <= 8 block split are untouched (the entry point rejects M <= 8
and > 128). TP4 shapes: gate_up [2304 = 2 x 1152, 5120], down [5120, 1152]; these are not in the engine's TUNED
tables (it ran the shared expert unsplit at 2304 x 5120), so the split-K kernel uses its untuned default (BF16
mainloop, BN 32, split from the SM count) and the arms use `MIDM_OTHER_DEFAULT` (CUTLASS tactic 1). Tune before
relying on it (`linear_fp8_smallm.TUNED` / `mm_arms.MIDM_TABLE` rows for (1152, 5120) and (5120, 1152)).

### Optional: prefill arms

`mm_arms.mm(act, act_scale, weight, weight_scale)` takes TRT-LLM's own `mxfp8_quantize(x, True)` output and the MXFP8
Linear parameters; it returns None outside `PREFILL_ARMS` / `FIXED_MM_TABLE` rows. Site: `_project_inputs`' M > 1
branch (`q = self._mxfp8_mm(act, act_scale, self.wq_b.weight, self.wq_b.weight_scale)` and the index_wq_b call):

```python
                q = _arms.mm(act, act_scale, self.wq_b.weight, self.wq_b.weight_scale)
                if q is None:
                    q = self._mxfp8_mm(act, act_scale, self.wq_b.weight, self.wq_b.weight_scale)
```

The engine's PREFILL_ARMS (CUTLASS tactic 4/5) were measured against its b12x default plan, not TRT-LLM's memoized
CUTLASS default tactic: A/B before enabling. wq_a / wkv rows do not apply to TRT-LLM's fused wq_a||wkv GEMM.

### Optional: L2 prefetch beside the in-graph all-reduces (`ops/prefetch/l2_prefetch.py`)

Model-level (decoder layer), not wired: build `l2_prefetch.build_table([...next layer's wq_a||wkv, wq_b||index_wq_b,
wo_a, wo_b weights + scales...])` eagerly once; in a captured decode step with M <= 32 (and the 128 bucket, grid 16),
fork a dedicated side stream right after layer i's routed MoE (before the MoE all-reduce) and call
`l2_prefetch.prefetch(table_i+1)`; join the side stream once at the end of forward. Engine S0: 8.7..15.1 us/layer saved
at M = 8 / 32, 6.8..11.3 at M = 128. It only issues `prefetch.global.L2` (outputs unchanged).

## Weight preparation

The split-K kernels read RAW 32x32 UE8M0 scales `uint8 [N/32, K/32]` (`weights.py`):

* MXFP8 Linears (`wq_a||wkv` [1792, 5120], `wq_b||index_wq_b` [12288, 1280], `o_b_proj` [5120, 2048]): recovered
  exactly from the live 1-D swizzled scales, `raw32_from_swizzled` (every 32 rows of a block carry the same byte; it
  checks the other 31). The row views wq_a / wkv / wq_b / index_wq_b are 128-row aligned, so the swizzled scale views
  are contiguous slices (`Fp8Weight.rows`), exactly the views `concat_mxfp8_linears` leaves on the Linears.
* wo_a (`o_a_proj` [2, 1024, 4096], 128x128-requantized) and the shared expert: the live E4M3 bytes plus each
  128x128 power-of-two scale repeated over its sixteen 32x32 blocks (`raw32_from_block128`; from
  `module._o_a_proj_block_scale` for wo_a and `fp8_shared_decode.block_scale_table` for the GatedMLP). This is the
  exact 32x32 description of the live weight, so no weight byte is copied or changed.
* Shared expert 33..128 arms also need the flat swizzled 1x32 layout: `swizzled_from_raw32`.

Memory per layer and TP4 rank: raw scales N*K/1024 bytes, ~59 KiB (wq_a||wkv 8.75, wq_b||index 15, o_b_proj 10,
wo_a 8, gate_up 11.25, down 5.6 KiB); shared-expert swizzled scales +540 KiB (gate_up 360, down 180). Built by the
`build_*` helpers from the live parameters on the first eager forward (call sites above), or call them from
`DeepseekV41ForCausalLM.post_load_weights` after `fuse_shared_input_projections` has run.

## CUDA graphs: counter pool, PDL, warmup

* Counter pool (`linear_fp8_smallm._counters`): one zeroed int32 [256, 2048] pool per device (2 MiB), allocated with
  a device sync on the first eager call (`ensure_counter_pool`, done by every `warmup`), never during a capture (a
  capture without a pool falls back to the two-launch reduce). Each (capturing?, stream) gets its own row, so the
  main stream, the CSA2 aux stream and the shared-expert stream never share counters, and a captured row is never
  an eager row. Every folded launch leaves its counters at 0 (no memset node). Graphs captured on the same stream
  share that stream's row: their replays must not overlap (TRT-LLM replays one graph at a time). The fold is used at
  BM 16 (M <= 16), and at BM 32 (M 17..32) for the (N, K) in `linear_fp8_smallm.FOLD_LIN32` (czie landing 439, idea 178
  stage B, `STAGEB = True` = the engine's shipped `DSV41_LSM_STAGEB=1`): only the shared expert's w1 / w3 rank slice
  (576, 5120), i.e. `ops/moe/shared_tp.swiglu_slice`'s dual swiglu fold, one launch instead of 2 GEMMs +
  `reduce_swiglu` (engine job 5196, graph: -1.32 us at M = 32, -2.07 us at M = 17; bitwise the two-launch path at
  every site). `FOLD_MAX_BM` stays 16 (wo_a and the MoE paths read it); the reduce + rmsnorm never folds at BM 32.
  wq_b, index wq_b, wo_b and engram wkv lost at BM 32 and keep the second launch. Every other BM 32 and mid-range
  call uses a second reduce launch. `counters_all_zero()` is a check helper.
* PDL: the split-K GEMVs and their reduce epilogues launch with `launch_pdl=True` (Triton 3.8 here) and execute
  `griddepcontrol.wait` as their first activation access in every CTA; only weights / scales are L2-prefetched before
  it. They trigger dependents right after the wait (engine `CZIE_PDL_EARLY=1`, shipped; `pdl.EARLY = False` restores
  the end-of-work trigger). Requirement: every successor launched WITH the PDL attribute must wait before reading
  their output; TRT-LLM's PDL kernels do (`cudaGridDependencySynchronize` / `gdc_wait`). Direct successors here:
  q `mla_rope_inplace`, the CSA2 backend, `o_b_proj.all_reduce` (SM120 AR with `TLLM_AR_SM120_PDL=1`), the MoE
  combine. `PF_TABLE` launches wkv and wo_b at BM 32 without the attribute (engine probe: PDL lost there).
  The FlashInfer arms and `quant_act` launch without PDL.
* Warmup before capture: `build_attention_projections` / `build_shared_expert` call `warmup(device)` for
  M in (9, 16, 17, 32, 33, 128): Triton compiles every int-specialization x BM class, the M = 128 FlashInfer arm
  signatures are resolved (one `mm_mxfp8` call each, observing `AutoTuner.choose_one`), the counter pool is
  allocated. No collective is issued (wo_b's all-reduce is skipped in warmup). TRT-LLM's graph runner then warms each
  bucket eagerly before capturing it, which records the row count; during a capture an entry point serves only row
  counts it ran eagerly, and `mm_arms.mm` returns None for an unresolved signature (the caller's GEMM runs).
  The race-fixed b12x kernels JIT-compile per tile on first use: they are only reached from warmed signatures.

## Prefill: mxfp8_ws on the Engram WKV (czie landing 430)

`mxfp8_ws.py` + native op `czie_mxfp8_ws_mm` (`csrc/czieMxfp8Ws{.h,.cu,Op.cpp}`, device code czie's line for line):
a persistent, warp-specialized dense MXFP8 GEMM (BM 128 x BN 128 x BK 128, 3-stage TMA ring, one CTA per SM, m16
sub-tiles past M skipped). czie serves it at `MXFP8_WS_ARMS` (constant here) on its burst-DP own-row M only:

| (N, K) | M | czie S0 (job 5171), us CUTLASS t4/t5 -> ws, M 2048 / 2079 | reached in this target? |
|---|---|---|---|
| full wq_b (32768, 1280) | 2049..2112 | 266.2 -> 269.0 / 279.9 -> 263.9 | no: TP4 wq_b is this rank's (8192, 1280); full heads only under burst DP (not ported) |
| shared w1 / w3 (2304, 5120) | 2048..2112 | 88.1 -> 85.3 / 89.4 -> 85.3 | no: the shared expert here is an FP8 128x128 block-scale GatedMLP (1x128 act quant), not an MXFP8 GEMM |
| wq_a (1280, 5120) | 2048..2112 | 47.8 -> 44.7 / 48.5 -> 45.1 | no: prefill runs the fused wq_a\|\|wkv (1792, 5120), unmeasured |
| engram wkv (25600, 6144) | 2049..2112 | 897 -> 893 / 963 -> 935 (-2.8%) | **yes**: `EngramFp8Projection` is replicated, native MXFP8, M = the step's tokens |

wo_b and the shared w2 lose at this tile and were never served. czie measured nothing outside M 2048..2112; TensorRT-LLM's
non-DP prefill reaches that range when one 2k-token prompt chunk runs with up to 64 decode rows (larger steps, e.g.
4 x 2k chunks at max_num_tokens 8192, stay on the existing GEMM). Its step-level gain in czie: -0.2..-0.3% of a
burst-DP step with riders (4 sites); expect less here (1 site, 2 Engram layers).

Call site (wired), `modeling.py` `DeepseekV41Engram._project_kv`, after the TP-sharded small-M branch:

```python
        from .ops.linear.api import engram_wkv_prefill

        kv = engram_wkv_prefill(self.kv_proj, embeddings)
        return kv if kv is not None else self.kv_proj(embeddings)
```

Gate (`api.engram_wkv_prefill`, all host-side, identical on every rank): `mxfp8_ws.ON`, BF16 input, `mxfp8_ws.arm(M, N,
K)` lists the shape, not capturing, SM120, the library carries the op, `kv_proj` is on `MXFP8LinearMethod`'s compiled
path (`use_cutlass`), bias-free, BF16 output, and its 1x32 scales are 32-row uniform (raw 32x32 recovered exactly by
`weights.from_mxfp8`; checked once, else cached None). The activation is quantized by the Linear's own
`mxfp8_quantize(x, True)`, so only the GEMM changes.

* Numerics: exact against FlashInfer mm_mxfp8's CUTLASS / b12x arms (one FP32 chain in ascending K = 32 block-scaled
  MMAs, BF16 RNE; czie: torch.equal the CUTLASS arm). If FlashInfer's autotuner picked cuDNN for the Linear, the
  products are the same and only the K order may differ (reordered).
* Memory: raw scales 150 KiB per Engram layer (built on the first eligible eager call and cached on `kv_proj` as
  `_czie_mxfp8_ws_weight`; reset that attribute after an in-place weight reload). Tensor maps are host structs passed
  by value: 0 device bytes. No warmup: the kernel is AOT-built (czie's `warm_mxfp8_ws` paid its JIT build).
* Not served: TBO and burst DP (engine-level, not ported); multi-problem launches (in the kernel, untimed in czie).
* To widen: measure TRT-LLM's own prefill shapes first, i.e. wq_a||wkv (1792, 5120), wq_b (8192, 1280), index wq_b
  (4096, 1280) and engram wkv at other M % 128 != 0, against `flashinfer_mm_mxfp8` at the step sizes it serves.

## FlashInfer version

TensorRT-LLM pins `flashinfer-python==0.7.2` (requirements.txt:75); the engine's race fix was derived and verified
on 0.7.3 (sha `6739702e...`). `b12x_mxfp8_fixed.fixed_runner()` checks `(flashinfer.__version__, sha256 of the
installed dense_blockscaled_gemm_sm120_b12x.py)` against `KNOWN_KERNEL_SHA256` and returns None on any mismatch, so
under 0.7.2 every `b12x_fixed` arm is dropped: M = 128 uses `MIDM_TABLE` (cuDNN for wq_a / wkv / wq_b, CUTLASS
tactic 2 for wo_b), M 33..127 `MIDM_OTHER` CUTLASS tactics, and `FIXED_MM_TABLE` is off. To enable it on 0.7.2:
run `b12x_mxfp8_fixed.diagnose()` (reports version, sha, whether every anchor applies exactly once), run the
concurrency check (30 calls per tile beside a copy stream, bitwise), then add the sha. Each FlashInfer internal the
arms use (`AutoTuner.choose_one` keywords, runner class names, `gemm_base` cuDNN helpers) is wrapped: a failure drops
that arm to CUTLASS, then to `torch.ops.trtllm.flashinfer_mm_mxfp8`.

Finding to check independently of this port: `flashinfer_mm_mxfp8`'s SM12x small-M dispatch
(`custom_ops/flashinfer_custom_ops.py:151-276`) runs the stock b12x 16x64 / 16x128 tiles at M <= 32. The engine
measured stock multi-stage b12x tiles giving different results beside a concurrent memory-bound stream (16x128: 50 of
60 calls, job 1982). In this target the CSA2 aux stream runs the indexer preparation concurrently with
`_project_inputs`, so M 9..32 decode GEMMs that still go through b12x may not be bitwise reproducible. The ported
path removes b12x from the attention and shared-expert GEMMs at M 9..32.

## Numerics

* Split-K FP8 linears (`linear_fp8_smallm`, `wo_a_smallm`), FlashInfer arms: same exact products
  (code_x * code_w * 2^(ex + ew)), FP32 accumulation in another K order: class reordered vs TRT-LLM's b12x / CUTLASS.
  The split-K reduce is fixed-order (no float atomics): repeat- and stream-independent.
* Activation quantization: DeepSeek act_quant per 1x32 block (amax clamped to >= 1e-4, UE8M0 ceiling scale, E4M3
  RNE), the same rule as `mxfp8_quantize` except for blocks with amax < 1e-4 (clamped scale here).
* Fused epilogues: bitwise the unfused chain of the ported kernels (reduce + rmsnorm = split-K then `rmsnorm`;
  reduce + swiglu, the dual fold; `rmsnorm_fp8_swz` / `swiglu_fp8_swz` = norm / swiglu then `quant_act`).
* q_norm (`elementwise.rmsnorm`) vs FlashInfer RMSNorm: same formula, another sum order (reordered).
* SwiGLU: TRT-LLM's limit semantics (u clamped to +-limit, g to max limit; None / inf = no clamp); silu as
  g / (1 + exp(-g)) with IEEE division (reordered vs `silu_and_mul` at the ulp level).
* wo_a: o quantized at 1x32 (the checkpoint reference's granularity) instead of TRT-LLM's 1x128 per-token quant;
  shared expert: x and the swiglu output quantized at 1x32 instead of 1x128. Same number of quantization steps (no
  added quantization), finer blocks; the weights are TRT-LLM's live 128x128-requantized bytes either way.
* wkv, wo_b: plain BF16 outputs (the engine's kv_prologue and FP32 widen epilogues are not used here).
* BM 32 fold (landing 439): bitwise the two-launch path (same partials, same index-order sum, one BF16 rounding).
* `mxfp8_ws` (landing 430): exact vs the CUTLASS / b12x MXFP8 arms (see "Prefill: mxfp8_ws").

## Not ported (and why)

* `kv_prologue.py`, `attn_prologue.py`, `rope_qdq.py`, `rope_inplace.py`: TRT-LLM's CSA2 backend applies kv_norm, RoPE
  and the FP8 cache quantization inside its cache writes (`RowTransform`), and q's RoPE is `mla_rope_inplace`; the
  engine kernels write the engine's own window-ring layout. `compress_decode.py`: compressor, not needed here.
* `linear_fp8_widen` / `fold_widen`: ported (`linear_epi`) but unused: TRT-LLM all-reduces BF16.
* wo_a T >= 1024 (`quant_act_groups` qfuse) and `WO_MAX_M` > 128: the mid kernel serves up to 1023 rows in the engine;
  kept to 128 here (`api.WO_MAX_M`), TRT-LLM's grouped BMM above.
* The engine's TBO stream ordering, first-sight family reuse of resolved signatures, burst-DP rows, wo_b row
  all-to-all / all-gather combines, the indexer side fork, hyper-connection / boundary kernels (another port).
* `wo_a_smallm.qdq_wo_a_mid`'s compiled-kernel fast launch (`_MID_LAUNCH`): a host-time trick on Triton's launcher
  internals; replaced by plain JIT launches (same kernels, same bits; only eager host time differs).
* L2 prefetch: the one implementation is `ops/prefetch/l2_prefetch.py` (see `ops/prefetch/INTEGRATION_CZIE.md`).

## Tests

`tests/unittest/_torch/modeling_v2/models/deepseek_v4/v41_flash_1017__sm_120__tp4_moetp2ep2/test_modeling_v2_dsv41_flash_linear_ops.py`
(SM120-skipped except the CPU scale-layout tests): activation codes bitwise act_quant; split-K rel_l2 <= 1e-3 vs the
exact-product reference at every TP4 shape and M in (9, 16, 17, 32), DEBUG codes, fold == two-launch, counters 0;
epilogues bitwise; wo_a T in (9, 16, 32, 33, 128); BF16 indexer GEMVs; FlashInfer arms (skipped when no arm runs);
the b12x version gate; CUDA-graph replays bitwise eager; landing 439's BM 32 fold bitwise the two-launch path at
(576, 5120), M 17 / 32; landing 430's arm table (CPU) and `mxfp8_ws` vs the exact-product reference, repeat bitwise,
strided output, torch.equal the CUTLASS PREFILL_ARMS arm (engram wkv M 2079, wq_a M 2049 / 2112). Not run here (no GPU
on the porting host).
