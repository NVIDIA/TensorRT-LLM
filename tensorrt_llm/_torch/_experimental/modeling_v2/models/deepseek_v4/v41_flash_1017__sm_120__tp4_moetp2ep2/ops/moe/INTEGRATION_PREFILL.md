<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Routed MoE, prefill / mixed steps (czie `fp4_grouped_mx`)

Port of cz-inference-engine main 04989526 (routing: main 217fcdc4, landing 410) `recipes/deepseek_v41/kernels/moe_fp4_mx.py` (`_mx_device`) with its
native kernels `moe_fp4_native_ws.cu` and `moe_fp4_native_w2.cu`, the device routing and pair reduce of
`moe_fp4.py`, `quant_kernels.quant_act` and `ffn._swiglu_math`. It replaces CUTLASS `fused_moe`
(`TrtllmCutlassW4a8Mxfp4Mxfp8Impl`) for calls with `T * top_k > 2048` (T >= 342 at top-6), the range czie's
`moe_experts` "auto" sends to `fp4_grouped_mx`. Nothing here has run on a GPU yet.

## Files

| File | What |
|---|---|
| `ops/moe/weights.py` | Shared with the decode port: `MoeFp4Weights`, views of the layer's weights and TRT-LLM's 128x4-swizzled UE8M0 scales (no copy) |
| `ops/moe/prefill_mx.py` | Triton: `quant_act`, `route_device` (2-launch counting sort, czie landing 410), grouped block-scaled GEMMs (plain / TMA / chunked), pair reduces, buckets, `moe_prefill_mx` (= czie `_mx_device`), plain-torch reference |
| `ops/moe/prefill_native.py` | Python wrappers of the native ops (`w13_native_ws`, `w2_chunk`, `prepare_maps`, `available`) |
| `ops/moe/prefill.py` | Entry points and gates (`routed_moe_prefill`, `routed_moe_prefill_routed`, `prepare_routed_moe_prefill`, `warmup_routed_moe_prefill`) |
| `ops/moe/prefill_fakes.py` | Fakes of the three native ops |
| `csrc/czieMoeMxPrefill.h`, `.cu`, `Op.cpp` | Native w13 (`w13_ws_epi_kernel<64, 3, HAND, RCP>`) and w2 chunk (`w2_ws_kernel<128, 3, 8>`) kernels, bindings, TMA-descriptor cache |
| `tests/unittest/.../test_modeling_v2_dsv41_flash_moe_prefill.py` | Mirrors czie's `check_ops.py` MoE checks against a plain-torch reference (GPU tests skip without SM120) |

Native ops (namespace `torch.ops.mv2_deepseek_v4_v41_flash_1017_sm_120_tp4_moetp2ep2`):

| Op | Schema |
|---|---|
| `czie_moe_mx_w13` | `(Tensor xq, Tensor xs, Tensor rows, Tensor tiles, int n_tiles, Tensor w1, Tensor s1, Tensor w3, Tensor s3, Tensor wsel, Tensor(a!) hq, Tensor(b!) hs, float limit) -> ()` |
| `czie_moe_mx_w2_chunk` | `(Tensor hq, Tensor hs, Tensor tiles, int n_tiles, Tensor w2, Tensor s2, Tensor(a!) out, int nb0, int nbc) -> ()` |
| `czie_moe_mx_prepare` | `(Tensor w1, Tensor w3, Tensor w2) -> ()` (builds the layer's TMA descriptors) |

Add these rows to `NATIVE_OPS.md` when the files land.

## Entry points and gates

All entries return None when they do not apply; the caller then runs the existing CUTLASS path unchanged.

- `routed_moe_prefill(experts, x, router_logits, input_ids)`: gate (host only) -> `experts.routing_method.apply(router_logits, input_ids)` -> run. Returns BF16 `[T, 5120]`, this rank's routed partial, to be summed by the MoE all-reduce exactly like CUTLASS's output.
- `routed_moe_prefill_routed(experts, x, token_selected_experts, token_final_scales)`: the same with routing done (int32 global ids, FP32 weights with the routed scaling factor).
- Layer gate (`prefill_layer_reason`, cached on the backend): SM12x; quant method `W4A8MXFP4MXFP8CutlassFusedMoEMethod`; SwiGLU without alpha / beta / post-SiLU clamp; uniform clamp; no expert bias; no LoRA; no load balancer (slots == experts); BF16; hidden unpadded; hidden and inter % 128.
- Call gate (`takes_prefill`): BF16 `[T, hidden]` contiguous; `T * top_k > 2048`; not inside `torch.compile`; under CUDA-graph capture only if the layer was prepared.
- Native kernels serve only where czie serves them: w13 at >= 48 mean rows per routed expert ('large', T >= 3072); w2 chunks at 'large' and 'xlarge' (T >= 6144). Everywhere else, and whenever the library lacks the ops (`prefill_native.available()`), the bitwise-equal Triton tiles run.

Served plan at this target's shapes (D 5120, I 1152 per rank, 384 routed experts, top-6; `test_served_plan_at_target_shapes`):

| T | bucket | w13 | w2 + reduce |
|---|---|---|---|
| 342 .. 1279 | small | Triton BM16 BN64 BK256 (gather) | Triton BM16 BN64 BK128, one launch, FP32 partials, one reduce |
| 1280 .. 3071 | mid | Triton TMA BM32 BN64 BK256 | Triton TMA + A-TMA BM32 BN128 BK128 in 5 column chunks |
| 3072 .. 6143 | large | native WS (BM64, BN64, 3 stages, 4 epilogue warps) | native BN128 in 5 chunks |
| >= 6144 | xlarge | native WS | native BN128 in 10 chunks |

## Device routing (czie main 217fcdc4, landing 410)

`route_device` runs czie's 2-launch counting sort (`route_device_count`, idea 685; czie `DSV41_ROUTE_COUNT` on =
`prefill_mx.ROUTE_COUNT = True`): per-block key histograms over 4096-pair blocks, then one launch that writes the tile
tables and n_pairs and places each block's pairs (tl.sort of key * PB + lane). KTOP / BM13 / BM2 are runtime
arguments, so one compile serves every bucket. Every output is torch.equal the key + `torch.sort` + tiles + scatter
path, which stays as `route_device(..., count=False)` for the check (`test_route_device_count_is_bitwise_sort`).
Class: exact. czie pair: about -19 us per `_mx_device` call at 4096..8314 rows (routing 17 -> 2 launches, ~0.8 % of
the call). `warmup_routed_moe_prefill` compiles it with the rest.

## Weight preparation

TRT-LLM's FP4 weight bytes are czie's bytes (E2M1, low nibble = even k), so the weights are used in place:
`w1 = w3_w1_weight.view(uint8)[:, I:]`, `w3 = [:, :I]` (row-slice views, expert stride 2I rows), `w2 = w2_weight.view(uint8)`.
Every kernel takes the expert stride of its operands (the one change to czie's kernels; a contiguous stack gives
czie's addresses).

The scales are TRT-LLM's own, read in place (czie's kernels read a raw `[E, N, K/32]` copy; the first port kept one,
101.25 MiB per layer and rank, and it is gone). Layout (`weights.py` module note; `block_scale_interleave` per expert,
`cpp/tensorrt_llm/kernels/quantization.cuh` `get_sf_out_offset_128x4`): one `rows_p x cols_p` block per expert, byte
(n, c) at `(n // 128) * (cols_p * 128) + (c // 4) * 512 + (n % 32) * 16 + ((n % 128) // 32) * 4 + c % 4`.
`weights.moe_fp4_weights(backend)` (cached views, no device memory):

- `s13` = `w3_w1_weight_scale` as uint8 `[192, 2304 * 160]`, `s3` / `s1` its row-tile slices `[:, :I * 160]` /
  `[:, I * 160:]` (a row slice starting on a 128-row tile is itself the 128x4 block of those rows; I = 1152 = 9 x
  128), `s2` = `w2_weight_scale` as uint8 `[192, 5120 * 36]`. Expert stride 2I * 160 / 5120 * 36 bytes.
- Triton (`prefill_mx`): each tile's scale offsets at k = 0 are `e * SES + helpers.sf_blk(n, kq)`, advanced per K step
  by `helpers.sf_kstep(k0)` (`(k0 // 128) * 512 + (k0 // 32) % 4`, exact for every BK the buckets use: 64 / 128 / 256).
  The kernels still accept raw `[E, N, K/32]` scales (3-D operand; `scales_swizzled`) for the tests' bitwise check.
- Native (`csrc/czieMoeMxPrefill.cu`): the producer warp loads one 4-byte word per weight row and BK = 128 step by
  `cp.async`; in the swizzle that word is the 4-byte group at `sf128x4Word(n) + kt * 512` of the expert's block
  (`sf128x4Word(n) = (n // 128) * (KS * 128) + (n % 32) * 16 + ((n % 128) // 32) * 4`), holding k32 blocks
  4 kt .. 4 kt + 3 in order, i.e. the word czie read at `n * KS + 4 kt`. The smem slot, the consumers and the MMA
  byte-ids are unchanged. The binding requires the swizzled operand (`[E, N * K/32]`, expert stride `ES * K/32`,
  `ES % 128 == N % 128 == 0`, `K/32 % 4 == 0`, view on a row tile); raw scales stay on Triton
  (`prefill_native.w13_supported` / `w2_supported`).
- Bitwise: same scale bytes into the same MMAs (`test_swizzled_scales_are_bitwise_raw`, all buckets, Triton and
  native; `test_swizzle_addressing_inverts_trtllm_swizzle`, CPU).
- Build them after the scales are loaded and swizzled; the TMA descriptors before any graph capture. `_v4.py`
  `DeepseekV4MoE.prepare_czie_prefill` (called from the model's `post_load_weights` via `_prepare_czie_ports`):

```python
    def prepare_czie_prefill(self, warm: bool = False) -> bool:
        czie_moe_weights.invalidate(getattr(self.experts, "backend", self.experts))
        ready = prepare_routed_moe_prefill(self.experts) is not None   # views + native TMA descriptors
        ...
```

- Without the hook, the first eager call of a layer still builds its views and descriptors (lazily, descriptors
  never during capture). The GMS-materialized load path (`model_loader.py`, `_walk_cache_state` without
  `_walk_full_post_load`) does not call `post_load_weights`, so there the lazy build is what runs.
- After an in-place weight update (online EPLB, weight reload) call `weights.invalidate(backend)` and prepare again;
  the cache key is the tensors' addresses. The TMA descriptor cache is keyed by weight address and shape and stays
  valid.

## Hook in TRT-LLM's MoE dispatch

Recommended, target-local: `_v4.py`, `DeepseekV4MoE.compute_routed_output`. Existing lines:

```python
        routed_output = self.experts(
            hidden_states_fp4 if hidden_states_fp4 is not None else hidden_states,
            router_logits,
            input_ids=input_ids,
            do_finalize=do_finalize,
            output_dtype=hidden_states.dtype,
            all_rank_num_tokens=all_rank_num_tokens,
            use_dp_padding=use_dp_padding,
            routing_aux=image_mask,
        )

        return routed_output
```

Replacement:

```python
        routed_output = None
        if (
            hidden_states_fp4 is None
            and image_mask is None
            and not use_dp_padding
            and not self.use_dp
            and do_finalize
        ):
            # czie fp4_grouped_mx for T * top_k > 2048 (ops/moe/INTEGRATION_PREFILL.md); None -> CUTLASS below
            routed_output = routed_moe_prefill(self.experts, hidden_states, router_logits, input_ids)
        if routed_output is None:
            routed_output = self.experts(
                hidden_states_fp4 if hidden_states_fp4 is not None else hidden_states,
                router_logits,
                input_ids=input_ids,
                do_finalize=do_finalize,
                output_dtype=hidden_states.dtype,
                all_rank_num_tokens=all_rank_num_tokens,
                use_dp_padding=use_dp_padding,
                routing_aux=image_mask,
            )

        return routed_output
```

with, next to `_v4.py`'s other target imports (`from .native import native_ops`):

```python
from .ops.moe import weights as czie_moe_weights
from .ops.moe.prefill import prepare_routed_moe_prefill, routed_moe_prefill, warmup_routed_moe_prefill
```

The routed output stays a fresh BF16 `[T, D]` tensor, so the row-split shared-expert add and the MoE all-reduce in
`DeepseekV4MoE.forward` are unchanged. Bypassed `ConfigurableMoE.forward` features, all off in this target's
serving config: all-to-all / DP padding (gated out), MoE chunking above `moe_max_num_tokens` (the czie path runs
any T in one call), the perfect-router test hook (`ENABLE_PERFECT_ROUTER`).

Alternative (shared file, not done): inside `TrtllmCutlassW4a8Mxfp4Mxfp8Impl` (`moe/fused_moe/cutlass/w4a8_mxfp4_mxfp8.py`).
It needs two edits because CUTLASS calls of fewer than 1024 tokens arrive pre-quantized with swizzled activation
scales: in `quantize_input`, `if not post_quant_comm and (self._takes_fi_chain(x) or self._folds_quant_into_cutlass(x)):`
becomes `... or self._folds_quant_into_cutlass(x) or takes_prefill(self, x)):`; in `run_moe`, before
`if ctx.x_sf is not None or not self._takes_fi_chain(ctx.x):`, add
`if ctx.x_sf is None and ctx.do_finalize and not plan.enable_alltoall and ctx.token_selected_experts is not None:`
`out = routed_moe_prefill_routed(self, ctx.x, ctx.token_selected_experts, ctx.token_final_scales)`, copying into
`plan.moe_output` when given, as the FlashInfer branch does.

## Build: CMake compile options

The three files are picked up by the target's `SOURCES *.cu *.cpp` glob (`ARCHS 120f`). No `COMPILE_OPTIONS` entry
is needed in `models/deepseek_v4/csrc/CMakeLists.txt` with TRT-LLM's default flags:

- czie built these kernels with `-O3` and **without** `-use_fast_math` (the epilogue needs IEEE `expf` and division
  to be bitwise czie's Triton `_swiglu_q_tile`). The default Release build gives `-O3`, and `FAST_MATH` is OFF by
  default. `czieMoeMxPrefill.cu` stops the build with `#error` if `__USE_FAST_MATH__` is defined. Never add this
  file to the Cake `--use_fast_math` `set_source_files_properties` list.
- Arch: `mma ... kind::mxf8f6f4.block_scale`, `ldmatrix ... .b8x16.b4x16_p64` and the `16U4_ALIGN16B` TMA need an
  sm_120 arch- or family-specific target. czie JIT-built for `12.0a`; here `120f` is used. Device bodies are guarded by
  `__CUDA_ARCH__ == 1200 && (__CUDA_ARCH_FEAT_SM120_ALL || __CUDA_ARCH_FAMILY_SPECIFIC__ || __CUDA_ARCH_SPECIFIC__)`.
  Check on the first build that ptxas accepts those instructions for `sm_120f` (CUDA 12.9+). If it does not, the
  fallback is `ARCHS 120a` for this target.
- Host: `cuTensorMapEncodeTiled` is resolved at run time through `cudaGetDriverEntryPointByVersion`, so no
  `cuda_driver` DEP is needed.

## Fake ops

`ops/moe/prefill_fakes.py` registers the fakes. Add one line to `fake_ops.py` once the csrc files are in the
build:

```python
from .ops.moe import prefill_fakes  # noqa: F401,E402  (czie_moe_mx_* fakes)
```

The loader imports `fake_ops` when the library opens and fails with `NativeLoadError` if the library lacks an op
that a fake names, so do not add the import before the library carries the ops.

## Warmup and CUDA graphs

- `prepare_routed_moe_prefill(experts)` (in `post_load_weights`, above) encodes and uploads the TMA descriptors.
  The upload is a blocking H2D copy, so it must not happen during capture: `czie_moe_mx_*` refuse to build a
  missing descriptor while the stream is capturing.
- The Triton kernels JIT-compile per bucket and per integer specialization (divisible by 16 or not) on first use,
  which takes seconds. Call `warmup_routed_moe_prefill(experts)` once for the first MoE layer, after
  preparation and before the KV cache is sized. The compiled kernels are shared by every layer. It runs
  T = 343 / 352 / 1281 / 1296 / 3073 / 3088 / 6145 / 6160 (two per bucket) and then `empty_cache()`. A request
  whose shape hits a not-yet-compiled specialization compiles once, eagerly.
- Capture: the path has no host sync and fixed shapes per T (device routing, device tile tables), so it can be
  captured. The gate takes captured calls only for prepared layers, and the Triton kernels must be warm before
  capture. Eager prefill is the expected use (this target captures decode only).
- Per-call temporaries at T = 8192 (P = 49152 pairs): x codes 40 MiB, hq 54 MiB, one w2 chunk partial
  `[P, 512]` FP32 96 MiB, y 80 MiB, plus routing arrays.

## Numerics

Same classes as czie (*exact* / *reordered* / *precision*, `PORTING_CZIE.md`):

- vs czie's reference `moe_experts` (dequantized GEMMs): *reordered*. Every product is the exact FP8 x FP4 product
  with power-of-two scales; FP32 tensor-core accumulation; the BF16 rounding of g / u, the SwiGLU, the route weight,
  the BF16 h and its 1x32 FP8 quant are the reference's; the route weight multiplies h before w2, as in czie's
  model (CUTLASS applies it after w2: a different rounding point from the current TRT-LLM path).
- TP2 x EP2: each rank's w2 rows are FP32 K-partials, summed per token in FP32 in increasing expert id, then
  rounded once to BF16 (czie branch 146 *precision*: the per-expert BF16 rounding of the unsplit reference
  cannot happen; czie GSM8K 194 vs 195). Bitwise czie `moe_experts_fp4_mx(...).to(bf16)` on the same half stacks.
- Within the port, bitwise: native w13 == Triton w13 (czie ideas 420 / 714 / 725), native w2 chunks == Triton chunks
  (623 / 736), chunked w2 + reduce == one launch + one reduce (413 / 672), xlarge BN128 == large BN256, fused-stack
  views == contiguous stacks, counting-sort routing == sort routing (685). All are deterministic (no atomics) and repeat-bitwise.
- Unit tests: `REL_L2_MAX = 1e-3` against a plain-torch reference with FP64 GEMMs, the bitwise identities above,
  swizzled scales == raw scales (every bucket), the scale addressing vs `block_scale_interleave` (CPU), `quant_act`
  bitwise `qdq_fp8`, and exact E2M1 -> E4M3 widening.

## Not ported

- czie settings and their off arms: `DSV41_MX_CFG_V2` False (`MX_CFG` v1 tiles), `DSV41_MX_FALLBACK_TILES` False,
  `DSV41_MX_NATIVE13*` False, `DSV41_MX_NATIVE2` False / other bucket sets, `DSV41_MX_W2_CHUNKS` overrides. Constants
  are at main's served values. `moe_fp4_native.w13_native` (the non-persistent native w13, superseded by WS),
  `w13_ws_kernel` and epilogue modes 0..2, the w2 cfg arms other than 0, the `ctas` / `evict` overrides, the
  `DISCARD` arm of the chunk reduce, split-K `SPLIT > 1` of `_mx_grouped_kernel` (decode buckets only), the
  `WS_PROBE_*` hooks.
- `mx_kstep.py`: the decode split-K FP8 GEMM k-step helpers. The prefill MoE does not use them; they belong with the
  decode dense linears.
- czie's burst-DP packed MoE input (`_mx_device(xqs=)`, idea 669): this target has no burst-DP.
- The `y_dtype=float32` routed output (czie FP32 combine): TRT-LLM's MoE all-reduce runs in BF16, so this path stores
  BF16 (czie's `moe_experts_bf16` grouped side).
- The decode port's one-launch route (`route.py`) and the prefill `route_device` are not merged.

## Risks

- Never compiled or run. The CUDA was transcribed from czie with only the expert-stride and swizzled-scale-address
  changes, but includes, `120f` acceptance of the block-scale `mma` / `ldmatrix b4x16_p64`, and the `TLLM_*` macros
  still need a build.
- TMA over row-slice views: each descriptor spans `(E - 1) * 2I + I` rows from the view's first byte, and a box never
  crosses an expert (N % BN == 0). Verified by `test_fused_w3_w1_views_are_bitwise_contiguous_stacks` once it runs.
- Speed of the swizzled scale reads (unmeasured; czie measured raw rows): a warp's 32 scale words are now 16 B apart
  (one 512-byte span) instead of K/32 B apart, so fewer sectors per load; the address math is hoisted out of the K
  loops. Compare prefill MoE times in the first GPU sweep.
- JIT stalls on unseen Triton specializations (see Warmup).
- Hidden size: `FALLBACK_TILES` is keyed on (5120, 1152). Another hidden size would take the generic tile fallback,
  which can turn off the 'mid' chunking (still correct, possibly slower).
