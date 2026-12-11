# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dynamic 1x128 block-FP8 quantization of BF16 rows: e4m3 codes and one FP32 scale per 128
columns of a row, with scales returned K-block-major (`[ceil(K/128), M]`) on the sm_100 family.

Adapted from `models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/quantization/fp8_quantize_1x128.py`
and `models/qwen4_exp/ops/quantization/fp8_quantize_1x128.py`, wrapping the compiled-in C++ op
`torch.ops.trtllm.fp8_quantize_1x128` (`cpp/tensorrt_llm/thop/fp8Quantize.cpp`:
`fp8_quantize_1x128` -> `fp8CS1x128` -> `launch_scale_1x128`). Certified across Hy4-Flash's
block-FP8 linear, LatentMoE, DFly2, and attention-DP gathered shapes.
"""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: Columns per scale block.
BLOCK = 128

#: Largest finite float8_e4m3fn magnitude.
E4M3_MAX = 448.0

#: The kernel's amax floor, as the bf16 constant it compares against:
#: bfloat16(1e-10) == 1.000444171950221e-10.
AMAX_FLOOR = float(torch.tensor(1e-10, dtype=torch.bfloat16))

#: Tolerance gate for fp32 scale ulp difference (admits FAST_MATH=ON approximate divisions,
#: up to 2 ulp per division across two chained divisions).
SCALE_ULP_GATE = 4


def block_scales(input: torch.Tensor, use_ue8m0: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """`(quant_scale, dequant_scale)`, each `[M, ceil(K/128)]` fp32, exactly rounded.

    The amax runs in bf16, as the kernel's running maximum does (exact: `|x|` of a bf16 is a
    bf16), floored at `AMAX_FLOOR`; a short tail block takes the amax of its own elements. The
    kernel multiplies by the first before rounding to e4m3 and returns the second.

    Every quotient is a tensor-by-tensor division: torch evaluates `scalar / tensor` as a
    reciprocal times the scalar, which is two roundings and can sit one ulp off the quotient.
    """
    rows, cols = input.shape
    nb = (cols + BLOCK - 1) // BLOCK
    mag = torch.nn.functional.pad(input.abs(), (0, nb * BLOCK - cols))
    amax = mag.reshape(rows, nb, BLOCK).amax(dim=2).float().clamp(min=AMAX_FLOOR)
    one = torch.ones_like(amax)
    qs = torch.full_like(amax, E4M3_MAX) / amax
    if not use_ue8m0:
        return qs, one / qs
    raw = one / qs
    mant, exp = torch.frexp(raw)
    ds = torch.ldexp(one, torch.where(mant == 0.5, exp - 1, exp))
    return one / ds, ds


class Fp8Quantize1x128(OpWrapper):
    """Quantize a bf16 `[M, K]` matrix to e4m3 with one fp32 scale per 1x128 row block.

    Per row `m` and block `b` of 128 consecutive columns (the last one short when
    `K % 128 != 0`): `amax = max(|x[m, block]|, bf16(1e-10))`, `data = e4m3(x * (448 / amax))`
    saturating at +-448, `scales[b, m] = 1 / (448 / amax)`. Returns `(data [M, K]
    float8_e4m3fn, scales [ceil(K/128), M] fp32)`; `data * scales.t()` (each scale repeated
    over its 128 columns) reconstructs `x`.

    The scales are TRANSPOSED, K-block-major: `[ceil(K/128), M]`, the layout
    `cute_dsl_fp8_gemm_blackwell` and `fp8_block_scale_moe_runner` read on the sm_100 family.
    Pass them on as returned. With `use_ue8m0=False` each scale is the plain `amax / 448`;
    `use_ue8m0=True` rounds every scale up to a power of two -- a different quantization of
    the same input, not a layout choice.

    Fusion boundary: the amax reduction, scaling, rounding and the compaction of the scales
    into `[ceil(K/128), M]` are inside; no GEMM is fused.
    """

    ARCHS: frozenset[Arch] = frozenset({Arch.SM_103})

    # spec: rows, cols, use_ue8m0, capture (optional bool: CUDA-graph capture + 2-step replay).
    CELLS: tuple[Cell, ...] = (
        # Backbone hidden width (3072): linear_gate (layers 1..41) & DFly2 linear_gate / gate_up.
        Cell(
            why="decode single row (non-mult-of-4 compacting copy) at hidden 3072, captured",
            spec=dict(rows=1, cols=3072, use_ue8m0=False, capture=True),
        ),
        Cell(
            why="5 rows (non-mult-of-4 padded allocation and compacting copy) at hidden 3072",
            spec=dict(rows=5, cols=3072, use_ue8m0=False),
        ),
        Cell(
            why="dflash single-request block width 6 (6 % 4 == 2 copy) at hidden 3072, captured",
            spec=dict(rows=6, cols=3072, use_ue8m0=False, capture=True),
        ),
        Cell(
            why="24 rows == 3072/128: square scale buffer where transpose is undetectable",
            spec=dict(rows=24, cols=3072, use_ue8m0=False),
        ),
        Cell(
            why="max captured decode batch (64 rows) at hidden 3072, captured",
            spec=dict(rows=64, cols=3072, use_ue8m0=False, capture=True),
        ),
        Cell(
            why="dflash max captured verify/draft (64 x 6 = 384 rows) at hidden 3072, captured",
            spec=dict(rows=384, cols=3072, use_ue8m0=False, capture=True),
        ),
        Cell(
            why="chunked prefill chunk (512 rows) at hidden 3072",
            spec=dict(rows=512, cols=3072, use_ue8m0=False),
        ),
        Cell(
            why="max_seq_len prefill (5120 rows) at hidden 3072",
            spec=dict(rows=5120, cols=3072, use_ue8m0=False),
        ),
        Cell(
            why="envelope max_num_tokens prefill (8192 rows) at hidden 3072",
            spec=dict(rows=8192, cols=3072, use_ue8m0=False),
        ),
        # LatentMoE routed_expert_hidden_size (1536), including dep4 gathered decode & prefill.
        Cell(
            why="LatentMoE single-token decode at latent width 1536",
            spec=dict(rows=1, cols=1536, use_ue8m0=False),
        ),
        Cell(
            why="12 rows == 1536/128: square scale buffer at latent width 1536",
            spec=dict(rows=12, cols=1536, use_ue8m0=False),
        ),
        Cell(
            why="dep4 gathered max captured decode (4 x 64 = 256 rows) at latent 1536, captured",
            spec=dict(rows=256, cols=1536, use_ue8m0=False, capture=True),
        ),
        Cell(
            why="dflash max captured verify (64 x 6 = 384 rows) at latent 1536, captured",
            spec=dict(rows=384, cols=1536, use_ue8m0=False, capture=True),
        ),
        Cell(
            why="LatentMoE max_num_tokens prefill (8192 rows) at latent width 1536",
            spec=dict(rows=8192, cols=1536, use_ue8m0=False),
        ),
        Cell(
            why="dep4 gathered worst-case prefill (4 x 8192 = 32768 rows) at latent width 1536",
            spec=dict(rows=32768, cols=1536, use_ue8m0=False),
        ),
        # q_b_proj (q_lora=1024) and tep8 sparse o_proj (4 x 256 = 1024).
        Cell(
            why="q_b_proj / tep8 sparse o_proj (1024) at dflash max verify 384 rows, captured",
            spec=dict(rows=384, cols=1024, use_ue8m0=False, capture=True),
        ),
        Cell(
            why="q_b_proj / tep8 sparse o_proj (1024) at max_num_tokens 8192 rows",
            spec=dict(rows=8192, cols=1024, use_ue8m0=False),
        ),
        # DFly2 dense MLP down_proj at tep8 (9216 / 8 = 1152).
        Cell(
            why="dflash dense MLP down_proj tep8 (1152) at max draft 384 rows, captured",
            spec=dict(rows=384, cols=1152, use_ue8m0=False, capture=True),
        ),
        Cell(
            why="width 1152 at envelope max 8192 rows",
            spec=dict(rows=8192, cols=1152, use_ue8m0=False),
        ),
        # o_proj at tp4/tep4 sparse (8 x 256 = 2048) and tep8 SWA (8 x 256 = 2048).
        Cell(
            why="o_proj tp4/tep4 sparse & tep8 SWA (2048) at max captured decode 64, captured",
            spec=dict(rows=64, cols=2048, use_ue8m0=False, capture=True),
        ),
        Cell(
            why="o_proj width 2048 at max_num_tokens 8192 rows",
            spec=dict(rows=8192, cols=2048, use_ue8m0=False),
        ),
        # DFly2 dense MLP down_proj at tp4/tep4 (9216 / 4 = 2304).
        Cell(
            why="dflash dense MLP down_proj tp4/tep4 (2304) at max draft 384 rows, captured",
            spec=dict(rows=384, cols=2304, use_ue8m0=False, capture=True),
        ),
        Cell(
            why="width 2304 at envelope max 8192 rows",
            spec=dict(rows=8192, cols=2304, use_ue8m0=False),
        ),
        # o_proj at tp4/tep4 SWA (16 x 256 = 4096) and tep2 sparse (16 x 256 = 4096).
        Cell(
            why="o_proj tp4/tep4 SWA & tep2 sparse (4096) at max captured decode 64, captured",
            spec=dict(rows=64, cols=4096, use_ue8m0=False, capture=True),
        ),
        Cell(
            why="o_proj width 4096 at max_num_tokens 8192 rows",
            spec=dict(rows=8192, cols=4096, use_ue8m0=False),
        ),
        # DFly2 dense MLP down_proj at tep2 (9216 / 2 = 4608).
        Cell(
            why="dflash dense MLP down_proj tep2 (4608) at max draft 384 rows",
            spec=dict(rows=384, cols=4608, use_ue8m0=False),
        ),
        Cell(
            why="width 4608 at envelope max 8192 rows",
            spec=dict(rows=8192, cols=4608, use_ue8m0=False),
        ),
        # o_proj at dep4 sparse (32 x 256 = 8192) and tep2 SWA (32 x 256 = 8192).
        Cell(
            why="o_proj dep4 sparse & tep2 SWA (8192) at max captured decode 64, captured",
            spec=dict(rows=64, cols=8192, use_ue8m0=False, capture=True),
        ),
        Cell(
            why="o_proj width 8192 at max_num_tokens 8192 rows",
            spec=dict(rows=8192, cols=8192, use_ue8m0=False),
        ),
        # DFly2 dense MLP down_proj at dep4 (9216).
        Cell(
            why="dflash dense MLP down_proj dep4 (9216) at max draft 384 rows",
            spec=dict(rows=384, cols=9216, use_ue8m0=False),
        ),
        Cell(
            why="width 9216 at envelope max 8192 rows",
            spec=dict(rows=8192, cols=9216, use_ue8m0=False),
        ),
        # o_proj at dep4 SWA (64 x 256 = 16384): widest FP8 GEMM input.
        Cell(
            why="o_proj dep4 SWA (16384) at max captured decode 64 rows, captured",
            spec=dict(rows=64, cols=16384, use_ue8m0=False, capture=True),
        ),
        Cell(
            why="o_proj dep4 SWA widest width 16384 at max_num_tokens 8192 rows",
            spec=dict(rows=8192, cols=16384, use_ue8m0=False),
        ),
    )

    note = """
    Metadata consumed: none. The returned scale layout is chosen by an architecture query
    (`isSM100Family()` in `cpp/tensorrt_llm/thop/fp8Quantize.cpp`): on the sm_100 family
    (including sm_103) the op returns contiguous 2-D `[ceil(K/128), M]` fp32 scales; off that
    family it returns a 1-D padded buffer instead.

    Preconditions, enforced loudly by the C++ op (`fp8Quantize.cpp`): `input` must be CUDA,
    contiguous, 2-D (`[M, K]`), `bfloat16`, `M <= INT32_MAX`, `K <= INT32_MAX`, and
    `K % 16 == 0`. Consumers requiring `K % 128 == 0` (`cute_dsl_fp8_gemm_blackwell`,
    `fp8_block_scale_moe_runner`) own that stricter constraint; all 11 Hy4-Flash widths are
    exact multiples of 128.

    `data` is a leading-row view of an allocation padded to a multiple of 4 rows; the padded
    rows are uninitialized, so a raw-pointer reader must stop at `M`. At a row count that is a
    multiple of 4 nothing is padded and `scales` is the kernel's own buffer; otherwise `scales`
    is a compacting copy (`.slice(1, 0, m).contiguous()`).

    At `M == K/128` the scales are square (e.g. 24 rows at K=3072, 12 at K=1536, 8 at K=1024,
    128 at K=16384), so a consumer that reads them token-major passes every shape check and is
    silently wrong.

    Source: compiled-in C++ kernel `torch.ops.trtllm.fp8_quantize_1x128`
    (`cpp/tensorrt_llm/thop/fp8Quantize.cpp`: `fp8_quantize_1x128` ->
    `CutlassFp8BlockScaleGemmRunner::fp8CS1x128` -> `launch_scale_1x128` in
    `fp8_blockscale_gemm_kernel.cuh`). At every cell (`K % 8 == 0`, 16-byte aligned input,
    8-byte aligned output), `launch_scale_1x128` dispatches the vectorized persistent kernel
    `scale_1x128_vec_kernel` (`kNumDeviceSMs * 8` blocks of 256 threads; on GB300 with 152 SMs,
    one grid sweep processes 19,456 1x128 groups).

    Measured on GB300 (`sm_103`): every certified cell (all 11 Hy4-Flash widths 1024..16384
    across rows 1..8192 and dep4-gathered 256/32768 at width 1536) is 0 fp32 ulp scale error
    and 100.0000% bit-exact in e4m3 codes against `reference` (default IEEE division build;
    the test's `SCALE_ULP_GATE=4` and `TIE_REL_GATE` band also admits `FAST_MATH=ON` builds).
    All 13 CUDA-graph captured cells (including non-multiple-of-4 row counts 1 and 6, plus 64,
    256, 384) replay bitwise identically to eager over two distinct activation steps, and
    side-stream calls match the default stream bitwise. All-zero blocks match `AMAX_FLOOR`.

    Index boundaries: `scale_1x128_vec_kernel` computes all offsets (`num_groups`,
    `stride_scale_dim_y`, `offset`) in 64-bit `size_t`, avoiding 2^31-element int32 overflow.
    In `getActScaleSize` (`fp8_blockscale_gemm.cu`), `shape_m_4_align * div_up(shape_k, 128)`
    is int32, overflowing only past `2^31` scale elements (`M >= 16,777,216` at `K=16384`),
    which is >500x above the runtime envelope (`M <= 8192` non-gathered, `M <= 32768` at
    `K=1536` dep4 gathered).

    Not certified: `M == 0`, short tail blocks (`K % 128 != 0`), `inf` / `NaN` inputs,
    `use_ue8m0=True`, the element-wise fallback kernel `scale_1x128_kernel` (unaligned
    storage offset), architectures other than `sm_103`, and non-listed widths/rows above the
    envelope.
    """

    def __call__(
        self,
        input: torch.Tensor,
        use_ue8m0: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.ops.trtllm.fp8_quantize_1x128(input, use_ue8m0)

    def reference(
        self,
        input: torch.Tensor,
        use_ue8m0: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`(data, scales[ceil(K/128), M])` from exactly rounded fp32 divisions, as a fresh
        contiguous pair.

        No matmul, so nothing here depends on the TF32 setting.
        """
        qs, ds = block_scales(input, use_ue8m0)
        cols = qs.repeat_interleave(BLOCK, dim=1)[:, : input.shape[1]]
        data = (input.float() * cols).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
        return data, ds.t().contiguous()


fp8_quantize_1x128 = Fp8Quantize1x128()
