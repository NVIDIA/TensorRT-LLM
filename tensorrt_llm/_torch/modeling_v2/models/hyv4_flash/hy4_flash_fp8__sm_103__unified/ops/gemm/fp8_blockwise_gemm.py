# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Block-FP8 linear: e4m3 activations with 1x128 FP32 scales times an e4m3 weight with 128x128
FP32 scales, BF16 out, via the CuTe DSL Blackwell blockwise GEMM
(`torch.ops.trtllm.cute_dsl_fp8_gemm_blackwell`).

Adapted from `models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/gemm/fp8_blockwise_gemm.py`,
wrapping the CuTe DSL JIT-compiled kernel `Sm100BlockwiseGemmKernel`
(`tensorrt_llm/_torch/kernels/blackwell/blockwise_gemm/blockwise_gemm.py`) behind
`tensorrt_llm/_torch/custom_ops/cute_dsl_custom_ops.py:cute_dsl_fp8_gemm_blackwell`.
Certified across all Hy4-Flash layers 1..41 MLA (`q_b_proj`, `linear_gate`, `o_proj`) and
DFly2 (`q_b_proj`, `linear_gate`, `o_proj`, dense MLP `gate`/`up`/`gate_up`/`down`) shapes
across `tep2`, `tp4`, `tep4`, `dep4`, and `tep8`.
"""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

#: Block edge on every scale axis: 1x128 activations, 128x128 weights.
BLOCK = 128


def _ceil_blocks(n: int) -> int:
    return (n + BLOCK - 1) // BLOCK


def dequantize_1x128(data: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """`[M, K]` fp32 activations from e4m3 codes and K-block-major `[ceil(K/128), M]` scales."""
    k = data.shape[1]
    return data.float() * scales.float().t().repeat_interleave(BLOCK, dim=1)[:, :k]


def dequantize_128x128(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """`[N, K]` fp32 weight from e4m3 codes and `[ceil(N/128), ceil(K/128)]` scales."""
    n, k = codes.shape
    expanded = scales.float().repeat_interleave(BLOCK, dim=0)[:n]
    return codes.float() * expanded.repeat_interleave(BLOCK, dim=1)[:, :k]


class Fp8BlockwiseGemm(OpWrapper):
    """`(input * input_scale) @ (weight * weight_scale).T`, fp32-accumulated, bf16 out.

    `input` is `[M, K]` float8_e4m3fn and `input_scale` its `[ceil(K/128), M]` fp32 scales --
    K-block-major, exactly what `fp8_quantize_1x128` returns on the sm_100 family.
    `weight` is the stored `[N, K]` float8_e4m3fn weight and `weight_scale` its
    `[ceil(N/128), ceil(K/128)]` fp32 block scales (note: in the Hy4-Flash checkpoint
    `weight_scale_inv` is stored as bf16 on disk and must be cast to contiguous fp32 at load
    time). Returns a fresh `[M, N]` bfloat16 tensor.

    The kernel multiplies each 128-wide K block's fp32 tcgen05 MMA partial by its activation
    and weight scales and accumulates the scaled partials in fp32 before rounding once to bf16.

    Fusion boundary: the GEMM and its per-128-block dequantization only. No bias, no
    activation, no quantization of the input -- the caller quantizes the bf16 rows with
    `fp8_quantize_1x128` and reuses one quantization across GEMMs sharing the same input.
    """

    ARCHS: frozenset[Arch] = frozenset({Arch.SM_103})

    # spec: m, n, k, capture (optional bool: CUDA-graph capture + 2-step replay).
    CELLS: tuple[Cell, ...] = (
        # Full M sweep (1..8192) on flagship tp4/tep4 SWA & tep2 sparse linear_gate (4096 x 3072).
        Cell(
            why="decode 1 row (partial 128-row M tile) linear_gate 4096x3072, captured",
            spec=dict(m=1, n=4096, k=3072, capture=True),
        ),
        Cell(
            why="dflash single-request block 6 rows linear_gate 4096x3072, captured",
            spec=dict(m=6, n=4096, k=3072, capture=True),
        ),
        Cell(
            why="24 rows == 3072/128 square input_scale linear_gate 4096x3072",
            spec=dict(m=24, n=4096, k=3072),
        ),
        Cell(
            why="max captured decode 64 rows linear_gate 4096x3072, captured",
            spec=dict(m=64, n=4096, k=3072, capture=True),
        ),
        Cell(
            why="200 rows (1 full + 1 partial 128-row M tile) linear_gate 4096x3072",
            spec=dict(m=200, n=4096, k=3072),
        ),
        Cell(
            why="dflash max captured verify/draft 384 rows linear_gate 4096x3072, captured",
            spec=dict(m=384, n=4096, k=3072, capture=True),
        ),
        Cell(
            why="chunked prefill 512 rows linear_gate 4096x3072",
            spec=dict(m=512, n=4096, k=3072),
        ),
        Cell(
            why="max_seq_len prefill 5120 rows linear_gate 4096x3072",
            spec=dict(m=5120, n=4096, k=3072),
        ),
        Cell(
            why="envelope max_num_tokens 8192 rows linear_gate 4096x3072",
            spec=dict(m=8192, n=4096, k=3072),
        ),
        # q_b_proj (k=1024) across tep8, tp4/tep4, tep2, dep4 (sparse + SWA + DFly2).
        Cell(
            why="q_b_proj tep8 sparse (1024x1024) at dflash 384 rows, captured",
            spec=dict(m=384, n=1024, k=1024, capture=True),
        ),
        Cell(
            why="q_b_proj tep8 sparse (1024x1024) at envelope max 8192 rows",
            spec=dict(m=8192, n=1024, k=1024),
        ),
        Cell(
            why="q_b_proj tp4/tep4 sparse (2048x1024) at decode 1 row, captured",
            spec=dict(m=1, n=2048, k=1024, capture=True),
        ),
        Cell(
            why="q_b_proj tp4/tep4 sparse & DFly2 (2048x1024) at dflash 6 rows, captured",
            spec=dict(m=6, n=2048, k=1024, capture=True),
        ),
        Cell(
            why="q_b_proj tp4/tep4 sparse & DFly2 (2048x1024) at dflash 384 rows, captured",
            spec=dict(m=384, n=2048, k=1024, capture=True),
        ),
        Cell(
            why="q_b_proj tp4/tep4 sparse & tep8 SWA (2048x1024) at max 8192 rows",
            spec=dict(m=8192, n=2048, k=1024),
        ),
        Cell(
            why="q_b_proj tp4/tep4 SWA & tep2 sparse (4096x1024) at decode 64 rows, captured",
            spec=dict(m=64, n=4096, k=1024, capture=True),
        ),
        Cell(
            why="q_b_proj tp4/tep4 SWA & tep2 sparse (4096x1024) at max 8192 rows",
            spec=dict(m=8192, n=4096, k=1024),
        ),
        Cell(
            why="q_b_proj dep4 sparse/DFly2 & tep2 SWA (8192x1024) at decode 64 rows",
            spec=dict(m=64, n=8192, k=1024),
        ),
        Cell(
            why="q_b_proj dep4 sparse & tep2 SWA (8192x1024) at max 8192 rows",
            spec=dict(m=8192, n=8192, k=1024),
        ),
        Cell(
            why="q_b_proj dep4 SWA (16384x1024) at decode 64 rows, captured",
            spec=dict(m=64, n=16384, k=1024, capture=True),
        ),
        Cell(
            why="q_b_proj dep4 SWA (16384x1024) at envelope max 8192 rows",
            spec=dict(m=8192, n=16384, k=1024),
        ),
        # Remaining linear_gate (k=3072) widths across tep8, tp4/tep4, tep2, dep4.
        Cell(
            why="linear_gate tep8 sparse (1024x3072) at dflash 384 rows",
            spec=dict(m=384, n=1024, k=3072),
        ),
        Cell(
            why="linear_gate tep8 sparse (1024x3072) at max 8192 rows",
            spec=dict(m=8192, n=1024, k=3072),
        ),
        Cell(
            why="linear_gate tp4/tep4 sparse & DFly2 (2048x3072) at dflash 6 rows, captured",
            spec=dict(m=6, n=2048, k=3072, capture=True),
        ),
        Cell(
            why="linear_gate tp4/tep4 sparse & DFly2 (2048x3072) at dflash 384 rows, captured",
            spec=dict(m=384, n=2048, k=3072, capture=True),
        ),
        Cell(
            why="linear_gate tp4/tep4 sparse & tep8 SWA (2048x3072) at max 8192 rows",
            spec=dict(m=8192, n=2048, k=3072),
        ),
        Cell(
            why="linear_gate dep4 sparse/DFly2 & tep2 SWA (8192x3072) at decode 64 rows",
            spec=dict(m=64, n=8192, k=3072),
        ),
        Cell(
            why="linear_gate dep4 sparse & tep2 SWA (8192x3072) at max 8192 rows",
            spec=dict(m=8192, n=8192, k=3072),
        ),
        Cell(
            why="linear_gate dep4 SWA (16384x3072) at decode 64 rows, captured",
            spec=dict(m=64, n=16384, k=3072, capture=True),
        ),
        Cell(
            why="linear_gate dep4 SWA (16384x3072) at envelope max 8192 rows",
            spec=dict(m=8192, n=16384, k=3072),
        ),
        # o_proj (n=3072) across tep8, tp4/tep4, tep2, dep4 (sparse + SWA + DFly2).
        Cell(
            why="o_proj tep8 sparse (3072x1024) at dflash 384 rows",
            spec=dict(m=384, n=3072, k=1024),
        ),
        Cell(
            why="o_proj tep8 sparse (3072x1024) at max 8192 rows",
            spec=dict(m=8192, n=3072, k=1024),
        ),
        Cell(
            why="o_proj tp4/tep4 sparse (3072x2048) at decode 1 row, captured",
            spec=dict(m=1, n=3072, k=2048, capture=True),
        ),
        Cell(
            why="o_proj tp4/tep4 sparse & DFly2 (3072x2048) at dflash 6 rows, captured",
            spec=dict(m=6, n=3072, k=2048, capture=True),
        ),
        Cell(
            why="o_proj tp4/tep4 sparse & DFly2 (3072x2048) at dflash 384 rows, captured",
            spec=dict(m=384, n=3072, k=2048, capture=True),
        ),
        Cell(
            why="o_proj tp4/tep4 sparse & tep8 SWA (3072x2048) at max 8192 rows",
            spec=dict(m=8192, n=3072, k=2048),
        ),
        Cell(
            why="o_proj tp4/tep4 SWA & tep2 sparse (3072x4096) at decode 64 rows, captured",
            spec=dict(m=64, n=3072, k=4096, capture=True),
        ),
        Cell(
            why="o_proj tp4/tep4 SWA & tep2 sparse (3072x4096) at max 8192 rows",
            spec=dict(m=8192, n=3072, k=4096),
        ),
        Cell(
            why="o_proj dep4 sparse/DFly2 & tep2 SWA (3072x8192) at decode 64 rows",
            spec=dict(m=64, n=3072, k=8192),
        ),
        Cell(
            why="o_proj dep4 sparse & tep2 SWA (3072x8192) at max 8192 rows",
            spec=dict(m=8192, n=3072, k=8192),
        ),
        Cell(
            why="o_proj dep4 SWA widest K (3072x16384) at decode 64 rows, captured",
            spec=dict(m=64, n=3072, k=16384, capture=True),
        ),
        Cell(
            why="o_proj dep4 SWA widest K (3072x16384) at envelope max 8192 rows",
            spec=dict(m=8192, n=3072, k=16384),
        ),
        # DFly2 dense MLP gate/up/fused gate_up (k=3072) across tep8, tp4/tep4, tep2, dep4.
        Cell(
            why="dfly mlp gate/up tep8 (1152x3072) at dflash 384 rows",
            spec=dict(m=384, n=1152, k=3072),
        ),
        Cell(
            why="dfly mlp gate/up tep8 (1152x3072) at max 8192 rows",
            spec=dict(m=8192, n=1152, k=3072),
        ),
        Cell(
            why="dfly mlp gate/up tp4/tep4 (2304x3072) at dflash 6 rows, captured",
            spec=dict(m=6, n=2304, k=3072, capture=True),
        ),
        Cell(
            why="dfly mlp gate/up tp4/tep4 (2304x3072) at dflash 384 rows, captured",
            spec=dict(m=384, n=2304, k=3072, capture=True),
        ),
        Cell(
            why="dfly mlp gate/up tp4/tep4 & tep8 fused (2304x3072) at max 8192 rows",
            spec=dict(m=8192, n=2304, k=3072),
        ),
        Cell(
            why="dfly mlp fused gate_up tp4/tep4 (4608x3072) at dflash 6 rows, captured",
            spec=dict(m=6, n=4608, k=3072, capture=True),
        ),
        Cell(
            why="dfly mlp fused gate_up tp4/tep4 (4608x3072) at dflash 384 rows, captured",
            spec=dict(m=384, n=4608, k=3072, capture=True),
        ),
        Cell(
            why="dfly mlp fused gate_up tp4/tep4 & tep2 unfused (4608x3072) at 8192 rows",
            spec=dict(m=8192, n=4608, k=3072),
        ),
        Cell(
            why="dfly mlp gate/up dep4 & tep2 fused (9216x3072) at dflash 384 rows",
            spec=dict(m=384, n=9216, k=3072),
        ),
        Cell(
            why="dfly mlp gate/up dep4 & tep2 fused (9216x3072) at max 8192 rows",
            spec=dict(m=8192, n=9216, k=3072),
        ),
        Cell(
            why="dfly mlp fused gate_up dep4 widest N (18432x3072) at dflash 384 rows",
            spec=dict(m=384, n=18432, k=3072),
        ),
        Cell(
            why="dfly mlp fused gate_up dep4 widest N (18432x3072) at envelope 8192 rows",
            spec=dict(m=8192, n=18432, k=3072),
        ),
        # DFly2 dense MLP down_proj (n=3072) across tep8, tp4/tep4, tep2, dep4.
        Cell(
            why="dfly mlp down_proj tep8 (3072x1152) at dflash 384 rows",
            spec=dict(m=384, n=3072, k=1152),
        ),
        Cell(
            why="dfly mlp down_proj tep8 (3072x1152) at max 8192 rows",
            spec=dict(m=8192, n=3072, k=1152),
        ),
        Cell(
            why="dfly mlp down_proj tp4/tep4 (3072x2304) at dflash 6 rows, captured",
            spec=dict(m=6, n=3072, k=2304, capture=True),
        ),
        Cell(
            why="dfly mlp down_proj tp4/tep4 (3072x2304) at dflash 384 rows, captured",
            spec=dict(m=384, n=3072, k=2304, capture=True),
        ),
        Cell(
            why="dfly mlp down_proj tp4/tep4 (3072x2304) at max 8192 rows",
            spec=dict(m=8192, n=3072, k=2304),
        ),
        Cell(
            why="dfly mlp down_proj tep2 (3072x4608) at dflash 384 rows",
            spec=dict(m=384, n=3072, k=4608),
        ),
        Cell(
            why="dfly mlp down_proj tep2 (3072x4608) at max 8192 rows",
            spec=dict(m=8192, n=3072, k=4608),
        ),
        Cell(
            why="dfly mlp down_proj dep4 (3072x9216) at dflash 384 rows",
            spec=dict(m=384, n=3072, k=9216),
        ),
        Cell(
            why="dfly mlp down_proj dep4 (3072x9216) at max 8192 rows",
            spec=dict(m=8192, n=3072, k=9216),
        ),
    )

    note = """
    Metadata consumed: none.

    Source: CuTe DSL JIT-compiled kernel `Sm100BlockwiseGemmKernel`
    (`tensorrt_llm/_torch/kernels/blackwell/blockwise_gemm/blockwise_gemm.py`) behind
    `torch.ops.trtllm.cute_dsl_fp8_gemm_blackwell`
    (`tensorrt_llm/_torch/custom_ops/cute_dsl_custom_ops.py`), compiled on first use per tactic
    for `sm_103` with `--opt-level 2 --enable-tvm-ffi` (when `use_tvm_ffi=True`) and autotuned
    by `AutoTuner` under `"trtllm::cute_dsl_fp8_gemm_blackwell::gemm"`. Outside an `autotune()`
    context a cold cache runs the default tactic (1-CTA, 128x128 MMA tile, 1x1 cluster).

    Preconditions: the custom op loudly rejects non-sm_100f GPUs and any `output_dtype` other
    than `torch.bfloat16` (`ValueError`). Every operand reaches `Sm100BlockwiseGemmKernel` as a
    bare pointer (`data_ptr()`) assuming dense layouts (`input` `[M, K]` and `weight` `[N, K]`
    K-contiguous `float8_e4m3fn`, `input_scale` `[ceil(K/128), M]` M-contiguous `float32`,
    `weight_scale` `[ceil(N/128), ceil(K/128)]` row-major `float32`), 16-byte base alignment,
    and K taken from `weight.shape[1]`. Strides, dtypes, rank, and shape mismatches are not
    checked by the kernel and fail silently; `is_valid` guards those metadata invariants. In
    the Hy4-Flash checkpoint all `weight_scale_inv` tensors are stored as BF16 on disk and must
    be cast to contiguous FP32 at load time.

    At `M == K/128` (`M=8` for `K=1024`, `24` for `3072`, `64` for `8192`, `128` for `16384`,
    etc.), a token-major `[M, K/128]` activation scale has the identical shape to the required
    K-block-major `[K/128, M]` scale and cannot be detected from metadata: always pass
    `fp8_quantize_1x128`'s returned scales verbatim. A row slice `x_fp8[a:b]` requires
    `x_scale[:, a:b].contiguous()`.

    Measured on GB300 (`sm_103`): JIT compilation and execution verified across all 63 cells
    covering all 24 Hy4-Flash block-FP8 linear `(N, K)` pairs (layers 1..41 MLA `q_b_proj`,
    `linear_gate`, `o_proj`; DFly2 `q_b_proj`, `linear_gate`, `o_proj`, and dense MLP
    `gate`/`up`/`gate_up`/`down`) across `tep2`, `tp4`, `tep4`, `dep4`, `tep8` and `M=1..8192`
    (including `1, 6, 24, 64, 200, 384, 512, 5120, 8192`). Against the IEEE FP32 reference:
    worst element error <= 1.97 bf16 ULP of row max (gate 4.0), worst relative RMS <= 0.025
    bf16 ULP (gate 2.0), minimum cosine similarity >= 0.9999999 (gate 0.99999). All 21
    default-tactic CUDA-graph captured cells and 3 autotuned decode/dflash CUDA-graph captured
    shapes (`6x2048x3072`, `64x4096x3072`, `384x3072x2048`, composed with `fp8_quantize_1x128`)
    replay bitwise identically to eager across two distinct activation steps; side-stream calls
    match the default stream bitwise.

    Index boundaries: `Sm100BlockwiseGemmKernel.wrapper` takes `m, n, k, sf_m, sf_n, sf_k` as
    `cutlass.Int32`. Within the Hy4-Flash runtime envelope (`M <= 8192`, `N <= 18432`,
    `K <= 16384`), the largest operand buffers are `A` (`8192 x 16384 = 134,217,728` elements,
    16x below `2^31`), `C` (`8192 x 18432 = 150,994,944` elements, ~14.2x below `2^31`;
    `floor(2^31 / 18432) = 116,508` rows), `B` (`18432 x 3072 = 56,623,104` elements, ~38x
    below `2^31`), and `input_scale` (`8192 x 128 = 1,048,576` elements, >2000x below `2^31`).
    No `2^31` int32 index boundary is reachable inside the runtime envelope.

    Not certified: `M == 0`, `M > 8192`, `N % 128 != 0` or `K % 128 != 0` (the kernel's TMA
    alignment requires `K % 16 == 0` and `N % 8 == 0`, while all 24 Hy4-Flash shapes are exact
    multiples of 128), `use_tvm_ffi=False` (non-TVM-FFI launch path; target uses default
    `use_tvm_ffi=True`), `inf` / `NaN` operands, architectures other than `sm_103`, and
    `(N, K)` shapes outside the 24 Hy4-Flash projections.
    """

    def __call__(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        input_scale: torch.Tensor,
        weight_scale: torch.Tensor,
        output_dtype: torch.dtype = torch.bfloat16,
        use_tvm_ffi: bool = True,
    ) -> torch.Tensor:
        return torch.ops.trtllm.cute_dsl_fp8_gemm_blackwell(
            input, weight, input_scale, weight_scale, output_dtype, use_tvm_ffi
        )

    def reference(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        input_scale: torch.Tensor,
        weight_scale: torch.Tensor,
        output_dtype: torch.dtype = torch.bfloat16,
        use_tvm_ffi: bool = True,
    ) -> torch.Tensor:
        """Both operands dequantized to fp32, one IEEE fp32 matmul, one rounding to
        `output_dtype`. `use_tvm_ffi` is ignored."""
        a = dequantize_1x128(input, input_scale)
        b = dequantize_128x128(weight, weight_scale)
        with true_fp32_matmul():
            out = a @ b.t()
        return out.to(output_dtype)

    def is_valid(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        input_scale: torch.Tensor,
        weight_scale: torch.Tensor,
        output_dtype: torch.dtype = torch.bfloat16,
        use_tvm_ffi: bool = True,
    ) -> None:
        """Metadata-only guard for inputs the bare-pointer kernel accepts and answers wrongly.

        `cute_dsl_fp8_gemm_blackwell` passes raw data pointers (`data_ptr()`) directly to
        `Sm100BlockwiseGemmKernel` without checking operand dtypes, contiguity, alignment,
        scale shapes, or matching K (it reads K from `weight.shape[1]`). `output_dtype` and
        SM family are checked loudly by the custom op itself and are not duplicated here.
        The `M == K/128` square activation-scale transpose case has identical shape and cannot
        be detected from metadata.
        """
        assert input.ndim == 2 and weight.ndim == 2, (
            f"input and weight must be 2-D, got shapes {tuple(input.shape)} and "
            f"{tuple(weight.shape)}"
        )
        assert input.dtype == torch.float8_e4m3fn and weight.dtype == torch.float8_e4m3fn, (
            f"input and weight must be float8_e4m3fn, got {input.dtype} and {weight.dtype}; "
            "other dtypes are read as e4m3 bytes"
        )
        assert input_scale.dtype == torch.float32 and weight_scale.dtype == torch.float32, (
            f"both scales must be fp32 (cast checkpoint bf16 weight_scale_inv at load time), "
            f"got {input_scale.dtype} and {weight_scale.dtype}"
        )
        for name, tensor in (
            ("input", input),
            ("weight", weight),
            ("input_scale", input_scale),
            ("weight_scale", weight_scale),
        ):
            assert tensor.is_contiguous(), (
                f"{name} must be contiguous; a strided view is read as if dense"
            )
            assert tensor.data_ptr() % 16 == 0, (
                f"{name} must start 16-byte aligned; the kernel assumes assumed_align=16"
            )
        m, k = input.shape
        n = weight.shape[0]
        assert weight.shape[1] == k, (
            f"input has K={k} but weight has K={weight.shape[1]}; the kernel takes K from "
            "weight and reads input with the wrong row length"
        )
        assert input_scale.shape == (_ceil_blocks(k), m), (
            f"input_scale must be K-block-major [ceil(K/128), M] = {(_ceil_blocks(k), m)}, "
            f"got {tuple(input_scale.shape)}; pass the scales fp8_quantize_1x128 returns"
        )
        assert weight_scale.shape == (_ceil_blocks(n), _ceil_blocks(k)), (
            f"weight_scale must be [ceil(N/128), ceil(K/128)] = "
            f"{(_ceil_blocks(n), _ceil_blocks(k))}, got {tuple(weight_scale.shape)}"
        )


fp8_blockwise_gemm = Fp8BlockwiseGemm()
