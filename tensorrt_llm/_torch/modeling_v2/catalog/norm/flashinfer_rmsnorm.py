# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""RMS normalization over the last dim via the flashinfer rmsnorm kernel.

Everything a target author needs in order to decide whether this op covers
their case is below, and all of it is checked: `reference` is what CI
compares the kernel against, and `CELLS` is what CI drives. Read the cell
list for the certified range.
"""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.flashinfer_utils import IS_FLASHINFER_AVAILABLE, get_env_enable_pdl

from .._op import Arch, Cell, OpWrapper

if IS_FLASHINFER_AVAILABLE:
    from flashinfer.norm import rmsnorm as _rmsnorm_into


class FlashinferRmsnorm(OpWrapper):
    """`x / sqrt(mean(x^2, -1) + eps) * weight`, one op call, new tensor out.

    Fusion boundary: normalization and weight scaling only. No residual add
    (`flashinfer_fused_add_rmsnorm`), no gemma `(1 + w)` form
    (`flashinfer_gemma_rmsnorm`), no quantization. `x` is not mutated.

    `x` may be a row-strided view -- the leading columns of a wider row, such
    as the latent `kv[:, :512]` of a 576-wide kv_a row -- and the result is
    still a new contiguous tensor; the `note` says which views are accepted.

    With `out`, the result is written there instead and `out` is returned:
    `x` itself (in place, the latent normalized inside its kv_a row, so the
    row is the `[RMSNorm(c_kv) | k_pe]` latent with no concatenation) or the
    leading columns of another buffer (a NoPE owner's 576-wide latent row,
    whose rope tail the caller keeps zero). The columns of the row outside
    `out` are not touched.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    # The widths the shipped targets normalize over are in this entry's test.
    # gpt-oss reaches this op only on its residual stream; deepseek reaches it
    # there and on the two lora ranks its MLA projects through, which is why
    # narrow rows are certified at all -- a 512-wide row is one 128-bit vector
    # per lane and takes a different path through the kernel than a 7168-wide
    # one.
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="prefill-shaped: enough rows to cross the kernel's grid tiling",
            spec=dict(shape=(2048, 7168), dtype=torch.bfloat16, eps=1e-6),
        ),
        # Width 3072 (hidden_size) at eps=1e-5 across decode, spec-verify, chunked and prefill rows.
        Cell(
            why="width 3072 eps=1e-5: m=1 single-token decode",
            spec=dict(shape=(1, 3072), dtype=torch.bfloat16, eps=1e-5),
        ),
        Cell(
            why="width 3072 eps=1e-5: m=6 spec-verify single request",
            spec=dict(shape=(6, 3072), dtype=torch.bfloat16, eps=1e-5),
        ),
        Cell(
            why="width 3072 eps=1e-5: m=64 max decode batch",
            spec=dict(shape=(64, 3072), dtype=torch.bfloat16, eps=1e-5),
        ),
        Cell(
            why="width 3072 eps=1e-5: m=384 max spec-verify batch",
            spec=dict(shape=(384, 3072), dtype=torch.bfloat16, eps=1e-5),
        ),
        Cell(
            why="width 3072 eps=1e-5: m=512 chunked prefill",
            spec=dict(shape=(512, 3072), dtype=torch.bfloat16, eps=1e-5),
        ),
        Cell(
            why="width 3072 eps=1e-5: m=5120 max_seq_len prefill",
            spec=dict(shape=(5120, 3072), dtype=torch.bfloat16, eps=1e-5),
        ),
        Cell(
            why="width 3072 eps=1e-5: m=8192 max_num_tokens prefill",
            spec=dict(shape=(8192, 3072), dtype=torch.bfloat16, eps=1e-5),
        ),
        # Width 1024 (q_lora_rank) at eps=1e-5 across decode, spec-verify and prefill rows.
        Cell(
            why="width 1024 eps=1e-5: m=1 decode",
            spec=dict(shape=(1, 1024), dtype=torch.bfloat16, eps=1e-5),
        ),
        Cell(
            why="width 1024 eps=1e-5: m=64 decode",
            spec=dict(shape=(64, 1024), dtype=torch.bfloat16, eps=1e-5),
        ),
        Cell(
            why="width 1024 eps=1e-5: m=384 spec-verify",
            spec=dict(shape=(384, 1024), dtype=torch.bfloat16, eps=1e-5),
        ),
        Cell(
            why="width 1024 eps=1e-5: m=8192 prefill",
            spec=dict(shape=(8192, 1024), dtype=torch.bfloat16, eps=1e-5),
        ),
        # Width 512 (kv_lora_rank) at eps=1e-5: contiguous and 576-strided in-place.
        Cell(
            why="width 512 contiguous eps=1e-5: m=1 decode",
            spec=dict(shape=(1, 512), dtype=torch.bfloat16, eps=1e-5),
        ),
        Cell(
            why="width 512 contiguous eps=1e-5: m=8192 prefill",
            spec=dict(shape=(8192, 512), dtype=torch.bfloat16, eps=1e-5),
        ),
        Cell(
            why="width 512 576-strided in-place eps=1e-5: m=1 decode (compact kernel)",
            spec=dict(shape=(1, 512), dtype=torch.bfloat16, eps=1e-5, row_stride=576, inplace=True),
        ),
        Cell(
            why="width 512 576-strided in-place eps=1e-5: m=64 decode (strided kernel)",
            spec=dict(
                shape=(64, 512), dtype=torch.bfloat16, eps=1e-5, row_stride=576, inplace=True
            ),
        ),
        Cell(
            why="width 512 576-strided in-place eps=1e-5: m=384 spec-verify (strided kernel)",
            spec=dict(
                shape=(384, 512), dtype=torch.bfloat16, eps=1e-5, row_stride=576, inplace=True
            ),
        ),
        Cell(
            why="width 512 576-strided in-place eps=1e-5: m=8192 prefill (strided kernel)",
            spec=dict(
                shape=(8192, 512), dtype=torch.bfloat16, eps=1e-5, row_stride=576, inplace=True
            ),
        ),
        # Width 128 (indexer key head_dim) at eps=1e-5 across decode, spec-verify and prefill rows.
        Cell(
            why="width 128 eps=1e-5: m=1 decode",
            spec=dict(shape=(1, 128), dtype=torch.bfloat16, eps=1e-5),
        ),
        Cell(
            why="width 128 eps=1e-5: m=384 spec-verify",
            spec=dict(shape=(384, 128), dtype=torch.bfloat16, eps=1e-5),
        ),
        Cell(
            why="width 128 eps=1e-5: m=8192 prefill",
            spec=dict(shape=(8192, 128), dtype=torch.bfloat16, eps=1e-5),
        ),
        # Width 1152 (vision adapter norm) at eps=1e-5.
        Cell(
            why="width 1152 eps=1e-5: m=4096 vision adapter",
            spec=dict(shape=(4096, 1152), dtype=torch.bfloat16, eps=1e-5),
        ),
    )

    note = """
    Registered only when flashinfer is importable (`IS_FLASHINFER_AVAILABLE`).

    The path the cells certify is FlashInfer's CuTe DSL kernel:
    `flashinfer.norm.rmsnorm` runs `rmsnorm_cute`
    (`flashinfer/norm/kernels/rmsnorm.py`) unless `FLASHINFER_USE_CUDA_NORM=1`
    is set or the installed CuTe DSL cannot target the device; then it runs
    the CUDA-JIT kernel, which this entry does not certify. For 3-D inputs
    `(batch, num_heads, hidden_size)`, `flashinfer.norm.rmsnorm` routes to
    `qk_rmsnorm_cute`, which this entry does not certify either. `rmsnorm_cute`
    compiles on the first call in a process for each (dtype, width, row
    layout): a compact kernel (`align128`) when input and output are contiguous
    as torch counts it, a strided one (`align16`, runtime int64 `div8` row
    stride) otherwise. A one-row view of a wider row is contiguous to torch, so
    it takes the compact kernel; measured at 1..8192 and 32768 rows on the
    576-strided latent: compact at 1 row, strided from 2. The cells drive both
    at width 512 and the compact one at every other width.

    PDL is controlled by `TRTLLM_ENABLE_PDL` (default on) inside the trtllm
    custom op; it changes scheduling, not results, and is not a cell axis.
    The cells run with it on.

    Row-strided input. `x` may be a view whose last dim is contiguous, whose
    row stride is a multiple of 8 elements and whose data is 16-byte aligned:
    the leading columns of a wider row. The result is a new contiguous tensor
    and the columns of the row outside `x` are not touched. Every other layout
    was measured to raise before the launch rather than answer, so `is_valid`
    does not restate them (the test pins each). Measured at width 512; every
    message carries the same signature, which names the width:
      last dim not contiguous (`buf[..., 0]` of a [T, 512, 2] buffer):
        ValueError: Mismatched mX.strides[1] on argument #0 when calling:
        `__call__(mX: Tensor([n0, 512], bfloat16), mW: Tensor([512],
        bfloat16), mY: Tensor([n0, 512], bfloat16), M: int64, eps: float32)`,
        expected to be 1
      row stride not a multiple of 8 (`buf[:, :512]` of a [T, 516] buffer):
        ValueError: Invalid mX.strides[0] on argument #0 when calling:
        `__call__(mX: Tensor([n0, 512], bfloat16), mW: Tensor([512],
        bfloat16), mY: Tensor([n0, 512], bfloat16), M: int64, eps: float32)`,
        expected to be divisible by 8
      data not 16-byte aligned (`buf[:, 4:516]` of a [T, 576] buffer):
        ValueError: Misaligned Tensor data on argument #0 when calling:
        `__call__(mX: Tensor([n0, 512], bfloat16), mW: Tensor([512],
        bfloat16), mY: Tensor([n0, 512], bfloat16), M: int64, eps: float32)`,
        expected data alignment=16 bytes
    The first refusal in a process takes about 2 s inside the cute DSL's
    TVM-FFI call wrapper; later ones are immediate.

    `out` runs the same kernel through `flashinfer.norm.rmsnorm(..., out=out)`
    with the custom op's PDL setting (the op itself allocates its output), so
    the result is bitwise the call without `out` (the `out` cells hold it so);
    a 576-strided `out` takes the strided kernel from two rows, as `x` does.
    The compact and strided kernels are compiled from one `RMSNormKernel`
    program (`rmsnorm_cute`) and differ only in the layouts they are compiled
    for, the row stride a constant or a runtime int64: the same operations at
    the same precision, so a NoPE owner's latent written at row stride 576
    holds the bits the contiguous call returns.
    In place is safe: each row is read whole before it is written, by the
    same block (measured bitwise at every cell). An `out` that overlaps `x`
    without being `x` is refused by `is_valid`.

    Rows are computed independently: at 6144 and at 512 in both layouts,
    every row count in 1..9216 is bitwise equal to the leading rows of the
    9216-row call, every row count in 1..32768 to the leading rows of the
    32768-row call, and a CUDA-graph replay is bitwise equal to an eager call
    on the same data. An all-zero row was measured to return zeros. The
    32768-row call is at most one bf16 ulp from the reference, on 6.44e-6 of
    the elements at 6144 and 1.55e-6 to 1.85e-6 at 512.

    At widths 3072, 1024, 512 (contiguous and 576-strided in-place), 128, and
    1152 with `eps=1e-5` in `bfloat16` across rows `1..8192` (`4096` for 1152)
    on sm_103 (152-SM GB300), the profiler shows one CuTe DSL `RMSNormKernel`
    launch per call (compact at every contiguous shape and at 1-row 576-strided
    in-place; strided from 2 rows on 576-strided in-place). Against the
    fp32-accumulated reference, every cell is at most 1 bf16 ULP from reference
    (`max_ulp <= 1`), differing by 1 ULP on at most 2.54e-5 of elements
    (1.14e-5 at 8192 x 3072, 2.03e-6 at 8192 x 1024, 4.53e-6 at 8192 x 512
    contiguous, 2.15e-6 at 8192 x 512 576-strided in-place, 3.81e-6 at
    8192 x 128, 4.24e-6 at 4096 x 1152), with relative L2 <= 2.23e-5 and cosine
    similarity >= 0.9999998; all pass torch's default bf16 `assert_close`.
    In-place 576-strided calls at rows {1, 64, 384, 8192} are bitwise equal to
    allocating calls and leave the trailing 64-column RoPE slice untouched.
    Row independence (leading rows of 8192-row calls) holds bitwise at every
    width and layout, CUDA graph capture/replay over rows {1, 6, 64, 384} is
    bitwise equal to eager, and all-zero rows return zeros without NaN. Empty
    0-row inputs raise `CUDA_LAUNCH_INVALID_CONFIG` (`cudaErrorInvalidValue`)
    loudly before running.

    Uncertified: `fp16` and `fp32` inputs (accepted by the op and measured to
    work, but TRT-LLM's own `RMSNorm` routes here for fp16/bf16 only and no
    shipped target uses them here), the `FLASHINFER_USE_CUDA_NORM=1` CUDA-JIT
    path, 3-D inputs `(batch, num_heads, hidden_size)` routed to
    `qk_rmsnorm_cute`, empty 0-row inputs (rejected loudly at launch),
    row-strided non-in-place `out` buffers at widths other than 512, row counts
    above 8192 at widths {3072, 1024, 128} or above 4096 at width 1152 (a
    single probe at 131072 x 128 passed at <= 1 bf16 ULP, not in `CELLS`), and
    widths or `eps` values outside `CELLS` and `TARGET_CELLS`.

    `float8_e4m3fn` is the trap this entry cannot guard: the CuTe DSL path's
    dtype table maps it and returns a plausible fp8 rmsnorm rather than
    raising, so a caller who forgets to dequantize gets a result. `is_valid`
    rejects it below. The CUDA-JIT path
    (`FLASHINFER_USE_CUDA_NORM=1`) does raise, but this entry does not
    certify that path.

    Hard limits (sm_103). Computed, not probed: the NVFP4 target's largest
    call, 32768 x 6144, is 201,326,592 elements (9.4% of 2^31); the 8192-row
    envelope at widths 3072, 1024, 512, 128 (and 4096 x 1152) reaches at most
    25,165,824 elements (1.17% of 2^31 at 8192 x 3072).
      rows x width   the compact kernel computes row * width in int32;
                     `rmsnorm_cute` switches to the strided kernel (int64 row
                     stride) itself once rows * width > 2^31 - 1, at 349,526
                     rows for 6144, 699,051 for 3072, 1,864,136 for 1152,
                     2,097,152 for 1024, 4,194,304 for 512, and 16,777,216 for
                     128 (read in the source), >= 85x the 8192-row step
      row offset     the strided kernel's row stride is int64: no 32-bit
                     product at row stride 576 (the kv_a buffer is 18,874,368
                     elements at 32768 rows and 4,718,592 at 8192 rows)
      rows           int64 in the kernel; the grid is rows / rows-per-block,
                     16384 blocks at 32768 x 6144 and <= 8192 at 8192 rows,
                     against the 2^31 - 1 grid limit
      fp32           no index passes through fp32
      KV pool        none read: the op takes this step's rows only, so the
                     pool size sets no limit
    """

    def __call__(
        self, x: torch.Tensor, weight: torch.Tensor, eps: float, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        if out is None:
            return torch.ops.trtllm.flashinfer_rmsnorm(x, weight, eps)
        return _rmsnorm_into(x, weight, eps, out=out, enable_pdl=get_env_enable_pdl())

    def reference(
        self, x: torch.Tensor, weight: torch.Tensor, eps: float, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """fp32-accumulated; the kernel reduces in fp32 and rounds once at the end. A new
        tensor either way; `out` is not read."""
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (normed * weight.float()).to(x.dtype)

    def is_valid(
        self, x: torch.Tensor, weight: torch.Tensor, eps: float, out: torch.Tensor | None = None
    ) -> None:
        # Only the case the op takes and answers wrongly. Shape, dtype and
        # layout mismatches it rejects itself, loudly (the `note` quotes the
        # layout errors), and duplicating that here would only swap its error
        # for a worse one.
        assert x.dtype is not torch.float8_e4m3fn, (
            "float8_e4m3fn is accepted by the kernel's dtype table and returns "
            "a plausible fp8 rmsnorm; dequantize before normalizing"
        )
        # A partial overlap reads rows the call has already written.
        if out is not None and not (out.data_ptr() == x.data_ptr() and out.stride() == x.stride()):
            x0, o0 = x.data_ptr(), out.data_ptr()
            x1 = x0 + ((x.shape[0] - 1) * x.stride(0) + x.shape[1]) * x.element_size()
            o1 = o0 + ((out.shape[0] - 1) * out.stride(0) + out.shape[1]) * out.element_size()
            assert not (x0 < o1 and o0 < x1), "out must be x itself or not overlap it"


flashinfer_rmsnorm = FlashinferRmsnorm()
