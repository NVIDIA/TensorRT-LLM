# Adapted from https://github.com/state-spaces/mamba/blob/v2.2.4/mamba_ssm/ops/triton/layernorm_gated.py
# Copyright (c) 2024, Tri Dao, Albert Gu.
#
# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import functools
import os

import torch
import triton
import triton.language as tl
import triton.language.extra.libdevice as tldevice

from tensorrt_llm.logger import logger

from ...._utils import get_sm_version
from ...custom_ops.fast_custom_op import fast_custom_op
from ...utils import Fp4QuantizedTensor


def fused_gated_rmsnorm_quant_shape_ok(hidden_size: int,
                                       group_size: int) -> bool:
    """True if ``torch.ops.trtllm.fused_gated_rmsnorm_quant`` supports this shape.

    Keep in sync with TORCH_CHECKs in cpp/tensorrt_llm/thop/fusedGatedRMSNormQuant.cpp.
    """
    if group_size <= 0 or hidden_size % group_size != 0:
        return False
    if group_size % 256 != 0:
        return False
    if not (256 <= group_size <= 8192):
        return False
    if hidden_size % 16 != 0:
        return False
    return True


@triton.heuristics({"HAS_BIAS": lambda args: args["B"] is not None})
@triton.heuristics({"HAS_Z": lambda args: args["Z"] is not None})
@triton.heuristics({"OUTPUT_FP8": lambda args: args["FP8_SCALE"] is not None})
@triton.jit
def _layer_norm_fwd_1pass_kernel(
    X,  # pointer to the input
    Y,  # pointer to the output
    W,  # pointer to the weights
    B,  # pointer to the biases
    Z,  # pointer to the other branch
    Mean,  # pointer to the mean
    Rstd,  # pointer to the 1/std
    FP8_SCALE,  # static scale for an optional FP8 output
    stride_x_row,  # how much to increase the pointer when moving by 1 row
    stride_y_row,
    stride_z_row,
    M,  # number of rows in X
    N,  # number of columns in X
    eps,  # epsilon to avoid division by zero
    BLOCK_N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_Z: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    IS_RMS_NORM: tl.constexpr,
    GATE_SIGMOID: tl.constexpr,
    WEIGHT_IS_DELTA: tl.constexpr,
    OUTPUT_FP8: tl.constexpr,
):
    # Map the program id to the row of X and Y it should compute.
    row = tl.program_id(0)
    group = tl.program_id(1)
    # int64: row * stride_row can exceed INT32_MAX for a long prefill, as for Z.
    X += tl.cast(row, tl.int64) * stride_x_row + group * N
    Y += tl.cast(row, tl.int64) * stride_y_row + group * N
    if HAS_Z:
        # Cast to int64 to avoid overflow: row * stride_z_row can exceed INT32_MAX
        # when Z is a non-contiguous slice (e.g., 131071 * 22656 = 2,969,544,576)
        Z += tl.cast(row, tl.int64) * stride_z_row + group * N
    if not IS_RMS_NORM:
        Mean += tl.cast(group, tl.int64) * M
    Rstd += tl.cast(group, tl.int64) * M
    W += group * N
    if HAS_BIAS:
        B += group * N
    # Compute mean and variance
    cols = tl.arange(0, BLOCK_N)
    x = tl.load(X + cols, mask=cols < N, other=0.0).to(tl.float32)
    if HAS_Z and not NORM_BEFORE_GATE:
        z = tl.load(Z + cols, mask=cols < N).to(tl.float32)
        gate = tl.sigmoid(z)
        if not GATE_SIGMOID:
            gate *= z
        x *= gate
    if not IS_RMS_NORM:
        mean = tl.sum(x, axis=0) / N
        tl.store(Mean + row, mean)
        xbar = tl.where(cols < N, x - mean, 0.0)
        var = tl.sum(xbar * xbar, axis=0) / N
    else:
        xbar = tl.where(cols < N, x, 0.0)
        var = tl.sum(xbar * xbar, axis=0) / N
    rstd = 1 / tl.sqrt(var + eps)
    tl.store(Rstd + row, rstd)
    # Normalize and apply linear transformation
    mask = cols < N
    w = tl.load(W + cols, mask=mask).to(tl.float32)
    if WEIGHT_IS_DELTA:
        w += 1.0
    if HAS_BIAS:
        b = tl.load(B + cols, mask=mask).to(tl.float32)
    x_hat = (x - mean) * rstd if not IS_RMS_NORM else x * rstd
    y = x_hat * w + b if HAS_BIAS else x_hat * w
    if HAS_Z and NORM_BEFORE_GATE:
        z = tl.load(Z + cols, mask=mask).to(tl.float32)
        gate = tl.sigmoid(z)
        if not GATE_SIGMOID:
            gate *= z
        y *= gate
    if OUTPUT_FP8:
        # Match the existing two-kernel path: RMSNorm first stores to the
        # input dtype, then static quantization reloads and multiplies by the
        # rounded reciprocal of its input scale.
        y = y.to(X.dtype.element_ty).to(tl.float32)
        y *= tldevice.rcp_rn(tl.load(FP8_SCALE).to(tl.float32))
    # Write output
    tl.store(Y + cols, y.to(Y.dtype.element_ty), mask=mask)


# Rows per tile of the multi-row gated-RMSNorm kernel. At the GDN decode
# shape (thousands of 128-element rows) one row per CTA leaves the kernel
# launch-limited; 4 rows with 4 warps reproduces the single-row kernel's
# reduction order (bitwise-identical output) at ~2x the throughput. From
# _MULTIROW_TALL_MIN_ROWS rows, shorter rows take taller tiles, so every thread
# loads whole 16-byte vectors of x and z, and add each row in the 4-row tile's
# order (_row_sum_sq), so every tile height gives the same output bits. Fewer
# rows keep 4-row tiles, whose larger grids run faster on inputs too small to
# fill the GPU.
_MULTIROW_ROWS = 4
_MULTIROW_NUM_WARPS = 4
_MULTIROW_MAX_N = 256
_MULTIROW_TALL_MIN_ROWS = 12288


def _multirow_rows(N: int, element_size: int) -> int:
    """Rows per tile of the multi-row kernel for rows of N elements."""
    if N < 32:
        return _MULTIROW_ROWS
    num_threads = 32 * _MULTIROW_NUM_WARPS
    return max(_MULTIROW_ROWS, num_threads * (16 // element_size) // N)


@functools.lru_cache(maxsize=None)
def _pdl_device_policy(device_index: int) -> tuple[bool, int]:
    """Whether PDL is allowed on this device, and its SM count."""
    props = torch.cuda.get_device_properties(device_index)
    sm_version = props.major * 10 + props.minor
    allowed = (sm_version >= 90
               and os.environ.get("TRTLLM_ENABLE_PDL", "1") == "1")
    return allowed, props.multi_processor_count


def _multirow_pdl(grid_size: int, device_index: int) -> bool:
    """Use PDL only when the launch grid cannot cover all SMs by itself."""
    allowed, num_sms = _pdl_device_policy(device_index)
    return allowed and grid_size < num_sms


@triton.jit
def _gated_rows_load(X, Z, r0, M, stride_x_row, stride_z_tok, N: tl.constexpr,
                     ROWS: tl.constexpr, HEADS_PER_TOK: tl.constexpr,
                     CONTIG: tl.constexpr, EVEN: tl.constexpr):
    """Rows [r0, r0 + ROWS) of X and their gate rows of Z (see the kernel below)."""
    rows = r0 + tl.arange(0, ROWS)
    cols = tl.arange(0, N)
    if CONTIG:
        flat = tl.arange(0, ROWS * N)
        x_ptr = X + tl.cast(r0, tl.int64) * N + flat
        if EVEN:
            x = tl.load(x_ptr)
        else:
            x = tl.load(x_ptr, mask=(r0 + flat // N) < M, other=0.0)
        x = tl.reshape(x, (ROWS, N))
    else:
        x_ptr = X + rows[:, None].to(tl.int64) * stride_x_row + cols[None, :]
        if EVEN:
            x = tl.load(x_ptr)
        else:
            x = tl.load(x_ptr, mask=rows[:, None] < M, other=0.0)
    tok = rows // HEADS_PER_TOK
    head = rows % HEADS_PER_TOK
    z_ptr = Z + (tok[:, None].to(tl.int64) * stride_z_tok + head[:, None] * N +
                 cols[None, :])
    if EVEN:
        z = tl.load(z_ptr)
    else:
        z = tl.load(z_ptr, mask=rows[:, None] < M, other=0.0)
    return x, z


@triton.jit
def _row_sum_sq(x, ROWS: tl.constexpr, SUM_LANES: tl.constexpr,
                SUM_SPLIT: tl.constexpr, SUM_CHUNK: tl.constexpr):
    """Sum of x * x per row, added in the order of a 4-row tile.

    A 4-row tile gives each row one warp: every lane adds its SUM_CHUNK
    elements, then lanes are combined at distances 16, 8, ..., 1. A taller tile
    holds SUM_SPLIT of those chunks per thread and SUM_LANES threads per row, so
    it adds each chunk on its own, combines the threads (distances 16 down to
    SUM_SPLIT), then its own chunks (the smaller distances, largest first).
    """
    if SUM_SPLIT == 1:
        total = tl.sum(x * x, axis=1)
    else:
        s = tl.sum(tl.reshape(x * x, (ROWS, SUM_LANES, SUM_SPLIT, SUM_CHUNK)),
                   axis=3)
        s = tl.sum(s, axis=1)
        if SUM_SPLIT == 8:
            s = tl.sum(tl.reshape(s, (ROWS, 2, 4)), axis=1)
        if SUM_SPLIT >= 4:
            s = tl.sum(tl.reshape(s, (ROWS, 2, 2)), axis=1)
        total = tl.sum(s, axis=1)
    return total


@triton.jit
def _gated_rows_store(X, Y, Rstd, FP8_SCALE, x, z, w, r0, M, eps, stride_y_row,
                      N: tl.constexpr, ROWS: tl.constexpr,
                      GATE_SIGMOID: tl.constexpr, SAVE_RSTD: tl.constexpr,
                      OUTPUT_FP8: tl.constexpr, CONTIG: tl.constexpr,
                      EVEN: tl.constexpr, SUM_LANES: tl.constexpr,
                      SUM_SPLIT: tl.constexpr, SUM_CHUNK: tl.constexpr):
    """Gated RMSNorm of one loaded tile, stored to Y (and Rstd)."""
    rows = r0 + tl.arange(0, ROWS)
    cols = tl.arange(0, N)
    x = x.to(tl.float32)
    var = _row_sum_sq(x, ROWS, SUM_LANES, SUM_SPLIT, SUM_CHUNK) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    if SAVE_RSTD:
        if EVEN:
            tl.store(Rstd + rows, rstd)
        else:
            tl.store(Rstd + rows, rstd, mask=rows < M)
    y = x * rstd[:, None] * w[None, :]
    z = z.to(tl.float32)
    gate = tl.sigmoid(z)
    if not GATE_SIGMOID:
        gate *= z
    y *= gate
    if OUTPUT_FP8:
        # Match the existing two-kernel path: RMSNorm first stores to the
        # input dtype, then static quantization reloads and multiplies by the
        # rounded reciprocal of its input scale.
        y = y.to(X.dtype.element_ty).to(tl.float32)
        y *= tldevice.rcp_rn(tl.load(FP8_SCALE).to(tl.float32))
    if CONTIG:
        flat = tl.arange(0, ROWS * N)
        y_ptr = Y + tl.cast(r0, tl.int64) * N + flat
        y = tl.reshape(y, (ROWS * N, )).to(Y.dtype.element_ty)
        if EVEN:
            tl.store(y_ptr, y)
        else:
            tl.store(y_ptr, y, mask=(r0 + flat // N) < M)
    else:
        y_ptr = Y + rows[:, None].to(tl.int64) * stride_y_row + cols[None, :]
        if EVEN:
            tl.store(y_ptr, y.to(Y.dtype.element_ty))
        else:
            tl.store(y_ptr, y.to(Y.dtype.element_ty), mask=rows[:, None] < M)


@triton.heuristics({"OUTPUT_FP8": lambda args: args["FP8_SCALE"] is not None})
@triton.heuristics({"SAVE_RSTD": lambda args: args["Rstd"] is not None})
# M follows the batch and only bounds the row masks; specializing it on == 1
# and % 16 compiled variants mid-serving that ran no faster.
@triton.jit(do_not_specialize=["M"])
def _rms_norm_gated_fwd_multirow_kernel(
    X,  # pointer to the input
    Y,  # pointer to the output
    W,  # pointer to the weights
    Z,  # pointer to the gate branch
    Rstd,  # optional pointer to the 1/std
    FP8_SCALE,  # static scale for an optional FP8 output
    stride_x_row,
    stride_y_row,
    stride_z_tok,
    M,  # number of rows in X
    eps,
    N: tl.constexpr,  # row length; power of two, whole row per program
    ROWS: tl.constexpr,  # rows per tile
    HEADS_PER_TOK: tl.constexpr,
    GATE_SIGMOID: tl.constexpr,
    WEIGHT_IS_DELTA: tl.constexpr,
    SAVE_RSTD: tl.constexpr,
    OUTPUT_FP8: tl.constexpr,
    LAUNCH_WITH_PDL: tl.constexpr,
    EARLY_TRIGGER: tl.constexpr = False,
    # Fast-path hints; the defaults take the general strided, masked path.
    CONTIG: tl.constexpr = False,  # X and Y rows dense (stride == N)
    EVEN: tl.constexpr = False,  # M % (ROWS * GROUPS) == 0: no row masks
    GROUPS: tl.constexpr = 1,
    # Layout of a tile taller than 4 rows for _row_sum_sq (1: a 4-row tile).
    SUM_LANES: tl.constexpr = 32,
    SUM_SPLIT: tl.constexpr = 1,
    SUM_CHUNK: tl.constexpr = 1,
):
    """Gated rmsnorm(x), several short rows per program.

    Z is addressed token-major: row r reads z at
    (r // HEADS_PER_TOK) * stride_z_tok + (r % HEADS_PER_TOK) * N. With
    HEADS_PER_TOK == 1 and stride_z_tok == z's row stride this is a plain
    [M, N] z; with HEADS_PER_TOK == heads it reads a [num_tokens, heads, N]
    view whose (heads, N) block is contiguous per token, e.g. a column slice
    of a wider projection. A program runs GROUPS ROWS-row tiles, loading tile
    g + 1 before it computes tile g; each row's arithmetic does not depend on
    GROUPS.

    When CONTIG, x is loaded and y stored through flat [ROWS * N] offsets so
    each tile is one contiguous span (widest possible global accesses); EVEN
    additionally drops the bounds masks.
    """
    base = tl.program_id(0) * (ROWS * GROUPS)
    cols = tl.arange(0, N)
    if EARLY_TRIGGER:
        # Dependents read Y only after their own griddepcontrol.wait.
        tl.extra.cuda.gdc_launch_dependents()
    # The weight is a parameter (not produced in-step), so it is fetched before
    # the PDL wait; X (the producer's output) and Z (an earlier in-step kernel's
    # output) are read only after it.
    w = tl.load(W + cols).to(tl.float32)
    if WEIGHT_IS_DELTA:
        w += 1.0
    if LAUNCH_WITH_PDL:
        tl.extra.cuda.gdc_wait()
    x_next, z_next = _gated_rows_load(X, Z, base, M, stride_x_row, stride_z_tok,
                                      N, ROWS, HEADS_PER_TOK, CONTIG, EVEN)
    for g in tl.static_range(GROUPS):
        r0 = base + g * ROWS
        x_cur = x_next
        z_cur = z_next
        if g + 1 < GROUPS:
            x_next, z_next = _gated_rows_load(X, Z, r0 + ROWS, M, stride_x_row,
                                              stride_z_tok, N, ROWS,
                                              HEADS_PER_TOK, CONTIG, EVEN)
        _gated_rows_store(X, Y, Rstd, FP8_SCALE, x_cur, z_cur, w, r0, M, eps,
                          stride_y_row, N, ROWS, GATE_SIGMOID, SAVE_RSTD,
                          OUTPUT_FP8, CONTIG, EVEN, SUM_LANES, SUM_SPLIT,
                          SUM_CHUNK)
    if LAUNCH_WITH_PDL and not EARLY_TRIGGER:
        # Release only after both Rstd (when present) and Y have been stored.
        tl.extra.cuda.gdc_launch_dependents()


# Tiles per program of rms_norm_gated_token_major from _MULTIROW_GROUPS_MIN_ROWS
# rows (prefill-sized inputs), for 4-row tiles only; taller tiles run one per
# program.
_MULTIROW_GROUPS = 4
_MULTIROW_GROUPS_MIN_ROWS = 1 << 16

# Compiled variants of the multi-row kernel whose siblings have been compiled
# too (see _launch_multirow_kernel).
_multirow_variants_with_siblings = set()


def _multirow_tile(x, M, stride_x, contig):
    """ROWS and _row_sum_sq's layout constants for M rows of x.

    A taller tile adds in the 4-row tile's order only when each thread holds
    whole 16-byte vectors of x, which Triton emits only for 16-byte aligned
    rows; other rows, and fewer than _MULTIROW_TALL_MIN_ROWS rows, keep 4-row
    tiles.
    """
    N = x.shape[1]
    rows = _multirow_rows(N, x.element_size())
    if (M < _MULTIROW_TALL_MIN_ROWS or x.data_ptr() % 16 != 0
            or not (contig or stride_x % 16 == 0)):
        rows = _MULTIROW_ROWS
    split = 1
    if rows > _MULTIROW_ROWS:
        split = (16 // x.element_size()) // (N // 32)
    return dict(ROWS=rows,
                SUM_LANES=32 // split,
                SUM_SPLIT=split,
                SUM_CHUNK=max(N // 32, 1))


def _compile_multirow_siblings(args, kwargs, device_index, launched=None):
    """Compile the multi-row kernel for args and kwargs (which fix GROUPS) with
    every reachable pair of LAUNCH_WITH_PDL and EVEN but ``launched``."""
    rows_per_program = kwargs["ROWS"] * kwargs["GROUPS"]
    # PDL runs only below one wave of programs, which the grids from
    # _MULTIROW_GROUPS_MIN_ROWS rows may never be.
    min_rows = 1 if kwargs["GROUPS"] == 1 else _MULTIROW_GROUPS_MIN_ROWS
    min_grid = triton.cdiv(min_rows, rows_per_program)
    for pdl in {False, _multirow_pdl(min_grid, device_index)}:
        for even in (False, True):
            if (pdl, even) != launched:
                _multirow_variants_with_siblings.add(
                    _rms_norm_gated_fwd_multirow_kernel.warmup(
                        *args,
                        grid=(1, ),
                        LAUNCH_WITH_PDL=pdl,
                        EVEN=even,
                        launch_pdl=pdl,
                        **kwargs))


def _launch_multirow_kernel(x,
                            y,
                            weight,
                            z,
                            rstd,
                            fp8_scale,
                            eps,
                            *,
                            grouped,
                            early_trigger=False,
                            **kwargs) -> None:
    """Gated RMSNorm of x's rows into y with the multi-row kernel.

    ``grouped`` lets each program run _MULTIROW_GROUPS 4-row tiles from
    _MULTIROW_GROUPS_MIN_ROWS rows. ``early_trigger`` releases PDL dependents
    at the start of each program where PDL is allowed (EARLY_TRIGGER).
    ``kwargs`` are the call's remaining constexprs (HEADS_PER_TOK,
    GATE_SIGMOID, WEIGHT_IS_DELTA).

    Two compile-time flags follow the row count at every size: EVEN, and
    LAUNCH_WITH_PDL through the grid size. A server warmed up on some row
    counts would compile a new variant the first time a serving batch flips
    one of them, while every request in flight waits. So the first launch of a
    variant also compiles its siblings, the same call with the other values
    of these flags. GROUPS changes only from _MULTIROW_GROUPS_MIN_ROWS rows,
    which a warmup of the largest batch reaches; the siblings of a grouped
    launch include the same call with one tile per program, which smaller
    batches run. ROWS changes at _MULTIROW_TALL_MIN_ROWS rows, so the siblings
    of a launch on either side include the same call with the other tile
    height. (Under torch.compile the launch is traced, not run, so there is
    no variant to pair.)

    The row strides are compile keys too (== 1, % 16, and CONTIG), and a
    one-token batch can change them: PyTorch gives a dimension of size 1 the
    dense stride, so a gate viewed in a wider projection, or a column-sliced
    x, arrives with other strides when it holds one token. Where those differ
    from this launch's, the siblings include the one-token launches.
    """
    M, N = x.shape
    stride_x, stride_y = x.stride(0), y.stride(0)
    contig = stride_x == N and stride_y == N
    tile = _multirow_tile(x, M, stride_x, contig)
    rows = tile["ROWS"]
    groups = (_MULTIROW_GROUPS if grouped and M >= _MULTIROW_GROUPS_MIN_ROWS
              and rows == _MULTIROW_ROWS else 1)
    rows_per_program = rows * groups
    grid = (triton.cdiv(M, rows_per_program), )
    device_index = x.device.index
    launch_with_pdl = _multirow_pdl(grid[0], device_index)
    early_trigger = early_trigger and _pdl_device_policy(device_index)[0]
    even = M % rows_per_program == 0
    args = (x, y, weight, z, rstd, fp8_scale, stride_x, stride_y, z.stride(0),
            M, eps)
    kwargs.update(N=N,
                  GROUPS=groups,
                  CONTIG=contig,
                  **tile,
                  EARLY_TRIGGER=early_trigger,
                  num_warps=_MULTIROW_NUM_WARPS)
    with torch.cuda.device(device_index):
        variant = _rms_norm_gated_fwd_multirow_kernel[grid](
            *args,
            LAUNCH_WITH_PDL=launch_with_pdl,
            EVEN=even,
            launch_pdl=launch_with_pdl,
            **kwargs)
        if (torch.compiler.is_compiling()
                or variant in _multirow_variants_with_siblings):
            return
        heads = kwargs["HEADS_PER_TOK"]
        logger.info(
            f"Compiling the multi-row gated RMSNorm kernel's variants for "
            f"N={N}, HEADS_PER_TOK={heads}, GROUPS={groups}, row strides "
            f"{args[6:9]}")
        _multirow_variants_with_siblings.add(variant)
        _compile_multirow_siblings(args,
                                   kwargs,
                                   device_index,
                                   launched=(launch_with_pdl, even))
        if groups != 1 or rows != _MULTIROW_ROWS:
            # Fewer rows run single 4-row tiles.
            one_tile = dict(kwargs,
                            GROUPS=1,
                            **_multirow_tile(x, 1, stride_x, contig))
            _compile_multirow_siblings(args, one_tile, device_index)
        tall = _multirow_tile(x, _MULTIROW_TALL_MIN_ROWS, stride_x, contig)
        if rows == _MULTIROW_ROWS and tall["ROWS"] != _MULTIROW_ROWS:
            # From _MULTIROW_TALL_MIN_ROWS rows, taller tiles.
            _compile_multirow_siblings(args, dict(kwargs, GROUPS=1, **tall),
                                       device_index)
        # One token: `heads` rows, dense x and y rows when that is one row,
        # and a dense gate. All four of its variants are compiled, so that
        # every variant in the set has its siblings.
        one_token = (N if heads == 1 else stride_x,
                     N if heads == 1 else stride_y, heads * N)
        if one_token != args[6:9]:
            contig = one_token[:2] == (N, N)
            _compile_multirow_siblings(
                (*args[:6], *one_token, *args[9:]),
                dict(kwargs,
                     GROUPS=1,
                     CONTIG=contig,
                     **_multirow_tile(x, heads, one_token[0],
                                      contig)), device_index)


def _multirow_gated_rmsnorm_eligible(N, ngroups, bias, z, norm_before_gate,
                                     is_rms_norm):
    return (is_rms_norm and norm_before_gate and z is not None and bias is None
            and ngroups == 1 and N <= _MULTIROW_MAX_N and (N & (N - 1)) == 0)


@fast_custom_op("trtllm::rms_norm_gated_token_major",
                mutates_args=(),
                device_types=None)
def rms_norm_gated_token_major(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    fp8_scale: torch.Tensor | None = None,
    gate_activation: str = "silu",
) -> torch.Tensor:
    """Gated rmsnorm(x) with z read from a 3D token-major view.

    x: [num_tokens * heads, N] with contiguous rows. z: [num_tokens, heads, N]
    whose (heads, N) block is contiguous per token and whose token stride is
    arbitrary (e.g. a column slice of a wider per-token projection). Falls
    back to the generic kernel on a packed copy of z when the shape is not
    eligible for the multi-row kernel.

    When fp8_scale (a scalar fp32 tensor holding the downstream static input
    scale) is given, the output is quantized to float8_e4m3fn in the same
    kernel. ``gate_activation`` is ``"silu"`` for GDN's ``z * sigmoid(z)``
    gate or ``"sigmoid"`` for KDA's ``sigmoid(z)`` gate.
    """
    if gate_activation not in ("silu", "sigmoid"):
        raise ValueError(
            f"gate_activation must be 'silu' or 'sigmoid', got {gate_activation!r}"
        )
    gate_sigmoid = gate_activation == "sigmoid"
    M, N = x.shape
    num_tokens, heads, n_z = z.shape
    assert n_z == N and num_tokens * heads == M, (
        f"z shape {tuple(z.shape)} does not match x shape {tuple(x.shape)}")
    weight = weight.contiguous()
    eligible = (x.stride(-1) == 1 and z.stride(2) == 1 and z.stride(1) == N
                and N <= _MULTIROW_MAX_N and (N & (N - 1)) == 0)
    if not eligible:
        y, _, _ = _layer_norm_fwd(
            x,
            weight,
            None,
            eps,
            z=z.reshape(M, N),
            norm_before_gate=True,
            is_rms_norm=True,
            fp8_scale=fp8_scale,
            gate_activation=gate_activation,
        )
        return y
    out_dtype = torch.float8_e4m3fn if fp8_scale is not None else x.dtype
    out = torch.empty_like(x, dtype=out_dtype)
    # rstd is not consumed on this path; Rstd=None skips both the scratch
    # allocation and the (measurably expensive) extra store in the kernel.
    _launch_multirow_kernel(
        x,
        out,
        weight,
        z,
        None,
        fp8_scale,
        eps,
        grouped=True,
        # Dependents (out_proj) prefetch their weights; they read Y only
        # after their own griddepcontrol.wait.
        early_trigger=True,
        HEADS_PER_TOK=heads,
        GATE_SIGMOID=gate_sigmoid,
        WEIGHT_IS_DELTA=False,
    )
    return out


@rms_norm_gated_token_major.register_fake
def _(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    fp8_scale: torch.Tensor | None = None,
    gate_activation: str = "silu",
) -> torch.Tensor:
    del z, weight, eps, gate_activation
    out_dtype = torch.float8_e4m3fn if fp8_scale is not None else x.dtype
    return torch.empty_like(x, dtype=out_dtype)


def _layer_norm_fwd(
    x,
    weight,
    bias,
    eps,
    z=None,
    out=None,
    group_size=None,
    norm_before_gate=True,
    is_rms_norm=False,
    fp8_scale=None,
    gate_activation="silu",
    weight_is_delta=False,
):
    if gate_activation not in ("silu", "sigmoid"):
        raise ValueError(
            f"gate_activation must be 'silu' or 'sigmoid', got {gate_activation!r}"
        )
    gate_sigmoid = gate_activation == "sigmoid"
    M, N = x.shape
    if group_size is None:
        group_size = N
    assert N % group_size == 0
    ngroups = N // group_size
    assert x.stride(-1) == 1
    if z is not None:
        assert z.stride(-1) == 1
        assert z.shape == (M, N)
    assert weight.shape == (N, )
    assert weight.stride(-1) == 1
    if bias is not None:
        assert bias.stride(-1) == 1
        assert bias.shape == (N, )
    # allocate output
    if out is not None:
        assert out.shape == x.shape
    else:
        out_dtype = torch.float8_e4m3fn if fp8_scale is not None else x.dtype
        out = torch.empty_like(x, dtype=out_dtype)
    assert out.stride(-1) == 1
    if fp8_scale is not None:
        assert fp8_scale.dtype == torch.float32
        assert fp8_scale.numel() == 1
        assert out.dtype == torch.float8_e4m3fn
    mean = (torch.empty((ngroups * M, ), dtype=torch.float32, device=x.device)
            if not is_rms_norm else None)
    rstd = torch.empty((ngroups * M, ), dtype=torch.float32, device=x.device)
    if _multirow_gated_rmsnorm_eligible(group_size, ngroups, bias, z,
                                        norm_before_gate, is_rms_norm):
        _launch_multirow_kernel(x,
                                out,
                                weight,
                                z,
                                rstd,
                                fp8_scale,
                                eps,
                                grouped=False,
                                HEADS_PER_TOK=1,
                                GATE_SIGMOID=gate_sigmoid,
                                WEIGHT_IS_DELTA=weight_is_delta)
        return out, mean, rstd
    # Less than 64KB per feature: enqueue fused kernel
    MAX_FUSED_SIZE = 65536 // x.element_size()
    BLOCK_N = min(MAX_FUSED_SIZE, triton.next_power_of_2(group_size))
    if group_size > BLOCK_N:
        raise RuntimeError(
            "This layer norm doesn't support feature dim >= 64KB.")
    # heuristics for number of warps
    num_warps = min(max(BLOCK_N // 256, 1), 8)
    grid = (M, ngroups)
    with torch.cuda.device(x.device.index):
        _layer_norm_fwd_1pass_kernel[grid](
            x,
            out,
            weight,
            bias,
            z,
            mean,
            rstd,
            fp8_scale,
            x.stride(0),
            out.stride(0),
            z.stride(0) if z is not None else 0,
            M,
            group_size,
            eps,
            BLOCK_N=BLOCK_N,
            NORM_BEFORE_GATE=norm_before_gate,
            IS_RMS_NORM=is_rms_norm,
            GATE_SIGMOID=gate_sigmoid,
            WEIGHT_IS_DELTA=weight_is_delta,
            num_warps=num_warps,
        )
    return out, mean, rstd


class RMSNorm(torch.nn.Module):

    def __init__(
        self,
        hidden_size,
        eps=1e-5,
        group_size=None,
        norm_before_gate=True,
        device=None,
        dtype=None,
        is_nvfp4: bool = False,
        weight_is_delta: bool = False,
    ):
        """Create grouped RMSNorm with an optional activation gate.

        ``group_size=None`` normalizes the full hidden dimension. When
        ``weight_is_delta`` is true, the checkpoint stores ``weight - 1`` and
        the kernel applies ``1 + weight`` (the Gemma convention).
        """
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.eps = eps
        self.hidden_size = hidden_size
        self.weight = torch.nn.Parameter(
            torch.empty(hidden_size, **factory_kwargs))
        self.register_parameter("bias", None)
        self.group_size = group_size if group_size is not None else hidden_size
        self.norm_before_gate = norm_before_gate
        self.weight_is_delta = weight_is_delta

        self.is_nvfp4 = is_nvfp4
        if self.is_nvfp4 and self.weight_is_delta:
            raise ValueError(
                "NVFP4 RMSNorm output quantization requires absolute norm "
                "weights; delta-form weights are not supported")
        # nvfp4_scale will be set externally if is_nvfp4 is True
        self.nvfp4_scale: torch.Tensor | None = None
        # fp8_scale will be attached from the downstream static FP8 linear.
        self.fp8_scale: torch.Tensor | None = None

    def forward(
        self,
        x: torch.Tensor,
        z: torch.Tensor | None = None,
    ) -> torch.Tensor | Fp4QuantizedTensor:
        """If z is not None, we do norm(x) * silu(z) if norm_before_gate, else norm(x * silu(z))"""
        x_shape_og = x.shape
        # reshape input data into 2D tensor
        x = x.reshape(-1, x.shape[-1])
        if x.stride(-1) != 1:
            x = x.contiguous()
        if z is not None:
            assert z.shape == x_shape_og
            z = z.reshape(-1, z.shape[-1])
            if z.stride(-1) != 1:
                z = z.contiguous()
        weight = self.weight.contiguous()
        bias = None
        if self.bias is not None:
            bias = self.bias.contiguous()

        fp8_scale = self.fp8_scale
        if fp8_scale is not None:
            if self.is_nvfp4:
                raise ValueError(
                    "FP8 and NVFP4 RMSNorm outputs are mutually exclusive")

        # NVFP4 quantized path - uses optimized fused CUDA kernel
        # Fuses: SiLU gating + Group RMSNorm + FP4 quantization
        if self.is_nvfp4 and z is not None and not self.norm_before_gate and \
            get_sm_version() >= 100 and \
           fused_gated_rmsnorm_quant_shape_ok(self.hidden_size, self.group_size):
            if self.nvfp4_scale is None:
                raise ValueError(
                    "RMSNormGated NVFP4 output requested but no `nvfp4_scale` is attached. "
                    "Please set module.nvfp4_scale = input_scale from the next linear layer."
                )

            sf_scale = self.nvfp4_scale.contiguous()
            fp4_out, sf_out = torch.ops.trtllm.fused_gated_rmsnorm_quant(
                x, z, weight, self.group_size, self.eps, sf_scale)

            # fp4_out is int32 with 8 FP4 values packed per int32
            fp4_u8 = fp4_out.view(torch.uint8)
            # Reshape to match expected output shape
            if len(x_shape_og) != 2:
                fp4_u8 = fp4_u8.reshape(*x_shape_og[:-1], x_shape_og[-1] // 2)

            return Fp4QuantizedTensor(fp4_u8, sf_out, is_sf_swizzled=True)

        # Original Triton kernel path
        y, _, _ = _layer_norm_fwd(
            x,
            weight,
            bias,
            self.eps,
            z=z,
            group_size=self.group_size,
            norm_before_gate=self.norm_before_gate,
            is_rms_norm=True,
            fp8_scale=fp8_scale,
            weight_is_delta=self.weight_is_delta,
        )
        return y.reshape(x_shape_og)
