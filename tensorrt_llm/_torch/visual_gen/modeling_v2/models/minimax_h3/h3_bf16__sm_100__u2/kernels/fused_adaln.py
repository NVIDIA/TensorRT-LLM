# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
# Target-local kernel: specialized for 2-GPU (Ulysses=2) SM100 BF16 CE/asymmetric-split path.

"""MiniMax-H3 AdaLN fusions: RMSNorm + per-token gathered shift/scale, optionally preceded by the gated residual.

    norm_mod:                m      = rmsnorm(x) * (1 + scale[idx]) + shift[idx]
    gate_res_norm_mod:       x1     = x + gate[idx] * a
                             m      = rmsnorm(x1) * (1 + scale[idx]) + shift[idx]        -> (x1, m)
    gate_res_norm_mod_ext:   same as gate_res_norm_mod, with ``gate`` sourced from a separate table
                             (e.g. previous transformer block's MLP gate carried across block boundary)
    gate_res_norm_mod_final: fuses final block's MLP gated residual (indexed by ``gate_idx``) into
                             ``norm_out`` (indexed by ``mod_idx``) without writing ``x1`` back to HBM.

``idx`` must hold one row index per sequence position, each below ``mod.shape[0]`` (the transformer
range-checks ``token_tags`` and ``timestep_indices`` on every forward, cached or not; the kernel does not
bounds-check the gather).
``mod`` is the AdaLN projection output viewed as ``[n_t * 3, 6 * D]`` (one row per (timestep, modality) pair, the
six chunks shift/scale/gate for attention and MLP in order); ``idx`` maps each packed token to its row. The tables
are read in place (no per-token materialization). Rounding points follow the compiled reference: x1 is stored in
bf16 and normalized from those bf16 values, the RMSNorm result is rounded to bf16 (the reference norm is an opaque
custom op), the modulation is fp32 math with one final rounding.
"""

import inspect

import torch
import triton
import triton.language as tl

_CH = 1024
_TRITON_JIT_PARAMS = frozenset(inspect.signature(triton.jit).parameters)


def _triton_jit_adaln(
    *,
    do_not_specialize: tuple[str, ...] = ("SEQ",),
    do_not_specialize_on_alignment: tuple[str, ...] = (),
):
    """Build a ``triton.jit`` decorator disabling both value and pointer-alignment specialization.

    Eliminates V03/V19 odd-sequence cold compiles (``pattern_table_dev[1]`` at byte offset
    ``S * 8 % 16 == 8``) and odd-``m0`` Rank-1 ``narrow()`` index-slice cold compiles while
    staying compatible across Triton versions.
    """
    kwargs: dict[str, object] = {}
    if do_not_specialize and "do_not_specialize" in _TRITON_JIT_PARAMS:
        kwargs["do_not_specialize"] = do_not_specialize
    if do_not_specialize_on_alignment and "do_not_specialize_on_alignment" in _TRITON_JIT_PARAMS:
        kwargs["do_not_specialize_on_alignment"] = do_not_specialize_on_alignment
    return triton.jit(**kwargs)


def _ensure_1d_aligned(t: torch.Tensor) -> torch.Tensor:
    """Return a contiguous 1D index tensor with 16-byte-aligned ``data_ptr``.

    Triton-version-independent belt-and-suspenders guard against pointer-alignment
    specialization misses (zero copy when already contiguous and 16-byte aligned).
    """
    if t.stride(0) != 1 or (t.data_ptr() & 15) != 0:
        return t.clone(memory_format=torch.contiguous_format)
    return t


@triton.jit
def _ld(ptr, off, D, CH: tl.constexpr):
    c = off + tl.arange(0, CH)
    return tl.load(ptr + c, mask=c < D, other=0.0).to(tl.float32)


@triton.jit
def _st(ptr, off, D, val, CH: tl.constexpr):
    c = off + tl.arange(0, CH)
    tl.store(ptr + c, val.to(tl.bfloat16), mask=c < D)


@triton.jit
def _st_fp32(ptr, off, D, val, CH: tl.constexpr):
    c = off + tl.arange(0, CH)
    tl.store(ptr + c, val.to(tl.bfloat16).to(tl.float32), mask=c < D)


@_triton_jit_adaln(
    do_not_specialize=("SEQ",),
    do_not_specialize_on_alignment=("idx_ptr", "x_ptr", "a_ptr"),
)
def _minimax_h3_adaln_kernel(
    x_ptr,
    a_ptr,
    x1_ptr,
    m_ptr,
    w_ptr,
    mod_ptr,
    idx_ptr,
    D,
    x_stride,
    a_stride,
    x1_stride,
    m_stride,
    mod_stride,
    gate_off,
    scale_off,
    shift_off,
    eps,
    SEQ,
    HAS_RES: tl.constexpr,
    CH: tl.constexpr,
    OUT_FP32: tl.constexpr = False,
):
    """6x1024 FP32-register kernel (num_warps=4): fastest path for HAS_RES=False (norm_mod)."""
    row = tl.program_id(0)
    r64 = row.to(tl.int64)
    # idx has one entry per sequence position; rows are [batch * sequence].
    mrow = tl.load(idx_ptr + row % SEQ).to(tl.int64)
    mb = mod_ptr + mrow * mod_stride
    xr = x_ptr + r64 * x_stride
    x0 = _ld(xr, 0 * CH, D, CH)
    x1 = _ld(xr, 1 * CH, D, CH)
    x2 = _ld(xr, 2 * CH, D, CH)
    x3 = _ld(xr, 3 * CH, D, CH)
    x4 = _ld(xr, 4 * CH, D, CH)
    x5 = _ld(xr, 5 * CH, D, CH)
    if HAS_RES:
        ar = a_ptr + r64 * a_stride
        gb = mb + gate_off
        x0 = (x0 + _ld(gb, 0 * CH, D, CH) * _ld(ar, 0 * CH, D, CH)).to(tl.bfloat16).to(tl.float32)
        x1 = (x1 + _ld(gb, 1 * CH, D, CH) * _ld(ar, 1 * CH, D, CH)).to(tl.bfloat16).to(tl.float32)
        x2 = (x2 + _ld(gb, 2 * CH, D, CH) * _ld(ar, 2 * CH, D, CH)).to(tl.bfloat16).to(tl.float32)
        x3 = (x3 + _ld(gb, 3 * CH, D, CH) * _ld(ar, 3 * CH, D, CH)).to(tl.bfloat16).to(tl.float32)
        x4 = (x4 + _ld(gb, 4 * CH, D, CH) * _ld(ar, 4 * CH, D, CH)).to(tl.bfloat16).to(tl.float32)
        x5 = (x5 + _ld(gb, 5 * CH, D, CH) * _ld(ar, 5 * CH, D, CH)).to(tl.bfloat16).to(tl.float32)
        o1 = x1_ptr + r64 * x1_stride
        _st(o1, 0 * CH, D, x0, CH)
        _st(o1, 1 * CH, D, x1, CH)
        _st(o1, 2 * CH, D, x2, CH)
        _st(o1, 3 * CH, D, x3, CH)
        _st(o1, 4 * CH, D, x4, CH)
        _st(o1, 5 * CH, D, x5, CH)
    ss = (
        tl.sum(x0 * x0, 0)
        + tl.sum(x1 * x1, 0)
        + tl.sum(x2 * x2, 0)
        + tl.sum(x3 * x3, 0)
        + tl.sum(x4 * x4, 0)
        + tl.sum(x5 * x5, 0)
    )
    r = tl.math.rsqrt(ss / D + eps)
    om = m_ptr + r64 * m_stride
    sb = mb + scale_off
    hb = mb + shift_off
    for i in tl.static_range(6):
        if i == 0:
            xi = x0
        elif i == 1:
            xi = x1
        elif i == 2:
            xi = x2
        elif i == 3:
            xi = x3
        elif i == 4:
            xi = x4
        else:
            xi = x5
        n = (xi * r * _ld(w_ptr, i * CH, D, CH)).to(tl.bfloat16).to(tl.float32)
        out_val = n * (1.0 + _ld(sb, i * CH, D, CH)) + _ld(hb, i * CH, D, CH)
        if OUT_FP32:
            _st_fp32(om, i * CH, D, out_val, CH)
        else:
            _st(om, i * CH, D, out_val, CH)


@_triton_jit_adaln(
    do_not_specialize=("SEQ",),
    do_not_specialize_on_alignment=("gate_idx_ptr", "mod_idx_ptr", "x_ptr", "a_ptr"),
)
def _minimax_h3_adaln_pow2_bf16_kernel(
    x_ptr,
    a_ptr,
    x1_ptr,
    m_ptr,
    w_ptr,
    gate_ptr,
    mod_ptr,
    gate_idx_ptr,
    mod_idx_ptr,
    x_stride,
    a_stride,
    x1_stride,
    m_stride,
    gate_stride,
    mod_stride,
    gate_off,
    scale_off,
    shift_off,
    eps,
    SEQ,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    STORE_X1: tl.constexpr,
    SEPARATE_GATE_IDX: tl.constexpr,
    IS_BATCH1: tl.constexpr,
    OUT_FP32: tl.constexpr = False,
):
    """Single-pass BF16-cached power-of-2 kernel for gate_res_norm_mod{,_ext,_final}.

    Supports both intra-block (gate in ``mod``) and cross-block (``gate`` in a separate table
    from block i, ``mod`` from block i+1 or ``norm_out``) gated-residual + RMSNorm + AdaLN.
    At D=5376 (BLOCK_D=8192, num_warps=8), caching BF16 x1 across the RMSNorm reduction achieves
    265.6 us (6.11 TB/s, 54 regs, 0 spills) on GB200 while preserving exact rounding points.
    """
    row = tl.program_id(0)
    r64 = row.to(tl.int64)
    if IS_BATCH1:
        seq_pos = row
    else:
        seq_pos = row % SEQ
    mrow = tl.load(mod_idx_ptr + seq_pos).to(tl.int64)
    mb = mod_ptr + mrow * mod_stride
    xr = x_ptr + r64 * x_stride
    ar = a_ptr + r64 * a_stride
    if SEPARATE_GATE_IDX:
        grow = tl.load(gate_idx_ptr + seq_pos).to(tl.int64)
    else:
        grow = mrow
    gb = gate_ptr + grow * gate_stride + gate_off
    c = tl.arange(0, BLOCK_D)
    mask = c < D
    xb = tl.load(xr + c, mask=mask, other=0.0, eviction_policy="evict_first")
    ab = tl.load(ar + c, mask=mask, other=0.0, eviction_policy="evict_first")
    gb_v = tl.load(gb + c, mask=mask, other=0.0, eviction_policy="evict_last")
    vb = (xb.to(tl.float32) + gb_v.to(tl.float32) * ab.to(tl.float32)).to(tl.bfloat16)
    if STORE_X1:
        o1 = x1_ptr + r64 * x1_stride
        tl.store(o1 + c, vb, mask=mask, eviction_policy="evict_first")
    vf = vb.to(tl.float32)
    ss = tl.sum(vf * vf, axis=0)
    r = tl.math.rsqrt(ss / D + eps)
    wf = tl.load(w_ptr + c, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    nb = (vb.to(tl.float32) * r * wf).to(tl.bfloat16)
    sf = tl.load(mb + scale_off + c, mask=mask, other=0.0, eviction_policy="evict_last").to(
        tl.float32
    )
    hf = tl.load(mb + shift_off + c, mask=mask, other=0.0, eviction_policy="evict_last").to(
        tl.float32
    )
    om = m_ptr + r64 * m_stride
    out_bf16 = (nb.to(tl.float32) * (1.0 + sf) + hf).to(tl.bfloat16)
    tl.store(
        om + c,
        out_bf16.to(tl.float32) if OUT_FP32 else out_bf16,
        mask=mask,
        eviction_policy="evict_first",
    )


def h3_adaln_supported(hidden_size: int, dtype: torch.dtype) -> bool:
    """BF16 on CUDA with a hidden size within the supported fused AdaLN bound."""
    return dtype == torch.bfloat16 and torch.cuda.is_available() and hidden_size <= 6 * _CH


def _launch_impl(
    x,
    a,
    w,
    gate,
    mod,
    gate_idx,
    mod_idx,
    eps,
    gate_col,
    scale_col,
    shift_col,
    *,
    store_x1: bool = True,
    separate_gate_idx: bool = False,
    out_fp32: bool = False,
):
    D = x.shape[-1]
    seq_len = x.shape[-2] if x.ndim >= 2 else x.shape[0]
    if mod_idx.numel() != seq_len:
        raise ValueError(
            f"adaln_indices must have one entry per sequence position: {mod_idx.numel()} vs {seq_len}"
        )
    if separate_gate_idx and gate_idx.numel() != seq_len:
        raise ValueError(
            f"gate_indices must have one entry per sequence position: {gate_idx.numel()} vs {seq_len}"
        )
    x2 = x.reshape(-1, D)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    rows = x2.shape[0]
    m_dtype = torch.float32 if out_fp32 else x.dtype
    m = torch.empty((rows, D), dtype=m_dtype, device=x.device)
    has_res = a is not None
    a2 = a.reshape(-1, D) if has_res else x2
    if has_res and a2.stride(-1) != 1:
        a2 = a2.contiguous()
    need_x1 = has_res and store_x1
    x1 = torch.empty((rows, D), dtype=x.dtype, device=x.device) if need_x1 else x2
    if rows == 0:
        return x1, m
    if w.stride(-1) != 1:
        w = w.contiguous()
    if mod.stride(-1) != 1:
        mod = mod.contiguous()
    mod_idx = _ensure_1d_aligned(mod_idx)

    if has_res:
        if gate is None:
            gate_t = mod
            gate_off = gate_col * D
        else:
            gate_t = gate if gate.stride(-1) == 1 else gate.contiguous()
            gate_off = 0
        if separate_gate_idx:
            g_idx = _ensure_1d_aligned(gate_idx)
        else:
            g_idx = mod_idx

        block_d = max(128, triton.next_power_of_2(D))
        num_warps = 8 if block_d >= 2048 else 4
        _minimax_h3_adaln_pow2_bf16_kernel[(rows,)](
            x2,
            a2,
            x1,
            m,
            w,
            gate_t,
            mod,
            g_idx,
            mod_idx,
            x2.stride(0),
            a2.stride(0),
            x1.stride(0),
            m.stride(0),
            gate_t.stride(0),
            mod.stride(0),
            gate_off,
            scale_col * D,
            shift_col * D,
            eps,
            seq_len,
            D=D,
            BLOCK_D=block_d,
            STORE_X1=need_x1,
            SEPARATE_GATE_IDX=separate_gate_idx,
            IS_BATCH1=(rows == seq_len),
            OUT_FP32=out_fp32,
            num_warps=num_warps,
        )
    else:
        _minimax_h3_adaln_kernel[(rows,)](
            x2,
            a2,
            x1,
            m,
            w,
            mod,
            mod_idx,
            D,
            x2.stride(0),
            a2.stride(0),
            x1.stride(0),
            m.stride(0),
            mod.stride(0),
            gate_col * D,
            scale_col * D,
            shift_col * D,
            eps,
            seq_len,
            HAS_RES=False,
            CH=_CH,
            OUT_FP32=out_fp32,
            num_warps=4,
        )
    return x1, m


def _launch(x, a, w, mod, idx, eps, gate_col, scale_col, shift_col):
    return _launch_impl(
        x,
        a,
        w,
        None,
        mod,
        idx,
        idx,
        eps,
        gate_col,
        scale_col,
        shift_col,
        store_x1=a is not None,
        separate_gate_idx=False,
    )


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_norm_mod_u2",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def h3_norm_mod(
    x: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
    eps: float,
    scale_col: int,
    shift_col: int,
) -> torch.Tensor:
    """m = rmsnorm(x) * (1 + mod[idx, scale]) + mod[idx, shift]; x [..., D] bf16, mod [rows, 6*D], idx [prod(...)]."""
    return _launch(x, None, w, mod, idx, eps, 0, scale_col, shift_col)[1].view(x.shape)


@h3_norm_mod.register_fake
def _(x, w, mod, idx, eps, scale_col, shift_col):
    return x.new_empty(x.shape)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_gate_res_norm_mod_u2",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def h3_gate_res_norm_mod(
    x: torch.Tensor,
    a: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
    eps: float,
    gate_col: int,
    scale_col: int,
    shift_col: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """x1 = x + mod[idx, gate] * a; m = rmsnorm(x1) * (1 + mod[idx, scale]) + mod[idx, shift]."""
    x1, m = _launch(x, a, w, mod, idx, eps, gate_col, scale_col, shift_col)
    return x1.view(x.shape), m.view(x.shape)


@h3_gate_res_norm_mod.register_fake
def _(x, a, w, mod, idx, eps, gate_col, scale_col, shift_col):
    return x.new_empty(x.shape), x.new_empty(x.shape)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_gate_res_norm_mod_ext_u2",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def h3_gate_res_norm_mod_ext(
    x: torch.Tensor,
    a: torch.Tensor,
    gate: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
    eps: float,
    scale_col: int,
    shift_col: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cross-block carry: x1 = x + gate[idx] * a; m = rmsnorm(x1) * (1 + mod[idx, scale]) + mod[idx, shift]."""
    x1, m = _launch_impl(
        x,
        a,
        w,
        gate,
        mod,
        idx,
        idx,
        eps,
        0,
        scale_col,
        shift_col,
        store_x1=True,
        separate_gate_idx=False,
    )
    return x1.view(x.shape), m.view(x.shape)


@h3_gate_res_norm_mod_ext.register_fake
def _(x, a, gate, w, mod, idx, eps, scale_col, shift_col):
    return x.new_empty(x.shape), x.new_empty(x.shape)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_gate_res_norm_mod_final_u2",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def h3_gate_res_norm_mod_final(
    x: torch.Tensor,
    a: torch.Tensor,
    gate: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    gate_idx: torch.Tensor,
    mod_idx: torch.Tensor,
    eps: float,
    scale_col: int,
    shift_col: int,
) -> torch.Tensor:
    """Final-block exit: x1 = x + gate[gate_idx] * a (not stored), then
    m = rmsnorm(x1) * (1 + mod[mod_idx, scale]) + mod[mod_idx, shift].
    """
    _, m = _launch_impl(
        x,
        a,
        w,
        gate,
        mod,
        gate_idx,
        mod_idx,
        eps,
        0,
        scale_col,
        shift_col,
        store_x1=False,
        separate_gate_idx=True,
    )
    return m.view(x.shape)


@h3_gate_res_norm_mod_final.register_fake
def _(x, a, gate, w, mod, gate_idx, mod_idx, eps, scale_col, shift_col):
    return x.new_empty(x.shape)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_norm_mod_fp32_u2",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def h3_norm_mod_fp32(
    x: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
    eps: float,
    scale_col: int,
    shift_col: int,
) -> torch.Tensor:
    """Bit-exact BF16-rounded FP32 output of ``h3_norm_mod`` for direct FP32 ``proj_out``."""
    _, m = _launch_impl(
        x,
        None,
        w,
        None,
        mod,
        idx,
        idx,
        eps,
        0,
        scale_col,
        shift_col,
        store_x1=False,
        separate_gate_idx=False,
        out_fp32=True,
    )
    return m.view(x.shape)


@h3_norm_mod_fp32.register_fake
def _(x, w, mod, idx, eps, scale_col, shift_col):
    return x.new_empty(x.shape, dtype=torch.float32)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_gate_res_norm_mod_final_fp32_u2",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def h3_gate_res_norm_mod_final_fp32(
    x: torch.Tensor,
    a: torch.Tensor,
    gate: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    gate_idx: torch.Tensor,
    mod_idx: torch.Tensor,
    eps: float,
    scale_col: int,
    shift_col: int,
) -> torch.Tensor:
    """Final-block exit emitting exact BF16-rounded FP32 rows directly (eliminates post-AdaLN cast)."""
    _, m = _launch_impl(
        x,
        a,
        w,
        gate,
        mod,
        gate_idx,
        mod_idx,
        eps,
        0,
        scale_col,
        shift_col,
        store_x1=False,
        separate_gate_idx=True,
        out_fp32=True,
    )
    return m.view(x.shape)


@h3_gate_res_norm_mod_final_fp32.register_fake
def _(x, a, gate, w, mod, gate_idx, mod_idx, eps, scale_col, shift_col):
    return x.new_empty(x.shape, dtype=torch.float32)
