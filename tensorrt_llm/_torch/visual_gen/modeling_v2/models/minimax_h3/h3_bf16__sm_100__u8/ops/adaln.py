# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from functools import lru_cache

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels import adaln_cute, fused_adaln
from ..kernels import adaln_cute_u8, interstep_norm_out_cute


@lru_cache(maxsize=1)
def _adaln_cute_available() -> bool:
    return bool(
        torch.cuda.is_available() and adaln_cute.adaln_cute_available(torch.device("cuda", 0))
    )


@lru_cache(maxsize=1)
def _adaln_cute_u8_available() -> bool:
    return bool(
        torch.cuda.is_available() and adaln_cute_u8.adaln_cute_u8_available(torch.device("cuda", 0))
    )


def _pad_mod_rows(mod: torch.Tensor) -> torch.Tensor:
    """Extend ``mod`` to ``M_ROWS`` rows without zero-filling (avoids FillFunctor<BFloat16>)."""
    rows = mod.shape[0]
    if rows == adaln_cute.M_ROWS:
        return mod
    pad_rows = adaln_cute.M_ROWS - rows
    if pad_rows <= rows:
        return torch.cat((mod, mod[:pad_rows]), dim=0)
    reps = (adaln_cute.M_ROWS + rows - 1) // rows
    return mod.repeat(reps, 1)[: adaln_cute.M_ROWS].contiguous()


def _column(mod: torch.Tensor, idx: torch.Tensor, col: int, hidden: int) -> torch.Tensor:
    return mod.reshape(mod.shape[0], 6, hidden)[:, col].index_select(0, idx).float()


def _norm_mod_ref(x, w, mod, idx, eps, scale_col, shift_col):
    xf = x.float()
    norm = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * w.float()).bfloat16()
    scale = _column(mod, idx, scale_col, x.shape[-1])
    shift = _column(mod, idx, shift_col, x.shape[-1])
    return norm.float() * (1 + scale) + shift


def _validate(x, w, mod, idx, *columns):
    hidden = x.shape[-1]
    # The kernel holds six 1024-element register chunks and rounds normalized values to BF16.
    assert 0 < hidden <= 6 * 1024 and x.dtype == torch.bfloat16
    assert w.shape == (hidden,) and w.is_contiguous()
    assert idx.ndim == 1 and idx.is_contiguous() and idx.dtype in (torch.int32, torch.int64)
    assert (mod.ndim == 2 and mod.shape[1] == 6 * hidden) or (
        mod.ndim == 3
        and mod.shape[1:] == (6, hidden)
        and (mod.stride(-1) != 1 or mod.stride(1) == hidden)
    )
    assert all(0 <= col < 6 for col in columns)
    assert bool(((idx >= 0) & (idx < mod.shape[0])).all())


def _can_use_adaln_u8_cute_common(x, w, mod, idx, eps, scale_col, shift_col) -> bool:
    del eps
    if (
        not _adaln_cute_u8_available()
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or w.dtype != torch.bfloat16
        or mod.dtype != torch.bfloat16
        or w.device != x.device
        or mod.device != x.device
        or idx.device != x.device
        or x.ndim not in (2, 3)
        or (x.ndim == 3 and x.shape[0] != 1)
        or x.shape[-1] != adaln_cute.D
        or w.ndim != 1
        or w.shape[0] != adaln_cute.D
        or mod.ndim != 2
        or mod.shape[0] < 1
        or (mod.shape[1] % adaln_cute.D) != 0
        or idx.ndim != 1
        or idx.dtype not in (torch.int32, torch.int64)
        or (torch.is_grad_enabled() and any(t.requires_grad for t in (x, w, mod)))
    ):
        return False
    num_cols = mod.shape[1] // adaln_cute.D
    rows = x.shape[-2]
    return (
        0 <= scale_col < num_cols
        and 0 <= shift_col < num_cols
        and idx.shape[0] == rows
        and adaln_cute_u8.adaln_cute_u8_rows_ok(rows)
    )


def _can_use_adaln_gate_res_norm_mod_cute(
    x, a, w, mod, idx, eps, gate_col, scale_col, shift_col
) -> bool:
    return (
        _adaln_cute_available()
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and a.dtype == torch.bfloat16
        and w.dtype == torch.bfloat16
        and mod.dtype == torch.bfloat16
        and a.device == x.device
        and w.device == x.device
        and mod.device == x.device
        and idx.device == x.device
        and x.ndim in (2, 3)
        and (x.ndim == 2 or x.shape[0] == 1)
        and a.shape == x.shape
        and x.shape[-1] == adaln_cute.D
        and w.ndim == 1
        and w.shape[0] == adaln_cute.D
        and mod.ndim == 2
        and mod.shape[-1] == adaln_cute.MOD_D
        and 1 <= mod.shape[0] <= adaln_cute.M_ROWS
        and idx.ndim == 1
        and idx.dtype in (torch.int32, torch.int64)
        and idx.shape[0] == x.shape[-2]
        and x.shape[-2] > 0
        and gate_col == 2
        and shift_col == 3
        and scale_col == 4
        and abs(float(eps) - adaln_cute.EPS) <= 1e-12
        and not (torch.is_grad_enabled() and any(t.requires_grad for t in (x, a, w, mod)))
    )


_CELLS = tuple(
    Cell(why=f"{why}, {batch} packed batch row(s)", spec={"hidden": hidden, "batch": batch})
    for hidden, why in (
        (12, "small partial chunk"),
        (1536, "partial second chunk"),
        (5376, "released H3 width"),
        (6144, "six full chunks"),
    )
    for batch in (1, 2)
)


class H3NormMod(OpWrapper):
    ARCHS = frozenset({Arch.SM_100})
    CELLS = _CELLS

    def __call__(self, x, w, mod, idx, eps, scale_col, shift_col):
        if _can_use_adaln_u8_cute_common(x, w, mod, idx, eps, scale_col, shift_col):
            return adaln_cute_u8.adaln_norm_mod_cute(x, w, mod, idx, eps, scale_col, shift_col)
        return fused_adaln.h3_norm_mod(x, w, mod, idx, eps, scale_col, shift_col)

    def reference(self, x, w, mod, idx, eps, scale_col, shift_col):
        return _norm_mod_ref(x, w, mod, idx, eps, scale_col, shift_col)

    def is_valid(self, x, w, mod, idx, eps, scale_col, shift_col):
        _validate(x, w, mod, idx, scale_col, shift_col)


class H3GateResNormMod(OpWrapper):
    ARCHS = frozenset({Arch.SM_100})
    CELLS = _CELLS

    def __call__(self, x, a, w, mod, idx, eps, gate_col, scale_col, shift_col):
        if _can_use_adaln_gate_res_norm_mod_cute(
            x, a, w, mod, idx, eps, gate_col, scale_col, shift_col
        ):
            if mod.shape[0] < adaln_cute.M_ROWS:
                mod = _pad_mod_rows(mod)
            if idx.dtype != torch.int32:
                idx = idx.to(torch.int32)
            return adaln_cute.adaln_gate_res_norm_mod_cute(x, a, w, mod, idx)
        return fused_adaln.h3_gate_res_norm_mod(
            x, a, w, mod, idx, eps, gate_col, scale_col, shift_col
        )

    def reference(self, x, a, w, mod, idx, eps, gate_col, scale_col, shift_col):
        gate = _column(mod, idx, gate_col, x.shape[-1])
        residual = (x.float() + gate * a.float()).bfloat16()
        return residual, _norm_mod_ref(residual, w, mod, idx, eps, scale_col, shift_col)

    def is_valid(self, x, a, w, mod, idx, eps, gate_col, scale_col, shift_col):
        _validate(x, w, mod, idx, gate_col, scale_col, shift_col)
        assert a.shape == x.shape


class H3GateResNormModExt(OpWrapper):
    ARCHS = frozenset({Arch.SM_100})
    CELLS = _CELLS

    def __call__(self, x, a, gate, w, mod, idx, eps, scale_col, shift_col):
        if (
            _can_use_adaln_u8_cute_common(x, w, mod, idx, eps, scale_col, shift_col)
            and a.shape == x.shape
            and a.dtype == torch.bfloat16
            and a.device == x.device
            and gate.ndim == 2
            and gate.shape[1] == adaln_cute.D
            and gate.dtype == torch.bfloat16
            and gate.device == x.device
            and not (torch.is_grad_enabled() and (a.requires_grad or gate.requires_grad))
        ):
            return adaln_cute_u8.adaln_gate_res_norm_mod_ext_cute(
                x, a, gate, w, mod, idx, eps, scale_col, shift_col
            )
        return fused_adaln.h3_gate_res_norm_mod_ext(
            x, a, gate, w, mod, idx, eps, scale_col, shift_col
        )

    def reference(self, x, a, gate, w, mod, idx, eps, scale_col, shift_col):
        gate_sel = gate.index_select(0, idx).float()
        residual = (x.float() + gate_sel * a.float()).bfloat16()
        return residual, _norm_mod_ref(residual, w, mod, idx, eps, scale_col, shift_col)

    def is_valid(self, x, a, gate, w, mod, idx, eps, scale_col, shift_col):
        _validate(x, w, mod, idx, scale_col, shift_col)
        assert a.shape == x.shape
        assert gate.ndim == 2 and gate.shape[1] == x.shape[-1]
        assert bool(((idx >= 0) & (idx < gate.shape[0])).all())


class H3GateResNormModFinal(OpWrapper):
    ARCHS = frozenset({Arch.SM_100})
    CELLS = _CELLS

    def __call__(
        self,
        x,
        a,
        gate,
        w,
        mod,
        gate_idx,
        mod_idx,
        eps,
        scale_col,
        shift_col,
        row_offset: int = 0,
        out_rows: int | None = None,
    ):
        if interstep_norm_out_cute.can_use_adaln_gate_res_norm_mod_final_cute(
            x,
            a,
            gate,
            w,
            mod,
            gate_idx,
            mod_idx,
            eps,
            scale_col,
            shift_col,
            row_offset=row_offset,
            out_rows=out_rows,
        ):
            return interstep_norm_out_cute.adaln_gate_res_norm_mod_final_cute(
                x,
                a,
                gate,
                w,
                mod,
                gate_idx,
                mod_idx,
                eps,
                scale_col,
                shift_col,
                row_offset=row_offset,
                out_rows=out_rows,
            )
        if row_offset != 0 or out_rows is not None:
            end = x.shape[-2] if out_rows is None else row_offset + out_rows
            if x.ndim == 3:
                x = x[:, row_offset:end]
                a = a[:, row_offset:end]
            else:
                x = x[row_offset:end]
                a = a[row_offset:end]
            gate_idx = gate_idx[row_offset:end]
            mod_idx = mod_idx[row_offset:end]
        return fused_adaln.h3_gate_res_norm_mod_final(
            x, a, gate, w, mod, gate_idx, mod_idx, eps, scale_col, shift_col
        )

    def reference(self, x, a, gate, w, mod, gate_idx, mod_idx, eps, scale_col, shift_col):
        hidden = x.shape[-1]
        gate_sel = gate.index_select(0, gate_idx).float()
        residual = (x.float() + gate_sel * a.float()).bfloat16()
        xf = residual.float()
        norm = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * w.float()).bfloat16()
        mod2 = mod.reshape(mod.shape[0], 2, hidden)
        scale = mod2[:, scale_col].index_select(0, mod_idx).float()
        shift = mod2[:, shift_col].index_select(0, mod_idx).float()
        return norm.float() * (1 + scale) + shift

    def is_valid(
        self,
        x,
        a,
        gate,
        w,
        mod,
        gate_idx,
        mod_idx,
        eps,
        scale_col,
        shift_col,
        row_offset: int = 0,
        out_rows: int | None = None,
    ):
        del eps, row_offset, out_rows
        hidden = x.shape[-1]
        assert 0 < hidden <= 6 * 1024 and x.dtype == torch.bfloat16
        assert a.shape == x.shape
        assert w.shape == (hidden,) and w.is_contiguous()
        assert gate.ndim == 2 and gate.shape[1] == hidden
        assert mod.ndim == 2 and mod.shape[1] == 2 * hidden
        assert gate_idx.ndim == 1 and gate_idx.is_contiguous()
        assert mod_idx.ndim == 1 and mod_idx.is_contiguous()
        assert 0 <= scale_col < 2 and 0 <= shift_col < 2
        assert bool(((gate_idx >= 0) & (gate_idx < gate.shape[0])).all())
        assert bool(((mod_idx >= 0) & (mod_idx < mod.shape[0])).all())


class H3GateResNormModFinalFP32(H3GateResNormModFinal):
    def __call__(
        self,
        x,
        a,
        gate,
        w,
        mod,
        gate_idx,
        mod_idx,
        eps,
        scale_col,
        shift_col,
        row_offset: int = 0,
        out_rows: int | None = None,
    ):
        if interstep_norm_out_cute.can_use_adaln_gate_res_norm_mod_final_cute(
            x,
            a,
            gate,
            w,
            mod,
            gate_idx,
            mod_idx,
            eps,
            scale_col,
            shift_col,
            row_offset=row_offset,
            out_rows=out_rows,
        ):
            return interstep_norm_out_cute.adaln_gate_res_norm_mod_final_fp32_cute(
                x,
                a,
                gate,
                w,
                mod,
                gate_idx,
                mod_idx,
                eps,
                scale_col,
                shift_col,
                row_offset=row_offset,
                out_rows=out_rows,
            )
        if row_offset != 0 or out_rows is not None:
            end = x.shape[-2] if out_rows is None else row_offset + out_rows
            if x.ndim == 3:
                x = x[:, row_offset:end]
                a = a[:, row_offset:end]
            else:
                x = x[row_offset:end]
                a = a[row_offset:end]
            gate_idx = gate_idx[row_offset:end]
            mod_idx = mod_idx[row_offset:end]
        return fused_adaln.h3_gate_res_norm_mod_final(
            x, a, gate, w, mod, gate_idx, mod_idx, eps, scale_col, shift_col
        ).to(torch.float32)


h3_adaln_supported = fused_adaln.h3_adaln_supported
norm_mod = H3NormMod()
gate_res_norm_mod = H3GateResNormMod()
gate_res_norm_mod_ext = H3GateResNormModExt()
gate_res_norm_mod_final = H3GateResNormModFinal()
gate_res_norm_mod_final_fp32 = H3GateResNormModFinalFP32()
