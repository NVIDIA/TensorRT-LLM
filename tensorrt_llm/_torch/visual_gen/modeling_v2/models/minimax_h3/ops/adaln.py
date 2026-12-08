# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import Fp4Quantize

from ..kernels import adaln_cute, adaln_nvfp4_cute, fused_adaln
from .quantized_gemm import tunable_fp4_quantize

_ADALN_NVFP4_CUTE_AVAILABLE = bool(adaln_nvfp4_cute.adaln_nvfp4_cute_available())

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
    num_cols = mod.shape[1] if mod.ndim == 3 else mod.shape[1] // hidden
    return mod.reshape(mod.shape[0], num_cols, hidden)[:, col].index_select(0, idx).float()


def _norm_mod_ref(x, w, mod, idx, eps, scale_col, shift_col):
    xf = x.float()
    norm = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * w.float()).bfloat16()
    scale = _column(mod, idx, scale_col, x.shape[-1])
    shift = _column(mod, idx, shift_col, x.shape[-1])
    return norm.float() * (1 + scale) + shift


def _validate(x, w, mod, idx, *columns, expected_cols: tuple[int, ...] = (6,)):
    hidden = x.shape[-1]
    # The kernel holds six 1024-element register chunks and rounds normalized values to BF16.
    assert 0 < hidden <= 6 * 1024 and x.dtype == torch.bfloat16
    assert w.shape == (hidden,) and w.is_contiguous()
    assert idx.ndim == 1 and idx.is_contiguous() and idx.dtype in (torch.int32, torch.int64)
    if mod.ndim == 2:
        assert mod.shape[1] % hidden == 0
        num_cols = mod.shape[1] // hidden
    elif mod.ndim == 3:
        assert mod.shape[2] == hidden and (mod.stride(-1) != 1 or mod.stride(1) == hidden)
        num_cols = mod.shape[1]
    else:
        raise AssertionError(f"Expected 2D or 3D mod tensor, got shape {tuple(mod.shape)}")
    assert num_cols in expected_cols
    assert all(0 <= col < num_cols for col in columns)
    assert bool(((idx >= 0) & (idx < mod.shape[0])).all())


def _can_use_adaln_gate_res_norm_mod_cute(
    x, a, w, mod, idx, eps, gate_col, scale_col, shift_col
) -> bool:
    return (
        x.is_cuda
        and adaln_cute.adaln_cute_available(x.device)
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
        return fused_adaln.h3_norm_mod(x, w, mod, idx, eps, scale_col, shift_col)

    def reference(self, x, w, mod, idx, eps, scale_col, shift_col):
        return _norm_mod_ref(x, w, mod, idx, eps, scale_col, shift_col)

    def is_valid(self, x, w, mod, idx, eps, scale_col, shift_col):
        _validate(x, w, mod, idx, scale_col, shift_col, expected_cols=(2, 6))


class H3GateResNormMod(OpWrapper):
    ARCHS = frozenset({Arch.SM_100})
    CELLS = _CELLS

    def __call__(self, x, a, w, mod, idx, eps, gate_col, scale_col, shift_col):
        if _can_use_adaln_gate_res_norm_mod_cute(
            x, a, w, mod, idx, eps, gate_col, scale_col, shift_col
        ):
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

    def __call__(self, x, a, gate, w, mod, gate_idx, mod_idx, eps, scale_col, shift_col):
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

    def is_valid(self, x, a, gate, w, mod, gate_idx, mod_idx, eps, scale_col, shift_col):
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


def adaln_nvfp4_cute_supports(x: torch.Tensor) -> bool:
    return (
        _ADALN_NVFP4_CUTE_AVAILABLE
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim in (2, 3)
        and (x.ndim == 2 or x.shape[0] == 1)
        and x.shape[-1] == adaln_nvfp4_cute.D
        and x.shape[-2] > 0
    )


def _can_use_adaln_nvfp4_cute_common(x, w, mod, idx, input_scale, *columns, extras=()) -> bool:
    return (
        adaln_nvfp4_cute_supports(x)
        and w.dtype == torch.bfloat16
        and mod.dtype == torch.bfloat16
        and w.device == x.device
        and mod.device == x.device
        and idx.device == x.device
        and all(t.dtype == torch.bfloat16 and t.device == x.device for t in extras)
        and w.ndim == 1
        and w.shape[0] == adaln_nvfp4_cute.D
        and (
            (mod.ndim == 2 and mod.shape[-1] == adaln_nvfp4_cute.MOD_D and mod.shape[0] >= 1)
            or (
                mod.ndim == 3
                and mod.shape[1:] == (adaln_nvfp4_cute.MOD_COLS, adaln_nvfp4_cute.D)
                and mod.shape[0] >= 1
            )
        )
        and idx.ndim == 1
        and idx.dtype in (torch.int32, torch.int64)
        and idx.shape[0] == x.shape[-2]
        and input_scale is not None
        and input_scale.device == x.device
        and input_scale.numel() == 1
        and all(0 <= col < adaln_nvfp4_cute.MOD_COLS for col in columns)
        and not (torch.is_grad_enabled() and any(t.requires_grad for t in (x, w, mod, *extras)))
    )


class H3NormModNvfp4(OpWrapper):
    ARCHS = frozenset({Arch.SM_100})
    CELLS = _CELLS

    def __call__(self, x, w, mod, idx, eps, scale_col, shift_col, input_scale):
        if _can_use_adaln_nvfp4_cute_common(x, w, mod, idx, input_scale, scale_col, shift_col):
            if idx.dtype != torch.int32:
                idx = idx.to(torch.int32)
            return adaln_nvfp4_cute.adaln_norm_mod_nvfp4_cute(
                x, w, mod, idx, input_scale, scale_col, shift_col, float(eps)
            )
        m_out = norm_mod(x, w, mod, idx, eps, scale_col, shift_col)
        return tunable_fp4_quantize(m_out.reshape(-1, m_out.shape[-1]), input_scale, 16)

    def reference(self, x, w, mod, idx, eps, scale_col, shift_col, input_scale):
        m_out = _norm_mod_ref(x, w, mod, idx, eps, scale_col, shift_col).bfloat16()
        return Fp4Quantize().reference(m_out.reshape(-1, x.shape[-1]), input_scale, 16, False, True)

    def is_valid(self, x, w, mod, idx, eps, scale_col, shift_col, input_scale):
        _validate(x, w, mod, idx, scale_col, shift_col)
        assert input_scale is not None and input_scale.numel() == 1
        assert x.shape[-1] % 16 == 0


class H3GateResNormModNvfp4(OpWrapper):
    ARCHS = frozenset({Arch.SM_100})
    CELLS = _CELLS

    def __call__(self, x, a, w, mod, idx, eps, gate_col, scale_col, shift_col, input_scale):
        if a.shape == x.shape and _can_use_adaln_nvfp4_cute_common(
            x, w, mod, idx, input_scale, gate_col, scale_col, shift_col, extras=(a,)
        ):
            if idx.dtype != torch.int32:
                idx = idx.to(torch.int32)
            return adaln_nvfp4_cute.adaln_gate_res_norm_mod_nvfp4_cute(
                x, a, w, mod, idx, input_scale, gate_col, scale_col, shift_col, float(eps)
            )
        residual, m_out = gate_res_norm_mod(x, a, w, mod, idx, eps, gate_col, scale_col, shift_col)
        q, sf = tunable_fp4_quantize(m_out.reshape(-1, m_out.shape[-1]), input_scale, 16)
        return residual, q, sf

    def reference(self, x, a, w, mod, idx, eps, gate_col, scale_col, shift_col, input_scale):
        gate = _column(mod, idx, gate_col, x.shape[-1])
        residual = (x.float() + gate * a.float()).bfloat16()
        m_out = _norm_mod_ref(residual, w, mod, idx, eps, scale_col, shift_col).bfloat16()
        q, sf = Fp4Quantize().reference(
            m_out.reshape(-1, x.shape[-1]), input_scale, 16, False, True
        )
        return residual, q, sf

    def is_valid(self, x, a, w, mod, idx, eps, gate_col, scale_col, shift_col, input_scale):
        _validate(x, w, mod, idx, gate_col, scale_col, shift_col)
        assert a.shape == x.shape
        assert input_scale is not None and input_scale.numel() == 1
        assert x.shape[-1] % 16 == 0


class H3GateResNormModExtNvfp4(OpWrapper):
    ARCHS = frozenset({Arch.SM_100})
    CELLS = _CELLS

    def __call__(self, x, a, gate, w, mod, idx, eps, scale_col, shift_col, input_scale):
        if (
            a.shape == x.shape
            and gate.ndim == 2
            and gate.shape[1] == adaln_nvfp4_cute.D
            and gate.shape[0] >= 1
            and _can_use_adaln_nvfp4_cute_common(
                x, w, mod, idx, input_scale, scale_col, shift_col, extras=(a, gate)
            )
        ):
            if idx.dtype != torch.int32:
                idx = idx.to(torch.int32)
            return adaln_nvfp4_cute.adaln_gate_res_norm_mod_ext_nvfp4_cute(
                x, a, gate, w, mod, idx, input_scale, scale_col, shift_col, float(eps)
            )
        residual, m_out = gate_res_norm_mod_ext(x, a, gate, w, mod, idx, eps, scale_col, shift_col)
        q, sf = tunable_fp4_quantize(m_out.reshape(-1, m_out.shape[-1]), input_scale, 16)
        return residual, q, sf

    def reference(self, x, a, gate, w, mod, idx, eps, scale_col, shift_col, input_scale):
        gate_sel = gate.index_select(0, idx).float()
        residual = (x.float() + gate_sel * a.float()).bfloat16()
        m_out = _norm_mod_ref(residual, w, mod, idx, eps, scale_col, shift_col).bfloat16()
        q, sf = Fp4Quantize().reference(
            m_out.reshape(-1, x.shape[-1]), input_scale, 16, False, True
        )
        return residual, q, sf

    def is_valid(self, x, a, gate, w, mod, idx, eps, scale_col, shift_col, input_scale):
        _validate(x, w, mod, idx, scale_col, shift_col)
        assert a.shape == x.shape
        assert gate.ndim == 2 and gate.shape[1] == x.shape[-1]
        assert bool(((idx >= 0) & (idx < gate.shape[0])).all())
        assert input_scale is not None and input_scale.numel() == 1
        assert x.shape[-1] % 16 == 0


norm_mod = H3NormMod()
gate_res_norm_mod = H3GateResNormMod()
gate_res_norm_mod_ext = H3GateResNormModExt()
gate_res_norm_mod_final = H3GateResNormModFinal()
norm_mod_nvfp4 = H3NormModNvfp4()
gate_res_norm_mod_nvfp4 = H3GateResNormModNvfp4()
gate_res_norm_mod_ext_nvfp4 = H3GateResNormModExtNvfp4()
