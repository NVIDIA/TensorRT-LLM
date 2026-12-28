# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels import fused_adaln
from ..kernels import adaln_cute, adaln_sharded_cute

_ADALN_CUTE_AVAILABLE = bool(
    torch.cuda.is_available() and adaln_cute.adaln_cute_available(torch.device("cuda", 0))
)
_ADALN_CUTE_U8_AVAILABLE = bool(
    torch.cuda.is_available()
    and adaln_sharded_cute.adaln_cute_u8_available(torch.device("cuda", 0))
)
_ADALN_FINAL_CUTE_ENABLED = os.environ.get(
    "TRTLLM_H3_ADALN_FINAL_CUTE", "1"
).strip().lower() not in ("0", "false", "no", "off")


def step_boundary_fp32_pack_enabled(env: dict[str, str] | None = None) -> bool:
    """Return True when Block-0 fused FP32->BF16 + AdaLN pack entry is enabled.

    Wave-4 GB200 steady-state ABBA verified -20.0%..-21.3% latency and -15.0%..-15.5%
    energy across M=9216..9984 with bit-exact x_bf16 output; ON by default
    (opt-out via ``TRTLLM_H3_STEP_BOUNDARY_FP32_PACK=0``).
    """
    src = os.environ if env is None else env
    raw = src.get("TRTLLM_H3_STEP_BOUNDARY_FP32_PACK", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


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


def _can_use_adaln_u8_cute_common(
    x, w, mod, idx, eps, scale_col, shift_col, *, expected_x_dtype: torch.dtype = torch.bfloat16
) -> bool:
    del eps
    if (
        not _ADALN_CUTE_U8_AVAILABLE
        or not x.is_cuda
        or x.dtype != expected_x_dtype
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
        and adaln_sharded_cute.adaln_cute_u8_rows_ok(rows)
    )


def _can_use_adaln_gate_res_norm_mod_cute(
    x, a, w, mod, idx, eps, gate_col, scale_col, shift_col
) -> bool:
    return (
        _ADALN_CUTE_AVAILABLE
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
            return adaln_sharded_cute.adaln_norm_mod_cute(x, w, mod, idx, eps, scale_col, shift_col)
        return fused_adaln.h3_norm_mod(x, w, mod, idx, eps, scale_col, shift_col)

    def reference(self, x, w, mod, idx, eps, scale_col, shift_col):
        return _norm_mod_ref(x, w, mod, idx, eps, scale_col, shift_col)

    def is_valid(self, x, w, mod, idx, eps, scale_col, shift_col):
        _validate(x, w, mod, idx, scale_col, shift_col)


class H3NormModFp32In(OpWrapper):
    """Bit-exact Block-0 fused FP32->BF16 cast + RMSNorm + AdaLN returning ``(x_bf16, m_bf16)``."""

    ARCHS = frozenset({Arch.SM_100})
    CELLS = _CELLS

    def __call__(self, x_f32, w, mod, idx, eps, scale_col, shift_col):
        if _can_use_adaln_u8_cute_common(
            x_f32, w, mod, idx, eps, scale_col, shift_col, expected_x_dtype=torch.float32
        ):
            return adaln_sharded_cute.adaln_norm_mod_fp32_in_cute(
                x_f32, w, mod, idx, eps, scale_col, shift_col
            )
        x_bf16 = x_f32.to(torch.bfloat16)
        return x_bf16, norm_mod(x_bf16, w, mod, idx, eps, scale_col, shift_col)

    def reference(self, x_f32, w, mod, idx, eps, scale_col, shift_col):
        x_bf16 = x_f32.to(torch.bfloat16)
        return x_bf16, _norm_mod_ref(x_bf16, w, mod, idx, eps, scale_col, shift_col)

    def is_valid(self, x_f32, w, mod, idx, eps, scale_col, shift_col):
        assert x_f32.dtype == torch.float32
        _validate(x_f32.to(torch.bfloat16), w, mod, idx, scale_col, shift_col)


def _can_use_adaln_pack_fp32(
    static_buf,
    video_f32,
    audio_f32,
    v_start: int,
    v_end: int,
    a_start: int,
    a_end: int,
    w,
    mod,
    idx,
    eps,
    scale_col,
    shift_col,
) -> bool:
    if not _can_use_adaln_u8_cute_common(
        static_buf, w, mod, idx, eps, scale_col, shift_col, expected_x_dtype=torch.bfloat16
    ):
        return False
    rows = static_buf.shape[-2]
    if not (0 <= v_start <= v_end <= rows and 0 <= a_start <= a_end <= rows):
        return False
    if v_end > v_start:
        if (
            video_f32 is None
            or not video_f32.is_cuda
            or video_f32.device != static_buf.device
            or video_f32.dtype != torch.float32
            or video_f32.ndim not in (2, 3)
            or (video_f32.ndim == 3 and video_f32.shape[0] != 1)
            or video_f32.shape[-1] != adaln_cute.D
            or video_f32.shape[-2] < (v_end - v_start)
            or (torch.is_grad_enabled() and video_f32.requires_grad)
        ):
            return False
    if a_end > a_start:
        if (
            audio_f32 is None
            or not audio_f32.is_cuda
            or audio_f32.device != static_buf.device
            or audio_f32.dtype != torch.float32
            or audio_f32.ndim not in (2, 3)
            or (audio_f32.ndim == 3 and audio_f32.shape[0] != 1)
            or audio_f32.shape[-1] != adaln_cute.D
            or audio_f32.shape[-2] < (a_end - a_start)
            or (torch.is_grad_enabled() and audio_f32.requires_grad)
        ):
            return False
    if v_end > v_start and a_end > a_start and not (v_end <= a_start or a_end <= v_start):
        return False
    return True


def _pack_fp32_fallback(static_buf, video_f32, audio_f32, v_start, v_end, a_start, a_end):
    buf = static_buf.clone()
    if a_end > a_start:
        assert audio_f32 is not None
        if buf.ndim == 3:
            buf[:, a_start:a_end].copy_(audio_f32[:, : a_end - a_start])
        else:
            buf[a_start:a_end].copy_(audio_f32[: a_end - a_start])
    if v_end > v_start:
        assert video_f32 is not None
        if buf.ndim == 3:
            buf[:, v_start:v_end].copy_(video_f32[:, : v_end - v_start])
        else:
            buf[v_start:v_end].copy_(video_f32[: v_end - v_start])
    return buf


class H3NormModPackFp32(OpWrapper):
    """R4 bit-exact Block-0 fused mixed/padded pack + FP32->BF16 + RMSNorm + AdaLN.

    Eliminates explicit ``pack_local`` FP32->BF16 ``.copy_()`` casts on mixed Rank-0
    shards (text/cond + audio + video) and padded Rank-3 shards (video + zero-pad)
    while keeping ``static_buf`` unmodified.
    """

    ARCHS = frozenset({Arch.SM_100})
    CELLS = _CELLS

    def __call__(
        self,
        static_buf,
        video_f32,
        audio_f32,
        v_start: int,
        v_end: int,
        a_start: int,
        a_end: int,
        w,
        mod,
        idx,
        eps,
        scale_col,
        shift_col,
    ):
        if _can_use_adaln_pack_fp32(
            static_buf,
            video_f32,
            audio_f32,
            v_start,
            v_end,
            a_start,
            a_end,
            w,
            mod,
            idx,
            eps,
            scale_col,
            shift_col,
        ):
            return adaln_sharded_cute.adaln_norm_mod_pack_fp32_cute(
                static_buf,
                video_f32,
                audio_f32,
                v_start,
                v_end,
                a_start,
                a_end,
                w,
                mod,
                idx,
                eps,
                scale_col,
                shift_col,
            )
        x_bf16 = _pack_fp32_fallback(
            static_buf, video_f32, audio_f32, v_start, v_end, a_start, a_end
        )
        return x_bf16, norm_mod(x_bf16, w, mod, idx, eps, scale_col, shift_col)

    def reference(
        self,
        static_buf,
        video_f32,
        audio_f32,
        v_start: int,
        v_end: int,
        a_start: int,
        a_end: int,
        w,
        mod,
        idx,
        eps,
        scale_col,
        shift_col,
    ):
        x_bf16 = _pack_fp32_fallback(
            static_buf, video_f32, audio_f32, v_start, v_end, a_start, a_end
        )
        return x_bf16, _norm_mod_ref(x_bf16, w, mod, idx, eps, scale_col, shift_col)

    def is_valid(
        self,
        static_buf,
        video_f32,
        audio_f32,
        v_start: int,
        v_end: int,
        a_start: int,
        a_end: int,
        w,
        mod,
        idx,
        eps,
        scale_col,
        shift_col,
    ):
        del video_f32, audio_f32, v_start, v_end, a_start, a_end
        _validate(static_buf, w, mod, idx, scale_col, shift_col)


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
            return adaln_sharded_cute.adaln_gate_res_norm_mod_ext_cute(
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


def _can_use_adaln_u8_cute_final(
    x, a, gate, w, mod, gate_idx, mod_idx, eps, scale_col, shift_col
) -> bool:
    del eps
    if (
        not _ADALN_CUTE_U8_AVAILABLE
        or not _ADALN_FINAL_CUTE_ENABLED
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or a.dtype != torch.bfloat16
        or gate.dtype != torch.bfloat16
        or w.dtype != torch.bfloat16
        or mod.dtype != torch.bfloat16
        or a.device != x.device
        or gate.device != x.device
        or w.device != x.device
        or mod.device != x.device
        or gate_idx.device != x.device
        or mod_idx.device != x.device
        or x.ndim not in (2, 3)
        or (x.ndim == 3 and x.shape[0] != 1)
        or a.shape != x.shape
        or x.shape[-1] != adaln_cute.D
        or gate.ndim != 2
        or gate.shape[1] != adaln_cute.D
        or w.ndim != 1
        or w.shape[0] != adaln_cute.D
        or mod.ndim != 2
        or mod.shape[0] < 1
        or (mod.shape[1] % adaln_cute.D) != 0
        or gate_idx.ndim != 1
        or mod_idx.ndim != 1
        or gate_idx.dtype not in (torch.int32, torch.int64)
        or mod_idx.dtype not in (torch.int32, torch.int64)
        or (torch.is_grad_enabled() and any(t.requires_grad for t in (x, a, gate, w, mod)))
    ):
        return False
    num_cols = mod.shape[1] // adaln_cute.D
    rows = x.shape[-2]
    return (
        0 <= scale_col < num_cols
        and 0 <= shift_col < num_cols
        and gate_idx.shape[0] == rows
        and mod_idx.shape[0] == rows
        and adaln_sharded_cute.adaln_cute_u8_rows_ok(rows)
    )


class H3GateResNormModFinal(OpWrapper):
    ARCHS = frozenset({Arch.SM_100})
    CELLS = _CELLS

    def __call__(self, x, a, gate, w, mod, gate_idx, mod_idx, eps, scale_col, shift_col):
        if _can_use_adaln_u8_cute_final(
            x, a, gate, w, mod, gate_idx, mod_idx, eps, scale_col, shift_col
        ):
            return adaln_sharded_cute.adaln_gate_res_norm_mod_final_cute(
                x, a, gate, w, mod, gate_idx, mod_idx, eps, scale_col, shift_col
            )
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


class H3GateResNormModFinalFp32(OpWrapper):
    """End-of-step gate_res_norm_mod_final returning bit-exact BF16-rounded FP32 output."""

    ARCHS = frozenset({Arch.SM_100})
    CELLS = _CELLS

    def __call__(self, x, a, gate, w, mod, gate_idx, mod_idx, eps, scale_col, shift_col):
        if _can_use_adaln_u8_cute_final(
            x, a, gate, w, mod, gate_idx, mod_idx, eps, scale_col, shift_col
        ):
            return adaln_sharded_cute.adaln_gate_res_norm_mod_final_fp32_cute(
                x, a, gate, w, mod, gate_idx, mod_idx, eps, scale_col, shift_col
            )
        return fused_adaln.h3_gate_res_norm_mod_final(
            x, a, gate, w, mod, gate_idx, mod_idx, eps, scale_col, shift_col
        ).to(torch.float32)

    def reference(self, x, a, gate, w, mod, gate_idx, mod_idx, eps, scale_col, shift_col):
        return (
            gate_res_norm_mod_final.reference(
                x, a, gate, w, mod, gate_idx, mod_idx, eps, scale_col, shift_col
            )
            .bfloat16()
            .to(torch.float32)
        )

    def is_valid(self, x, a, gate, w, mod, gate_idx, mod_idx, eps, scale_col, shift_col):
        gate_res_norm_mod_final.is_valid(
            x, a, gate, w, mod, gate_idx, mod_idx, eps, scale_col, shift_col
        )


h3_adaln_supported = fused_adaln.h3_adaln_supported
norm_mod = H3NormMod()
norm_mod_fp32_in = H3NormModFp32In()
norm_mod_pack_fp32 = H3NormModPackFp32()
gate_res_norm_mod = H3GateResNormMod()
gate_res_norm_mod_ext = H3GateResNormModExt()
gate_res_norm_mod_final = H3GateResNormModFinal()
gate_res_norm_mod_final_fp32 = H3GateResNormModFinalFp32()
