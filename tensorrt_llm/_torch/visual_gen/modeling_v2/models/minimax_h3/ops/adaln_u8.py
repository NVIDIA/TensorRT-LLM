# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrappers for MiniMax-H3 Ulysses-8 specialized SM100 CuTe-DSL AdaLN."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ..kernels import adaln_cute, adaln_cute_u8
from .adaln import gate_res_norm_mod as h3_gate_res_norm_mod
from .adaln import gate_res_norm_mod_ext as h3_gate_res_norm_mod_ext
from .adaln import norm_mod as h3_norm_mod

_CELLS = (
    Cell(
        "Ulysses-8 sharded MiniMax-H3 DiT AdaLN (4720 tokens, D=5376)",
        dict(tokens=4720, hidden=adaln_cute.D, dtype=torch.bfloat16),
    ),
)

_ADALN_CUTE_U8_AVAILABLE = bool(
    torch.cuda.is_available() and adaln_cute_u8.adaln_cute_u8_available(torch.device("cuda", 0))
)


def _can_use_u8_common(x, w, mod, idx, scale_col: int, shift_col: int) -> bool:
    if (
        not _ADALN_CUTE_U8_AVAILABLE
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


class H3U8NormMod(OpWrapper):
    """Ulysses-8 SM100 CuTe-DSL ``RMSNorm(x, w) * (1 + scale) + shift``."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = _CELLS

    def __call__(self, x, w, mod, idx, eps, scale_col, shift_col):
        if _can_use_u8_common(x, w, mod, idx, scale_col, shift_col):
            return adaln_cute_u8.adaln_norm_mod_cute(x, w, mod, idx, eps, scale_col, shift_col)
        return h3_norm_mod(x, w, mod, idx, eps, scale_col, shift_col)

    def reference(self, x, w, mod, idx, eps, scale_col, shift_col):
        return h3_norm_mod.reference(x, w, mod, idx, eps, scale_col, shift_col)

    def is_valid(self, x, w, mod, idx, eps, scale_col, shift_col):
        h3_norm_mod.is_valid(x, w, mod, idx, eps, scale_col, shift_col)


class H3U8GateResNormMod(OpWrapper):
    """Ulysses-8 SM100 CuTe-DSL fused gated residual + ``RMSNorm`` + modulation."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = _CELLS

    def __call__(self, x, a, w, mod, idx, eps, gate_col, scale_col, shift_col):
        if (
            _can_use_u8_common(x, w, mod, idx, scale_col, shift_col)
            and a.shape == x.shape
            and a.dtype == torch.bfloat16
            and a.device == x.device
            and 0 <= gate_col < (mod.shape[1] // adaln_cute.D)
        ):
            return adaln_cute_u8.adaln_gate_res_norm_mod_cute(
                x, a, w, mod, idx, eps, gate_col, scale_col, shift_col
            )
        return h3_gate_res_norm_mod(x, a, w, mod, idx, eps, gate_col, scale_col, shift_col)

    def reference(self, x, a, w, mod, idx, eps, gate_col, scale_col, shift_col):
        return h3_gate_res_norm_mod.reference(
            x, a, w, mod, idx, eps, gate_col, scale_col, shift_col
        )

    def is_valid(self, x, a, w, mod, idx, eps, gate_col, scale_col, shift_col):
        h3_gate_res_norm_mod.is_valid(x, a, w, mod, idx, eps, gate_col, scale_col, shift_col)


class H3U8GateResNormModExt(OpWrapper):
    """Ulysses-8 SM100 CuTe-DSL cross-block external-gate residual + ``RMSNorm`` + modulation."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = _CELLS

    def __call__(self, x, a, gate, w, mod, idx, eps, scale_col, shift_col):
        if (
            _can_use_u8_common(x, w, mod, idx, scale_col, shift_col)
            and a.shape == x.shape
            and a.dtype == torch.bfloat16
            and a.device == x.device
            and gate.ndim == 2
            and gate.shape[0] == mod.shape[0]
            and gate.shape[1] == adaln_cute.D
            and gate.dtype == torch.bfloat16
            and gate.device == x.device
        ):
            return adaln_cute_u8.adaln_gate_res_norm_mod_ext_cute(
                x, a, gate, w, mod, idx, eps, scale_col, shift_col
            )
        return h3_gate_res_norm_mod_ext(x, a, gate, w, mod, idx, eps, scale_col, shift_col)

    def reference(self, x, a, gate, w, mod, idx, eps, scale_col, shift_col):
        return h3_gate_res_norm_mod_ext.reference(
            x, a, gate, w, mod, idx, eps, scale_col, shift_col
        )

    def is_valid(self, x, a, gate, w, mod, idx, eps, scale_col, shift_col):
        h3_gate_res_norm_mod_ext.is_valid(x, a, gate, w, mod, idx, eps, scale_col, shift_col)


class H3U8FinalNormMod(OpWrapper):
    """Ulysses-8 SM100 CuTe-DSL final RMSNorm + modulation."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = _CELLS

    def __call__(self, x, w, mod, idx, eps, scale_col, shift_col):
        if _can_use_u8_common(x, w, mod, idx, scale_col, shift_col):
            return adaln_cute_u8.adaln_norm_mod_cute(x, w, mod, idx, eps, scale_col, shift_col)
        return h3_norm_mod(x, w, mod, idx, eps, scale_col, shift_col)

    def reference(self, x, w, mod, idx, eps, scale_col, shift_col):
        return h3_norm_mod.reference(x, w, mod, idx, eps, scale_col, shift_col)

    def is_valid(self, x, w, mod, idx, eps, scale_col, shift_col):
        h3_norm_mod.is_valid(x, w, mod, idx, eps, scale_col, shift_col)


h3_u8_norm_mod = H3U8NormMod()
h3_u8_gate_res_norm_mod = H3U8GateResNormMod()
h3_u8_gate_res_norm_mod_ext = H3U8GateResNormModExt()
h3_u8_final_norm_mod = H3U8FinalNormMod()
