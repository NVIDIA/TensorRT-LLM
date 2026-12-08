# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BF16 producers with packed NVFP4 codes and swizzled E4M3 block scales."""

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ..kernels import fused_adaln, fused_out_a2a, fused_out_quant, fused_quant


def static_nvfp4_input(linear) -> bool:
    """Whether an H3 projection owns a calibrated, unmodified activation scale."""
    return (
        getattr(linear, "has_nvfp4", False)
        and getattr(linear, "has_static_input_scale", False)
        and not getattr(linear, "force_dynamic_quantization", False)
        and getattr(linear, "pre_quant_scale", None) is None
        and getattr(linear, "scaling_vector_size", 16) == 16
    )


def _quantize(x, gs):
    codes, scales = torch.ops.trtllm.fp4_quantize(
        x.reshape(-1, x.shape[-1]).contiguous(), gs, 16, False
    )
    return codes.reshape(*x.shape[:-1], x.shape[-1] // 2), scales


def _validate(x, gs):
    assert x.dtype == torch.bfloat16 and x.ndim >= 2 and x.shape[-1] % 64 == 0
    assert gs.numel() == 1 and gs.is_contiguous() and gs.dtype == torch.float32
    assert gs.device == x.device and bool((gs > 0).all())


def _validate_adaln(x, w, mod, idx, gs):
    _validate(x, gs)
    assert x.shape[-1] <= 6144
    assert w.shape == (x.shape[-1],) and w.is_contiguous()
    assert mod.ndim == 2 and mod.shape[-1] == 6 * x.shape[-1]
    assert idx.shape == (x.shape[-2],) and idx.is_contiguous()
    assert idx.dtype in (torch.int32, torch.int64)
    assert all(t.device == x.device for t in (w, mod, idx))
    assert bool(((idx >= 0) & (idx < mod.shape[0])).all())


class H3NormModFp4(OpWrapper):
    ARCHS = frozenset({Arch.SM_100})
    CELLS = (Cell(why="partial scale-row tile", spec=dict(rows=129, hidden=5120)),)

    def __call__(self, x, w, mod, idx, gs, eps, scale_col, shift_col):
        return fused_quant.h3_norm_mod_fp4(x, w, mod, idx, gs, eps, scale_col, shift_col)

    def reference(self, x, w, mod, idx, gs, eps, scale_col, shift_col):
        # Preserve the producer's BF16 rounding before comparing quantized bytes.
        value = fused_adaln.h3_norm_mod(x, w, mod, idx, eps, scale_col, shift_col)
        return _quantize(value, gs)

    def is_valid(self, x, w, mod, idx, gs, eps, scale_col, shift_col):
        _validate_adaln(x, w, mod, idx, gs)
        assert 0 <= scale_col < 6 and 0 <= shift_col < 6


class H3GateResNormModFp4(OpWrapper):
    ARCHS = frozenset({Arch.SM_100})
    CELLS = H3NormModFp4.CELLS

    def __call__(self, x, a, w, mod, idx, gs, eps, gate_col, scale_col, shift_col, gate_mod=None):
        return fused_quant.h3_gate_res_norm_mod_fp4(
            x, a, w, mod, idx, gs, eps, gate_col, scale_col, shift_col, gate_mod
        )

    def reference(self, x, a, w, mod, idx, gs, eps, gate_col, scale_col, shift_col, gate_mod=None):
        gate_table = mod if gate_mod is None else gate_mod
        gate = gate_table.reshape(gate_table.shape[0], 6, x.shape[-1])[:, gate_col]
        gate = gate.index_select(0, idx).float()
        residual = (x.float() + a.float() * gate).bfloat16()
        value = fused_adaln.h3_norm_mod(residual, w, mod, idx, eps, scale_col, shift_col)
        return residual, *_quantize(value, gs)

    def is_valid(self, x, a, w, mod, idx, gs, eps, gate_col, scale_col, shift_col, gate_mod=None):
        _validate_adaln(x, w, mod, idx, gs)
        assert a.shape == x.shape and a.dtype == x.dtype and a.device == x.device
        assert all(0 <= c < 6 for c in (gate_col, scale_col, shift_col))
        if gate_mod is not None:
            assert gate_mod.shape == mod.shape and gate_mod.device == x.device


class H3SwiGLUFp4(OpWrapper):
    ARCHS = frozenset({Arch.SM_100})
    CELLS = (Cell(why="partial row tile and zero inputs", spec=dict(rows=129, hidden=20480)),)

    def __call__(self, h, gs):
        return fused_quant.h3_swiglu_fp4(h, gs)

    def reference(self, h, gs):
        return _quantize(
            torch.ops.trtllm.silu_and_mul(h.reshape(-1, h.shape[-1])).reshape(
                *h.shape[:-1], h.shape[-1] // 2
            ),
            gs,
        )

    def is_valid(self, h, gs):
        _validate(h, gs)
        assert h.shape[-1] % 128 == 0


class H3OutQuantFp4(OpWrapper):
    ARCHS = frozenset({Arch.SM_100})
    CELLS = H3NormModFp4.CELLS

    def __call__(self, x, gs):
        return fused_out_quant.h3_out_quant_fp4(x, gs)

    def reference(self, x, gs):
        return _quantize(x, gs)

    def is_valid(self, x, gs):
        _validate(x, gs)


class H3OutAllToAllFp4(OpWrapper):
    """Scatter sequence rows and gather head columns as codes and scale bytes."""

    ARCHS = frozenset({Arch.SM_100})

    CELLS = (
        Cell(why="four head shards with partial scale-row tile", spec=dict(ulysses=4, rows=129)),
    )

    def __call__(self, out, gs, process_group):
        return fused_out_a2a.h3_out_a2a_fp4(out, gs, process_group)

    def reference(self, per_rank_out, gs, rank):
        """Gather the rank's token range from every source's heads, then quantize."""
        inputs = [x.chunk(len(per_rank_out), dim=1)[rank] for x in per_rank_out]
        gathered = torch.cat(inputs, dim=2).flatten(2)
        return _quantize(gathered, gs)

    def is_valid(self, out, gs, process_group):
        _validate(out.flatten(2), gs)
        assert out.ndim == 4 and out.shape[0] == 1
        assert out.shape[1] % torch.distributed.get_world_size(process_group) == 0


norm_mod_fp4 = H3NormModFp4()
gate_res_norm_mod_fp4 = H3GateResNormModFp4()
swiglu_fp4 = H3SwiGLUFp4()
out_quant_fp4 = H3OutQuantFp4()
out_all_to_all_fp4 = H3OutAllToAllFp4()
