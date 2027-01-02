# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Target-local kernel: reuses stock CuTe AdaLN helpers and adds cross-block external-gate fusion.
"""Blackwell SM100+ CuTe-DSL cross-block external-gate AdaLN extension for the u2 target."""

from __future__ import annotations

import torch

from ...kernels.adaln_cute import (
    _CUTE_AVAILABLE,
    EPS,
    KEEP,
    M_ROWS,
    MOD_D,
    MOD_ROW_BYTES,
    PF_DIST,
    PF_GRP,
    ROW_BYTES,
    STREAM,
    THREADS,
    WPT,
    D,
    _ensure_aligned_32,
    _pad_mod_rows,
    adaln_gate_res_norm_mod_cute,
)

EXT_SHIFT_OFF = 0 * D * 2
EXT_SCALE_OFF = 1 * D * 2

if _CUTE_AVAILABLE:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int64

    from ...kernels.adaln_cute import (
        _ld_row,
        _st_row,
        fhadd2,
        fhmul2,
        fma_bf16x2,
        ld_shared_v4f,
        mul2,
        pack_bf16x2,
        prefetch_l2,
        sumsq_bf16x2,
    )

    class _AdalnExtRunner:
        """SM100+ CuTe-DSL fused cross-block gate-residual + RMSNorm + AdaLN (cols 0/1)."""

        def __init__(self, gate_row_bytes: int):
            self.gate_row_bytes = gate_row_bytes

        @cute.kernel
        def h3_gate_res_norm_mod_ext_cute(
            self,
            mX: cute.Tensor,
            mA: cute.Tensor,
            mGate: cute.Tensor,
            mW: cute.Tensor,
            mMod: cute.Tensor,
            mIdx: cute.Tensor,
            mX1: cute.Tensor,
            mM: cute.Tensor,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            row, _, _ = cute.arch.block_idx()
            lane = cute.arch.lane_idx()
            warp = cute.arch.warp_idx()

            smem = cutlass.utils.SmemAllocator()
            red = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
            red_base = red.iterator.toint()

            k = mIdx[row] % M_ROWS
            if k < 0:
                k = k + M_ROWS

            off8 = Int64(tidx * 32)
            off4 = Int64(tidx * 16)
            row_off = Int64(row) * ROW_BYTES
            x_p = mX.iterator.toint() + row_off  # pyrefly: ignore[missing-attribute]
            a_p = mA.iterator.toint() + row_off  # pyrefly: ignore[missing-attribute]
            x1_p = mX1.iterator.toint() + row_off  # pyrefly: ignore[missing-attribute]
            m_p = mM.iterator.toint() + row_off  # pyrefly: ignore[missing-attribute]
            w_p = mW.iterator.toint()  # pyrefly: ignore[missing-attribute]
            gate_p = (
                mGate.iterator.toint()  # pyrefly: ignore[missing-attribute]
                + Int64(k) * self.gate_row_bytes
            )
            mod_p = (
                mMod.iterator.toint()  # pyrefly: ignore[missing-attribute]
                + Int64(k) * MOD_ROW_BYTES
            )

            if tidx == 0:
                if row % PF_GRP == 0:
                    rp = row + PF_DIST
                    nrow = cutlass.min(mX.shape[0] - rp, PF_GRP)
                    if nrow > 0:
                        pf_off = Int64(rp) * ROW_BYTES
                        prefetch_l2(
                            mX.iterator.toint() + pf_off,  # pyrefly: ignore[missing-attribute]
                            nrow * ROW_BYTES,
                        )
                        prefetch_l2(
                            mA.iterator.toint() + pf_off,  # pyrefly: ignore[missing-attribute]
                            nrow * ROW_BYTES,
                        )
            xv = _ld_row(x_p, off8, off4, STREAM)
            av = _ld_row(a_p, off8, off4, STREAM)
            gv = _ld_row(gate_p, off8, off4, KEEP)

            acc0 = (Float32(0.0), Float32(0.0))
            acc1 = (Float32(0.0), Float32(0.0))
            x1w = [fma_bf16x2(gv[q], av[q], xv[q]) for q in range(WPT)]
            _st_row(x1_p, off8, off4, x1w)
            for q in cutlass.range_constexpr(WPT):
                if q % 2 == 0:
                    acc0 = sumsq_bf16x2(x1w[q], acc0[0], acc0[1])
                else:
                    acc1 = sumsq_bf16x2(x1w[q], acc1[0], acc1[1])
            ss = (acc0[0] + acc1[0]) + (acc0[1] + acc1[1])
            ss = cute.arch.warp_reduction_sum(ss)
            if lane == 0:
                red[warp] = ss
            if tidx == 7:
                red[7] = Float32(0.0)
            cute.arch.barrier()
            r0 = ld_shared_v4f(red_base)
            r1 = ld_shared_v4f(red_base + 16)
            tot = ((r0[0] + r0[1]) + (r0[2] + r0[3])) + ((r1[0] + r1[1]) + (r1[2] + r1[3]))
            rstd = cute.math.rsqrt(tot * (1.0 / D) + EPS, fastmath=True)
            rs2 = (rstd, rstd)

            wv = _ld_row(w_p, off8, off4, KEEP)
            sv = _ld_row(mod_p + EXT_SCALE_OFF, off8, off4, KEEP)
            hv = _ld_row(mod_p + EXT_SHIFT_OFF, off8, off4, KEEP)
            o2 = []
            for q in cutlass.range_constexpr(WPT):
                t = mul2(fhmul2(x1w[q], wv[q]), rs2)
                nb = pack_bf16x2(t[0], t[1])
                u = fhmul2(nb, sv[q])
                v = fhadd2(nb, u[0], u[1])
                mm = fhadd2(hv[q], v[0], v[1])
                o2.append(pack_bf16x2(mm[0], mm[1]))
            _st_row(m_p, off8, off4, o2)

        @cute.jit
        def __call__(
            self,
            mX: cute.Tensor,
            mA: cute.Tensor,
            mGate: cute.Tensor,
            mW: cute.Tensor,
            mMod: cute.Tensor,
            mIdx: cute.Tensor,
            mX1: cute.Tensor,
            mM: cute.Tensor,
            stream: cuda.CUstream,
        ):
            S = mX.shape[0]
            self.h3_gate_res_norm_mod_ext_cute(mX, mA, mGate, mW, mMod, mIdx, mX1, mM).launch(
                grid=[S, 1, 1],
                block=[THREADS, 1, 1],
                min_blocks_per_mp=5,
                preferred_smem_carveout=0,
                stream=stream,
            )

    _AdalnExtRunner.h3_gate_res_norm_mod_ext_cute.set_name_prefix(
        _AdalnExtRunner.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    _compiled_ext: dict[tuple[int, int], object] = {}

    def _get_compiled_ext(device_idx: int, gate_stride: int):
        key = (device_idx, gate_stride)
        fn = _compiled_ext.get(key)
        if fn is None:
            s = cute.sym_int()
            bf = cutlass.BFloat16
            fx = cute.runtime.make_fake_tensor(bf, (s, D), stride=(D, 1), assumed_align=16)
            fa = cute.runtime.make_fake_tensor(bf, (s, D), stride=(D, 1), assumed_align=16)
            fgate = cute.runtime.make_fake_tensor(
                bf, (M_ROWS, D), stride=(gate_stride, 1), assumed_align=16
            )
            fw = cute.runtime.make_fake_tensor(bf, (D,), stride=(1,), assumed_align=16)
            fmod = cute.runtime.make_fake_tensor(
                bf, (M_ROWS, MOD_D), stride=(MOD_D, 1), assumed_align=16
            )
            fidx = cute.runtime.make_fake_tensor(cutlass.Int32, (s,), stride=(1,), assumed_align=4)
            fx1 = cute.runtime.make_fake_tensor(bf, (s, D), stride=(D, 1), assumed_align=16)
            fm = cute.runtime.make_fake_tensor(bf, (s, D), stride=(D, 1), assumed_align=16)
            runner = _AdalnExtRunner(gate_row_bytes=gate_stride * 2)
            fn = cute.compile(
                runner,
                fx,
                fa,
                fgate,
                fw,
                fmod,
                fidx,
                fx1,
                fm,
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _compiled_ext[key] = fn
        return fn


def adaln_cute_available(device: torch.device) -> bool:
    """Return True when SM100+ Blackwell CuTe-DSL AdaLN kernel is usable on ``device``."""
    return (
        _CUTE_AVAILABLE
        and device.type == "cuda"
        and tuple(torch.cuda.get_device_capability(device)) in ((10, 0), (10, 3))
    )


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_adaln_ext_cute_u2",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _adaln_gate_res_norm_mod_ext_cute_op(
    x: torch.Tensor,
    a: torch.Tensor,
    gate: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Opaque SM100+ CuTe-DSL custom op for cross-block gate_res_norm_mod_ext (D=5376)."""
    if not _CUTE_AVAILABLE:
        raise RuntimeError("CuTe-DSL (nvidia-cutlass-dsl) is not available")
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or a.dtype != torch.bfloat16
        or gate.dtype != torch.bfloat16
        or w.dtype != torch.bfloat16
        or mod.dtype != torch.bfloat16
    ):
        raise ValueError(
            "adaln_gate_res_norm_mod_ext_cute requires CUDA BF16 tensors x, a, gate, w, mod"
        )
    if a.shape != x.shape or x.shape[-1] != D:
        raise ValueError(
            f"Expected x and a of shape [..., {D}], got {tuple(x.shape)} vs {tuple(a.shape)}"
        )
    if gate.ndim != 2 or gate.shape[1] != D or not (1 <= gate.shape[0] <= M_ROWS):
        raise ValueError(f"Expected gate of shape [1..{M_ROWS}, {D}], got {tuple(gate.shape)}")
    if w.ndim != 1 or w.shape[0] != D:
        raise ValueError(f"Expected w of shape ({D},), got {tuple(w.shape)}")
    if mod.ndim != 2 or mod.shape[1] != MOD_D or not (1 <= mod.shape[0] <= M_ROWS):
        raise ValueError(f"Expected mod of shape [1..{M_ROWS}, {MOD_D}], got {tuple(mod.shape)}")
    if idx.ndim != 1 or idx.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            f"Expected 1D int32/int64 idx, got shape={tuple(idx.shape)} dtype={idx.dtype}"
        )
    if any(t.device != x.device for t in (a, gate, w, mod, idx)):
        raise ValueError("All inputs to adaln_gate_res_norm_mod_ext_cute must reside on x.device")

    x2 = _ensure_aligned_32(x.reshape(-1, D))
    rows = x2.shape[0]
    if idx.shape[0] != rows:
        raise ValueError(
            f"Expected idx length {rows} matching flattened x rows, got {idx.shape[0]}"
        )

    x1 = torch.empty((rows, D), dtype=torch.bfloat16, device=x2.device)
    m = torch.empty((rows, D), dtype=torch.bfloat16, device=x2.device)
    if rows == 0:
        return x1.view(x.shape), m.view(x.shape)

    a2 = _ensure_aligned_32(a.reshape(-1, D))
    if (
        gate.shape[0] == M_ROWS
        and gate.stride(1) == 1
        and gate.stride(0) in (D, MOD_D)
        and gate.data_ptr() % 32 == 0
    ):
        gate2 = gate
    else:
        gate2 = _ensure_aligned_32(_pad_mod_rows(gate))
    w1 = _ensure_aligned_32(w)
    mod2 = _ensure_aligned_32(_pad_mod_rows(mod))
    idx1 = idx if idx.dtype == torch.int32 else idx.to(torch.int32)
    if not idx1.is_contiguous():
        idx1 = idx1.contiguous()

    device_idx = x2.device.index if x2.device.index is not None else torch.cuda.current_device()
    with torch.cuda.device(x2.device):
        _get_compiled_ext(device_idx, gate2.stride(0))(x2, a2, gate2, w1, mod2, idx1, x1, m)
    return x1.view(x.shape), m.view(x.shape)


@_adaln_gate_res_norm_mod_ext_cute_op.register_fake
def _(
    x: torch.Tensor,
    a: torch.Tensor,
    gate: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return x.new_empty(x.shape), x.new_empty(x.shape)


def adaln_gate_res_norm_mod_ext_cute(
    x: torch.Tensor,
    a: torch.Tensor,
    gate: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Blackwell SM100+ CuTe-DSL fused cross-block external-gate residual + RMSNorm + AdaLN."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, a, gate, w, mod)):
        raise ValueError("MiniMax-H3 CuTe-DSL gate_res_norm_mod_ext does not support autograd")
    return torch.ops.trtllm.minimax_h3_v2_adaln_ext_cute_u2(x, a, gate, w, mod, idx)


__all__ = [
    "D",
    "EPS",
    "M_ROWS",
    "MOD_D",
    "adaln_cute_available",
    "adaln_gate_res_norm_mod_cute",
    "adaln_gate_res_norm_mod_ext_cute",
]
