# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused Step-5 multicast AllReduce with a per-row three-slot Lamport protocol.

Works uniformly across 1, 2, or 4 GB300 NVL72 trays (`world_size in {2, 4, 8, 16}`) inside one
NVLink-5 domain using `McastGPUBuffer`'s 3-region flag-free per-row multicast slot protocol:

* Every rank owns one unicast (`own`) and one NVLS multicast (`mcast`) view of 3 cycling slot
  regions initialized to `-0.0` (`0x80000000`, the Lamport "not yet written" sentinel).
* Each row `r` tracks its own device-side participation index `slot = ctl[r * 32] in {0, 1, 2}`,
  making the kernel 100% variable-batch and CUDA-graph capture/replay safe with zero global flag
  contention and zero exit barrier.
* Each CTA publishes its rows through the multicast mapping and clears the previous
  slot in local memory. A consumer advances its row counter after reading all rank slots.
* TP4 and TP8 poll all rank slots together while the residual and weight loads are in flight.
  Reduction follows rank order in FP32 before the residual add and optional RMSNorm and NVFP4.
* Supports SM103 Programmatic Dependent Launch (`griddepcontrol.wait` / `launch_dependents`)
  and TVM-FFI low-overhead host launch (`--enable-tvm-ffi`).
"""

from __future__ import annotations

from typing import Optional

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import from_dlpack, make_fake_stream
from cutlass.cutlass_dsl import T, dsl_user_op

try:
    from cutlass.memory import SmemAllocator
except ImportError:
    from cutlass.utils import SmemAllocator

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.kernels.blackwell.utils import (
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
)

from .step5_comm_fp4_cute import (
    HIDDEN,
    _asm,
    _bf16x2_to_f32x2,
    _f32x2_to_bf16x2,
    _ld_b32_volatile,
    _ldg_v4_f32,
    _ldg_v4_u32,
    _sanitize_bf16x2,
    _stg_u32,
    _stg_v4_f32,
    _stg_v4_u32,
    _struct,
    _unpack,
    _v,
)
from .step5_comm_fp4_cute import _rmsnorm_and_nvfp4_epilogue as _epilogue_norm_and_fp4
from .step5_elementwise_cute import _dev_anchor
from .step5_lamport import multimem_st_v4, poll_reduce_v4

THREADS = 512
NEG_ZERO = -2147483648  # 0x80000000 (two BF16 -0.0 or one FP32 -0.0)
MAX_SLOT_ROWS = 512
MAX_SLOT_CTAS = 128  # <= 152 SMs on GB300 -> guaranteed 100% resident, deadlock-free
STATE_STRIDE_I32 = 32  # 128 bytes = 1 L2 cache line per row state counter


@dsl_user_op
def _ld_v4_volatile_u32(addr: Int64, *, loc=None, ip=None):
    res = _asm(
        _struct(4, T.i32()),
        [_v(addr, loc, ip)],
        "ld.volatile.global.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
    )
    return _unpack(res, 4, Int32, T.i32(), loc, ip)


@dsl_user_op
def _st_volatile_v4_u32(
    addr: Int64, w0: Int32, w1: Int32, w2: Int32, w3: Int32, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Int32(w0).ir_value(loc=loc, ip=ip),
            Int32(w1).ir_value(loc=loc, ip=ip),
            Int32(w2).ir_value(loc=loc, ip=ip),
            Int32(w3).ir_value(loc=loc, ip=ip),
        ],
        "st.volatile.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class Step5MnnvlSlotArRmsNormCute:
    """Fuse multicast reduction, FP32 residual update and optional RMSNorm and NVFP4."""

    def __init__(
        self,
        *,
        world: int,
        rank: int,
        region_bytes: int,
        with_shared: bool = False,
        has_norm: bool = True,
        write_fp4: bool = False,
        is_swizzled: bool = False,
        use_pdl: bool = True,
        use_multicast: bool = True,
    ):
        assert world in (2, 4, 8, 16), f"unsupported MNNVL world size {world}"
        assert 0 <= rank < world
        assert not (write_fp4 and not has_norm)
        self.world = int(world)
        self.rank = int(rank)
        self.region_bytes = int(region_bytes)
        self.with_shared = bool(with_shared)
        self.has_norm = bool(has_norm)
        self.write_fp4 = bool(write_fp4)
        self.is_swizzled = bool(is_swizzled)
        self.use_pdl = bool(use_pdl)
        self.use_multicast = bool(use_multicast)

    @cute.jit
    def __call__(
        self,
        anchor: cute.Tensor,
        part_base: Int64,
        shared_base: Int64,
        res_base: Int64,
        w_base: Int64,
        gs_ptr: Int64,
        out_bf16_base: Int64,
        out_fp4_base: Int64,
        out_sf_base: Int64,
        own_base: Int64,
        mcast_base: Int64,
        ctl_base: Int64,
        rows: Int32,
        grid_x: Int32,
        eps: Float32,
        stream,
    ):
        _ = anchor
        self.kernel(
            part_base,
            shared_base,
            res_base,
            w_base,
            gs_ptr,
            out_bf16_base,
            out_fp4_base,
            out_sf_base,
            own_base,
            mcast_base,
            ctl_base,
            rows,
            grid_x,
            eps,
        ).launch(grid=[grid_x, 1, 1], block=[THREADS, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        part_base: Int64,
        shared_base: Int64,
        res_base: Int64,
        w_base: Int64,
        gs_ptr: Int64,
        out_bf16_base: Int64,
        out_fp4_base: Int64,
        out_sf_base: Int64,
        own_base: Int64,
        mcast_base: Int64,
        ctl_base: Int64,
        rows: Int32,
        grid_x: Int32,
        eps: Float32,
    ):
        bid, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()

        smem = SmemAllocator()
        s_sums = smem.allocate_tensor(Float32, cute.make_layout(16), byte_alignment=16)

        W: cutlass.Constexpr = self.world
        RANK: cutlass.Constexpr = self.rank
        ROW_STRIDE: cutlass.Constexpr = W * HIDDEN * 2  # bytes for all W ranks' slots of 1 row
        RANK_STRIDE: cutlass.Constexpr = HIDDEN * 2  # 8192 B per rank per row
        e0 = Int64(tid) * 8
        neg0 = Int32(NEG_ZERO)

        if const_expr(self.use_pdl):
            griddepcontrol_wait()

        # Phase 1: push every row owned by this CTA via 1 hardware NVLS multicast store.
        row_p = bid
        while row_p < rows:
            slot_p = _ld_b32_volatile(ctl_base + Int64(row_p) * Int64(STATE_STRIDE_I32 * 4))
            in_off_b = Int64(row_p) * Int64(RANK_STRIDE) + e0 * 2
            pw0, pw1, pw2, pw3 = _ldg_v4_u32(part_base + in_off_b)
            if const_expr(self.with_shared):
                shw0, shw1, shw2, shw3 = _ldg_v4_u32(shared_base + in_off_b)
                v0, v1 = _bf16x2_to_f32x2(pw0)
                v2, v3 = _bf16x2_to_f32x2(pw1)
                v4, v5 = _bf16x2_to_f32x2(pw2)
                v6, v7 = _bf16x2_to_f32x2(pw3)
                q0, q1 = _bf16x2_to_f32x2(shw0)
                q2, q3 = _bf16x2_to_f32x2(shw1)
                q4, q5 = _bf16x2_to_f32x2(shw2)
                q6, q7 = _bf16x2_to_f32x2(shw3)
                pw0 = _f32x2_to_bf16x2(v0 + q0, v1 + q1)
                pw1 = _f32x2_to_bf16x2(v2 + q2, v3 + q3)
                pw2 = _f32x2_to_bf16x2(v4 + q4, v5 + q5)
                pw3 = _f32x2_to_bf16x2(v6 + q6, v7 + q7)

            sw0 = _sanitize_bf16x2(pw0)
            sw1 = _sanitize_bf16x2(pw1)
            sw2 = _sanitize_bf16x2(pw2)
            sw3 = _sanitize_bf16x2(pw3)

            reg_off = Int64(slot_p) * Int64(self.region_bytes) + Int64(row_p) * Int64(ROW_STRIDE)
            dst_mcast = mcast_base + reg_off + Int64(RANK * RANK_STRIDE) + e0 * 2
            if const_expr(self.use_multicast):
                multimem_st_v4(dst_mcast, sw0, sw1, sw2, sw3)
            else:
                _st_volatile_v4_u32(dst_mcast, sw0, sw1, sw2, sw3)

            # Clear previous region (slot + 2) % 3 in own HBM while multicast is in flight.
            prev_slot = slot_p + Int32(2)
            if prev_slot >= Int32(3):
                prev_slot = prev_slot - Int32(3)
            clr_base = (
                own_base
                + Int64(prev_slot) * Int64(self.region_bytes)
                + Int64(row_p) * Int64(ROW_STRIDE)
                + e0 * 2
            )
            for r in cutlass.range_constexpr(W):
                _st_volatile_v4_u32(clr_base + Int64(r * RANK_STRIDE), neg0, neg0, neg0, neg0)

            row_p = row_p + grid_x

        # Phase 2: poll all W peer slots in own HBM, accumulate in FP32, update residual & norm.
        row = bid
        while row < rows:
            ctl_addr = ctl_base + Int64(row) * Int64(STATE_STRIDE_I32 * 4)
            slot = _ld_b32_volatile(ctl_addr)
            poll_row = (
                own_base
                + Int64(slot) * Int64(self.region_bytes)
                + Int64(row) * Int64(ROW_STRIDE)
                + e0 * 2
            )

            preloaded = None
            res_lo = res_hi = None
            if const_expr(W in (4, 8)):
                res_addr = res_base + Int64(row) * Int64(HIDDEN * 4) + e0 * 4
                res_lo = _ldg_v4_f32(res_addr)
                res_hi = _ldg_v4_f32(res_addr + Int64(16))
                if const_expr(self.has_norm):
                    weight_lo = _ldg_v4_f32(w_base + e0 * 4)
                    weight_hi = _ldg_v4_f32(w_base + e0 * 4 + Int64(16))
                    preloaded = (res_lo, res_hi, weight_lo, weight_hi)
                values = poll_reduce_v4(poll_row, RANK_STRIDE, W, W)
                s0, s1, s2, s3 = values[0], values[1], values[2], values[3]
                s4, s5, s6, s7 = values[4], values[5], values[6], values[7]
            else:
                s0 = Float32(0.0)
                s1 = Float32(0.0)
                s2 = Float32(0.0)
                s3 = Float32(0.0)
                s4 = Float32(0.0)
                s5 = Float32(0.0)
                s6 = Float32(0.0)
                s7 = Float32(0.0)

                for r in cutlass.range_constexpr(W):
                    p_addr = poll_row + Int64(r * RANK_STRIDE)
                    u0, u1, u2, u3 = _ld_v4_volatile_u32(p_addr)
                    while (u0 == neg0) | (u1 == neg0) | (u2 == neg0) | (u3 == neg0):
                        u0, u1, u2, u3 = _ld_v4_volatile_u32(p_addr)
                    a0, a1 = _bf16x2_to_f32x2(u0)
                    a2, a3 = _bf16x2_to_f32x2(u1)
                    a4, a5 = _bf16x2_to_f32x2(u2)
                    a6, a7 = _bf16x2_to_f32x2(u3)
                    s0 = s0 + a0
                    s1 = s1 + a1
                    s2 = s2 + a2
                    s3 = s3 + a3
                    s4 = s4 + a4
                    s5 = s5 + a5
                    s6 = s6 + a6
                    s7 = s7 + a7

            if const_expr(self.has_norm):
                _epilogue_norm_and_fp4(
                    row,
                    tid,
                    warp,
                    lane,
                    s_sums,
                    s0,
                    s1,
                    s2,
                    s3,
                    s4,
                    s5,
                    s6,
                    s7,
                    res_base,
                    w_base,
                    gs_ptr,
                    out_bf16_base,
                    out_fp4_base,
                    out_sf_base,
                    eps,
                    True,
                    self.write_fp4,
                    self.is_swizzled,
                    preloaded,
                )
            else:
                res_off = Int64(row) * Int64(HIDDEN * 4) + e0 * 4
                if const_expr(res_lo is not None and res_hi is not None):
                    r0, r1, r2, r3 = res_lo
                    r4, r5, r6, r7 = res_hi
                else:
                    r0, r1, r2, r3 = _ldg_v4_f32(res_base + res_off)
                    r4, r5, r6, r7 = _ldg_v4_f32(res_base + res_off + Int64(16))
                h0, h1, h2, h3 = r0 + s0, r1 + s1, r2 + s2, r3 + s3
                h4, h5, h6, h7 = r4 + s4, r5 + s5, r6 + s6, r7 + s7
                _stg_v4_f32(res_base + res_off, h0, h1, h2, h3)
                _stg_v4_f32(res_base + res_off + Int64(16), h4, h5, h6, h7)
                o_b = out_bf16_base + Int64(row) * Int64(RANK_STRIDE) + e0 * 2
                _stg_v4_u32(
                    o_b,
                    _f32x2_to_bf16x2(h0, h1),
                    _f32x2_to_bf16x2(h2, h3),
                    _f32x2_to_bf16x2(h4, h5),
                    _f32x2_to_bf16x2(h6, h7),
                )

            cute.arch.sync_threads()
            if tid == 0:
                nxt = slot + Int32(1)
                if nxt >= Int32(3):
                    nxt = Int32(0)
                _stg_u32(ctl_addr, nxt)

            row = row + grid_x

        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            griddepcontrol_launch_dependents()


Step5MnnvlSlotArRmsNormCute.kernel.set_name_prefix(
    Step5MnnvlSlotArRmsNormCute.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


class Step5MnnvlArRuntime:
    """Multi-node NVLink-5 multicast slot AllReduce runtime for Step-5 TP4 / TP8 / TP16."""

    def __init__(self, mapping, max_rows: int = MAX_SLOT_ROWS):
        from tensorrt_llm._torch.distributed.ops import (
            _make_mnnvl_mcast_buffer,
            _mnnvl_workspace_all_succeeded,
            get_or_scale_allreduce_mnnvl_workspace,
            use_mnnvl_fabric_handle,
        )

        self.world = int(mapping.tp_size)
        self.rank = int(mapping.tp_rank)
        self.max_rows = int(max_rows)
        self.device = torch.device("cuda", torch.cuda.current_device())
        # TRTLLM_ENABLE_PDL defaults to 1. Set it to 0 before runtime creation
        # to diagnose launch ordering without programmatic dependent launches.
        self.use_pdl = bool(get_env_enable_pdl())

        # Reuse the TP communicator created by the library's MNNVL workspace.
        lib_ws = get_or_scale_allreduce_mnnvl_workspace(
            mapping, torch.bfloat16, buffer_size_bytes=2 * 1024 * 1024
        )
        comm = lib_ws["comm"]

        self.region_bytes = self.max_rows * self.world * HIDDEN * 2
        total_bytes = 3 * self.region_bytes
        self.handle = _make_mnnvl_mcast_buffer(
            comm, total_bytes, mapping, use_mnnvl_fabric_handle(mapping)
        )
        self._uc = self.handle.get_uc_buffer(self.rank, (total_bytes // 4,), torch.float32, 0)
        self._uc.view(torch.int32).fill_(NEG_ZERO)
        self._mc = self.handle.get_mc_buffer((total_bytes // 4,), torch.float32, 0)
        self._ctl = torch.zeros(
            (self.max_rows * STATE_STRIDE_I32,), dtype=torch.int32, device=self.device
        )
        self._dummy_gs = torch.ones((1,), dtype=torch.float32, device=self.device)
        torch.cuda.synchronize()
        if not _mnnvl_workspace_all_succeeded(comm, True):
            raise RuntimeError("Step5MnnvlArRuntime multicast workspace setup failed")

        self._own_ptr = self._uc.data_ptr()
        self._mc_ptr = self._mc.data_ptr()
        self._ctl_ptr = self._ctl.data_ptr()
        self._cache: dict = {}

    def _get_fn(self, with_shared: bool, has_norm: bool, write_fp4: bool, is_swizzled: bool):
        key = (with_shared, has_norm, write_fp4, is_swizzled)
        fn = self._cache.get(key)
        if fn is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f"Warm up Step5MnnvlSlotArRmsNormCute{key} before capture")
            anchor = _dev_anchor(self.device)
            kern = Step5MnnvlSlotArRmsNormCute(
                world=self.world,
                rank=self.rank,
                region_bytes=self.region_bytes,
                with_shared=with_shared,
                has_norm=has_norm,
                write_fp4=write_fp4,
                is_swizzled=is_swizzled,
                use_pdl=self.use_pdl,
            )
            fn = cute.compile(
                kern,
                from_dlpack(anchor, assumed_align=4),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int32(1),
                Int32(1),
                Float32(1e-5),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--opt-level 2 --enable-tvm-ffi",
            )
            self._cache[key] = fn
        return fn

    def warmup(self) -> None:
        """Pre-compile the 4 kernel variants used during decode before CUDA graph capture."""
        for key in (
            (False, True, False, False),  # post-attn / dense MLP without FP4
            (False, True, True, False),  # post-attn + inline linear NVFP4 quant
            (True, True, False, False),  # post-MoE (routed + shared) + norm
            (False, False, False, False),  # MTP final residual add
        ):
            self._get_fn(*key)

    def ar_rmsnorm_fp4(
        self,
        partial_bf16: torch.Tensor,
        residual_fp32: torch.Tensor,
        weight_fp32: torch.Tensor,
        eps: float,
        *,
        shared_bf16: Optional[torch.Tensor] = None,
        global_scale: Optional[torch.Tensor] = None,
        write_fp4: bool = False,
        is_swizzled: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        rows = partial_bf16.shape[0]
        assert 1 <= rows <= self.max_rows and partial_bf16.shape[1] == HIDDEN
        with_shared = shared_bf16 is not None
        out_bf16 = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=self.device)
        if write_fp4:
            out_fp4 = torch.empty((rows, HIDDEN // 2), dtype=torch.uint8, device=self.device)
            if is_swizzled:
                padded = ((rows + 127) // 128) * 128
                out_sf = torch.zeros((padded * 256,), dtype=torch.uint8, device=self.device)
            else:
                out_sf = torch.empty((rows * 256,), dtype=torch.uint8, device=self.device)
        else:
            out_fp4 = None
            out_sf = None
        fn = self._get_fn(with_shared, True, write_fp4, is_swizzled)
        grid_x = min(rows, MAX_SLOT_CTAS)
        gs = global_scale if (write_fp4 and global_scale is not None) else self._dummy_gs
        p_c = partial_bf16.contiguous()
        s_c = shared_bf16.contiguous() if with_shared else p_c
        fn(
            _dev_anchor(self.device),
            p_c.data_ptr(),
            s_c.data_ptr(),
            residual_fp32.data_ptr(),
            weight_fp32.data_ptr(),
            gs.data_ptr(),
            out_bf16.data_ptr(),
            out_fp4.data_ptr() if out_fp4 is not None else out_bf16.data_ptr(),
            out_sf.data_ptr() if out_sf is not None else out_bf16.data_ptr(),
            self._own_ptr,
            self._mc_ptr,
            self._ctl_ptr,
            rows,
            grid_x,
            float(eps),
        )
        return out_bf16, out_fp4, out_sf

    def ar_residual_add(
        self,
        partial_bf16: torch.Tensor,
        residual_fp32: torch.Tensor,
    ) -> torch.Tensor:
        rows = partial_bf16.shape[0]
        assert 1 <= rows <= self.max_rows and partial_bf16.shape[1] == HIDDEN
        out_bf16 = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=self.device)
        fn = self._get_fn(False, False, False, False)
        grid_x = min(rows, MAX_SLOT_CTAS)
        p_c = partial_bf16.contiguous()
        fn(
            _dev_anchor(self.device),
            p_c.data_ptr(),
            p_c.data_ptr(),
            residual_fp32.data_ptr(),
            self._dummy_gs.data_ptr(),
            self._dummy_gs.data_ptr(),
            out_bf16.data_ptr(),
            out_bf16.data_ptr(),
            out_bf16.data_ptr(),
            self._own_ptr,
            self._mc_ptr,
            self._ctl_ptr,
            rows,
            grid_x,
            1e-5,
        )
        return out_bf16


def build_step5_mnnvl_ar_runtime(
    mapping, max_rows: int = MAX_SLOT_ROWS
) -> Optional[Step5MnnvlArRuntime]:
    """Construct `Step5MnnvlArRuntime` when MNNVL multicast is supported on this mapping."""
    from tensorrt_llm._torch.distributed.ops import MNNVLAllReduce

    if mapping.enable_attention_dp or mapping.tp_size not in (2, 4, 8, 16):
        return None
    if not MNNVLAllReduce.is_mnnvl(mapping, torch.bfloat16, explicitly_requested=True):
        return None
    try:
        rt = Step5MnnvlArRuntime(mapping, max_rows=max_rows)
        rt.warmup()
        return rt
    except Exception:
        return None


__all__ = [
    "MAX_SLOT_ROWS",
    "Step5MnnvlArRuntime",
    "Step5MnnvlSlotArRmsNormCute",
    "build_step5_mnnvl_ar_runtime",
]
