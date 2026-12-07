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
"""Opt-in 4-slot consumer-ack async 1-way NVLink P2P channel for CSA2 peer offload.

Built on ``PeerBuffers`` (CUDA IPC / unicast MNNVL) and pure-Python CuTe DSL kernels with
cache-line-isolated footer metadata at ``base + 4 * slot_bytes``: CL0 (``+0..+15``) holds
``uint32 ready[4]`` and CL1 (``+128``) holds ``uint32 ack``. All waits are bounded by
``%globaltimer`` and latch sticky device + host fault flags without publishing partial slots.
"""

from __future__ import annotations

import os
from typing import Any, Optional

import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._utils import get_sm_version, prefer_pinned
from tensorrt_llm.logger import logger

from .peer_buffers import PeerBuffers

PEER_OFFLOAD_V2_ENV = "TRTLLM_CSA2_PEER_OFFLOAD_V2"
PEER_OFFLOAD_V2_MIN_GAP_ENV = "TRTLLM_CSA2_PEER_OFFLOAD_MIN_GAP_US"
PEER_OFFLOAD_V2_PAY_MB_ENV = "TRTLLM_CSA2_PEER_OFFLOAD_PAY_MB"
PEER_OFFLOAD_V2_RES_MB_ENV = "TRTLLM_CSA2_PEER_OFFLOAD_RES_MB"
PEER_OFFLOAD_V2_TIMEOUT_MS_ENV = "TRTLLM_CSA2_PEER_OFFLOAD_TIMEOUT_MS"
PEER_OFFLOAD_V2_OWN_FIRST_ENV = "TRTLLM_CSA2_PEER_OFFLOAD_OWN_FIRST"

_FOOTER_BYTES, _ACK_OFF_BYTES, _DEFAULT_CTAS = 256, 128, 128
_SAFETY_HEADROOM_BYTES, _DESC_RING, _DESC_WORDS = 64 << 20, 64, 35
_CHAN_CACHE: dict[tuple[Any, ...], Optional["PeerOffloadV2Channel"]] = {}
_KERNEL_CACHE: dict[tuple[bool, bool], tuple[Any, Any, Any]] = {}
_LOGGED: set[tuple[Any, ...]] = set()


class PeerOffloadTimeoutError(TimeoutError):
    """Raised when a bounded 4-slot PeerOffload V2 device wait exceeds its timeout."""


def _env_int(env: str, default: int, lo: int = 1, hi: int | None = None) -> int:
    try:
        val = max(lo, int(os.environ.get(env, "").strip() or default))
    except ValueError:
        val = max(lo, default)
    return min(hi, val) if hi is not None else val


def _eligible(m: Any) -> bool:
    return bool(m and getattr(m, "tp_size", 1) == 2 and getattr(m, "enable_attention_dp", False))


def _ckey(m: Any, name: str, sb: int) -> tuple[Any, ...]:
    return (name, tuple(m.tp_group), int(m.tp_rank), (int(sb) + 255) & ~255)


def peer_offload_v2_enabled() -> bool:
    return os.environ.get(PEER_OFFLOAD_V2_ENV, "0").strip() == "1"


def peer_offload_v2_min_gap_us() -> int:
    return _env_int(PEER_OFFLOAD_V2_MIN_GAP_ENV, 500, 0) if peer_offload_v2_enabled() else 0


def peer_offload_v2_own_first() -> bool:
    return os.environ.get(PEER_OFFLOAD_V2_OWN_FIRST_ENV, "1").strip() != "0"


def peer_offload_v2_timeout_ms() -> int:
    return _env_int(PEER_OFFLOAD_V2_TIMEOUT_MS_ENV, 5000, 1, 600_000)


def peer_offload_v2_slot_bytes() -> tuple[int, int]:
    pay = ((_env_int(PEER_OFFLOAD_V2_PAY_MB_ENV, 160) << 20) + 255) & ~255
    res = ((_env_int(PEER_OFFLOAD_V2_RES_MB_ENV, 64) << 20) + 255) & ~255
    return pay, res


def peer_offload_v2_reserved_bytes(mapping: Any) -> int:
    if not peer_offload_v2_enabled() or not _eligible(mapping):
        return 0
    return 4 * sum(peer_offload_v2_slot_bytes()) + 2 * _FOOTER_BYTES


def peer_offload_v2_safety_headroom_bytes() -> int:
    return _SAFETY_HEADROOM_BYTES


def peer_offload_v2_is_ready(mapping: Any) -> bool:
    if not _eligible(mapping):
        return False
    pay, res = peer_offload_v2_slot_bytes()
    chs = (_CHAN_CACHE.get(_ckey(mapping, "pay", pay)), _CHAN_CACHE.get(_ckey(mapping, "res", res)))
    return all(ch is not None and not ch.faulted for ch in chs)


def peer_offload_v2_available(mapping: Any) -> bool:
    if not peer_offload_v2_enabled() or not _eligible(mapping) or not IS_CUTLASS_DSL_AVAILABLE:
        return False
    pay, res = peer_offload_v2_slot_bytes()
    for k in (_ckey(mapping, "pay", pay), _ckey(mapping, "res", res)):
        if k in _CHAN_CACHE and (_CHAN_CACHE[k] is None or _CHAN_CACHE[k].faulted):
            return False
    return True


def _cuda_view(
    ptr: int, shape: tuple[int, ...], dtype: torch.dtype, dev: torch.device
) -> torch.Tensor:
    ts = "|u1" if dtype == torch.uint8 else "<i4"
    iface = {"data": (ptr, False), "shape": shape, "typestr": ts, "version": 3}
    return torch.as_tensor(type("_View", (), {"__cuda_array_interface__": iface})(), device=dev)


def _alloc_pinned_mapped(
    shape: tuple[int, ...], dtype: torch.dtype
) -> tuple[Optional[torch.Tensor], int]:
    try:
        from cuda.bindings import runtime as cudart

        t = torch.zeros(shape, dtype=dtype, pin_memory=prefer_pinned())
        if t.is_pinned():
            err, ptr = cudart.cudaHostGetDevicePointer(t.data_ptr(), 0)
            if err == cudart.cudaError_t.cudaSuccess and ptr:
                return t, int(ptr)
    except (ImportError, RuntimeError):
        pass
    return None, 0


if IS_CUTLASS_DSL_AVAILABLE:
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32, Int64, const_expr
    from cutlass._mlir import ir
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T, dsl_user_op

    from ..kernels.blackwell.utils import griddepcontrol_launch_dependents

    def _asm(res, ops, txt, con, *, loc=None, ip=None):
        kw = {
            "has_side_effects": True,
            "is_align_stack": False,
            "asm_dialect": llvm.AsmDialect.AD_ATT,
        }
        return llvm.inline_asm(res, ops, txt, con, **kw, loc=loc, ip=ip)

    @dsl_user_op
    def _timer(*, loc=None, ip=None) -> Int64:
        return Int64(_asm(T.i64(), [], "mov.u64 $0, %globaltimer;", "=l", loc=loc, ip=ip))

    @dsl_user_op
    def _sleep(ns: Int32, *, loc=None, ip=None) -> None:
        _asm(None, [Int32(ns).ir_value(loc=loc, ip=ip)], "nanosleep.u32 $0;", "r", loc=loc, ip=ip)

    @dsl_user_op
    def _fence_sys(*, loc=None, ip=None) -> None:
        _asm(None, [], "fence.acq_rel.sys;", "~{memory}", loc=loc, ip=ip)

    @dsl_user_op
    def _dw(a: Int64, k: int, *, loc=None, ip=None) -> Int64:
        v = [Int64(a + Int64(k * 8)).ir_value(loc=loc, ip=ip)]
        return Int64(_asm(T.i64(), v, "ld.global.nc.b64 $0, [$1];", "=l,l", loc=loc, ip=ip))

    @dsl_user_op
    def _ld32(a: Int64, op: str, *, loc=None, ip=None) -> Int32:
        v = [Int64(a).ir_value(loc=loc, ip=ip)]
        return Int32(_asm(T.i32(), v, f"{op} $0, [$1];", "=r,l,~{memory}", loc=loc, ip=ip))

    @dsl_user_op
    def _st32(a: Int64, x: Int32, op: str, *, loc=None, ip=None) -> None:
        v = [Int64(a).ir_value(loc=loc, ip=ip), Int32(x).ir_value(loc=loc, ip=ip)]
        _asm(None, v, f"{op} [$0], $1;", "l,r,~{memory}", loc=loc, ip=ip)

    @dsl_user_op
    def _atom_add_gpu(a: Int64, x: Int32, *, loc=None, ip=None) -> Int32:
        v = [Int64(a).ir_value(loc=loc, ip=ip), Int32(x).ir_value(loc=loc, ip=ip)]
        t = "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;"
        return Int32(_asm(T.i32(), v, t, "=r,l,r,~{memory}", loc=loc, ip=ip))

    @dsl_user_op
    def _cp_u8(s: Int64, d: Int64, *, loc=None, ip=None) -> None:
        v = [Int64(s).ir_value(loc=loc, ip=ip), Int64(d).ir_value(loc=loc, ip=ip)]
        t = "{\n\t.reg .b16 t;\n\tld.global.nc.u8 t, [$0];\n\tst.global.u8 [$1], t;\n\t}"
        _asm(None, v, t, "l,l,~{memory}", loc=loc, ip=ip)

    @dsl_user_op
    def _copy_bytes_v(src: Int64, dst: Int64, width: int, *, loc=None, ip=None) -> None:
        tys, out_c, in_c = (
            ",".join(["i32"] * width),
            ",".join(["=r"] * width),
            ",".join(["r"] * width),
        )
        regs, sregs = (
            ",".join(f"${i}" for i in range(width)),
            ",".join(f"${i + 1}" for i in range(width)),
        )
        v = [Int64(src).ir_value(loc=loc, ip=ip)]
        t = f"ld.global.nc.L1::no_allocate.v{width}.b32 {{{regs}}}, [${width}];"
        w = _asm(ir.Type.parse(f"!llvm.struct<({tys})>"), v, t, f"{out_c},l", loc=loc, ip=ip)
        vals = [llvm.extractvalue(T.i32(), w, [i], loc=loc, ip=ip) for i in range(width)]
        ops = [Int64(dst).ir_value(loc=loc, ip=ip), *vals]
        _asm(
            None,
            ops,
            f"st.global.v{width}.b32 [$0], {{{sregs}}};",
            f"l,{in_c},~{{memory}}",
            loc=loc,
            ip=ip,
        )

    @cute.jit
    def _copy_bytes(
        src: Int64, dst: Int64, nbytes: Int64, tid: Int64, stride: Int64, use_v256: bool
    ) -> None:
        if nbytes > Int64(0):
            tail, did_v8 = Int64(0), Int32(0)
            if const_expr(use_v256):
                if ((src | dst) & Int64(31)) == Int64(0):
                    nvec, i = nbytes >> Int64(5), tid
                    while i < nvec:
                        off = i << Int64(5)
                        _copy_bytes_v(src + off, dst + off, 8)
                        i = i + stride
                    tail, did_v8 = nvec << Int64(5), Int32(1)
            if did_v8 == Int32(0) and ((src | dst) & Int64(15)) == Int64(0):
                nvec, i = nbytes >> Int64(4), tid
                while i < nvec:
                    off = i << Int64(4)
                    _copy_bytes_v(src + off, dst + off, 4)
                    i = i + stride
                tail = nvec << Int64(4)
            j = tail + tid
            while j < nbytes:
                _cp_u8(src + j, dst + j)
                j = j + stride

    @cute.jit
    def _bounded_poll(
        flag_p: Int64,
        target: Int32,
        fault_p: Int64,
        h_fault: Int64,
        timeout_ns: Int64,
        spin_ns: Int32,
    ) -> None:
        if _ld32(fault_p, "ld.acquire.gpu.global.b32") == Int32(0):
            if (_ld32(flag_p, "ld.relaxed.sys.global.b32") - target) < Int32(0):
                start_ns, done = _timer(), Int32(0)
                while done == Int32(0):
                    if (_ld32(flag_p, "ld.relaxed.sys.global.b32") - target) >= Int32(0):
                        done = Int32(1)
                    elif _ld32(fault_p, "ld.relaxed.gpu.global.b32") != Int32(0):
                        done = Int32(1)
                    elif (_timer() - start_ns) >= timeout_ns:
                        _st32(fault_p, Int32(1), "st.release.gpu.global.b32")
                        if h_fault != Int64(0):
                            _st32(h_fault, Int32(1), "st.release.sys.global.b32")
                        done = Int32(1)
                    elif spin_ns > Int32(0):
                        _sleep(spin_ns)
            if _ld32(fault_p, "ld.relaxed.gpu.global.b32") == Int32(0):
                _ = _ld32(flag_p, "ld.acquire.sys.global.b32")

    class PeerOffloadV2PushKernel:
        def __init__(self, use_v256: bool) -> None:
            self.use_v256 = use_v256

        @cute.jit
        def __call__(
            self, desc_ptr: Int64, spin_ns: Int32, flags: Int32, ctas: Int32, stream
        ) -> None:
            self.kernel(desc_ptr, spin_ns, flags, ctas).launch(
                grid=[ctas, 1, 1], block=[256, 1, 1], stream=stream
            )

        @cute.kernel
        def kernel(self, desc_ptr: Int64, spin_ns: Int32, flags: Int32, ctas: Int32) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            l_base, p_base, s_bytes = _dw(desc_ptr, 28), _dw(desc_ptr, 29), _dw(desc_ptr, 30)
            s_state, h_fault, timeout_ns = _dw(desc_ptr, 31), _dw(desc_ptr, 32), _dw(desc_ptr, 33)
            fault_p = s_state + Int64(8)
            epoch = _ld32(s_state, "ld.acquire.gpu.global.b32") + Int32(1)
            if (flags & Int32(1)) != Int32(0):
                if tidx == Int32(0):
                    ack_p = l_base + Int64(4) * s_bytes + Int64(_ACK_OFF_BYTES)
                    _bounded_poll(ack_p, epoch - Int32(4), fault_p, h_fault, timeout_ns, spin_ns)
                cute.arch.sync_threads()
            if _ld32(fault_p, "ld.acquire.gpu.global.b32") == Int32(0):
                slot = epoch & Int32(3)
                peer_part = p_base + Int64(slot) * s_bytes + _dw(desc_ptr, 24)
                tid, stride = Int64(bidx) * Int64(256) + Int64(tidx), Int64(ctas) * Int64(256)
                for seg in cutlass.range_constexpr(6):
                    s_src, s_off, s_nb = (
                        _dw(desc_ptr, 3 * seg),
                        _dw(desc_ptr, 3 * seg + 1),
                        _dw(desc_ptr, 3 * seg + 2),
                    )
                    _copy_bytes(s_src, peer_part + s_off, s_nb, tid, stride, self.use_v256)
                bnd_r = _dw(desc_ptr, 21)
                if bnd_r > Int64(0):
                    b_src, b_st = _dw(desc_ptr, 18), _dw(desc_ptr, 19)
                    b_sp, k_off = _dw(desc_ptr, 20), Int32(_dw(desc_ptr, 22))
                    dst_b, idx = peer_part + _dw(desc_ptr, 23), tid
                    while idx < bnd_r * Int64(5):
                        r = idx // bnd_r
                        src_a = b_src + (r * b_st + b_sp + idx - r * bnd_r) * Int64(4)
                        val = _ld32(src_a, "ld.global.nc.b32")
                        out_v = val - k_off if r < Int64(2) else val
                        _st32(dst_b + idx * Int64(4), out_v, "st.global.b32")
                        idx = idx + stride
                cute.arch.sync_threads()
                if tidx == Int32(0):
                    _fence_sys()
                    if (flags & Int32(2)) != Int32(0):
                        if _atom_add_gpu(s_state + Int64(4), Int32(1)) + Int32(1) == ctas:
                            _st32(s_state + Int64(4), Int32(0), "st.relaxed.gpu.global.b32")
                            if _ld32(fault_p, "ld.acquire.gpu.global.b32") == Int32(0):
                                _st32(s_state, epoch, "st.release.gpu.global.b32")
                                _fence_sys()
                                rdy_p = p_base + Int64(4) * s_bytes + Int64(slot) * Int64(4)
                                _st32(rdy_p, epoch, "st.release.sys.global.b32")
                                ack_p, ack_rs = _dw(desc_ptr, 25), _dw(desc_ptr, 27)
                                if ack_p != Int64(0) and ack_rs != Int64(0):
                                    if _ld32(
                                        ack_rs + Int64(4), "ld.acquire.gpu.global.b32"
                                    ) == Int32(0):
                                        ep = _ld32(ack_rs, "ld.acquire.gpu.global.b32")
                                        dst_a = (
                                            ack_p
                                            + Int64(4) * _dw(desc_ptr, 26)
                                            + Int64(_ACK_OFF_BYTES)
                                        )
                                        _st32(dst_a, ep, "st.release.sys.global.b32")

    class PeerOffloadV2WaitKernel:
        def __init__(self, use_pdl: bool) -> None:
            self.use_pdl = use_pdl

        @cute.jit
        def __call__(self, desc_ptr: Int64, spin_ns: Int32, stream) -> None:
            self.kernel(desc_ptr, spin_ns).launch(
                grid=[1, 1, 1], block=[32, 1, 1], stream=stream, use_pdl=self.use_pdl
            )

        @cute.kernel
        def kernel(self, desc_ptr: Int64, spin_ns: Int32) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            if tidx == Int32(0):
                l_base, s_bytes = _dw(desc_ptr, 28), _dw(desc_ptr, 30)
                h_fault, timeout_ns, r_state = (
                    _dw(desc_ptr, 32),
                    _dw(desc_ptr, 33),
                    _dw(desc_ptr, 34),
                )
                fault_p = r_state + Int64(4)
                epoch = _ld32(r_state, "ld.acquire.gpu.global.b32") + Int32(1)
                slot = epoch & Int32(3)
                ready_p = l_base + Int64(4) * s_bytes + Int64(slot) * Int64(4)
                _bounded_poll(ready_p, epoch, fault_p, h_fault, timeout_ns, spin_ns)
                if _ld32(fault_p, "ld.relaxed.gpu.global.b32") == Int32(0):
                    _fence_sys()
                    _st32(r_state, epoch, "st.release.gpu.global.b32")
            cute.arch.sync_threads()
            if const_expr(self.use_pdl):
                griddepcontrol_launch_dependents()

    class PeerOffloadV2AckKernel:
        @cute.jit
        def __call__(self, desc_ptr: Int64, stream) -> None:
            self.kernel(desc_ptr).launch(grid=[1, 1, 1], block=[32, 1, 1], stream=stream)

        @cute.kernel
        def kernel(self, desc_ptr: Int64) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            if tidx == Int32(0):
                p_base, s_bytes, r_state = _dw(desc_ptr, 29), _dw(desc_ptr, 30), _dw(desc_ptr, 34)
                if _ld32(r_state + Int64(4), "ld.acquire.gpu.global.b32") == Int32(0):
                    _fence_sys()
                    ack_p = p_base + Int64(4) * s_bytes + Int64(_ACK_OFF_BYTES)
                    ep = _ld32(r_state, "ld.acquire.gpu.global.b32")
                    _st32(ack_p, ep, "st.release.sys.global.b32")

    for _cls in (PeerOffloadV2PushKernel, PeerOffloadV2WaitKernel, PeerOffloadV2AckKernel):
        try:
            _cls.kernel.set_name_prefix(
                _cls.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
            )
        except TypeError:
            _cls.kernel.set_name_prefix(_cls.__name__, remove_cutlass_symbol=True)


def _get_kernels(use_v256: bool, use_pdl: bool) -> tuple[Any, Any, Any]:
    key = (use_v256, use_pdl)
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]
    if not IS_CUTLASS_DSL_AVAILABLE:
        raise RuntimeError("PeerOffload V2 requires CUTLASS CuTe DSL")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Compile PeerOffload V2 kernels before CUDA graph capture")
    import cuda.bindings.driver as cuda

    st = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    z64, z32, opts = Int64(0), Int32(1), "--enable-tvm-ffi"
    _KERNEL_CACHE[key] = (
        cute.compile(PeerOffloadV2PushKernel(use_v256), z64, z32, z32, z32, st, options=opts),
        cute.compile(PeerOffloadV2WaitKernel(use_pdl), z64, z32, st, options=opts),
        cute.compile(PeerOffloadV2AckKernel(), z64, st, options=opts),
    )
    return _KERNEL_CACHE[key]


class PeerOffloadV2Channel:
    """Persistent 4-slot consumer-ack async 1-way NVLink P2P channel for TP=2."""

    def __init__(
        self,
        local_ptr: int,
        peer_ptr: int,
        rank: int,
        slot_bytes: int,
        name: str,
        *,
        device: Optional[torch.device] = None,
        timeout_ms: Optional[int] = None,
        keepalive: object = None,
        transport: str = "emulated",
    ) -> None:
        self.local_ptr, self.peer_ptr, self.rank = int(local_ptr), int(peer_ptr), int(rank)
        self.slot_bytes, self.name = (int(slot_bytes) + 255) & ~255, name
        self.device = device or torch.device("cuda", torch.cuda.current_device())
        self.send_state = torch.zeros(3, dtype=torch.int32, device=self.device)
        self.recv_state = torch.zeros(2, dtype=torch.int32, device=self.device)
        self._host_fault, self._host_fault_dev_ptr = _alloc_pinned_mapped((1,), torch.int32)
        self._desc_host, self._desc_dev_ptr = _alloc_pinned_mapped(
            (_DESC_RING, _DESC_WORDS), torch.int64
        )
        self._desc_dev: Optional[torch.Tensor] = None
        if self._desc_host is None:
            self._desc_host = torch.zeros((_DESC_RING, _DESC_WORDS), dtype=torch.int64)
            self._desc_dev = torch.zeros(
                (_DESC_RING, _DESC_WORDS), dtype=torch.int64, device=self.device
            )
        self.timeout_ms = peer_offload_v2_timeout_ms() if timeout_ms is None else int(timeout_ms)
        if self.timeout_ms <= 0:
            raise ValueError(f"timeout_ms must be positive, got {self.timeout_ms}")
        self.timeout_ns = self.timeout_ms * 1_000_000
        self._desc_np = self._desc_host.numpy()
        self._desc_np[:, 28:35] = [
            self.local_ptr,
            self.peer_ptr,
            self.slot_bytes,
            self.send_state.data_ptr(),
            self._host_fault_dev_ptr,
            self.timeout_ns,
            self.recv_state.data_ptr(),
        ]
        if self._desc_dev is not None:
            self._desc_dev.copy_(self._desc_host)
            self._chan_desc_ptr = self._desc_dev.data_ptr()
        else:
            self._chan_desc_ptr = self._desc_dev_ptr
        self._desc_idx = self.host_send_ep = self.host_recv_ep = 0
        self.push_ctas, self.spin_ns, self.use_pdl = _DEFAULT_CTAS, 16, get_env_enable_pdl()
        self._use_v256, self._keepalive, self.transport = (
            get_sm_version() >= 100,
            keepalive,
            transport,
        )
        self._faulted = self._closed = False

    @staticmethod
    def buffer_bytes(slot_bytes: int) -> int:
        return 4 * ((int(slot_bytes) + 255) & ~255) + _FOOTER_BYTES

    @classmethod
    def create(cls, mapping: Any, name: str, slot_bytes: int) -> Optional["PeerOffloadV2Channel"]:
        if (
            not _eligible(mapping)
            or not IS_CUTLASS_DSL_AVAILABLE
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        sa = (int(slot_bytes) + 255) & ~255
        bufs = PeerBuffers.create(mapping, cls.buffer_bytes(sa))
        if bufs is None:
            return None
        r = int(mapping.tp_rank)
        ch = cls(
            bufs.local_ptr,
            bufs.peer_ptrs[1 - r],
            r,
            sa,
            name,
            keepalive=bufs,
            transport=bufs.transport.value,
        )
        if ("chan", name, r) not in _LOGGED:
            _LOGGED.add(("chan", name, r))
            logger.info(
                f"[PeerOffloadV2] '{name}' r={r} 4x{sa / 1048576:.1f} MiB t={ch.timeout_ms}ms ({ch.transport})"
            )
        return ch

    @property
    def faulted(self) -> bool:
        if self._closed or self._faulted:
            return True
        if self._host_fault is not None and int(self._host_fault[0]) != 0:
            self._faulted = True
            return True
        return False

    def check_fault(self, *, sync: bool = False) -> None:
        if sync and not self._closed:
            torch.cuda.current_stream(self.device).synchronize()
            if int(self.send_state[2].item()) != 0 or int(self.recv_state[1].item()) != 0:
                self._faulted = True
        if self.faulted:
            raise PeerOffloadTimeoutError(
                f"PeerOffload V2 '{self.name}' (rank={self.rank}) timed out after {self.timeout_ms} ms"
            )

    def close(self) -> None:
        self._closed = True
        self._keepalive = None

    def _kernels(self) -> tuple[Any, Any, Any]:
        return _get_kernels(self._use_v256, self.use_pdl)

    def _push_desc(self, slot: int, total_bytes: int, flags: int) -> None:
        if self._desc_dev_ptr != 0:
            desc_ptr = self._desc_dev_ptr + slot * _DESC_WORDS * 8
        else:
            assert self._desc_dev is not None and self._desc_host is not None
            self._desc_dev[slot].copy_(self._desc_host[slot], non_blocking=True)
            desc_ptr = self._desc_dev.data_ptr() + slot * _DESC_WORDS * 8
        ctas = 1 if total_bytes <= 0 else min(self.push_ctas, (int(total_bytes) + 8191) // 8192)
        st = torch.cuda.current_stream(self.device).cuda_stream
        self._kernels()[0](desc_ptr, self.spin_ns, flags, ctas, st)

    def pack_push_part(
        self,
        segs: list[tuple[int, int]],
        dst_off: int,
        flags: int,
        q_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        k_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        bounds: torch.Tensor,
        split: int,
        rows: int,
        key_off: int,
    ) -> None:
        self.check_fault()
        tensors = tuple(
            t if t.is_contiguous() else t.contiguous() for t in (*q_tensors, *k_tensors)
        )
        bnd = bounds if bounds.is_contiguous() else bounds.contiguous()
        if flags & 2:
            self.host_send_ep += 1
        slot = self._desc_idx & (_DESC_RING - 1)
        self._desc_idx += 1
        d = self._desc_np[slot]
        d[:28] = 0
        seg_order = (segs[0], segs[1], segs[2], segs[4], segs[5], segs[6])
        for idx, (t, seg) in enumerate(zip(tensors, seg_order)):
            d[3 * idx : 3 * idx + 3] = (t.data_ptr(), seg[0], seg[1])
        d[18:25] = (bnd.data_ptr(), bnd.stride(0), split, rows, key_off, segs[3][0], dst_off)
        self._push_desc(slot, sum(s[1] for s in seg_order) + rows * 20, flags)

    def _wait_slot(
        self, shape: tuple[int, ...], dtype: torch.dtype, dev: Optional[torch.device]
    ) -> torch.Tensor:
        self.check_fault()
        dev = dev or self.device
        self.host_recv_ep += 1
        st = torch.cuda.current_stream(dev).cuda_stream
        self._kernels()[1](self._chan_desc_ptr, self.spin_ns, st)
        return _cuda_view(
            self.local_ptr + (self.host_recv_ep & 3) * self.slot_bytes, shape, dtype, dev
        )

    def wait_payload(self, total_bytes: int, device: Optional[torch.device] = None) -> torch.Tensor:
        return self._wait_slot((int(total_bytes),), torch.uint8, device)

    def wait_results(
        self, total_rows: int, topk: int, device: Optional[torch.device] = None
    ) -> torch.Tensor:
        return self._wait_slot((int(total_rows), int(topk)), torch.int32, device)

    def push_results_and_ack(
        self, selections: torch.Tensor, ack_channel: Optional["PeerOffloadV2Channel"] = None
    ) -> None:
        self.check_fault()
        sel = selections if selections.is_contiguous() else selections.contiguous()
        self.host_send_ep += 1
        nbytes = int(sel.numel()) * int(sel.element_size())
        slot = self._desc_idx & (_DESC_RING - 1)
        self._desc_idx += 1
        d = self._desc_np[slot]
        d[:28] = 0
        d[0:3] = (sel.data_ptr(), 0, nbytes)
        if ack_channel is not None:
            d[25:28] = (
                ack_channel.peer_ptr,
                ack_channel.slot_bytes,
                ack_channel.recv_state.data_ptr(),
            )
        self._push_desc(slot, nbytes, 3)

    def ack_results(self) -> None:
        self.check_fault()
        self._kernels()[2](self._chan_desc_ptr, torch.cuda.current_stream(self.device).cuda_stream)


def peer_offload_v2_channels(
    mapping: Any,
) -> Optional[tuple[PeerOffloadV2Channel, PeerOffloadV2Channel]]:
    if not _eligible(mapping):
        return None
    pay, res = peer_offload_v2_slot_bytes()
    out: list[PeerOffloadV2Channel] = []
    for name, sb in (("pay", pay), ("res", res)):
        key = _ckey(mapping, name, sb)
        ch = _CHAN_CACHE.get(key)
        if key not in _CHAN_CACHE:
            ch = _CHAN_CACHE[key] = PeerOffloadV2Channel.create(mapping, name, sb)
        if ch is None or ch.faulted:
            return None
        out.append(ch)
    return out[0], out[1]


def peer_offload_v2_prealloc(mapping: Any) -> bool:
    if not peer_offload_v2_enabled() or not _eligible(mapping):
        return False
    chs = peer_offload_v2_channels(mapping)
    if chs is None:
        return False
    chs[0]._kernels()
    if ("prealloc", int(mapping.tp_rank)) not in _LOGGED:
        _LOGGED.add(("prealloc", int(mapping.tp_rank)))
        mb = peer_offload_v2_reserved_bytes(mapping) / 1048576
        logger.info(f"[PeerOffloadV2] Pre-allocated (rank={mapping.tp_rank}, {mb:.1f} MiB)")
    return True


def close_peer_offload_v2_channels(mapping: Any = None) -> None:
    tg = tuple(mapping.tp_group) if mapping is not None else None
    tr = int(mapping.tp_rank) if mapping is not None else None
    for key in list(_CHAN_CACHE):
        if tg is None or (key[1] == tg and key[2] == tr):
            ch = _CHAN_CACHE.pop(key, None)
            if ch is not None:
                ch.close()
