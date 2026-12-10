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
"""Auto-enabled 4-slot consumer-ack async 1-way NVLink P2P channel for CSA2 peer offload.

Built on ``PeerBuffers`` (CUDA IPC / unicast MNNVL) and pure-Python TVM-FFI CuTe DSL kernels
with cache-line-isolated footer metadata at ``base + 4 * slot_bytes``: CL0 (``+0..+15``) holds
``uint32 ready[4]`` and CL1 (``+128``) holds ``uint32 ack``. All waits execute on a single CTA
bounded by ``%globaltimer`` and latch sticky device + zero-copy host fault flags without
publishing partial or corrupted slots. Automatically activates on eligible SM100+ TP=2
attention-DP CSA2 context workers (``max_num_tokens >= 4096``); set
``TRTLLM_CSA2_PEER_OFFLOAD_V2=0`` to disable.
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
_IPC_ALIGN = 1 << 21
_SAFETY_HEADROOM_BYTES = 64 << 20
_MIN_AUTO_MAX_NUM_TOKENS = 4096
_DESC_RING, _DESC_WORDS, _CHAN_WORDS = 512, 32, 8
_CHAN_CACHE: dict[tuple[Any, ...], Optional["PeerOffloadV2Channel"]] = {}
_KERNEL_CACHE: dict[tuple[bool, bool, int], tuple[Any, Any, Any]] = {}
_LOGGED: set[tuple[Any, ...]] = set()


class PeerOffloadTimeoutError(TimeoutError):
    """Raised when a bounded 4-slot PeerOffload V2 device wait exceeds its timeout."""


def _env_int(env: str, default: int, lo: int = 1, hi: int | None = None) -> int:
    try:
        val = max(lo, int(os.environ.get(env, "").strip() or default))
    except ValueError:
        val = max(lo, default)
    return min(hi, val) if hi is not None else val


def _sm_supported() -> bool:
    sm = get_sm_version()
    return sm < 0 or sm >= 100


def peer_offload_v2_mapping_eligible(mapping: Any) -> bool:
    """Whether ``mapping`` is a TP=2 attention-DP group eligible for PeerOffload V2."""
    return bool(
        mapping
        and getattr(mapping, "tp_size", 1) == 2
        and getattr(mapping, "enable_attention_dp", False)
        and getattr(mapping, "pp_size", 1) == 1
        and getattr(mapping, "cp_size", 1) == 1
    )


def _ckey(m: Any, name: str, sb: int) -> tuple[Any, ...]:
    return (name, tuple(m.tp_group), int(m.tp_rank), (int(sb) + 255) & ~255)


def peer_offload_v2_min_gap_us() -> int:
    if os.environ.get(PEER_OFFLOAD_V2_ENV, "1").strip() == "0":
        return 0
    return _env_int(PEER_OFFLOAD_V2_MIN_GAP_ENV, 500, 0)


def peer_offload_v2_enabled() -> bool:
    """Whether 4-slot PeerOffload V2 is permitted (auto-enabled; set env to ``0`` to disable)."""
    return peer_offload_v2_min_gap_us() > 0


def peer_offload_v2_own_first() -> bool:
    return os.environ.get(PEER_OFFLOAD_V2_OWN_FIRST_ENV, "1").strip() != "0"


def peer_offload_v2_timeout_ms() -> int:
    return _env_int(PEER_OFFLOAD_V2_TIMEOUT_MS_ENV, 30_000, 1, 600_000)


def peer_offload_v2_slot_bytes() -> tuple[int, int]:
    pay = ((_env_int(PEER_OFFLOAD_V2_PAY_MB_ENV, 160) << 20) + 255) & ~255
    res = ((_env_int(PEER_OFFLOAD_V2_RES_MB_ENV, 64) << 20) + 255) & ~255
    return pay, res


def _ipc_aligned(nbytes: int) -> int:
    return (int(nbytes) + _IPC_ALIGN - 1) // _IPC_ALIGN * _IPC_ALIGN


def peer_offload_v2_available(mapping: Any) -> bool:
    """Whether this rank can join 4-slot PeerOffload V2 (healthy or not yet attempted)."""
    if (
        not peer_offload_v2_enabled()
        or not peer_offload_v2_mapping_eligible(mapping)
        or not IS_CUTLASS_DSL_AVAILABLE
        or not _sm_supported()
    ):
        return False
    pay, res = peer_offload_v2_slot_bytes()
    for k in (_ckey(mapping, "pay", pay), _ckey(mapping, "res", res)):
        if k in _CHAN_CACHE and (_CHAN_CACHE[k] is None or _CHAN_CACHE[k].faulted):
            return False
    return True


def peer_offload_v2_scenario_eligible(
    mapping: Any,
    *,
    sparse_attention_config: Any = None,
    max_num_tokens: int | None = None,
) -> bool:
    """Whether this CSA2 context worker scenario auto-enables PeerOffload V2."""
    if not peer_offload_v2_available(mapping):
        return False
    if sparse_attention_config is not None:
        if getattr(sparse_attention_config, "algorithm", None) != "csa2":
            return False
        get_offload = getattr(sparse_attention_config, "get_kv_cache_offload_config", None)
        if callable(get_offload) and get_offload() is not None:
            return False
    if max_num_tokens is not None and int(max_num_tokens) < _MIN_AUTO_MAX_NUM_TOKENS:
        return False
    return True


def peer_offload_v2_reserved_bytes(
    mapping: Any,
    *,
    sparse_attention_config: Any = None,
    max_num_tokens: int | None = None,
) -> int:
    """Per-rank PeerBuffers bytes (2 MiB IPC-aligned) needed if eligible, else 0."""
    if not peer_offload_v2_scenario_eligible(
        mapping,
        sparse_attention_config=sparse_attention_config,
        max_num_tokens=max_num_tokens,
    ):
        return 0
    pay, res = peer_offload_v2_slot_bytes()
    return _ipc_aligned(4 * pay + _FOOTER_BYTES) + _ipc_aligned(4 * res + _FOOTER_BYTES)


def peer_offload_v2_safety_headroom_bytes() -> int:
    return _SAFETY_HEADROOM_BYTES


def peer_offload_v2_is_allocated(mapping: Any) -> bool:
    """Whether both 4-slot channels are allocated for ``mapping`` (ignores sticky fault state)."""
    if not peer_offload_v2_mapping_eligible(mapping):
        return False
    pay, res = peer_offload_v2_slot_bytes()
    chs = (_CHAN_CACHE.get(_ckey(mapping, "pay", pay)), _CHAN_CACHE.get(_ckey(mapping, "res", res)))
    return all(ch is not None and not ch._closed for ch in chs)


def peer_offload_v2_is_ready(mapping: Any) -> bool:
    if not peer_offload_v2_mapping_eligible(mapping):
        return False
    pay, res = peer_offload_v2_slot_bytes()
    chs = (_CHAN_CACHE.get(_ckey(mapping, "pay", pay)), _CHAN_CACHE.get(_ckey(mapping, "res", res)))
    return all(ch is not None and not ch.faulted for ch in chs)


def _cuda_view(
    ptr: int,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    dev: torch.device,
    keepalive: object = None,
) -> torch.Tensor:
    ts = "|u1" if dtype == torch.uint8 else "<i4"
    iface = {"data": (ptr, False), "shape": shape, "typestr": ts, "version": 3}
    view = type("_View", (), {"__cuda_array_interface__": iface, "_keepalive": keepalive})()
    return torch.as_tensor(view, device=dev)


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
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T, dsl_user_op

    from ..kernels.blackwell.utils import griddepcontrol_launch_dependents, griddepcontrol_wait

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
    def _ld_vec(s: Int64, width: int, *, loc=None, ip=None):
        out_c = ",".join(["=r"] * width)
        regs = ",".join(f"${i}" for i in range(width))
        v = [Int64(s).ir_value(loc=loc, ip=ip)]
        t = f"ld.global.nc.L1::no_allocate.v{width}.b32 {{{regs}}}, [${width}];"
        st_ty = llvm.StructType.get_literal([T.i32()] * width)
        w = _asm(st_ty, v, t, f"{out_c},l", loc=loc, ip=ip)
        return tuple(
            Int32(llvm.extractvalue(T.i32(), w, [i], loc=loc, ip=ip)) for i in range(width)
        )

    @dsl_user_op
    def _st_vec(d: Int64, vals: tuple, *, loc=None, ip=None) -> None:
        w = len(vals)
        sregs, in_c = ",".join(f"${i + 1}" for i in range(w)), ",".join(["r"] * w)
        ops = [
            Int64(d).ir_value(loc=loc, ip=ip),
            *(Int32(x).ir_value(loc=loc, ip=ip) for x in vals),
        ]
        _asm(
            None,
            ops,
            f"st.global.v{w}.b32 [$0], {{{sregs}}};",
            f"l,{in_c},~{{memory}}",
            loc=loc,
            ip=ip,
        )

    @cute.jit
    def _copy_bytes(
        src: Int64, dst: Int64, nbytes: Int64, tid: Int64, stride: Int64, use_v256: bool
    ) -> None:
        if nbytes > Int64(0):
            tail = Int64(0)
            align = src | dst
            if const_expr(use_v256):
                if (align & Int64(31)) == Int64(0):
                    nvec, stride2, i = nbytes >> Int64(5), stride * Int64(2), tid
                    while i + stride < nvec:
                        o0, o1 = i << Int64(5), (i + stride) << Int64(5)
                        v0, v1 = _ld_vec(src + o0, 8), _ld_vec(src + o1, 8)
                        _st_vec(dst + o0, v0)
                        _st_vec(dst + o1, v1)
                        i = i + stride2
                    while i < nvec:
                        off = i << Int64(5)
                        _st_vec(dst + off, _ld_vec(src + off, 8))
                        i = i + stride
                    tail = nvec << Int64(5)
            if (align & Int64(15)) == Int64(0):
                rem = (nbytes - tail) >> Int64(4)
                i = tid
                while i < rem:
                    off = tail + (i << Int64(4))
                    _st_vec(dst + off, _ld_vec(src + off, 4))
                    i = i + stride
                tail = tail + (rem << Int64(4))
            if (align & Int64(3)) == Int64(0):
                rem = (nbytes - tail) >> Int64(2)
                i = tid
                while i < rem:
                    off = tail + (i << Int64(2))
                    _st32(dst + off, _ld32(src + off, "ld.global.nc.b32"), "st.global.b32")
                    i = i + stride
                tail = tail + (rem << Int64(2))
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
            self, desc_ptr: Int64, chan_ptr: Int64, flags: Int32, ctas: Int32, stream
        ) -> None:
            self.kernel(desc_ptr, chan_ptr, flags, ctas).launch(
                grid=[ctas, 1, 1], block=[256, 1, 1], stream=stream
            )

        @cute.kernel
        def kernel(self, desc_ptr: Int64, chan_ptr: Int64, flags: Int32, ctas: Int32) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            p_base, s_bytes = _dw(chan_ptr, 1), _dw(chan_ptr, 2)
            s_state, h_fault = _dw(chan_ptr, 3), _dw(chan_ptr, 4)
            fault_p = s_state + Int64(8)
            ack_p, ack_rs = _dw(desc_ptr, 25), _dw(desc_ptr, 27)
            ack_bad = Int32(0)
            if ack_rs != Int64(0):
                if _ld32(ack_rs + Int64(4), "ld.acquire.gpu.global.b32") != Int32(0):
                    ack_bad = Int32(1)
                    if bidx == Int32(0) and tidx == Int32(0):
                        _st32(fault_p, Int32(1), "st.release.gpu.global.b32")
                        if h_fault != Int64(0):
                            _st32(h_fault, Int32(1), "st.release.sys.global.b32")
            if ack_bad == Int32(0) and _ld32(fault_p, "ld.acquire.gpu.global.b32") == Int32(0):
                epoch = _ld32(s_state, "ld.acquire.gpu.global.b32") + Int32(1)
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
                        _st32(
                            dst_b + idx * Int64(4),
                            val - k_off if r < Int64(2) else val,
                            "st.global.b32",
                        )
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
                                if ack_p != Int64(0) and ack_rs != Int64(0):
                                    ep = _ld32(ack_rs, "ld.acquire.gpu.global.b32")
                                    dst_a = (
                                        ack_p + Int64(4) * _dw(desc_ptr, 26) + Int64(_ACK_OFF_BYTES)
                                    )
                                    _st32(dst_a, ep, "st.release.sys.global.b32")

    class PeerOffloadV2WaitKernel:
        def __init__(self, use_pdl: bool) -> None:
            self.use_pdl = use_pdl

        @cute.jit
        def __call__(self, chan_ptr: Int64, spin_ns: Int32, is_ack: Int32, stream) -> None:
            self.kernel(chan_ptr, spin_ns, is_ack).launch(
                grid=[1, 1, 1], block=[32, 1, 1], stream=stream, use_pdl=self.use_pdl
            )

        @cute.kernel
        def kernel(self, chan_ptr: Int64, spin_ns: Int32, is_ack: Int32) -> None:
            if const_expr(self.use_pdl):
                griddepcontrol_wait()
            tidx, _, _ = cute.arch.thread_idx()
            if tidx == Int32(0):
                l_base, s_bytes = _dw(chan_ptr, 0), _dw(chan_ptr, 2)
                h_fault, timeout_ns = _dw(chan_ptr, 4), _dw(chan_ptr, 5)
                if is_ack != Int32(0):
                    s_state = _dw(chan_ptr, 3)
                    epoch = _ld32(s_state, "ld.acquire.gpu.global.b32") + Int32(1)
                    ack_p = l_base + Int64(4) * s_bytes + Int64(_ACK_OFF_BYTES)
                    _bounded_poll(
                        ack_p, epoch - Int32(4), s_state + Int64(8), h_fault, timeout_ns, spin_ns
                    )
                else:
                    r_state = _dw(chan_ptr, 6)
                    fault_p = r_state + Int64(4)
                    epoch = _ld32(r_state, "ld.acquire.gpu.global.b32") + Int32(1)
                    rdy_p = l_base + Int64(4) * s_bytes + Int64(epoch & Int32(3)) * Int64(4)
                    _bounded_poll(rdy_p, epoch, fault_p, h_fault, timeout_ns, spin_ns)
                    if _ld32(fault_p, "ld.relaxed.gpu.global.b32") == Int32(0):
                        _fence_sys()
                        _st32(r_state, epoch, "st.release.gpu.global.b32")
            cute.arch.sync_threads()
            if const_expr(self.use_pdl):
                if is_ack == Int32(0):
                    griddepcontrol_launch_dependents()

    class PeerOffloadV2AckKernel:
        @cute.jit
        def __call__(self, chan_ptr: Int64, stream) -> None:
            self.kernel(chan_ptr).launch(grid=[1, 1, 1], block=[32, 1, 1], stream=stream)

        @cute.kernel
        def kernel(self, chan_ptr: Int64) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            if tidx == Int32(0):
                p_base, s_bytes, r_state = _dw(chan_ptr, 1), _dw(chan_ptr, 2), _dw(chan_ptr, 6)
                if _ld32(r_state + Int64(4), "ld.acquire.gpu.global.b32") == Int32(0):
                    _fence_sys()
                    ack_p = p_base + Int64(4) * s_bytes + Int64(_ACK_OFF_BYTES)
                    _st32(
                        ack_p,
                        _ld32(r_state, "ld.acquire.gpu.global.b32"),
                        "st.release.sys.global.b32",
                    )

    for _cls in (PeerOffloadV2PushKernel, PeerOffloadV2WaitKernel, PeerOffloadV2AckKernel):
        try:
            _cls.kernel.set_name_prefix(
                _cls.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
            )
        except TypeError:
            _cls.kernel.set_name_prefix(_cls.__name__, remove_cutlass_symbol=True)


def _get_kernels(use_v256: bool, use_pdl: bool, device: torch.device) -> tuple[Any, Any, Any]:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (use_v256, use_pdl, dev_idx)
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]
    if not IS_CUTLASS_DSL_AVAILABLE:
        raise RuntimeError("PeerOffload V2 requires CUTLASS CuTe DSL")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Compile PeerOffload V2 kernels before CUDA graph capture")
    import cuda.bindings.driver as cuda

    with torch.cuda.device(dev_idx):
        st = cuda.CUstream(torch.cuda.current_stream(dev_idx).cuda_stream)
        z64, z32, opts = Int64(0), Int32(1), "--enable-tvm-ffi"
        _KERNEL_CACHE[key] = (
            cute.compile(PeerOffloadV2PushKernel(use_v256), z64, z64, z32, z32, st, options=opts),
            cute.compile(PeerOffloadV2WaitKernel(use_pdl), z64, z32, z32, st, options=opts),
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
        self.timeout_ms = peer_offload_v2_timeout_ms() if timeout_ms is None else int(timeout_ms)
        if self.timeout_ms <= 0:
            raise ValueError(f"timeout_ms must be positive, got {self.timeout_ms}")
        self.timeout_ns = self.timeout_ms * 1_000_000
        self._chan_dev = torch.tensor(
            [
                self.local_ptr,
                self.peer_ptr,
                self.slot_bytes,
                self.send_state.data_ptr(),
                self._host_fault_dev_ptr,
                self.timeout_ns,
                self.recv_state.data_ptr(),
                0,
            ],
            dtype=torch.int64,
            device=self.device,
        )
        self._chan_desc_ptr = self._chan_dev.data_ptr()
        self._desc_host = torch.zeros(
            (_DESC_RING, _DESC_WORDS), dtype=torch.int64, pin_memory=prefer_pinned()
        )
        self._desc_dev = torch.zeros(
            (_DESC_RING, _DESC_WORDS), dtype=torch.int64, device=self.device
        )
        self._desc_host_ptr = self._desc_host.data_ptr()
        self._desc_dev_ptr = self._desc_dev.data_ptr()
        self._desc_np = self._desc_host.numpy()
        self._ring_events = (torch.cuda.Event(), torch.cuda.Event())
        self._desc_idx = self.host_send_ep = self.host_recv_ep = 0
        self.push_ctas, self.spin_ns = _DEFAULT_CTAS, 16
        sm = get_sm_version()
        self.use_pdl = sm >= 90 and get_env_enable_pdl()
        self._use_v256, self._keepalive, self.transport = sm >= 100, keepalive, transport
        self._faulted = self._closed = False

    @staticmethod
    def buffer_bytes(slot_bytes: int) -> int:
        return 4 * ((int(slot_bytes) + 255) & ~255) + _FOOTER_BYTES

    @classmethod
    def create(cls, mapping: Any, name: str, slot_bytes: int) -> Optional["PeerOffloadV2Channel"]:
        if (
            not peer_offload_v2_mapping_eligible(mapping)
            or not IS_CUTLASS_DSL_AVAILABLE
            or not _sm_supported()
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        from .communicator import Distributed

        sa = (int(slot_bytes) + 255) & ~255
        dist = Distributed.get(mapping)
        probe_flag, probe_ptr = _alloc_pinned_mapped((1,), torch.int32)
        del probe_flag
        agreed = dist.tp_allgather((sa, probe_ptr != 0))
        if len({x[0] for x in agreed}) != 1 or not all(x[1] for x in agreed):
            return None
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
                f"[PeerOffloadV2] '{name}' r={r} 4x{sa / 1048576:.1f} MiB "
                f"t={ch.timeout_ms}ms ({ch.transport})"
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
        if self._closed:
            return
        self._closed = True
        if (
            torch.cuda.is_available()
            and torch.cuda.is_initialized()
            and not torch.cuda.is_current_stream_capturing()
        ):
            torch.cuda.current_stream(self.device).synchronize()
        self._keepalive = None

    def _kernels(self) -> tuple[Any, Any, Any]:
        return _get_kernels(self._use_v256, self.use_pdl, self.device)

    def _next_desc_slot(self) -> int:
        half = _DESC_RING // 2
        slot = self._desc_idx & (_DESC_RING - 1)
        if self._desc_idx >= _DESC_RING and (slot == 0 or slot == half):
            self._ring_events[0 if slot == 0 else 1].synchronize()
        self._desc_idx += 1
        return slot

    def _push_desc(self, slot: int, total_bytes: int, flags: int, wait_ack: bool) -> None:
        from cuda.bindings import runtime as cudart

        stream = torch.cuda.current_stream(self.device)
        st = stream.cuda_stream
        if wait_ack:
            self._kernels()[1](self._chan_desc_ptr, self.spin_ns, 1, st)
        off_b = slot * _DESC_WORDS * 8
        desc_ptr = self._desc_dev_ptr + off_b
        err = cudart.cudaMemcpyAsync(
            desc_ptr,
            self._desc_host_ptr + off_b,
            28 * 8,
            cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
            st,
        )[0]
        if err != cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f"cudaMemcpyAsync failed for PeerOffload V2 descriptor: {err}")
        ctas = 1 if total_bytes <= 0 else min(self.push_ctas, (int(total_bytes) + 8191) // 8192)
        self._kernels()[0](desc_ptr, self._chan_desc_ptr, flags, ctas, st)
        half = _DESC_RING // 2
        if slot == half - 1:
            self._ring_events[0].record(stream)
        elif slot == _DESC_RING - 1:
            self._ring_events[1].record(stream)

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
        wait_ack = bool((flags & 1) and self.host_send_ep >= 4)
        if flags & 2:
            self.host_send_ep += 1
        slot = self._next_desc_slot()
        d = self._desc_np[slot]
        d[:28] = 0
        seg_order = (segs[0], segs[1], segs[2], segs[4], segs[5], segs[6])
        for idx, (t, seg) in enumerate(zip(tensors, seg_order)):
            d[3 * idx : 3 * idx + 3] = (t.data_ptr(), seg[0], seg[1])
        d[18:25] = (bnd.data_ptr(), bnd.stride(0), split, rows, key_off, segs[3][0], dst_off)
        self._push_desc(slot, sum(s[1] for s in seg_order) + rows * 20, flags, wait_ack)

    def _wait_slot(
        self, shape: tuple[int, ...], dtype: torch.dtype, dev: Optional[torch.device]
    ) -> torch.Tensor:
        self.check_fault()
        dev = dev or self.device
        self.host_recv_ep += 1
        st = torch.cuda.current_stream(dev).cuda_stream
        self._kernels()[1](self._chan_desc_ptr, self.spin_ns, 0, st)
        ptr = self.local_ptr + (self.host_recv_ep & 3) * self.slot_bytes
        return _cuda_view(ptr, shape, dtype, dev, keepalive=self._keepalive)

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
        wait_ack = self.host_send_ep >= 4
        self.host_send_ep += 1
        nbytes = int(sel.numel()) * int(sel.element_size())
        slot = self._next_desc_slot()
        d = self._desc_np[slot]
        d[:28] = 0
        d[0:3] = (sel.data_ptr(), 0, nbytes)
        if ack_channel is not None:
            d[25:28] = (
                ack_channel.peer_ptr,
                ack_channel.slot_bytes,
                ack_channel.recv_state.data_ptr(),
            )
        self._push_desc(slot, nbytes, 3, wait_ack)

    def ack_results(self) -> None:
        self.check_fault()
        self._kernels()[2](self._chan_desc_ptr, torch.cuda.current_stream(self.device).cuda_stream)


def peer_offload_v2_channels(
    mapping: Any, *, allow_faulted: bool = False
) -> Optional[tuple[PeerOffloadV2Channel, PeerOffloadV2Channel]]:
    if not peer_offload_v2_mapping_eligible(mapping):
        return None
    pay, res = peer_offload_v2_slot_bytes()
    k0, k1 = _ckey(mapping, "pay", pay), _ckey(mapping, "res", res)
    if k0 not in _CHAN_CACHE or k1 not in _CHAN_CACHE:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return None
        c0 = (
            _CHAN_CACHE.get(k0)
            if k0 in _CHAN_CACHE
            else PeerOffloadV2Channel.create(mapping, "pay", pay)
        )
        c1 = PeerOffloadV2Channel.create(mapping, "res", res) if c0 is not None else None
        if c0 is None or c1 is None:
            if c0 is not None:
                c0.close()
            _CHAN_CACHE[k0] = _CHAN_CACHE[k1] = None
            return None
        _CHAN_CACHE[k0], _CHAN_CACHE[k1] = c0, c1
    c0, c1 = _CHAN_CACHE[k0], _CHAN_CACHE[k1]
    if c0 is None or c1 is None:
        return None
    if not allow_faulted and (c0.faulted or c1.faulted):
        return None
    return c0, c1


def peer_offload_v2_prealloc(mapping: Any) -> bool:
    if not peer_offload_v2_available(mapping):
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
