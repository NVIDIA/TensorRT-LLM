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
``uint32 ready[4]``, CL1 ``+128`` holds ``uint32 ack``, and CL1 ``+132`` holds
``uint32 peer_recv_fault``. All waits execute on a single CTA bounded by ``%globaltimer`` for an
explicit host-assigned target epoch, latch sticky device + zero-copy host fault flags, notify the
peer sender via CL1 ``+132``, and sanitize the targeted slot; fault-gated device copies keep
timed-out consumers isolated from any late peer NVLink writes before the executor aborts the step
via the coordinated rank-crash path.

Each executor owns an isolated :class:`PeerOffloadV2Session` negotiated collectively at startup
(including peer transport, config overrides, and JIT compilation) and torn down with a two-phase
collective IPC barrier during terminal cleanup. Automatically activates on eligible SM100+ TP=2
attention-DP built-in DeepSeek-V4.1 CSA2 context workers (``max_num_tokens >= 4096`` with ratio-2
non-candidate FULL layers, excluding ``sleep_config`` ``NONE``/``MEMSET`` modes); set
``TRTLLM_CSA2_PEER_OFFLOAD_V2=0`` to disable.
"""

from __future__ import annotations

import os
from typing import Any, Optional

import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._utils import normalize_disagg_role, prefer_pinned
from tensorrt_llm.logger import logger

from .peer_buffers import _RETAINED_OWNERS, PeerBuffers, PeerTransport, tp_allgather_host

PEER_OFFLOAD_V2_ENV = "TRTLLM_CSA2_PEER_OFFLOAD_V2"
PEER_OFFLOAD_V2_MIN_GAP_ENV = "TRTLLM_CSA2_PEER_OFFLOAD_MIN_GAP_US"
PEER_OFFLOAD_V2_PAY_MB_ENV = "TRTLLM_CSA2_PEER_OFFLOAD_PAY_MB"
PEER_OFFLOAD_V2_RES_MB_ENV = "TRTLLM_CSA2_PEER_OFFLOAD_RES_MB"
PEER_OFFLOAD_V2_TIMEOUT_MS_ENV = "TRTLLM_CSA2_PEER_OFFLOAD_TIMEOUT_MS"
PEER_OFFLOAD_V2_OWN_FIRST_ENV = "TRTLLM_CSA2_PEER_OFFLOAD_OWN_FIRST"

# Bitmask flags for multi-part push transactions on PeerOffloadV2Channel.pack_push_part.
FLAG_FIRST_PART = 1
FLAG_LAST_PART = 2
FLAG_SINGLE_PART = FLAG_FIRST_PART | FLAG_LAST_PART

# Channel descriptor word indices (_chan_dev, 8 int64 words).
_CHAN_LOCAL_PTR = 0
_CHAN_PEER_PTR = 1
_CHAN_SLOT_BYTES = 2
_CHAN_SEND_STATE = 3
_CHAN_HOST_FAULT = 4
_CHAN_TIMEOUT_NS = 5
_CHAN_RECV_STATE = 6
_CHAN_WORDS = 8

# Per-push descriptor word indices (_desc_dev ring entries, 32 int64 words; 28 active).
_DESC_SEG_WORDS = 18  # 6 contiguous segments x (src_ptr, dst_off, nbytes)
_DESC_BND_SRC = 18
_DESC_BND_STRIDE = 19
_DESC_BND_SPLIT = 20
_DESC_BND_ROWS = 21
_DESC_BND_KEY_OFF = 22
_DESC_BND_DST_OFF = 23
_DESC_PART_OFF = 24
_DESC_ACK_PEER_PTR = 25
_DESC_ACK_SLOT_BYTES = 26
_DESC_ACK_RECV_STATE = 27
_DESC_ACTIVE_WORDS = 28
_DESC_WORDS = 32

_FOOTER_BYTES, _ACK_OFF_BYTES, _PEER_FAULT_OFF_BYTES, _DEFAULT_CTAS = 256, 128, 132, 128
_IPC_ALIGN = 1 << 21
_SAFETY_HEADROOM_BYTES = 64 << 20
_MIN_AUTO_MAX_NUM_TOKENS = 4096
_DESC_RING = 512

_KERNEL_CACHE: dict[tuple[bool, bool, bool, int], tuple[Any, Any, Any, Any]] = {}
# Non-collective or failed teardowns park exported IPC/MNNVL buffers here until process exit so a
# live peer cannot suffer CUDA UB from freeing memory while its import mapping is still open.
_RETAINED_IPC_OWNERS = _RETAINED_OWNERS


class PeerOffloadTimeoutError(TimeoutError):
    """Raised when a bounded 4-slot PeerOffload V2 device wait exceeds its timeout."""


def _env_bool(env: str, default: bool) -> bool:
    raw = os.environ.get(env)
    if raw is None or not raw.strip():
        return default
    text = raw.strip()
    if text == "1":
        return True
    if text == "0":
        return False
    raise ValueError(f"Invalid {env}={raw!r}: expected '0' or '1'")


def _env_int(env: str, default: int, lo: int = 1, hi: int | None = None) -> int:
    raw = os.environ.get(env)
    if raw is None or not raw.strip():
        return default
    text = raw.strip()
    bounds = f"[{lo}, {hi}]" if hi is not None else f">= {lo}"
    try:
        val = int(text)
    except ValueError as exc:
        raise ValueError(f"Invalid {env}={raw!r}: expected an integer in range {bounds}") from exc
    if val < lo or (hi is not None and val > hi):
        raise ValueError(f"Invalid {env}={raw!r}: expected an integer in range {bounds}")
    return val


def _device_sm(device: Optional[torch.device] = None) -> int:
    """Compute capability (major*10 + minor) of ``device`` (default current CUDA device), or -1."""
    if not torch.cuda.is_available():
        return -1
    idx = (
        device.index
        if device is not None and device.index is not None
        else torch.cuda.current_device()
    )
    major, minor = torch.cuda.get_device_capability(idx)
    return major * 10 + minor


def _sm_supported(device: Optional[torch.device] = None) -> bool:
    sm = _device_sm(device)
    return 100 <= sm < 110


def _device_num_sms(device: Optional[torch.device] = None) -> int:
    try:
        from tensorrt_llm.deep_gemm import get_num_sms

        return int(get_num_sms())
    except ImportError:
        if torch.cuda.is_available():
            idx = (
                device.index
                if device is not None and device.index is not None
                else torch.cuda.current_device()
            )
            return int(torch.cuda.get_device_properties(idx).multi_processor_count)
        return 132


def _probe_local_transport(mapping: Any) -> Optional[str]:
    """Probe this rank's local PeerBuffers transport without running cross-rank collectives."""
    try:
        transport = PeerBuffers._group_transport(mapping)
    except RuntimeError as exc:
        logger.warning(f"[PeerOffloadV2] Local peer transport probe failed: {exc}")
        return None
    return transport.value if transport is not None else None


def csa2_layout_has_peer_offload_layers(layout: Any) -> bool:
    """Whether ``layout`` has at least one ratio-2 non-candidate-source CSA2 FULL owner layer."""
    if layout is None:
        return True
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Mode

    cand = getattr(layout, "candidate_source_layer_id", None)
    for idx in getattr(layout, "index_source_layer_ids", ()):
        layer = layout.layer(idx)
        if (
            layer.mode == CSA2Mode.FULL
            and layer.candidate_source is None
            and idx != cand
            and layout.compress_ratios[layer.kv_source] == 2
        ):
            return True
    return False


def peer_offload_v2_mapping_eligible(mapping: Any) -> bool:
    """Whether ``mapping`` is a TP=2 attention-DP group eligible for PeerOffload V2."""
    return bool(
        mapping
        and getattr(mapping, "tp_size", 1) == 2
        and getattr(mapping, "enable_attention_dp", False)
        and getattr(mapping, "pp_size", 1) == 1
        and getattr(mapping, "cp_size", 1) == 1
    )


def peer_offload_v2_min_gap_us() -> int:
    if not _env_bool(PEER_OFFLOAD_V2_ENV, True):
        return 0
    return _env_int(PEER_OFFLOAD_V2_MIN_GAP_ENV, 500, 0)


def peer_offload_v2_enabled() -> bool:
    """Whether 4-slot PeerOffload V2 is permitted (auto-enabled; set env to ``0`` to disable)."""
    return peer_offload_v2_min_gap_us() > 0


def peer_offload_v2_own_first() -> bool:
    return _env_bool(PEER_OFFLOAD_V2_OWN_FIRST_ENV, True)


def peer_offload_v2_timeout_ms() -> int:
    return _env_int(PEER_OFFLOAD_V2_TIMEOUT_MS_ENV, 30_000, 1, 600_000)


def peer_offload_v2_slot_bytes() -> tuple[int, int]:
    pay = ((_env_int(PEER_OFFLOAD_V2_PAY_MB_ENV, 160) << 20) + 255) & ~255
    res = ((_env_int(PEER_OFFLOAD_V2_RES_MB_ENV, 64) << 20) + 255) & ~255
    return pay, res


def _ipc_aligned(nbytes: int) -> int:
    return (int(nbytes) + _IPC_ALIGN - 1) // _IPC_ALIGN * _IPC_ALIGN


def peer_offload_v2_sleep_incompatible(sleep_config: Any) -> bool:
    """Whether ``sleep_config`` discards or zeroes ``MODEL_EXTRA`` memory across sleep/wakeup."""
    if sleep_config is None:
        return False
    restore_modes = getattr(sleep_config, "restore_modes", None)
    if not isinstance(restore_modes, dict):
        return False
    for key, mode in restore_modes.items():
        key_name = getattr(key, "value", str(key))
        if key_name == "model_extra":
            mode_name = str(getattr(mode, "name", getattr(mode, "value", mode))).upper()
            if mode_name in ("NONE", "MEMSET"):
                return True
    return False


def peer_offload_v2_scenario_eligible(
    mapping: Any,
    *,
    sparse_attention_config: Any = None,
    max_num_tokens: int | None = None,
    layout: Any = None,
    device: Optional[torch.device] = None,
    sleep_config: Any = None,
    model_supported: bool = True,
) -> bool:
    """Whether this CSA2 context worker scenario auto-enables PeerOffload V2."""
    if (
        not model_supported
        or normalize_disagg_role(os.environ.get("TRTLLM_DISAGG_ROLE")) == "generation"
        or peer_offload_v2_sleep_incompatible(sleep_config)
        or not peer_offload_v2_enabled()
        or not peer_offload_v2_mapping_eligible(mapping)
        or not IS_CUTLASS_DSL_AVAILABLE
        or not _sm_supported(device)
    ):
        return False
    if sparse_attention_config is not None:
        if getattr(sparse_attention_config, "algorithm", None) != "csa2":
            return False
        get_offload = getattr(sparse_attention_config, "get_kv_cache_offload_config", None)
        if callable(get_offload) and get_offload() is not None:
            return False
    if max_num_tokens is not None and int(max_num_tokens) < _MIN_AUTO_MAX_NUM_TOKENS:
        return False
    if layout is not None and not csa2_layout_has_peer_offload_layers(layout):
        return False
    return True


def peer_offload_v2_reserved_bytes(
    mapping: Any,
    *,
    sparse_attention_config: Any = None,
    max_num_tokens: int | None = None,
    layout: Any = None,
    device: Optional[torch.device] = None,
    sleep_config: Any = None,
    model_supported: bool = True,
) -> int:
    """Per-rank PeerBuffers bytes (2 MiB IPC-aligned) needed if eligible, else 0.

    Speculative sizing hooks run before collective startup negotiation and must not raise
    rank-local ``ValueError`` on malformed env overrides; ``create_collective`` validates and
    propagates config errors across all TP ranks together.
    """
    try:
        if not peer_offload_v2_scenario_eligible(
            mapping,
            sparse_attention_config=sparse_attention_config,
            max_num_tokens=max_num_tokens,
            layout=layout,
            device=device,
            sleep_config=sleep_config,
            model_supported=model_supported,
        ):
            return 0
        pay, res = peer_offload_v2_slot_bytes()
    except ValueError:
        return 0
    return _ipc_aligned(4 * pay + _FOOTER_BYTES) + _ipc_aligned(4 * res + _FOOTER_BYTES)


def peer_offload_v2_safety_headroom_bytes() -> int:
    return _SAFETY_HEADROOM_BYTES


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


def _quarantine_ipc_owners(bufs_list: list[PeerBuffers]) -> None:
    """Retain exported PeerBuffers safely until process exit so destructors never free them."""
    PeerBuffers.quarantine_many(bufs_list)


def _close_peer_buffers_two_phase(
    bufs_list: list[PeerBuffers],
    mapping: Any,
    *,
    collective_safe: bool,
    local_ok: bool = True,
    local_error: Optional[BaseException] = None,
) -> None:
    """Release ``PeerBuffers`` safely honoring the CUDA IPC / MNNVL lifetime contract."""
    PeerBuffers.close_many_two_phase(
        bufs_list,
        mapping,
        collective_safe=collective_safe,
        local_ok=local_ok,
        local_error=local_error,
    )


if IS_CUTLASS_DSL_AVAILABLE:
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32, Int64, const_expr
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T, dsl_user_op
    from cutlass.utils import SmemAllocator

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
    def _fence_alias(*, loc=None, ip=None) -> None:
        _asm(None, [], "fence.proxy.alias;", "~{memory}", loc=loc, ip=ip)

    @dsl_user_op
    def _fence_async_global(*, loc=None, ip=None) -> None:
        _asm(None, [], "fence.proxy.async.global;", "~{memory}", loc=loc, ip=ip)

    @dsl_user_op
    def _dw(a: Int64, k: int, *, loc=None, ip=None) -> Int64:
        # Coherent global load (no .nc) so recycled ring descriptors are strictly ordered.
        v = [Int64(a + Int64(k * 8)).ir_value(loc=loc, ip=ip)]
        return Int64(_asm(T.i64(), v, "ld.global.b64 $0, [$1];", "=l,l,~{memory}", loc=loc, ip=ip))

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
        t = "{\n\t.reg .b16 t;\n\tld.global.u8 t, [$0];\n\tst.global.u8 [$1], t;\n\t}"
        _asm(None, v, t, "l,l,~{memory}", loc=loc, ip=ip)

    @dsl_user_op
    def _st8(a: Int64, x: Int32, *, loc=None, ip=None) -> None:
        v = [Int64(a).ir_value(loc=loc, ip=ip), Int32(x).ir_value(loc=loc, ip=ip)]
        t = "{\n\t.reg .u16 t;\n\tcvt.u16.u32 t, $1;\n\tst.global.u8 [$0], t;\n\t}"
        _asm(None, v, t, "l,r,~{memory}", loc=loc, ip=ip)

    @dsl_user_op
    def _ld_vec(s: Int64, width: int, *, loc=None, ip=None):
        # Coherent L2 global vector load with L1::no_allocate streaming hint (no .nc).
        out_c = ",".join(["=r"] * width)
        regs = ",".join(f"${i}" for i in range(width))
        v = [Int64(s).ir_value(loc=loc, ip=ip)]
        t = f"ld.global.L1::no_allocate.v{width}.b32 {{{regs}}}, [${width}];"
        struct_ty = getattr(llvm, "StructType")
        st_ty = struct_ty.get_literal([T.i32()] * width)
        w = _asm(st_ty, v, t, f"{out_c},l,~{{memory}}", loc=loc, ip=ip)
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
                    _st32(dst + off, _ld32(src + off, "ld.global.b32"), "st.global.b32")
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
        peer_fault_p: Int64,
    ) -> None:
        if _ld32(fault_p, "ld.acquire.gpu.global.b32") == Int32(0):
            if _ld32(peer_fault_p, "ld.relaxed.sys.global.b32") != Int32(0):
                _st32(fault_p, Int32(1), "st.release.gpu.global.b32")
                if h_fault != Int64(0):
                    _st32(h_fault, Int32(1), "st.release.sys.global.b32")
            elif (_ld32(flag_p, "ld.relaxed.sys.global.b32") - target) < Int32(0):
                start_ns, done = _timer(), Int32(0)
                while done == Int32(0):
                    if (_ld32(flag_p, "ld.relaxed.sys.global.b32") - target) >= Int32(0):
                        done = Int32(1)
                    elif _ld32(fault_p, "ld.relaxed.gpu.global.b32") != Int32(0):
                        done = Int32(1)
                    elif _ld32(peer_fault_p, "ld.relaxed.sys.global.b32") != Int32(0):
                        _st32(fault_p, Int32(1), "st.release.gpu.global.b32")
                        if h_fault != Int64(0):
                            _st32(h_fault, Int32(1), "st.release.sys.global.b32")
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
            l_base = _dw(chan_ptr, _CHAN_LOCAL_PTR)
            p_base = _dw(chan_ptr, _CHAN_PEER_PTR)
            s_bytes = _dw(chan_ptr, _CHAN_SLOT_BYTES)
            s_state = _dw(chan_ptr, _CHAN_SEND_STATE)
            h_fault = _dw(chan_ptr, _CHAN_HOST_FAULT)
            fault_p = s_state + Int64(8)
            ack_p = _dw(desc_ptr, _DESC_ACK_PEER_PTR)
            ack_rs = _dw(desc_ptr, _DESC_ACK_RECV_STATE)
            peer_fault_p = l_base + Int64(4) * s_bytes + Int64(_PEER_FAULT_OFF_BYTES)
            # Evaluate fault state once per CTA on thread 0 and broadcast via shared memory
            # so every warp takes a uniform branch around the CTA sync_threads() barrier.
            smem = SmemAllocator()
            s_ok = smem.allocate_tensor(Int32, cute.make_layout((1,)), byte_alignment=4)
            if tidx == Int32(0):
                ext_bad = Int32(0)
                if ack_rs != Int64(0):
                    if _ld32(ack_rs + Int64(4), "ld.acquire.gpu.global.b32") != Int32(0):
                        ext_bad = Int32(1)
                if _ld32(peer_fault_p, "ld.acquire.sys.global.b32") != Int32(0):
                    ext_bad = Int32(1)
                if ext_bad != Int32(0):
                    _st32(fault_p, Int32(1), "st.release.gpu.global.b32")
                    if h_fault != Int64(0):
                        _st32(h_fault, Int32(1), "st.release.sys.global.b32")
                    s_ok[0] = Int32(0)
                elif _ld32(fault_p, "ld.acquire.gpu.global.b32") == Int32(0):
                    s_ok[0] = Int32(1)
                else:
                    s_ok[0] = Int32(0)
            cute.arch.sync_threads()
            if s_ok[0] != Int32(0):
                epoch = _ld32(s_state, "ld.acquire.gpu.global.b32") + Int32(1)
                slot = epoch & Int32(3)
                peer_part = p_base + Int64(slot) * s_bytes + _dw(desc_ptr, _DESC_PART_OFF)
                tid, stride = Int64(bidx) * Int64(256) + Int64(tidx), Int64(ctas) * Int64(256)
                for seg in cutlass.range_constexpr(6):
                    s_src = _dw(desc_ptr, 3 * seg)
                    s_off = _dw(desc_ptr, 3 * seg + 1)
                    s_nb = _dw(desc_ptr, 3 * seg + 2)
                    _copy_bytes(s_src, peer_part + s_off, s_nb, tid, stride, self.use_v256)
                bnd_r = _dw(desc_ptr, _DESC_BND_ROWS)
                if bnd_r > Int64(0):
                    b_src = _dw(desc_ptr, _DESC_BND_SRC)
                    b_st = _dw(desc_ptr, _DESC_BND_STRIDE)
                    b_sp = _dw(desc_ptr, _DESC_BND_SPLIT)
                    k_off = Int32(_dw(desc_ptr, _DESC_BND_KEY_OFF))
                    dst_b, idx = peer_part + _dw(desc_ptr, _DESC_BND_DST_OFF), tid
                    while idx < bnd_r * Int64(5):
                        r = idx // bnd_r
                        src_a = b_src + (r * b_st + b_sp + idx - r * bnd_r) * Int64(4)
                        val = _ld32(src_a, "ld.global.b32")
                        _st32(
                            dst_b + idx * Int64(4),
                            val - k_off if r < Int64(2) else val,
                            "st.global.b32",
                        )
                        idx = idx + stride
                cute.arch.sync_threads()
                if tidx == Int32(0):
                    _fence_alias()
                    _fence_sys()
                    if (flags & Int32(FLAG_LAST_PART)) != Int32(0):
                        if _atom_add_gpu(s_state + Int64(4), Int32(1)) + Int32(1) == ctas:
                            _st32(s_state + Int64(4), Int32(0), "st.relaxed.gpu.global.b32")
                            if _ld32(fault_p, "ld.acquire.gpu.global.b32") == Int32(0) and _ld32(
                                peer_fault_p, "ld.acquire.sys.global.b32"
                            ) == Int32(0):
                                _st32(s_state, epoch, "st.release.gpu.global.b32")
                                _fence_alias()
                                _fence_sys()
                                rdy_p = p_base + Int64(4) * s_bytes + Int64(slot) * Int64(4)
                                _st32(rdy_p, epoch, "st.release.sys.global.b32")
                                if ack_p != Int64(0) and ack_rs != Int64(0):
                                    ep = _ld32(ack_rs, "ld.acquire.gpu.global.b32")
                                    dst_a = (
                                        ack_p
                                        + Int64(4) * _dw(desc_ptr, _DESC_ACK_SLOT_BYTES)
                                        + Int64(_ACK_OFF_BYTES)
                                    )
                                    _st32(dst_a, ep, "st.release.sys.global.b32")

    class PeerOffloadV2WaitKernel:
        def __init__(self, use_pdl: bool, use_async_fence: bool) -> None:
            self.use_pdl = use_pdl
            self.use_async_fence = use_async_fence

        @cute.jit
        def __call__(
            self,
            chan_ptr: Int64,
            target_ep: Int32,
            spin_ns: Int32,
            is_ack: Int32,
            stream,
        ) -> None:
            self.kernel(chan_ptr, target_ep, spin_ns, is_ack).launch(
                grid=[1, 1, 1], block=[32, 1, 1], stream=stream, use_pdl=self.use_pdl
            )

        @cute.kernel
        def kernel(
            self,
            chan_ptr: Int64,
            target_ep: Int32,
            spin_ns: Int32,
            is_ack: Int32,
        ) -> None:
            if const_expr(self.use_pdl):
                griddepcontrol_wait()
            tidx, _, _ = cute.arch.thread_idx()
            l_base = _dw(chan_ptr, _CHAN_LOCAL_PTR)
            p_base = _dw(chan_ptr, _CHAN_PEER_PTR)
            s_bytes = _dw(chan_ptr, _CHAN_SLOT_BYTES)
            h_fault = _dw(chan_ptr, _CHAN_HOST_FAULT)
            timeout_ns = _dw(chan_ptr, _CHAN_TIMEOUT_NS)
            if tidx == Int32(0):
                local_peer_fault_p = l_base + Int64(4) * s_bytes + Int64(_PEER_FAULT_OFF_BYTES)
                if is_ack != Int32(0):
                    s_state = _dw(chan_ptr, _CHAN_SEND_STATE)
                    ack_p = l_base + Int64(4) * s_bytes + Int64(_ACK_OFF_BYTES)
                    _bounded_poll(
                        ack_p,
                        target_ep - Int32(4),
                        s_state + Int64(8),
                        h_fault,
                        timeout_ns,
                        spin_ns,
                        local_peer_fault_p,
                    )
                    if _ld32(s_state + Int64(8), "ld.relaxed.gpu.global.b32") != Int32(0):
                        peer_fault_p = p_base + Int64(4) * s_bytes + Int64(_PEER_FAULT_OFF_BYTES)
                        _st32(peer_fault_p, Int32(1), "st.release.sys.global.b32")
                else:
                    r_state = _dw(chan_ptr, _CHAN_RECV_STATE)
                    fault_p = r_state + Int64(4)
                    rdy_p = l_base + Int64(4) * s_bytes + Int64(target_ep & Int32(3)) * Int64(4)
                    _bounded_poll(
                        rdy_p,
                        target_ep,
                        fault_p,
                        h_fault,
                        timeout_ns,
                        spin_ns,
                        local_peer_fault_p,
                    )
                    if _ld32(fault_p, "ld.relaxed.gpu.global.b32") == Int32(0):
                        _fence_sys()
                        _fence_alias()
                        if const_expr(self.use_async_fence):
                            _fence_async_global()
                        _st32(r_state, target_ep, "st.release.gpu.global.b32")
                    else:
                        # Notify peer sender of receive timeout without mutating the exported slot
                        # (an already-admitted producer CTA may still be writing over NVLink);
                        # downstream consumers isolate via fault-gated private copy_if_ok().
                        peer_fault_p = p_base + Int64(4) * s_bytes + Int64(_PEER_FAULT_OFF_BYTES)
                        _st32(peer_fault_p, Int32(1), "st.release.sys.global.b32")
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
                p_base = _dw(chan_ptr, _CHAN_PEER_PTR)
                s_bytes = _dw(chan_ptr, _CHAN_SLOT_BYTES)
                r_state = _dw(chan_ptr, _CHAN_RECV_STATE)
                if _ld32(r_state + Int64(4), "ld.acquire.gpu.global.b32") == Int32(0):
                    _fence_alias()
                    _fence_sys()
                    ack_p = p_base + Int64(4) * s_bytes + Int64(_ACK_OFF_BYTES)
                    _st32(
                        ack_p,
                        _ld32(r_state, "ld.acquire.gpu.global.b32"),
                        "st.release.sys.global.b32",
                    )

    class PeerOffloadV2SafeCopyKernel:
        """Device-side fault-gated copy keeping timed-out consumers isolated from exported slots."""

        def __init__(self, use_v256: bool) -> None:
            self.use_v256 = use_v256

        @cute.jit
        def __call__(
            self,
            dst_ptr: Int64,
            src_ptr: Int64,
            nbytes: Int64,
            recv_state_ptr: Int64,
            fallback_word: Int32,
            ctas: Int32,
            stream,
        ) -> None:
            self.kernel(dst_ptr, src_ptr, nbytes, recv_state_ptr, fallback_word, ctas).launch(
                grid=[ctas, 1, 1], block=[256, 1, 1], stream=stream
            )

        @cute.kernel
        def kernel(
            self,
            dst_ptr: Int64,
            src_ptr: Int64,
            nbytes: Int64,
            recv_state_ptr: Int64,
            fallback_word: Int32,
            ctas: Int32,
        ) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            tid = Int64(bidx) * Int64(256) + Int64(tidx)
            stride = Int64(ctas) * Int64(256)
            if _ld32(recv_state_ptr + Int64(4), "ld.acquire.gpu.global.b32") == Int32(0):
                _copy_bytes(src_ptr, dst_ptr, nbytes, tid, stride, self.use_v256)
            else:
                # Never read the exported slot once faulted; fill receiver-private dst safely.
                nwords = nbytes >> Int64(2)
                i = tid
                while i < nwords:
                    _st32(dst_ptr + (i << Int64(2)), fallback_word, "st.global.b32")
                    i = i + stride

    for _cls in (
        PeerOffloadV2PushKernel,
        PeerOffloadV2WaitKernel,
        PeerOffloadV2AckKernel,
        PeerOffloadV2SafeCopyKernel,
    ):
        try:
            _cls.kernel.set_name_prefix(
                _cls.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
            )
        except TypeError:
            _cls.kernel.set_name_prefix(_cls.__name__, remove_cutlass_symbol=True)


def _get_kernels(
    use_v256: bool, use_pdl: bool, use_async_fence: bool, device: torch.device
) -> tuple[Any, Any, Any, Any]:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (use_v256, use_pdl, use_async_fence, dev_idx)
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
            cute.compile(
                PeerOffloadV2WaitKernel(use_pdl, use_async_fence),
                z64,
                z32,
                z32,
                z32,
                st,
                options=opts,
            ),
            cute.compile(PeerOffloadV2AckKernel(), z64, st, options=opts),
            cute.compile(
                PeerOffloadV2SafeCopyKernel(use_v256),
                z64,
                z64,
                z64,
                z64,
                z32,
                z32,
                st,
                options=opts,
            ),
        )
    return _KERNEL_CACHE[key]


def _resolve_cuda_device(device: Optional[torch.device]) -> torch.device:
    if device is None:
        return torch.device("cuda", torch.cuda.current_device())
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


def _to_int32(epoch: int) -> int:
    """Wrap an unbounded Python epoch counter into signed 32-bit two's-complement range."""
    val = int(epoch) & 0xFFFFFFFF
    return val - 0x100000000 if val >= 0x80000000 else val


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
        host_fault: Optional[tuple[torch.Tensor, int]] = None,
    ) -> None:
        self.local_ptr, self.peer_ptr, self.rank, self.name = (
            int(local_ptr),
            int(peer_ptr),
            int(rank),
            name,
        )
        self.slot_bytes = (int(slot_bytes) + 255) & ~255
        self.device = _resolve_cuda_device(device)
        self.timeout_ms = peer_offload_v2_timeout_ms() if timeout_ms is None else max(1, timeout_ms)
        self.push_ctas, self.spin_ns, self.transport = _DEFAULT_CTAS, 16, transport
        sm = _device_sm(self.device)
        self._use_v256 = sm >= 100
        self.use_pdl = sm >= 90 and bool(get_env_enable_pdl())
        self._use_async_fence = sm >= 90
        self._keepalive, self._closed, self._faulted = keepalive, False, False
        self.host_send_ep, self.host_recv_ep, self._desc_idx = 0, 0, 0
        self._multipart_open = False
        self._last_stream: Optional[torch.cuda.Stream] = None
        self._stream_handoff_event = torch.cuda.Event()
        self._fault_stream: Optional[torch.cuda.Stream] = None
        if self.device.type == "cuda" and torch.cuda.is_available():
            try:
                if not torch.cuda.is_current_stream_capturing():
                    self._fault_stream = torch.cuda.Stream(device=self.device)
            except Exception as exc:
                logger.debug(f"[PeerOffloadV2] '{name}' dedicated fault stream init skipped: {exc}")
        # send_state: [epoch, cta_arrived, fault]; recv_state: [epoch, fault].
        self.send_state = torch.zeros(3, dtype=torch.int32, device=self.device)
        self.recv_state = torch.zeros(2, dtype=torch.int32, device=self.device)
        if host_fault is not None:
            self._host_fault, self._host_fault_ptr = host_fault
        else:
            self._host_fault, self._host_fault_ptr = _alloc_pinned_mapped((1,), torch.int32)
        self._chan_dev = torch.tensor(
            [
                self.local_ptr,
                self.peer_ptr,
                self.slot_bytes,
                self.send_state.data_ptr(),
                self._host_fault_ptr,
                self.timeout_ms * 1_000_000,
                self.recv_state.data_ptr(),
                0,
            ],
            dtype=torch.int64,
            device=self.device,
        )
        self._chan_desc_ptr = int(self._chan_dev.data_ptr())
        self._desc_host = torch.zeros(
            (_DESC_RING, _DESC_WORDS), dtype=torch.int64, pin_memory=prefer_pinned()
        )
        self._desc_dev = torch.zeros(
            (_DESC_RING, _DESC_WORDS), dtype=torch.int64, device=self.device
        )
        self._desc_host_ptr = int(self._desc_host.data_ptr())
        self._desc_dev_ptr = int(self._desc_dev.data_ptr())
        self._desc_np = self._desc_host.numpy()
        self._ring_events = (torch.cuda.Event(), torch.cuda.Event())

    @staticmethod
    def buffer_bytes(slot_bytes: int) -> int:
        return 4 * ((int(slot_bytes) + 255) & ~255) + _FOOTER_BYTES

    @classmethod
    def create(
        cls,
        mapping: Any,
        name: str,
        slot_bytes: int,
        *,
        device: Optional[torch.device] = None,
        timeout_ms: Optional[int] = None,
    ) -> Optional["PeerOffloadV2Channel"]:
        if not peer_offload_v2_mapping_eligible(mapping):
            return None
        from .communicator import Distributed

        sa = (int(slot_bytes) + 255) & ~255
        dist = Distributed.get(mapping)
        dev: Optional[torch.device] = None
        local_ok = False
        config_error: Optional[str] = None
        local_config_exc: Optional[ValueError] = None
        host_flag: Optional[torch.Tensor] = None
        host_flag_ptr = 0
        local_transport: Optional[str] = None
        tmo = 0
        try:
            dev = (
                _resolve_cuda_device(device)
                if device is not None or torch.cuda.is_available()
                else None
            )
            capturing = (
                bool(torch.cuda.is_current_stream_capturing())
                if dev is not None and dev.type == "cuda" and torch.cuda.is_available()
                else False
            )
            tmo = peer_offload_v2_timeout_ms() if timeout_ms is None else max(1, int(timeout_ms))
            if (
                dev is not None
                and IS_CUTLASS_DSL_AVAILABLE
                and _sm_supported(dev)
                and not capturing
            ):
                host_flag, host_flag_ptr = _alloc_pinned_mapped((1,), torch.int32)
                local_transport = _probe_local_transport(mapping)
                local_ok = bool(host_flag_ptr != 0 and local_transport is not None)
        except ValueError as exc:
            local_config_exc = exc
            config_error = str(exc)
        except Exception as exc:
            logger.warning(f"[PeerOffloadV2] '{name}' channel preflight failed: {exc}")
        agreed = tp_allgather_host(dist, (local_ok, config_error, sa, local_transport, tmo))
        config_errors = [x[1] for x in agreed if x[1] is not None]
        if config_errors:
            if local_config_exc is not None:
                raise local_config_exc
            raise ValueError(
                f"PeerOffload V2 channel '{name}' configuration error on peer rank: {config_errors[0]}"
            )
        if (
            not all(x[0] for x in agreed)
            or len({x[2:] for x in agreed}) != 1
            or agreed[0][3] is None
        ):
            return None
        assert dev is not None and host_flag is not None and local_transport is not None
        bufs = PeerBuffers.create(
            mapping, cls.buffer_bytes(sa), transport=PeerTransport(local_transport)
        )
        if bufs is None:
            return None
        r = int(mapping.tp_rank)
        ch: Optional[PeerOffloadV2Channel] = None
        try:
            ch = cls(
                bufs.local_ptr,
                bufs.peer_ptrs[1 - r],
                r,
                sa,
                name,
                device=dev,
                timeout_ms=tmo,
                keepalive=bufs,
                transport=bufs.transport.value,
                host_fault=(host_flag, host_flag_ptr),
            )
        except Exception as exc:
            logger.warning(f"[PeerOffloadV2] '{name}' channel init failed: {exc}")
        except BaseException:
            _quarantine_ipc_owners([bufs])
            raise
        try:
            all_init_ok = all(tp_allgather_host(dist, ch is not None))
        except BaseException:
            if ch is not None:
                ch._closed = True
                ch._keepalive = None
            _quarantine_ipc_owners([bufs])
            raise
        if not all_init_ok:
            drain_ok = True
            drain_error: Optional[BaseException] = None
            if ch is not None:
                ch._closed = True
                try:
                    ch._drain_local()
                except BaseException as exc:
                    drain_ok = False
                    drain_error = exc
                ch._keepalive = None
            _close_peer_buffers_two_phase(
                [bufs],
                mapping,
                collective_safe=True,
                local_ok=drain_ok,
                local_error=drain_error,
            )
            return None
        assert ch is not None
        logger.info_once(
            f"[PeerOffloadV2] '{name}' r={r} 4x{sa / 1048576:.1f} MiB "
            f"t={ch.timeout_ms}ms ({ch.transport})",
            key=("peer_offload_v2", "chan", name, r),
        )
        return ch

    def signal_peer_fault(self) -> None:
        """Best-effort: latch local fault and notify the peer footer on a dedicated stream."""
        self._faulted = True
        if self._host_fault is not None:
            try:
                self._host_fault[0] = 1
            except BaseException as exc:
                logger.debug(f"[PeerOffloadV2] '{self.name}' host fault latch failed: {exc}")
        try:
            if (
                self._closed
                or self.peer_ptr == 0
                or not torch.cuda.is_available()
                or not torch.cuda.is_initialized()
                or torch.cuda.is_current_stream_capturing()
            ):
                return
            from cuda.bindings import runtime as cudart

            # Use the pre-allocated fault stream so notifications bypass any blocked wait kernel
            # already queued on the execution stream.
            fault_stream = getattr(self, "_fault_stream", None)
            stream = (
                fault_stream.cuda_stream
                if fault_stream is not None
                else torch.cuda.current_stream(self.device).cuda_stream
            )
            targets = [
                ("peer_fault", self.peer_ptr + 4 * self.slot_bytes + _PEER_FAULT_OFF_BYTES),
            ]
            if self.send_state.is_cuda:
                targets.append(("send_fault", self.send_state.data_ptr() + 8))
            if self.recv_state.is_cuda:
                targets.append(("recv_fault", self.recv_state.data_ptr() + 4))
            with torch.cuda.device(self.device):
                for label, ptr in targets:
                    try:
                        err = cudart.cudaMemsetAsync(ptr, 1, 4, stream)[0]
                        if err != cudart.cudaError_t.cudaSuccess:
                            logger.debug(
                                f"[PeerOffloadV2] '{self.name}' signal_peer_fault({label}) failed: {err}"
                            )
                    except BaseException as exc:
                        logger.debug(
                            f"[PeerOffloadV2] '{self.name}' signal_peer_fault({label}) raised: {exc}"
                        )
        except BaseException as exc:
            logger.debug(f"[PeerOffloadV2] '{self.name}' signal_peer_fault failed: {exc}")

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
            if self._last_stream is not None:
                self._last_stream.synchronize()
            torch.cuda.current_stream(self.device).synchronize()
            if int(self.send_state[2].item()) != 0 or int(self.recv_state[1].item()) != 0:
                self._faulted = True
        if self.faulted:
            raise PeerOffloadTimeoutError(
                f"PeerOffload V2 '{self.name}' (rank={self.rank}) timed out after {self.timeout_ms} ms"
            )

    def _drain_local(self) -> None:
        if (
            torch.cuda.is_available()
            and torch.cuda.is_initialized()
            and not torch.cuda.is_current_stream_capturing()
        ):
            fault_stream = getattr(self, "_fault_stream", None)
            if fault_stream is not None:
                fault_stream.synchronize()
            if self._last_stream is not None:
                self._last_stream.synchronize()
            torch.cuda.current_stream(self.device).synchronize()

    def close(self, *, retain_ipc: bool = True) -> None:
        """Close local handle references; retains exported PeerBuffers if ``retain_ipc=True``."""
        if self._closed:
            return
        self._closed = True
        try:
            self._drain_local()
        finally:
            if retain_ipc and isinstance(self._keepalive, PeerBuffers):
                _quarantine_ipc_owners([self._keepalive])
            self._keepalive = None

    def _kernels(self) -> tuple[Any, Any, Any, Any]:
        return _get_kernels(self._use_v256, self.use_pdl, self._use_async_fence, self.device)

    def _sync_stream(self) -> torch.cuda.Stream:
        """Order channel operations across stream switches so epochs & ring fences stay linear."""
        stream = torch.cuda.current_stream(self.device)
        if self._last_stream is not None and self._last_stream != stream:
            self._stream_handoff_event.record(self._last_stream)
            stream.wait_event(self._stream_handoff_event)
        self._last_stream = stream
        return stream

    def _next_desc_slot(self, stream: torch.cuda.Stream) -> int:
        half = _DESC_RING // 2
        slot = self._desc_idx & (_DESC_RING - 1)
        if self._desc_idx >= _DESC_RING and (slot == 0 or slot == half):
            self._ring_events[0 if slot == 0 else 1].synchronize()
        self._desc_idx += 1
        return slot

    def _push_desc(
        self,
        stream: torch.cuda.Stream,
        slot: int,
        total_bytes: int,
        flags: int,
        wait_ack: bool,
        target_send_ep: int,
    ) -> None:
        from cuda.bindings import runtime as cudart

        st = stream.cuda_stream
        if wait_ack:
            self._kernels()[1](self._chan_desc_ptr, _to_int32(target_send_ep), self.spin_ns, 1, st)
        off_b = slot * _DESC_WORDS * 8
        desc_ptr = self._desc_dev_ptr + off_b
        err = cudart.cudaMemcpyAsync(
            desc_ptr,
            self._desc_host_ptr + off_b,
            _DESC_ACTIVE_WORDS * 8,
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
        """Fuse-pack one CSA2 offload part into the peer's active payload slot.

        ``segs`` must contain 7 ``(offset, nbytes)`` descriptors in wire order:
        ``(q_data, q_scale, weights, bounds, k_data, k_scale, k_valid)``.
        ``flags`` uses :data:`FLAG_FIRST_PART` (1), :data:`FLAG_LAST_PART` (2), or
        :data:`FLAG_SINGLE_PART` (3).
        """
        self.check_fault()
        if len(segs) != 7:
            raise ValueError(f"Expected 7 CSA2 payload segments, got {len(segs)}")
        if flags & ~FLAG_SINGLE_PART:
            raise ValueError(f"Invalid PeerOffload V2 push flags: {flags}")
        is_first = bool(flags & FLAG_FIRST_PART)
        is_last = bool(flags & FLAG_LAST_PART)
        if is_first and self._multipart_open:
            raise ValueError("Cannot start a new multi-part push before finishing the previous one")
        if not is_first and not self._multipart_open:
            raise ValueError("Non-first multi-part push requires an active FLAG_FIRST_PART push")
        if dst_off < 0 or split < 0 or rows < 0:
            raise ValueError(
                f"Negative geometry in pack_push_part: dst_off={dst_off}, split={split}, rows={rows}"
            )
        for seg_idx, (o, sl) in enumerate(segs):
            if o < 0 or sl < 0 or dst_off + o + sl > self.slot_bytes:
                raise ValueError(
                    f"Segment {seg_idx} ({dst_off}+{o}+{sl}) exceeds slot_bytes={self.slot_bytes}"
                )
        if bounds.device != self.device or bounds.dtype != torch.int32 or bounds.ndim != 2:
            raise ValueError("bounds must be a 2D int32 tensor on the channel device")
        if bounds.shape[0] != 5 or split + rows > bounds.shape[1]:
            raise ValueError(
                f"bounds shape {tuple(bounds.shape)} cannot slice split={split}, rows={rows}"
            )
        if segs[3][1] != 5 * rows * 4:
            raise ValueError(
                f"bounds segment size {segs[3][1]} does not match 5 * rows * 4 ({5 * rows * 4})"
            )
        if ((dst_off + segs[3][0]) & 3) != 0:
            raise ValueError(
                f"bounds destination offset {dst_off + segs[3][0]} must be 4-byte aligned"
            )
        seg_order = (segs[0], segs[1], segs[2], segs[4], segs[5], segs[6])
        raw_inputs = (*q_tensors, *k_tensors)
        for idx, (t, seg) in enumerate(zip(raw_inputs, seg_order)):
            if t.device != self.device:
                raise ValueError(f"Payload tensor {idx} device {t.device} != {self.device}")
            nbytes = int(t.numel()) * int(t.element_size())
            if nbytes != seg[1]:
                raise ValueError(
                    f"Payload tensor {idx} byte size {nbytes} != segment size {seg[1]}"
                )
        from ..modules.multi_stream_utils import _record_stream

        stream = self._sync_stream()
        # Record original source tensors before .contiguous() so cross-stream views stay alive
        # while queued conversions and the P2P push execute on ``stream``.
        _record_stream(raw_inputs, stream)
        _record_stream(bounds, stream)
        tensors = [t if t.is_contiguous() else t.contiguous() for t in raw_inputs]
        bnd = bounds if bounds.is_contiguous() else bounds.contiguous()
        _record_stream([t for t, orig in zip(tensors, raw_inputs) if t is not orig], stream)
        if bnd is not bounds:
            _record_stream(bnd, stream)
        target_send_ep = self.host_send_ep + 1
        wait_ack = bool(is_first and self.host_send_ep >= 4)
        self._multipart_open = not is_last
        if is_last:
            self.host_send_ep += 1
        slot = self._next_desc_slot(stream)
        d = self._desc_np[slot]
        d[:_DESC_ACTIVE_WORDS] = 0
        for idx, (t, seg) in enumerate(zip(tensors, seg_order)):
            d[3 * idx : 3 * idx + 3] = (t.data_ptr(), seg[0], seg[1])
        d[_DESC_BND_SRC : _DESC_PART_OFF + 1] = (
            bnd.data_ptr(),
            bnd.stride(0),
            split,
            rows,
            key_off,
            segs[3][0],
            dst_off,
        )
        self._push_desc(
            stream,
            slot,
            sum(s[1] for s in seg_order) + rows * 20,
            flags,
            wait_ack,
            target_send_ep,
        )

    def _wait_slot(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        dev: Optional[torch.device],
    ) -> torch.Tensor:
        self.check_fault()
        dev = _resolve_cuda_device(dev) if dev is not None else self.device
        if dev != self.device:
            raise ValueError(f"Wait device {dev} does not match channel device {self.device}")
        nbytes = int(dtype.itemsize)
        for dim in shape:
            if dim < 0:
                raise ValueError(f"Negative dimension in wait shape {shape}")
            nbytes *= int(dim)
        if nbytes > self.slot_bytes:
            raise ValueError(f"Requested wait span {nbytes} exceeds slot_bytes={self.slot_bytes}")
        stream = self._sync_stream()
        self.host_recv_ep += 1
        target_ep = self.host_recv_ep
        self._kernels()[1](
            self._chan_desc_ptr,
            _to_int32(target_ep),
            self.spin_ns,
            0,
            stream.cuda_stream,
        )
        ptr = self.local_ptr + (target_ep & 3) * self.slot_bytes
        return _cuda_view(ptr, shape, dtype, dev, keepalive=self._keepalive)

    def wait_payload(self, total_bytes: int, device: Optional[torch.device] = None) -> torch.Tensor:
        return self._wait_slot((int(total_bytes),), torch.uint8, device)

    def wait_results(
        self, total_rows: int, topk: int, device: Optional[torch.device] = None
    ) -> torch.Tensor:
        return self._wait_slot((int(total_rows), int(topk)), torch.int32, device)

    def copy_if_ok(self, dst: torch.Tensor, src: torch.Tensor, *, fallback_word: int) -> None:
        """Copy ``src`` into ``dst`` on GPU iff this channel has not faulted; else fill ``dst``.

        When faulted, never reads ``src`` so a timed-out consumer stays isolated from any late
        peer NVLink writes into the exported slot.
        """
        if dst.device != self.device or src.device != self.device:
            raise ValueError("copy_if_ok tensors must reside on the channel device")
        nbytes = int(dst.numel()) * int(dst.element_size())
        if nbytes != int(src.numel()) * int(src.element_size()) or (nbytes & 3) != 0:
            raise ValueError("copy_if_ok requires matching 4-byte-aligned tensor spans")
        if nbytes == 0:
            return
        if not dst.is_contiguous():
            raise ValueError("copy_if_ok requires a contiguous destination tensor")
        if (dst.data_ptr() & 3) != 0:
            raise ValueError("copy_if_ok requires a 4-byte-aligned destination pointer")
        if not src.is_contiguous():
            raise ValueError("copy_if_ok requires a contiguous source tensor")
        from ..modules.multi_stream_utils import _record_stream

        stream = self._sync_stream()
        _record_stream((dst, src), stream)
        ctas = min(self.push_ctas, max(1, (nbytes + 8191) // 8192))
        self._kernels()[3](
            dst.data_ptr(),
            src.data_ptr(),
            nbytes,
            self.recv_state.data_ptr(),
            int(fallback_word),
            ctas,
            stream.cuda_stream,
        )

    def push_results_and_ack(
        self, selections: torch.Tensor, ack_channel: Optional["PeerOffloadV2Channel"] = None
    ) -> None:
        self.check_fault()
        if self._multipart_open:
            raise ValueError("Cannot push results while a multi-part push is still open")
        if selections.device != self.device:
            raise ValueError(f"selections device {selections.device} != {self.device}")
        nbytes = int(selections.numel()) * int(selections.element_size())
        if nbytes > self.slot_bytes:
            raise ValueError(f"Result byte size {nbytes} exceeds slot_bytes={self.slot_bytes}")
        if ack_channel is not None and (ack_channel.device != self.device or ack_channel._closed):
            raise ValueError("ack_channel must be an open channel on the same CUDA device")
        from ..modules.multi_stream_utils import _record_stream

        stream = self._sync_stream()
        _record_stream(selections, stream)
        sel = selections if selections.is_contiguous() else selections.contiguous()
        if sel is not selections:
            _record_stream(sel, stream)
        target_send_ep = self.host_send_ep + 1
        wait_ack = self.host_send_ep >= 4
        self.host_send_ep += 1
        slot = self._next_desc_slot(stream)
        d = self._desc_np[slot]
        d[:_DESC_ACTIVE_WORDS] = 0
        d[0:3] = (sel.data_ptr(), 0, nbytes)
        if ack_channel is not None:
            d[_DESC_ACK_PEER_PTR : _DESC_ACK_RECV_STATE + 1] = (
                ack_channel.peer_ptr,
                ack_channel.slot_bytes,
                ack_channel.recv_state.data_ptr(),
            )
        self._push_desc(stream, slot, nbytes, FLAG_SINGLE_PART, wait_ack, target_send_ep)

    def ack_results(self) -> None:
        self.check_fault()
        stream = self._sync_stream()
        self._kernels()[2](self._chan_desc_ptr, stream.cuda_stream)


class PeerOffloadV2Session:
    """Executor-owned TP=2 CSA2 PeerOffload V2 session with unanimous startup & teardown."""

    def __init__(
        self,
        mapping: Any,
        pay: PeerOffloadV2Channel,
        res: PeerOffloadV2Channel,
        *,
        min_gap_us: int,
        num_sms: int,
        own_first: bool = True,
    ) -> None:
        self.mapping = mapping
        self.pay = pay
        self.res = res
        self.min_gap_us = int(min_gap_us)
        self.num_sms = int(num_sms)
        self.own_first = bool(own_first)
        self.pay_slot_bytes = pay.slot_bytes
        self.res_slot_bytes = res.slot_bytes
        self._closed = False

    @property
    def is_allocated(self) -> bool:
        """True while both channels are owned by this session (ignores sticky fault state)."""
        return not self._closed and not self.pay._closed and not self.res._closed

    @property
    def is_ready(self) -> bool:
        """True while allocated and neither channel has latched a sticky fault."""
        return self.is_allocated and not self.pay.faulted and not self.res.faulted

    def check_fault(self, *, sync: bool = False) -> None:
        """Raise :class:`PeerOffloadTimeoutError` if either channel has latched a fault."""
        if self._closed:
            return
        self.pay.check_fault(sync=sync)
        self.res.check_fault(sync=sync)

    def signal_peer_fault(self) -> None:
        """Best-effort: latch fault on both channels and notify the peer independently."""
        if self._closed:
            return
        for ch in (self.pay, self.res):
            try:
                ch.signal_peer_fault()
            except BaseException as exc:
                logger.debug(f"[PeerOffloadV2] session signal_peer_fault({ch.name}) failed: {exc}")

    @classmethod
    def create_collective(
        cls,
        mapping: Any,
        *,
        sparse_attention_config: Any = None,
        max_num_tokens: int | None = None,
        layout: Any = None,
        device: Optional[torch.device] = None,
        sleep_config: Any = None,
        model_supported: bool = True,
        preflight_error: Optional[BaseException] = None,
    ) -> Optional["PeerOffloadV2Session"]:
        """Unconditionally negotiate and build a TP=2 PeerOffload V2 session across both ranks.

        Collective over the TP=2 group: every rank enters together and votes on eligibility,
        peer transport, slot sizes, min_gap, timeout_ms, own_first, SMs, mapped fault flags,
        PeerBuffers creation, and CuTe-DSL kernel compilation. Any disagreement or ordinary
        ``Exception`` rolls back on both ranks and returns ``None``; non-``Exception`` interrupts
        follow the :class:`PeerBuffers` rule (quarantine exported buffers locally and re-raise).
        """
        if not peer_offload_v2_mapping_eligible(mapping):
            if preflight_error is not None:
                raise preflight_error
            return None
        from .communicator import Distributed

        dist = Distributed.get(mapping)
        dev: Optional[torch.device] = None
        local_ok = False
        config_error: Optional[str] = None
        local_config_exc: Optional[ValueError] = None
        local_preflight_exc: Optional[BaseException] = preflight_error
        preflight_err_str: Optional[str] = (
            f"preflight:{type(preflight_error).__name__}: {preflight_error}"
            if preflight_error is not None
            else None
        )
        min_gap = 0
        pay_b = 0
        res_b = 0
        num_sms = 0
        timeout_ms = 0
        own_first = False
        local_transport: Optional[str] = None
        pay_flag: Optional[torch.Tensor] = None
        res_flag: Optional[torch.Tensor] = None
        pay_fptr = 0
        res_fptr = 0
        if local_preflight_exc is None:
            try:
                dev = (
                    _resolve_cuda_device(device)
                    if device is not None or torch.cuda.is_available()
                    else None
                )
                capturing = (
                    bool(torch.cuda.is_current_stream_capturing())
                    if dev is not None and dev.type == "cuda" and torch.cuda.is_available()
                    else False
                )
                local_ok = (
                    dev is not None
                    and not capturing
                    and peer_offload_v2_scenario_eligible(
                        mapping,
                        sparse_attention_config=sparse_attention_config,
                        max_num_tokens=max_num_tokens,
                        layout=layout,
                        device=dev,
                        sleep_config=sleep_config,
                        model_supported=model_supported,
                    )
                )
                if local_ok:
                    min_gap = peer_offload_v2_min_gap_us()
                    pay_b, res_b = peer_offload_v2_slot_bytes()
                    num_sms = _device_num_sms(dev)
                    timeout_ms = peer_offload_v2_timeout_ms()
                    own_first = peer_offload_v2_own_first()
                    local_transport = _probe_local_transport(mapping)
                    if local_transport:
                        # Allocate the actual mapped host fault flags before voting so creation never splits.
                        pay_flag, pay_fptr = _alloc_pinned_mapped((1,), torch.int32)
                        res_flag, res_fptr = _alloc_pinned_mapped((1,), torch.int32)
            except ValueError as exc:
                local_config_exc = exc
                config_error = str(exc)
                local_ok = False
            except Exception as exc:
                logger.warning(f"[PeerOffloadV2] Preflight capability probe failed: {exc}")
                local_ok = False
        vote = (
            bool(local_ok and local_transport is not None and pay_fptr != 0 and res_fptr != 0),
            config_error if config_error is not None else preflight_err_str,
            local_transport,
            int(min_gap),
            int(pay_b),
            int(res_b),
            int(num_sms),
            int(timeout_ms),
            bool(own_first),
        )
        votes = tp_allgather_host(dist, vote)
        if local_preflight_exc is not None:
            raise local_preflight_exc
        vote_errors = [v[1] for v in votes if v[1] is not None]
        if vote_errors:
            if local_config_exc is not None:
                raise local_config_exc
            preflight_errors = [
                e[len("preflight:") :] for e in vote_errors if e.startswith("preflight:")
            ]
            if preflight_errors:
                raise RuntimeError(
                    f"PeerOffload V2 startup preflight failed on peer rank: {preflight_errors[0]}"
                )
            raise ValueError(f"PeerOffload V2 configuration error on peer rank: {vote_errors[0]}")
        if not all(v[0] for v in votes) or len({v[2:] for v in votes}) != 1:
            if any(v[0] for v in votes) and int(mapping.tp_rank) == 0:
                logger.info(
                    f"[PeerOffloadV2] Disabled by collective startup vote mismatch: {votes}"
                )
            return None
        assert dev is not None and pay_flag is not None and res_flag is not None
        assert local_transport is not None
        agreed_transport = PeerTransport(local_transport)
        pay_bufs = PeerBuffers.create(
            mapping, PeerOffloadV2Channel.buffer_bytes(pay_b), transport=agreed_transport
        )
        if pay_bufs is None:
            return None
        try:
            res_bufs = PeerBuffers.create(
                mapping, PeerOffloadV2Channel.buffer_bytes(res_b), transport=agreed_transport
            )
        except BaseException:
            _quarantine_ipc_owners([pay_bufs])
            raise
        if res_bufs is None:
            _close_peer_buffers_two_phase([pay_bufs], mapping, collective_safe=True)
            return None
        r = int(mapping.tp_rank)
        pay_ch = res_ch = None
        jit_ok = False
        try:
            pay_ch = PeerOffloadV2Channel(
                pay_bufs.local_ptr,
                pay_bufs.peer_ptrs[1 - r],
                r,
                pay_b,
                "pay",
                device=dev,
                timeout_ms=timeout_ms,
                keepalive=pay_bufs,
                transport=pay_bufs.transport.value,
                host_fault=(pay_flag, pay_fptr),
            )
            res_ch = PeerOffloadV2Channel(
                res_bufs.local_ptr,
                res_bufs.peer_ptrs[1 - r],
                r,
                res_b,
                "res",
                device=dev,
                timeout_ms=timeout_ms,
                keepalive=res_bufs,
                transport=res_bufs.transport.value,
                host_fault=(res_flag, res_fptr),
            )
            pay_ch._kernels()
            jit_ok = True
        except Exception as exc:  # noqa: BLE001 - collective rollback requires uniform vote
            logger.warning(f"[PeerOffloadV2] Startup setup/JIT failed on rank {r}: {exc}")
        except BaseException:
            for ch in (pay_ch, res_ch):
                if ch is not None:
                    ch._closed = True
                    ch._keepalive = None
            _quarantine_ipc_owners([pay_bufs, res_bufs])
            raise
        try:
            all_jit_ok = all(tp_allgather_host(dist, jit_ok))
        except BaseException:
            for ch in (pay_ch, res_ch):
                if ch is not None:
                    ch._closed = True
                    ch._keepalive = None
            _quarantine_ipc_owners([pay_bufs, res_bufs])
            raise
        if not all_jit_ok:
            drain_ok = True
            drain_err: Optional[BaseException] = None
            for ch in (pay_ch, res_ch):
                if ch is not None:
                    try:
                        ch._drain_local()
                    except BaseException as err:
                        drain_ok = False
                        if drain_err is None:
                            drain_err = err
                    ch._closed = True
                    ch._keepalive = None
            _close_peer_buffers_two_phase(
                [pay_bufs, res_bufs],
                mapping,
                collective_safe=True,
                local_ok=drain_ok,
                local_error=drain_err,
            )
            return None
        assert pay_ch is not None and res_ch is not None
        try:
            mb = (_ipc_aligned(pay_bufs.nbytes) + _ipc_aligned(res_bufs.nbytes)) / 1048576
            logger.info_once(
                f"[PeerOffloadV2] Active (rank={r}, {mb:.1f} MiB, pay={pay_b >> 20} MiB, "
                f"res={res_b >> 20} MiB, min_gap={min_gap}us, sms={num_sms}, "
                f"t={timeout_ms}ms, own_first={own_first}, {pay_ch.transport})",
                key=("peer_offload_v2", "session", r, pay_b, res_b),
            )
            return cls(
                mapping,
                pay_ch,
                res_ch,
                min_gap_us=min_gap,
                num_sms=num_sms,
                own_first=own_first,
            )
        except BaseException:
            for ch in (pay_ch, res_ch):
                ch._closed = True
                ch._keepalive = None
            _quarantine_ipc_owners([pay_bufs, res_bufs])
            raise

    def quarantine(self) -> None:
        """Retain exported buffers until process exit without syncing or running collectives."""
        if self._closed:
            return
        bufs: list[PeerBuffers] = [
            ch._keepalive for ch in (self.pay, self.res) if isinstance(ch._keepalive, PeerBuffers)
        ]
        if bufs:
            _quarantine_ipc_owners(bufs)
        self._closed = True
        for ch in (self.pay, self.res):
            ch._faulted = True
            if ch._host_fault is not None:
                try:
                    ch._host_fault[0] = 1
                except BaseException:
                    pass
            ch._closed = True
            ch._keepalive = None

    def close_collective(self, *, collective_safe: bool = True, drain: bool = True) -> None:
        """Close this session's channels using two-phase IPC teardown when collective-safe."""
        if self._closed:
            return
        if not collective_safe and not drain:
            self.quarantine()
            return
        bufs: list[PeerBuffers] = [
            ch._keepalive for ch in (self.pay, self.res) if isinstance(ch._keepalive, PeerBuffers)
        ]
        drain_ok = True
        drain_err: Optional[BaseException] = None
        for ch in (self.pay, self.res):
            try:
                ch._drain_local()
            except BaseException as err:
                drain_ok = False
                if drain_err is None:
                    drain_err = err
        try:
            _close_peer_buffers_two_phase(
                bufs,
                self.mapping,
                collective_safe=collective_safe,
                local_ok=drain_ok,
                local_error=drain_err,
            )
        finally:
            self._closed = True
            for ch in (self.pay, self.res):
                ch._closed = True
                ch._keepalive = None
