# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decode-size TP collectives over CUDA IPC slabs on PCIe P2P, one kernel per call, captured in decode graphs.

Ported from the cz-inference-engine DeepSeek-V4.1 recipe (main 04989526: kernels/ipc_ar.{cu,py},
kernels/ipc_bf16.{cu,py}, kernels/ipc_proto.cuh, the IPC parts of moe_pr_fold.py). Native code:
csrc/ipcComm.h, csrc/ipcProto.cuh, csrc/ipcCommF32.cu, csrc/ipcCommBf16.cu, csrc/ipcCommOp.cpp.

Two workspaces, each one IPC slab per rank (flags + two parity regions; ~8-10 MiB per rank each at
128 rows x 4096-5120) with its own per-block epochs:
  * FP32 ("ipc_small"): out = ((x0 + x1) + x2) + x3 in FP32, identical bits on every rank. Grid 64 x 128.
    One-shot flat at rows < 4, two-shot flat at 4 <= rows < 24, two-shot staggered at rows >= 24.
  * BF16 wire: out = bf16_rn(((b0 + b1) + b2) + b3) with b_r = RNE-BF16(x_r), FP32 adds in rank order, one RNE.
    Grid (W - 1) x 16 x 128 (48 x 128 at TP4). One-shot below 8 rows, two-shot (one destination per CTA) from 8.
    Also the byte all-gather (rank order, exact), the one-owner sum (vocab / table shards: exact) and the persist
    MoE pair-reduce fold (sum_bf16_pr).

Numerics by entry:
  * ipc_combine(y, "attn")  wo_b partial (BF16, or BF16-valued FP32): bitwise bf16(ipc_combine(y.float(), "f32")).
  * ipc_combine(y, "f32")   FP32 partial: the fixed-order FP32 sum (a reordered class vs NCCL's ring).
  * ipc_combine(y, "moe")   FP32 MoE partial (routed + this rank's shared-expert slice): at 4 <= rows <= 128 each
    rank's y rounded once to BF16, FP32 rank-order sum, one RNE (czie idea 599, precision class, rel_l2 ~2.7e-3);
    below 4 rows the FP32 sum then one RNE. A BF16 partial: the BF16 wire at every row count (no extra rounding).
    `add` (BF16, replicated, e.g. the shared expert): one more FP32 add before the RNE (czie P2 form ii).
  The result is identical on every rank in every case.

Serving rule (gate-and-fallback): every entry returns None, and the caller runs its existing collective, unless
the workspaces exist (init_ipc_collectives), the shapes / dtypes / alignment fit, and the call is on the decode
forward's stream while a CUDA graph captures (note_forward() records that stream at the top of the model
forward; every side stream, the eager warmup run and eager prefill / mixed steps keep the existing path).
ipc_eager() also admits eager calls on the current stream (tests; an eager decode twin run on every rank).

Every rank must issue the same sequence of calls on a workspace (same kinds, modes and row counts, in stream
order); all TP ranks capture and replay the same graphs in the same order, which is what keeps this true.
"""

from __future__ import annotations

import contextlib
import socket
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

import torch

from tensorrt_llm.logger import logger

from ...native import native_ops

# ---- the czie run's served constants (04989526) -------------------------------------------------------------
MAX_ROWS = 128  # rows (decode batch x tokens) a workspace serves
F32_BLOCKS = 64
F32_THREADS = 128
F32_TWO_SHOT_ROWS = 4  # two-shot flat at rows >= this (one-shot below)
F32_STAG_ROWS = 24  # two-shot staggered at rows >= this
F32_TIMEOUT_S = 60.0  # a peer silent this long traps the kernel (diagnostic printf first)
BF16_CHUNKS = 16  # grid (W - 1) x chunks
BF16_THREADS = 128
BF16_TWO_SHOT_ROWS = 8  # two-shot one-destination-per-CTA at rows >= this (one-shot below)
BF16_TIMEOUT_S = 30.0
MOE_BF16_BAND = (4, 128)  # idea 599 S0: FP32 MoE partials on the BF16 wire at these row counts
PAIR_FOLD_BAND = (8, 8)  # idea 695 S0: the pair-reduce fold is served at 8 rows only
SMALL_BAND = (4, 128)  # idea 577 S0: byte all-gather / one-owner sum at these decode batches

KINDS = ("attn", "moe", "f32")
_KIND_F32 = 0
_KIND_BF16 = 1
_WORLDS = (2, 4, 8)


# ---- process-group plumbing -----------------------------------------------------------------------------------


class _Exchange:
    """Host all-gather / barrier over the TP group: TensorRT-LLM's ``Distributed`` for a Mapping (MPI or torch, the
    same path ``IpcMemory.open_ipc_memory`` uses for its handles), else a ``torch.distributed`` group (tests)."""

    def __init__(self, mapping=None, group=None):
        if mapping is not None:
            from tensorrt_llm._torch.distributed.communicator import Distributed

            self._dist = Distributed.get(mapping)
            self._group = None
            self.rank, self.size = int(mapping.tp_rank), int(mapping.tp_size)
        else:
            import torch.distributed as dist

            self._dist = None
            self._group = group
            self.rank, self.size = dist.get_rank(group), dist.get_world_size(group)

    def allgather(self, obj: Any) -> List[Any]:
        if self._dist is not None:
            return list(self._dist.tp_allgather(obj))
        import torch.distributed as dist

        out = [None] * self.size
        dist.all_gather_object(out, obj, group=self._group)
        return out

    def barrier(self) -> None:
        if self._dist is not None:
            self._dist.tp_barrier()
        else:
            import torch.distributed as dist

            dist.barrier(group=self._group)


# ---- state ----------------------------------------------------------------------------------------------------


@dataclass
class _Workspace:
    id: int
    kind: int
    own: int  # this rank's slab (cudaMalloc)
    opened: List[int]  # the peers' slabs, opened here
    nbytes: int
    region: int  # float4 (FP32) / 16-byte units (BF16) per parity region
    one_cap: int  # largest numel of a one-shot call
    two_cap: int  # largest numel of a two-shot call


@dataclass
class _State:
    rank: int
    world: int
    device: int
    hidden: int
    max_rows: int
    exchange: _Exchange
    f32: Optional[_Workspace] = None
    bf16: Optional[_Workspace] = None
    route: dict = field(default_factory=dict)
    stream: Optional[int] = None  # the capturing decode forward's stream (note_forward)
    eager: int = 0  # ipc_eager() depth
    stats: dict = field(default_factory=dict)


_STATE: Optional[_State] = None


def ipc_ready() -> bool:
    return _STATE is not None


def ipc_route() -> dict:
    """The route agreed at init (identical on every rank), or {"route": "off"}."""
    return dict(_STATE.route) if _STATE is not None else {"route": "off"}


def ipc_stats() -> dict:
    """Host counters of served calls (counted when issued: under capture, once per captured graph)."""
    return dict(_STATE.stats) if _STATE is not None else {}


# ---- init / close ---------------------------------------------------------------------------------------------


def _ceil(a: int, b: int) -> int:
    return -(-a // b)


def _f32_region(max_rows: int, hidden: int) -> int:
    region4 = 2 * _ceil(max_rows * hidden, 4)  # two-shot: W shard slots x 2 rounds
    return _ceil(region4, 64) * 64  # 1 KiB-aligned parity regions


def _bf16_region(max_rows: int, hidden: int, world: int) -> int:
    region16 = max(world, 2) * _ceil(max_rows * hidden, 8)  # one-shot: W slots of n; two-shot: 2 W shards
    return _ceil(region16, 64) * 64


def _off_reason(mapping, world: int) -> Optional[str]:
    if world <= 1:
        return "tp_size 1"
    if world not in _WORLDS:
        return f"tp_size {world} (2, 4 or 8)"
    if mapping is not None:
        if mapping.is_multi_node():
            return "multi-node TP"
        if getattr(mapping, "enable_attention_dp", False):
            return "attention DP"
    return None


def _library_has_ops() -> bool:
    """Whether the loaded target library defines the IPC ops (same answer on every rank of one install)."""
    for name in ("ipc_comm_flags_bytes", "ipc_comm_create", "ipc_all_reduce_f32", "ipc_sum_bf16",
                 "ipc_all_gather_bytes", "ipc_sum_bf16_pr"):
        try:
            getattr(native_ops, name)
        except (AttributeError, RuntimeError):
            return False
    return True


def _peer_access_ok(ex: _Exchange, mapping, device: int) -> Tuple[bool, str]:
    """Collective: every rank's answer, agreed. P2P between this rank's GPU and every peer's."""
    mine = True
    why = ""
    if mapping is not None:
        from tensorrt_llm._ipc_utils import can_access_peer

        try:
            mine = bool(can_access_peer(mapping))
        except Exception as error:  # noqa: BLE001 - any failure means no IPC route
            mine, why = False, repr(error)
        every = ex.allgather((socket.gethostname(), mine, why))
    else:
        every = ex.allgather((socket.gethostname(), device, torch.cuda.device_count()))
        hosts = {e[0] for e in every}
        devices = [e[1] for e in every]
        if len(hosts) != 1:
            mine, why = False, "ranks on several hosts"
        elif len(set(devices)) != len(devices) or max(devices) >= torch.cuda.device_count():
            mine, why = False, f"devices {devices} not distinct local GPUs"
        else:
            bad = [d for d in devices if d != device and not torch.cuda.can_device_access_peer(device, d)]
            if bad:
                mine, why = False, f"no P2P from GPU {device} to {bad}"
        every = ex.allgather((every[ex.rank][0], mine, why))
    fails = [f"rank {r}: {e[2] or 'no peer access'}" for r, e in enumerate(every) if not e[1]]
    return not fails, "; ".join(fails)


def _make_workspace(
    ex: _Exchange, kind: int, nbytes: int, region: int, grid: int, threads: int, timeout_s: float
) -> Tuple[Optional[_Workspace], str]:
    """Collective: allocate and zero this rank's slab, exchange the IPC handles, open the peers' slabs
    (cudaIpcMemLazyEnablePeerAccess), register the workspace, synchronize, barrier. All ranks agree on failure."""
    own = int(native_ops.ipc_comm_slab_alloc(nbytes))
    handle = bytes(native_ops.ipc_comm_slab_handle(own).tolist())
    handles = ex.allgather(handle)
    opened: List[int] = []
    slabs: List[int] = []
    err = ""
    try:
        for q, hq in enumerate(handles):
            if q == ex.rank:
                slabs.append(own)
            else:
                p = int(native_ops.ipc_comm_slab_open(torch.tensor(list(hq), dtype=torch.uint8)))
                opened.append(p)
                slabs.append(p)
    except RuntimeError as error:
        err = repr(error)
    every = ex.allgather(err)
    if any(every):
        for p in opened:
            native_ops.ipc_comm_slab_free(p, True)
        ex.barrier()
        native_ops.ipc_comm_slab_free(own, False)
        return None, "; ".join(f"rank {r}: {e}" for r, e in enumerate(every) if e)
    wid = int(native_ops.ipc_comm_create(kind, slabs, ex.rank, region, grid, threads, timeout_s))
    one_cap, two_cap = (int(v) for v in native_ops.ipc_comm_capacity(wid))
    torch.cuda.synchronize()
    ex.barrier()
    return _Workspace(wid, kind, own, opened, nbytes, region, one_cap, two_cap), ""


def init_ipc_collectives(
    mapping=None,
    *,
    hidden: int,
    max_rows: int = MAX_ROWS,
    group=None,
    device: Optional[int] = None,
    self_check: bool = True,
) -> dict:
    """Collective over the TP group: every rank, same arguments, same point of model construction, BEFORE the
    CUDA-graph warmup / capture and the KV-cache budget (DeepseekV41ForCausalLM.post_load_weights). Idempotent.

    mapping: the model's Mapping (TP group, handle exchange through TensorRT-LLM's Distributed); or group: a
    torch.distributed group (tests). Allocates both slabs, opens the peers', agrees the route on every rank (raises
    if ranks disagree), preloads every kernel, and (self_check) runs one eager call per path on every rank with
    known inputs. Returns the route dict ({"route": "off", "reason": ...} when the target cannot serve it).
    """
    global _STATE
    if _STATE is not None:
        return dict(_STATE.route)
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("init_ipc_collectives: call before CUDA-graph capture, never inside it")
    world = int(mapping.tp_size) if mapping is not None else None
    if world is None:
        import torch.distributed as dist

        world = dist.get_world_size(group) if dist.is_initialized() else 1
    reason = _off_reason(mapping, world)
    if reason is None and not _library_has_ops():
        reason = "the target library has no ipc_comm ops (built before csrc/ipcComm*)"
    if reason is not None:
        return {"route": "off", "reason": reason}
    hidden, max_rows = int(hidden), int(max_rows)
    if hidden <= 0 or hidden % 8 or not 0 < max_rows <= 4096:
        raise ValueError(f"init_ipc_collectives: hidden {hidden}, max_rows {max_rows}")
    dev = torch.cuda.current_device() if device is None else torch.device("cuda", int(device)).index
    with torch.cuda.device(dev):
        ex = _Exchange(mapping, group)
        ok, why = _peer_access_ok(ex, mapping, dev)
        if not ok:
            logger.warning(f"[ipc_comm] IPC collectives off: {why}")
            return {"route": "off", "reason": why}
        st = _State(rank=ex.rank, world=ex.size, device=dev, hidden=hidden, max_rows=max_rows, exchange=ex)
        f32_region = _f32_region(max_rows, hidden)
        bf16_region = _bf16_region(max_rows, hidden, ex.size)
        f32_bytes = int(native_ops.ipc_comm_flags_bytes(_KIND_F32)) + 2 * f32_region * 16
        bf16_bytes = int(native_ops.ipc_comm_flags_bytes(_KIND_BF16)) + 2 * bf16_region * 16
        st.f32, err = _make_workspace(
            ex, _KIND_F32, f32_bytes, f32_region, F32_BLOCKS, F32_THREADS, F32_TIMEOUT_S
        )
        if st.f32 is None:
            logger.warning(f"[ipc_comm] IPC collectives off: FP32 slab: {err}")
            return {"route": "off", "reason": f"FP32 slab: {err}"}
        st.bf16, err = _make_workspace(
            ex, _KIND_BF16, bf16_bytes, bf16_region, BF16_CHUNKS, BF16_THREADS, BF16_TIMEOUT_S
        )
        if st.bf16 is None:
            _close_workspaces(st)
            logger.warning(f"[ipc_comm] IPC collectives off: BF16 slab: {err}")
            return {"route": "off", "reason": f"BF16 slab: {err}"}
        native_ops.ipc_comm_preload(ex.size)
        st.route = {
            "route": "ipc",
            "world": ex.size,
            "hidden": hidden,
            "max_rows": max_rows,
            "f32": {
                "grid": [F32_BLOCKS, F32_THREADS],
                "two_shot_rows": F32_TWO_SHOT_ROWS,
                "stag_rows": F32_STAG_ROWS,
                "bytes": f32_bytes,
                "cap": [st.f32.one_cap, st.f32.two_cap],
            },
            "bf16": {
                "grid": [(ex.size - 1) * BF16_CHUNKS, BF16_THREADS],
                "two_shot_rows": BF16_TWO_SHOT_ROWS,
                "bytes": bf16_bytes,
                "cap": [st.bf16.one_cap, st.bf16.two_cap],
            },
            "moe_bf16_band": list(MOE_BF16_BAND),
            "pair_fold_band": list(PAIR_FOLD_BAND),
            "small_band": list(SMALL_BAND),
        }
        every = ex.allgather(st.route)
        if any(e != every[0] for e in every):
            _close_workspaces(st)
            raise RuntimeError(f"init_ipc_collectives: ranks disagree on the IPC route: {every}")
        if self_check:
            _self_check(st)
            st.route["self_check"] = "ok"
        _STATE = st
    if ex.rank == 0:
        logger.info(
            f"[ipc_comm] decode IPC collectives on {ex.size} ranks: FP32 slab {f32_bytes / 2**20:.2f} MiB "
            f"(grid {F32_BLOCKS} x {F32_THREADS}, two-shot from {F32_TWO_SHOT_ROWS} rows, staggered from "
            f"{F32_STAG_ROWS}), BF16 slab {bf16_bytes / 2**20:.2f} MiB (grid {(ex.size - 1) * BF16_CHUNKS} x "
            f"{BF16_THREADS}, two-shot from {BF16_TWO_SHOT_ROWS} rows), rows <= {max_rows} x {hidden}; MoE BF16 "
            f"band {MOE_BF16_BAND[0]}..{MOE_BF16_BAND[1]} (precision class); identical on every rank"
        )
    return dict(st.route)


def _close_workspaces(st: _State) -> None:
    torch.cuda.synchronize()
    st.exchange.barrier()
    for ws in (st.f32, st.bf16):
        if ws is None:
            continue
        native_ops.ipc_comm_destroy(ws.id)
        for p in ws.opened:
            native_ops.ipc_comm_slab_free(p, True)
    st.exchange.barrier()  # every peer closed its mapping of our slabs
    for ws in (st.f32, st.bf16):
        if ws is not None:
            native_ops.ipc_comm_slab_free(ws.own, False)
    st.f32 = st.bf16 = None


def close_ipc_collectives() -> None:
    """Collective (every rank): release both workspaces. Every CUDA graph that captured an IPC call must be
    destroyed first (its kernels bake in the slab and counter pointers)."""
    global _STATE
    st, _STATE = _STATE, None
    if st is not None:
        with torch.cuda.device(st.device):
            _close_workspaces(st)


# ---- serving rule ---------------------------------------------------------------------------------------------


def note_forward() -> None:
    """Call at the top of the model forward (every rank): remember the stream of a capturing (decode-graph)
    forward; any other forward clears it, so nothing is served outside the decode graphs."""
    st = _STATE
    if st is not None:
        st.stream = (
            torch.cuda.current_stream().cuda_stream if torch.cuda.is_current_stream_capturing() else None
        )


@contextlib.contextmanager
def ipc_eager():
    """Also serve eager calls on the current stream inside this block. Collective by contract: every rank must
    enter it around the same calls (tests; an eager pure-decode forward run on every rank)."""
    st = _STATE
    if st is not None:
        st.eager += 1
    try:
        yield
    finally:
        if st is not None:
            st.eager -= 1


def _stream_ok(st: _State, device_index: Optional[int]) -> bool:
    if device_index is not None and device_index != st.device:
        return False
    if torch.cuda.is_current_stream_capturing():
        return st.stream is not None and torch.cuda.current_stream().cuda_stream == st.stream
    return st.eager > 0


def _aligned(t: torch.Tensor) -> bool:
    return t.data_ptr() % 16 == 0


def _f32_mode(ws: _Workspace, rows: int, numel: int) -> int:
    if rows >= F32_STAG_ROWS:
        return 2
    if rows >= F32_TWO_SHOT_ROWS or numel > ws.one_cap:
        return 1
    return 0


def _bf16_mode(ws: _Workspace, rows: int, numel: int) -> int:
    if rows >= BF16_TWO_SHOT_ROWS or numel > ws.one_cap:
        return 1
    return 0


def _f32_fits(st: _State, x: torch.Tensor) -> bool:
    ws = st.f32
    if ws is None or x.dtype != torch.float32 or not _aligned(x):
        return False
    n = x.numel()
    cap = ws.one_cap if _f32_mode(ws, x.shape[0], n) == 0 else ws.two_cap
    return 0 < n <= cap and n % (4 * st.world) == 0


def _bf16_fits(st: _State, x: torch.Tensor) -> bool:
    ws = st.bf16
    if ws is None or x.dtype not in (torch.float32, torch.bfloat16) or not _aligned(x):
        return False
    n = x.numel()
    cap = ws.one_cap if _bf16_mode(ws, x.shape[0], n) == 0 else ws.two_cap
    return 0 < n <= cap and n % (8 * st.world) == 0


def _count(st: _State, key: str) -> None:
    st.stats[key] = st.stats.get(key, 0) + 1


def ipc_combine_ready(kind: str, rows: int) -> bool:
    """Host-only pre-check (no tensor yet): whether ipc_combine(kind) can serve a [rows, hidden] partial of this
    call site, so a caller may skip its fused GEMM + all-reduce before computing the partial. ipc_combine still
    decides on the tensor and may return None (then run the existing all-reduce)."""
    if kind not in KINDS:
        raise ValueError(f"ipc_combine kind {kind!r} (one of {KINDS})")
    st = _STATE
    if st is None or not 0 < int(rows) <= st.max_rows:
        return False
    if (kind == "f32" and st.f32 is None) or (kind != "f32" and st.bf16 is None):
        return False
    return _stream_ok(st, torch.cuda.current_device())


def ipc_combine(
    x: torch.Tensor,
    kind: str,
    *,
    add: Optional[torch.Tensor] = None,
    pdl: bool = False,
    trigger_early: bool = False,
) -> Optional[torch.Tensor]:
    """The TP sum of this rank's partial x [rows, ...] (2-D contiguous, rows <= max_rows) over the IPC slabs, or
    None when the route does not apply (then the caller runs its existing all-reduce). kind:
      "attn"  BF16 / BF16-valued FP32 x -> BF16 bf16_rn(FP32 rank-order sum)          (the wo_b combine)
      "moe"   FP32 x -> BF16: BF16 wire at MOE_BF16_BAND rows (precision class), else the FP32 sum + one RNE;
              BF16 x -> BF16: the BF16 wire at any rows. add (BF16, x's shape): + FP32(add) before the RNE.
      "f32"   FP32 x -> FP32 rank-order sum (ipc_small)
    pdl: launch with the programmatic-serialization attribute (the kernel waits for its predecessor at entry);
    trigger_early: release PDL dependents right after that wait (the AllReduceParams trigger_completion_at_end=False
    analogue). x is not modified."""
    if kind not in KINDS:
        raise ValueError(f"ipc_combine kind {kind!r} (one of {KINDS})")
    st = _STATE
    if st is None or not x.is_cuda or x.dim() != 2 or not x.is_contiguous():
        return None
    rows = x.shape[0]
    if not 0 < rows <= st.max_rows or not _stream_ok(st, x.device.index):
        return None
    if kind != "moe" and add is not None:
        raise ValueError(f"ipc_combine: add is a 'moe' option, not {kind!r}")
    if add is not None and (
        add.dtype != torch.bfloat16
        or add.shape != x.shape
        or not add.is_contiguous()
        or add.device != x.device
        or not _aligned(add)
    ):
        return None
    if kind == "f32":
        if not _f32_fits(st, x):
            return None
        _count(st, "f32")
        return _all_reduce_f32(st, x, None, pdl, trigger_early)
    if kind == "attn" or x.dtype == torch.bfloat16:
        if not _bf16_fits(st, x):
            return None
        _count(st, kind if kind == "attn" else "moe_bf16_in")
        return _sum_bf16(st, x, add, None, pdl, trigger_early)
    if x.dtype != torch.float32:
        return None
    lo, hi = MOE_BF16_BAND
    if lo <= rows <= hi and _bf16_fits(st, x):
        _count(st, "moe_bf16_wire")
        return _sum_bf16(st, x, add, None, pdl, trigger_early)
    if _f32_fits(st, x):
        _count(st, "moe_f32")
        y = _all_reduce_f32(st, x, None, pdl, trigger_early)
        if add is not None:
            y += add.float()  # FP32 add.rn of the addend, then the one RNE below
        return y.to(torch.bfloat16)
    return None


def ipc_all_gather_rows(
    x: torch.Tensor, batch: Optional[int] = None, *, pdl: bool = False, trigger_early: bool = False
) -> Optional[torch.Tensor]:
    """allgather(x, dim=0) in rank order ([W * rows, ...]; a byte copy, bitwise any all-gather) on the BF16 slab,
    or None. batch: the decode batch the SMALL_BAND is checked on (default rows)."""
    st = _STATE
    if st is None or st.bf16 is None or not x.is_cuda or x.dim() < 1 or not x.is_contiguous():
        return None
    b = x.shape[0] if batch is None else int(batch)
    if not SMALL_BAND[0] <= b <= SMALL_BAND[1] or not _stream_ok(st, x.device.index):
        return None
    nb = x.numel() * x.element_size()
    if nb <= 0 or nb % 16 or not _aligned(x) or (nb // 16) * st.world > st.bf16.region:
        return None
    _count(st, "all_gather")
    out = torch.empty((st.world * x.shape[0], *x.shape[1:]), dtype=x.dtype, device=x.device)
    native_ops.ipc_all_gather_bytes(st.bf16.id, x, out, pdl, trigger_early)
    return out


def ipc_one_owner_sum(
    x: torch.Tensor, batch: Optional[int] = None, *, pdl: bool = False, trigger_early: bool = False
) -> Optional[torch.Tensor]:
    """all_reduce(x) for a BF16 x with at most one nonzero owner per element (vocab- / table-row shards): the FP32
    rank-order sum of the BF16 inputs with one RNE is x_owner exactly (+0 for -0, as NCCL's sum), or None."""
    st = _STATE
    if st is None or x.dtype != torch.bfloat16 or not x.is_cuda or x.dim() != 2 or not x.is_contiguous():
        return None
    b = x.shape[0] if batch is None else int(batch)
    if not SMALL_BAND[0] <= b <= SMALL_BAND[1] or not 0 < x.shape[0] <= st.max_rows:
        return None
    if not _stream_ok(st, x.device.index) or not _bf16_fits(st, x):
        return None
    _count(st, "one_owner")
    return _sum_bf16(st, x, None, None, pdl, trigger_early)


def ipc_moe_pair_combine(
    c: torch.Tensor,
    pos: torch.Tensor,
    ktop: int,
    rows: int,
    pre: Optional[torch.Tensor] = None,
    *,
    pdl: bool = False,
    trigger_early: bool = False,
) -> Optional[torch.Tensor]:
    """The persist MoE pair reduce folded into the BF16-wire combine's copy-in (czie idea 695), or None:
    bf16_rn(FP32 rank-order sum of RNE-BF16(y_r)), y_r[t] = (sum over token t's pair rows c[pos[t * ktop + k]] in
    increasing position, absent (< 0) slots skipped, from +0.0) [+ pre_r[t]]; bitwise ipc_combine(y_r, "moe") of
    that y_r. c [P, D] FP32 / BF16, pos int32 [rows * ktop], pre FP32 [rows, D] (P1: the shared-expert slice).
    Served at PAIR_FOLD_BAND rows only. Needs the persist MoE port's (c, pos) layout."""
    st = _STATE
    rows = int(rows)
    if st is None or st.bf16 is None or not PAIR_FOLD_BAND[0] <= rows <= PAIR_FOLD_BAND[1]:
        return None
    if not 1 <= int(ktop) <= 8 or c.dim() != 2 or not c.is_cuda or c.dtype not in (torch.float32, torch.bfloat16):
        return None
    if pos.dtype != torch.int32 or pos.numel() != rows * int(ktop) or not pos.is_contiguous():
        return None
    if pre is not None and (
        pre.dtype != torch.float32
        or tuple(pre.shape) != (rows, c.shape[1])
        or not pre.is_contiguous()
        or not _aligned(pre)
    ):
        return None
    if not c.is_contiguous() or not _aligned(c) or not _stream_ok(st, c.device.index):
        return None
    out = torch.empty((rows, c.shape[1]), dtype=torch.bfloat16, device=c.device)
    if not _bf16_fits(st, out) or c.shape[1] % 8:
        return None
    _count(st, "pair_fold")
    mode = _bf16_mode(st.bf16, rows, out.numel())
    native_ops.ipc_sum_bf16_pr(st.bf16.id, c, pos, int(ktop), pre, out, mode, pdl, trigger_early)
    return out


# ---- kernels without the serving rule (init self-check, tests) -------------------------------------------------


def _all_reduce_f32(st, x, mode, pdl=False, trigger_early=False, out=None):
    out = torch.empty_like(x) if out is None else out
    m = _f32_mode(st.f32, x.shape[0], x.numel()) if mode is None else int(mode)
    native_ops.ipc_all_reduce_f32(st.f32.id, x, out, m, pdl, trigger_early)
    return out


def _sum_bf16(st, x, add, mode, pdl=False, trigger_early=False):
    out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    m = _bf16_mode(st.bf16, x.shape[0], x.numel()) if mode is None else int(mode)
    native_ops.ipc_sum_bf16(st.bf16.id, x, add, out, m, pdl, trigger_early)
    return out


def _require() -> _State:
    if _STATE is None:
        raise RuntimeError("IPC collectives are not initialized (init_ipc_collectives)")
    return _STATE


def all_reduce_f32_raw(x: torch.Tensor, mode: Optional[int] = None, *, inplace: bool = False) -> torch.Tensor:
    """FP32 rank-order sum (no serving rule; collective: every rank, same shape and mode)."""
    st = _require()
    return _all_reduce_f32(st, x, mode, out=x if inplace else None)


def sum_bf16_raw(
    x: torch.Tensor, mode: Optional[int] = None, add: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """BF16-wire sum (no serving rule; collective)."""
    return _sum_bf16(_require(), x, add, mode)


def all_gather_bytes_raw(x: torch.Tensor) -> torch.Tensor:
    """Byte all-gather in rank order (no serving rule; collective)."""
    st = _require()
    out = torch.empty((st.world * x.shape[0], *x.shape[1:]), dtype=x.dtype, device=x.device)
    native_ops.ipc_all_gather_bytes(st.bf16.id, x, out, False, False)
    return out


def sum_bf16_pr_raw(
    c: torch.Tensor,
    pos: torch.Tensor,
    ktop: int,
    rows: int,
    pre: Optional[torch.Tensor] = None,
    mode: Optional[int] = None,
) -> torch.Tensor:
    """Pair-reduce fold (no serving rule, no band; collective)."""
    st = _require()
    out = torch.empty((int(rows), c.shape[1]), dtype=torch.bfloat16, device=c.device)
    m = _bf16_mode(st.bf16, int(rows), out.numel()) if mode is None else int(mode)
    native_ops.ipc_sum_bf16_pr(st.bf16.id, c, pos, int(ktop), pre, out, m, False, False)
    return out


def seed_epoch(value: int) -> None:
    """Test hook (collective, nothing in flight): restart both workspaces' epochs and this rank's flags at value
    (e.g. just below 2^32, to run calls across the wraparound)."""
    st = _require()
    torch.cuda.synchronize()
    st.exchange.barrier()
    for ws in (st.f32, st.bf16):
        native_ops.ipc_comm_seed_epoch(ws.id, int(value) & 0xFFFFFFFF)
    st.exchange.barrier()


def _self_check(st: _State) -> None:
    """Collective (every rank, same calls): one eager call per path with exactly representable inputs; raises on
    every rank if any rank got a wrong answer. Advances every block's epoch identically on every rank."""
    dev = torch.device("cuda", st.device)
    w, r, h = st.world, st.rank, st.hidden
    wrong: List[str] = []
    rank_sum = 0.5 * w * (w + 1) / 2  # sum over ranks of 0.5 * (rank + 1)

    def pattern(rows: int) -> torch.Tensor:
        return (torch.arange(rows * h, device=dev) % 7).float().view(rows, h)

    def check(name: str, got: torch.Tensor, want: torch.Tensor) -> None:
        if not torch.equal(got, want):
            wrong.append(name)

    for rows in sorted({1, F32_TWO_SHOT_ROWS, F32_STAG_ROWS}):
        if rows > st.max_rows:
            continue
        base = pattern(rows)
        x = (base + (r + 1)) * 0.5
        want = base * (0.5 * w) + rank_sum
        if _f32_fits(st, x):
            check(f"f32 rows {rows}", _all_reduce_f32(st, x, None), want)
    for rows in sorted({1, BF16_TWO_SHOT_ROWS}):
        if rows > st.max_rows:
            continue
        base = pattern(rows)
        want = (base * (0.5 * w) + rank_sum).to(torch.bfloat16)
        for dt in (torch.float32, torch.bfloat16):
            x = ((base + (r + 1)) * 0.5).to(dt)
            if _bf16_fits(st, x):
                check(f"bf16 {dt} rows {rows}", _sum_bf16(st, x, None, None), want)
                add = torch.ones_like(x, dtype=torch.bfloat16)
                check(f"bf16+add {dt} rows {rows}", _sum_bf16(st, x, add, None), (want.float() + 1).to(torch.bfloat16))
    g = torch.full((4, 4), r, dtype=torch.int32, device=dev)
    want_g = torch.arange(w, dtype=torch.int32, device=dev).repeat_interleave(4)[:, None].expand(-1, 4)
    gathered = torch.empty((w * 4, 4), dtype=torch.int32, device=dev)
    native_ops.ipc_all_gather_bytes(st.bf16.id, g, gathered, False, False)
    check("all_gather", gathered, want_g)
    torch.cuda.synchronize(dev)
    every = st.exchange.allgather(wrong)
    if any(every):
        _close_workspaces(st)
        raise RuntimeError(f"IPC collectives self-check failed: {every}")
