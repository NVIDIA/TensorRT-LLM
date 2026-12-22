# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The vocab-parallel `lm_head`'s logits gathered over the TP group and widened to fp32, one launch.

Why: at Qwen4-35B-A3B tp4 c1 (MTP-3, GB300) the target's logits (4 rows of a 62080-column bf16
shard a rank) went through the stock gather -- NCCL's ring all-gather (17 us), a cat into vocab
order (2 us) and the fp32 widening (2 us) -- serially after the LM-head GEMM on every decode step.
This launch does all three: each rank pushes its shard to every peer over CUDA IPC (NVLink) and
writes its own columns; then it writes each peer's columns as they land. The output is bitwise
`bf16_to_fp32(allgather(shard, dim=-1))` for every input: a gather and an exact widening (the bf16
bits shifted into the high half of the fp32) of the same bits, NaN payloads and -0.0 included.

Transport: one-shot, epoch-tagged packets, so no data value is reserved as a marker and no slot is
cleared. A packet is 64 bits: a 16-bit tag and three bf16 logits (elements `3k .. 3k + 2` of the
shard read as one flat `[rows * cols]` array). A rank stores its packets into slot `c % 2` of
every peer's buffer at its own source region; a reader polls its own buffer (volatile 64-bit
loads, single-copy atomic) until each packet carries the call's tag `c % 65535 + 1`. Zeroed
buffers hold tag 0, which no call uses. `c` is a per-rank device counter that every program reads
after its grid-dependency wait; after its pushes each program takes a ticket and the last one
advances `c` (mod `2 * 65535`, so the slot keeps alternating across the wrap). Every rank of the
group makes the same calls, so `c` takes the same values on every rank. Two slots suffice: a rank
pushes call `c + 2` into a peer's slot only after reading that peer's call `c + 1` packets, which
the peer pushed after it finished call `c`; and calls `c` and `c + 2` carry different tags.

PDL: `griddepcontrol.wait` before any read; the dependents are not released early, since the
logits' readers (the spec worker's samplers) are not this target's kernels. Every program of a
launch must be resident on every rank at once (a program polls for packets a peer's program
pushes): a launch has at most `SMs - 4` programs of 4 warps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2._native import load_family_ops
from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.archs import SERVED_ARCHS
from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber

_PDL = bool(get_env_enable_pdl())

__all__ = [
    "LogitsGather",
    "ShardedFastSample",
    "build_sharded_fast_sample",
    "self_check_sharded_fast_sample",
    "build",
    "check_shard",
    "logits_allgather",
    "packets",
    "reference",
    "self_check",
    "slot_and_tag",
]

SLOTS = 2
#: bf16 logits a 64-bit packet carries (beside its 16-bit tag).
PER_PACKET = 3
TAG_PERIOD = 65535
COUNTER_PERIOD = SLOTS * TAG_PERIOD
MAX_WORLD = 4
_BLOCK = 256
_PROGRAMS = 128
#: SMs a launch leaves free, so every program is resident while another stream holds a few.
_SPARE_SMS = 4


def packets(elems: int) -> int:
    """Packets that carry `elems` bf16 logits."""
    return -(-elems // PER_PACKET)


def slot_and_tag(counter: int) -> tuple[int, int]:
    """The slot and the packet tag of the call that reads `counter` (the kernel's arithmetic)."""
    return counter % SLOTS, counter % TAG_PERIOD + 1


_MAX_POLL_ITERS = 1 << 28


@triton.jit
def _st_release_sys_b64(ptr, val, mask):
    """Predicated 64-bit system-scope release store over CUDA IPC peer memory."""
    tl.inline_asm_elementwise(
        asm=(
            "{ .reg .pred p; setp.ne.s32 p, $3, 0; "
            "@p st.release.sys.global.b64 [$1], $2; mov.u32 $0, 0; }"
        ),
        constraints="=r,l,l,r",
        args=[ptr.to(tl.int64), val.to(tl.int64), mask.to(tl.int32)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _ld_acquire_sys_b64(ptr, mask):
    """Predicated 64-bit system-scope acquire load from the local receive slot."""
    return tl.inline_asm_elementwise(
        asm=(
            "{ .reg .pred p; setp.ne.s32 p, $2, 0; mov.s64 $0, 0; "
            "@p ld.acquire.sys.global.b64 $0, [$1]; }"
        ),
        constraints="=l,l,r",
        args=[ptr.to(tl.int64), mask.to(tl.int32)],
        dtype=tl.int64,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _trap():
    """Unconditional PTX trap (independent of Triton debug mode)."""
    tl.inline_asm_elementwise(
        "trap; mov.u32 $0, 0;",
        "=r",
        [],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _store_widened(dst, f, e, elems, src_rank, shard_cols, row_cols, mk):
    """Shard element `f` (bf16 bits `e`, zero-extended) of rank `src_rank` to its fp32 column."""
    m = mk & (f < elems)
    row = f // shard_cols
    col = f - row * shard_cols
    out = row * row_cols + src_rank * shard_cols + col
    tl.store(dst + out, (e << 16).to(tl.int32), mask=m)


@triton.jit(do_not_specialize=["elems", "rank", "slot_packets", "shard_cols"])
def _logits_allgather_kernel(
    src,
    dst,
    args,
    state,
    elems,
    rank,
    slot_packets,
    shard_cols,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
    MAX_POLL_ITERS: tl.constexpr = _MAX_POLL_ITERS,
):
    """`src`: this rank's shard as int16 (`elems` = rows * shard_cols, row-major); `dst`: the fp32
    `[rows, WORLD * shard_cols]` output as int32; `args`: int64 [8], every rank's packet buffer
    (this rank's own at `rank`); `state`: int32 [4], the call counter and the ticket."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        # With a memory clobber: no load of the GEMM's output (`src`) or of the counter is
        # hoisted above the wait.
        gdc_wait_with_memory_clobber()
    # No early `launch_dependents`: the logits' readers (the samplers) start after this grid.
    counter = tl.load(state)
    slot = counter % 2
    tag = (counter % 65535 + 1).to(tl.int64)
    n_packets = (elems + 2) // 3
    row_cols = shard_cols * WORLD
    offs = tl.arange(0, BLOCK)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int64))
    slot_base = slot * (WORLD * slot_packets)
    own_base = slot_base + rank * slot_packets
    # 1. this rank's packets into every peer's slot, and its own columns into the output
    for start in range(pid * BLOCK, n_packets, nprog * BLOCK):
        k = start + offs
        mk = k < n_packets
        f0 = 3 * k
        e0 = tl.load(src + f0, mask=mk & (f0 < elems), other=0).to(tl.int64) & 0xFFFF
        e1 = tl.load(src + f0 + 1, mask=mk & (f0 + 1 < elems), other=0).to(tl.int64) & 0xFFFF
        e2 = tl.load(src + f0 + 2, mask=mk & (f0 + 2 < elems), other=0).to(tl.int64) & 0xFFFF
        pkt = (tag << 48) | (e2 << 32) | (e1 << 16) | e0
        for q in tl.static_range(WORLD):
            if q != rank:
                peer = tl.load(args + q).to(tl.pointer_type(tl.int64))
                _st_release_sys_b64(peer + own_base + k, pkt, mk)
        _store_widened(dst, f0, e0, elems, rank, shard_cols, row_cols, mk)
        _store_widened(dst, f0 + 1, e1, elems, rank, shard_cols, row_cols, mk)
        _store_widened(dst, f0 + 2, e2, elems, rank, shard_cols, row_cols, mk)
    # Every program has read the counter (at its start): the last ticket advances it.
    ticket = tl.atomic_add(state + 1, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state, (counter + 1) % 131070)
        tl.store(state + 1, 0)
    # 2. each peer's columns, once its packets carry this call's tag; receiver clears consumed
    #    64-bit words after holding them in registers so tag wrap never matches an old tail.
    for q in tl.static_range(WORLD):
        if q != rank:
            q_base = slot_base + q * slot_packets
            for start in range(pid * BLOCK, n_packets, nprog * BLOCK):
                k = start + offs
                mk = k < n_packets
                slot_ptr = local + q_base + k
                v = _ld_acquire_sys_b64(slot_ptr, mk)
                pending = tl.sum(((((v >> 48) & 0xFFFF) != tag) & mk).to(tl.int32), axis=0)
                polls = 0
                while (pending > 0) & (polls < MAX_POLL_ITERS):
                    v = _ld_acquire_sys_b64(slot_ptr, mk)
                    pending = tl.sum(((((v >> 48) & 0xFFFF) != tag) & mk).to(tl.int32), axis=0)
                    polls += 1
                if pending != 0:
                    _trap()
                tl.store(slot_ptr, tl.zeros([BLOCK], dtype=tl.int64), mask=mk)
                f0 = 3 * k
                _store_widened(dst, f0, v & 0xFFFF, elems, q, shard_cols, row_cols, mk)
                _store_widened(dst, f0 + 1, (v >> 16) & 0xFFFF, elems, q, shard_cols, row_cols, mk)
                _store_widened(dst, f0 + 2, (v >> 32) & 0xFFFF, elems, q, shard_cols, row_cols, mk)


@dataclass(frozen=True)
class LogitsGather:
    """One rank's view of the group's packet buffers: `ipc` the `IpcMemory` (kept alive here),
    `state` the int32 [4] call counter and ticket, `args` the int64 [8] buffer addresses the
    kernel reads (this rank's own at `rank`), `programs` the launch's grid."""

    rank: int
    world: int
    shard_cols: int
    max_rows: int
    ipc: object
    state: torch.Tensor
    args: torch.Tensor
    programs: int

    @property
    def slot_packets(self) -> int:
        return packets(self.max_rows * self.shard_cols)

    @property
    def workspace_bytes(self) -> int:
        return SLOTS * self.world * self.slot_packets * 8

    def takes(self, local: torch.Tensor) -> bool:
        """Whether the launch gathers `local`; host facts every rank of the group shares."""
        return (
            local.dtype == torch.bfloat16
            and local.dim() == 2
            and 1 <= local.shape[0] <= self.max_rows
            and local.shape[1] == self.shard_cols
            and local.is_contiguous()
        )


def build(mapping, shard_cols: int, max_rows: int) -> LogitsGather:
    """Allocate this rank's packet buffers and open the peers' over `mapping`'s TP group (CUDA IPC,
    one node, `IpcMemory`). A TP collective: every rank calls it at the same point, before any
    CUDA graph capture."""
    from tensorrt_llm._ipc_utils import IpcMemory, cuda
    from tensorrt_llm._torch.distributed.communicator import Distributed

    rank, world = mapping.tp_rank, mapping.tp_size
    assert 2 <= world <= MAX_WORLD, f"the kernel addresses 2 to {MAX_WORLD} ranks, not {world}"
    assert 1 <= max_rows and shard_cols >= 1
    dev = torch.device("cuda", torch.cuda.current_device())
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    programs = max(1, min(_PROGRAMS, sms - _SPARE_SMS))
    nbytes = SLOTS * world * packets(max_rows * shard_cols) * 8
    ipc = IpcMemory(mapping, nbytes, open_ipc=True, label="lm_head logits gather slots")
    init_err, state, args = None, None, None
    try:
        assert ipc.open_ipc, "the TP group spans nodes: no CUDA IPC"
        (status,) = cuda.cuMemsetD32(ipc.local_ptr, 0, nbytes // 4)
        if status != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuMemsetD32 of the logits gather slots: {status!r}")
        state = torch.zeros(4, dtype=torch.int32, device=dev)
        peers = [int(p) for p in ipc.peer_ptrs]
        assert all(p % 8 == 0 for p in peers), peers
        args = torch.tensor(peers + [0] * (8 - world), dtype=torch.int64, device=dev)
        torch.cuda.synchronize(dev)
    except Exception as exc:  # noqa: BLE001 - coordinate failure before any rank falls back
        init_err = f"{type(exc).__name__}: {exc}"
    # Barrier + collective error agreement so every rank's buffers are ready before any push.
    init_errs = Distributed.get(mapping).tp_allgather(init_err)
    bad_init = [(r, e) for r, e in enumerate(init_errs) if e is not None]
    if bad_init:
        raise RuntimeError(f"logits_allgather init failed: {bad_init}")
    return LogitsGather(rank, world, int(shard_cols), int(max_rows), ipc, state, args, programs)


def _launch(local: torch.Tensor, lg: LogitsGather, out: torch.Tensor | None = None) -> torch.Tensor:
    rows = int(local.shape[0])
    if out is None:
        out = torch.empty(
            (rows, lg.world * lg.shard_cols), dtype=torch.float32, device=local.device
        )
    pdl = _PDL
    _logits_allgather_kernel[(lg.programs,)](
        local.view(torch.int16),
        out.view(torch.int32),
        lg.args,
        lg.state,
        rows * lg.shard_cols,
        lg.rank,
        lg.slot_packets,
        lg.shard_cols,
        WORLD=lg.world,
        BLOCK=_BLOCK,
        USE_PDL=pdl,
        num_warps=4,
        launch_pdl=pdl,
    )
    return out


def reference(shards_in_rank_order: Sequence[torch.Tensor]) -> torch.Tensor:
    """What every rank gets: the shards concatenated in vocab (rank) order, widened exactly."""
    return torch.cat(list(shards_in_rank_order), dim=-1).float()


def check_shard(rows: int, cols: int, rank: int, seed: int, device) -> torch.Tensor:
    """A bf16 shard that drives every bit class: logits over several magnitudes, +-0.0, +-inf,
    NaNs with several payloads (0x7FC0, 0x7FFF, 0xFFFF, 0xFFC1), subnormals, runs of zeros (the
    zeroed buffer's bits) and patterns that look like tags. Every rank can rebuild every rank's."""
    gen = torch.Generator(device="cpu").manual_seed(seed * 7919 + rank + 1)
    x = torch.randn(rows, cols, generator=gen) * 8.0
    x *= torch.exp2(torch.randint(-6, 4, (rows, cols), generator=gen).float())
    bits = x.to(torch.bfloat16).view(torch.int16)
    special = torch.tensor(
        [0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0x7FFF, 0xFFFF, 0xFFC1, 0x0001, 0x8001, 0x007F],
        dtype=torch.int32,
    ).to(torch.int16)
    for i, v in enumerate(special.tolist()):
        bits[:, (rank + 3 * i) :: 41 + 2 * i] = v
    bits[:, 7:40] = 0  # a run of zero packets
    bits[:, 100:106] = torch.tensor([1, 0, 0, 2, 0, 0], dtype=torch.int16)
    return bits.view(torch.bfloat16).to(device)


def self_check(lg: LogitsGather, stock, mapping, seed: int = 9157) -> dict:
    """Compare the launch with `stock` (the gather + widening it replaces) at every row count it
    serves, twice each (both slots), and with `reference` over the gathered shards at a few; a TP
    collective. Returns this rank's differing words per row count."""
    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm.logger import logger

    dist = Distributed.get(mapping)
    dev = torch.device("cuda", torch.cuda.current_device())
    gathered_rows = sorted({1, min(4, lg.max_rows), lg.max_rows})
    # Pre-allocate buffers and pre-compile/load the Triton kernel on every rank before the
    # collective vote so cold-start compilation skew or allocation failure cannot leave peers
    # spinning in the IPC poll.
    prep_failed, x_buf, out_buf = 0, None, None
    try:
        x_buf = torch.empty((lg.max_rows, lg.shard_cols), dtype=torch.bfloat16, device=dev)
        out_buf = torch.empty(
            (lg.max_rows, lg.world * lg.shard_cols), dtype=torch.float32, device=dev
        )
        pdl = _PDL
        with torch.cuda.device(dev):
            compiled = _logits_allgather_kernel.warmup(
                x_buf.view(torch.int16),
                out_buf.view(torch.int32),
                lg.args,
                lg.state,
                lg.max_rows * lg.shard_cols,
                lg.rank,
                lg.slot_packets,
                lg.shard_cols,
                WORLD=lg.world,
                BLOCK=_BLOCK,
                USE_PDL=pdl,
                num_warps=4,
                launch_pdl=pdl,
                grid=(lg.programs,),
            )
            if compiled is not None and getattr(compiled, "module", None) is None:
                init_handles = getattr(compiled, "_init_handles", None)
                if callable(init_handles):
                    init_handles()
        torch.cuda.synchronize(dev)
    except Exception as exc:  # noqa: BLE001 - coordinate warmup/allocation failure across ranks
        logger.warning(f"logits_allgather self-check prep failed on rank {lg.rank}: {exc}")
        prep_failed = 1
    if any(dist.tp_allgather(prep_failed)):
        del x_buf, out_buf
        return {"stock": [-1], "reference": [], "reference_rows": gathered_rows}

    vs_stock, vs_reference = [], []
    # Second sweep reversed so every row count exercises both rotating IPC slots.
    sweep = list(range(1, lg.max_rows + 1)) + list(range(lg.max_rows, 0, -1))
    for call_idx, rows in enumerate(sweep):
        x_cpu = check_shard(rows, lg.shard_cols, lg.rank, seed + call_idx, torch.device("cpu"))
        x = x_buf[:rows]
        x.copy_(x_cpu)
        got = _launch(x, lg, out=out_buf[:rows])
        want = stock(x)
        same = got.shape == want.shape and want.dtype == torch.float32
        diff = int((got.view(torch.int32) != want.view(torch.int32)).sum()) if same else -1
        vs_stock.append(diff)
        if rows in gathered_rows and len(vs_stock) <= lg.max_rows:
            shards = [s.to(dev) for s in dist.tp_allgather(x_cpu)]
            ref = reference(shards)
            vs_reference.append(int((got.view(torch.int32) != ref.view(torch.int32)).sum()))
    torch.cuda.synchronize(dev)
    return {"stock": vs_stock, "reference": vs_reference, "reference_rows": gathered_rows}


class LogitsAllgatherOp(OpWrapper):
    """`logits = logits_allgather(local, lg)`: this rank's vocab shard `local` (bf16
    `[rows, shard_cols]`, contiguous, `rows <= lg.max_rows`) gathered over `lg`'s TP group in rank
    order and widened to fp32: a fresh `[rows, world * shard_cols]` fp32 tensor, bitwise
    `bf16_to_fp32(allgather(local, dim=-1))`. Every rank calls it at the same point with the same
    rows."""

    ARCHS = SERVED_ARCHS
    CELLS: tuple[Cell, ...] = tuple(
        Cell(why=why, spec=dict(world=world, shard_cols=cols, rows=rows))
        for world, cols, rows, why in (
            (4, 62080, 1, "Qwen4-35B-A3B tp4: one request's draft logits (advanced sampling)"),
            (4, 62080, 4, "Qwen4-35B-A3B tp4: an MTP-3 verify of one request (c1)"),
            (4, 62080, 16, "Qwen4-35B-A3B tp4: an MTP-3 verify of four requests"),
            (2, 124160, 4, "Qwen4-35B-A3B tp2: an MTP-3 verify of one request"),
        )
    )

    note = """
    Source: one Triton kernel (compiled at the first call, during warm-up) over CUDA IPC buffers
    of the TP group of one node. Bitwise the NCCL gather + `bf16_to_fp32` on every input (a copy
    and an exact widening). Not certified: groups spanning nodes, world sizes above 4, a stream
    holding SMs that a launch's resident programs wait for.
    """

    def __call__(self, local: torch.Tensor, lg: LogitsGather) -> torch.Tensor:
        return _launch(local, lg)

    def reference(self, shards_in_rank_order: Sequence[torch.Tensor]) -> torch.Tensor:
        """Collective (the documented exception to mirroring `__call__`): every rank's `local` in
        rank order; the logits every rank gets."""
        return reference(shards_in_rank_order)

    def is_valid(self, local: torch.Tensor, lg: LogitsGather) -> None:
        assert lg.takes(local), (local.dtype, tuple(local.shape), local.is_contiguous())


logits_allgather = LogitsAllgatherOp()


def _unregister_sharded_fast_sample(device_index: int, shard_cols: int) -> None:
    from tensorrt_llm._torch.pyexecutor.sampler.ops import custom as _sampler_custom

    register_shape = getattr(_sampler_custom, "register_sharded_fast_sample_shape", None)
    if register_shape is not None:
        register_shape(device_index, shard_cols, 0)
    ops = load_family_ops(__name__)
    ops.register_sharded_fast_sample(device_index, 0, 0, 0, 0, 0, 0, 0)


@dataclass(frozen=True)
class ShardedFastSample:
    """TP4 sharded-vocab `fastSplitTopKSample` state over `IpcMemory` (8 splits/rank, epoch-tagged
    64-bit candidate packets + per-row fallback shard slots)."""

    rank: int
    world: int
    shard_cols: int
    max_rows: int
    device_index: int
    ipc: object
    workspace_bytes: int

    def unregister(self) -> None:
        _unregister_sharded_fast_sample(self.device_index, self.shard_cols)

    def takes(self, local: torch.Tensor) -> bool:
        return (
            local.dtype == torch.bfloat16
            and local.dim() == 2
            and 1 <= local.shape[0] <= self.max_rows
            and local.shape[1] == self.shard_cols
            and local.is_contiguous()
        )


def build_sharded_fast_sample(mapping, shard_cols: int, max_rows: int) -> ShardedFastSample:
    """Allocate TP4 IPC candidate/fallback slots and register the sharded fast sampler on this
    rank's CUDA device. Collective over `mapping`'s TP group."""
    from tensorrt_llm._ipc_utils import IpcMemory, cuda
    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm._torch.pyexecutor.sampler.ops import custom as _sampler_custom

    register_shape = getattr(_sampler_custom, "register_sharded_fast_sample_shape", None)
    if (
        register_shape is None
        or getattr(_sampler_custom, "register_fast_top_k_sampler", None) is None
    ):
        raise RuntimeError(
            "pyexecutor.sampler.ops.custom does not expose fast top-k sampler registration"
        )
    ops = load_family_ops(__name__)
    rank, world = mapping.tp_rank, mapping.tp_size
    assert world == 4, f"sharded fast sample addresses 4 TP ranks, got {world}"
    assert 1 <= max_rows <= 16 and shard_cols >= 16384 and shard_cols % 64 == 0
    dev_idx = torch.cuda.current_device()
    dev = torch.device("cuda", dev_idx)
    ops.fast_sample_warmup(dev_idx)
    nbytes = int(ops.sharded_fast_sample_ipc_bytes(int(max_rows), int(shard_cols)))
    ipc = IpcMemory(mapping, nbytes, open_ipc=True, label="sharded fast sample slots")
    init_err, registered = None, False
    try:
        assert ipc.open_ipc, "the TP group spans nodes: no CUDA IPC"
        (status,) = cuda.cuMemsetD32(ipc.local_ptr, 0, nbytes // 4)
        if status != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuMemsetD32 of sharded fast sample slots: {status!r}")
        peers = [int(p) for p in ipc.peer_ptrs]
        assert len(peers) == 4 and all(p != 0 and p % 16 == 0 for p in peers), peers
        ops.register_sharded_fast_sample(
            dev_idx, rank, int(shard_cols), int(max_rows), peers[0], peers[1], peers[2], peers[3]
        )
        register_shape(dev_idx, int(shard_cols), int(max_rows))
        registered = True
        torch.cuda.synchronize(dev)
    except Exception as exc:  # noqa: BLE001 - coordinate failure before any rank falls back
        init_err = f"{type(exc).__name__}: {exc}"
    init_errs = Distributed.get(mapping).tp_allgather(init_err)
    bad_init = [(r, e) for r, e in enumerate(init_errs) if e is not None]
    if bad_init:
        if registered:
            _unregister_sharded_fast_sample(dev_idx, int(shard_cols))
        raise RuntimeError(f"sharded fast sample init failed: {bad_init}")
    return ShardedFastSample(rank, world, int(shard_cols), int(max_rows), dev_idx, ipc, nbytes)


def self_check_sharded_fast_sample(
    sfs: ShardedFastSample, stock_gather, mapping, seed: int = 19157
) -> dict:
    """Collective self-check across `rows = 1..max_rows` twice (both slots), covering stochastic
    `top_k=20, top_p=0.95`, greedy (`temp=0` and `top_k=1`), mixed fallback (`top_k=100`,
    `min_p=0.05`), and NaN/special-bit shards (`check_shard`)."""
    dev = torch.device("cuda", sfs.device_index)
    ops = load_family_ops(__name__)
    op = ops.fast_sample_from_logits
    int32_max = (1 << 31) - 1
    diffs: list[int] = []
    for pass_idx in range(2):
        row_seq = range(1, sfs.max_rows + 1) if pass_idx == 0 else range(sfs.max_rows, 0, -1)
        for rows in row_seq:
            step_seed = seed + pass_idx * 97 + rows
            gen = torch.Generator(device="cpu").manual_seed(step_seed * 7919 + sfs.rank + 1)
            x = (torch.randn(rows, sfs.shard_cols, generator=gen) * 2.5).to(torch.bfloat16).to(dev)
            if rows == sfs.max_rows:
                x = check_shard(rows, sfs.shard_cols, sfs.rank, step_seed, dev)
            temps = torch.full((rows,), 0.6, dtype=torch.float32, device=dev)
            top_ks = torch.full((rows,), 20, dtype=torch.int32, device=dev)
            top_ps = torch.full((rows,), 0.95, dtype=torch.float32, device=dev)
            min_ps = torch.zeros((rows,), dtype=torch.float32, device=dev)
            if rows >= 2:
                temps[1] = 0.0
                top_ks[1] = int32_max
            if rows >= 3:
                top_ks[2] = 1
            if rows >= 4:
                top_ks[3] = 100
            if rows >= 5:
                min_ps[4] = 0.05
            seeds = torch.full((rows,), 424242 + pass_idx, dtype=torch.int64, device=dev)
            offsets = torch.arange(rows, dtype=torch.int64, device=dev) + pass_idx * 64
            got = op(x, temps, top_ks, top_ps, min_ps, seeds, offsets, 0.0)
            full = stock_gather(x)
            want = op(full, temps, top_ks, top_ps, min_ps, seeds, offsets, 0.0)
            diffs.append(int((got != want).sum().item()))
    torch.cuda.synchronize(dev)
    return {"diffs": diffs}
