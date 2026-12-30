# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify and draft temperature-only DEP16 blocks of one tray (four attention-DP ranks) on vocabulary quarters.

The tray-split LM head leaves each member the FP32 logits of all four members' rows over its quarter of
the vocabulary. Instead of scattering columns to the row owners, every member runs the TP8 sharded
chain's kernels (``sharded_verify``, ``sharded_markov_kernel``) over all tray requests, with four ranks of
two native splits each, and exchanges 8-byte packets. Per-request state comes from its owner through the
same packets (``share``). Proposal probabilities live in a member-major store: member ``m`` keeps quarter
``m`` of every member's slots. Each owner flags its slots whose latest proposals are in the store
(``in_store``). A request whose proposals are elsewhere (its owner's slot row, e.g. a request that just
joined) is verified against point masses at its drafted tokens, which keeps the target distribution. Each
owner also sends the tokens that its requests' bad words ban on every row (at most ``BANS``); each member
bans those in its quarter.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.models.ergo.comm_timeout import CommTimeout
from tensorrt_llm._torch.pyexecutor.sampler.ops.vanilla import GREEDY_TEMPERATURE_THRESHOLD
from tensorrt_llm._torch.speculative import logit_edits
from tensorrt_llm.logger import logger

from . import sharded_verify as K
from .filtered_markov import _COMPILE_ERRORS, _gather_anchor
from .linear_block_emission import start_program
from .linear_block_verify import VERIFICATION_FP_OPTIONS, zero_padding_rows_inplace
from .sharded_markov_kernel import DEPTH, DRAW_CTAS, ROW_PACKETS, WIDTH

if TYPE_CHECKING:
    from tensorrt_llm.mapping import Mapping

RANKS = 4
VOCAB = K.VOCAB
NCOL = VOCAB // RANKS
# Native splits of the multi-CTA sampler in one member's quarter.
SPR = 2
# Four draw CTAs per SM (at most 32 registers a thread, what the draw takes) keep all of a large batch's rows resident.
DRAW_CTAS_PER_SM = 4
TILES = NCOL // 1024
# Packets of one request's one-round emission: two words per tile of every member.
EMIT = 2 * RANKS * TILES
_COMPILED: dict[tuple, Callable] = {}
# Packet stride of one request in the state exchange (17 words: tray slot, eight draft tokens, proposal
# length, target and draft temperature, shift, seed and acceptance offset as two words each).
SHARE_STRIDE = 32
# Bad words a tray request may carry (the vote's budget): tokens banned per row, -1 for none.
BANS = 8
_TAIL = logit_edits._TAIL_LEN
_TIMEOUT = CommTimeout("ErgoTrayVerify", 20)


def _share_cap(cap: int) -> int:
    """Requests per member in the state exchange, a power of two."""
    return triton.next_power_of_2(max(cap // RANKS, 1))


def _regions(cap: int) -> tuple[dict[str, int], int]:
    """Packet offset of each exchange region (two halves each) and the total, for ``cap`` tray requests."""
    sizes = {
        "markov": DEPTH * cap * ROW_PACKETS,
        "stats": cap * 9 * RANKS * 8 * SPR,
        "masses": cap * K.MASS_PACKETS,
        "emission": cap * EMIT,
        "share": RANKS * _share_cap(cap) * SHARE_STRIDE,
        "bans": RANKS * _share_cap(cap) * 9 * BANS,
    }
    offsets, total = {}, 0
    for name, size in sizes.items():
        offsets[name] = total
        total += 2 * size
    return offsets, total


def packet_bytes(max_rows: int) -> int:
    """Receive-buffer bytes of a member that serves up to ``max_rows`` requests itself."""
    return 8 * _regions(RANKS * max_rows)[1]


@triton.jit
def _share_open(ctl, CAP: tl.constexpr, RANKS: tl.constexpr):
    """The state exchange's own epoch (``ctl[1]``, one program per exchange) and its half's offset."""
    epoch = K._next_epoch(tl.load(ctl + 1, volatile=True))
    return epoch, (epoch & 1).to(tl.int64) * (RANKS * CAP * 32)


@triton.jit
def _word(got, w, k):
    """Column ``k`` of a [rows, 32] word tile."""
    return tl.sum(tl.where(w == k, got, 0), axis=1)


@triton.jit
def _wide(got, w, k):
    """The int64 of words ``k`` (low) and ``k + 1`` (high)."""
    low = _word(got, w, k).to(tl.uint32, bitcast=True).to(tl.int64)
    return (_word(got, w, k + 1).to(tl.int64) << 32) | low


@triton.jit(do_not_specialize=["region", "member", "timeout", "batch", "capacity"])
def _share_state(
    slots,
    tokens,
    token_stride,
    lengths,
    temperatures,
    draft_temperatures,
    shift,
    seeds,
    offsets,
    in_store,
    out_slots,
    out_tokens,
    out_lengths,
    out_temperatures,
    out_draft_temperatures,
    out_shift,
    out_seeds,
    out_offsets,
    peers,
    ctl,
    region,
    member,
    timeout,
    batch,
    capacity,
    CAP: tl.constexpr,
    RANKS: tl.constexpr,
    PDL: tl.constexpr,
):
    """One program: send this member's ``batch`` requests' state to every member, then unpack every
    member's (member-major) once all packets of the exchange carry its epoch.

    Tray slots are ``member * capacity + slot``; padding maps to the last tray slot. A proposal length is
    zeroed unless ``in_store`` flags its slot: the member-major store holds the request's latest drafts.
    """
    start_program(PDL)
    epoch, half = _share_open(ctl, CAP, RANKS)
    i = tl.arange(0, CAP)[:, None]
    w = tl.arange(0, 32)[None, :]
    live = i < batch
    slot = tl.load(slots + i, mask=live, other=0).to(tl.int64)
    real = live & (slot >= 0) & (slot < capacity - 1)
    tray_slot = tl.where(real, member * capacity + slot, RANKS * capacity - 1).to(tl.int32)
    drafted = (w >= 1) & (w <= 8)
    token = tl.load(tokens + i * token_stride + (w - 1), mask=live & drafted, other=0).to(tl.int32)
    stored = tl.load(in_store + tl.where(real, slot, 0), mask=real, other=0)
    length = tl.load(lengths + i, mask=live, other=0).to(tl.int32) * (stored != 0).to(tl.int32)
    temperature = tl.load(temperatures + i * 9, mask=live, other=0.0).to(tl.int32, bitcast=True)
    draft_temperature = tl.load(draft_temperatures + i, mask=live, other=0.0)
    flag = tl.load(shift + tl.where(real, slot, 0), mask=real, other=0).to(tl.int32)
    seed = tl.load(seeds + i, mask=live, other=0)
    offset = tl.load(offsets + i, mask=live, other=0)
    words = tl.where(w == 0, tray_slot, token)
    words = tl.where(w == 9, length, words)
    words = tl.where(w == 10, temperature, words)
    words = tl.where(w == 11, draft_temperature.to(tl.int32, bitcast=True), words)
    words = tl.where(w == 12, flag, words)
    words = tl.where(w == 13, seed.to(tl.int32), words)
    words = tl.where(w == 14, (seed >> 32).to(tl.int32), words)
    words = tl.where(w == 15, offset.to(tl.int32), words)
    words = tl.where(w == 16, (offset >> 32).to(tl.int32), words)
    base = region + half
    K._push(peers, base + (member * CAP + i) * 32 + w, words, epoch, live & (w < 17), RANKS)

    rows = tl.arange(0, RANKS * CAP)[:, None]
    request = (rows // CAP) * batch + rows % CAP
    arrived = rows % CAP < batch
    got = K._poll(K._peer(peers, member), base + rows * 32 + w, epoch, arrived & (w < 17), timeout)
    q = tl.reshape(request, (RANKS * CAP,))
    ok = tl.reshape(arrived, (RANKS * CAP,))
    tl.store(out_slots + q, _word(got, w, 0).to(tl.int64), mask=ok)
    tl.store(out_tokens + request * 8 + (w - 1), got, mask=arrived & drafted)
    tl.store(out_lengths + q, _word(got, w, 9), mask=ok)
    target = _word(got, w, 10).to(tl.float32, bitcast=True)
    r = tl.arange(0, 16)[None, :]
    tl.store(
        out_temperatures + request * 9 + r,
        tl.broadcast_to(target[:, None], (RANKS * CAP, 16)),
        mask=arrived & (r < 9),
    )
    tl.store(out_draft_temperatures + q, _word(got, w, 11).to(tl.float32, bitcast=True), mask=ok)
    tl.store(out_shift + q, _word(got, w, 12).to(tl.uint8), mask=ok)
    tl.store(out_seeds + q, _wide(got, w, 13), mask=ok)
    tl.store(out_offsets + q, _wide(got, w, 15), mask=ok)
    tl.store(ctl + 1, epoch)
    # The bans epoch _push_bans just sent under (ctl[2]).
    tl.store(ctl + 2, K._next_epoch(tl.load(ctl + 2)))


@triton.jit(do_not_specialize=["region", "member", "timeout", "batch"])
def _share_tokens(
    tokens,
    out,
    peers,
    ctl,
    region,
    member,
    timeout,
    batch,
    CAP: tl.constexpr,
    RANKS: tl.constexpr,
    PDL: tl.constexpr,
):
    """One program: every member's ``batch`` token ids (int32 range), member-major, as int64."""
    start_program(PDL)
    epoch, half = _share_open(ctl, CAP, RANKS)
    i = tl.arange(0, CAP)
    live = i < batch
    token = tl.load(tokens + i, mask=live, other=0).to(tl.int32)
    base = region + half
    K._push(peers, base + (member * CAP + i) * 32, token, epoch, live, RANKS)
    rows = tl.arange(0, RANKS * CAP)
    arrived = rows % CAP < batch
    got = K._poll(K._peer(peers, member), base + rows * 32, epoch, arrived, timeout)
    tl.store(out + (rows // CAP) * batch + rows % CAP, got.to(tl.int64), mask=arrived)
    tl.store(ctl + 1, epoch)


@triton.jit
def _bans_offset(
    epoch, owner, request, position, CAP: tl.constexpr, RANKS: tl.constexpr, BANS: tl.constexpr
):
    """Packet offset, within the bans region, of ``owner``'s ``request`` at ``position``; the bans ``epoch``
    picks the half."""
    half = (epoch & 1).to(tl.int64) * (RANKS * CAP * 9 * BANS)
    return half + ((owner * CAP + request) * 9 + position) * BANS


@triton.jit(do_not_specialize=["token_stride", "region", "member", "slot_count", "rules_per_slot"])
def _push_bans(
    slots,
    tokens,
    token_stride,
    ban_tokens,
    ban_valid,
    prefixes,
    tails,
    peers,
    ctl,
    region,
    member,
    slot_count,
    rules_per_slot,
    CAP: tl.constexpr,
    RANKS: tl.constexpr,
    BANS: tl.constexpr,
    TAIL: tl.constexpr,
    HISTORY: tl.constexpr,
    PDL: tl.constexpr,
):
    """One program per row of this member's requests: the tokens the slot's first ``BANS`` bad-word rules ban
    there (``logit_edits.apply_bad_words``'s matching on the tail and the drafts before the row; -1 for none),
    sent to every member under the bans epoch the state exchange after this launch advances to."""
    start_program(PDL)
    row = tl.program_id(0)
    request = row // 9
    position = row % 9
    epoch = K._next_epoch(tl.load(ctl + 2, volatile=True))
    offset = _bans_offset(epoch, member, request, position, CAP, RANKS, BANS)
    slot = tl.load(slots + request).to(tl.int64)
    valid = (slot >= 0) & (slot < slot_count)
    slot = tl.where(valid, slot, 0)
    rules = tl.arange(0, BANS)
    live = valid & (tl.load(ban_valid + slot * rules_per_slot + rules) != 0)
    banned = tl.load(ban_tokens + slot * rules_per_slot + rules).to(tl.int32)
    pos = tl.arange(0, HISTORY)
    idx = pos + position
    old = tl.load(tails + slot * TAIL + idx, mask=idx < TAIL, other=0)
    new = tl.load(
        tokens + request * token_stride + (idx - TAIL), (idx >= TAIL) & (pos < TAIL), other=0
    )
    history = tl.where(idx < TAIL, old, new.to(tl.int32))
    rule = tl.load(
        prefixes + (slot * rules_per_slot + rules[:, None]) * TAIL + pos[None, :],
        pos[None, :] < TAIL,
        K._ANY_TOKEN,
    )
    matches = (rule == K._ANY_TOKEN) | (rule == history[None, :])
    hit = live & (tl.min(matches.to(tl.int32), 1) != 0)
    K._push(peers, region + offset + rules, tl.where(hit, banned, -1), epoch, rules < BANS, RANKS)


@triton.jit(do_not_specialize=["slot_count", "region", "member", "timeout", "batch"])
def _open_rows(
    logits,
    slots,
    shift,
    peaks,
    peers,
    ctl,
    slot_count,
    region,
    member,
    timeout,
    batch,
    NCOL: tl.constexpr,
    NTILES: tl.constexpr,
    CHUNK: tl.constexpr,
    CAP: tl.constexpr,
    RANKS: tl.constexpr,
    BANS: tl.constexpr,
    PDL: tl.constexpr,
):
    """``sharded_verify._shard_edit_rows`` for rows whose only edits are bans, one program per row: opens the
    step's epoch, sets the row's banned tokens in this member's quarter to ``-inf`` (never over NaN, as the
    editor) and stores each tile's peak of a shifted row (``-inf`` otherwise)."""
    start_program(PDL)
    row = tl.program_id(0)
    if row == 0:
        tl.store(ctl, K._next_epoch(tl.load(ctl)))
    request = row // 9
    k = tl.arange(0, BANS)
    # This step's bans epoch (advanced by its state exchange).
    epoch = tl.load(ctl + 2, volatile=True)
    offset = _bans_offset(epoch, request // batch, request % batch, row % 9, CAP, RANKS, BANS)
    banned = K._poll(K._peer(peers, member), region + offset + k, epoch, k < BANS, timeout)
    column = banned - member * NCOL
    local = (column >= 0) & (column < NCOL)
    if tl.max(local.to(tl.int32), 0) != 0:
        x = tl.load(logits + row * NCOL + column, mask=local, other=0.0)
        tl.store(logits + row * NCOL + column, -float("inf"), mask=local & (x == x))
        tl.debug_barrier()
    slot = tl.load(slots + row // 9)
    slot = tl.where(slot < 0, slot + slot_count, slot)
    valid = (slot >= 0) & (slot < slot_count)
    shifted = tl.load(shift + tl.where(valid, slot, 0)) != 0
    tiles = tl.arange(0, NTILES)
    peak = tl.full((NTILES,), -float("inf"), tl.float32)
    if valid & shifted:
        TILE: tl.constexpr = NCOL // NTILES
        lanes = tl.arange(0, CHUNK)
        for t in tl.static_range(NTILES):
            m = tl.full((CHUNK,), -float("inf"), tl.float32)
            for c in tl.static_range(0, TILE, CHUNK):
                x = tl.load(logits + row * NCOL + t * TILE + c + lanes)
                m = tl.maximum(m, tl.where(x == x, x, float("inf")))
            peak = tl.where(tiles == t, tl.max(m, 0), peak)
    tl.store(peaks + row * NTILES + tiles, peak)


@dataclass
class TrayState:
    """Per-request inputs of all tray requests, member-major (member ``m``'s requests at ``m * batch``).

    ``slots`` are tray slots: ``member * slot_capacity + slot``, padding at the last tray slot.
    """

    slots: torch.Tensor  # int64 [4B]
    tokens: torch.Tensor  # int32 [4B, 8]
    lengths: torch.Tensor  # int32 [4B]
    temperatures: torch.Tensor  # float32 [36B]
    shift: torch.Tensor  # uint8 [4B]
    seeds: torch.Tensor  # int64 [4B]
    offsets: torch.Tensor  # int64 [4B]
    draft_temperatures: torch.Tensor | None = None  # float32 [4B]


class TraySampling:
    """Exchange memory, scratch and launches of one member's tray verification and drafting.

    ``peers`` holds the int64 addresses of the four members' receive buffers (``packet_bytes``),
    filled with 0xFF bytes. All members issue the same calls with the same shapes. ``w1`` and ``w2``
    are the drafter's Markov tables ``[VOCAB, 256]``; this member uses its quarter of ``w2``.
    ``slot_capacity`` (slot rows per member, padding row last) can be bound later with ``bind_slots``.
    """

    def __init__(
        self,
        member: int,
        peers: list[int],
        device: torch.device,
        w1: torch.Tensor,
        w2: torch.Tensor,
        *,
        max_rows: int,
        pdl: bool,
        slot_capacity: int | None = None,
        keepalive: object = None,
    ) -> None:
        import cuda.bindings.driver as cuda
        import cutlass
        import cutlass.cute as cute

        from .sharded_markov_kernel import ShardedDrawKernel, ShardedProbsKernel

        if not 0 <= member < RANKS or len(peers) != RANKS:
            raise ValueError("A tray has four members")
        self.member = member
        self.device = device
        self.max_rows = max_rows
        self.cap = RANKS * max_rows
        self.share_cap = _share_cap(self.cap)
        self.pdl = pdl
        self._keepalive = keepalive
        self.w1 = w1
        self.w2_quarter = w2[member * NCOL : (member + 1) * NCOL]
        self.peers = torch.tensor(peers, dtype=torch.int64, device=device)
        self.local = peers[member]
        self.regions, _ = _regions(self.cap)
        # [verification epoch, state-exchange epoch, bans epoch, -, then the claim and done counters of the proposal
        # and mass launches]; epochs stay in [0, 2^31) (K._next_epoch), so the 0xFF fill's tag -1 never matches.
        self.ctl = torch.tensor([1, 0, 0, 0, 0, 0, 0, 0], dtype=torch.int32, device=device)
        rows = 9 * self.cap
        f32 = dict(dtype=torch.float32, device=device)
        i32 = dict(dtype=torch.int32, device=device)
        i64 = dict(dtype=torch.int64, device=device)
        self.peaks = torch.empty((rows, NCOL // K.EDIT_TILE), **f32)
        self.probs = torch.empty((rows, NCOL), **f32)
        self.masses = torch.empty((self.cap, 256, 8), **f32)
        self.invalid = torch.empty((self.cap, 256, 8), **i32)
        self.count = torch.empty((self.cap,), **i32)
        self.selected = torch.empty((self.cap,), **f32)
        self.use_residual = torch.empty((self.cap,), **i32)
        # Every tray request's state and previous token, filled by ``share`` / ``share_previous``.
        self._state = TrayState(
            slots=torch.empty((self.cap,), **i64),
            tokens=torch.empty((self.cap, 8), **i32),
            lengths=torch.empty((self.cap,), **i32),
            temperatures=torch.empty((rows,), **f32),
            shift=torch.empty((self.cap,), dtype=torch.uint8, device=device),
            seeds=torch.empty((self.cap,), **i64),
            offsets=torch.empty((self.cap,), **i64),
            draft_temperatures=torch.empty((self.cap,), **f32),
        )
        self._previous = torch.empty((self.cap,), **i64)
        # Proposal lengths of this member's requests when the engine passes none: full drafts.
        self.full_lengths = torch.full((max_rows,), DEPTH, **i32)
        self.slot_capacity = 0
        self.bind_slots(slot_capacity or max_rows + 1)
        # Drafting: every position's Markov bias on this quarter, the anchors, the drawn tokens and
        # each position's (largest score, index) from the one-round draw.
        self.bias = torch.empty((DEPTH, self.cap, NCOL), dtype=torch.bfloat16, device=device)
        self.anchor = torch.empty((2, self.cap, WIDTH), dtype=torch.bfloat16, device=device)
        self.tokens = torch.empty((self.cap, DEPTH), **i32)
        self.stats = torch.empty((DEPTH, self.cap, 2), **i32)
        stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
        key = (pdl, self.cap, device.index)
        if ("draw", *key) not in _COMPILED:
            draw = ShardedDrawKernel(
                pdl,
                GREEDY_TEMPERATURE_THRESHOLD,
                self.cap,
                ranks=RANKS,
                ctas_per_sm=DRAW_CTAS_PER_SM,
            )
            # The proposal grid outgrows a GPU at large batches: its CTAs claim their rows in order.
            probs = ShardedProbsKernel(
                pdl, GREEDY_TEMPERATURE_THRESHOLD, self.cap, ranks=RANKS, local=True, claim=True
            )
            _COMPILED[("draw", *key)] = cute.compile(
                draw, *([cutlass.Int64(0)] * 14), *([cutlass.Int32(0)] * 3), stream
            )
            _COMPILED[("probs", *key)] = cute.compile(
                probs, *([cutlass.Int64(0)] * 11), *([cutlass.Int32(0)] * 3), stream
            )
        self._draw: Callable = _COMPILED[("draw", *key)]
        self._probs_launch: Callable = _COMPILED[("probs", *key)]
        self._compile()

    @classmethod
    def create(
        cls, mapping: Mapping, w1: torch.Tensor, w2: torch.Tensor, max_rows: int, eligible: bool
    ) -> TraySampling | None:
        """Collective over the attention-DP group: a vote on ``eligible``, peer memory, compilation
        and a vote on the batches every rank serves. A tray is four consecutive ranks of a node."""
        from cutlass.base_dsl.common import DSLBaseError

        from tensorrt_llm._torch.distributed.ll_exchange import _PeerBuffers
        from tensorrt_llm._torch.distributed.mnnvl_memory import TpMnnvlMemory
        from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

        comm = TpMnnvlMemory.get_comm(mapping)
        votes = comm.allgather((eligible, get_env_enable_pdl()))
        if not all(ok for ok, _ in votes):
            return None
        pdl = all(enabled for _, enabled in votes)
        buffers = _PeerBuffers.create(mapping, packet_bytes(max_rows), fill=0xFF)
        if buffers is None:
            return None
        first = mapping.tp_rank // RANKS * RANKS
        plan, rows = None, None
        try:
            _TIMEOUT.register()
            plan = cls(
                mapping.tp_rank - first,
                buffers.peer_ptrs[first : first + RANKS],
                w1.device,
                w1,
                w2,
                max_rows=max_rows,
                pdl=pdl,
                keepalive=buffers,
            )
            rows = plan.max_rows
        except (DSLBaseError, *_COMPILE_ERRORS) as exc:
            rows = 0
            logger.warning(f"Cannot prepare tray sampling on rank {mapping.tp_rank}: {exc}")
        finally:
            # A known failure keeps the owner chain on every rank; another one stops them all.
            limits = comm.allgather(rows)
        if None in limits:
            raise RuntimeError("Unexpected error preparing tray sampling on a peer")
        if not min(limits):
            return None
        assert plan is not None
        # Every rank takes tray steps of the same batches.
        plan.max_rows = min(limits)
        return plan

    def bind_slots(self, slot_capacity: int) -> None:
        """Size the per-slot tables and the member-major proposal store for ``slot_capacity`` slot rows
        per member (outside graph capture)."""
        if slot_capacity == self.slot_capacity:
            return
        self.slot_capacity = slot_capacity
        self.slots = n = RANKS * slot_capacity
        device = self.device
        # Tray steps carry no penalties or biases (the vote), and bans arrive per row: only the shift is per slot.
        self.shift = torch.zeros((n, 1), dtype=torch.uint8, device=device)
        self.store = torch.zeros((n, DEPTH, NCOL), dtype=torch.float32, device=device)
        # Per slot of this member: 1 while the store holds the slot's latest proposals.
        self.in_store = torch.zeros((slot_capacity,), dtype=torch.int32, device=device)

    def owner_lengths(self, lengths: torch.Tensor, slots: torch.Tensor) -> None:
        """Zero the proposal lengths (one per generation row of ``slots``) of the slots whose latest
        proposals are in the store."""
        lengths[: slots.numel()].mul_(1 - self.in_store[slots.long()])

    def owner_full_lengths(self, out: torch.Tensor, slots: torch.Tensor) -> None:
        """``out[:n]``: full proposal lengths of the generation rows' ``slots``, zero for the slots
        whose latest proposals are in the store."""
        torch.mul(1 - self.in_store[slots.long()], DEPTH, out=out[: slots.numel()])

    def drafted_by_owners(self, slots: torch.Tensor) -> None:
        """The owners' chain drafted these slots: their slot rows hold the latest proposals."""
        self.in_store.index_fill_(0, slots.long(), 0)

    def drafted_on_tray(self, slots: torch.Tensor) -> None:
        """The tray drafted these slots of this member: the store holds their latest proposals."""
        self.in_store.index_fill_(0, slots.long(), 1)

    def released(self, slot: int) -> None:
        """A request takes ``slot`` with proposals in its owner row (a received request's point masses)."""
        if 0 <= slot < self.slot_capacity:
            self.in_store[slot] = 0

    def _push_bans(
        self, slots: torch.Tensor, tokens: torch.Tensor, edits, batch: int, warmup=False
    ):
        """Launch (or with ``warmup`` compile) ``_push_bans`` for this member's ``batch`` requests."""
        rows, rules = edits.ban_valid.shape
        if edits.tail.shape[1] != _TAIL or rules < BANS:
            raise ValueError("Unexpected bad-word tables")
        args = (
            slots,
            tokens,
            tokens.stride(0),
            edits.ban_tokens,
            edits.ban_valid,
            edits.ban_prefixes,
            edits.tail,
            self.peers,
            self.ctl,
            self.regions["bans"],
            self.member,
            rows,
            rules,
        )
        options = dict(
            CAP=self.share_cap,
            RANKS=RANKS,
            BANS=BANS,
            TAIL=_TAIL,
            HISTORY=triton.next_power_of_2(_TAIL),
            PDL=self.pdl,
            num_warps=1,
            launch_pdl=self.pdl,
        )
        if warmup:
            return _push_bans.warmup(*args, grid=(9 * batch,), **options)
        _push_bans[(9 * batch,)](*args, **options)
        return None

    def share(
        self,
        slots: torch.Tensor,
        tokens: torch.Tensor,
        lengths: torch.Tensor,
        temperatures: torch.Tensor,
        draft_temperatures: torch.Tensor,
        edits,
        seeds: torch.Tensor,
        offsets: torch.Tensor,
    ) -> TrayState:
        """Every tray request's state, member-major, from each owner's ``batch`` requests, and the tokens
        their bad words ban on each row (read by ``verify``).

        ``slots`` [B] this member's slot rows (its padding row last), ``tokens`` [B, 8] draft tokens,
        ``lengths`` [B] proposal lengths, ``temperatures`` [9B] per row, ``draft_temperatures`` [B],
        ``edits`` the slot rows' ``LogitEditState`` (shift flags, bad-word rules and tails),
        ``seeds`` / ``offsets`` [B] int64 acceptance RNG.
        """
        batch = slots.numel()
        if not 1 <= batch <= self.max_rows or tokens.shape != (batch, 8) or tokens.stride(1) != 1:
            raise ValueError("Unexpected tray state layout")
        self._push_bans(slots, tokens, edits, batch)
        s = self._state
        _share_state[(1,)](
            slots,
            tokens,
            tokens.stride(0),
            lengths,
            temperatures,
            draft_temperatures,
            edits.shift_rows,
            seeds,
            offsets,
            self.in_store,
            s.slots,
            s.tokens,
            s.lengths,
            s.temperatures,
            s.draft_temperatures,
            s.shift,
            s.seeds,
            s.offsets,
            self.peers,
            self.ctl,
            self.regions["share"],
            self.member,
            _TIMEOUT.timeout_ns,
            batch,
            self.slot_capacity,
            CAP=self.share_cap,
            RANKS=RANKS,
            PDL=self.pdl,
            num_warps=4,
            launch_pdl=self.pdl,
        )
        return self.shared_state(batch)

    def shared_state(self, batch: int) -> TrayState:
        """The state that the last ``share`` of ``batch`` requests per member received."""
        s, n = self._state, RANKS * batch
        return TrayState(
            slots=s.slots[:n],
            tokens=s.tokens[:n],
            lengths=s.lengths[:n],
            temperatures=s.temperatures[: 9 * n],
            shift=s.shift[:n],
            seeds=s.seeds[:n],
            offsets=s.offsets[:n],
            draft_temperatures=s.draft_temperatures[:n],
        )

    def share_previous(self, previous: torch.Tensor) -> torch.Tensor:
        """Every tray request's previous token (int64 [4B]), member-major, from each owner's [B]."""
        batch = previous.numel()
        if not 1 <= batch <= self.max_rows:
            raise ValueError("Unexpected tray token layout")
        _share_tokens[(1,)](
            previous,
            self._previous,
            self.peers,
            self.ctl,
            self.regions["share"],
            self.member,
            _TIMEOUT.timeout_ns,
            batch,
            CAP=self.share_cap,
            RANKS=RANKS,
            PDL=self.pdl,
            num_warps=4,
            launch_pdl=self.pdl,
        )
        return self._previous[: RANKS * batch]

    def _launches(
        self, batch: int, logits: torch.Tensor, state: TrayState, proposals: torch.Tensor
    ) -> list[tuple]:
        """(kernel, grid, args, options) of every exchange kernel of one tray verification."""
        requests = RANKS * batch
        rows = 9 * requests
        options = dict(launch_pdl=self.pdl, **VERIFICATION_FP_OPTIONS)
        timeout = _TIMEOUT.timeout_ns
        common = dict(CAP=self.cap, PDL=self.pdl, num_warps=4)
        shard = dict(NCOL=NCOL, VOCAB=VOCAB, RANKS=RANKS, HAS_LENGTHS=True, LOCAL_PROPOSALS=True)
        dummy = self.slots - 1
        return [
            (
                _open_rows,
                (rows,),
                (
                    logits,
                    state.slots,
                    self.shift,
                    self.peaks,
                    self.peers,
                    self.ctl,
                    self.slots,
                    self.regions["bans"],
                    self.member,
                    timeout,
                    batch,
                ),
                dict(
                    NCOL=NCOL,
                    NTILES=NCOL // K.EDIT_TILE,
                    CHUNK=2048,
                    CAP=self.share_cap,
                    RANKS=RANKS,
                    BANS=BANS,
                    PDL=self.pdl,
                    num_warps=8,
                    launch_pdl=self.pdl,
                ),
            ),
            (
                K._shard_stats,
                (rows, SPR),
                (
                    logits,
                    self.peaks,
                    state.temperatures,
                    state.slots,
                    self.probs,
                    self.peers,
                    self.ctl,
                    self.regions["stats"],
                    self.member,
                    timeout,
                    dummy,
                    GREEDY_TEMPERATURE_THRESHOLD,
                ),
                dict(
                    NTILES=NCOL // K.EDIT_TILE,
                    NCOL=NCOL,
                    THREADS=K.THREADS,
                    RANKS=RANKS,
                    SPR=SPR,
                    PER_SPLIT=True,
                    **{**common, "num_warps": 8},
                    **options,
                ),
            ),
            (
                K._shard_masses,
                (TILES, requests),
                (
                    self.probs,
                    proposals,
                    state.tokens,
                    state.slots,
                    state.lengths,
                    proposals.shape[0],
                    self.peers,
                    self.ctl,
                    self.regions["masses"],
                    self.member,
                    timeout,
                ),
                dict(**shard, **common, **options, CLAIM=True),
            ),
            (
                K._shard_decision,
                (1, requests),
                (
                    self.masses,
                    self.invalid,
                    self.peers,
                    self.ctl,
                    self.regions["masses"],
                    self.member,
                    timeout,
                    state.seeds,
                    state.offsets,
                    self.count,
                    self.selected,
                    self.use_residual,
                ),
                dict(**common, **options),
            ),
            (
                K._shard_emission_draw,
                (TILES, requests),
                (
                    self.probs,
                    proposals,
                    state.tokens,
                    state.slots,
                    state.lengths,
                    proposals.shape[0],
                    self.count,
                    self.selected,
                    self.use_residual,
                    state.seeds,
                    state.offsets,
                    self.peers,
                    self.ctl,
                    self.regions["emission"],
                    self.member,
                ),
                dict(**shard, **common, **options, TILES=TILES),
            ),
        ]

    def _place_launch(self, requests: int, tokens: torch.Tensor, accepted: torch.Tensor) -> tuple:
        return (
            K._emission_place,
            (requests,),
            (
                tokens,
                self.count,
                accepted,
                self.peers,
                self.ctl,
                self.regions["emission"],
                self.member,
                _TIMEOUT.timeout_ns,
            ),
            dict(
                CAP=self.cap,
                VOCAB=VOCAB,
                RANKS=RANKS,
                TILES=TILES,
                PDL=self.pdl,
                num_warps=4,
                launch_pdl=self.pdl,
            ),
        )

    def _limit_rows(self, stats) -> None:
        """Serve only batches whose draw clusters and statistics programs (each waits on the other members' of its
        row) all fit on a GPU at once, larger ones keeping the owner chain; ValueError if no batch fits."""
        import cuda.bindings.driver as cuda
        from cutlass.utils import HardwareInfo

        sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        status, per_sm = cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            cuda.CUfunction(stats.function), 32 * stats.metadata.num_warps, stats.metadata.shared
        )
        if status != cuda.CUresult.CUDA_SUCCESS:
            raise ValueError(f"Cannot size the tray statistics launch: {status}")
        # Clusters of one CTA per SM, stacked as deep as the draw's launch bound, are one placement.
        draws = DRAW_CTAS_PER_SM * HardwareInfo(self.device.index).get_max_active_clusters(
            DRAW_CTAS
        )
        limit = min(draws // RANKS, per_sm * sms // (9 * RANKS * SPR))
        if limit < 1:
            raise ValueError("A GPU cannot hold one tray batch's draw or statistics launch at once")
        if limit < self.max_rows:
            logger.warning(
                f"Ergo tray: batches over {limit} requests per rank keep the owner chain "
                f"({draws} draw rows and {per_sm * sms} statistics programs fit on a GPU at once)"
            )
            self.max_rows = limit

    def _compile(self) -> None:
        """Compile and load every exchange kernel before any launch can wait on a peer."""
        f32, i32, i64, u8 = torch.float32, torch.int32, torch.int64, torch.uint8

        def zeros(shape, dtype):
            return torch.zeros(shape, dtype=dtype, device=self.device)

        state = TrayState(
            slots=zeros((RANKS,), i64),
            tokens=zeros((RANKS, 8), i32),
            lengths=zeros((RANKS,), i32),
            temperatures=zeros((9 * RANKS,), f32),
            shift=zeros((RANKS,), u8),
            seeds=zeros((RANKS,), i64),
            offsets=zeros((RANKS,), i64),
        )
        proposals = zeros((2, 8, NCOL), f32)
        stats = None
        for kernel, grid, args, options in self._launches(
            1, zeros((9 * RANKS, NCOL), f32), state, proposals
        ):
            compiled = kernel.warmup(*args, grid=grid, **options)
            compiled._init_handles()
            if kernel is K._shard_stats:
                stats = compiled
        self._limit_rows(stats)
        kernel, grid, args, options = self._place_launch(
            RANKS, state.tokens, zeros((RANKS, 9), i32)
        )
        kernel.warmup(*args, grid=grid, **options)._init_handles()
        s = self._state
        share = dict(CAP=self.share_cap, RANKS=RANKS, PDL=self.pdl, num_warps=4)
        common = (self.peers, self.ctl, 0, 0, 0, 1)
        rules = logit_edits.MAX_BAD_WORDS
        edits = SimpleNamespace(
            ban_tokens=zeros((2, rules), i64),
            ban_valid=zeros((2, rules), torch.bool),
            ban_prefixes=zeros((2, rules, _TAIL), i32),
            tail=zeros((2, _TAIL), i32),
        )
        # Draft and previous tokens arrive as int32 or int64.
        for token_dtype in (i32, i64):
            self._push_bans(
                zeros((1,), i64), zeros((1, 8), token_dtype), edits, 1, warmup=True
            )._init_handles()
            _share_state.warmup(
                zeros((1,), i64),
                zeros((1, 8), token_dtype),
                8,
                zeros((1,), i32),
                zeros((9,), f32),
                zeros((1,), f32),
                zeros((2, 1), torch.bool),
                zeros((1,), i64),
                zeros((1,), i64),
                self.in_store,
                s.slots,
                s.tokens,
                s.lengths,
                s.temperatures,
                s.draft_temperatures,
                s.shift,
                s.seeds,
                s.offsets,
                *common,
                2,
                grid=(1,),
                **share,
                launch_pdl=self.pdl,
            )._init_handles()
            _share_tokens.warmup(
                zeros((1,), token_dtype),
                self._previous,
                *common,
                grid=(1,),
                **share,
                launch_pdl=self.pdl,
            )._init_handles()

    def verify(
        self,
        logits: torch.Tensor,
        state: TrayState,
        proposals: torch.Tensor | None = None,
        after_exchange: Callable[[], None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Accepted tokens [4B, 9] and counts [4B] of every tray request from this member's quarter.

        ``logits``: FP32 [9 x 4B, NCOL], member-major rows, whose banned tokens (``share``) it sets to
        ``-inf`` in place; ``proposals``: this member's store
        [tray slots, 8, NCOL] (default ``store``). ``after_exchange`` runs once the last kernel that
        waits on peers is launched.
        """
        if proposals is None:
            proposals = self.store
        requests = state.slots.numel()
        if (
            requests % RANKS
            or not 1 <= requests // RANKS <= self.max_rows
            or logits.shape != (9 * requests, NCOL)
            or logits.dtype != torch.float32
            or proposals.shape != (self.slots, 8, NCOL)
        ):
            raise ValueError("Unexpected tray verification layout")
        batch = requests // RANKS
        self.shift.view(-1).index_copy_(0, state.slots, state.shift)
        for kernel, grid, args, options in self._launches(
            batch, logits.contiguous(), state, proposals
        ):
            kernel[grid](*args, **options)
        accepted = state.tokens.new_empty((requests, 9))
        kernel, grid, args, options = self._place_launch(requests, state.tokens, accepted)
        kernel[grid](*args, **options)
        if after_exchange is not None:
            after_exchange()
        return accepted, self.count[:requests].clone()

    def draft(
        self,
        logits: torch.Tensor,
        previous: torch.Tensor,
        slots: torch.Tensor,
        temperatures: torch.Tensor,
        seeds: torch.Tensor,
        offsets: torch.Tensor,
        proposals: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Draw eight Markov positions of every tray request from this member's draft quarter.

        ``logits``: FP32 [4B, 8, NCOL]; ``previous``: each request's last token; ``slots``: tray slots;
        ``temperatures``, ``seeds``: per request; ``offsets``: int64 [4B, 8], each position's RNG
        offset. Writes this member's columns of the proposals into ``proposals`` [tray slots, 8, NCOL]
        (default ``store``; the caller flags its slots with ``drafted_on_tray``) and returns the int32
        tokens [4B, 8].
        """
        import cuda.bindings.driver as cuda
        import cutlass

        if proposals is None:
            proposals = self.store
        rows = logits.shape[0]
        if (
            rows % RANKS
            or not 1 <= rows // RANKS <= self.max_rows
            or logits.shape[1:] != (DEPTH, NCOL)
            or proposals.shape != (self.slots, DEPTH, NCOL)
        ):
            raise ValueError("Unexpected tray draft layout")
        logits = logits.contiguous()
        dummy = self.slots - 1
        zero_padding_rows_inplace(logits.view(rows * DEPTH, NCOL), slots, dummy, DEPTH)
        anchor = self.anchor[0, :rows]
        _gather_anchor[(rows,)](previous, self.w1, anchor, VOCAB, WIDTH, num_warps=1)
        torch.mm(anchor, self.w2_quarter.t(), out=self.bias[0, :rows])
        i64, i32 = cutlass.Int64, cutlass.Int32
        stream = cuda.CUstream(torch.cuda.current_stream(self.device).cuda_stream)
        region = i64(8 * self.regions["markov"])
        timeout = i64(_TIMEOUT.timeout_ns)
        for step in range(DEPTH):
            bias = self.bias[step, :rows]
            if step:
                torch.mm(self.anchor[step % 2, :rows], self.w2_quarter.t(), out=bias)
            self._draw(
                i64(logits.data_ptr()),
                i64(bias.data_ptr()),
                i64(self.w1.data_ptr()),
                i64(self.anchor[(step + 1) % 2].data_ptr()),
                i64(self.peers.data_ptr()),
                i64(self.local),
                i64(self.ctl.data_ptr()),
                i64(temperatures.data_ptr()),
                i64(seeds.data_ptr()),
                i64(offsets.data_ptr()),
                i64(self.tokens.data_ptr()),
                i64(self.stats.data_ptr()),
                timeout,
                region,
                i32(self.member),
                i32(step),
                i32(rows),
                stream,
            )
        self._probs_launch(
            i64(logits.data_ptr()),
            i64(self.bias.data_ptr()),
            i64(self.peers.data_ptr()),
            i64(self.local),
            i64(self.ctl.data_ptr()),
            i64(temperatures.data_ptr()),
            i64(slots.data_ptr()),
            i64(proposals.data_ptr()),
            i64(self.stats.data_ptr()),
            timeout,
            region,
            i32(self.member),
            i32(dummy),
            i32(rows),
            stream,
        )
        return self.tokens[:rows]
