# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A decode step's routed experts over 128-row intermediate blocks, in one launch of 4- or 8-CTA
clusters (`native_ops.fp8_block_moe_tpb`, CUDA C++ in the family's `csrc/fp8BlockMoeTpb.cu`).

An expert's intermediate is 128-row blocks (Qwen3.8-Flash-Next's 640 five, Qwen4-35B-A3B's 512
four) and its activation needs nothing outside a block, so the routed experts are dealt by blocks
over the four tep4 ranks: expert e's block b lives on rank (e + b) % 4, and each rank returns its
partial for the TP sum after the layer. A cluster runs a block's FC1 -> activation -> FC2, sharing
the FC1 outputs through distributed shared memory; partials are summed in cluster order
(deterministic). The kernel compiles for the checkpoints in `GEOMETRIES`; the operands' widths pick one.

Operands (`BlockExperts`), block-major, a rank's `blocks` as the loader lays them out
(`weights._block_experts`, blocks dealt by `block_ids`), H the hidden size:
`w1 [blocks, 256, H]` e4m3 (rows: the block's 128 up rows, then its 128 gate rows),
`s1 [blocks, 2, H / 128]` fp32, `w2 [blocks, H, 128]` e4m3 (the block's 128 down_proj columns),
`s2 [blocks, H / 128]` fp32 (Qwen3.8-Flash-Next: 640 blocks, H 2560; Qwen4-35B-A3B: 256, 2048).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import NamedTuple, Sequence

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2._native import load_family_ops
from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.archs import SERVED_ARCHS
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe.renorm_moe_routing_op import (
    renorm_moe_routing_op,
)

from .fp8_block_scale_moe_runner__cached_dispatch import dequantize_block_weight, requantize_1x128

# torch.ops.mv2_qwen4_exp, the family's shared native code (csrc/fp8BlockMoeTpb*).
native_ops = load_family_ops(__name__)
_PDL = bool(get_env_enable_pdl())

RANKS = 4
MAX_ROWS = 8
LAMPORT_SLOTS = 3
#: Intermediate columns of one work item of the folded shared-expert slice (`SharedBlocks`).
SHARED_ITEM_COLS = 32
_SENTINEL_U32 = 0x80008000
_NEG_ZERO_BF16_I16 = -32768  # 0x8000


class Geometry(NamedTuple):
    """A checkpoint's sizes the kernel compiles for (`csrc/fp8BlockMoeTpb.h`'s `TpbGeometry`)."""

    hidden: int
    experts: int
    top_k: int
    inter: int
    shared_inter: int

    @property
    def expert_blocks(self) -> int:
        """128-row intermediate blocks an expert has."""
        return self.inter // 128

    @property
    def blocks(self) -> int:
        """Blocks a rank holds (tep4 round robin: experts * expert_blocks / 4)."""
        return self.experts * self.expert_blocks // RANKS

    @property
    def shared_items(self) -> int:
        """Work items of a rank's shared-expert slice (its TP4 share in 32 columns)."""
        return self.shared_inter // RANKS // SHARED_ITEM_COLS


QWEN38_FLASH = Geometry(hidden=2560, experts=512, top_k=10, inter=640, shared_inter=640)
QWEN4_A3B = Geometry(hidden=2048, experts=256, top_k=8, inter=512, shared_inter=512)
#: The compiled geometries by (hidden, experts).
GEOMETRIES = {(g.hidden, g.experts): g for g in (QWEN38_FLASH, QWEN4_A3B)}


def geometry_of(hidden: int, experts: int) -> Geometry:
    """The compiled geometry of (hidden, experts); a KeyError names the ones there are."""
    g = GEOMETRIES.get((hidden, experts))
    if g is None:
        raise KeyError(
            f"no TPB geometry for hidden {hidden}, {experts} experts: {sorted(GEOMETRIES)}"
        )
    return g


class BlockExperts(NamedTuple):
    """One MoE layer's routed experts at this rank, block-major (see the module docstring)."""

    w1: torch.Tensor
    s1: torch.Tensor
    w2: torch.Tensor
    s2: torch.Tensor
    rank: int


class SharedBlocks(NamedTuple):
    """This rank's TP4 slice of the bf16 shared expert, folded into the launch (3..8 rows): `x` the
    MoE site's `[T, H]` bf16 rows, `gu` `[items, 64, H]` the slice's gate / up rows (item sb = columns
    `[w rank + 32 sb, +32)`, w = shared_inter / 4, as 8 groups of 4 columns, each `[gate 4 ; up 4]`),
    `gl` the `[H]` gate-logit row, `dn` `[items, H, 32]` the slice's down_proj columns (the loader's
    `tpb_sh_gu` / `tpb_sh_dn`; items = `Geometry.shared_items`)."""

    x: torch.Tensor
    gu: torch.Tensor
    gl: torch.Tensor
    dn: torch.Tensor


@dataclass
class MoeTpbLamport:
    """One rank's dedicated CUDA IPC slot buffers and per-unit slot counters for fusing the 4-rank
    Lamport TP sum into `moe_tpb_decode` (`csrc/fp8BlockMoeTpb.cu`).
    """

    rank: int
    hidden: int
    max_rows: int
    use_pdl: bool
    ipc: object
    peers: tuple[int, int, int, int]
    counters: torch.Tensor

    def takes(self, x: torch.Tensor) -> bool:
        """Whether the fused epilogue takes a MoE site's `[rows, hidden]` bf16 activation `x`."""
        return (
            x.dtype == torch.bfloat16
            and x.dim() == 2
            and 1 <= x.shape[0] <= self.max_rows
            and x.shape[1] == self.hidden
        )

    @property
    def workspace_bytes(self) -> int:
        return LAMPORT_SLOTS * RANKS * self.max_rows * self.hidden * 2


def build_lamport(mapping, hidden: int, use_pdl: bool | None = None) -> MoeTpbLamport:
    """Open dedicated 3-slot CUDA IPC buffers and per-unit counters over `mapping`'s 4-rank TP
    group (one node, before any CUDA graph capture) for `moe_tpb_decode`'s fused TP-sum epilogue.
    """
    from tensorrt_llm._ipc_utils import IpcMemory, cuda
    from tensorrt_llm._torch.distributed.communicator import Distributed

    rank, world = mapping.tp_rank, mapping.tp_size
    assert world == RANKS, f"the launch sums over {RANKS} ranks, not {world}"
    dist = Distributed.get(mapping)
    dev = torch.device("cuda", torch.cuda.current_device())
    cap = torch.cuda.get_device_capability(dev)
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    pdl = (_PDL if use_pdl is None else bool(use_pdl)) and cap[0] >= 9
    err = None
    try:
        if cap[0] < 9:
            raise ValueError(f"sm_{cap[0]}{cap[1]} < sm_90")
        if int(hidden) not in {g.hidden for g in GEOMETRIES.values()}:
            raise ValueError(f"hidden {hidden} has no compiled TPB geometry")
    except Exception as exc:  # noqa: BLE001 - every rank learns it before the next collective
        err = f"{type(exc).__name__}: {exc}"
    votes = dist.tp_allgather((int(hidden), int(sms), pdl, err))
    bad = [(r, v) for r, v in enumerate(votes) if v[3] is not None or v[:3] != votes[0][:3]]
    if bad:
        raise RuntimeError(f"moe_tpb_decode lamport build: ranks disagree or failed: {bad}")
    nbytes = LAMPORT_SLOTS * RANKS * MAX_ROWS * int(hidden) * 2
    ipc = IpcMemory(mapping, nbytes, open_ipc=True, label="moe_tpb_decode lamport slots")
    init_err, counters, peers = None, None, ()
    try:
        assert ipc.open_ipc, "the TP group spans nodes: no CUDA IPC"
        (status,) = cuda.cuMemsetD32(ipc.local_ptr, _SENTINEL_U32, nbytes // 4)
        if status != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuMemsetD32 of the moe_tpb_decode lamport slots: {status!r}")
        counters = torch.zeros((MAX_ROWS * (int(hidden) // 4),), dtype=torch.int32, device=dev)
        peers = tuple(int(p) for p in ipc.peer_ptrs)
        assert len(peers) == RANKS and all(p % 16 == 0 for p in peers), peers
        torch.cuda.synchronize(dev)
    except Exception as exc:  # noqa: BLE001 - coordinate failure before any rank falls back
        init_err = f"{type(exc).__name__}: {exc}"
    init_errs = dist.tp_allgather(init_err)
    bad_init = [(r, e) for r, e in enumerate(init_errs) if e is not None]
    if bad_init:
        raise RuntimeError(f"moe_tpb_decode lamport init failed: {bad_init}")
    return MoeTpbLamport(
        rank=rank,
        hidden=int(hidden),
        max_rows=MAX_ROWS,
        use_pdl=pdl,
        ipc=ipc,
        peers=peers,
        counters=counters,
    )


def lamport_reference(inputs_in_rank_order: Sequence[torch.Tensor]) -> torch.Tensor:
    """The 4-rank TP sum: each rank's bf16 partial (-0.0 as +0.0) summed in fp32 in rank order
    from +0.0, rounded once.
    """
    acc = torch.zeros_like(inputs_in_rank_order[0], dtype=torch.float32)
    for p in inputs_in_rank_order:
        acc = acc + torch.where(p.view(torch.int16) == _NEG_ZERO_BF16_I16, 0.0, p.float())
    return acc.to(torch.bfloat16)


def check_lamport_blocks(
    geometry: Geometry, rank: int, seed: int, device
) -> tuple[BlockExperts, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic `(blocks, sh_gu, sh_gl, sh_dn)` for `rank` driving normal multi-scale outputs,
    guaranteed `-0.0bf16` partials (single-rank, all-4-rank, low/high/both bf16x2 lanes), bf16
    subnormals and cross-rank cancelling columns.
    """
    B, H = geometry.blocks, geometry.hidden
    kb = H // 128
    items = geometry.shared_items
    gen_shared = torch.Generator(device=device).manual_seed(seed * 7919 + 29)
    pair_w1 = torch.randn(32, 256, H, generator=gen_shared, device=device, dtype=torch.float32)
    pair_w2 = torch.randn(32, H, 128, generator=gen_shared, device=device, dtype=torch.float32)
    sh_gl = (0.05 * torch.randn(H, generator=gen_shared, device=device)).to(torch.bfloat16)

    gen = torch.Generator(device=device).manual_seed(seed * 7919 + rank + 1)
    w1 = torch.empty((B, 256, H), dtype=torch.float8_e4m3fn, device=device)
    w2 = torch.empty((B, H, 128), dtype=torch.float8_e4m3fn, device=device)
    for lo in range(0, B, 64):
        hi = min(lo + 64, B)
        c1 = torch.randn(hi - lo, 256, H, generator=gen, device=device, dtype=torch.float32)
        c2 = torch.randn(hi - lo, H, 128, generator=gen, device=device, dtype=torch.float32)
        if lo == 0:
            n = min(32, hi - lo)
            c1[:n] = pair_w1[:n]
            c2[:n] = pair_w2[:n]
        # Intermediate column 0 has up == gate (`z * silu(z) > 0`), so negative tiny `w2[:, c, 0]`
        # with `s2[:, 0] = 2^-135` produces negative fp32 values in `(-2^-134, 0)` that round to
        # `-0.0bf16` (`0x8000`) after cluster reduction.
        c1[:, 128, :] = c1[:, 0, :]
        c2[:, :128, :] = 0.0
        for c in (0, 1, 2, 3, 4, 7, 8, 9):
            c2[:, c, 0] = -(2.0**-4)
        for c in range(16 + rank, 64, 7):
            c2[:, c, 0] = -(2.0**-4)
        c2[:, 128:256, 1:] = 0.0
        c2[:, 128:256, 0] = (rank + 1) * (1.0 if rank % 2 == 0 else -1.0)
        sign = 1.0 if rank % 2 == 0 else -1.0
        if lo == 0:
            n = min(32, hi - lo)
            c2[:n, 256::19, :] = sign * pair_w2[:n, 256::19, :]
        w1[lo:hi] = c1.to(torch.float8_e4m3fn)
        w2[lo:hi] = c2.to(torch.float8_e4m3fn)

    s1_half = 0.02 + 0.03 * torch.rand(
        (B, 1, kb), generator=gen, device=device, dtype=torch.float32
    )
    if B >= 32:
        shared_s1 = 0.03 * torch.ones((32, 1, kb), device=device, dtype=torch.float32)
        s1_half[:32] = shared_s1
    s1 = s1_half.expand(B, 2, kb).contiguous()

    s2 = (0.01 + 0.04 * torch.rand((B, kb), generator=gen, device=device, dtype=torch.float32)) * (
        torch.exp2(torch.randint(-4, 5, (B, kb), generator=gen, device=device).float())
    )
    if B >= 32:
        s2[:32, 2:] = 0.02
    s2[:, 0] = 2.0**-135
    s2[:, 1] = 2.0**-124

    sh_gu = (0.05 * torch.randn((items, 64, H), generator=gen, device=device)).to(torch.bfloat16)
    sh_dn = (0.05 * torch.randn((items, H, SHARED_ITEM_COLS), generator=gen, device=device)).to(
        torch.bfloat16
    )
    sh_dn[:, :256, :] = 0
    blocks = BlockExperts(w1.contiguous(), s1.contiguous(), w2.contiguous(), s2.contiguous(), rank)
    return blocks, sh_gu.contiguous(), sh_gl.contiguous(), sh_dn.contiguous()


def check_lamport_step(
    rows: int, geometry: Geometry, seed: int, device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rank-replicated `(logits, xq, xsf, sh_x)` for `rows` tokens; deterministic per `seed`."""
    H, E = geometry.hidden, geometry.experts
    gen = torch.Generator(device=device).manual_seed(seed * 6151 + rows * 37 + 3)
    logits = torch.randn((rows, E), generator=gen, device=device, dtype=torch.float32)
    logits[0, :8] += 6.0
    logits = logits.to(torch.bfloat16).contiguous()
    xq = (1.5 * torch.randn((rows, H), generator=gen, device=device)).to(torch.float8_e4m3fn)
    xsf = (0.25 + 0.5 * torch.rand((H // 128, rows), generator=gen, device=device)).float()
    sh_x = (0.5 * torch.randn((rows, H), generator=gen, device=device)).to(torch.bfloat16)
    return logits, xq.contiguous(), xsf.contiguous(), sh_x.contiguous()


def self_check(
    lam: MoeTpbLamport,
    stock,
    mapping,
    geometry: Geometry | None = None,
    seed: int = 6161,
) -> dict:
    """Compare `moe_tpb_decode(..., lamport=lam)` against `stock(...)` (`core.tp_sum(moe_tpb_decode(...))`)
    across `rows=1..8` twice (both unfolded and, for `rows=3..8`, with `SharedBlocks` folded,
    wrapping the 3 rotating slots) and against `lamport_reference` over the 4 ranks' partials; a
    TP collective.
    """
    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm.logger import logger

    if geometry is None:
        geometry = next(g for g in GEOMETRIES.values() if g.hidden == lam.hidden)
    dist = Distributed.get(mapping)
    dev = torch.device("cuda", torch.cuda.current_device())
    prep_failed, blocks, sh_gu, sh_gl, sh_dn, steps = 0, None, None, None, None, None
    try:
        blocks, sh_gu, sh_gl, sh_dn = check_lamport_blocks(geometry, lam.rank, seed, dev)
        steps = [
            (
                cycle,
                rows,
                check_lamport_step(rows, geometry, seed + 100 * cycle + rows, dev),
            )
            for cycle in range(2)
            for rows in range(1, lam.max_rows + 1)
        ]
        torch.cuda.synchronize(dev)
    except Exception as exc:  # noqa: BLE001 - coordinate allocation failure before collective launch
        logger.warning(f"moe_tpb_decode lamport self-check prep failed on rank {lam.rank}: {exc}")
        prep_failed = 1
    if any(dist.tp_allgather(prep_failed)):
        del blocks, sh_gu, sh_gl, sh_dn, steps
        return {"stock": [-1], "reference": [], "reference_rows": []}
    vs_stock, vs_reference, ref_points = [], [], []
    probe = {(False, 1), (False, 4), (False, MAX_ROWS), (True, 4), (True, MAX_ROWS)}
    for cycle, rows, (logits, xq, xsf, sh_x) in steps:
        modes = (False, True) if rows >= 3 else (False,)
        for fold in modes:
            shared = SharedBlocks(sh_x, sh_gu, sh_gl, sh_dn) if fold else None
            got = moe_tpb_decode(logits, xq, xsf, blocks, shared, lam)
            want = stock(logits, xq, xsf, blocks, shared)
            vs_stock.append(int((got.view(torch.int16) != want.view(torch.int16)).sum()))
            if cycle == 0 and (fold, rows) in probe:
                part = moe_tpb_decode(logits, xq, xsf, blocks, shared)
                parts = [p.to(dev) for p in dist.tp_allgather(part.cpu())]
                ref = lamport_reference(parts)
                vs_reference.append(int((got.view(torch.int16) != ref.view(torch.int16)).sum()))
                ref_points.append((fold, rows))
    torch.cuda.synchronize(dev)
    return {"stock": vs_stock, "reference": vs_reference, "reference_rows": ref_points}


def block_ids(rank: int, geometry: Geometry = QWEN38_FLASH) -> tuple[list[int], list[int]]:
    """(expert, block) of each of a rank's `geometry.blocks` blocks: j < experts is expert j's block
    (rank - j) % 4; with five blocks an expert, j >= experts is expert 4 (j - experts) + rank's block 4."""
    n, last = geometry.experts, geometry.expert_blocks - 1
    experts = [j if j < n else 4 * (j - n) + rank for j in range(geometry.blocks)]
    blocks = [(rank - j) % RANKS if j < n else last for j in range(geometry.blocks)]
    return experts, blocks


_WORKSPACE: dict = {}


def _workspace(device: torch.device) -> torch.Tensor:
    index = device.index if device.index is not None else torch.cuda.current_device()
    ws = _WORKSPACE.get(index)
    if ws is None:
        nbytes = native_ops.fp8_block_moe_tpb_workspace_bytes()
        ws = torch.zeros(nbytes, dtype=torch.uint8, device=torch.device("cuda", index))
        _WORKSPACE[index] = ws
    return ws


@functools.cache
def _pdl(device_index: int) -> bool:
    return _PDL and torch.cuda.get_device_capability(device_index)[0] >= 9


def _cells():
    qwen38 = (
        Cell(
            why="decode routed experts at 1 row, round-robin blocks of tep4 rank 0",
            spec=dict(rows=1, rank=0, capture=False, shared=False, geometry="qwen38"),
        ),
        Cell(
            why="decode routed experts at 8 rows, round-robin blocks of tep4 rank 3",
            spec=dict(rows=8, rank=3, capture=False, shared=False, geometry="qwen38"),
        ),
        Cell(
            why="captured decode routed experts at 3 rows, round-robin blocks, replayed twice",
            spec=dict(rows=3, rank=2, capture=True, shared=False, geometry="qwen38"),
        ),
        Cell(
            why="captured decode routed + folded shared expert at 6 rows, tep4 rank 1, replayed twice",
            spec=dict(rows=6, rank=1, capture=True, shared=True, geometry="qwen38"),
        ),
    )
    # Qwen4-35B-A3B's four blocks an expert: one block of every expert a rank, 8-CTA clusters at
    # its MTP draft step's row and 4-CTA clusters (with and without the folded shared expert) at
    # its 3..8-row decode and MTP-3 verify steps.
    qwen4 = tuple(
        Cell(
            why=f"Qwen4-35B-A3B decode routed{' + folded shared' if shared else ''} experts at "
            f"{r} rows, tep4 rank {rank}" + (", captured and replayed twice" if capture else ""),
            spec=dict(rows=r, rank=rank, capture=capture, shared=shared, geometry="qwen4"),
        )
        for r, rank, capture, shared in (
            (1, 1, False, False),
            (4, 3, True, False),
            (4, 2, True, True),
            (8, 0, False, False),
            (8, 1, False, True),
        )
    )
    return qwen38 + qwen4


class MoeTpbDecode(OpWrapper):
    """`out = moe_tpb_decode(logits, xq, xsf, blocks, shared=None, lamport=None)`.

    `logits` `[T, E]` bf16 (the front end's), `xq` `[T, H]` e4m3 and `xsf` `[H / 128, >= T]` fp32 its
    1x128 scales transposed (`moe_front_router_quant`'s), `blocks` this rank's `BlockExperts`, `shared`
    this rank's slice of the shared expert to fold in (`SharedBlocks`, 3..8 rows), and `lamport`
    (`MoeTpbLamport`) optional 4-rank Lamport IPC state to fuse the TP sum into the epilogue. (H, E)
    is one of `GEOMETRIES`, which also fixes the top-k. Returns this rank's `[T, H]` bf16 partial, or
    the 4-rank TP sum when `lamport` is passed (bitwise equal to `lamport_tp_sum` over the partials).
    """

    ARCHS = SERVED_ARCHS
    CELLS: tuple[Cell, ...] = _cells()

    note = """
    Source: `torch_ext::fp8BlockMoeTpb` (`csrc/fp8BlockMoeTpbOp.cpp`, kernel in
    `csrc/fp8BlockMoeTpb.cu`). The clusters' partials meet through counters in the op's
    per-device workspace, so calls on one device must not overlap in time. With `lamport`,
    every rank of the 4-rank TP group calls it in lockstep over dedicated rotating IPC slots.
    PDL per `TRTLLM_ENABLE_PDL` on sm_90+.
    """

    def __call__(
        self,
        logits,
        xq,
        xsf,
        blocks: BlockExperts,
        shared: SharedBlocks | None = None,
        lamport: MoeTpbLamport | None = None,
    ):
        extra = {}
        if shared is not None:
            extra.update(sh_x=shared.x, sh_gu=shared.gu, sh_gl=shared.gl, sh_dn=shared.dn)
        if lamport is not None:
            p0, p1, p2, p3 = lamport.peers
            extra.update(
                lamport_counters=lamport.counters,
                lamport_p0=p0,
                lamport_p1=p1,
                lamport_p2=p2,
                lamport_p3=p3,
            )
        pdl = _pdl(logits.device.index) if lamport is None else lamport.use_pdl
        return native_ops.fp8_block_moe_tpb(
            logits,
            xq,
            xsf,
            blocks.w1,
            blocks.s1,
            blocks.w2,
            blocks.s2,
            int(blocks.rank),
            _workspace(logits.device),
            pdl,
            top_k=geometry_of(xq.shape[1], logits.shape[1]).top_k,
            **extra,
        )

    def reference(
        self,
        logits,
        xq,
        xsf,
        blocks: BlockExperts,
        shared: SharedBlocks | None = None,
        lamport: MoeTpbLamport | None = None,
    ):
        """The runner reference's arithmetic over this rank's blocks of `renorm_moe_routing_op`'s
        routing, fp32, rounded once; with `shared`, plus `sigmoid(gate logit) * slice`. `lamport`
        is unused here (collective 4-rank sum is `lamport_reference`).
        """
        routed = self._routed(logits, xq, xsf, blocks)
        if shared is None:
            return routed.to(torch.bfloat16)
        scale, part = shared_reference(shared)
        return (routed + scale * part).to(torch.bfloat16)

    @staticmethod
    def _routed(logits, xq, xsf, blocks: BlockExperts):
        g = geometry_of(xq.shape[1], logits.shape[1])
        ids, w = renorm_moe_routing_op(logits, topk=g.top_k, output_dtype=torch.bfloat16)
        T = xq.shape[0]
        nb = g.hidden // 128
        act_in = (
            xq.float().reshape(T, nb, 128) * xsf[:, :T].t().reshape(T, nb, 1).float()
        ).reshape(T, g.hidden)
        out = torch.zeros(T, g.hidden, dtype=torch.float32, device=xq.device)
        experts, _ = block_ids(blocks.rank, g)
        by_expert: dict[int, list[int]] = {}
        for j, e in enumerate(experts):
            by_expert.setdefault(e, []).append(j)
        for e in torch.unique(ids).tolist():
            tok, slot = (ids.long() == e).nonzero(as_tuple=True)
            for j in by_expert.get(e, []):
                w1 = dequantize_block_weight(blocks.w1[j], blocks.s1[j])
                y1 = requantize_1x128(act_in[tok] @ w1.t())
                act = requantize_1x128(torch.nn.functional.silu(y1[:, 128:]) * y1[:, :128])
                w2 = dequantize_block_weight(blocks.w2[j], blocks.s2[j].view(-1, 1))
                out.index_add_(0, tok, (act @ w2.t()) * w[tok, slot].float().unsqueeze(1))
        return out

    def is_valid(
        self,
        logits,
        xq,
        xsf,
        blocks: BlockExperts,
        shared: SharedBlocks | None = None,
        lamport: MoeTpbLamport | None = None,
    ):
        rows = logits.shape[0]
        assert logits.dtype == torch.bfloat16 and logits.is_contiguous(), logits.dtype
        assert logits.dim() == 2 and xq.dim() == 2, (tuple(logits.shape), tuple(xq.shape))
        g = geometry_of(xq.shape[1], logits.shape[1])
        H, B = g.hidden, g.blocks
        assert 1 <= rows <= MAX_ROWS, tuple(logits.shape)
        assert xq.dtype == torch.float8_e4m3fn and tuple(xq.shape) == (rows, H)
        assert xq.is_contiguous()
        assert xsf.dtype == torch.float32 and xsf.shape[0] == H // 128 and xsf.shape[1] >= rows
        assert xsf.stride(1) == 1, "xsf is read as [H / 128, stride] with unit column stride"
        assert tuple(blocks.w1.shape) == (B, 256, H) and blocks.w1.is_contiguous()
        assert tuple(blocks.s1.shape) == (B, 2, H // 128) and blocks.s1.is_contiguous()
        assert tuple(blocks.w2.shape) == (B, H, 128) and blocks.w2.is_contiguous()
        assert tuple(blocks.s2.shape) == (B, H // 128) and blocks.s2.is_contiguous()
        assert 0 <= blocks.rank < RANKS, blocks.rank
        if shared is not None:
            assert 3 <= rows <= MAX_ROWS, rows
            assert shared.x.dtype == torch.bfloat16 and tuple(shared.x.shape) == (rows, H)
            assert shared.x.is_contiguous()
            assert shared.gu.dtype == torch.bfloat16 and tuple(shared.gu.shape) == (
                g.shared_items,
                64,
                H,
            )
            assert shared.gl.dtype == torch.bfloat16 and shared.gl.numel() == H
            assert shared.dn.dtype == torch.bfloat16 and tuple(shared.dn.shape) == (
                g.shared_items,
                H,
                SHARED_ITEM_COLS,
            )
            assert (
                shared.gu.is_contiguous()
                and shared.gl.is_contiguous()
                and shared.dn.is_contiguous()
            )
        if lamport is not None:
            assert lamport.rank == blocks.rank and lamport.hidden == H, (
                lamport.rank,
                lamport.hidden,
            )
            assert rows <= lamport.max_rows, (rows, lamport.max_rows)
            assert len(lamport.peers) == RANKS and all(p and p % 16 == 0 for p in lamport.peers)
            assert (
                lamport.counters.dtype == torch.int32
                and lamport.counters.is_contiguous()
                and lamport.counters.device == logits.device
                and lamport.counters.numel() >= MAX_ROWS * (H // 4)
            )


def shared_reference(shared: SharedBlocks) -> tuple[torch.Tensor, torch.Tensor]:
    """`(sigmoid(gate logit) [T, 1], slice [T, H])` in fp32 with the unfused path's bf16 roundings
    (the gate|up GEMM's outputs, `silu_and_mul_rows`' activation); the slice summed over the ranks
    is the shared expert's output before its bf16 rounding."""
    x = shared.x.float()
    items, _, hidden = shared.gu.shape
    gu = shared.gu.float().reshape(items, 8, 2, 4, hidden)
    gate = gu[:, :, 0].reshape(-1, hidden)
    up = gu[:, :, 1].reshape(-1, hidden)
    g = (x @ gate.t()).to(torch.bfloat16).float()
    u = (x @ up.t()).to(torch.bfloat16).float()
    logit = (x @ shared.gl.float().reshape(hidden, 1)).to(torch.bfloat16).float()
    act = (torch.nn.functional.silu(g) * u).to(torch.bfloat16).float()
    dn = shared.dn.float().permute(1, 0, 2).reshape(hidden, -1)
    return torch.sigmoid(logit), act @ dn.t()


moe_tpb_decode = MoeTpbDecode()
