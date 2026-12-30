# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU certification matrix for the sm_107 dep target's MoE collectives:
`lamport_moe_dispatch`, `lamport_moe_combine`, `allgather_list`, `a2a_moe_dispatch` and
`a2a_moe_combine`.

Not a pytest module; the collected entry point is `test_modeling_v2_moe_comm.py`.
Only torch and the standard library are imported at module scope.
"""

from __future__ import annotations

import faulthandler
import os
import shutil
import signal
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List

import torch

_MPI_WORKER_FLAG = "--mpi-rank-worker"
MPI_DEADLINE_S = 1200
WORLD_SIZE = 4
HIDDEN = 6144
TOPK = 4
REPLAYS = 2
EXPERTS = 128
A2A_ROWS = 16384

RANK = 0
WORLD = 1
NODES = 1
GROUP: List[int] = []
MPI_COMM: Any = None
WS: Any = None
dispatch: Any = None
use_sparse_cute: Any = None
combine: Any = None
gather_list: Any = None
A2A: Any = None
a2a_dispatch: Any = None
a2a_combine: Any = None
a2a_payload: Any = None
unified_dispatch: Any = None
unified_combine: Any = None
unified_payload: Any = None
COMM_HANDLE_CLS: Any = None
DRIVEN: Dict[str, int] = {}


def _gen(seed: int, rank: int) -> torch.Generator:
    return torch.Generator(device="cuda").manual_seed(seed * 7919 + rank)


def _dispatch_inputs(n: int, seed: int, rank: int, bits: bool = False):
    g = _gen(seed, rank)
    codes = torch.randint(0, 256, (n, HIDDEN // 2), dtype=torch.uint8, device="cuda", generator=g)
    if bits:
        words = torch.arange(n * HIDDEN // 4, device="cuda", dtype=torch.int64) + rank * 4099
        codes.view(torch.int16).view(-1)[:] = (words % 65536 - 32768).to(torch.int16)
    scales = torch.randint(
        0, 0x7F, (n * HIDDEN // 16,), dtype=torch.uint8, device="cuda", generator=g
    )
    ids = torch.randint(-1, 128, (n, TOPK), dtype=torch.int32, device="cuda", generator=g)
    weights = torch.rand((n, TOPK), device="cuda", generator=g).to(torch.bfloat16)
    return codes, scales, ids, weights


def _combine_inputs(
    counts, seed: int, rank: int, bits: bool = False, *, exact_partial: bool = False
):
    g = _gen(seed, rank)
    total, n = sum(counts), counts[rank]
    if exact_partial:
        # Exact multiples of 1/8 with |k| <= 15: every partial sum across up to 8 ranks reaches
        # |k| <= 120 <= 255 and is exact in bf16 in every reduction order (matches
        # `_reducescatter_op_matrix._block`), isolating collective correctness from bf16 vs fp32
        # summation order.
        raw = torch.randint(-15, 16, (total, HIDDEN), device="cuda", dtype=torch.int32, generator=g)
        partial = (raw.float() / 8.0).to(torch.bfloat16)
    else:
        partial = (torch.randn((total, HIDDEN), device="cuda", generator=g) * 0.3).to(
            torch.bfloat16
        )
    if bits:
        words = torch.arange(total * HIDDEN, device="cuda", dtype=torch.int64) + rank * 7
        partial.view(torch.int16).view(-1)[:] = (words % 65536 - 32768).to(torch.int16)
    shared = (torch.randn((n, HIDDEN), device="cuda", generator=g) * 0.3).to(torch.bfloat16)
    residual = (torch.randn((n, HIDDEN), device="cuda", generator=g) * 4).to(torch.bfloat16)
    return partial, shared, residual


def _norm_weight(seed: int) -> torch.Tensor:
    return (1 + 0.1 * torch.randn(HIDDEN, device="cuda", generator=_gen(seed, 99))).to(
        torch.bfloat16
    )


def _bitwise(out: torch.Tensor, ref: torch.Tensor, where: str) -> None:
    assert out.shape == ref.shape and out.dtype == ref.dtype, (where, out.shape, ref.shape)
    a, b = out.contiguous().view(torch.uint8), ref.contiguous().view(torch.uint8)
    assert torch.equal(a, b), f"{where}: {(a != b).sum().item()} bytes differ"


def _bf16_ordered_i32(t: torch.Tensor) -> torch.Tensor:
    """Map BF16 sign-magnitude bit patterns to monotonic int32 (+0.0 and -0.0 both map to 0x8000)."""
    u = t.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    return torch.where((u & 0x8000) != 0, 0x8000 - (u & 0x7FFF), u + 0x8000)


def _within_one_ulp(out: torch.Tensor, ref: torch.Tensor, where: str) -> None:
    diff = (_bf16_ordered_i32(out) - _bf16_ordered_i32(ref)).abs()
    max_ulp = int(diff.max().item()) if diff.numel() else 0
    if max_ulp > 1:
        idx = int(diff.view(-1).argmax().item())
        max_abs = float((out.float() - ref.float()).abs().max().item())
        o_val = float(out.contiguous().view(-1)[idx].float().item())
        r_val = float(ref.contiguous().view(-1)[idx].float().item())
        raise AssertionError(
            f"{where}: max bf16 ULP diff {max_ulp}, max abs diff {max_abs:.6g}, "
            f"worst pair (out={o_val:.6g}, ref={r_val:.6g}) at flat idx {idx}"
        )


def _cells(entry_obj):
    return [c for c in entry_obj.CELLS if c.spec["world_size"] == WORLD]


def _check_dispatch(counts, seed: int, bits: bool = False, local_experts: int = 0) -> None:
    mine = _dispatch_inputs(counts[RANK], seed, RANK, bits=bits)
    got = dispatch(*mine, counts, WS, local_experts=local_experts)
    every = [_dispatch_inputs(counts[r], seed, r, bits=bits) for r in range(WORLD)]
    ref = dispatch.reference(every, counts, WS, local_experts=local_experts)
    if use_sparse_cute is not None and use_sparse_cute(counts, WS, local_experts):
        # Sparse dispatch masks non-hit remote rows' ids to -1 and only unpacks payloads on hits.
        _bitwise(got[2], ref[2], f"lamport_moe_dispatch sparse ids {counts}")
        lo = RANK * local_experts
        hi = lo + local_experts
        hits = ((ref[2] >= lo) & (ref[2] < hi)).any(dim=1)
        if bool(hits.any()):
            _bitwise(got[0][hits], ref[0][hits], f"lamport_moe_dispatch sparse codes {counts}")
            s_cols = HIDDEN // 16
            _bitwise(
                got[1].view(-1, s_cols)[hits],
                ref[1].view(-1, s_cols)[hits],
                f"lamport_moe_dispatch sparse scales {counts}",
            )
            _bitwise(got[3][hits], ref[3][hits], f"lamport_moe_dispatch sparse weights {counts}")
    else:
        for o, r in zip(got, ref):
            _bitwise(o, r, f"lamport_moe_dispatch {counts}")


def _check_combine(
    counts,
    seed: int,
    *,
    norm: bool,
    bits: bool = False,
    local_experts: int = 0,
) -> None:
    partial, shared, residual = _combine_inputs(counts, seed, RANK, bits=bits)
    w = _norm_weight(seed) if norm else None
    res_in = residual.clone() if norm else None
    sparse_ids = None
    if local_experts > 0:
        per_rank_ids = [_dispatch_inputs(counts[r], seed, r)[2] for r in range(WORLD)]
        sparse_ids = torch.cat(per_rank_ids, dim=0)
    out = combine(
        partial,
        shared,
        residual if norm else None,
        w,
        1e-5,
        counts,
        WS,
        sparse_ids=sparse_ids,
        local_experts=local_experts,
    )
    partials = [_combine_inputs(counts, seed, r, bits=bits)[0] for r in range(WORLD)]
    ref, ref_res = combine.reference(
        partials,
        shared,
        res_in,
        w,
        1e-5,
        counts,
        WS,
        sparse_ids=sparse_ids,
        local_experts=local_experts,
    )
    if norm:
        _bitwise(residual, ref_res, f"lamport_moe_combine {counts} residual")
        _within_one_ulp(out, ref, f"lamport_moe_combine {counts} norm")
    else:
        _bitwise(out, ref, f"lamport_moe_combine {counts}")


def check_one_shot_eager_cells() -> None:
    for cell in _cells(dispatch):
        if cell.spec.get("graph"):
            continue
        _check_dispatch(
            cell.spec["counts"],
            cell.seed_base(),
            bits=cell.spec.get("payload") == "bits",
            local_experts=int(cell.spec.get("local_experts", 0)),
        )
        DRIVEN[cell.why] = 1
    # Also exercise tiled multi-round sparse CuTe dispatch explicitly on world=4 (with local_experts=32)
    # via module-level _call_sparse_cute so 4-GPU runs verify sparse PTX, 3-slot rotation, and tiled sync_ack.
    if WORLD == 4:
        from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.comm.lamport_moe_dispatch import (  # noqa: E501
            _call_sparse_cute,
        )

        for sparse_counts in ((64, 64, 64, 64), (600, 513, 32, 0)):
            seed = 7701 + sparse_counts[0]
            mine = _dispatch_inputs(sparse_counts[RANK], seed, RANK, bits=True)
            got = _call_sparse_cute(*mine, sparse_counts, WS, local_experts=32)
            every = [_dispatch_inputs(sparse_counts[r], seed, r, bits=True) for r in range(WORLD)]
            # Build sparse reference directly for world=4 override.
            ref_parts = []
            for parts in zip(*every):
                cat = torch.cat(list(parts), dim=0).clone()
                words = cat.view(torch.int16)
                words.masked_fill_(words == -32768, 0)
                ref_parts.append(cat)
            lo = RANK * 32
            hi = lo + 32
            hits = ((ref_parts[2] >= lo) & (ref_parts[2] < hi)).any(dim=1)
            ref_ids = ref_parts[2].clone()
            ref_ids[~hits] = -1
            _bitwise(got[2], ref_ids, f"w4_direct_sparse_cute ids {sparse_counts}")
            if bool(hits.any()):
                _bitwise(
                    got[0][hits], ref_parts[0][hits], f"w4_direct_sparse_cute codes {sparse_counts}"
                )
                s_cols = HIDDEN // 16
                _bitwise(
                    got[1].view(-1, s_cols)[hits],
                    ref_parts[1].view(-1, s_cols)[hits],
                    f"w4_direct_sparse_cute scales {sparse_counts}",
                )
                _bitwise(
                    got[3][hits],
                    ref_parts[3][hits],
                    f"w4_direct_sparse_cute weights {sparse_counts}",
                )
    for cell in _cells(combine):
        if cell.spec.get("graph"):
            continue
        _check_combine(
            cell.spec["counts"],
            cell.seed_base(),
            norm=cell.spec["norm"],
            bits=cell.spec.get("payload") == "bits",
            local_experts=int(cell.spec.get("local_experts", 0)),
        )
        DRIVEN[cell.why] = 1


def check_one_shot_graph_cells() -> None:
    d_cells = [c for c in _cells(dispatch) if c.spec.get("graph")]
    c_cells = {c.spec["counts"]: c for c in _cells(combine) if c.spec.get("graph")}
    for idx, cell in enumerate(d_cells):
        counts = cell.spec["counts"]
        sites = cell.spec["sites"]
        w = _norm_weight(cell.seed_base())
        d_in = [_dispatch_inputs(counts[RANK], 10 + s, RANK) for s in range(sites)]
        c_in = [_combine_inputs(counts, 10 + s, RANK) for s in range(sites)]
        if idx == 0:
            dispatch(*d_in[0], counts, WS)
            combine(c_in[0][0], c_in[0][1], c_in[0][2].clone(), w, 1e-5, counts, WS)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                d_out = [dispatch(*d_in[s], counts, WS) for s in range(sites)]
                c_out = [
                    combine(c_in[s][0], c_in[s][1], c_in[s][2], w, 1e-5, counts, WS)
                    for s in range(sites)
                ]
        else:
            graph = None
        for r_idx in range(REPLAYS):
            seed = cell.seed_base() + 1000 * (r_idx + 1)
            for s in range(sites):
                for dst, src in zip(d_in[s], _dispatch_inputs(counts[RANK], seed + s, RANK)):
                    dst.copy_(src)
                for dst, src in zip(c_in[s], _combine_inputs(counts, seed + s, RANK)):
                    dst.copy_(src)
            res_in = [c[2].clone() for c in c_in]
            if graph is not None:
                graph.replay()
            else:
                d_out = [dispatch(*d_in[s], counts, WS) for s in range(sites)]
                c_out = [
                    combine(c_in[s][0], c_in[s][1], c_in[s][2], w, 1e-5, counts, WS)
                    for s in range(sites)
                ]
            for s in range(sites):
                every = [_dispatch_inputs(counts[r], seed + s, r) for r in range(WORLD)]
                for o, r in zip(d_out[s], dispatch.reference(every, counts, WS)):
                    _bitwise(o, r, f"graph {counts} site {s} dispatch")
                partials = [_combine_inputs(counts, seed + s, r)[0] for r in range(WORLD)]
                ref, ref_res = combine.reference(
                    partials, c_in[s][1], res_in[s], w, 1e-5, counts, WS
                )
                _bitwise(c_in[s][2], ref_res, f"graph {counts} site {s} residual")
                _within_one_ulp(c_out[s], ref, f"graph {counts} site {s} norm")
        DRIVEN[cell.why] = 1
        DRIVEN[c_cells[counts].why] = 1


def _payload(n: int, seed: int, rank: int, spec) -> List[torch.Tensor]:
    g = _gen(seed, rank)
    out = []
    for trailing, dtype in spec["payload"]:
        if dtype.is_floating_point:
            out.append(torch.randn((n, *trailing), device="cuda", generator=g).to(dtype))
        else:
            info = torch.iinfo(dtype)
            lo, hi = max(info.min, -(2**31)), min(info.max, 2**31 - 1)
            out.append(torch.randint(lo, hi, (n, *trailing), device="cuda", generator=g).to(dtype))
    return out


def check_allgather_list_cells() -> None:
    for cell in _cells(gather_list):
        spec = cell.spec
        counts = spec["counts"]
        sizes = None if len(set(counts)) == 1 else list(counts)
        out = gather_list(_payload(counts[RANK], cell.seed_base(), RANK, spec), sizes, GROUP)
        every = [_payload(counts[r], cell.seed_base(), r, spec) for r in range(WORLD)]
        for i, (o, r) in enumerate(zip(out, gather_list.reference(every, sizes, GROUP))):
            _bitwise(o, r, f"allgather_list {counts} tensor {i}")
        DRIVEN[cell.why] = 1


def _route(n: int, seed: int, rank: int, routing: str) -> torch.Tensor:
    g = _gen(seed + 11, rank)
    per = EXPERTS // WORLD
    if routing == "uniform":
        return torch.rand((n, EXPERTS), device="cuda", generator=g).topk(TOPK, dim=1).indices.int()
    if routing == "spread":
        owners = torch.rand((n, WORLD), device="cuda", generator=g).argsort(dim=1)[:, :TOPK]
        offsets = torch.randint(0, per, (n, TOPK), device="cuda", generator=g)
    else:
        owners = torch.full((n, TOPK), rank if routing == "local" else 0, device="cuda")
        offsets = torch.rand((n, per), device="cuda", generator=g).topk(TOPK, dim=1).indices
    return (owners * per + offsets).int()


def _a2a_inputs(n: int, seed: int, rank: int, routing: str):
    g = _gen(seed, rank)
    codes = torch.randint(0, 256, (n, HIDDEN // 2), dtype=torch.uint8, device="cuda", generator=g)
    row = torch.arange(n, device="cuda")
    for b in range(3):
        codes[:, b] = ((row >> (8 * b)) & 255).to(torch.uint8)
    scales = torch.randint(
        0, 0x7F, (n, HIDDEN // 16), dtype=torch.uint8, device="cuda", generator=g
    )
    weights = torch.rand((n, TOPK), device="cuda", generator=g).to(torch.bfloat16)
    return codes, scales, _route(n, seed, rank, routing), weights


def _row_of(codes: torch.Tensor) -> torch.Tensor:
    return codes[:, 0].long() | (codes[:, 1].long() << 8) | (codes[:, 2].long() << 16)


def _int_partial(rows: torch.Tensor, source: int, p: int) -> torch.Tensor:
    cols = torch.arange(HIDDEN, device="cuda")
    v = (rows[:, None] * 7 + cols[None, :] * 3 + source * 11 + p * 5) % 17 - 8
    return v.to(torch.bfloat16)


def check_a2a_cells() -> None:
    d_cells = {(c.spec["counts"], c.spec["routing"]): c for c in _cells(a2a_dispatch)}
    c_cells = {(c.spec["counts"], c.spec["routing"]): c for c in _cells(a2a_combine)}
    assert d_cells.keys() == c_cells.keys()
    per = EXPERTS // WORLD
    for (counts, routing), cell in d_cells.items():
        seed, rmax = cell.seed_base(), max(counts)
        mine = _a2a_inputs(counts[RANK], seed, RANK, routing)
        got = a2a_dispatch(*mine, counts, A2A)
        every = [_a2a_inputs(counts[r], seed, r, routing) for r in range(WORLD)]
        want = a2a_dispatch.reference(every, RANK, EXPERTS)
        blocks = [t.view(WORLD, rmax, -1) for t in got]
        payload = a2a_payload(counts, HIDDEN, A2A)
        rows_of_block = payload.view(WORLD, rmax, HIDDEN)
        rows_of_block.zero_()
        for r in range(WORLD):
            valid = (blocks[2][r] >= 0).any(dim=1)
            slot = valid.nonzero().squeeze(1)
            rows = _row_of(blocks[0][r, slot])
            order = rows.argsort()
            assert torch.equal(rows[order], _row_of(want[r][0]))
            for name, b, w in zip(("codes", "scales", "ids", "weights"), blocks, want[r]):
                _bitwise(b[r, slot][order], w, f"a2a_moe_dispatch {counts} {routing} r={r} {name}")
            assert bool((blocks[2][r][~valid] == -1).all())
            rows_of_block[r, slot] = _int_partial(rows, r, RANK)
        out = a2a_combine(payload, A2A)
        own = torch.arange(counts[RANK], device="cuda")
        partials = [_int_partial(own, RANK, p) for p in range(WORLD)]
        hits = [((mine[2] >= p * per) & (mine[2] < (p + 1) * per)).any(dim=1) for p in range(WORLD)]
        _bitwise(out, a2a_combine.reference(partials, hits), f"a2a_moe_combine {counts} {routing}")
        DRIVEN[cell.why] = 1
        DRIVEN[c_cells[(counts, routing)].why] = 1


def check_unified_moe_comm_cells() -> None:
    d_cells = {(c.spec["counts"], c.spec["backend"]): c for c in _cells(unified_dispatch)}
    c_cells = {(c.spec["counts"], c.spec["backend"]): c for c in _cells(unified_combine)}
    assert d_cells.keys() == c_cells.keys()
    per = EXPERTS // WORLD
    for (counts, backend), d_cell in d_cells.items():
        c_cell = c_cells[(counts, backend)]
        seed = d_cell.seed_base()
        a2a_obj = A2A if backend == "a2a" else None
        comm = COMM_HANDLE_CLS(
            lamport=WS,
            a2a=a2a_obj,
            dp_group=GROUP,
            dp_pg=None,
            hidden=HIDDEN,
            one_shot_max_rows=d_cell.spec["one_shot_max_rows"],
        )
        if backend == "a2a":
            mine_2d = _a2a_inputs(counts[RANK], seed, RANK, "uniform")
            mine = (mine_2d[0], mine_2d[1].reshape(-1), mine_2d[2], mine_2d[3])
            got = unified_dispatch(*mine, counts, comm)
            payload = unified_payload(counts, comm)
            assert payload is not None
            rmax = max(counts)
            blocks = [t.view(WORLD, rmax, -1) for t in got]
            rows_of_block = payload.view(WORLD, rmax, HIDDEN)
            rows_of_block.zero_()
            for r in range(WORLD):
                valid = (blocks[2][r] >= 0).any(dim=1)
                slot = valid.nonzero().squeeze(1)
                rows = _row_of(blocks[0][r, slot])
                rows_of_block[r, slot] = _int_partial(rows, r, RANK)
            shared = _combine_inputs(counts, seed, RANK)[1]
            out = unified_combine(payload, shared, None, None, 1e-5, counts, comm)
            own = torch.arange(counts[RANK], device="cuda")
            partials = [_int_partial(own, RANK, p) for p in range(WORLD)]
            hits = [
                ((mine[2] >= p * per) & (mine[2] < (p + 1) * per)).any(dim=1) for p in range(WORLD)
            ]
            ref, _ = unified_combine.reference(
                partials, shared, None, None, 1e-5, counts, comm, hits=hits
            )
            _bitwise(out, ref, f"moe_combine a2a {counts}")
        else:
            mine = _dispatch_inputs(counts[RANK], seed, RANK)
            got = unified_dispatch(*mine, counts, comm)
            every = [_dispatch_inputs(counts[r], seed, r) for r in range(WORLD)]
            for o, r in zip(got, unified_dispatch.reference(every, counts, comm)):
                _bitwise(o, r, f"moe_dispatch {backend} {counts}")
            # NCCL reducescatter accumulates across ranks in bf16 (`ncclSum`), whereas
            # `MoeCombine.reference` sums in fp32 and rounds once. Using exact k/8 partial
            # payloads makes every partial sum exact in bf16 across all reduction orders, while
            # `shared` and `residual` remain full random bf16.
            exact_partial = backend == "nccl"
            partial, shared, residual = _combine_inputs(
                counts, seed, RANK, exact_partial=exact_partial
            )
            norm = c_cell.spec["norm"]
            w = _norm_weight(seed) if norm else None
            res_in = residual.clone() if norm else None
            out = unified_combine(
                partial, shared, residual if norm else None, w, 1e-5, counts, comm
            )
            partials = [
                _combine_inputs(counts, seed, r, exact_partial=exact_partial)[0]
                for r in range(WORLD)
            ]
            ref, ref_res = unified_combine.reference(
                partials, shared, res_in, w, 1e-5, counts, comm
            )
            if norm:
                _within_one_ulp(residual, ref_res, f"moe_combine {backend} {counts} residual")
                _within_one_ulp(out, ref, f"moe_combine {backend} {counts} norm")
            else:
                _within_one_ulp(out, ref, f"moe_combine {backend} {counts}")
        DRIVEN[d_cell.why] = 1
        DRIVEN[c_cell.why] = 1


MPI_CHECKS: List[Callable[[], None]] = [
    check_allgather_list_cells,
    check_one_shot_eager_cells,
    check_one_shot_graph_cells,
    check_a2a_cells,
    check_unified_moe_comm_cells,
]


def _validating(entry_obj) -> None:
    cls = type(entry_obj)
    call = cls.__dict__["__call__"]

    def checked(self, *args, **kwargs):
        self.is_valid(*args, **kwargs)
        return call(self, *args, **kwargs)

    cls.__call__ = checked


def _run_one_mpi_rank() -> int:
    global RANK, WORLD, NODES, GROUP, MPI_COMM, WS, dispatch, use_sparse_cute, combine, gather_list
    global A2A, a2a_dispatch, a2a_combine, a2a_payload
    global unified_dispatch, unified_combine, unified_payload, COMM_HANDLE_CLS
    faulthandler.dump_traceback_later(MPI_DEADLINE_S, exit=True)
    RANK = int(os.environ["OMPI_COMM_WORLD_RANK"])
    WORLD = int(os.environ["OMPI_COMM_WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["OMPI_COMM_WORLD_LOCAL_RANK"]))

    from mpi4py import MPI

    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.comm._moe_workspace import (  # noqa: E501
        MoeCommHandle,
        moe_combine_payload,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.comm.a2a_moe_combine import (  # noqa: E501
        a2a_moe_combine,
        a2a_moe_combine_payload,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.comm.a2a_moe_dispatch import (  # noqa: E501
        a2a_moe_dispatch,
        build_moe_alltoall,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.comm.allgather_list import (  # noqa: E501
        allgather_list,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.comm.lamport_moe_combine import (  # noqa: E501
        lamport_moe_combine,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.comm.lamport_moe_dispatch import (  # noqa: E501
        _use_sparse_cute,
        build_moe_comm_workspace,
        lamport_moe_dispatch,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.comm.moe_combine import (  # noqa: E501
        moe_combine,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.comm.moe_dispatch import (  # noqa: E501
        moe_dispatch,
    )
    from tensorrt_llm._utils import mpi_comm
    from tensorrt_llm.mapping import Mapping

    MPI_COMM = mpi_comm()
    NODES = len(set(MPI_COMM.allgather(socket.gethostname())))
    GROUP = list(range(WORLD))
    dispatch, use_sparse_cute, combine, gather_list = (
        lamport_moe_dispatch,
        _use_sparse_cute,
        lamport_moe_combine,
        allgather_list,
    )
    a2a_dispatch, a2a_combine, a2a_payload = (
        a2a_moe_dispatch,
        a2a_moe_combine,
        a2a_moe_combine_payload,
    )
    unified_dispatch, unified_combine, unified_payload = (
        moe_dispatch,
        moe_combine,
        moe_combine_payload,
    )
    COMM_HANDLE_CLS = MoeCommHandle
    for e in (
        dispatch,
        combine,
        gather_list,
        a2a_dispatch,
        a2a_combine,
        unified_dispatch,
        unified_combine,
    ):
        _validating(e)
    WS = build_moe_comm_workspace(HIDDEN, 512, RANK, WORLD)
    if WORLD == 4:
        mapping = Mapping(
            world_size=WORLD, rank=RANK, tp_size=WORLD, moe_ep_size=WORLD, enable_attention_dp=True
        )
        A2A = build_moe_alltoall(mapping, EXPERTS, TOPK, A2A_ROWS, HIDDEN)

    for check in MPI_CHECKS:
        try:
            check()
            torch.cuda.synchronize()
        except BaseException:
            import traceback

            print(f"[mpi rank {RANK}] FAILED {check.__name__}", flush=True)
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(13)
        MPI_COMM.Barrier()
    # Explicitly confirm every op's CELLS at this world size were driven.
    every = [
        c.why
        for cells in (
            lamport_moe_dispatch.CELLS,
            lamport_moe_combine.CELLS,
            allgather_list.CELLS,
            a2a_moe_dispatch.CELLS,
            a2a_moe_combine.CELLS,
            moe_dispatch.CELLS,
            moe_combine.CELLS,
        )
        for c in cells
        if c.spec["world_size"] == WORLD
    ]
    missing = [w for w in every if w not in DRIVEN]
    assert not missing, f"cells not driven: {missing}"
    faulthandler.cancel_dump_traceback_later()
    MPI.Finalize()
    os._exit(0)


def main() -> None:
    mpirun = shutil.which("mpirun")
    assert mpirun is not None, "the ranks are started with mpirun; none on PATH"
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("PMIX_", "PMI_", "OMPI_", "SLURM_", "PRTE_"))
        and k not in ("TLLM_DISABLE_MPI", "MASTER_ADDR", "MASTER_PORT", "RANK", "WORLD_SIZE")
    }
    command = [
        mpirun,
        "-n",
        str(WORLD_SIZE),
        "--oversubscribe",
        "--allow-run-as-root",
        sys.executable,
        str(Path(__file__).resolve()),
        _MPI_WORKER_FLAG,
    ]
    job = subprocess.Popen(command, env=env, start_new_session=True)
    try:
        code = job.wait(timeout=MPI_DEADLINE_S + 60)
    except subprocess.TimeoutExpired:
        os.killpg(job.pid, signal.SIGKILL)
        job.wait()
        raise SystemExit(f"the {WORLD_SIZE}-rank job did not finish (wedged)")
    if code != 0:
        raise SystemExit(f"the {WORLD_SIZE}-rank job failed: mpirun exited {code}")


if __name__ == "__main__":
    if _MPI_WORKER_FLAG in sys.argv:
        _run_one_mpi_rank()
    else:
        main()
