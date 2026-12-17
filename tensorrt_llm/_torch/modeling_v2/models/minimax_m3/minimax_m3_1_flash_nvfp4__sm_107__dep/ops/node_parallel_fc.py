# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A replicated BF16 linear ``y = x W^T`` (no bias) split by output columns over the 4 ranks of a node under
attention DP, bit for bit ``F.linear(x, W)``.

Every rank holds the whole weight [N, K] and streams all of it for its own few rows. Here, inside a captured,
rank-uniform decode CUDA graph, each rank of the node group (the vocabulary-parallel head's group, its kernels and
barriers)

  1. pushes its m rows into slot ``me`` of every group peer's symmetric row buffer [G x rows, K],
  2. barrier,
  3. multiplies the G x m rows by its column shard ``W[me*N/G:(me+1)*N/G]`` with
     ``mv2_minimax_m3::minimax_m31_fc_shard_gemm`` at a cuBLASLt configuration whose every output element is the
     same sum of the same K-split partials as the replicated GEMM at m rows (found per row count at set-up and
     checked bit for bit on every rank),
  4. pushes row block ``b`` of the result (peer b's rows, its own columns) into peer b's symmetric output [rows, N] at
     column offset ``me*N/G``, then barrier.

The result is a BF16 [m, N] tensor on this rank's own output buffer (offset 0, not a view), valid until the next call:
the caller consumes it before calling again on the same stream. Ordering needs no third barrier, as in the head: a
peer's next push into my row buffer comes after the second barrier (my GEMM has read it), and a peer's next push
into my output comes after the next first barrier, which I reach only after this call's consumers on my stream.

The set-up (:func:`setup`) is a collective of every rank of the default group (each rank calls it once, outside
capture, with the same row counts). Per row count it tries configurations in order (``cfgs``: the given ones, then
the fc's own algorithm at split-K counts 1..48 and three reduction schemes) on two probes (real-scale and 2^+-12
block-scaled rows) until one equals ``F.linear`` bit for bit on every rank; a row count without one is not served.
Callers must call :meth:`NodeParallelFc.run` only where every rank of the group calls it with the same row count in
the same order (a captured attention-DP decode graph): it is a collective.
"""

from __future__ import annotations

import ctypes
import dataclasses
import time
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops

from . import vocab_parallel_head as _vp

#: The fc's cuBLASLt algorithm families tried after the given configurations (ALGO_ID, TILE_ID, SPLITK_NUM,
#: REDUCTION_SCHEME, CTA_SWIZZLING, CUSTOM_OPTION, STAGES_ID, INNER_SHAPE_ID, CLUSTER_SHAPE_ID).
FC_ALGOS = ((66, 393, 22, 2, 0, 1, 35, 0, 3), (66, 414, 8, 2, 0, 1, 35, 0, 3))
_MAX_SPLITK = 48  # capacity: fixed: the split-K counts tried per algorithm


def candidates(first: Sequence[Sequence[int]] = ()) -> Iterable[List[int]]:
    """Configurations in the order set-up tries them: ``first``, then each of ``FC_ALGOS`` at split-K 1.._MAX_SPLITK
    and reduction schemes (its own, 1, 4)."""
    seen = set()
    for c in first:
        if tuple(c) not in seen:
            seen.add(tuple(c))
            yield [int(v) for v in c]
    for base in FC_ALGOS:
        for scheme in (base[3], 1, 4):
            for split in [base[2]] + list(range(1, _MAX_SPLITK + 1)):
                c = list(base)
                c[2], c[3] = split, scheme
                if tuple(c) not in seen:
                    seen.add(tuple(c))
                    yield c


def _probes(rows: int, k: int, device) -> List[torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(131 * rows + 3)
    x = torch.randn(rows, k, generator=g)
    e = torch.randint(-12, 13, (rows, (k + 127) // 128), generator=g).float()
    scaled = x * torch.pow(2.0, e).repeat_interleave(128, dim=1)[:, :k]
    return [x.to(torch.bfloat16).to(device), scaled.to(torch.bfloat16).to(device)]


@dataclass(frozen=True, eq=False)
class NodeParallelFc:
    """The load-time handle (:func:`setup`): this rank's column shard, the symmetric row / output buffers and their
    peer pointers, and the bit-for-bit shard GEMM configuration per served row count. Never changed after set-up."""

    head: Any
    n: int
    k: int
    ns: int
    me: int
    max_rows: int
    cfg: Mapping[int, Tuple[int, ...]]
    weight_ptr: int
    ws: torch.Tensor
    xs: torch.Tensor
    out: torch.Tensor
    hx: Any
    ho: Any
    xs_ptrs: Tuple[int, ...]
    out_ptrs: Tuple[int, ...]
    setup_s: float = 0.0

    def serves(self, weight: torch.Tensor) -> bool:
        return isinstance(weight, torch.Tensor) and weight.data_ptr() == self.weight_ptr

    def takes(self, rows: int) -> bool:
        return rows in self.cfg


def _collective_fc(x: torch.Tensor, h: NodeParallelFc) -> torch.Tensor:
    m = int(x.shape[0])
    if not x.is_contiguous() or x.data_ptr() % 16:
        x = x.contiguous().clone()
    dev = x.device
    g = _vp.GROUP
    n16 = m * h.k // 8
    gx = min(max(1, -(-n16 // (_vp._THREADS * _vp._PUSH_VPT))), 4096)
    _vp._launch(
        h.head.kern["m31_vp_push"],
        (gx, g, 1),
        [_vp._ptr(x)]
        + [(ctypes.c_void_p(p), ctypes.c_void_p) for p in h.xs_ptrs]
        + [
            (ctypes.c_longlong(n16), ctypes.c_longlong),
            (ctypes.c_longlong(h.me * n16), ctypes.c_longlong),
        ],
        dev,
    )
    h.head._barrier(h.hx)
    y = family_ops().minimax_m31_fc_shard_gemm(h.xs[: g * m], h.ws, list(h.cfg[m]))
    vs16 = h.ns // 8
    gx = max(1, -(-vs16 // (_vp._THREADS * _vp._PULL_VPT)))
    _vp._launch(
        h.head.kern["m31_vp_pushout"],
        (gx, g, m),
        [_vp._ptr(y)]
        + [(ctypes.c_void_p(p), ctypes.c_void_p) for p in h.out_ptrs]
        + [
            (ctypes.c_int(m), ctypes.c_int),
            (ctypes.c_int(h.me * vs16), ctypes.c_int),
            (ctypes.c_int(vs16), ctypes.c_int),
            (ctypes.c_int(h.n // 8), ctypes.c_int),
        ],
        dev,
    )
    h.head._barrier(h.ho)
    return torch.empty(0, dtype=torch.bfloat16, device=dev).set_(
        h.out.untyped_storage(), 0, (m, h.n), (h.n, 1)
    )


class M31NodeParallelFc(OpWrapper):
    """``F.linear(x, weight)`` (BF16, no bias) for this rank's rows ``x`` [m, K]. With a set-up ``handle`` that serves
    ``weight`` at ``m`` rows it runs the node collective of the module docstring (every rank of the group must call it
    with the same row count in the same order: a captured attention-DP decode graph) and returns a view of the handle's
    output buffer, valid until the next call; otherwise the replicated ``F.linear``. Bit for bit ``F.linear`` either
    way (set-up keeps only configurations that are)."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="8 rows a rank (one request of the K=7 drafter): the smallest served count",
            spec=dict(rows=8),
        ),
        Cell(why="32 rows a rank, the top of the served band", spec=dict(rows=32)),
        Cell(
            why="a row count without a configuration: the replicated F.linear fallback",
            spec=dict(rows=5),
        ),
    )
    note = """
    A 4-rank collective: the test runs every cell on 4 GPUs of one node, eager and replayed from a CUDA graph, and
    compares bit for bit with `reference` on adversarial (2^+-12 block-scaled) rows.
    """

    def __call__(self, x, weight, handle):
        if handle is not None and handle.serves(weight) and handle.takes(int(x.shape[0])):
            return _collective_fc(x, handle)
        return F.linear(x, weight)

    def reference(self, x, weight, handle):
        """``F.linear(x, weight)``; ``handle`` is ignored."""
        return F.linear(x, weight)


m31_node_parallel_fc = M31NodeParallelFc()


def local_decline_reason(weight, head) -> Optional[str]:
    """Why this rank cannot take part (rank-local facts; agreed across ranks by :func:`setup`), or None."""
    if head is None:
        return "the vocabulary-parallel head is not engaged"
    if getattr(family_ops(), "minimax_m31_fc_shard_gemm", None) is None:
        return "mv2_minimax_m3::minimax_m31_fc_shard_gemm is not built"
    if not isinstance(weight, torch.Tensor) or weight.dim() != 2 or not weight.is_cuda:
        return "no 2-D CUDA weight"
    if weight.dtype != torch.bfloat16 or not weight.is_contiguous():
        return f"weight {weight.dtype} contiguous {weight.is_contiguous()} (a contiguous BF16 weight needed)"
    n, k = (int(s) for s in weight.shape)
    if n % (8 * _vp.GROUP) or k % 8:
        return f"weight [{n}, {k}] (outputs a multiple of {8 * _vp.GROUP}, inputs a multiple of 8 needed)"
    return None


@torch.no_grad()
def setup(
    weight: torch.Tensor,
    head,
    rows: Sequence[int],
    reference: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    cfgs: Optional[Dict[int, Sequence[Sequence[int]]]] = None,
) -> Tuple[Optional[NodeParallelFc], str]:
    """Collective set-up over the default torch.distributed group (every rank calls it once, outside capture, with
    the same ``rows``). ``head`` is this rank's engaged vocabulary-parallel head state (its group, kernels and
    barriers) or None. ``reference(x)`` is the replicated linear the path must equal bit for bit (default
    ``F.linear(x, weight)``). ``cfgs``: per row count, configurations tried first. Returns (state, log text); state
    is None on every rank when any rank declines or no row count has a bit-for-bit configuration."""
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem

    start = time.time()
    if isinstance(weight, torch.Tensor):
        weight = weight.detach()
    if not (dist.is_available() and dist.is_initialized()):
        return None, "torch.distributed is not initialized"
    device = torch.device("cuda", torch.cuda.current_device())
    reason = local_decline_reason(weight, head)
    flag = torch.tensor([0 if reason is None else 1], device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    if int(flag.item()):
        return None, f"declined ({reason or 'another rank declined'})"
    g = _vp.GROUP
    n, k = (int(v) for v in weight.shape)
    ns, me = n // g, head.me
    max_rows = max(int(r) for r in rows)
    ws = weight[me * ns : (me + 1) * ns]
    xs = symm_mem.empty((g * max_rows, k), dtype=torch.bfloat16, device=device)
    out = symm_mem.empty((max_rows, n), dtype=torch.bfloat16, device=device)
    xs.zero_()
    out.zero_()
    hx = symm_mem.rendezvous(xs, head.gname)
    ho = symm_mem.rendezvous(out, head.gname)
    xs_ptrs = tuple(
        hx.get_buffer(j, (g * max_rows, k), torch.bfloat16).data_ptr() for j in range(g)
    )
    out_ptrs = tuple(ho.get_buffer(j, (max_rows, n), torch.bfloat16).data_ptr() for j in range(g))
    op = family_ops().minimax_m31_fc_shard_gemm
    ref_fn = reference if reference is not None else (lambda t: F.linear(t, weight))
    found: Dict[int, Tuple[int, ...]] = {}
    for m in sorted({int(r) for r in rows}):
        probes = _probes(g * m, k, device)
        refs = [
            torch.cat([ref_fn(p[b * m : (b + 1) * m]) for b in range(g)])[
                :, me * ns : (me + 1) * ns
            ]
            for p in probes
        ]
        # A configuration is served only where it is bit for bit on both probes on every rank (MIN all-reduce below);
        # a row count where none is keeps the replicated fc.
        cands = list(candidates((cfgs or {}).get(m, ())))
        ok = torch.zeros(len(cands), dtype=torch.int32, device=device)
        for i, c in enumerate(cands):
            good = True
            for p, r in zip(probes, refs):
                try:
                    y = op(p, ws, c)
                except RuntimeError:
                    good = False
                    break
                if not torch.equal(y.view(torch.int16), r.view(torch.int16)):
                    good = False
                    break
            ok[i] = int(good)
        dist.all_reduce(ok, op=dist.ReduceOp.MIN)
        hit = [c for c, v in zip(cands, ok.tolist()) if v]
        if hit:
            found[m] = tuple(hit[0])
    s = NodeParallelFc(
        head=head,
        n=n,
        k=k,
        ns=ns,
        me=me,
        max_rows=max_rows,
        cfg=MappingProxyType(found),
        weight_ptr=weight.data_ptr(),
        ws=ws,
        xs=xs,
        out=out,
        hx=hx,
        ho=ho,
        xs_ptrs=xs_ptrs,
        out_ptrs=out_ptrs,
    )
    # Eager self-test of the collective path on the real weight, every rank with the same rows in lockstep.
    mism = torch.zeros(1, dtype=torch.int64, device=device)
    gen = torch.Generator(device=device).manual_seed(20261122 + dist.get_rank())
    for m in sorted(found):
        x = torch.randn((m, s.k), generator=gen, device=device).to(torch.bfloat16)
        mism += (_collective_fc(x, s).view(torch.int16) != ref_fn(x).view(torch.int16)).sum()
    dist.all_reduce(mism, op=dist.ReduceOp.SUM)
    torch.cuda.synchronize(device)
    s = dataclasses.replace(
        s, setup_s=time.time() - start, cfg=MappingProxyType({} if int(mism.item()) else found)
    )
    asked = sorted({int(r) for r in rows})
    missing = [m for m in asked if m not in s.cfg]
    text = (
        f"column shard [{s.me * s.ns}, {(s.me + 1) * s.ns}) of {s.n} over group {head.group}; row counts with a "
        f"bit-for-bit configuration {sorted(s.cfg)} of {asked}; configurations {dict(sorted(s.cfg.items()))}; "
        f"eager self-test {int(mism.item())} mismatched outputs; set-up {s.setup_s:.1f} s"
        + (
            f"; no bit-for-bit configuration on every rank at rows {missing}: the replicated fc there"
            if missing
            else ""
        )
        + (
            "; the eager self-test mismatched: the replicated fc everywhere"
            if int(mism.item())
            else ""
        )
    )
    return (s if s.cfg else None), text
