# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 routed experts that publish, on 8 GPUs.

Two chains on the same inputs, compared bit for bit on every rank:

* rows: the CuTe DSL W4A8 expert GEMMs (``k31_w4a8_moe_gemm``) on routing tables in the order of
  the TRTLLM-Gen runner's sort, then the one-kernel MoE tail, which waits for the experts and does
  the top-16 sum of their rows itself;
* published: the routing tables of ``k31_w4a8_route``, the shared expert's partial sent by
  ``push_shared`` (before the experts or behind FC2), FC2 with ``publish`` (the top-16 sum and the
  multicast of this rank's latent fragment in its epilogue), then the published launch of the
  one-kernel tail.

Eager for 1 to 8 tokens, and as a replayed CUDA graph. After every published step the experts'
output buffer must hold the empty marker again.

A tail built for published steps of up to 32 tokens (``KIMI_K3_FUSED_MOE_TAIL_PUBLISHED_MAX_M``: several
8-token MMA groups, several lines per epilogue warp of FC2, several routing tiles for an expert that more
than 8 tokens pick) must return, for every token, the bits of the first chain run on the step's tokens 8 at
a time.

``one_launch``: FC1 and FC2 of the published chain are one launch (``k31_w4a8_moe_fc12``), with the same bits.

``early_tail``: the one launch releases the tail before it publishes (``release_before_publish``), with the
same bits.

``layout``: how the 8 ranks hold the routed experts (``LAYOUTS``).
"""

import os
import pickle
import sys
import traceback

import cloudpickle
import pytest
import torch
from mpi4py import MPI

import tensorrt_llm
from tensorrt_llm.mapping import Mapping

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)

pytestmark = pytest.mark.threadleak(enabled=False)

HIDDEN, LATENT, EPS, TOP_K = 7168, 3584, 1e-6, 16
NUM_EXPERTS, TILE = 896, 8
# The routed experts on 8 ranks, (local experts, local intermediate size). MoE TP4 x EP2: every rank holds half
# of the 896 experts. MoE TP8 x EP1: every rank holds an eighth of every expert.
LAYOUTS = {"tp4_ep2": (448, 768), "tp8_ep1": (896, 384)}
GATE_CAP, LINEAR_CAP = 4.0, 25.0
EMPTY = -0x80000000  # the Lamport marker of the experts' output words between launches
ROUNDS = 3


def _mxfp8_quant(v):
    """``mxfp8_quantize``'s arithmetic on FP32 ``[N, K]``: (E4M3 ``[N, K]``, UE8M0 ``[N, K / 32]``)."""
    n, k = v.shape
    blk = v.reshape(n, k // 32, 32)
    amax = blk.abs().amax(-1)
    sf = amax * torch.tensor(1.0 / 448.0, dtype=torch.float32, device=v.device)
    bits = sf.view(torch.int32)
    ex = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    sub = torch.where(mant > 0x400000, torch.ones_like(ex), torch.zeros_like(ex))
    eb = torch.where(ex == 0, sub, ex + (mant != 0).to(torch.int32)).clamp(max=254)
    sb = (254 - eb) << 23
    sb = torch.where(eb == 254, torch.full_like(sb, 0x00400000), sb)
    sb = torch.where(eb == 0, torch.full_like(sb, 0x3F800000), sb)
    sb = torch.where(amax == 0, torch.zeros_like(sb), sb)
    q = (blk * sb.view(torch.float32)[..., None]).clamp(-448.0, 448.0)
    return q.to(torch.float8_e4m3fn).reshape(n, k), eb.to(torch.uint8)


def _runner_order_tables(ids, offset, local):
    """Routing tables of one rank in the order of the TRTLLM-Gen runner's sort (ascending local
    experts), built on the host: ``(e2p [M * 16], p2t, tile_expert, tile_limit, num_tiles [1])``."""
    m = ids.shape[0]
    max_tiles = m * TOP_K
    loc = ids.long() - offset
    own = (loc >= 0) & (loc < local)
    e2p = torch.full((m * TOP_K,), -1, dtype=torch.int32)
    p2t = torch.full((max_tiles * TILE,), -1, dtype=torch.int32)
    tile_expert = torch.zeros(max_tiles, dtype=torch.int32)
    tile_limit = torch.zeros(max_tiles, dtype=torch.int32)
    tiles = 0
    for e in sorted(set(loc[own].tolist())):
        tok, slot = (loc == e).nonzero(as_tuple=True)
        for j in range(len(tok)):  # a row picks an expert at most once: up to 8 rows, one tile
            e2p[int(tok[j]) * TOP_K + int(slot[j])] = tiles * TILE + j
            p2t[tiles * TILE + j] = int(tok[j])
        tile_expert[tiles] = e
        tile_limit[tiles] = tiles * TILE + len(tok)
        tiles += 1
    return e2p, p2t, tile_expert, tile_limit, torch.tensor([tiles], dtype=torch.int32)


def _case(m, seed, rank, pool=NUM_EXPERTS, local=NUM_EXPERTS // 2):
    """Token inputs, top-16 ids and weights (the same on every rank) and this rank's shared partial.
    ``pool``: the tokens pick among that many experts, spread evenly over the groups of ``local`` experts a
    rank holds (a small pool: experts that more than 8 tokens pick)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(m, LATENT, generator=g) * 2
    ids = torch.argsort(torch.rand(m, pool, generator=g), dim=1)[:, :TOP_K]
    if pool < NUM_EXPERTS:
        groups = NUM_EXPERTS // local
        ids = (ids % groups) * local + ids // groups
    ids = ids.to(torch.int32)
    weights = torch.rand(m, TOP_K, generator=g) + 0.5
    weights = (weights / weights.sum(1, keepdim=True)).to(torch.bfloat16)
    g_rank = torch.Generator().manual_seed(seed * 131 + rank)
    shared = (torch.randn(m, HIDDEN, generator=g_rank) * 0.05).to(torch.bfloat16)
    return x, ids.contiguous(), weights.contiguous(), shared


class _Chain:
    """One rank's operands and the two chains of a step of up to ``max_rows`` tokens."""

    def __init__(
        self,
        rank,
        tail,
        gamma,
        up_weight,
        max_rows=8,
        one_launch=False,
        layout="tp4_ep2",
        early_tail=False,
    ):
        from tensorrt_llm._torch.moe.kernels.blackwell import (
            k31_w4a8_moe_fc12,
            k31_w4a8_moe_gemm,
            k31_w4a8_route,
        )

        self.gemm, self.route = k31_w4a8_moe_gemm, k31_w4a8_route
        self.fc12, self.one_launch = k31_w4a8_moe_fc12, one_launch
        self.early_tail = early_tail
        self.tail, self.gamma, self.up_weight = tail, gamma, up_weight
        local, inter = LAYOUTS[layout]
        self.rank, self.max_rows, self.local = rank, max_rows, local
        self.offset = (rank % (NUM_EXPERTS // local)) * local
        dev = torch.device("cuda")
        g = torch.Generator(device=dev).manual_seed(77 + rank)

        def packed(*shape):
            return torch.randint(0, 256, shape, generator=g, device=dev, dtype=torch.uint8)

        def scales(*shape):
            return torch.randint(118, 124, shape, generator=g, device=dev, dtype=torch.uint8)

        self.w1, self.w1_sf = (
            packed(local, 2 * inter, LATENT // 2),
            scales(local, 2 * inter, LATENT // 32),
        )
        self.w2, self.w2_sf = packed(local, LATENT, inter // 2), scales(local, LATENT, inter // 32)
        # 8 rows x 16 experts: at most 128 tiles of 8 rows; fewer tiles than picks for more rows.
        tiles = k31_w4a8_route.buffer_tiles(max_rows, local)
        rows = tiles * TILE
        self.h = torch.empty(rows, inter, dtype=torch.float8_e4m3fn, device=dev)
        self.h_sf = torch.empty(rows, inter // 32, dtype=torch.uint8, device=dev)
        self.y_rows = torch.empty(rows, LATENT, dtype=torch.bfloat16, device=dev)
        self.y_published = torch.empty(rows, LATENT, dtype=torch.bfloat16, device=dev)
        self.y_published.view(torch.int32).fill_(EMPTY)
        self.workspace = torch.zeros(
            k31_w4a8_moe_gemm.workspace_bytes(tiles, inter, LATENT, TILE),
            dtype=torch.uint8,
            device=dev,
        )

    def load(self, m, seed, pool=NUM_EXPERTS):
        x, ids, weights, shared = _case(m, seed, self.rank, pool, self.local)
        self.m, self.ids = m, ids.cuda()
        self.xq, self.xsf = _mxfp8_quant(x.cuda())
        self.weights, self.shared = weights.cuda(), shared.cuda()
        # The host tables hold one tile per expert: ``rows`` builds them for 8 tokens at a time.
        self.runner_tables = None
        if m <= 8:
            tables = _runner_order_tables(ids, self.offset, self.local)
            self.runner_tables = [t.cuda() for t in tables]

    def experts(self, publish):
        from tensorrt_llm._torch.modules.kimi_k3_moe_tail import UnfinalizedRoutedOutput

        if publish:
            # As the model does: the routing tables from the kernel (FC1 waits for it).
            e2p, p2t, tile_expert, tile_limit, num_tiles = self.route.route_tables(
                self.ids, self.offset, self.local, self.max_rows
            )
        else:
            e2p, p2t, tile_expert, tile_limit, num_tiles = self.runner_tables
        common = dict(
            n_tile=TILE,
            max_tiles=tile_expert.shape[0],
            gate_cap=GATE_CAP,
            linear_cap=LINEAR_CAP,
        )
        tables = (tile_expert, tile_limit, p2t, num_tiles, self.workspace)
        y = self.y_published if publish else self.y_rows
        target = None
        if publish:
            target = dict(
                self.tail.publish_target(self.m), e2p=e2p, weights=self.weights, rows=self.m
            )
        if publish and self.one_launch:
            self.fc12.run_w4a8_moe_fc12(
                self.w1, self.w1_sf, self.w2, self.w2_sf, self.xq, self.xsf, self.h, self.h_sf, y, *tables,
                publish=target, release_before_publish=self.early_tail, **common,
            )  # fmt: skip
        else:
            self.gemm.run_w4a8_moe(
                self.w1, self.w1_sf, None, None, self.xq, self.xsf, self.h, self.h_sf, None, *tables,
                early_release=True, **common,
            )  # fmt: skip
            self.gemm.run_w4a8_moe(
                None, None, self.w2, self.w2_sf, None, None, self.h, self.h_sf, y, *tables,
                early_weights=True, publish=target, **common,
            )  # fmt: skip
        return UnfinalizedRoutedOutput(y, self.weights, e2p.view(self.m, TOP_K), published=publish)

    def run(self, publish, push_first=True):
        """One step. The shared expert's partial of a published step goes out either before the
        routed experts (``push_first``: the model's shared branch runs beside them on its own
        stream) or behind FC2 on the same stream (the model's order without a second stream)."""
        if publish and push_first:
            self.tail.push_shared(self.shared)
        routed = self.experts(publish)
        if publish and not push_first:
            self.tail.push_shared(self.shared)
        return self.tail(routed, self.shared, self.gamma, self.up_weight)

    def rows(self):
        """The step's output from the first chain (the tail sums the rows itself), 8 tokens at a time."""
        step = (self.m, self.ids, self.xq, self.xsf, self.weights, self.shared, self.runner_tables)
        outputs = []
        for start in range(0, step[0], 8):
            part = slice(start, min(start + 8, step[0]))
            self.m = part.stop - part.start
            self.ids, self.xq, self.xsf, self.weights, self.shared = (
                t[part].contiguous() for t in step[1:6]
            )
            tables = _runner_order_tables(self.ids.cpu(), self.offset, self.local)
            self.runner_tables = [t.cuda() for t in tables]
            outputs.append(self.run(False).clone())
        self.m, self.ids, self.xq, self.xsf, self.weights, self.shared, self.runner_tables = step
        return torch.cat(outputs)

    def armed(self):
        torch.cuda.synchronize()
        return bool((self.y_published.view(torch.int32) == EMPTY).all())


@torch.inference_mode()
def _published_chain(
    tp_size: int,
    gamma,
    up_weight,
    max_rows: int = 8,
    one_launch: bool = False,
    layout: str = "tp4_ep2",
    early_tail: bool = False,
):
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank % torch.cuda.device_count())
    # Read when the tail is built, which this process does below for the first time.
    os.environ["KIMI_K3_FUSED_MOE_TAIL_PUBLISHED"] = "1"
    os.environ.pop("KIMI_K3_FUSED_MOE_TAIL_PUBLISHED_MAX_M", None)
    if max_rows > 8:
        os.environ["KIMI_K3_FUSED_MOE_TAIL_PUBLISHED_MAX_M"] = str(max_rows)
    comm = MPI.COMM_WORLD
    try:
        from tensorrt_llm._torch.modules.kimi_k3_moe_tail import KimiK3LatentMoETail

        mapping = Mapping(
            world_size=tp_size, tp_size=tp_size, rank=rank, gpus_per_node=torch.cuda.device_count()
        )
        # The epsilon is part of the tail's key: a tail for more rows is another one than the 8-row tail.
        eps = EPS if max_rows == 8 else 2 * EPS
        tail = KimiK3LatentMoETail.get(mapping, hidden_size=HIDDEN, latent_size=LATENT, rms_eps=eps)
        counts = [m for m in range(1, max_rows + 5) if tail.publish_target(m) is not None]
        assert counts == list(range(1, max_rows + 1)), (
            f"published steps are built for {counts} tokens"
        )
        chain = _Chain(
            rank, tail, gamma.cuda(), up_weight.cuda(), max_rows, one_launch, layout, early_tail
        )
        if max_rows > 8:
            # One and two tokens, full and partial MMA groups, every routing tile.
            counts = [1, 2, 6, 8, 9, 12, 16, 17, 18, 23, 24, 25, 30, 31, 32]
            counts = [m for m in counts if m <= max_rows]

        def same(a, b):
            return torch.equal(a.view(torch.int16), b.view(torch.int16))

        for it in range(ROUNDS):
            for m in counts:
                chain.load(m, 1000 * it + m)
                rows = chain.rows()
                published = chain.run(True, push_first=it % 2 == 0).clone()
                assert chain.armed(), f"rank {rank}: rows left in the published buffer ({m} tokens)"
                assert same(published, rows), f"rank {rank}: {m} tokens, round {it}"
                # Every launch leaves the experts' workspace zero.
                assert not bool(chain.workspace.any()), f"rank {rank}: workspace after {m} tokens"

        if max_rows > 8:
            # Small expert pools, experts with several tiles. 16 experts: every token picks each of them, so an
            # expert has a tile per 8 tokens (2, 3 and 4 tiles). 32 and 48 experts: a mix of 1 to 3 tiles.
            pools = [(16, m) for m in (9, 16, 17, 24, 25, max_rows)]
            pools += [(32, m) for m in (18, 24, max_rows)] + [(48, m) for m in (24, max_rows)]
            for pool, m in pools:
                if m > max_rows:
                    continue
                chain.load(m, 5000 + 100 * pool + m, pool=pool)
                rows = chain.rows()
                published = chain.run(True, push_first=pool != 32).clone()
                assert chain.armed(), f"rank {rank}: rows left in the published buffer ({m} tokens)"
                assert same(published, rows), f"rank {rank}: {m} tokens of a pool of {pool} experts"

        # One published step as a CUDA graph, replayed on every rank.
        graphs = ((6, True), (8, False))
        if max_rows > 8:
            graphs = ((6, True), (12, False), (18, True), (min(max_rows, 30), False))
        for m, push_first in graphs:
            chain.load(m, 9)
            rows = chain.rows()
            chain.run(True, push_first)
            torch.cuda.synchronize()
            comm.Barrier()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = chain.run(True, push_first)
            comm.Barrier()
            for _ in range(3):
                graph.replay()
                assert chain.armed()
                assert same(out, rows), f"rank {rank}: {m} tokens, replayed graph"
                comm.Barrier()
            del graph
    except Exception:
        traceback.print_exc()
        raise
    return True


def _published_tail_available() -> bool:
    """Whether the one-kernel tail is built here (8 SM10x GPUs; on by default on SM103)."""
    if torch.cuda.device_count() < 8 or torch.cuda.get_device_capability()[0] != 10:
        return False
    from tensorrt_llm._torch.modules.kimi_k3_moe_tail.latent_moe_tail import (
        fused_tail_wave_requested,
    )

    return fused_tail_wave_requested(8, HIDDEN, LATENT, torch.device("cuda", 0))


@pytest.mark.skipif(
    not _published_tail_available(),
    reason="needs 8 SM10x GPUs with NVLink multicast and the one-kernel MoE tail "
    "(the default on SM103; KIMI_K3_FUSED_MOE_TAIL_WAVE=1 elsewhere)",
)
@pytest.mark.parametrize("mpi_pool_executor", [8], indirect=True)
@pytest.mark.parametrize("max_rows, layout", [(8, "tp4_ep2"), (32, "tp4_ep2"), (32, "tp8_ep1")])
@pytest.mark.parametrize("one_launch, early_tail", [(False, False), (True, False), (True, True)])
def test_k31_published_experts_match_the_tail_that_sums_the_rows(
    mpi_pool_executor, one_launch, early_tail, max_rows, layout
):
    tp_size = mpi_pool_executor.num_workers
    torch.manual_seed(0)
    gamma = (1.0 + 0.1 * torch.randn(LATENT)).to(torch.bfloat16)
    up_weight = (torch.randn(HIDDEN, LATENT) * 0.02).to(torch.bfloat16)
    results = mpi_pool_executor.map(
        _published_chain,
        *zip(*[(tp_size, gamma, up_weight, max_rows, one_launch, layout, early_tail)] * tp_size),
    )
    assert all(results)
