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
"""Kimi K3.1 sharded MoE front (k31_moe_front) against the replicated front it replaces.

The replaced path on every rank: ``dsv3_router_gemm_op`` FP32 router logits, the BF16 latent_down GEMM and
``kimi_k3_noaux_tc_mxfp8_quant`` (top-16 + MXFP8 of the latent). The front sums the same products in another order
(split over ranks and K slices), so the comparison allows last-bit differences of the MXFP8 bytes; the top-16 sets
must match on these inputs, and every rank must return the same bytes (they gather the same head). With the runner
sort, the TRTLLM-Gen MXFP4 runner's routing tables must equal ``k3_route_tail.run_k3_route_runner``'s for the same
top-16 (EP slices of 896 / W and 224 experts). With the shared expert's gate_up rows, the front must return the same
routing / MXFP8 bytes and a SiTU activation within BF16-level error of the separate GEMM + SituAndMul. A CUDA graph
of several calls (both workspace buffers) replayed on new inputs must return what eager calls return. With wide
launches (``TRTLLM_KIMI_K31_SHARDED_MOE_FRONT_WIDE=1``: 17..32 rows in one launch on whole weight tiles, calls of up
to 48 rows) the front must return the bytes of the 16-row launches, also with shared columns that take a fourth
round of the launch's clusters, and the same again with the role clusters by the rows
(``TRTLLM_KIMI_K31_SHARDED_MOE_FRONT_ROLES_BY_ROWS=1``: a 17..24-row launch may get one more GEMV cluster per token
half), a switch that alone changes no launch.
"""

import os
import pickle
import sys
import traceback

import cloudpickle
import pytest
import torch
from mpi4py import MPI
from utils.util import skip_pre_blackwell

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(
    cloudpickle.dumps,
    cloudpickle.loads,
    pickle.HIGHEST_PROTOCOL,
)

pytestmark = pytest.mark.threadleak(enabled=False)

HIDDEN = 7168
LATENT = 3584
NUM_EXPERTS = 896


def _trt():
    """``torch.ops.trtllm``, looked up by name: an attribute named ``ops`` in a function cloudpickle
    ships by value would make it pickle the ``torch.ops`` object."""
    return getattr(getattr(torch, "ops"), "trtllm")


def _operands(seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    down = (torch.randn(LATENT, HIDDEN, device="cuda", generator=gen) * 0.02).to(torch.bfloat16)
    router = (torch.randn(NUM_EXPERTS, HIDDEN, device="cuda", generator=gen) * 0.02).to(
        torch.bfloat16
    )
    bias = (torch.rand(NUM_EXPERTS, device="cuda", generator=gen) - 0.5) * 0.19
    return down, router, bias


def _input(m, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(m, HIDDEN, device="cuda", generator=gen).to(torch.bfloat16)


def _reference(x, down, router, bias, scale):
    logits = _trt().dsv3_router_gemm_op(x, router.t(), bias=None, out_dtype=torch.float32)
    latent = torch.nn.functional.linear(x, down)
    return _trt().kimi_k3_noaux_tc_mxfp8_quant(logits, bias, latent, scale)


def _compare(got, ref):
    """(hard mismatches, MXFP8 byte mismatches, elements): the top-16 sets per token and the weights where the
    order agrees must match; MXFP8 bytes / scales may differ in the last bit of the latent."""
    ids, weights, codes, scales = got[:4]
    r_ids, r_weights, r_codes, r_scales = ref
    hard = 0
    for t in range(ids.shape[0]):
        hard += len(set(ids[t].tolist()) ^ set(r_ids[t].tolist()))
    same = ids == r_ids
    hard += int(((weights.float() - r_weights.float()).abs() > 1e-2)[same].sum())
    soft = int((codes.view(torch.uint8) != r_codes.view(torch.uint8)).sum())
    soft += int((scales != r_scales).sum())
    return hard, soft, codes.numel()


def _sort_differ(got, ref, tile):
    """Mismatches of the runner's routing tables (valid entries only)."""
    e2p, p2t, total, tile_expert, tile_limit, num_tiles = got
    r_e2p, r_p2t, r_total, r_expert, r_limit, r_tiles = ref
    bad = (
        int((e2p != r_e2p).sum())
        + int((total != r_total).sum())
        + int((num_tiles != r_tiles).sum())
    )
    n = int(r_tiles.item())
    if int(num_tiles.item()) != n:
        return bad + 1
    bad += int((tile_expert[:n] != r_expert[:n]).sum()) + int((tile_limit[:n] != r_limit[:n]).sum())
    for t in range(n):
        lo, hi = t * tile, int(r_limit[t])
        bad += int((p2t[lo:hi] != r_p2t[lo:hi]).sum())
    return bad


_WIDE = "TRTLLM_KIMI_K31_SHARDED_MOE_FRONT_WIDE"
_ROLES = "TRTLLM_KIMI_K31_SHARDED_MOE_FRONT_ROLES_BY_ROWS"


def _same_bytes(a, b):
    """Differing bytes of two front results (top-16, weights, MXFP8 codes and scales)."""
    return sum(
        int((u.view(torch.uint8) != v.view(torch.uint8)).sum()) for u, v in zip(a[:4], b[:4])
    )


def _wide_checks(front, comm, ws, operands, weight, weight_s, inter, scale):
    """Wide launches, with the role clusters of 32 rows and by the rows, against the 16-row launches (the same
    bytes), the replicated front and the other ranks; also the limits without the switches. Returns (hard
    mismatches, MXFP8 byte mismatches, elements)."""
    from tensorrt_llm._torch.modules.situ import SituAndMul

    down, router, bias = operands
    world = ws["world"]
    device = torch.device("cuda", torch.cuda.current_device())
    capacity = front.max_clusters(device)
    hard = soft = elems = 0
    # Shared columns whose tiles need a fourth round of a wide launch's clusters (15 clusters: 768 columns at TP8,
    # 640 at TP4).
    act = SituAndMul(beta=4.0, linear_beta=25.0)
    wider = {}
    for cols in (640, 768):
        gen = torch.Generator(device="cuda").manual_seed(40 + cols + ws["rank"])
        gate_up = (torch.randn(2 * cols, HIDDEN, device="cuda", generator=gen) * 0.02).to(
            torch.bfloat16
        )
        weight_w = front.front_weight(front.head_weight(down, router, ws["rank"], world), gate_up)
        if front.can_run(_input(17, 1), weight_w, world, cols):
            wider[cols] = (gate_up, weight_w, dict(shared_cols=cols, gate_cap=4.0, linear_cap=25.0))
    saved = {name: os.environ.pop(name, None) for name in (_WIDE, _ROLES)}
    try:
        # Without the switch: 32 rows at most, and the launches as before, also with the role switch alone.
        index = device.index
        configs = {}
        for by_rows in (False, True):
            if by_rows:
                os.environ[_ROLES] = "1"
            for cols in (0, inter, *wider):
                rows = front._chunk_rows(world, cols, HIDDEN, front.DEFAULT_RING, index, False)
                configs[by_rows, cols] = [
                    front._launch_config(m, HIDDEN, world, cols, front.DEFAULT_RING, device)
                    for m in range(1, rows + 1)
                ]
        os.environ.pop(_ROLES, None)
        assert all(configs[True, cols] == configs[False, cols] for cols in (0, inter, *wider))
        assert front.max_rows() == front.MAX_ROWS
        assert not front.can_run(_input(front.MAX_ROWS + 1, 1), weight, world, 0)
        narrow = {
            m: front.run_k31_moe_front(_input(m, 300 + m), weight, bias, scale, ws)
            for m in (17, 24, 32)
        }
        narrow_s = {
            m: front.run_k31_moe_front(
                _input(m, 300 + m),
                weight_s,
                bias,
                scale,
                ws,
                shared_cols=inter,
                gate_cap=4.0,
                linear_cap=25.0,
            )
            for m in (17, 24, 32)
        }
        narrow_w = {
            (cols, m): front.run_k31_moe_front(_input(m, 800 + m), weight_w, bias, scale, ws, **kw)
            for cols, (_, weight_w, kw) in wider.items()
            for m in (17, 24, 32)
        }
        assert all(front.shared_max_rows(world, cols, HIDDEN, device) == 16 for cols in wider)
        torch.cuda.synchronize()
        comm.Barrier()
        os.environ[_WIDE] = "1"
        for by_rows in (False, True):
            if by_rows:
                os.environ[_ROLES] = "1"
            per_half = {}
            assert front.max_rows() == front.WIDE_MAX_ROWS
            for shared_cols in (0, inter, *wider):
                fits = front.two_half_clusters(world, shared_cols, capacity) > 0
                rows = front._chunk_rows(
                    world, shared_cols, HIDDEN, front.DEFAULT_RING, index, True
                )
                halves = front.half_geometry(
                    world, shared_cols, capacity, HIDDEN, front.DEFAULT_RING, 16, 2
                )
                assert rows == (front.M_CHUNK if fits or halves is not None else 16)
                assert front.shared_max_rows(world, shared_cols, HIDDEN, device) == (
                    front.WIDE_MAX_ROWS if rows == front.M_CHUNK else 16
                )
                # A 17..32-row launch on whole tiles: the role clusters of 32 rows, or with the switch of its rows in
                # eights, and the GEMV clusters per token half that fit next to them.
                if rows == front.M_CHUNK and halves is None:
                    for m in (17, 24, 25, 32):
                        role_rows = -(-m // front.SPLIT) * front.SPLIT if by_rows else front.M_CHUNK
                        cfg = front._launch_config(
                            m, HIDDEN, world, shared_cols, front.DEFAULT_RING, device
                        )
                        assert cfg[4] == front.two_half_clusters(
                            world, shared_cols, capacity, role_rows
                        )
                        assert cfg[9:] == (16, 2, front.role_clusters_of(role_rows))
                    per_half[shared_cols] = cfg_24 = front._launch_config(
                        24, HIDDEN, world, shared_cols, front.DEFAULT_RING, device
                    )[4]
                    assert cfg_24 >= front.two_half_clusters(world, shared_cols, capacity)
            for m in (17, 24, 32, 33, 40, front.WIDE_MAX_ROWS):
                x = _input(m, 300 + m)
                got = front.run_k31_moe_front(x, weight, bias, scale, ws)
                torch.cuda.synchronize()
                h, s, n = _compare(got, _reference(x, down, router, bias, scale))
                hard, soft, elems = hard + h, soft + s, elems + n
                blob = (
                    torch.cat([t.reshape(-1).view(torch.uint8) for t in got[:4]])
                    .cpu()
                    .numpy()
                    .tobytes()
                )
                hard += sum(b != blob for b in comm.allgather(blob))
                if m in narrow:
                    hard += _same_bytes(got, narrow[m])
                # A call is its rows: the first 32 rows of a longer call are a 32-row call's.
                if m > front.M_CHUNK:
                    head = front.run_k31_moe_front(
                        x[: front.M_CHUNK].contiguous(), weight, bias, scale, ws
                    )
                    torch.cuda.synchronize()
                    hard += _same_bytes([t[: front.M_CHUNK] for t in got[:4]], head)
            for m in (17, 24, 32, 40):
                x = _input(m, 300 + m)
                got = front.run_k31_moe_front(
                    x, weight_s, bias, scale, ws, shared_cols=inter, gate_cap=4.0, linear_cap=25.0
                )
                plain = front.run_k31_moe_front(x, weight, bias, scale, ws)
                torch.cuda.synchronize()
                hard += _same_bytes(got, plain)
                if m in narrow_s:
                    hard += _same_bytes(got, narrow_s[m])
                    hard += int(
                        (got[4].view(torch.int16) != narrow_s[m][4].view(torch.int16)).sum()
                    )
            # The runner sort from a wide launch (all rows of the call), also with the shared columns: the same bytes
            # and the runner's routing tables.
            from tensorrt_llm._torch.moe.kernels.blackwell import k3_route_tail

            tile, ep = 8, NUM_EXPERTS // world
            for m in (17, 24, 32):
                x = _input(m, 300 + m)
                plain = front.run_k31_moe_front(x, weight, bias, scale, ws)
                with_shared = front.run_k31_moe_front(
                    x, weight_s, bias, scale, ws, shared_cols=inter, gate_cap=4.0, linear_cap=25.0
                )
                logits = _trt().dsv3_router_gemm_op(
                    x, router.t(), bias=None, out_dtype=torch.float32
                )
                for offset, num_local in ((ws["rank"] * ep, ep), ((ws["rank"] % 4) * 224, 224)):
                    sort = (tile, offset, num_local, NUM_EXPERTS)
                    ref = k3_route_tail.run_k3_route_runner(
                        logits, m, bias, scale, offset, num_local, NUM_EXPERTS, tile, True
                    )
                    sorted_ = front.run_k31_moe_front(x, weight, bias, scale, ws, sort=sort)
                    both = front.run_k31_moe_front(
                        x, weight_s, bias, scale, ws, shared_cols=inter, gate_cap=4.0, linear_cap=25.0, sort=sort
                    )  # fmt: skip
                    torch.cuda.synchronize()
                    hard += _same_bytes(sorted_, plain) + _same_bytes(both, with_shared)
                    hard += int(
                        (both[4].view(torch.int16) != with_shared[4].view(torch.int16)).sum()
                    )
                    hard += int((ref[0] != sorted_[0]).sum())
                    hard += _sort_differ(sorted_[5], ref[2], tile) + _sort_differ(
                        both[5], ref[2], tile
                    )
            rounds = set()
            for cols, (gate_up, weight_w, kw) in wider.items():
                clusters = front.two_half_clusters(world, cols, capacity)
                if clusters:
                    rounds.add(-(-(front.head_tiles(world) + cols // 64) // clusters))
                for m in (17, 24, 32, 40, front.WIDE_MAX_ROWS):
                    x = _input(m, 800 + m)
                    got = front.run_k31_moe_front(x, weight_w, bias, scale, ws, **kw)
                    plain = front.run_k31_moe_front(x, weight, bias, scale, ws)
                    torch.cuda.synchronize()
                    hard += _same_bytes(got, plain)
                    ref = act(torch.nn.functional.linear(x, gate_up)).float()
                    err = (got[4].float() - ref).abs().max().item() / max(
                        ref.abs().max().item(), 1e-6
                    )
                    hard += int(err > 2e-2)
                    if (cols, m) in narrow_w:
                        hard += _same_bytes(got, narrow_w[cols, m])
                        hard += int(
                            (
                                got[4].view(torch.int16) != narrow_w[cols, m][4].view(torch.int16)
                            ).sum()
                        )
            if ws["rank"] == 0:
                print(
                    f"[k31_moe_front] rounds of the wide launches with wider shared tiles: {sorted(rounds)}; "
                    f"GEMV clusters per token half of a 24-row launch by shared width, role clusters by the "
                    f"rows {by_rows}: {per_half}"
                )
            # One CUDA graph of wide calls (one launch of two token halves; a 32-row launch and a 16-slot launch; also
            # with the widest shared tiles that run), replayed on new inputs.
            cases = [(24, weight, {}), (40, weight, {})]
            if wider:
                _, weight_w, kw = wider[max(wider)]
                cases += [(24, weight_w, kw), (40, weight_w, kw)]
            for m, w, kw in cases:
                xs = [_input(m, 600 + i) for i in range(3)]
                for x in xs:
                    front.run_k31_moe_front(x, w, bias, scale, ws, **kw)
                torch.cuda.synchronize()
                comm.Barrier()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    results = [front.run_k31_moe_front(x, w, bias, scale, ws, **kw) for x in xs]
                for rep in range(2):
                    for i, x in enumerate(xs):
                        x.copy_(_input(m, 950 + 10 * rep + i))
                    torch.cuda.synchronize()
                    comm.Barrier()
                    graph.replay()
                    torch.cuda.synchronize()
                    for x, got in zip(xs, results):
                        eager = front.run_k31_moe_front(x, w, bias, scale, ws, **kw)
                        torch.cuda.synchronize()
                        hard += _same_bytes(got, eager)
                        if kw:
                            hard += int(
                                (got[4].view(torch.int16) != eager[4].view(torch.int16)).sum()
                            )
                        h, s, n = _compare(got, _reference(x, down, router, bias, scale))
                        hard, soft, elems = hard + h, soft + s, elems + n
                del graph
                torch.cuda.synchronize()
                comm.Barrier()
    finally:
        for name, value in saved.items():
            os.environ.pop(name, None)
            if value is not None:
                os.environ[name] = value
    return hard, soft, elems


def _run_rank(world_size):
    os.environ["TLLM_TEST_MNNVL"] = "1"
    os.environ["TRTLLM_FORCE_MNNVL_AR"] = "1"
    from tensorrt_llm._torch.moe.kernels.blackwell import k3_route_tail
    from tensorrt_llm._torch.moe.kernels.blackwell import k31_moe_front as front
    from tensorrt_llm.mapping import Mapping

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    gpus_per_node = torch.cuda.device_count()
    torch.cuda.set_device(rank % gpus_per_node)
    try:
        mapping = Mapping(
            world_size=world_size, tp_size=world_size, rank=rank, gpus_per_node=gpus_per_node
        )
        ws = front.head_workspace(mapping)
        down, router, bias = _operands(7)
        weight = front.front_weight(front.head_weight(down, router, rank, world_size))
        scale = 2.5
        hard = soft = elems = 0
        tile = 8
        ep = NUM_EXPERTS // world_size
        layouts = [(rank * ep, ep), ((rank % 4) * 224, 224)]
        for m in list(range(1, front.M_MAX + 1)) + [12, 16, 24, 32]:
            x = _input(m, 100 + m)
            got = front.run_k31_moe_front(x, weight, bias, scale, ws)
            torch.cuda.synchronize()
            h, s, n = _compare(got, _reference(x, down, router, bias, scale))
            hard, soft, elems = hard + h, soft + s, elems + n
            blob = (
                torch.cat([t.reshape(-1).view(torch.uint8) for t in got[:4]])
                .cpu()
                .numpy()
                .tobytes()
            )
            hard += sum(b != blob for b in comm.allgather(blob))
            logits = _trt().dsv3_router_gemm_op(x, router.t(), bias=None, out_dtype=torch.float32)
            for offset, num_local in layouts:
                sorted_ = front.run_k31_moe_front(
                    x, weight, bias, scale, ws, sort=(tile, offset, num_local, NUM_EXPERTS)
                )
                ref = k3_route_tail.run_k3_route_runner(
                    logits, m, bias, scale, offset, num_local, NUM_EXPERTS, tile, True
                )
                torch.cuda.synchronize()
                for a, b in zip(sorted_[:4], got[:4]):
                    hard += int((a.view(torch.uint8) != b.view(torch.uint8)).sum())
                hard += int((ref[0] != sorted_[0]).sum())
                hard += _sort_differ(sorted_[5], ref[2], tile)

        # The shared expert's gate_up + SiTU in the front (this rank's TP shard, up to 16 rows) vs the separate GEMM
        # + SituAndMul: BF16-level differences only (other summation order, approximate tanh / sigmoid).
        from tensorrt_llm._torch.modules.situ import SituAndMul

        inter = 384
        gen = torch.Generator(device="cuda").manual_seed(11 + rank)
        gate_up = (torch.randn(2 * inter, HIDDEN, device="cuda", generator=gen) * 0.02).to(
            torch.bfloat16
        )
        weight_s = front.front_weight(front.head_weight(down, router, rank, world_size), gate_up)
        act = SituAndMul(beta=4.0, linear_beta=25.0)
        for m in (1, 8, 12, 16):
            x = _input(m, 700 + m)
            got = front.run_k31_moe_front(
                x, weight_s, bias, scale, ws, shared_cols=inter, gate_cap=4.0, linear_cap=25.0
            )
            plain = front.run_k31_moe_front(x, weight, bias, scale, ws)
            torch.cuda.synchronize()
            for a, b in zip(got[:4], plain[:4]):
                hard += int((a.view(torch.uint8) != b.view(torch.uint8)).sum())
            ref = act(torch.nn.functional.linear(x, gate_up)).float()
            err = (got[4].float() - ref).abs().max().item() / max(ref.abs().max().item(), 1e-6)
            hard += int(err > 2e-2)
            # The shared columns and the runner sort in one launch: same bytes, SiTU and routing tables.
            offset, num_local = layouts[1]
            both = front.run_k31_moe_front(
                x, weight_s, bias, scale, ws, shared_cols=inter, gate_cap=4.0, linear_cap=25.0,
                sort=(tile, offset, num_local, NUM_EXPERTS),
            )  # fmt: skip
            logits = _trt().dsv3_router_gemm_op(x, router.t(), bias=None, out_dtype=torch.float32)
            ref_sort = k3_route_tail.run_k3_route_runner(
                logits, m, bias, scale, offset, num_local, NUM_EXPERTS, tile, True
            )
            torch.cuda.synchronize()
            for a, b in zip(both[:5], got[:5]):
                hard += int((a.view(torch.uint8) != b.view(torch.uint8)).sum())
            hard += _sort_differ(both[5], ref_sort[2], tile)

        # One CUDA graph with several front calls (both workspace buffers; 24 rows = two token halves in one launch),
        # replayed on new inputs.
        m = 24
        xs = [_input(m, 500 + i) for i in range(3)]
        for x in xs:
            front.run_k31_moe_front(x, weight, bias, scale, ws)
        torch.cuda.synchronize()
        comm.Barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            results = [front.run_k31_moe_front(x, weight, bias, scale, ws) for x in xs]
        for rep in range(3):
            for i, x in enumerate(xs):
                x.copy_(_input(m, 900 + 10 * rep + i))
            torch.cuda.synchronize()
            comm.Barrier()
            graph.replay()
            torch.cuda.synchronize()
            for x, got in zip(xs, results):
                eager = front.run_k31_moe_front(x, weight, bias, scale, ws)
                torch.cuda.synchronize()
                for a, b in zip(got[:4], eager[:4]):
                    hard += int((a.view(torch.uint8) != b.view(torch.uint8)).sum())
                h, s, n = _compare(got, _reference(x, down, router, bias, scale))
                hard, soft, elems = hard + h, soft + s, elems + n
        del graph
        torch.cuda.synchronize()
        comm.Barrier()
        h, s, n = _wide_checks(
            front, comm, ws, (down, router, bias), weight, weight_s, inter, scale
        )
        hard, soft, elems = hard + h, soft + s, elems + n
        if rank == 0:
            print(
                f"[k31_moe_front] MXFP8 bytes / scales differing from the replicated front: {soft} of {elems}"
            )
        assert comm.allreduce(hard) == 0, f"rank {rank}: {hard} hard mismatches"
        assert soft <= elems // 100, f"rank {rank}: {soft} of {elems} MXFP8 bytes differ"
    except Exception:
        traceback.print_exc()
        raise
    return True


@skip_pre_blackwell
@pytest.mark.parametrize("mpi_pool_executor", [4, 8], indirect=True)
def test_k31_moe_front(mpi_pool_executor):
    world_size = mpi_pool_executor.num_workers
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"needs {world_size} GPUs")
    results = mpi_pool_executor.map(_run_rank, *zip(*[(world_size,)] * world_size))
    for r in results:
        assert r is True
