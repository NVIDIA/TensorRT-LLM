# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The node-local vocab-parallel head on 4 GPUs: collective set-up, CUDA-graph replays bit for bit ``F.linear`` on
adversarial rows at several row counts (two push-form calls a graph in their own output slots, as the target +
drafter heads, plus a pull-form call), the MXFP8 verify copy (DEP_VHEAD), the pre-quantized MXFP8 push
(DEP_VP_PREQ), pinned shard GEMM configurations (DEP_VP_HEAD_TILE: a bit-for-bit pin is kept and served, an unusable
one dropped on every rank), and the collective decline when a node does not host 4 ranks. Needs 4 GPUs of one
node."""

import os
import socket
import traceback

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep.ops import (
    node_parallel_fc as npfc,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep.ops import (
    vocab_parallel_head as vph,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 4, reason="needs 4 GPUs"
)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank, world, port, case, errq):
    try:
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
        torch.cuda.set_device(rank)
        dev = torch.device("cuda", rank)
        dist.init_process_group("cpu:gloo,cuda:nccl", rank=rank, world_size=world, device_id=dev)
        torch.manual_seed(0)
        # The same weight on every rank, held like a head's Parameter (requires_grad, as LMHead creates it).
        w = torch.nn.Parameter((torch.randn(4160, 512, device=dev) * 0.05).to(torch.bfloat16))
        ref = lambda x: F.linear(x, w).detach()  # noqa: E731
        if case == "decline":
            s, text = vph.setup(w, ref, 32)
            assert s is None and "ranks per node" in text, text
            return
        if case == "mxfp8":
            _mxfp8_case(rank, dev, w, ref)
            return
        if case == "preq":
            _preq_case(rank, dev, w, ref)
            return
        if case == "pins":
            _pins_case(rank, dev, w, ref)
            return
        if case == "fc":
            _fc_case(rank, dev, w, ref)
            return
        if case == "cells":
            _cells_case(rank, dev, w, ref)
            return
        s, text = vph.setup(w, ref, 64, selftest_rows=(1, 8, 24))
        assert s is not None, text
        assert all(s.ok[1:]), text
        assert s.slots == 2, text
        gen = torch.Generator(device=dev).manual_seed(5 + rank)
        with torch.inference_mode():  # the executor's forward mode
            x = vph._adversarial("randn", 8, 512, gen, dev)
            o = s.run(x, 0)
            assert torch.equal(o.view(torch.int16), ref(x).view(torch.int16))
        for rows in (1, 7, 24, 56, 64):
            for p in vph.CHECK_PATTERNS:
                xa = vph._adversarial(p, rows, 512, gen, dev)
                xb = vph._adversarial("heavy", rows, 512, gen, dev)
                st = torch.cuda.Stream()
                st.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(st):
                    s.run(xa)
                    s.run(xa, 0)
                torch.cuda.current_stream().wait_stream(st)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    oa = s.run(xa, 0)
                    ob = s.run(xb, 1)
                    oc = s.run(xb)
                for _ in range(3):
                    oa.zero_()
                    ob.zero_()
                    oc.zero_()
                    g.replay()
                    torch.cuda.synchronize()
                    assert torch.equal(oa.view(torch.int16), ref(xa).view(torch.int16)), (rows, p)
                    assert torch.equal(ob.view(torch.int16), ref(xb).view(torch.int16)), (rows, p)
                    assert torch.equal(oc.view(torch.int16), ref(xb).view(torch.int16)), (rows, p)
                for o in (oa, ob, oc):
                    assert (
                        o.is_contiguous() and o.dtype == torch.bfloat16 and o.shape == (rows, 4160)
                    )
                    # Like a fresh tensor: not a view, offset 0, its own storage per slot.
                    assert o._base is None and o.storage_offset() == 0
                assert oa.untyped_storage().data_ptr() != ob.untyped_storage().data_ptr()
        dist.barrier()
    except Exception:  # noqa: BLE001 - reported to the parent
        errq.put(f"rank {rank}: {traceback.format_exc()}")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _mxfp8_case(rank, dev, w, ref):
    # DEP_VHEAD's verify copy: set-up agrees on one cuBLASLt configuration; in a graph the MXFP8 call is close to the
    # BF16 head and replays bit for bit, and a BF16 call of the same graph (the drafter's) stays bitwise the head.
    s, text = vph.setup(w, ref, 32, selftest_rows=(1, 8), mx_copy=True)
    assert s is not None and s.w8 is not None and s.mx_algo is not None, text
    assert all(s.mx_ok[1:]), text
    assert s.w8[0].dtype == torch.float8_e4m3fn and s.w8[0].shape == s.ws.shape
    gen = torch.Generator(device=dev).manual_seed(9 + rank)
    with torch.inference_mode():
        for rows in (1, 8, 32):
            x = vph._adversarial("randn", rows, 512, gen, dev)
            st = torch.cuda.Stream()
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                s.run(x, 0, mxfp8=True)
                s.run(x, 1)
            torch.cuda.current_stream().wait_stream(st)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                om = s.run(x, 0, mxfp8=True)
                ob = s.run(x, 1)
            g.replay()
            torch.cuda.synchronize()
            first = om.clone()
            for _ in range(2):
                om.zero_()
                g.replay()
                torch.cuda.synchronize()
                assert torch.equal(om.view(torch.int16), first.view(torch.int16)), rows
            want = ref(x).float()
            rel = ((om.float() - want).norm() / want.norm()).item()
            assert rel < 0.08, (rows, rel)
            assert torch.equal(ob.view(torch.int16), ref(x).view(torch.int16)), rows
    dist.barrier()


def _preq_case(rank, dev, w, ref):
    # DEP_VP_PREQ: each rank quantizes its own rows and pushes MXFP8 codes + swizzled scales; in graphs the logits are
    # bit for bit the gathered-quantize path's, also with every buffer the path writes poisoned before each replay; a
    # push that misplaces the scales by one row is caught.
    s, text = vph.setup(w, ref, 32, selftest_rows=(1, 8), mx_copy=True, preq=True)
    assert s is not None and s.preq_on and all(s.preq_ok[1:]), text
    gen = torch.Generator(device=dev).manual_seed(17 + rank)
    with torch.inference_mode():
        for rows in (1, 8, 24, 32):
            x = vph._adversarial("mixed", rows, 512, gen, dev)
            st = torch.cuda.Stream()
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                s.run(x, 0, mxfp8=True, preq=False)
                s.run(x, 1, mxfp8=True)
            torch.cuda.current_stream().wait_stream(st)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                oa = s.run(x, 0, mxfp8=True, preq=False)
                ob = s.run(x, 1, mxfp8=True)
            for _ in range(3):
                s.q8s.view(torch.uint8).fill_(0x7F)
                s.sfs.fill_(0xFF)
                ob.fill_(float("nan"))
                torch.cuda.synchronize()
                dist.barrier()
                g.replay()
                torch.cuda.synchronize()
                assert torch.equal(ob.view(torch.int16), oa.view(torch.int16)), rows
            skew = 1 if s.me < vph.GROUP - 1 else -1
            s._preq_push(x, row_skew=skew)
            s._barrier(s.hq)
            s._mx_gemm(
                rows, s.q8s[: vph.GROUP * rows], s.sfs[: vph._sf_bytes(vph.GROUP * rows, 512)]
            )
            bad = s.st[: vph.GROUP * rows].clone()
            s.run(x, None, mxfp8=True, preq=False)
            n = torch.tensor(
                [int((bad.view(torch.int16) != s.st[: vph.GROUP * rows].view(torch.int16)).sum())],
                device=dev,
            )
            dist.all_reduce(n)
            assert int(n.item()) > 0, rows
    dist.barrier()


def _pins_case(rank, dev, w, ref):
    # DEP_VP_HEAD_TILE: a heuristic (split-K-free) cuBLASLt configuration of the shard GEMM at 4 x 8 group rows is kept
    # (bit for bit torch.mm) and served in graphs bit for bit the head; an unusable configuration at 4 x 24 rows and
    # one at a row count the path does not serve are dropped on every rank.
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep.ops import (
        m31_bf16_cublaslt as lt,
    )

    vs = w.shape[0] // vph.GROUP
    good = lt.heuristic(4 * 8, vs, w.shape[1])
    assert good, lt.failure()
    bad = [999999, 0, 0, 1, 0, 0, 0, 0, 0]
    s, text = vph.setup(
        w,
        ref,
        32,
        selftest_rows=(1, 8, 24),
        bf16_cfg={4 * 8: good[0], 4 * 24: bad, 4 * 33: good[0]},
    )
    assert s is not None and all(s.ok[1:]), text
    assert s.bf16_cfg == {4 * 8: [int(v) for v in good[0]]}, (s.bf16_cfg, text)
    gen = torch.Generator(device=dev).manual_seed(13 + rank)
    with torch.inference_mode():
        for rows in (8, 24):
            x = vph._adversarial("heavy", rows, 512, gen, dev)
            st = torch.cuda.Stream()
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                s.run(x, 0)
            torch.cuda.current_stream().wait_stream(st)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                o = s.run(x, 0)
            for _ in range(2):
                o.zero_()
                g.replay()
                torch.cuda.synchronize()
                assert torch.equal(o.view(torch.int16), ref(x).view(torch.int16)), rows
    dist.barrier()


def _cells_case(rank, dev, w, ref):
    """ops/vocab_parallel_head's op over every CELL, eager and replayed from a CUDA graph: BF16 cells bit for bit the
    reference, the MXFP8 cell within the MXFP8 copy's band."""
    h, text = vph.setup(w, ref, 32, mx_copy=True, preq=True)
    assert h is not None and all(h.ok[1:]), text
    op = vph.m31_vocab_parallel_head
    gen = torch.Generator(device=dev).manual_seed(41 + rank)
    with torch.inference_mode():
        for cell in vph.M31VocabParallelHead.CELLS:
            c = cell.spec
            x = vph._adversarial("randn", c["rows"], 512, gen, dev)
            want = op.reference(x, w, h).detach()
            kw = dict(slot=c["slot"], mxfp8=c.get("mxfp8", False))
            st = torch.cuda.Stream()
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                eager = op(x, w, h, **kw).clone()
            torch.cuda.current_stream().wait_stream(st)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                o = op(x, w, h, **kw)
            o.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(o.view(torch.int16), eager.view(torch.int16)), cell.why
            if kw["mxfp8"]:
                rel = float((o.float() - want.float()).abs().max() / want.float().abs().max())
                assert rel < 0.08, (cell.why, rel)
            else:
                assert torch.equal(o.view(torch.int16), want.view(torch.int16)), cell.why
    dist.barrier()


def _fc_case(rank, dev, w, ref):
    """ops/node_parallel_fc over every CELL: eager and replayed from a CUDA graph, bit for bit its reference."""
    head, text = vph.setup(w, ref, 64)
    assert head is not None, text
    g = torch.Generator(device="cpu").manual_seed(7)
    wfc = (
        (torch.randn(1024, 768, generator=g) * 0.05).to(torch.bfloat16).to(dev)
    )  # same on every rank
    served = [c.spec["rows"] for c in npfc.M31NodeParallelFc.CELLS if c.spec["rows"] % 8 == 0]
    h, text = npfc.setup(wfc, head, served)
    assert h is not None and all(h.takes(r) for r in served), text
    op = npfc.m31_node_parallel_fc
    gen = torch.Generator(device=dev).manual_seed(29 + rank)
    with torch.inference_mode():
        for cell in npfc.M31NodeParallelFc.CELLS:
            rows = cell.spec["rows"]
            x = vph._adversarial("heavy", rows, 768, gen, dev)
            want = op.reference(x, wfc, h)
            assert torch.equal(op(x, wfc, h).view(torch.int16), want.view(torch.int16)), cell.why
            st = torch.cuda.Stream()
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                op(x, wfc, h)
            torch.cuda.current_stream().wait_stream(st)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                o = op(x, wfc, h)
            o.zero_()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(o.view(torch.int16), want.view(torch.int16)), cell.why
    dist.barrier()


def _run(world, case):
    ctx = mp.get_context("spawn")
    errq = ctx.SimpleQueue()
    port = _free_port()
    procs = [ctx.Process(target=_worker, args=(r, world, port, case, errq)) for r in range(world)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(600)
    errs = []
    while not errq.empty():
        errs.append(errq.get())
    assert not errs, "\n".join(errs)
    assert all(p.exitcode == 0 for p in procs), [p.exitcode for p in procs]


def test_vocab_parallel_head_bitwise_in_graphs():
    _run(4, "ok")


def test_vocab_parallel_head_mxfp8_verify_copy():
    _run(4, "mxfp8")


def test_vocab_parallel_head_prequantized_push():
    _run(4, "preq")


def test_node_parallel_fc_cells():
    _run(4, "fc")


def test_vocab_parallel_head_op_cells():
    _run(4, "cells")
