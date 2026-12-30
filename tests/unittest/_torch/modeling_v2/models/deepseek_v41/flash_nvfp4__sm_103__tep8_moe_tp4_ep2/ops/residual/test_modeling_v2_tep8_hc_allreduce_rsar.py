# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tep8 rsar MoE-finalize boundary on a real 16-rank MNNVL ring against the FP32 reference and the family op."""

import hashlib
import importlib
import pickle
import sys
import traceback

import cloudpickle
import pytest
import torch
from mpi4py import MPI

from tensorrt_llm._torch.distributed import AllReduceStrategy
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_allreduce_post_collapse_norm import (  # noqa: E501
    hc_allreduce_post_collapse_norm,
)
from tensorrt_llm._torch.modules.mhc.mhc_lowm import MoeUnfinalized, mhc_lamport_allreduce
from tensorrt_llm.mapping import Mapping

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)

TARGET = "tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_103__tep8_moe_tp4_ep2"
_RSAR = importlib.import_module(f"{TARGET}.ops.residual.hc_allreduce_rsar")
D, EPS, TOPK = 5120, 1e-6, 6

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (10, 7)
    or MPI.COMM_WORLD.Get_size() != 16,
    reason="SM107, an MPI job of 16 ranks, four per tray",
)


def _operands(n, seed, rank, bf16_weights, topk=TOPK):
    TOPK = topk  # noqa: N806
    gen = torch.Generator(device="cuda").manual_seed(seed)
    res = torch.randn(n, 4, D, generator=gen, device="cuda").bfloat16()
    post = 2 * torch.sigmoid(torch.randn(n, 4, generator=gen, device="cuda"))
    comb = torch.softmax(torch.randn(n, 4, 4, generator=gen, device="cuda"), -1)
    pre = torch.sigmoid(torch.randn(n, 4, generator=gen, device="cuda")) + 1e-6
    w = (1 + 0.1 * torch.randn(D, generator=gen, device="cuda")).bfloat16()
    gx = torch.Generator(device="cuda").manual_seed(seed * 100 + rank + 1)
    rows = n * TOPK + 7
    shared = torch.randint(-64, 64, (n, D), generator=gx, device="cuda").bfloat16() / 16
    fc2 = torch.randint(-128, 128, (rows, D), generator=gx, device="cuda").bfloat16() / 16
    perm = (
        torch.randperm(rows, generator=gx, device="cuda")[: n * TOPK]
        .view(n, TOPK)
        .to(torch.int32)
        .contiguous()
    )
    perm[
        torch.rand(n, TOPK, generator=gx, device="cuda") < 0.25
    ] = -1  # the expert is on another rank
    perm[0] = -1
    scales = 2.0 ** torch.randint(-2, 2, (n, TOPK), generator=gx, device="cuda").float()
    if bf16_weights:
        scales = scales.bfloat16()
    return (
        MoeUnfinalized(shared=shared, fc2=fc2, scales=scales, perm=perm),
        res,
        post,
        comb,
        pre,
        w,
        EPS,
    )


def _poison_unnamed(x):
    named = torch.zeros(x.fc2.shape[0], dtype=torch.bool, device=x.fc2.device)
    named[x.perm[x.perm >= 0].long()] = True
    fc2 = x.fc2.clone()
    fc2[~named] = float("nan")
    scales = x.scales.clone()
    scales[x.perm < 0] = float("nan")
    return MoeUnfinalized(shared=x.shared, fc2=fc2, scales=scales, perm=x.perm)


def _rank_order_sum(comm, t):
    parts = comm.allgather(t.detach().cpu())
    acc = torch.zeros(parts[0].shape, dtype=torch.float32)
    for part in parts:
        acc += part.float()
    return acc.bfloat16().to(t.device)


def _lamport_partial(x, buf, named):
    """The FC2's stand-in: the rows the picks name land in the Lamport FC2 buffer `buf` (0xFFFFFFFF elsewhere)."""
    buf.index_copy_(0, named, x.fc2.index_select(0, named))
    return MoeUnfinalized(shared=x.shared, fc2=buf, scales=x.scales, perm=x.perm, lamport=True)


def _handed_back(buf):
    return bool((buf.view(torch.int16) == -1).all())


def _same_on_every_rank(comm, tensors):
    digest = hashlib.sha256()
    for t in tensors:
        digest.update(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return len(set(comm.allgather(digest.hexdigest()))) == 1


def _ulp(a, b):
    """Max distance in BF16 units of the last place (ordered integers), and the count of bit-equal elements."""
    ai = a.contiguous().view(torch.int16).long()
    bi = b.contiguous().view(torch.int16).long()
    ai = torch.where(ai < 0, -(ai & 0x7FFF), ai)
    bi = torch.where(bi < 0, -(bi & 0x7FFF), bi)
    return int((ai - bi).abs().max()), int((ai == bi).sum()), ai.numel()


def _neighbours(v64):
    """The BF16 round-to-nearest of float64 values and the BF16 neighbour on the other side of them."""
    lo = v64.to(torch.bfloat16)
    rne = lo.double()
    inf = torch.full_like(lo.float(), float("inf"))
    up = torch.nextafter(lo.float(), inf).to(torch.bfloat16).double()  # exact: the next BF16 above
    dn = torch.nextafter(lo.float(), -inf).to(torch.bfloat16).double()
    return rne, torch.where(v64 >= rne, up, dn)


def _attribute(cur, out, x, res, post, comb, pre, w, eps, comm):
    """Each element of a kernel's two BF16 outputs against the float64 chain with the reference's rounding points: RNE,
    the other neighbour (a near tie), or farther."""
    s = _rank_order_sum(comm, x.finalize()).double()
    cur64 = post.double().unsqueeze(-1) * s.unsqueeze(1) + torch.einsum(
        "nkj,nkd->njd", comb.double(), res.double()
    )
    rne, other = _neighbours(cur64)
    g = cur.double()
    counts = [int((g == rne).sum()), int(((g != rne) & (g == other)).sum())]
    counts.append(g.numel() - counts[0] - counts[1])
    h64 = (pre.double().unsqueeze(-1) * cur.double()).sum(1)
    h_rne, h_other = _neighbours(h64)
    rstd = torch.rsqrt((h_rne * h_rne).mean(-1, keepdim=True) + eps)
    o_rne, o_other = _neighbours(h_rne * rstd * w.double())
    o2_rne, o2_other = _neighbours(h_other * rstd * w.double())
    g = out.double()
    eq = g == o_rne
    nb = ~eq & ((g == o_other) | (g == o2_rne) | (g == o2_other))
    return [
        counts[0] + int(eq.sum()),
        counts[1] + int(nb.sum()),
        counts[2] + int((~eq & ~nb).sum()),
    ]


def _body(n, bf16_weights, fc2_lamport=False):
    import importlib

    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_post_collapse_norm import (  # noqa: E501
        hc_post_collapse_norm,
    )

    rsar = importlib.import_module(f"{TARGET}.ops.residual.hc_allreduce_rsar")
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    gpn = torch.cuda.device_count()
    torch.cuda.set_device(rank % gpn)
    mapping = Mapping(world_size=16, tp_size=16, rank=rank, gpus_per_node=gpn)
    lamport = mhc_lamport_allreduce(mapping, AllReduceStrategy.MNNVL)
    lamport.reference_sum = lambda t: _rank_order_sum(comm, t)
    assert rsar.rsar_fits(lamport, D, TOPK)
    rsar.rsar_prime(lamport, TOPK, bf16_weights)
    if fc2_lamport:
        rsar.rsar_prime(lamport, TOPK, True, fc2_lamport=True)

    def ref(x, *a):
        return hc_post_collapse_norm(_rank_order_sum(comm, x.finalize()), *a)

    buf = named = None

    def fused(x, *a):
        if buf is None:
            return rsar.hc_allreduce_rsar(x, *a, lamport)
        return rsar.hc_allreduce_rsar(_lamport_partial(x, buf, named), *a, lamport)

    def family(*a):
        """The family op's CuTe DSL kernel (the engine's rsar branch held off)."""
        from unittest.mock import patch

        from tensorrt_llm._torch.modules.mhc import mhc_lowm

        with patch.object(mhc_lowm, "_rsar_boundary", lambda *x, **k: False):
            return hc_allreduce_post_collapse_norm(*a, lamport)

    worst = {"ref": [0, 0, 0], "family": [0, 0, 0]}
    kinds = {
        "rsar": [0, 0, 0],
        "family": [0, 0, 0],
    }  # (RNE of the float64 chain, other neighbour, farther)

    diff = [
        0,
        0,
        0,
    ]  # the elements where rsar != the family op, classified against the float64 chain

    def attribute(got_rsar, args):
        fam = family(*args)
        for name, got in (("rsar", got_rsar), ("family", fam)):
            c = _attribute(got[0], got[1], *args, comm)
            kinds[name] = [a + b for a, b in zip(kinds[name], c)]
        mask = [g != f for g, f in zip(got_rsar, fam)]
        if any(int(m.sum()) for m in mask):
            masked = [torch.where(m, g, f) for m, g, f in zip(mask, got_rsar, fam)]
            c_r = _attribute(masked[0], masked[1], *args, comm)
            c_f = _attribute(fam[0], fam[1], *args, comm)
            n_diff = sum(int(m.sum()) for m in mask)
            # of the differing elements, how many rsar puts on the chain's RNE / other neighbour / farther
            diff[0] += n_diff
            diff[1] += max(0, c_r[1] - c_f[1])
            diff[2] += max(0, c_r[2] - c_f[2])

    def check(got, args):
        for name, want in (("ref", ref(*args)), ("family", family(*args))):
            for g, w in zip(got, want):
                u, eq, tot = _ulp(g, w)
                assert u <= 1, f"{name}: {u} BF16 ulp"
                worst[name][0] = max(worst[name][0], u)
                worst[name][1] += eq
                worst[name][2] += tot

    args = _operands(n, 7, rank, bf16_weights)
    rsar.hc_allreduce_rsar.is_valid(*args, lamport)
    if fc2_lamport:
        waits_first = rsar.hc_allreduce_rsar(*args, lamport)
        x = args[0]
        named = x.perm[x.perm >= 0].long()
        buf = torch.full_like(x.fc2.view(torch.int16), -1).view(torch.bfloat16)
        rsar.hc_allreduce_rsar.is_valid(_lamport_partial(x, buf, named), *args[1:], lamport)
        buf.view(torch.int16).fill_(-1)
    first = fused(*args)
    if fc2_lamport:
        assert _handed_back(buf), "a polled FC2 vector was not handed back"
        for g, w in zip(first, waits_first):
            assert torch.equal(g, w), "Lamport rows != the form that waits first"
    check(first, args)
    attribute(first, args)
    assert _same_on_every_rank(comm, first)
    again = fused(_poison_unnamed(args[0]), *args[1:])
    for g, w in zip(again, first):
        assert torch.equal(g, w), "NaN in an unnamed operand changed the result"
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fused(*args)
        family(*args)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fused(*args)
        fam = family(*args)
    for step in range(16):
        gx = torch.Generator(device="cuda").manual_seed(1000 * (step + 1) + rank)
        args[0].shared.copy_(
            torch.randint(-64, 64, args[0].shared.shape, generator=gx, device="cuda") / 16
        )
        args[0].fc2.copy_(
            torch.randint(-128, 128, args[0].fc2.shape, generator=gx, device="cuda") / 16
        )
        torch.cuda.synchronize()
        comm.Barrier()
        torch.cuda._sleep(((rank * 7 + step * 5) % 16) * 4000)
        graph.replay()
        torch.cuda.synchronize()
        assert buf is None or _handed_back(buf), "a replay left a polled FC2 vector unreleased"
        eager = fused(*args)
        for g, w in zip(out, eager):
            assert torch.equal(g, w), "graph replay != eager"
        for g, w in zip(fam, family(*args)):
            assert torch.equal(g, w), "the family op's replay != eager"
        check(out, args)
        attribute(out, args)
        assert _same_on_every_rank(comm, out)
    if rank == 0:
        for name, (u, eq, tot) in worst.items():
            print(
                f"rsar16 n {n} bf16 weights {bf16_weights} Lamport {fc2_lamport}: vs {name} max {u} BF16 ulp, "
                f"bit-equal {eq}/{tot}"
            )
        print(
            f"rsar16 n {n} bf16 weights {bf16_weights}: elements differing from the family op {diff[0]} "
            f"(other BF16 neighbour of the float64 chain: {diff[1]}, farther than the family op: {diff[2]})"
        )
        for name, (e, o, far) in kinds.items():
            print(
                f"rsar16 n {n} bf16 weights {bf16_weights}: {name} vs the float64 chain: RNE {e}, "
                f"other neighbour {o}, farther {far}"
            )
    # Elements that differ from the family op are classified against the float64 chain; elements both place off its
    # BF16 neighbours are the float64 model's (exact rsqrt), and the kernel may not add any.
    assert kinds["rsar"][2] <= kinds["family"][2], (
        "rsar is farther from the float64 chain than the family op"
    )
    return True


# the op's cells (six and eight MoE rows on 16 ranks, six Lamport rows) with BF16 routing weights, then FP32 ones
_CELL_CASES = [
    (cell.spec["n"], True, cell.spec.get("lamport", False))
    for cell in _RSAR.hc_allreduce_rsar.CELLS
]
_CASES = _CELL_CASES + [(1, True, False), (6, False, False)]


@pytest.mark.parametrize("n,bf16_weights,fc2_lamport", _CASES)
def test_rsar16(n, bf16_weights, fc2_lamport):
    try:
        assert _body(n, bf16_weights, fc2_lamport) is True
    except Exception:
        traceback.print_exc()
        raise


# PDL proof of the pre-wait reads: poison -> late producer -> primary (releases after its wait) -> rsar; no stale reads
_PDL_SRC = r"""
extern "C" __global__ void pl1_poison(unsigned* res, long long nres, int* perm, int nperm, unsigned short* sc,
                                      int nsc, unsigned* sh, long long nsh) {
  long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x, st = gridDim.x * (long long)blockDim.x;
  for (long long k = i; k < nres; k += st) res[k] = 0x7fc07fc0u;
  for (long long k = i; k < nperm; k += st) perm[k] = -1;
  for (long long k = i; k < nsc; k += st) sc[k] = 0x7fc0;
  for (long long k = i; k < nsh; k += st) sh[k] = 0x7fc07fc0u;
}
__device__ void pl1_sleep(long long ns) {
  if (threadIdx.x == 0 && ns > 0) {
    long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do { __nanosleep(1000); asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); } while (t - t0 < ns);
  }
  __syncthreads();
}
extern "C" __global__ void pl1_producer(unsigned* dres, const unsigned* sres, long long nres, int* dperm,
                                        const int* sperm, int nperm, unsigned short* dsc, const unsigned short* ssc,
                                        int nsc, const int* sleep_ns) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  pl1_sleep(sleep_ns[0]);
  long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x, st = gridDim.x * (long long)blockDim.x;
  for (long long k = i; k < nres; k += st) dres[k] = sres[k];
  for (long long k = i; k < nperm; k += st) dperm[k] = sperm[k];
  for (long long k = i; k < nsc; k += st) dsc[k] = ssc[k];
}
extern "C" __global__ void pl1_primary(const int* sleep_ns, int early, unsigned* drows, const unsigned* srows,
                                       long long nrows) {
  if (early) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  } else {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
  pl1_sleep(sleep_ns[1]);
  if (early) asm volatile("griddepcontrol.wait;" ::: "memory");
  for (long long k = threadIdx.x; k < nrows; k += blockDim.x) drows[k] = srows[k];
}
extern "C" __global__ void pl1_shared(unsigned* dsh, const unsigned* ssh, long long nsh, const int* sleep_ns,
                                      int early) {
  if (early) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  pl1_sleep(sleep_ns[2]);
  long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x, st = gridDim.x * (long long)blockDim.x;
  for (long long k = i; k < nsh; k += st) dsh[k] = ssh[k];
}
"""


def _pdl_kernels():
    from cuda.bindings import driver as cu
    from cuda.bindings import nvrtc

    def ck(res):
        assert res[0] in (cu.CUresult.CUDA_SUCCESS, nvrtc.nvrtcResult.NVRTC_SUCCESS), res[0]
        return res[1] if len(res) == 2 else res[1:]

    prog = ck(nvrtc.nvrtcCreateProgram(_PDL_SRC.encode(), b"pl1_pdl.cu", 0, [], []))
    opts = [b"--gpu-architecture=sm_107a", b"--std=c++17"]
    if nvrtc.nvrtcCompileProgram(prog, len(opts), opts)[0] != nvrtc.nvrtcResult.NVRTC_SUCCESS:
        size = ck(nvrtc.nvrtcGetProgramLogSize(prog))
        log = b" " * size
        nvrtc.nvrtcGetProgramLog(prog, log)
        raise RuntimeError(log.decode(errors="replace"))
    size = ck(nvrtc.nvrtcGetCUBINSize(prog))
    cubin = b" " * size
    ck(nvrtc.nvrtcGetCUBIN(prog, cubin))
    mod = ck(cu.cuModuleLoadData(bytes(cubin)))
    return mod, {
        n: ck(cu.cuModuleGetFunction(mod, n.encode()))
        for n in ("pl1_poison", "pl1_producer", "pl1_primary", "pl1_shared")
    }


def _launch(fn, grid, block, args, pdl):
    import ctypes

    from cuda.bindings import driver as cu

    cfg = cu.CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid, 1, 1
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = block, 1, 1
    cfg.sharedMemBytes = 0
    cfg.hStream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
    if pdl:
        attr = cu.CUlaunchAttribute()
        attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        attr.value.programmaticStreamSerializationAllowed = 1
        cfg.attrs = [attr]
        cfg.numAttrs = 1
    else:
        cfg.numAttrs = 0
    ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    assert cu.cuLaunchKernelEx(cfg, fn, ctypes.addressof(ptrs), 0)[0] == cu.CUresult.CUDA_SUCCESS


def _pdl_body(n, replays, fc2_lamport):
    import ctypes
    import importlib

    rsar = importlib.import_module(f"{TARGET}.ops.residual.hc_allreduce_rsar")
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    torch.cuda.set_device(rank % torch.cuda.device_count())
    mapping = Mapping(world_size=16, tp_size=16, rank=rank, gpus_per_node=torch.cuda.device_count())
    lamport = mhc_lamport_allreduce(mapping, AllReduceStrategy.MNNVL)
    rsar.rsar_prime(lamport, TOPK, True)
    if fc2_lamport:
        rsar.rsar_prime(lamport, TOPK, True, fc2_lamport=True)
    _mod, k = _pdl_kernels()
    args = _operands(n, 11, rank, True)
    x, res = args[0], args[1]
    clean = (res.clone(), x.perm.clone(), x.scales.clone(), x.shared.clone())
    want = rsar.hc_allreduce_rsar(*args, lamport)
    want = tuple(t.clone() for t in want)
    sleep = torch.zeros(3, dtype=torch.int32, device="cuda")
    side, fork, done = torch.cuda.Stream(), torch.cuda.Event(), torch.cuda.Event()
    nsh = x.shared.numel() // 2 if fc2_lamport else 0
    u64 = ctypes.c_uint64
    buf = rows = None
    if fc2_lamport:
        # the rows the primary writes late: the named FC2 rows, 0xFFFFFFFF elsewhere
        buf = torch.full_like(x.fc2.view(torch.int16), -1).view(torch.bfloat16)
        rows = buf.clone()
        named = x.perm[x.perm >= 0].long()
        rows.index_copy_(0, named, x.fc2.index_select(0, named))
        args = (
            MoeUnfinalized(shared=x.shared, fc2=buf, scales=x.scales, perm=x.perm, lamport=True),
            *args[1:],
        )

    def step(early):
        _launch(
            k["pl1_poison"], 64, 256,
            [u64(res.data_ptr()), ctypes.c_int64(res.numel() // 2), u64(x.perm.data_ptr()),
             ctypes.c_int32(x.perm.numel()), u64(x.scales.data_ptr()), ctypes.c_int32(x.scales.numel()),
             u64(x.shared.data_ptr()), ctypes.c_int64(nsh)], False,
        )  # fmt: skip
        if fc2_lamport:  # the shared expert's stand-in on its side stream
            fork.record()
            with torch.cuda.stream(side):
                fork.wait()
                _launch(
                    k["pl1_shared"], 16, 256,
                    [u64(x.shared.data_ptr()), u64(clean[3].data_ptr()), ctypes.c_int64(nsh),
                     u64(sleep.data_ptr()), ctypes.c_int32(int(early))], True,
                )  # fmt: skip
                done.record()
        _launch(
            k["pl1_producer"], 64, 256,
            [u64(res.data_ptr()), u64(clean[0].data_ptr()), ctypes.c_int64(res.numel() // 2), u64(x.perm.data_ptr()),
             u64(clean[1].data_ptr()), ctypes.c_int32(x.perm.numel()), u64(x.scales.data_ptr()),
             u64(clean[2].data_ptr()), ctypes.c_int32(x.scales.numel()), u64(sleep.data_ptr())], True,
        )  # fmt: skip
        _launch(
            k["pl1_primary"], 1, 256,
            [u64(sleep.data_ptr()), ctypes.c_int32(int(early)), u64(0 if buf is None else buf.data_ptr()),
             u64(0 if rows is None else rows.data_ptr()), ctypes.c_int64(0 if rows is None else rows.numel() // 2)],
            True,
        )  # fmt: skip
        if fc2_lamport:
            torch.cuda.current_stream().wait_event(done)
        return rsar.hc_allreduce_rsar(*args, lamport)

    stale, kept = {}, {}
    for early in (False, True):
        step(early)  # eager warm-up of the chain
        torch.cuda.synchronize()
        if buf is not None:
            buf.view(torch.int16).fill_(-1)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = step(early)
        bad = held = 0
        for r in range(replays):
            delay = (
                20000 + ((rank * 7 + r * 13) % 16) * 4000
            )  # 20..80 us before the producer writes
            # 100..160 us before the shared row lands
            late = 100000 + ((rank * 5 + r * 7) % 16) * 4000
            sleep.copy_(torch.tensor([delay, 5000, late], dtype=torch.int32))
            torch.cuda.synchronize()
            comm.Barrier()
            graph.replay()
            torch.cuda.synchronize()
            bad += int(not all(torch.equal(g, w) for g, w in zip(out, want)))
            if buf is not None:
                held += int(not _handed_back(buf))
                # a stale read of the routing may skip a row: start clean
                buf.view(torch.int16).fill_(-1)
        stale[early] = sum(comm.allgather(bad))
        kept[early] = sum(comm.allgather(held))
        del graph
    if rank == 0:
        print(
            f"rsar16 pdl n {n} Lamport {fc2_lamport}: stale replays over 16 ranks x {replays}: FC2 contract "
            f"{stale[False]}, negative control (primary releases before its wait) {stale[True]}"
        )
    assert stale[False] == 0, (
        f"{stale[False]} replays read a pre-wait operand before its producer finished"
    )
    assert kept[False] == 0, f"{kept[False]} replays left a polled FC2 vector unreleased"
    return True


@pytest.mark.parametrize("fc2_lamport", [False, True])
def test_rsar16_pre_wait_reads_are_ordered(fc2_lamport):
    try:
        assert _pdl_body(6, 64, fc2_lamport) is True
    except Exception:
        traceback.print_exc()
        raise


def _draft_body(n, topk, fc2_lamport):
    """The draft's MoE-finalize boundary on an 8-rank TP16 replica (two trays): the rsar branch against its
    references."""
    from unittest.mock import patch

    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_post_collapse_norm import (  # noqa: E501
        hc_post_collapse_norm,
    )
    from tensorrt_llm._torch.modules.mhc import mhc_lowm

    rank = MPI.COMM_WORLD.Get_rank()
    comm = MPI.COMM_WORLD.Split(rank // 8, rank)
    torch.cuda.set_device(rank % torch.cuda.device_count())
    mapping = Mapping(
        world_size=16, tp_size=8, pp_size=2, rank=rank, gpus_per_node=torch.cuda.device_count()
    )
    lamport = mhc_lamport_allreduce(mapping, AllReduceStrategy.MNNVL)
    assert lamport is not None and lamport.mnnvl and lamport.nranks == 8
    args = _operands(n, 13, rank % 8, True, topk)
    launched = []
    real = mhc_lowm._rsar_boundary

    def spy(*a, **k):
        r = real(*a, **k)
        launched.append(r)
        return r

    def ref(x, *a):
        return hc_post_collapse_norm(_rank_order_sum(comm, x.finalize()), *a)

    with patch.object(mhc_lowm, "_rsar_boundary", spy):
        got = hc_allreduce_post_collapse_norm(*args, lamport)
    assert launched == [True], "the engine took its rsar branch"
    with patch.object(mhc_lowm, "_rsar_boundary", lambda *x, **k: False):
        cute = hc_allreduce_post_collapse_norm(*args, lamport)
    for g, c, w in zip(got, cute, ref(*args)):
        assert torch.equal(g, c), "rsar != the CuTe DSL boundary"
        assert torch.equal(g, w), "rsar != the FP32 rank-order reference"
    assert _same_on_every_rank(comm, got)
    buf = named = None

    def boundary(x, *a):
        if buf is None:
            return hc_allreduce_post_collapse_norm(x, *a, lamport)
        return hc_allreduce_post_collapse_norm(_lamport_partial(x, buf, named), *a, lamport)

    if fc2_lamport:
        x = args[0]
        named = x.perm[x.perm >= 0].long()
        buf = torch.full_like(x.fc2.view(torch.int16), -1).view(torch.bfloat16)
        with patch.object(mhc_lowm, "_rsar_boundary", spy):
            polled = boundary(*args)
        assert _handed_back(buf), "rsar polled and handed back the rows"
        for g, w in zip(polled, got):
            assert torch.equal(g, w), "Lamport rows != the rows read after the wait"
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        boundary(*args)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = boundary(*args)
    for step in range(8):
        gx = torch.Generator(device="cuda").manual_seed(2000 * (step + 1) + rank % 8)
        args[0].shared.copy_(
            torch.randint(-64, 64, args[0].shared.shape, generator=gx, device="cuda") / 16
        )
        args[0].fc2.copy_(
            torch.randint(-128, 128, args[0].fc2.shape, generator=gx, device="cuda") / 16
        )
        torch.cuda.synchronize()
        MPI.COMM_WORLD.Barrier()
        torch.cuda._sleep(((rank * 7 + step * 5) % 16) * 4000)
        graph.replay()
        torch.cuda.synchronize()
        assert buf is None or _handed_back(buf), "a replay left a polled FC2 vector unreleased"
        for g, w in zip(out, ref(*args)):
            assert torch.equal(g, w), "graph replay != the reference"
        assert _same_on_every_rank(comm, out)
    return True


@pytest.mark.parametrize(
    "n,topk,fc2_lamport", [(5, 3, False), (6, 3, False), (6, 6, False), (5, 3, True)]
)
def test_rsar16_draft_boundary_8_ranks(n, topk, fc2_lamport):
    """(`-k rsar16` selects it with the rest of this MPI job's cells.)"""
    try:
        assert _draft_body(n, topk, fc2_lamport) is True
    except Exception:
        traceback.print_exc()
        raise
