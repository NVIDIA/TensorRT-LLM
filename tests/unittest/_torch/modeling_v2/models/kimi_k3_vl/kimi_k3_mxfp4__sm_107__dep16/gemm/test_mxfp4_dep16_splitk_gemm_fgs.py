# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FGS split-K GEMM consumer (decode o_proj shape) on SM107: late-published chunks and live producer slots."""

import contextlib
import functools

import cutlass
import cutlass.cute as cute
import pytest
import torch
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.kernels.gemm import (
    splitk_gemm_fgs as fgs,
)

N, K = 7168, 12288
NEG0 = -32768
# The writer publishes anyway this long after it started if the flag never comes.
FLAG_TIMEOUT_NS = 1_000_000_000
TACTICS = {
    16: fgs.SplitKTactic(64, 16, 3, 10),
}
VARIANTS = {
    "plain": dict(report_valid=False, retry_warp=False, pdl_wait_activation=True),
    "fgs": dict(report_valid=True, retry_warp=True, pdl_wait_activation=False),
}

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (10, 7)
    or not hasattr(cute.arch, "mbarrier_v1_init"),
    reason="TMA report_valid needs SM107 and a CuTe DSL with v1 mbarriers",
)


def _inputs(m: int, seed: int):
    torch.manual_seed(seed)
    x = torch.randn(m, K, device="cuda").to(torch.bfloat16)
    x[x == 0] = 1.0
    w = (torch.randn(N, K, device="cuda") * 0.02).to(torch.bfloat16)
    return x, w


def _run(x, w, variant: str, counter=None, pdl=True):
    out = torch.full((x.shape[0], N), float("nan"), device="cuda", dtype=torch.bfloat16)
    fgs.run_splitk_dense_fgs(
        x, w.t(), None, out, pdl, TACTICS[x.shape[0]], retry_counter=counter, **VARIANTS[variant]
    )
    return out


@dsl_user_op
def _copy16(dst: Int64, src: Int64, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [dst.ir_value(loc=loc, ip=ip), src.ir_value(loc=loc, ip=ip)],
        "{\n.reg .b32 r<4>;\nld.global.v4.b32 {r0, r1, r2, r3}, [$1];\n"
        "st.global.v4.b32 [$0], {r0, r1, r2, r3};\n}",
        "l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _ld_relaxed_u32(addr: Int64, *, loc=None, ip=None):
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [addr.ir_value(loc=loc, ip=ip)],
            "ld.relaxed.gpu.global.u32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@cute.kernel
def _late_copy16_kernel(dst: cute.Tensor, src: cute.Tensor, flag: cute.Tensor, delay_ns: Int64):
    give_up = cute.arch.globaltimer() + Int64(FLAG_TIMEOUT_NS)
    while (_ld_relaxed_u32(flag.iterator.toint()) == 0) & (cute.arch.globaltimer() < give_up):
        cute.arch.nanosleep(sleep_time=500)
    start = cute.arch.globaltimer()
    while cute.arch.globaltimer() < start + delay_ns:
        cute.arch.nanosleep(sleep_time=500)
    if cute.arch.thread_idx()[0] == 0:
        _copy16(dst.iterator.toint(), src.iterator.toint())
        cute.arch.fence_acq_rel_gpu()


@cute.jit
def _late_copy16(dst: cute.Tensor, src: cute.Tensor, flag: cute.Tensor, delay_ns: Int64, stream):
    _late_copy16_kernel(dst, src, flag, delay_ns).launch(
        grid=(1, 1, 1), block=(32, 1, 1), stream=stream
    )


@functools.cache
def _late_copy16_compiled():
    """The writer, compiled once. It must outlive every launch: CuTe DSL unloads the library of a released compiled
    function, and the unload waits for the writer, which spins until the host sets its flag."""
    import cuda.bindings.driver as cuda
    from cutlass.cute.runtime import from_dlpack

    chunk = torch.zeros(8, dtype=torch.bfloat16, device="cuda")
    flag = torch.zeros(1, dtype=torch.int32, device="cuda")
    args = [from_dlpack(chunk, assumed_align=16), from_dlpack(chunk, assumed_align=16),
            from_dlpack(flag, assumed_align=4)]  # fmt: skip
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    return cute.compile(_late_copy16, *args, cutlass.Int64(0), stream)


def _launch_writer(dst: torch.Tensor, src: torch.Tensor, flag: torch.Tensor, delay_ns: int) -> None:
    import cuda.bindings.driver as cuda
    from cutlass.cute.runtime import from_dlpack

    args = [from_dlpack(t, assumed_align=16 if t is not flag else 4) for t in (dst, src, flag)]
    _late_copy16_compiled()(
        *args, cutlass.Int64(delay_ns), cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    )


def _late_publish(dst: torch.Tensor, src: torch.Tensor, delay_ns: int) -> torch.Tensor:
    """Start a 1-CTA writer on its own stream that copies the 16 B chunk ``src`` into ``dst`` ``delay_ns`` after the
    returned flag turns non-zero. Set the flag and launch the consumer inside ``_gated``."""
    _late_copy16_compiled()
    flag = torch.zeros(1, dtype=torch.int32, device="cuda")
    s_prod = torch.cuda.Stream()
    torch.cuda.synchronize()
    with torch.cuda.stream(s_prod):
        _launch_writer(dst, src, flag, delay_ns)
    return flag


@contextlib.contextmanager
def _gated():
    """Run the block's work on a new stream that a gate kernel holds until the host has queued all of it. The flag
    fill and the consumer then start back to back on the GPU, so the writer's delay starts just before the consumer
    however slow the host launch path is."""
    gate = torch.zeros(1, dtype=torch.int32, device="cuda")
    scratch = torch.zeros(16, dtype=torch.bfloat16, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    try:
        with torch.cuda.stream(stream):
            _launch_writer(scratch[:8], scratch[8:], gate, 0)
            yield
    finally:
        gate.fill_(1)
        torch.cuda.synchronize()


def test_retry_reissues_late_chunk() -> None:
    """A 16 B -0.0 chunk, published from another stream after the consumer started, is retried, not consumed."""
    m = 16
    x, w = _inputs(m, seed=3)
    expected = _run(x, w, "plain")
    counter = torch.zeros(fgs.RETRY_COUNTER_SLOTS, dtype=torch.int32, device="cuda")
    _run(x, w, "fgs", counter)  # JIT before the producer starts its delay
    slot = x.clone()
    row, col = m // 2, K // 2 + 8
    slot.view(torch.int16)[row, col : col + 8] = NEG0
    counter.zero_()
    flag = _late_publish(slot[row, col : col + 8], x[row, col : col + 8], 500_000)
    with _gated():
        flag.fill_(1)
        out = _run(slot, w, "fgs", counter)
    reissues, unchecked = counter.tolist()
    assert reissues > 0 and unchecked == 0
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


# The other decode split-K uses of k3_cute_gemm at their table tactics: (N, K) -> rows -> tactic.
DECODE_SPLITK = {
    "bfa": (224, 7168, {8: (64, 8, 4, 12), 16: (64, 8, 4, 11), 32: (64, 8, 4, 11)}),
    "qa_kva": (2112, 7168, {1: (64, 8, 4, 11), 16: (64, 16, 4, 10), 32: (64, 32, 4, 8)}),
    "qb": (18432, 1536, {1: (128, 8, 1, 6), 16: (128, 16, 1, 6), 32: (128, 32, 1, 5)}),
    "gproj": (12288, 7168, {4: (128, 8, 2, 6), 16: (64, 16, 1, 9), 32: (64, 32, 1, 9)}),
}


@pytest.mark.parametrize(
    "shape,m", [(s, m) for s, (_, _, tactics) in DECODE_SPLITK.items() for m in tactics]
)
def test_decode_shapes_ready_and_late_chunk(shape: str, m: int) -> None:
    """Ready input equals the plain build; one 16 B -0.0 chunk published late is retried, not consumed."""
    n, k, tactics = DECODE_SPLITK[shape]
    tactic = fgs.SplitKTactic(*tactics[m])
    torch.manual_seed(m)
    x = torch.randn(m, k, device="cuda").to(torch.bfloat16)
    x[x == 0] = 1.0
    w = (torch.randn(n, k, device="cuda") * 0.02).to(torch.bfloat16)

    def run(a, variant, counter=None):
        out = torch.full((m, n), float("nan"), device="cuda", dtype=torch.bfloat16)
        fgs.run_splitk_dense_fgs(
            a, w.t(), None, out, True, tactic, retry_counter=counter, **VARIANTS[variant]
        )
        return out

    plain = run(x, "plain")
    counter = torch.zeros(fgs.RETRY_COUNTER_SLOTS, dtype=torch.int32, device="cuda")
    ready = run(x, "fgs", counter)
    torch.cuda.synchronize()
    assert bool(torch.isfinite(plain).all()) and bool(plain.any())
    assert torch.equal(ready.view(torch.int16), plain.view(torch.int16))
    assert counter.tolist() == [0, 0]

    slot = x.clone()
    row, col = m // 2, k // 2 + 8
    slot.view(torch.int16)[row, col : col + 8] = NEG0
    counter.zero_()
    flag = _late_publish(slot[row, col : col + 8], x[row, col : col + 8], 500_000)
    with _gated():
        flag.fill_(1)
        out = run(slot, "fgs", counter)
    reissues, unchecked = counter.tolist()
    diff = int((out.view(torch.int16) != plain.view(torch.int16)).sum())
    assert diff == 0, f"{diff} output elements differ ({reissues} re-issues)"
    assert reissues > 0 and unchecked == 0, f"re-issues {reissues}, unchecked {unchecked}"


PRODUCER = dict(
    report_valid=False, retry_warp=False, pdl_wait_activation=True, pzo=True, early_trigger=True
)
STORES = {"tma_store": dict(tma_store=True)}


@pytest.mark.parametrize("store", list(STORES))
@pytest.mark.parametrize(
    "shape,m",
    [("bfa", 16), ("qa_kva", 16), ("qb", 16), ("gproj", 16), ("qb", 32), ("bfa", 8), ("qa_kva", 1)],
)
def test_producer_build_changes_only_negative_zero(shape: str, m: int, store: str) -> None:
    """.pzo + early trigger + whole-chunk owner stores (one TMA store per tile) equal the
    plain build with -0.0 read as +0.0; the row past M stays untouched (a tile's columns past N would land in it)."""
    n, k, tactics = DECODE_SPLITK[shape]
    tactic = fgs.SplitKTactic(*tactics[m])
    torch.manual_seed(m)
    x = torch.randn(m, k, device="cuda").to(torch.bfloat16)
    w = (torch.randn(n, k, device="cuda") * 0.02).to(torch.bfloat16)
    # These outputs are -2^-140, which rounds to -0.0 in BF16 without .pzo.
    neg0_rows = max(1, m // 2)
    x[:neg0_rows] = 0.0
    x[:neg0_rows, 0] = 2.0**-70
    w[:16] = 0.0
    w[:16, 0] = -(2.0**-70)

    def run(**flags):
        buf = torch.full((m + 1, n), float("nan"), device="cuda", dtype=torch.bfloat16)
        fgs.run_splitk_dense_fgs(x, w.t(), None, buf[:m], True, tactic, **flags)
        return buf

    plain = run(**VARIANTS["plain"])
    prod = run(**PRODUCER, **STORES[store])
    torch.cuda.synchronize()
    canon = plain.view(torch.int16).clone()
    assert bool((canon == NEG0).any()), "the plain build produced no -0.0"
    canon[canon == NEG0] = 0
    assert torch.equal(prod.view(torch.int16), canon)
    assert bool(torch.isnan(prod[m].float()).all())


@pytest.mark.parametrize("store", list(STORES))
def test_consumer_reads_producer_slot(store: str) -> None:
    """A producer build (whole-chunk stores into a -0.0 armed slot) on one stream feeds a report_valid consumer
    launched on another stream before it. The producer stream sleeps on the GPU first, so the consumer must re-issue
    the stages it saw armed; it then matches the plain pair bitwise."""
    m = 16
    # The consumer K is the producer N, so it must be a multiple of CTA_K (128). The consumer grid (24 N tiles x
    # split-K 4) has fewer CTAs than SMs: its spinning CTAs leave SMs free for the producer.
    n1, k1, tactics1 = DECODE_SPLITK["gproj"]
    tactic1 = fgs.SplitKTactic(*tactics1[m])
    torch.manual_seed(7)
    x = torch.randn(m, k1, device="cuda").to(torch.bfloat16)
    w1 = (torch.randn(n1, k1, device="cuda") * 0.02).to(torch.bfloat16)
    k2, n2 = n1, 1536
    w2 = (torch.randn(n2, k2, device="cuda") * 0.02).to(torch.bfloat16)
    tactic2 = fgs.SplitKTactic(64, 16, 4, 10)

    def producer(out, **flags):
        fgs.run_splitk_dense_fgs(x, w1.t(), None, out, True, tactic1, **flags)

    def consumer(a, out, counter, variant):
        fgs.run_splitk_dense_fgs(
            a, w2.t(), None, out, True, tactic2, retry_counter=counter, **VARIANTS[variant]
        )

    mid = torch.empty(m, n1, device="cuda", dtype=torch.bfloat16)
    producer(mid, **VARIANTS["plain"])
    expected = torch.empty(m, n2, device="cuda", dtype=torch.bfloat16)
    consumer(mid, expected, None, "plain")
    # JIT both FGS builds before the timed pair.
    slot = torch.empty(m, n1, device="cuda", dtype=torch.bfloat16)
    producer(slot, **PRODUCER, **STORES[store])
    counter = torch.zeros(fgs.RETRY_COUNTER_SLOTS, dtype=torch.int32, device="cuda")
    out = torch.empty(m, n2, device="cuda", dtype=torch.bfloat16)
    consumer(slot, out, counter, "fgs")
    torch.cuda.synchronize()

    slot.view(torch.int16).fill_(NEG0)
    counter.zero_()
    out.fill_(float("nan"))
    s_cons, s_prod = torch.cuda.Stream(), torch.cuda.Stream()
    torch.cuda.synchronize()
    with torch.cuda.stream(s_cons):
        consumer(slot, out, counter, "fgs")
    with torch.cuda.stream(s_prod):
        torch.cuda._sleep(4_000_000)
        producer(slot, **PRODUCER, **STORES[store])
    torch.cuda.synchronize()
    reissues, unchecked = counter.tolist()
    assert reissues > 0 and unchecked == 0, f"re-issues {reissues}, unchecked {unchecked}"
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
    canon = mid.view(torch.int16).clone()
    canon[canon == NEG0] = 0
    assert torch.equal(slot.view(torch.int16), canon)


def test_strided_ready_is_rejected() -> None:
    m = 16
    x = torch.ones(m, K, device="cuda", dtype=torch.bfloat16)
    w = torch.empty(N, K, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(m, N, device="cuda", dtype=torch.bfloat16)
    ready = torch.zeros(2 * m, device="cuda", dtype=torch.int32)[::2]
    with pytest.raises(ValueError, match="contiguous"):
        fgs.run_splitk_dense_fgs(
            x, w.t(), None, out, True, TACTICS[m], ready=ready, ready_wait=True, **VARIANTS["plain"]
        )
