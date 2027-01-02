# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FGS consumer build of the SM107 BF16 persistent GEMM / BMM at the Kimi K3 attention-core shapes.

Hazards: A starts as the -0.0 sentinel and a writer kernel on another stream publishes it block by block, late and
out of order; the consumer must re-issue (counted) and still match the in-tree runner bitwise at the same tactic. The
op's ready-input results are in the ``K3Linear`` / ``K3Bmm`` cell tests.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import pytest
import torch
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.kernels.gemm import (
    dense_gemm_fgs as fgs,
)

NEG0 = -32768
# The writer publishes anyway this long after it started if the flag never comes.
FLAG_TIMEOUT_NS = 1_000_000_000
# The consumer's stream holds this long before it sets the flag, so the consumer is queued before the writer's clock
# starts.
HOST_SLACK_NS = 2_000_000

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (10, 7)
    or not hasattr(cute.arch, "mbarrier_v1_init"),
    reason="TMA report_valid needs SM107 and CuTe DSL 4.9",
)

DECODE_1CTA = ("base", False, (128, 128), (1, 1), 0)
SMALL_1CTA = ("base", False, (64, 128), (1, 1), 0)
PREFILL_2CTA = ("base", True, (256, 256), (2, 1), 0)

# name -> (kind, L, M, N, K, tactic): k3_cute_gemm shapes; "fb" A is the f_a columns of the [M, 224] bfa output,
# "wuk" / "wuv" A and out are head-major views of token-major buffers.
CASES = {
    "qkvg_m16": ("dense", 1, 16, 49152, 7168, DECODE_1CTA),
    "fb_m16": ("fb", 1, 16, 12288, 128, SMALL_1CTA),
    "fb_m16_x4": ("fb", 1, 16, 12288, 128, ("base", False, (64, 128), (1, 4), 0)),
    "wuk_m16": ("wuk", 96, 16, 512, 128, SMALL_1CTA),
    "wuv_m16": ("wuv", 96, 16, 128, 512, SMALL_1CTA),
    "qkvg_pf": ("dense", 1, 1024, 49152, 7168, PREFILL_2CTA),
    "oproj_pf": ("dense", 1, 1024, 7168, 12288, PREFILL_2CTA),
}
VARIANTS = {
    "c": dict(report_valid=True, retry_warp=True, wait_input=False),
}


class Case:
    """Operands of one case: ``a`` / ``out`` are [L, M, K] / [L, M, N] views as the model passes them."""

    def __init__(self, name: str, seed: int = 0):
        kind, L, M, N, K, tactic = CASES[name]
        self.kind, self.tactic = kind, tactic
        g = torch.Generator(device="cuda").manual_seed(seed)

        def randn(*shape, scale=1.0):
            t = (torch.randn(*shape, device="cuda", generator=g) * scale).to(torch.bfloat16)
            t[t == 0] = 1.0  # published data never carries the -0.0 sentinel
            return t

        if kind == "dense":
            self.base = randn(M, K)
            self.a = self.base.unsqueeze(0)
            self.w = randn(1, N, K, scale=0.02)
            self.out_shape = (M, N)
        elif kind == "fb":
            self.base = randn(M, 224)
            self.a = self.base[:, :K].unsqueeze(0)
            self.w = randn(1, N, K, scale=0.02)
            self.out_shape = (M, N)
        elif kind == "wuk":
            self.base = randn(M, L, 192)
            self.a = self.base[:, :, :K].transpose(0, 1)
            self.w = randn(L, N, K, scale=0.05)
            self.out_shape = (M, L, 576)
        else:
            self.base = randn(M, L, K)
            self.a = self.base.transpose(0, 1)
            self.w = randn(L, N, K, scale=0.05)
            self.out_shape = (M, L, N)
        self.L, self.M, self.N, self.K = L, M, N, K

    def new_out(self):
        buf = torch.full(self.out_shape, float("nan"), device="cuda", dtype=torch.bfloat16)
        if self.kind in ("dense", "fb"):
            return buf, buf.unsqueeze(0)
        if self.kind == "wuk":
            return buf, buf[:, :, : self.N].transpose(0, 1)
        return buf, buf.transpose(0, 1)

    def written(self, buf: torch.Tensor) -> torch.Tensor:
        """The part of an output buffer the GEMM writes (W_UK fills only the first N of 576 columns)."""
        return buf[:, :, : self.N] if self.kind == "wuk" else buf

    def with_a(self, base: torch.Tensor) -> torch.Tensor:
        """``self.a``'s view of another buffer shaped like ``self.base``."""
        return base.as_strided(self.a.shape, self.a.stride(), self.a.storage_offset())


def run_stock(case: Case, a: torch.Tensor, out: torch.Tensor, w=None) -> None:
    """The in-tree runner at the case tactic (``k3_cute_gemm`` routing: dense GEMM, else the batched runner)."""
    w = case.w if w is None else w
    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
        CuteDSLBf16RubinBmmRunner,
        CuteDSLBf16RubinGemmRunner,
    )

    if case.kind == "dense":
        CuteDSLBf16RubinGemmRunner(output_dtype=torch.bfloat16)(
            [a[0], w[0], out[0]], tactic=(*case.tactic, 1)
        )
    else:
        CuteDSLBf16RubinBmmRunner()([a, w, out], tactic=case.tactic)


def run_variant(case: Case, a, out, variant: str, counter=None, **extra) -> None:
    fgs.run_gemm_fgs(
        a, case.w, out, case.tactic, retry_counter=counter, **VARIANTS[variant], **extra
    )


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16)


def reference(case: Case) -> torch.Tensor:
    buf, out = case.new_out()
    run_stock(case, case.a, out)
    torch.cuda.synchronize()
    return buf


@dsl_user_op
def _ld_global_v4(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    return [Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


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


@dsl_user_op
def _st_global_v4(addr: Int64, v, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip)] + [x.ir_value(loc=loc, ip=ip) for x in v],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


class BlockWriter:
    """Test producer: copies ``src`` -> ``dst`` ([L, M, K] views, K innermost) one (block_rows x block_cols) block
    per CTA. Block p (l-major, then rows, then K) is published ``delay + ranks[p] * step`` after ``flag`` turns
    non-zero (set on the consumer's stream right before the consumer), 16 B per store instruction. It never writes
    sentinels."""

    def __init__(self, block_rows: int, block_cols: int, threads: int = 128):
        assert block_cols % 8 == 0
        self.block_rows, self.block_cols, self.threads = block_rows, block_cols, threads

    @cute.jit
    def __call__(
        self, src, dst, ranks, flag, delay_ns: Int64, step_ns: Int64, stream: cuda.CUstream
    ):
        self.kernel(src, dst, ranks, flag, delay_ns, step_ns).launch(
            grid=(cute.size(ranks), 1, 1), block=(self.threads, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        src: cute.Tensor,
        dst: cute.Tensor,
        ranks: cute.Tensor,
        flag: cute.Tensor,
        delay_ns: Int64,
        step_ns: Int64,
    ):
        p, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        m = src.shape[1]
        k = src.shape[2]
        blocks_m = (m + self.block_rows - 1) // self.block_rows
        blocks_k = (k + self.block_cols - 1) // self.block_cols
        kb = p % blocks_k
        mb = (p // blocks_k) % blocks_m
        lb = p // (blocks_k * blocks_m)

        give_up = cute.arch.globaltimer() + Int64(FLAG_TIMEOUT_NS)
        while (_ld_relaxed_u32(flag.iterator.toint()) == 0) & (cute.arch.globaltimer() < give_up):
            cute.arch.nanosleep(sleep_time=200)
        target = cute.arch.globaltimer() + delay_ns + Int64(ranks[p]) * step_ns
        while cute.arch.globaltimer() < target:
            cute.arch.nanosleep(sleep_time=200)

        rows = m - mb * self.block_rows
        if rows > self.block_rows:
            rows = Int32(self.block_rows)
        cols = k - kb * self.block_cols
        if cols > self.block_cols:
            cols = Int32(self.block_cols)
        chunks = cols // 8
        src_base = src.iterator.toint()
        dst_base = dst.iterator.toint()
        for c in cutlass.range(tid, rows * chunks, self.threads, unroll=1):
            r = c // chunks
            row = mb * self.block_rows + r
            col = kb * self.block_cols + (c - r * chunks) * 8
            src_off = (
                Int64(lb) * Int64(src.stride[0]) + Int64(row) * Int64(src.stride[1]) + Int64(col)
            )
            dst_off = (
                Int64(lb) * Int64(dst.stride[0]) + Int64(row) * Int64(dst.stride[1]) + Int64(col)
            )
            _st_global_v4(dst_base + dst_off * 2, _ld_global_v4(src_base + src_off * 2))
        cute.arch.fence_acq_rel_gpu()


_WRITERS = {}


def num_blocks(a: torch.Tensor, block_rows: int, block_cols: int) -> int:
    L, M, K = a.shape
    return L * -(-M // block_rows) * -(-K // block_cols)


def late_write(
    src, dst, ranks, delay_us: float, step_us: float, block_rows: int, block_cols: int, flag=None
):
    """Launch the writer on the current stream; without ``flag`` it starts at once."""
    if flag is None:
        flag = torch.ones(1, dtype=torch.int32, device="cuda")
    args = [from_dlpack(t, assumed_align=16).mark_layout_dynamic(leading_dim=2) for t in (src, dst)]
    ranks_t = from_dlpack(ranks, assumed_align=4).mark_layout_dynamic()
    flag_t = from_dlpack(flag, assumed_align=4)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    key = (block_rows, block_cols)
    if key not in _WRITERS:
        _WRITERS[key] = cute.compile(
            BlockWriter(block_rows, block_cols), *args, ranks_t, flag_t, Int64(0), Int64(0), stream
        )
    _WRITERS[key](
        *args, ranks_t, flag_t, Int64(int(delay_us * 1e3)), Int64(int(step_us * 1e3)), stream
    )


@cute.kernel
def _gpu_sleep_kernel(ns: Int64):
    end = cute.arch.globaltimer() + ns
    while cute.arch.globaltimer() < end:
        cute.arch.nanosleep(sleep_time=1000)


@cute.jit
def _gpu_sleep_launch(ns: Int64, stream: cuda.CUstream):
    _gpu_sleep_kernel(ns).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)


_SLEEP = []


def gpu_sleep(ns: int) -> None:
    """Hold the current stream for ``ns`` on the GPU."""
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    if not _SLEEP:
        _SLEEP.append(cute.compile(_gpu_sleep_launch, Int64(0), stream))
    _SLEEP[0](Int64(ns), stream)


def block_shape(case: Case):
    """Publication granularity: K slices of all rows for decode (head-by-head producers, at least 8 slices), row
    blocks for prefill."""
    if case.M >= 256:
        return 128, case.K
    return case.M, min(128, max(32, case.K // 8))


def ranks_for(pattern: str, n: int, seed: int = 0) -> torch.Tensor:
    if pattern == "forward":
        r = torch.arange(n)
    elif pattern == "reverse":
        r = torch.arange(n - 1, -1, -1)
    elif pattern == "random":
        r = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    elif pattern == "one_late":
        r = torch.zeros(n, dtype=torch.int64)
        r[n // 2] = 50
    else:
        raise ValueError(pattern)
    return r.to(torch.int32).cuda()


def run_hazard(
    case: Case,
    pattern: str,
    variant: str = "c",
    delay_us: float = 300.0,
    step_us: float = 2.0,
    **extra,
):
    """Writer on its own stream first, consumer second; returns (output buffer, re-issues, published A).

    The consumer's stream sleeps on the GPU before it sets the writer's flag, so the consumer is already queued
    when the writer's clock starts, however slow the host is."""
    ref_a = case.a
    slot_base = torch.full_like(case.base, -0.0)
    slot_a = case.with_a(slot_base)
    br, bc = block_shape(case)
    ranks = ranks_for(pattern, num_blocks(ref_a, br, bc))
    counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    buf, out = case.new_out()
    # Compile both kernels before the timed pair, so the writer cannot finish while the host JITs.
    warm_base = case.base.clone()
    late_write(ref_a, case.with_a(warm_base), ranks, 0.0, 0.0, br, bc)
    gpu_sleep(0)
    run_variant(case, case.with_a(warm_base), case.new_out()[1], variant, **extra)
    torch.cuda.synchronize()

    flag = torch.zeros(1, dtype=torch.int32, device="cuda")
    torch.cuda.synchronize()
    sp, sc = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(sp):
        late_write(ref_a, slot_a, ranks, delay_us, step_us, br, bc, flag)
    with torch.cuda.stream(sc):
        gpu_sleep(HOST_SLACK_NS)
        flag.fill_(1)
        run_variant(case, slot_a, out, variant, counter=counter, **extra)
    torch.cuda.synchronize()
    return buf, int(counter.item()), bool(torch.equal(bits(slot_a), bits(ref_a)))


def _negative_zero_case(name: str):
    """A case with outputs that round to -0.0 in the stock build, and the stock output bits with those as +0.0."""
    case = Case(name)
    # These outputs are -2^-140, which rounds to -0.0 in BF16 without .pzo.
    case.w[:, :16] = 0.0
    case.w[:, :16, 0] = -(2.0**-70)
    neg = case.base.clone()
    neg[: max(1, case.M // 4)] = 0.0
    neg[: max(1, case.M // 4), ..., 0] = 2.0**-70
    case.base, case.a = neg, case.with_a(neg)
    canon = bits(reference(case))
    assert bool((canon == NEG0).any()), "the stock build produced no -0.0"
    canon[canon == NEG0] = 0
    return case, canon


MIDDLE_KERNELS = ["qkvg_m16", "fb_m16_x4", "wuk_m16", "oproj_pf"]


@pytest.mark.parametrize("name", MIDDLE_KERNELS)
def test_middle_kernel_pzo_early_trigger(name: str) -> None:
    """Consumer of its input and early-triggering PZO producer of its output: equal up to -0.0,
    which it never stores."""
    case, canon = _negative_zero_case(name)
    buf, out = case.new_out()
    fgs.run_gemm_fgs(
        case.a,
        case.w,
        out,
        case.tactic,
        report_valid=False,
        retry_warp=True,
        wait_input=False,
        pzo=True,
        early_trigger=True,
    )
    torch.cuda.synchronize()
    assert torch.equal(bits(buf), canon)
    assert not bool((bits(out) == NEG0).any())


@pytest.mark.parametrize("name", MIDDLE_KERNELS)
def test_middle_kernel_late_producer(name: str) -> None:
    """The same kernel checking its input by TMA ``report_valid`` behind a late writer."""
    case, canon = _negative_zero_case(name)
    buf, reissues, published = run_hazard(case, "random", pzo=True, early_trigger=True)
    assert published, f"{name}: the writer did not publish A"
    assert torch.equal(bits(buf), canon), f"{name}: output differs ({reissues} re-issues)"
    assert not bool((bits(case.written(buf)) == NEG0).any())
    assert reissues > 0, f"{name}: the writer finished before the consumer read (no re-issue)"


@pytest.mark.parametrize("pattern", ["forward", "reverse", "random", "one_late"])
@pytest.mark.parametrize(
    "name", ["qkvg_m16", "fb_m16", "fb_m16_x4", "wuk_m16", "wuv_m16", "qkvg_pf", "oproj_pf"]
)
def test_late_out_of_order_producer(name: str, pattern: str) -> None:
    case = Case(name, seed=1)
    ref = reference(case)
    buf, reissues, published = run_hazard(case, pattern)
    assert published, f"{name}/{pattern}: the writer did not publish A"
    diff = int((bits(buf) != bits(ref)).sum())
    assert diff == 0, f"{name}/{pattern}: {diff} output elements differ ({reissues} re-issues)"
    assert reissues > 0, (
        f"{name}/{pattern}: the writer finished before the consumer read (no re-issue)"
    )


@pytest.mark.parametrize("name", ["qkvg_m16", "oproj_pf"])
def test_one_late_chunk(name: str) -> None:
    """A valid slot except one 16 B chunk; the writer republishes every block 300 us after the consumer starts."""
    case = Case(name, seed=2)
    ref = reference(case)
    slot_base = case.base.clone()
    slot_a = case.with_a(slot_base)
    r, c = case.M // 2, (case.K // 2) // 8 * 8
    bits(slot_a[0, r, c : c + 8]).fill_(NEG0)
    br, bc = block_shape(case)
    ranks = torch.zeros(num_blocks(case.a, br, bc), dtype=torch.int32, device="cuda")
    run_variant(case, case.a, case.new_out()[1], "c")
    late_write(case.a, case.with_a(case.base.clone()), ranks, 0.0, 0.0, br, bc)
    gpu_sleep(0)
    torch.cuda.synchronize()

    counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    buf, out = case.new_out()
    flag = torch.zeros(1, dtype=torch.int32, device="cuda")
    torch.cuda.synchronize()
    sp, sc = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(sp):
        late_write(case.a, slot_a, ranks, 300.0, 0.0, br, bc, flag)
    with torch.cuda.stream(sc):
        gpu_sleep(HOST_SLACK_NS)
        flag.fill_(1)
        run_variant(case, slot_a, out, "c", counter=counter)
    torch.cuda.synchronize()
    diff = int((bits(buf) != bits(ref)).sum())
    assert diff == 0, f"{name}: {diff} output elements differ ({counter.item()} re-issues)"
    assert counter.item() > 0
