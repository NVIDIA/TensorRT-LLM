# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test of the attention-residual mix: every cell of ``attn_res_mix.CELLS`` (decode and prefill token counts,
snapshot and add sites, both norm roundings, the FGS builds the decoder layer runs) against the op's FP32 reference.
The fused add must equal the ATen BF16 add bit for bit, and every FGS build must give the default build's bits. Two
more tests feed an FGS consumer an attention output, or bank and prefix rows, that land while it runs."""

import functools
import zlib

import pytest
import torch

pytest.importorskip("cutlass")

import cuda.bindings.driver as cuda  # noqa: E402
import cutlass.cute as cute  # noqa: E402
from cutlass import Int32, Int64  # noqa: E402
from cutlass._mlir.dialects import llvm  # noqa: E402
from cutlass.cute.runtime import from_dlpack  # noqa: E402
from cutlass.cutlass_dsl import T, dsl_user_op  # noqa: E402

from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.kernels.norm.attn_res_mix import (  # noqa: E501, E402
    default_config,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.ops.norm.attn_res_mix import (  # noqa: E501, E402
    HIDDEN,
    attn_res_mix,
)

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, validating  # noqa: E402

EPS = 1e-5
NEG_ZERO = -0x8000
# Rows of the previous MoE layer's mix slot.
PREV_SLOT_ROWS = 64
# Rows word of the previous slot when the mix re-arms from it (its own rows when it re-arms "rows").
PREV_SLOT_WORD = 40
# The writer publishes anyway this long after it started if the consumer counts no re-read.
REREAD_TIMEOUT_NS = 1_000_000_000


def _driven_here() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return f"sm_{major}{minor}" in {arch.value for arch in attn_res_mix.ARCHS}


pytestmark = pytest.mark.skipif(not _driven_here(), reason="attn_res_mix.ARCHS")


def _inputs(tokens: int, candidates: int, seed: int) -> dict:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    k = candidates - 1
    scales = torch.tensor([0.5 * 1.6**i for i in range(k)], device="cuda").view(k, 1, 1)

    def randn(*shape):
        return torch.randn(*shape, device="cuda", generator=gen)

    x = dict(
        bank=(randn(k, tokens, HIDDEN) * scales).to(torch.bfloat16),
        prefix=(randn(tokens, HIDDEN) * 2.0).to(torch.bfloat16),
        addend=(randn(tokens, HIDDEN) * 0.7).to(torch.bfloat16),
        res_w=(randn(HIDDEN) * 0.03).to(torch.bfloat16),
        rms_w=(1.0 + 0.2 * randn(HIDDEN)).to(torch.bfloat16),
        out_w=(1.0 + 0.2 * randn(HIDDEN)).to(torch.bfloat16),
    )
    # An FGS consumer reads a chunk that starts with -0.0 as not yet written.
    for key in ("bank", "prefix", "addend"):
        bits = x[key].view(torch.int16)
        bits.copy_(torch.where(bits == NEG_ZERO, 0, bits))
    return x


def _kwargs(spec: dict, x: dict) -> dict:
    """The arguments the decoder layer passes for the cell's build."""
    build = spec["build"]
    kwargs = dict(
        out_norm_weight=x["out_w"],
        out_norm_eps=EPS,
        addend=x["addend"] if spec["add"] else None,
    )
    if build == "default":
        return kwargs
    kwargs["out"] = torch.empty_like(x["prefix"])
    if spec["add"]:
        kwargs["updated"] = torch.empty_like(x["prefix"])
    if "consumer" in build:
        kwargs.update(
            fgs_consumer=True, fgs_counters=torch.zeros(4, dtype=torch.int32, device="cuda")
        )
    if build == "consumer_rows":
        kwargs["fgs_check_rows"] = True
    if build == "pzo_updated":
        kwargs["fgs_pzo_updated"] = True
    if "producer" in build:
        kwargs["fgs_producer"] = True
    if "rearm" in build:
        prev = torch.ones(PREV_SLOT_ROWS, HIDDEN, dtype=torch.bfloat16, device="cuda")
        rows = torch.zeros(1, dtype=torch.int32, device="cuda")
        prev_rows = (
            torch.tensor([PREV_SLOT_WORD], dtype=torch.int32, device="cuda")
            if spec["rearm_rows"] == "word"
            else None
        )
        kwargs["rearm_prev"] = (prev, rows, prev_rows)
    return kwargs


def _fresh(kwargs: dict) -> dict:
    """``kwargs`` with new output, counter and re-arm buffers, for a second call."""
    fresh = dict(kwargs)
    for key in ("out", "updated", "fgs_counters"):
        if key in fresh:
            fresh[key] = torch.zeros_like(fresh[key])
    if "rearm_prev" in fresh:
        prev, rows, prev_rows = fresh["rearm_prev"]
        fresh["rearm_prev"] = (torch.ones_like(prev), torch.zeros_like(rows), prev_rows)
    return fresh


def _outputs(result) -> tuple:
    return result if isinstance(result, tuple) else (result,)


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
def _reread_gate_kernel(counter: cute.Tensor, timed_out: cute.Tensor):
    rereads = counter.iterator.toint()
    give_up = cute.arch.globaltimer() + Int64(REREAD_TIMEOUT_NS)
    while (_ld_relaxed_u32(rereads) == 0) & (cute.arch.globaltimer() < give_up):
        cute.arch.nanosleep(sleep_time=500)
    if _ld_relaxed_u32(rereads) == 0:
        timed_out[0] = Int32(1)


@cute.jit
def _reread_gate(counter: cute.Tensor, timed_out: cute.Tensor, stream: cuda.CUstream):
    _reread_gate_kernel(counter, timed_out).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=stream)


@functools.cache
def _reread_gate_compiled():
    """The gate, compiled once. It must outlive every launch: CuTe DSL unloads the library of a released compiled
    function, and the unload waits for a running gate."""
    counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    timed_out = torch.zeros(1, dtype=torch.int32, device="cuda")
    args = [from_dlpack(t, assumed_align=4) for t in (counter, timed_out)]
    return cute.compile(_reread_gate, *args, cuda.CUstream(torch.cuda.current_stream().cuda_stream))


def _wait_for_reread(counters: torch.Tensor, timed_out: torch.Tensor, index: int = 1) -> None:
    """Hold the current stream until the FGS consumer counts a re-read round in ``counters[index]``. After
    ``REREAD_TIMEOUT_NS`` the stream continues and ``timed_out[0]`` becomes 1."""
    args = [from_dlpack(t, assumed_align=4) for t in (counters[index : index + 1], timed_out)]
    _reread_gate_compiled()(*args, cuda.CUstream(torch.cuda.current_stream().cuda_stream))


@pytest.mark.parametrize("cell", attn_res_mix.CELLS, ids=[c.why for c in attn_res_mix.CELLS])
@torch.no_grad()
def test_certified_cells(cell) -> None:
    spec = cell.spec
    x = _inputs(spec["tokens"], spec["candidates"], zlib.crc32(cell.why.encode()) % 2**31)
    args = (x["prefix"], x["bank"], x["res_w"], x["rms_w"], EPS)
    kwargs = _kwargs(spec, x)
    ref_kwargs = _fresh(kwargs)
    with validating(attn_res_mix):
        got = _outputs(attn_res_mix(*args, **kwargs))
    ref = _outputs(attn_res_mix.reference(*args, **ref_kwargs))
    if spec["add"]:
        assert torch.equal(got[0], x["prefix"] + x["addend"]), (
            "the fused add differs from the ATen add"
        )
    # The mix rounds to BF16 before the norm; the kernels' fast-math rsqrt, softmax and reciprocal can move that
    # rounding by one ulp, which the norm carries into its own rounding.
    assert_within_ulp(got[-1], ref[-1], element_ulp=4, rms_ulp=0.5)
    if "rearm_prev" in kwargs:
        prev, rows, _ = kwargs["rearm_prev"]
        ref_prev, ref_rows, _ = ref_kwargs["rearm_prev"]
        assert torch.equal(prev.view(torch.int16), ref_prev.view(torch.int16))
        assert torch.equal(rows, ref_rows)
    if spec["build"] != "default":
        default = _outputs(
            attn_res_mix(
                *args,
                out_norm_weight=x["out_w"],
                out_norm_eps=EPS,
                addend=kwargs["addend"],
            )
        )
        for a, b in zip(got, default):
            assert torch.equal(a, b)
    if kwargs.get("fgs_producer"):
        for t in got:
            assert not (t.view(torch.int16) == NEG_ZERO).any()


@torch.no_grad()
def test_fgs_producer_stores_positive_zero_for_negative_zero() -> None:
    """-0.0 prefix and addend and a zero output norm weight make the default build store -0.0 in both outputs; the
    producer build must store +0.0 there, and ``fgs_pzo_updated`` must store +0.0 in updated."""
    tokens, candidates = 8, 5
    prefix = torch.full((tokens, HIDDEN), -0.0, dtype=torch.bfloat16, device="cuda")
    bank = torch.full((candidates - 1, tokens, HIDDEN), -1.0, dtype=torch.bfloat16, device="cuda")
    zeros = torch.zeros(HIDDEN, dtype=torch.bfloat16, device="cuda")
    ones = torch.ones(HIDDEN, dtype=torch.bfloat16, device="cuda")
    args = (prefix, bank, zeros, ones, EPS)
    kwargs = dict(out_norm_weight=zeros, out_norm_eps=EPS, addend=prefix.clone())
    plain = _outputs(attn_res_mix(*args, **kwargs))
    prod = _outputs(
        attn_res_mix(
            *args,
            out=torch.empty_like(prefix),
            updated=torch.empty_like(prefix),
            fgs_producer=True,
            **kwargs,
        )
    )
    slot_row = _outputs(
        attn_res_mix(*args, updated=torch.empty_like(prefix), fgs_pzo_updated=True, **kwargs)
    )
    for a, b in zip(plain, prod):
        assert bool((a.view(torch.int16) == NEG_ZERO).any()), "the default build stored no -0.0"
        canon = a.view(torch.int16).clone()
        canon[canon == NEG_ZERO] = 0
        assert torch.equal(b.view(torch.int16), canon)
    assert torch.equal(slot_row[0].view(torch.int16), prod[0].view(torch.int16))
    assert torch.equal(slot_row[1].view(torch.int16), plain[1].view(torch.int16))


@pytest.mark.parametrize("add", [True, False], ids=["add_norm", "snapshot_norm"])
@pytest.mark.parametrize("tokens", [16, 1024], ids=["register", "pipe"])
@torch.no_grad()
def test_fgs_consumer_reads_an_attention_output_that_lands_while_it_runs(tokens: int, add: bool):
    """The attention output starts as -0.0 and another stream writes it late, so the consumer must re-read a sentinel.
    The ready-input call is the control."""
    x = _inputs(tokens, 3, seed=4)
    attn = x["addend"] if add else x["prefix"]
    kwargs = dict(out_norm_weight=x["out_w"], out_norm_eps=EPS)

    def call(attn_in, counters):
        prefix = x["prefix"] if add else attn_in
        return _outputs(
            attn_res_mix(
                prefix,
                x["bank"],
                x["res_w"],
                x["rms_w"],
                EPS,
                addend=attn_in if add else None,
                out=torch.empty_like(prefix),
                updated=torch.empty_like(prefix) if add else None,
                fgs_consumer=True,
                fgs_counters=counters,
                **kwargs,
            )
        )

    ref = call(attn, torch.zeros(4, dtype=torch.int32, device="cuda"))
    late = torch.full_like(attn, -0.0)
    counters = torch.zeros(4, dtype=torch.int32, device="cuda")
    timed_out = torch.zeros(1, dtype=torch.int32, device="cuda")
    writer = torch.cuda.Stream()
    writer.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(writer):
        if default_config(tokens)[0] == "pipe":
            _wait_for_reread(counters, timed_out)
        else:
            # The register kernel counts re-reads only after the row is valid, so the writer waits a fixed GPU time.
            torch.cuda._sleep(10_000_000)
        late.copy_(attn)
    got = call(late, counters)
    torch.cuda.synchronize()
    assert timed_out.item() == 0, "the consumer counted no re-read before the writer's timeout"
    assert counters[1].item() > 0, "the consumer read no sentinel"
    for a, b in zip(got, ref):
        assert torch.equal(a, b)


@pytest.mark.parametrize("add", [True, False], ids=["bank_and_prefix", "bank"])
@torch.no_grad()
def test_fgs_consumer_reads_bank_and_prefix_rows_that_land_while_it_runs(add: bool):
    """With ``fgs_check_rows`` the bank rows (and the prefix with the add) are armed slots. They start as -0.0, and
    another stream writes them only after the consumer counts a TMA re-issue of them in ``fgs_counters[3]``. The
    attention output is ready. The ready-input call is the control."""
    tokens = 16
    x = _inputs(tokens, 5, seed=5)
    attn = x["addend"] if add else x["prefix"]

    def call(bank, prefix, counters):
        return _outputs(
            attn_res_mix(
                prefix if add else attn,
                bank,
                x["res_w"],
                x["rms_w"],
                EPS,
                out_norm_weight=x["out_w"],
                out_norm_eps=EPS,
                addend=attn if add else None,
                out=torch.empty_like(attn),
                updated=torch.empty_like(attn) if add else None,
                fgs_consumer=True,
                fgs_counters=counters,
                fgs_check_rows=True,
            )
        )

    ref = call(x["bank"], x["prefix"], torch.zeros(4, dtype=torch.int32, device="cuda"))
    late_bank = torch.full_like(x["bank"], -0.0)
    late_prefix = torch.full_like(x["prefix"], -0.0)
    counters = torch.zeros(4, dtype=torch.int32, device="cuda")
    timed_out = torch.zeros(1, dtype=torch.int32, device="cuda")
    writer = torch.cuda.Stream()
    writer.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(writer):
        _wait_for_reread(counters, timed_out, index=3)
        late_bank.copy_(x["bank"])
        late_prefix.copy_(x["prefix"])
    got = call(late_bank, late_prefix, counters)
    torch.cuda.synchronize()
    assert timed_out.item() == 0, (
        "the consumer counted no bank or prefix re-issue before the writer's timeout"
    )
    assert counters[3].item() > 0, "the consumer read no sentinel in the bank or prefix rows"
    for a, b in zip(got, ref):
        assert torch.equal(a, b)


def test_fgs_consumer_rejects_an_output_that_overlaps_the_input() -> None:
    buf = torch.empty(4, HIDDEN, dtype=torch.bfloat16)
    w = torch.ones(HIDDEN, dtype=torch.bfloat16)
    args = (torch.empty(2, HIDDEN, dtype=torch.bfloat16), torch.empty(1, 2, HIDDEN), w, w, EPS)
    kwargs = dict(out_norm_weight=w, out_norm_eps=EPS, fgs_consumer=True)
    with pytest.raises(AssertionError, match="overlaps"):
        attn_res_mix.is_valid(*args, addend=buf[:2], out=buf[1:3], **kwargs)
    with pytest.raises(AssertionError, match="overlaps"):
        attn_res_mix.is_valid(
            *args,
            addend=buf[1:3],
            out=torch.empty(2, HIDDEN, dtype=torch.bfloat16),
            updated=buf[:2],
            **kwargs,
        )
    attn_res_mix.is_valid(*args, addend=buf[:2], out=buf[2:4], **kwargs)
