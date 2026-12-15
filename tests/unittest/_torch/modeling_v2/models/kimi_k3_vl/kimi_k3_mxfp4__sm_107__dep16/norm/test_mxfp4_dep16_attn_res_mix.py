# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test of the attention-residual mix: every cell of ``attn_res_mix.CELLS`` (decode and prefill token counts,
snapshot and add sites, both norm roundings, the FGS builds the decoder layer runs) against the op's FP32 reference.
The fused add must equal the ATen BF16 add bit for bit, and every FGS build must give the default build's bits. A
second test feeds an FGS consumer an attention output that lands while it runs."""

import zlib

import pytest
import torch

pytest.importorskip("cutlass")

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
    for key in ("prefix", "addend"):
        bits = x[key].view(torch.int16)
        bits.copy_(torch.where(bits == NEG_ZERO, 0, bits))
    return x


def _kwargs(spec: dict, x: dict) -> dict:
    """The arguments the decoder layer passes for the cell's build."""
    build = spec["build"]
    kwargs = dict(
        out_norm_weight=x["out_w"],
        out_norm_eps=EPS,
        norm_mode=spec["norm_mode"],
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
                norm_mode=spec["norm_mode"],
                addend=kwargs["addend"],
            )
        )
        for a, b in zip(got, default):
            assert torch.equal(a, b)
    if kwargs.get("fgs_producer"):
        for t in got:
            assert not (t.view(torch.int16) == NEG_ZERO).any()


@pytest.mark.parametrize("add", [True, False], ids=["add_norm", "snapshot_norm"])
@pytest.mark.parametrize("tokens", [16, 1024], ids=["register", "pipe"])
@torch.no_grad()
def test_fgs_consumer_reads_an_attention_output_that_lands_while_it_runs(tokens: int, add: bool):
    """The attention output starts as -0.0 and another stream writes it after a delay. Whether the consumer saw a
    sentinel depends on scheduling, so only the result is checked."""
    x = _inputs(tokens, 3, seed=4)
    attn = x["addend"] if add else x["prefix"]
    kwargs = dict(out_norm_weight=x["out_w"], out_norm_eps=EPS, norm_mode="flashinfer")

    def call(attn_in):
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
                fgs_counters=torch.zeros(4, dtype=torch.int32, device="cuda"),
                **kwargs,
            )
        )

    ref = call(attn)
    late = torch.full_like(attn, -0.0)
    writer = torch.cuda.Stream()
    writer.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(writer):
        torch.cuda._sleep(100_000)
        late.copy_(attn)
    got = call(late)
    torch.cuda.synchronize()
    for a, b in zip(got, ref):
        assert torch.equal(a, b)
