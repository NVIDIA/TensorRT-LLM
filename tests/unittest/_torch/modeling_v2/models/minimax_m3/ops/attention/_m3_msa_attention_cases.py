# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The check of one m3_msa_attention cell against its float64 reference, for each MiniMax-M3 NVFP4 ModelCore's
``attention/test_modeling_v2_m3_msa_attention.py``, which passes its own op and TP.

Every cell runs on the runtime's own objects (``_m3_attn_runtime``): a hybrid NVFP4 ``MiniMaxM3KVCacheManagerV2`` with
the requests allocated in it, ``MiniMaxM3MsaSparseAttentionMetadata`` filled by its ``prepare()``, and the layer's
``MiniMaxM3MsaSparseAttention`` built as the target builds it. Earlier rows (and, on a sparse layer, the step's own
rows, which the target's producer writes before the call) go into the cache through the in-tree scatters, at the
slots the manager assigned. The sparse layers' index-K rows are planted so every block's score is 1/8 or more apart
from every other's: the top-k selection the reference recomputes is then unambiguous.
"""

import zlib
from typing import Sequence

import pytest
import torch

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2", "."]
from _m3_attn_runtime import AttnRuntime  # noqa: E402 — needs the path declared above
from _validating import ULP, assert_within_ulp  # noqa: E402

# Bands, in BF16 ulps (2^-8) of each token's [heads x 128] row's largest magnitude (element) and of the relative RMS,
# per kernel the step reaches. The reference reads the same quantized cache rows (and casts Q to E4M3 where the FP8
# FMHA does), so what is left is each FMHA's own arithmetic, measured on GB300 over these cells (max element / RMS;
# TP2 and TP4, then TP8):
# * fmha_sm100 over the FP8 pool (dense context rows): 10.1 / 6.1; TP8 10.7 / 6.0. It runs E4M3 x E4M3 and its
#   softmax probabilities are rounded before the PV product.
# * trtllm-gen over the FP8 pool (dense generation rows): 7.0 / 6.1; TP8 7.7 / 6.1. It rounds the probabilities to
#   E4M3 (scaled by 448 against the running maximum): emulating that brings a single-tile request to 0.6 RMS.
# * the NVFP4 CSR prefill (sparse context rows): 34.4 / 11.8 at 4096 rows, 26.8 / 9.1 at 512; TP8 33.6 / 11.8 and
#   24.3 / 9.1. It stages the reconstructed K / V in E4M3 (the in-tree A/B test, test_minimax_m3_sparse_attn_decode,
#   notes it and holds it to 3e-2).
# * the Triton NVFP4 sparse decode (sparse generation rows): 1.0 / 0.25; TP8 1.0 / 0.19 -- the band of its own entry
#   (m3_sparse_decode): exact operands, FP16 probabilities, BF16 rounding.
# Each band leaves about 1.5x the measured maximum; a shifted or wrongly selected reference is far outside them.
_FP8_CONTEXT = dict(element_ulp=16.0, rms_ulp=9.0)
_FP8_DECODE = dict(element_ulp=12.0, rms_ulp=9.0)
_NVFP4_CONTEXT = dict(element_ulp=48.0, rms_ulp=16.0)
_NVFP4_DECODE = dict(element_ulp=2.0, rms_ulp=0.5)
_BANDS = {
    ("dense", "context"): (_FP8_CONTEXT, None),
    ("dense", "generation"): (None, _FP8_DECODE),
    ("sparse", "context"): (_NVFP4_CONTEXT, None),
    ("sparse", "mixed"): (_NVFP4_CONTEXT, _NVFP4_DECODE),
}


def _assert_in_bands(output, ref, bands, context_rows: int) -> None:
    """Gate the context rows and the generation rows each on their own kernel's band."""
    context_band, decode_band = bands
    if context_rows:
        assert_within_ulp(output[:context_rows], ref[:context_rows], **context_band)
    if context_rows < output.shape[0]:
        assert_within_ulp(output[context_rows:], ref[context_rows:], **decode_band)


def _shapes(generation_cached: Sequence[int]):
    """(request rows, cached tokens per request, new tokens per request, context rows) per cell; the dense decode
    step's requests (one new token each) hold ``generation_cached`` tokens, as the op's cells name them."""
    return {
        ("dense", "context"): ((384,), (1024,), 1),
        ("dense", "generation"): (tuple(generation_cached), (1,) * len(generation_cached), 0),
        ("sparse", "context"): ((0,), (4096,), 1),
        ("sparse", "mixed"): ((0, 2999, 4500), (512, 1, 1), 1),
    }


def _ulp_stats(out: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    """The two quantities ``assert_within_ulp`` gates, in BF16 ulps."""
    o, r = out.float(), ref.float()
    scale = r.abs().amax(dim=1, keepdim=True).clamp_min(1e-9)
    element = ((o - r).abs() / scale).max().item() / ULP[torch.bfloat16]
    rms = ((o - r).pow(2).mean().sqrt() / r.pow(2).mean().sqrt()).item() / ULP[torch.bfloat16]
    return element, rms


def _shift(x: torch.Tensor) -> torch.Tensor:
    """``x``'s rows moved down by one (byte-wise, so E4M3 rows move too)."""
    return x.view(torch.uint8).roll(1, 0).view(x.dtype) if x.element_size() == 1 else x.roll(1, 0)


def _shape(cell, generation_cached):
    spec = cell.spec
    cached, qlens, contexts = _shapes(generation_cached)[spec["layer"], spec["phase"]]
    if spec["phase"] == "context":
        assert sum(qlens) == spec["tokens"]
    elif spec["phase"] == "generation":
        assert len(qlens) == spec["reqs"]
    else:
        assert sum(qlens[:contexts]) == spec["tokens"] and len(qlens) - contexts == spec["reqs"]
    return cached, qlens, contexts


def _run_dense(rt, cell, gen, manager, backend, metadata, generation_cached):
    cached, qlens, contexts = _shape(cell, generation_cached)
    rids = list(range(len(qlens)))
    rt.allocate(manager, rids, qlens, cached)
    for rid, c in zip(rids, cached):
        if c:
            hist = torch.randn(2, c, rt.KV_HEADS * rt.HEAD_DIM, generator=gen, device="cuda").to(
                torch.float8_e4m3fn
            )
            rt.write_fp8_rows(manager, rt.DENSE, rid, torch.arange(c), hist[0], hist[1])
    rt.prepare(metadata, rids, qlens, cached, contexts)
    total = sum(qlens)
    # A prefill chunk arrives in BF16 (the hybrid cache's dense layers take FP8 Q / K / V only on decode steps).
    dtype = torch.bfloat16 if contexts else torch.float8_e4m3fn
    q = torch.randn(total, rt.HEADS * rt.HEAD_DIM, generator=gen, device="cuda").to(dtype)
    k = torch.randn(total, rt.KV_HEADS * rt.HEAD_DIM, generator=gen, device="cuda").to(dtype)
    v = torch.randn(total, rt.KV_HEADS * rt.HEAD_DIM, generator=gen, device="cuda").to(dtype)
    # The NVFP4 target passes its layer scales on every layer; an FP8 layer's write and FMHA take none.
    inv = torch.tensor([1.0, 0.5, 2.0], device="cuda")
    fwd = 1.0 / inv
    return (q, k, v, None, inv, fwd), dict(rids=rids, cached=cached, qlens=qlens, contexts=contexts)


def _run_sparse(rt, cell, gen, manager, backend, metadata, generation_cached):
    cached, qlens, contexts = _shape(cell, generation_cached)
    rids = list(range(len(qlens)))
    rt.allocate(manager, rids, qlens, cached)
    u0, u1 = rt.index_directions(gen)
    lengths = [c + n for c, n in zip(cached, qlens)]
    keys = [
        torch.randn(n, rt.KV_HEADS * rt.HEAD_DIM, generator=gen, device="cuda") for n in lengths
    ]
    values = [
        torch.randn(n, rt.KV_HEADS * rt.HEAD_DIM, generator=gen, device="cuda") for n in lengths
    ]
    quant = rt.nvfp4_quant(torch.cat(keys), torch.cat(values))
    for rid, n, kk, vv in zip(rids, lengths, keys, values):
        # Every row, the step's own included: the producer writes a sparse layer's caches before the call.
        idx_k = rt.planted_index_keys(n, u0, u1, gen)
        rt.write_nvfp4_rows(
            manager,
            metadata,
            rt.SPARSE,
            rid,
            torch.arange(n),
            kk.to(torch.bfloat16),
            vv.to(torch.bfloat16),
            idx_k,
            quant,
        )
    rt.prepare(metadata, rids, qlens, cached, contexts)
    total = sum(qlens)
    q = torch.randn(total, rt.HEADS * rt.HEAD_DIM, generator=gen, device="cuda").to(
        torch.float8_e4m3fn
    )
    # Query tokens alternate between the two planted directions, so neighbouring tokens select different blocks; the
    # rank's index heads take alternating directions, so with more than one KV head they select different blocks too.
    turn = torch.arange(total, device="cuda") % 2
    directions = torch.stack([u0, u1])
    idx_q = torch.cat([directions[(turn + h) % 2] for h in range(rt.INDEX_HEADS)], dim=1)
    idx_q = idx_q.to(torch.float8_e4m3fn)
    return (q, None, None, idx_q, quant, 1.0 / quant), dict(
        rids=rids, cached=cached, qlens=qlens, contexts=contexts
    )


def check_certified_cell(op, cell, *, tp: int, generation_cached: Sequence[int], arm) -> None:
    """Run ``op`` (a ModelCore's m3_msa_attention) on ``cell`` at the TP ``tp`` geometry and check it: the output
    within its kernels' bands of ``op.reference``, every live row written, the dense call's own cache write (E4M3
    cast at the rows' positions), and the bands discriminating (a reference over query rows shifted by one token, and
    on a sparse layer one attending every causal block, are outside them). ``generation_cached``: the cached lengths
    of the dense decode cell's requests; ``arm(op)``: the ``certifying`` fixture's arming call."""
    rt = AttnRuntime(tp)
    spec = cell.spec
    sparse = spec["layer"] == "sparse"
    gen = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    manager = rt.make_manager(draft=False)
    try:
        backend = rt.make_msa_backend(rt.SPARSE if sparse else rt.DENSE)
        metadata = rt.make_msa_metadata(manager)
        run = _run_sparse if sparse else _run_dense
        (q, k, v, idx_q, inv, fwd), step = run(
            rt, cell, gen, manager, backend, metadata, generation_cached
        )
        output = torch.full(
            (q.shape[0], rt.HEADS * rt.HEAD_DIM), float("nan"), dtype=torch.bfloat16, device="cuda"
        )
        arm(op)
        result = op(backend, q, k, v, idx_q, metadata, output, sparse, inv, fwd)
        assert result is output
        ref = op.reference(backend, q, k, v, idx_q, metadata, output, sparse, inv, fwd)
        assert torch.isfinite(output.float()).all(), "every live row is written"
        bands = _BANDS[spec["layer"], spec["phase"]]
        context_rows = sum(step["qlens"][: step["contexts"]])
        for name, rows in (
            ("context", slice(0, context_rows)),
            ("generation", slice(context_rows, None)),
        ):
            if output[rows].numel():
                element, rms = _ulp_stats(output[rows], ref[rows])
                print(
                    f"\n[{cell.why}] {name} rows: max element {element:.2f} ulp, rms {rms:.3f} ulp"
                )
        _assert_in_bands(output, ref, bands, context_rows)

        if k is not None:
            # The call's own cache write: the live K / V rows land, as a plain E4M3 cast, at their positions.
            pool = manager.get_buffers(rt.DENSE, "HND")
            first = 0
            for rid, c, n in zip(step["rids"], step["cached"], step["qlens"]):
                slots = rt.flat_slots(manager, rt.DENSE, rid, torch.arange(c, c + n)).long()
                for role, src in ((0, k), (1, v)):
                    for h in range(rt.KV_HEADS):
                        got = pool[slots // rt.PAGE, role, h, slots % rt.PAGE]
                        want = src[first : first + n, h * rt.HEAD_DIM : (h + 1) * rt.HEAD_DIM]
                        want = want.to(torch.float8_e4m3fn)
                        # Tolerance: exact: the cache write converts the same bf16 K / V once to E4M3 with
                        # round-to-nearest-even (unit KV scale, |x| < 448 here), and that conversion has one result.
                        assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))
                first += n

        # The band discriminates: a reference whose query rows are shifted by one token is outside it.
        shifted = op.reference(backend, _shift(q), k, v, idx_q, metadata, output, sparse, inv, fwd)
        with pytest.raises(AssertionError):
            _assert_in_bands(output, shifted, bands, context_rows)
        if sparse:
            # And the selection is load-bearing: attending every causal block instead is outside it too.
            dense = op.reference(backend, q, k, v, idx_q, metadata, output, False, inv, fwd)
            with pytest.raises(AssertionError):
                _assert_in_bands(output, dense, bands, context_rows)
    finally:
        manager.shutdown()
