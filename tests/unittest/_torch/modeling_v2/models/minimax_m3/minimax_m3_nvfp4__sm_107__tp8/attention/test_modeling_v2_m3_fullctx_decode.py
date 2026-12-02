# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test (SM 10.7) for the attention/m3_fullctx_decode entry: the dense layers' full-context FP8 decode on PrimTS
split-KV decode at the recipe the target pins per (query rows per request, requests).

Every cell runs against the fp32 reference (q rounded to E4M3 first, as the kernel runs it) on both split-KV reducers
(this target's BF16 merge, also held to one BF16 ulp of PrimTS's FP16 reducer, and PrimTS's own). The K/V pages are read
through the strided views of a flat sub-page pool, as the KV cache manager hands them out.
"""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8 import (  # noqa: E501
    modeling,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8.ops.attention.m3_fullctx_decode import (  # noqa: E501
    HEAD_DIM,
    HEADS,
    KV_HEADS,
    MAX_KV_LEN,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8.ops.attention.m3_fullctx_decode import (  # noqa: E501
    m3_fullctx_decode as op,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops import m3_prequant

__extra_import_path__ = ["../../../..", "~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402
from _validating import certifying  # noqa: E402, F401

if not torch.cuda.is_available():
    pytest.skip("m3_fullctx_decode requires a CUDA device", allow_module_level=True)

PAGE = 128
SM_SCALE = HEAD_DIM**-0.5
# The FP8-KV band of the in-tree dense decode test (test_minimax_m3_dense_decode.test_matches_reference).
FP8_TOL = 6e-2


class _Pool:
    """The one method the entry asks of a KV cache manager."""

    def __init__(self, pool: torch.Tensor, subpages: int):
        self.pool = pool
        self.subpages = subpages

    def get_kv_subpage_pool(self, layer_idx: int, kv_layout: str = "HND"):
        assert kv_layout == "HND"
        return self.pool, self.subpages


def _inputs(kv_lens, qlen: int, seed: int, subpages: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    batch = len(kv_lens)
    pages = max((n + PAGE - 1) // PAGE for n in kv_lens)
    slots = batch * pages + 3
    pool = torch.randn(
        (slots * subpages, KV_HEADS, PAGE, HEAD_DIM), device="cuda", generator=g
    ).clamp(-4, 4)
    perm = torch.randperm(slots, generator=g, device="cuda")[: batch * pages]
    block_table = perm.reshape(batch, pages).to(torch.int32)
    # The last third of every request's values is shifted by +1, so a split that missed the tail fails the band.
    for b, n in enumerate(kv_lens):
        start = 2 * n // 3
        for page in range(start // PAGE, (n + PAGE - 1) // PAGE):
            v = int(block_table[b, page]) * subpages + 1
            pool[v, :, (start % PAGE if page == start // PAGE else 0) :] += 1.0
    # q as the layer hands it over on decode steps: the FP8 query columns of the fused norm/RoPE kernel's
    # [q | k | v] output (row stride wider than q), so no cast makes it compact.
    qkv = torch.randn(
        (batch * qlen, (HEADS + 2 * KV_HEADS) * HEAD_DIM), device="cuda", generator=g
    ).to(torch.float8_e4m3fn)
    q = qkv[:, : HEADS * HEAD_DIM].view(batch * qlen, HEADS, HEAD_DIM)
    seq_lens = torch.tensor(kv_lens, device="cuda", dtype=torch.int32)
    return q, _Pool(pool.to(torch.float8_e4m3fn), subpages), block_table, seq_lens


@pytest.mark.parametrize("subpages", [2, 3], ids=["kv", "kv+index"])
@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, subpages, certifying) -> None:  # noqa: F811
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8.ops import (  # noqa: E501
        m3_fullctx_decode as kernel,
    )

    spec = cell.spec
    qlen, nreq = spec["qlen"], len(spec["kv_lens"])
    recipe = modeling.FULLCTX_DECODE_RECIPES[(qlen, nreq)]
    q, manager, block_table, seq_lens = _inputs(
        spec["kv_lens"], qlen, zlib.crc32(cell.why.encode()) % 2**31, subpages
    )
    hand_off = spec.get("hand_off", False)
    # The decode step's call: the [T, heads * head_dim] o_proj input, the output its leading rows.
    flat = torch.zeros((q.shape[0], HEADS * HEAD_DIM), dtype=torch.bfloat16, device="cuda")
    out = flat if hand_off else torch.zeros(q.shape, dtype=torch.bfloat16, device="cuda")
    args = (q, manager, 0, block_table, seq_lens, SM_SCALE, out, qlen, recipe)
    kwargs = dict(hand_off=flat) if hand_off else {}
    certifying(op)
    ref = op.reference(*args).reshape(out.shape)
    outs = {}
    for own in (True, False) if kernel.has_own_reducer() else (False,):
        out.zero_()
        m3_prequant.SLOT.clear()
        op(*args, own_reducer=own, **kwargs)
        torch.testing.assert_close(out.float(), ref, rtol=FP8_TOL, atol=FP8_TOL)
        outs[own] = out.float()
        if hand_off and own and kernel.emits_mxfp8():
            taken = m3_prequant.SLOT.take(flat)
            assert taken is not None, "the merge published no MXFP8 copy"
            # The hand-off's reference is MXFP8 of the merge's own BF16 output (mxfp8_quantize(out, True)).
            stock_q, stock_sf = torch.ops.trtllm.mxfp8_quantize(out, True)
            rows, width = q.shape[0], HEADS * HEAD_DIM
            at = _swizzled_scale_offsets(rows, width)
            # Tolerance: scales exact; each 32-column block's UE8M0 scale is a power of two chosen from the exact
            # amax of the same BF16 values.
            assert torch.equal(
                taken[1].view(torch.uint8).reshape(-1)[at],
                stock_sf.view(torch.uint8).reshape(-1)[at],
            )
            # Tolerance: atol=2**-9, rtol=2**-3 (one E4M3 code) on the codes at that shared scale: each is the BF16
            # value over a power of two (exact) rounded once to E4M3; one code allows a different rounding or
            # saturation step (3 mantissa bits: 2**-3 of the value; 2**-9 the subnormal step).
            assert_close_to_reference(
                taken[0].float().reshape(rows, -1),
                stock_q.float().reshape(rows, -1),
                atol=2**-9,
                rtol=2**-3,
                what="mxfp8 hand-off codes",
            )
        m3_prequant.SLOT.clear()
    if True in outs:
        # The BF16 merge against PrimTS's FP16 reducer and the cast: the same partials, merged once in fp32 and
        # rounded once, so within one BF16 spacing of the FP16-then-BF16 result.
        ours, primts = outs[True], outs[False]
        _, exp = torch.frexp(primts.abs())
        spacing = torch.where(
            primts == 0,
            torch.full_like(primts, 2.0**-133),
            torch.ldexp(torch.ones_like(primts), exp - 8),
        )
        assert bool(((ours - primts).abs() <= spacing).all())


def test_the_cells_cover_the_target_rows() -> None:
    certified = {(c.spec["qlen"], len(c.spec["kv_lens"])) for c in op.CELLS}
    assert set(modeling.FULLCTX_DECODE.keys) <= certified


def _tile_edge_kv_lens(plan, qlen: int):
    """KV lengths around every kind of boundary the split ranges have, so each query row of the Q CTA in turn ends
    its keys on a KV tile edge (k * tile + d, d in -1 .. qlen - 1): the first tiles, the reducer's 8-group stride, the
    lengths where a split's range grows (splits * insts tiles) and a split edge past it."""
    tile, insts, splits = plan.tile_kv, plan.insts_kv, int(plan.recipe["splits"])
    grow = splits * insts
    tiles = sorted({1, 2, 8, 9, grow - 1, grow, grow + 1, grow + 2 * insts, 2 * grow})
    return [k * tile + d for k in tiles for d in range(-1, qlen)]


# MV2-EXCEPTION(unit-test): regression test; KV lengths that leave a row no key in a trailing split ([1300, 1281] at 4
# query rows) computed wrong (NaN rows) in the GSM8K decode step named in the docstring (case from #20623)
@pytest.mark.parametrize("qlen,nreq", sorted(modeling.FULLCTX_DECODE_RECIPES))
def test_rows_with_no_key_in_a_trailing_split(qlen, nreq) -> None:
    """A row whose keys end before its Q CTA's causal union does has trailing splits holding none of its keys
    (log2-LSE -inf); both reducers must leave them out. [1300, 1281] at 4 query rows is the batch a GSM8K decode
    step first hit (NaN rows from exp2(-inf - -inf))."""
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8.ops import (  # noqa: E501
        m3_fullctx_decode as kernel,
    )

    recipe = modeling.FULLCTX_DECODE_RECIPES[(qlen, nreq)]
    reducers = (True, False) if kernel.has_own_reducer() else (False,)
    kernel.prebuild(
        torch.device("cuda"), {(qlen, nreq): recipe}, MAX_KV_LEN, False, get_env_enable_pdl()
    )
    lens = _tile_edge_kv_lens(kernel.plan_for(torch.device("cuda"), qlen, nreq, False), qlen)
    batches = [[n] for n in lens] if nreq == 1 else [[a, b] for a, b in zip(lens, lens[::-1])]
    batches.append([1300, 1281][:nreq])
    failures = []
    for kv_lens in batches:
        q, manager, block_table, seq_lens = _inputs(kv_lens, qlen, sum(kv_lens), 2)
        out = torch.zeros(q.shape, dtype=torch.bfloat16, device="cuda")
        args = (q, manager, 0, block_table, seq_lens, SM_SCALE, out, qlen, recipe)
        ref = op.reference(*args)
        for own in reducers:
            out.zero_()
            op(*args, own_reducer=own)
            got = out.float()
            if not bool(torch.isfinite(got).all()) or not torch.allclose(
                got, ref, rtol=FP8_TOL, atol=FP8_TOL
            ):
                failures.append((kv_lens, "bf16-merge" if own else "primts-reducer"))
    assert not failures, failures


@pytest.mark.parametrize("qlen,nreq", sorted(modeling.FULLCTX_DECODE_RECIPES))
def test_kv_lengths_past_the_policy_length(qlen, nreq) -> None:
    """The plans are compiled for MAX_KV_LEN of K/V with PrimTS's policy sized at 1 << 20 (POLICY_KV_LEN): caches just
    past the policy length (the AgentX bound is 1 << 20 plus the speculative rows) and well past it stay exact."""
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8.ops import (  # noqa: E501
        m3_fullctx_decode as kernel,
    )

    recipe = modeling.FULLCTX_DECODE_RECIPES[(qlen, nreq)]
    reducers = (True, False) if kernel.has_own_reducer() else (False,)
    lengths = [(1 << 20) + 1, (1 << 20) + 8] + ([1_500_001] if nreq == 1 else [])
    batches = [[n] * nreq if nreq == 1 else [n, (1 << 20) - 3] for n in lengths]
    failures = []
    for kv_lens in batches:
        q, manager, block_table, seq_lens = _inputs(kv_lens, qlen, 13, 2)
        out = torch.zeros(q.shape, dtype=torch.bfloat16, device="cuda")
        args = (q, manager, 0, block_table, seq_lens, SM_SCALE, out, qlen, recipe)
        ref = op.reference(*args)
        for own in reducers:
            kernel.prebuild(
                torch.device("cuda"), {(qlen, nreq): recipe}, MAX_KV_LEN, own, get_env_enable_pdl()
            )
            out.zero_()
            op(*args, own_reducer=own)
            got = out.float()
            if not bool(torch.isfinite(got).all()) or not torch.allclose(
                got, ref, rtol=FP8_TOL, atol=FP8_TOL
            ):
                failures.append((kv_lens, "bf16-merge" if own else "primts-reducer"))
    assert not failures, failures


def _swizzled_scale_offsets(rows: int, width: int) -> torch.Tensor:
    """Offsets of rows [0, rows)'s UE8M0 scales in the 128x4-swizzled layout of mxfp8_quantize(x, True)."""
    k_sf = width // 32
    k_tiles = (k_sf + 3) // 4
    r = torch.arange(rows, device="cuda").view(-1, 1)
    k = torch.arange(k_sf, device="cuda").view(1, -1)
    offsets = (
        (r // 128) * k_tiles * 512 + (k // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + k % 4
    )
    return offsets.reshape(-1)
