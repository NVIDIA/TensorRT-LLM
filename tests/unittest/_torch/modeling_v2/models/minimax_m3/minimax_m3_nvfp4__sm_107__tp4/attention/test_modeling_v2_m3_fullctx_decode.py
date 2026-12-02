# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test (SM 10.7) for the attention/m3_fullctx_decode entry: the dense layers' full-context FP8 decode on PrimTS
split-KV decode at the recipe the target pins per (query rows per request, requests).

Every cell runs against the fp32 reference (q rounded to E4M3 first, as the kernel runs it); on the hand-off cells
the merge's MXFP8 copy, dequantized, is held to the BF16 output within half an E4M3 code. The K/V pages are read
through the strided views of a flat sub-page pool, as the KV cache manager hands them out. Every recipe also runs at
the tile-edge and past-the-policy KV lengths the cells do not reach, with both split-KV reducers.
"""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4 import (  # noqa: E501
    modeling as dispatch,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops.attention.m3_fullctx_decode import (  # noqa: E501
    HEAD_DIM,
    HEADS,
    KV_HEADS,
    MAX_KV_LEN,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops.attention.m3_fullctx_decode import (  # noqa: E501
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
    spec = cell.spec
    qlen, nreq = spec["qlen"], len(spec["kv_lens"])
    recipe = dispatch.FULLCTX_DECODE_RECIPES[(qlen, nreq)]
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
    m3_prequant.SLOT.clear()
    eager = op(*args, **kwargs).clone()
    torch.testing.assert_close(eager.float(), ref, rtol=FP8_TOL, atol=FP8_TOL)
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops import (  # noqa: E501
        m3_fullctx_decode as kernel,
    )

    if hand_off and kernel.emits_mxfp8():
        taken = m3_prequant.SLOT.take(flat)
        assert taken is not None, "the merge published no MXFP8 copy"
        rows, width = eager.shape
        # The real rows' UE8M0 block scales, out of the 128x4-swizzled layout of mxfp8_quantize(x, True).
        sf = taken[1].reshape(-1)[_swizzled_scale_offsets(rows, width)].view(rows, width // 32)
        scale = torch.exp2(sf.float() - 127).repeat_interleave(32, dim=1)
        # Tolerance: atol=2**-9, rtol=2**-3 (one E4M3 code), compared in the block-scaled domain (code values against
        # out / scale): the UE8M0 scale is a power of two chosen from the block's amax, so dividing by it is exact
        # and the block fits the E4M3 range; the round-to-nearest onto the E4M3 grid moves an element by at most half
        # a code (2**-4 of the value for normals, 3 mantissa bits; half the 2**-9 step below 2**-6), and the copy may
        # be quantized from the fp32 merge rather than its BF16 rounding (2**-9 more), so one code bounds both. A
        # wrong scale, row or column moves many codes.
        assert_close_to_reference(
            taken[0][:rows].float(),
            eager.float() / scale,
            atol=2**-9,
            rtol=2**-3,
            what="mxfp8 hand-off",
        )
    m3_prequant.SLOT.clear()


def _tile_edge_kv_lens(plan, qlen: int):
    """KV lengths around every kind of boundary the split ranges have, so each query row of the Q CTA in turn ends
    its keys on a KV tile edge (k * tile + d, d in -1 .. qlen - 1): the first tiles, the reducer's 8-group stride, the
    lengths where a split's range grows (splits * insts tiles) and a split edge past it."""
    tile, insts, splits = plan.tile_kv, plan.insts_kv, int(plan.recipe["splits"])
    grow = splits * insts
    tiles = sorted({1, 2, 8, 9, grow - 1, grow, grow + 1, grow + 2 * insts, 2 * grow})
    return [k * tile + d for k in tiles for d in range(-1, qlen)]


# MV2-EXCEPTION(unit-test): regression test; [1300, 1281] x 4 rows computed NaN in a GSM8K decode step (#20623)
@pytest.mark.parametrize("qlen,nreq", sorted(dispatch.FULLCTX_DECODE_RECIPES))
def test_boundary_kv_lengths(qlen, nreq) -> None:
    """Every recipe the target pins, against the fp32 reference with both split-KV reducers, at the KV lengths the
    cells do not reach.

    Tile edges: a row whose keys end before its Q CTA's causal union does has trailing splits holding none of its keys
    (log2-LSE -inf); both reducers must leave them out. [1300, 1281] at 4 query rows is the batch a GSM8K decode step
    first hit (NaN rows from exp2(-inf - -inf)).

    Past the policy length: the plans are compiled for MAX_KV_LEN of K/V with PrimTS's policy sized at 1 << 20
    (POLICY_KV_LEN): caches just past the policy length (the AgentX bound is 1 << 20 plus the speculative rows) and
    well past it stay exact."""
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops import (  # noqa: E501
        m3_fullctx_decode as kernel,
    )

    recipe = dispatch.FULLCTX_DECODE_RECIPES[(qlen, nreq)]
    reducers = (True, False) if kernel.has_own_reducer() else (False,)
    kernel.prebuild(
        torch.device("cuda"), {(qlen, nreq): recipe}, MAX_KV_LEN, False, get_env_enable_pdl()
    )
    lens = _tile_edge_kv_lens(kernel.plan_for(torch.device("cuda"), qlen, nreq, False), qlen)
    batches = (
        [([n], sum([n])) for n in lens]
        if nreq == 1
        else [([a, b], a + b) for a, b in zip(lens, lens[::-1])]
    )
    batches.append(([1300, 1281][:nreq], sum([1300, 1281][:nreq])))
    past = [(1 << 20) + 1, (1 << 20) + 8] + ([1_500_001] if nreq == 1 else [])
    batches += [([n] * nreq if nreq == 1 else [n, (1 << 20) - 3], 13) for n in past]
    failures = []
    for kv_lens, seed in batches:
        q, manager, block_table, seq_lens = _inputs(kv_lens, qlen, seed, 2)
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
