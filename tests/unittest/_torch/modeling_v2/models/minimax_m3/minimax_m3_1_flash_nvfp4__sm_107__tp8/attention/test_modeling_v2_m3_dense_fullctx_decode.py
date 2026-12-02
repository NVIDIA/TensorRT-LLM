# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test (SM 10.7) for this target's ops/attention/m3_dense_fullctx_decode: a dense layer's decode attention on its
prebuilt PrimTS full-context plan (the target's pinned recipe per (query rows per request, requests)) and the split-KV
merge's MXFP8 copy of the output for the o_proj.

Every cell: the step's rows against the fp32 reference (q rounded to E4M3 first, as the kernel runs it) within the
FP8-KV band of the in-tree dense decode test; the merge writes the MXFP8 copy exactly where the reference says; and a
written copy, dequantized, is the op's own BF16 rows within one E4M3 code at each block's UE8M0 scale. The K/V
pages are read through the strided views of a flat sub-page pool (K and V sub-pages per slot), as the KV cache manager
hands them out.
"""

import zlib

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp8 import (  # noqa: E501
    modeling,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp8.kernels import (  # noqa: E501
    m3_fullctx_decode as kernel,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp8.ops.attention.m3_dense_fullctx_decode import (  # noqa: E501
    HEAD_DIM,
    HEADS,
    KV_HEADS,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp8.ops.attention.m3_dense_fullctx_decode import (  # noqa: E501
    m3_dense_fullctx_decode as op,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.mxfp8_recover import unswizzle_sf

__extra_import_path__ = ["../../../..", "~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402
from _validating import validating  # noqa: E402 — needs the path declared above

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)

PAGE = 128
SUBPAGES = 2  # K and V sub-pages per slot (a dense layer's pool)
SM_SCALE = HEAD_DIM**-0.5
# The FP8-KV band of the in-tree dense decode test (test_minimax_m3_dense_decode.test_matches_reference), as the family
# m3_fullctx_decode tests use it.
FP8_TOL = 6e-2


class _Pool:
    """The one method the op asks of a KV cache manager."""

    def __init__(self, pool: torch.Tensor, subpages: int):
        self.pool = pool
        self.subpages = subpages

    def get_kv_subpage_pool(self, layer_idx: int, kv_layout: str = "HND"):
        assert kv_layout == "HND"
        return self.pool, self.subpages


def _inputs(kv_lens, qlen: int, pad: int, seed: int):
    """The FP8 q [rows, heads * head_dim] the fused norm + RoPE writes (``pad`` rows past the step's), the paged FP8
    pool, the block table and the lengths."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    batch = len(kv_lens)
    pages = max((n + PAGE - 1) // PAGE for n in kv_lens)
    slots = batch * pages + 3
    pool = torch.randn(
        (slots * SUBPAGES, KV_HEADS, PAGE, HEAD_DIM), device="cuda", generator=g
    ).clamp(-4, 4)
    perm = torch.randperm(slots, generator=g, device="cuda")[: batch * pages]
    block_table = perm.reshape(batch, pages).to(torch.int32)
    # The last third of every request's values is shifted by +1, so a split that missed the tail fails the band.
    for b, n in enumerate(kv_lens):
        start = 2 * n // 3
        for page in range(start // PAGE, (n + PAGE - 1) // PAGE):
            v = int(block_table[b, page]) * SUBPAGES + 1
            pool[v, :, (start % PAGE if page == start // PAGE else 0) :] += 1.0
    rows = batch * qlen + pad
    q = torch.randn((rows, HEADS * HEAD_DIM), device="cuda", generator=g).to(torch.float8_e4m3fn)
    seq_lens = torch.tensor(kv_lens, device="cuda", dtype=torch.int32)
    return q, _Pool(pool.to(torch.float8_e4m3fn), SUBPAGES), block_table, seq_lens


def _plan(qlen: int, nreq: int):
    """The target's plan for (qlen, nreq), prebuilt as ``prebuild_kernels`` builds it."""
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

    device = torch.device("cuda", torch.cuda.current_device())
    own = modeling.FULLCTX_DECODE_OWN_REDUCER
    kernel.prebuild(
        device,
        {(qlen, nreq): modeling.FULLCTX_DECODE_RECIPES[(qlen, nreq)]},
        modeling.FULLCTX_DECODE_MAX_KV_LEN,
        own,
        get_env_enable_pdl(),
    )
    return kernel.plan_for(device, qlen, nreq, own)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell) -> None:
    """The cell through the op (guarded by is_valid) against its reference; the MXFP8 copy against the op's own BF16
    rows."""
    if not kernel.has_own_reducer():
        pytest.skip("the target runs this op only with the BF16 split-KV merge op")
    spec = cell.spec
    qlen, kv_lens = spec["qlen"], spec["kv_lens"]
    num_tokens = qlen * len(kv_lens)
    q, manager, block_table, seq_lens = _inputs(
        kv_lens, qlen, spec["pad"], zlib.crc32(cell.why.encode()) % 2**31
    )
    # The target's load-time value: a merge op without the MXFP8 outputs drives the no-hand-off path.
    emit = spec["emit"] and kernel.emits_mxfp8()
    args = (
        q,
        manager,
        0,
        block_table,
        seq_lens,
        SM_SCALE,
        num_tokens,
        _plan(qlen, len(kv_lens)),
        emit,
    )
    ref, ref_emits = op.reference(*args)
    with validating(op):
        out, copy = op(*args)
    torch.cuda.synchronize()
    assert out.shape == (q.shape[0], HEADS * HEAD_DIM) and out.dtype == torch.bfloat16
    rows = out[:num_tokens]
    assert bool(torch.isfinite(rows.float()).all())
    torch.testing.assert_close(rows.float(), ref, rtol=FP8_TOL, atol=FP8_TOL)
    assert (copy is not None) == ref_emits, (copy is not None, ref_emits)
    if copy is None:
        return
    codes, scales = copy
    width = HEADS * HEAD_DIM
    sf = unswizzle_sf(scales, num_tokens, width // 32).float()
    unit = torch.exp2(sf - 127.0).repeat_interleave(32, dim=-1)
    got = codes.view(torch.float8_e4m3fn).reshape(-1, width)[:num_tokens].float()
    # Tolerance (in units of each 32-value block's UE8M0 scale): atol=2**-9, rtol=2**-3 (one E4M3 code): the copy is
    # the rows divided by a power of two and rounded once to E4M3 (3 mantissa bits: a code is 2**-3 of the value;
    # 2**-9 is the code step in the subnormal range). A wrong block scale beyond 448 saturates, a wrong layout or a
    # copy of other rows misses by many codes.
    assert_close_to_reference(got, rows.float() / unit, atol=2**-9, rtol=2**-3, what="mxfp8 copy")
