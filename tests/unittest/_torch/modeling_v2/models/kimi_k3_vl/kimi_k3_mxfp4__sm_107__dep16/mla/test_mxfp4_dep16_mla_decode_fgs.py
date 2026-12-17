# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decode chain's split-KV MLA decode and its step inputs, with ready inputs.

* ``mla_decode_fgs`` over its cells against the dense fp32 MLA over the BF16 latent cache (``reference``), with the
  workspace layout, split count and plan the chain uses (``mla._ChainDecode``): the partial LSE entries armed by
  ``mla_fill_lse_sentinel`` first, as the chain does on its reset stream.
* ``mla_fill_lse_sentinel`` and ``mla_fill_rows_sentinel`` over their cells, bit for bit against their references
  (the whole workspace and the whole pool, so stray writes show).
* ``mla_fill_lse_sentinel`` over a workspace that holds the sentinel everywhere: the unplanned entries of the
  reduction's TMA box must not keep it.
* The ``KimiK3MlaDecodeFgs`` constructor rejects flag sets that the reduction does not support.
"""

import cutlass
import pytest
import torch
from _mla_dep16_inputs import ROW, SCALE, H, bits, driven_here, generator, no_sentinel, paged_cache

from tensorrt_llm._torch.attention.kernels.blackwell.mla.mla_helpers import MAX_SPLITS
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16 import mla
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.kernels.mla.mla_decode_fgs import (  # noqa: E501
    LSE_PAD,
    LSE_TMA_SPLITS,
    KimiK3MlaDecodeFgs,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.ops.mla.mla_decode_fgs import (  # noqa: E501
    mla_decode_fgs,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.ops.mla.mla_fill_lse_sentinel import (  # noqa: E501
    mla_fill_lse_sentinel,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.ops.mla.mla_fill_rows_sentinel import (  # noqa: E501
    mla_fill_rows_sentinel,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.ops.mla.mla_split_kv_plan import (  # noqa: E501
    mla_split_kv_plan,
)

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, validating  # noqa: E402

pytestmark = pytest.mark.skipif(not driven_here(mla_decode_fgs), reason="mla_decode_fgs.ARCHS")

MAX_REQUESTS = 64


@pytest.mark.parametrize("cell", mla_decode_fgs.CELLS, ids=[c.why for c in mla_decode_fgs.CELLS])
@torch.no_grad()
def test_certified_cells(cell) -> None:
    spec = cell.spec
    gen = generator(cell.why)
    lens = list(spec["kv_lens"])
    batch = len(lens)
    pool, table = paged_cache(lens, spec["page_size"], gen)
    kv_lens = torch.tensor(lens, dtype=torch.int32, device="cuda")
    fused_q = no_sentinel(
        (torch.randn(batch, H, ROW, generator=gen, device="cuda") * 0.5).to(torch.bfloat16)
    )
    out = torch.full((batch, H * 512), -0.0, dtype=torch.bfloat16, device="cuda")
    chain = mla._ChainDecode(pool, table, kv_lens, max(MAX_REQUESTS, batch), H)
    assert chain.split_workspace is not None, "the chain plans its splits at these rows"
    plan = mla_split_kv_plan(kv_lens, chain.plan_buf, batch, chain.q_tiles, mla._wave_clusters())
    mla_fill_lse_sentinel(chain.split_workspace, H, chain.q_tiles, kv_lens, chain.split_kv, plan)
    args = (fused_q, out, pool, chain.page_table, kv_lens, chain.split_workspace, chain.lse, chain.split_kv, plan,
            SCALE)  # fmt: skip
    with validating(mla_decode_fgs):
        got = mla_decode_fgs(*args)
    assert got.data_ptr() == out.data_ptr()
    assert not bool((bits(got) == -32768).any()), "the decode stored the -0.0 sentinel"
    want = mla_decode_fgs.reference(*args)
    # Two bf16 roundings: the output (relative RMS 0.42 ulp on these values) and the softmax weights P before the
    # PV MMA (each P relative error at most 2^-9, the same RMS order). In quadrature they give 0.48 ulp for 8K-row
    # requests and 0.58 ulp for requests of 64 to 130 rows, where fewer P terms average out. The stock CuTe DSL MLA
    # decode gives the same values. A wrong row, page or split moves the RMS by hundreds of ulp.
    assert_within_ulp(got, want, element_ulp=4, rms_ulp=0.75)


@pytest.mark.parametrize(
    "cell", mla_fill_lse_sentinel.CELLS, ids=[c.why for c in mla_fill_lse_sentinel.CELLS]
)
@torch.no_grad()
def test_fill_lse_sentinel_cells(cell) -> None:
    spec = cell.spec
    lens = torch.tensor(spec["kv_lens"], dtype=torch.int32, device="cuda")
    batch = lens.numel()
    split_kv = spec["split_kv"]
    plan = mla_split_kv_plan(
        lens, torch.empty(batch, dtype=torch.int32, device="cuda"), batch, 1, 106
    )
    plan = plan.clamp(max=split_kv)
    size = batch * 128 * split_kv * (512 + 4) * 4
    workspace = torch.randint(
        0, 255, (size,), dtype=torch.uint8, device="cuda", generator=generator(cell.why)
    )
    want = workspace.clone()
    args = (workspace, H, 1, lens, split_kv, plan)
    with validating(mla_fill_lse_sentinel):
        mla_fill_lse_sentinel(*args)
    mla_fill_lse_sentinel.reference(want, H, 1, lens, split_kv, plan)
    torch.cuda.synchronize()
    assert torch.equal(workspace, want)


@pytest.mark.parametrize(
    "cell", mla_fill_rows_sentinel.CELLS, ids=[c.why for c in mla_fill_rows_sentinel.CELLS]
)
@torch.no_grad()
def test_fill_rows_sentinel_cells(cell) -> None:
    spec = cell.spec
    lens = list(spec["kv_lens"])
    pool, table = paged_cache(lens, spec["page_size"], generator(cell.why))
    kv_lens = torch.tensor(lens, dtype=torch.int32, device="cuda")
    want = pool.clone()
    args = (pool, table.t(), kv_lens, 1)
    with validating(mla_fill_rows_sentinel):
        mla_fill_rows_sentinel(*args)
    mla_fill_rows_sentinel.reference(want, table.t(), kv_lens, 1)
    torch.cuda.synchronize()
    assert torch.equal(bits(pool), bits(want))


@torch.no_grad()
def test_fill_lse_sentinel_clears_stale_box_entries() -> None:
    # Every request reads its partials: 22, 5, 3 and 3 planned splits of 32, and none for the empty request.
    lens = torch.tensor((8193, 8193, 1025, 513, 0), dtype=torch.int32, device="cuda")
    plan = torch.tensor((32, 5, 4, 3, 2), dtype=torch.int32, device="cuda")
    batch, split_kv = lens.numel(), 32
    workspace = torch.empty(
        batch * 128 * split_kv * (512 + LSE_PAD) * 4, dtype=torch.uint8, device="cuda"
    )
    workspace.view(torch.int32).fill_(-0x80000000)
    planned = torch.zeros_like(workspace)
    mla_fill_lse_sentinel.reference(planned, H, 1, lens, split_kv, plan)
    mla_fill_lse_sentinel(workspace, H, 1, lens, split_kv, plan)
    torch.cuda.synchronize()
    lse_base = batch * 128 * split_kv * 512
    box = min(split_kv, LSE_TMA_SPLITS)
    entry = (
        torch.arange(batch, device="cuda")[:, None, None] * 128 * split_kv
        + torch.arange(H, device="cuda")[None, :, None] * split_kv
        + torch.arange(box, device="cuda")[None, None, :]
    )
    words = workspace.view(torch.int32)[lse_base + entry * LSE_PAD]
    armed = planned.view(torch.int32)[lse_base + entry * LSE_PAD] == -0x80000000
    assert int(armed.sum()) == H * (22 + 5 + 3 + 3), "the plan in this test arms these splits"
    assert bool((words[armed] == -0x80000000).all()), (
        "a planned LSE entry does not hold the sentinel"
    )
    assert not bool((words[~armed] == -0x80000000).any()), (
        "an unplanned LSE entry of the box holds the sentinel"
    )


def _decode_fgs(**fgs) -> KimiK3MlaDecodeFgs:
    return KimiK3MlaDecodeFgs(
        cutlass.Float32, cutlass.Float32, (128, 128), (128, 256), 1, 64, 0.0, False, True, True, num_heads=H,
        seq_len_q=1, reducer_max_splits=MAX_SPLITS, fgs_producer=True, fgs_reduction=True, **fgs,
    )  # fmt: skip


def test_decode_fgs_rejects_tma_store_with_all_partials() -> None:
    with pytest.raises(ValueError, match="fgs_store='tma'"):
        _decode_fgs(fgs_partials="all", fgs_store="tma")


def test_decode_fgs_rejects_tma_lse_check_with_one_row_thread_store() -> None:
    with pytest.raises(ValueError, match="fgs_lse_check='tma' with fgs_store='thread'"):
        _decode_fgs(fgs_lse_check="tma", fgs_store="thread", fgs_red_rows=1)
    _decode_fgs(fgs_lse_check="tma", fgs_store="thread", fgs_red_rows=2)
    _decode_fgs(fgs_lse_check="tma", fgs_store="tma", fgs_red_rows=1)
