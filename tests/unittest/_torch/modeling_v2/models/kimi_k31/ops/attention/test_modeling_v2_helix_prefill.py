# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The family Helix sparse prefill (``ops/attention/helix_prefill.py``) and its kernels (``kernels/attention/
helix_prefill_kv.py``).

GPU (sm_103): the FlashMLA sparse prefill entry against its reference on every cell; the Top-K rebase against plain
indexing.

The Helix prefill of a whole layer is the general target's ``test_modeling_v2_helix_dsa_layer.py``.
"""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.helix_prefill_kv import (
    rebase_topk_to_compact_kv,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.helix_prefill import (
    helix_sparse_prefill_mla,
)

__extra_import_path__ = ["../.."]
from _k31_utils import on_sm  # noqa: E402 — needs the path declared above


def _cell_inputs(spec, rows=64, kv_rows=4096, seed=0):
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape, scale=1.0):
        return (torch.randn(*shape, generator=generator, device="cuda") * scale).bfloat16()

    heads, nope, rope = spec["heads"], spec["nope"], spec["rope"]
    kv_lora, v_head, topk = spec["kv_lora"], spec["v_head"], spec["topk"]
    q_heads = randn(rows, heads, nope + rope)
    w_uk = randn(heads, kv_lora, nope, scale=nope**-0.5)
    w_uv = randn(heads, v_head, kv_lora, scale=kv_lora**-0.5)
    kv = randn(kv_rows, 1, kv_lora + rope)
    # Each row selects distinct rows; a row's tail is unused (-1), as for a request shorter than the Top-K.
    scores = torch.rand(rows, kv_rows, generator=generator, device="cuda")
    indices = scores.topk(topk, dim=1).indices.int()
    keep = torch.arange(topk, device="cuda")[None] < torch.randint(
        topk // 4, topk + 1, (rows, 1), generator=generator, device="cuda"
    )
    indices = indices.masked_fill(~keep, -1).unsqueeze(1)
    return q_heads, w_uk, w_uv, kv, indices, (nope + rope) ** -0.5


@on_sm(103)
@pytest.mark.parametrize(
    "cell",
    helix_sparse_prefill_mla.CELLS,
    ids=[c.why[-12:] for c in helix_sparse_prefill_mla.CELLS],
)
def test_sparse_prefill_matches_reference(cell):
    q_heads, w_uk, w_uv, kv, indices, scale = _cell_inputs(
        cell.spec, seed=zlib.crc32(cell.why.encode())
    )
    out = torch.empty(
        q_heads.shape[0], q_heads.shape[1], w_uv.shape[1], dtype=torch.bfloat16, device="cuda"
    )
    actual = helix_sparse_prefill_mla(q_heads, w_uk, w_uv, kv, indices, scale, out)
    expected = helix_sparse_prefill_mla.reference(q_heads, w_uk, w_uv, kv, indices, scale, out)
    error = (actual.float() - expected.float()).norm() / expected.float().norm()
    # BF16 queries and KV in FlashMLA, BF16 absorption GEMMs.
    assert error < 1e-2, error


@on_sm(103)
def test_rebase_topk_moves_request_local_positions_to_compact_rows():
    kv_indptr = torch.tensor([0, 10, 25], dtype=torch.int64, device="cuda")
    req_idx = torch.tensor([0, 1, 1], dtype=torch.int32, device="cuda")
    topk = torch.tensor(
        [[0, 9, 10, -1], [0, 14, 15, 3], [-1, -1, 2, 7]], dtype=torch.int32, device="cuda"
    )
    out = rebase_topk_to_compact_kv(topk, req_idx, kv_indptr)
    expected = [[0, 9, -1, -1], [10, 24, -1, 13], [-1, -1, 12, 17]]
    assert out.squeeze(1).tolist() == expected
