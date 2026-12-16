# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The family Helix sparse prefill (``ops/attention/helix_prefill.py``) and its kernels (``kernels/attention/
helix_prefill_kv.py``).

GPU (sm_103): the FlashMLA sparse prefill entry against its reference on every cell; the Top-K rebase against plain
indexing.

The Helix prefill of a whole layer is the general target's ``test_modeling_v2_helix_dsa_layer.py``.
"""

import zlib
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.helix_prefill_kv import (
    rebase_topk_to_compact_kv,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import helix_prefill
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.helix_prefill import (
    forward_context_sparse_attn_helix,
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


_CELLS = list(helix_sparse_prefill_mla.CELLS)
# More heads than one 64-head call: the 128-head FlashMLA path.
_WIDE = dict(_CELLS[0].spec, heads=96)
# A user index_topk off FlashMLA's Top-K block: the indices are padded.
_UNALIGNED_TOPK = dict(_CELLS[0].spec, topk=2052)


@on_sm(103)
@pytest.mark.parametrize(
    "spec, seed",
    [(c.spec, zlib.crc32(c.why.encode())) for c in _CELLS] + [(_WIDE, 0), (_UNALIGNED_TOPK, 0)],
    ids=[c.why[-12:] for c in _CELLS] + ["96 heads", "topk 2052"],
)
def test_sparse_prefill_matches_reference(spec, seed):
    q_heads, w_uk, w_uv, kv, indices, scale = _cell_inputs(spec, seed=seed)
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


@pytest.mark.cpu_only
def test_flash_mla_head_padding():
    assert [helix_prefill._flash_mla_heads(h) for h in (12, 48, 64, 65, 128)] == [
        64,
        64,
        64,
        128,
        128,
    ]
    with pytest.raises(NotImplementedError, match="at most 128"):
        helix_prefill._flash_mla_heads(129)


class _Appended(Exception):
    """Raised by the stub latent append: the prefill got past its cached-token check."""


@pytest.mark.cpu_only
@pytest.mark.parametrize("cached", [0, 5])
def test_prefill_refuses_context_requests_with_cached_tokens(monkeypatch, cached):
    """A context request with cached tokens would attend without its cached prefix, so the prefill refuses it; one
    without goes on to the latent append."""
    monkeypatch.setattr(helix_prefill, "_check_supported", lambda *args: None)

    def append(*args, **kwargs):
        raise _Appended

    mla = SimpleNamespace(
        num_heads_tp=1, mqa=SimpleNamespace(mla_rope_append_paged_kv_assign_q=append)
    )
    metadata = SimpleNamespace(
        num_contexts=2,
        kv_cache_params=SimpleNamespace(num_cached_tokens_per_seq=[0, cached, 7]),
    )
    q = torch.zeros(4, 1)
    expected = NotImplementedError if cached else _Appended
    with pytest.raises(expected):
        forward_context_sparse_attn_helix(mla, q, q, metadata, q, [])
