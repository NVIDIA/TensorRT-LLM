# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Helix CP on the engine's DSA metadata: ``HelixDSAMetadataMixin`` (``dsa_metadata.py``) and the general target's
Helix pieces (``helix.py``: ``K31HelixDSAMetadata``, the decode Top-K).

CPU: the rank-local lengths under Helix, in the indexer K-cache table and in every length-taking preparation step;
the token-sparse view; the decode Top-K's Helix bounds and CP merge; which deployments and steps the key-sharded
decode Top-K serves; the sparse rows' uploads without a copy plan and the release of their upload records.
"""

from types import SimpleNamespace

import pytest
import torch

__extra_import_path__ = ["."]
from _rubin_dsa_metadata_util import bare  # noqa: E402

from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import Indexer
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import helix
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.decode_page_copies import (
    HelixRowCopy,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.helix import K31HelixDSAMetadata
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.rubin_merge_helix_topk import (
    rubin_merge_helix_topk,
)

cpu_only = pytest.mark.cpu_only

#: A step of one context request and two generation requests of 3-token verify groups.
_CACHED = [5, 6, 9]
_SEQ_LENS_KV = [4, 3, 3]
#: The new generation tokens this rank owns, per generation request (verify groups).
_OWNED = [1, 2]
#: Whether this rank is not the active one, per generation request (no speculation).
_INACTIVE = [True, False]
#: The KV page size of the indexer K-cache table checks: the local lengths above differ in pages.
_PAGE = 2


def _step(cls, *, helix: bool, spec: bool, **attrs):
    """A bare ``cls`` metadata object holding the step above."""
    return bare(
        cls,
        num_contexts=1,
        num_generations=2,
        num_seqs=3,
        enable_helix=helix,
        _helix_spec_tokens_valid=spec,
        helix_owned_new_tokens_cpu=torch.tensor(_OWNED, dtype=torch.int32),
        helix_is_inactive_rank_cpu=torch.tensor(_INACTIVE),
        seq_lens_kv=torch.tensor(_SEQ_LENS_KV, dtype=torch.int32),
        kv_cache_params=SimpleNamespace(
            use_cache=True, num_cached_tokens_per_seq=list(_CACHED), num_extra_kv_tokens=0
        ),
        **attrs,
    )


def _helix_kv_lens(spec: bool) -> torch.Tensor:
    """The rank-local KV lengths of the step: the context appends all its tokens; a generation request appends its
    owned tokens (verify groups) or its one token on the active rank."""
    cached = torch.tensor(_CACHED)
    ctx = cached[:1] + torch.tensor(_SEQ_LENS_KV[:1])
    if spec:
        gen = cached[1:] + torch.tensor(_OWNED)
    else:
        gen = cached[1:] + torch.tensor(
            [0 if i else n for i, n in zip(_INACTIVE, _SEQ_LENS_KV[1:])]
        )
    return torch.cat([ctx, gen]).int()


@cpu_only
@pytest.mark.parametrize("spec, expected", [(False, [9, 6, 12]), (True, [9, 7, 11])])
def test_helix_local_kv_lens(spec, expected):
    """The context appends its 4 tokens; without speculation the inactive generation request appends nothing and
    the active one its 3 tokens; with speculation each appends the tokens it owns (1 and 2)."""
    md = _step(K31HelixDSAMetadata, helix=True, spec=spec)
    kv_lens = md._helix_local_kv_lens(torch.tensor(_CACHED, dtype=torch.int32))
    assert kv_lens.tolist() == expected


# --- the preparation steps under Helix ---


def _indexer_k_cache_step(cls, *, helix: bool, spec: bool = False):
    pool = 100 + torch.arange(3 * 8, dtype=torch.int32).view(3, 8)
    md = _step(
        cls,
        helix=helix,
        spec=spec,
        kv_cache_manager=SimpleNamespace(tokens_per_block=_PAGE),
        block_table=torch.full((4, 8), -9, dtype=torch.int32),
    )
    md._update_indexer_k_cache_block_offsets = lambda: pool.clone()
    return md


@cpu_only
@pytest.mark.parametrize("spec", [False, True])
def test_prepare_for_indexer_k_cache_under_helix_takes_the_local_lengths(spec):
    md = _indexer_k_cache_step(K31HelixDSAMetadata, helix=True, spec=spec)
    md.prepare_for_indexer_k_cache()
    pages = (_helix_kv_lens(spec) + _PAGE - 1) // _PAGE
    width = int(pages.max())
    expected = 100 + torch.arange(3 * 8, dtype=torch.int32).view(3, 8)[:, :width]
    expected = expected.masked_fill(torch.arange(width)[None] >= pages[:, None], -1)
    assert torch.equal(md.block_table[:3, :width], expected)
    assert bool((md.block_table[:3, width:] == -9).all())


_PREPARE_STEPS = (
    "_validate_ragged_verification",
    "_invalidate_pool_view_cache",
    "_prepare_device_window_kv_lens",
    "prepare_for_mla_rope_append",
    "prepare_for_skip_indexer",
    "prepare_for_indices_conversion",
    "prepare_for_indexer_k_cache",
    "prepare_for_spec_decode",
    "_prepare_helix_sparse_rows",
)


def _prepare_step(cls, monkeypatch, calls, *, helix: bool, spec: bool = False):
    md = _step(cls, helix=helix, spec=spec, sparse_offload_state=None)

    def recorder(name):
        def record(*args):
            calls.append((name, tuple(a.clone() if torch.is_tensor(a) else a for a in args)))
            return args[0] if name == "_prepare_device_window_kv_lens" else None

        return record

    for name in _PREPARE_STEPS:
        setattr(md, name, recorder(name))
    return md


@pytest.fixture
def prepare_stubs(monkeypatch):
    calls = []
    monkeypatch.setattr(TrtllmAttentionMetadata, "prepare", lambda self: calls.append(("base", ())))
    monkeypatch.setattr(
        Indexer, "prepare", staticmethod(lambda metadata: calls.append(("indexer", ())))
    )
    return calls


@cpu_only
@pytest.mark.parametrize("spec", [False, True])
def test_prepare_under_helix_takes_the_local_lengths_and_lays_out_the_sparse_rows(
    prepare_stubs, monkeypatch, spec
):
    md = _prepare_step(K31HelixDSAMetadata, monkeypatch, prepare_stubs, helix=True, spec=spec)
    md.prepare()
    names = [name for name, _ in prepare_stubs]
    assert names[-1] == "_prepare_helix_sparse_rows"
    expected = _helix_kv_lens(spec)
    for name, args in prepare_stubs:
        if name in (
            "prepare_for_skip_indexer",
            "prepare_for_spec_decode",
            "_prepare_helix_sparse_rows",
        ):
            assert torch.equal(args[0].int(), expected), name


# --- the token-sparse view ---


def _view_step(num_rows: int, *, ragged: bool = False):
    rows = 8
    return bare(
        K31HelixDSAMetadata,
        is_ragged_verify=ragged,
        _attn_num_rows=0,
        _helix_num_rows=num_rows,
        helix_row_kv_lens_cuda=torch.arange(rows, dtype=torch.int32),
        helix_row_kv_lens_host=torch.arange(rows, dtype=torch.int32),
        helix_row_prompt_lens_cpu=torch.ones(rows, dtype=torch.int32),
        helix_row_prompt_lens_cuda=torch.ones(rows, dtype=torch.int32),
        helix_row_request_types_host=torch.ones(rows, dtype=torch.int32),
        helix_row_block_offsets=torch.zeros(1, rows, 2, 4, dtype=torch.int32),
    )


@cpu_only
def test_token_major_gen_view_presents_the_helix_rows_only_to_token_sparse_calls():
    md = _view_step(5)
    assert md.token_major_gen_view() is None
    view = md.token_major_gen_view(token_sparse=True)
    assert view.num_rows == 5 and view.max_num_rows == 8
    assert torch.equal(view.sequence_length, torch.arange(5, dtype=torch.int32))
    with md.token_sparse_call():
        assert md.token_major_gen_view().num_rows == 5
    assert md.token_major_gen_view() is None
    # No Helix rows this step, or a ragged step: the engine's view.
    assert _view_step(0).token_major_gen_view(token_sparse=True) is None
    assert _view_step(5, ragged=True).token_major_gen_view(token_sparse=True) is None


# --- the decode Top-K ---


def _merge_reference(scores, local_rows, other_scores, cp_rank):
    """The merge of this rank's candidates with another rank's, through the merge op's reference."""
    valid = local_rows >= 0
    mine = torch.gather(scores.float(), 1, local_rows.clamp(min=0).long()).masked_fill(
        ~valid, float("-inf")
    )
    ranks = [mine, other_scores] if cp_rank == 0 else [other_scores, mine]
    return rubin_merge_helix_topk.reference(torch.stack(ranks), local_rows, cp_rank)


@cpu_only
@pytest.mark.parametrize("bounded", [False, True])
def test_decode_top_k_merges_over_the_cp_ranks(monkeypatch, bounded):
    torch.manual_seed(0)
    rows, width, k = 4, 16, 3
    scores = torch.randn(rows, width)
    local = torch.stack([torch.randperm(width)[:k] for _ in range(rows)]).int()
    other = torch.randn(rows, k)
    bounds = torch.tensor([5, 0, 7, 2], dtype=torch.int32)
    selected = {}

    def select(scores_, out, *, is_prefill, row_kv_lens=None, next_n=1, **kwargs):
        selected.update(row_kv_lens=row_kv_lens, next_n=next_n, is_prefill=is_prefill)
        out.copy_(local)
        return out

    gathered = {}

    def allgather(t, mapping, dim):
        gathered["shape"] = tuple(t.shape)
        return torch.cat([t, other.unsqueeze(0)], dim=dim)

    monkeypatch.setattr(helix, "cp_allgather", allgather)
    kept = {}
    md = SimpleNamespace(
        enable_helix=True,
        mapping=SimpleNamespace(cp_size=2, cp_rank=0),
        helix_spec_row_kv_lens=lambda n: bounds[:n] if bounded else None,
        set_helix_sparse_row_lens=lambda r: kept.update(rows=r.clone()),
    )
    out = torch.full((rows, k), -9, dtype=torch.int32)
    helix._helix_decode_top_k(
        select, {"metadata": md}, scores, out, is_prefill=False, row_kv_lens=None, next_n=3
    )
    assert selected["is_prefill"] is False
    if bounded:
        assert selected["row_kv_lens"] is not None and selected["next_n"] == 1
    else:
        assert selected["row_kv_lens"] is None and selected["next_n"] == 3
    expected_local = local.clone()
    if bounded:
        expected_local[bounds == 0] = -1
    assert torch.equal(out, _merge_reference(scores, expected_local, other, 0))
    assert gathered["shape"] == (1, rows, k)
    assert torch.equal(kept["rows"], out)


# --- the key-sharded decode Top-K's decisions ---

#: A deployment and a step the key-sharded decode Top-K serves: CP 4 with the exchange over MNNVL, FP8 index keys on
#: 64-token pages; 5 requests of 6-row verify windows with per-token bounds, behind 3 context rows.
_KEY_SHARD = dict(
    cp_size=4,
    tp_size=1,
    enable_attention_dp=False,
    cp_config={"use_nccl_for_alltoall": False},
    use_fp4=False,
    enable_helix=True,
    use_cute_dsl_paged_mqa_logits=True,
    _indexer_compress_ratio=1,
    _tokens_per_block=64,
    num_generations=5,
    num_tokens=33,
    is_ragged_verify=False,
    indexer_schedule_stale=False,
    _helix_spec_tokens_valid=True,
)


def _key_shard_decided(**changes):
    """The metadata of ``_KEY_SHARD`` with ``changes``, after the deployment's decision (made in ``__post_init__``)
    and the step's (made in ``on_update_kv_lens``)."""
    attrs = {**_KEY_SHARD, **changes}
    mapping = SimpleNamespace(
        **{k: attrs.pop(k) for k in ("cp_size", "tp_size", "enable_attention_dp", "cp_config")}
    )
    md = bare(
        K31HelixDSAMetadata,
        mapping=mapping,
        kv_cache_manager=SimpleNamespace(use_fp4=attrs.pop("use_fp4")),
        num_ctx_tokens=3,
        helix_kv_bounds=torch.zeros(64, dtype=torch.int32),
        **attrs,
    )
    md._helix_key_shard_served = helix._helix_key_shard_served(md)
    md.helix_key_shard_next_n = helix._helix_key_shard_next_n(md)
    return md


@cpu_only
def test_key_shard_serves_even_generation_rows_of_its_deployment():
    md = _key_shard_decided()
    assert md._helix_key_shard_served and md.helix_key_shard_next_n == 6
    # A window wider than the logits tile fixed with the hook stays with the all-gather merge.
    assert helix._helix_key_shard_top_k(None, 5, md, None, None, None, 3, 30) is False
    # A plain decode step: one row per request, no per-token bounds.
    plain = _key_shard_decided(num_tokens=8, _helix_spec_tokens_valid=False)
    assert plain.helix_key_shard_next_n == 1


@cpu_only
@pytest.mark.parametrize(
    "change",
    [
        dict(enable_helix=False),
        dict(cp_size=3),
        dict(tp_size=2),
        dict(enable_attention_dp=True),
        dict(cp_config={}),  # the CP exchange over NCCL, the default
        dict(use_fp4=True),
        dict(use_cute_dsl_paged_mqa_logits=False),
        dict(_indexer_compress_ratio=4),
        dict(_tokens_per_block=32),
    ],
    ids=lambda change: next(iter(change)),
)
def test_key_shard_is_not_served_to_other_deployments(change):
    md = _key_shard_decided(**change)
    assert not md._helix_key_shard_served and md.helix_key_shard_next_n == 0


@cpu_only
@pytest.mark.parametrize(
    "change",
    [
        dict(is_ragged_verify=True),
        dict(num_tokens=32),  # 29 generation rows over 5 requests
        dict(indexer_schedule_stale=True),
        dict(_helix_spec_tokens_valid=False),  # verify windows without per-token bounds
        dict(num_generations=0),
    ],
    ids=lambda change: next(iter(change)),
)
def test_key_shard_leaves_other_steps_to_the_all_gather_merge(change):
    md = _key_shard_decided(**change)
    assert md._helix_key_shard_served and md.helix_key_shard_next_n == 0
    # The engine's decode branch then fills the rows; the hook touches nothing.
    assert helix._helix_key_shard_top_k(None, 8, md, None, None, None, 3, 30) is False


def _row_step(**attrs):
    """A bare Helix metadata object with CPU row buffers for one context request and one 2-token generation group."""
    rows = 8
    pools = torch.arange(2 * 4 * 2 * 3, dtype=torch.int32).reshape(2, 4, 2, 3)
    return bare(
        K31HelixDSAMetadata,
        num_contexts=1,
        num_generations=1,
        num_seqs=2,
        num_sparse_topk=16,
        cuda_graph_buffers=None,
        seq_lens=torch.tensor([3, 2], dtype=torch.int32),
        seq_lens_kv=torch.tensor([3, 2], dtype=torch.int32),
        prompt_lens_cpu=torch.tensor([3, 7], dtype=torch.int32),
        kv_cache_block_offsets=pools,
        helix_row_kv_lens_cuda=torch.zeros(rows, dtype=torch.int32),
        helix_row_kv_lens_host=torch.zeros(rows, dtype=torch.int32),
        helix_row_req_idx_cuda=torch.zeros(rows, dtype=torch.long),
        helix_row_req_idx_host=torch.zeros(rows, dtype=torch.long),
        helix_row_prompt_lens_cuda=torch.zeros(rows, dtype=torch.int32),
        helix_row_prompt_lens_cpu=torch.zeros(rows, dtype=torch.int32),
        helix_row_request_types_host=torch.zeros(rows, dtype=torch.int32),
        helix_row_block_offsets=torch.zeros(2, rows, 2, 3, dtype=torch.int32),
        **attrs,
    )


@cpu_only
def test_helix_rows_are_uploaded_every_step_without_a_copy_plan():
    """Without an active copy plan, every step uploads the rows and keeps no record, so a write between steps
    does not leave stale rows."""
    step = _row_step()
    kv_lens = torch.tensor([3, 5], dtype=torch.int32)
    expected_req_idx = torch.tensor([0, 1, 1])
    expected_prompt = torch.tensor([3, 1, 1], dtype=torch.int32)
    for clobber in (False, False, True):
        if clobber:
            step.helix_row_req_idx_cuda.fill_(-1)
            step.helix_row_prompt_lens_cuda.fill_(-1)
        step._prepare_helix_sparse_rows(kv_lens)
        assert step._helix_num_rows == 3
        assert torch.equal(step.helix_row_req_idx_cuda[:3], expected_req_idx)
        assert torch.equal(step.helix_row_prompt_lens_cuda[:3], expected_prompt)
        assert torch.equal(
            step.helix_row_kv_lens_cuda[:3], torch.tensor([3, 7, 7], dtype=torch.int32)
        )
        assert torch.equal(
            step.helix_row_block_offsets[:, :3], step.kv_cache_block_offsets[:, expected_req_idx]
        )
    assert getattr(step, "_dsa_copy_state", None) is None


@cpu_only
def test_forget_copy_records_drops_the_helix_row_records():
    """The row buffers' upload records go with ``forget_copy_records`` and before the buffers are replaced."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import _DSACopyState

    pool = SimpleNamespace(_dsa_copy_state=_DSACopyState())
    step = _row_step(enable_helix=False, kv_cache_manager=None)
    step.cuda_graph_buffers = pool
    copies = pool._dsa_copy_state.copies
    for site, name, host in (
        (HelixRowCopy.KV_LENS, "helix_row_kv_lens_cuda", "helix_row_kv_lens_host"),
        (HelixRowCopy.REQ_IDX, "helix_row_req_idx_cuda", "helix_row_req_idx_host"),
        (HelixRowCopy.PROMPT_LENS, "helix_row_prompt_lens_cuda", "helix_row_prompt_lens_cpu"),
    ):
        copies.update(getattr(step, name), site, getattr(step, host))
    assert len(copies) == 3
    step._forget_helix_row_records()
    assert len(copies) == 0

    copies.update(step.helix_row_req_idx_cuda, HelixRowCopy.REQ_IDX, step.helix_row_req_idx_host)
    step._create_helix_sparse_row_buffers()
    assert len(copies) == 0
    assert step.helix_row_req_idx_cuda is None
