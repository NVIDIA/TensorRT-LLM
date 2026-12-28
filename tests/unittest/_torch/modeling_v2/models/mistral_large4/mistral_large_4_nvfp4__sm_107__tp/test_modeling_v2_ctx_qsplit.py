# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit and boundary tests for SM107 TP4 cost-based context indexer Q-split."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp import (  # noqa: E501
    modeling as M,
)

pytestmark = pytest.mark.cpu_only

_IDX_TOPK = 2048


def _make_target(
    *,
    tp_rank: int = 0,
    tp_size: int = 4,
    tp_group: list[int] | None = None,
    tp_pg: object | None = None,
    enable_attention_dp: bool = False,
    idx_topk: int = _IDX_TOPK,
    idx_heads: int = 32,
    idx_dim: int = 128,
    prefill_logits_budget: int = 1 << 28,
    ctx_qsplit_min_work: int | None = None,
) -> M.PrefillTarget:
    target = M.PrefillTarget.__new__(M.PrefillTarget)
    target.core = SimpleNamespace(
        tp_rank=tp_rank,
        tp_size=tp_size,
        tp_group=list(range(tp_size)) if tp_group is None else list(tp_group),
        tp_pg=tp_pg,
        enable_attention_dp=enable_attention_dp,
        idx_topk=idx_topk,
        idx_heads=idx_heads,
        idx_dim=idx_dim,
        idx_eps=1e-5,
        idx_weight_scale=1.0,
        rope_dim=64,
        _rope=SimpleNamespace(
            indexer=torch.zeros(64, 64),
            identity=torch.zeros(64, 64),
        ),
        _ix_k={True: object(), False: object()},
        _ix_k_checked=True,
        _ix_logits=object(),
        _ix_topk_selector=None,
        _max_ctx_len=1 << 20,
        prefill_logits_budget=prefill_logits_budget,
    )
    target._gvr_ws = object()
    target._ctx_qsplit_min_work = (
        M._CTX_QSPLIT_DEFAULT_MIN_WORK
        if ctx_qsplit_min_work is None
        else max(0, int(ctx_qsplit_min_work))
    )
    return target


def _make_block(
    token_start: int,
    token_end: int,
    k_token_start: int,
    k_token_end: int,
    *,
    ks: torch.Tensor | None = None,
    ke: torch.Tensor | None = None,
) -> SimpleNamespace:
    n_q = token_end - token_start
    n_k = max(0, k_token_end - k_token_start)
    if ks is None:
        ks = torch.zeros(n_q, dtype=torch.int32)
    if ke is None:
        ke = torch.arange(token_start + 1, token_end + 1, dtype=torch.int32).clamp(max=n_k)
    return SimpleNamespace(
        token_start=token_start,
        token_end=token_end,
        k_token_start=k_token_start,
        k_token_end=k_token_end,
        cu_seqlen_ks=ks,
        cu_seqlen_ke=ke,
    )


def _make_step(
    *,
    tc: int,
    blocks: list[SimpleNamespace],
    num_contexts: int = 1,
    num_seqs: int | None = None,
    skip_ctx: bool = False,
    enable_context_mla_with_cached_kv: bool = True,
    q_split_threshold: int = 8192,
    indexer_prefill_q_split: tuple[int, int, list[int]] | None = None,
    idx_layer: int = 0,
) -> dict:
    return dict(
        num_contexts=num_contexts,
        num_seqs=num_contexts if num_seqs is None else num_seqs,
        num_ctx_tokens=tc,
        skip_ctx=skip_ctx,
        enable_context_mla_with_cached_kv=enable_context_mla_with_cached_kv,
        q_split_threshold=q_split_threshold,
        indexer_prefill_q_split=indexer_prefill_q_split,
        indexer_blocks=blocks,
        ix_pools={idx_layer: torch.tensor([idx_layer], dtype=torch.uint8)},
        slot_mapping_fp8=torch.zeros(1, dtype=torch.int64),
        slot_mapping_scale=torch.zeros(1, dtype=torch.int64),
        slot_mapping_fp8_fullkv=torch.zeros(1, dtype=torch.int64),
        slot_mapping_scale_fullkv=torch.zeros(1, dtype=torch.int64),
    )


def _make_layer(index: int = 0, *, has_indexer: bool = True) -> SimpleNamespace:
    ix = (
        SimpleNamespace(
            rope=True,
            wk_wp=None,
            k_norm_w=None,
            k_norm_b=None,
            q_norm_w=None,
            q_norm_b=None,
            wq_b=None,
            wq_b_s=None,
            ssmax_s=None,
            ssmax_b=None,
        )
        if has_indexer
        else None
    )
    return SimpleNamespace(index=index, indexer=ix)


def _install_indexer_mocks(
    monkeypatch,
    *,
    idx_topk: int,
    idx_heads: int = 32,
    idx_dim: int = 128,
    score_fn=None,
):
    """Patch CUDA indexer ops in sm_107__tp modeling with deterministic CPU test doubles."""
    gather_calls: list[tuple[int, int, int]] = []
    mqa_calls: list[tuple[int, int, int, int]] = []
    topk_calls: list[tuple[int, int]] = []

    def _cublas_mm(x, _w):
        return torch.zeros((x.shape[0], idx_dim + idx_heads), dtype=torch.bfloat16)

    def _k_update(_k, _nw, _nb, _pos, _tab, k_pool, *_a, **_kw):
        return k_pool

    def _layer_norm(x, *_a):
        return x

    def _fp8_linear(x, *_a):
        # Encode global query row index into each row so slicing errors are caught immediately.
        n = x.shape[0]
        return torch.arange(n, dtype=torch.float32).view(n, 1).expand(n, idx_heads * idx_dim)

    def _q_side(q, _pos, _s, _b, _tab, _kw_w, _scale, q_fp8, weights):
        n = q.shape[0]
        q_fp8.zero_()
        # Store exact global row index in weights[:, 0] to verify full-Q slice alignment.
        weights.zero_()
        weights[:, 0] = torch.arange(n, dtype=torch.float32)
        return q_fp8, weights

    def _gather(k_pool, _sm_fp8, _sm_scale, k_start: int, n_k: int, _dim: int):
        layer_tag = int(k_pool.reshape(-1)[0].item()) if k_pool.numel() > 0 else 0
        gather_calls.append((layer_tag, k_start, n_k))
        # Carry layer_tag via ck (uint8-safe) and k_start via cs so multi-layer reuse is distinct.
        ck = torch.full((n_k, idx_dim), float(layer_tag), dtype=torch.float32)
        cs = torch.full((n_k,), float(k_start), dtype=torch.float32)
        return ck, cs

    def _mqa(q_slice, kv, w_slice, ks, ke, *, compiled=None):
        del compiled
        ck, cs = kv
        n_q = q_slice.shape[0]
        n_k = ck.shape[0]
        layer_tag = int(ck[0, 0].item()) if n_k > 0 else -1
        k_start = int(cs[0].item()) if n_k > 0 else -1
        q_first = int(w_slice[0, 0].item()) if n_q > 0 else -1
        mqa_calls.append((q_first, n_q, k_start, n_k))
        # Carry (global_q, k_start, ks, ke, layer_tag) into synthetic logits for _gvr.
        packed = torch.empty((n_q, 5), dtype=torch.float32)
        packed[:, 0] = w_slice[:, 0]
        packed[:, 1] = float(k_start)
        packed[:, 2] = ks.to(torch.float32)
        packed[:, 3] = ke.to(torch.float32)
        packed[:, 4] = float(layer_tag)
        return packed

    def _gvr(logits, ks, ke, out, top_k: int, _ws):
        assert top_k == idx_topk
        assert torch.equal(logits[:, 2].to(torch.int32), ks)
        assert torch.equal(logits[:, 3].to(torch.int32), ke)
        n_q = logits.shape[0]
        topk_calls.append((int(logits[0, 0].item()) if n_q else -1, n_q))
        if score_fn is not None:
            score_fn(logits, ks, ke, out)
            return out
        # Deterministic per-(layer, row) signature encoding global_q, k_start, ks, ke, layer_tag.
        for r in range(n_q):
            gq = int(logits[r, 0].item())
            k0 = int(logits[r, 1].item())
            s = int(ks[r].item())
            e = int(ke[r].item())
            layer_tag = int(logits[r, 4].item())
            out[r].fill_(-1)
            out[r, 0] = gq
            if top_k > 1:
                out[r, 1] = k0
            if top_k > 2:
                out[r, 2] = s
            if top_k > 3:
                out[r, 3] = e
            if top_k > 4:
                out[r, 4] = layer_tag
        return out

    monkeypatch.setattr(M, "cublas_mm", _cublas_mm)
    monkeypatch.setattr(M, "cute_dsl_indexer_k_cache_update", _k_update)
    monkeypatch.setattr(M, "layer_norm", _layer_norm)
    monkeypatch.setattr(M, "cute_dsl_fp8_block_scale_linear", _fp8_linear)
    monkeypatch.setattr(M, "ssmax_indexer_q_side_fused", _q_side)
    monkeypatch.setattr(M, "indexer_k_cache_gather_op", _gather)
    monkeypatch.setattr(M, "cute_dsl_fp8_mqa_logits", _mqa)
    monkeypatch.setattr(M, "cute_dsl_gvr_topk_prefill", _gvr)
    return SimpleNamespace(
        gather_calls=gather_calls,
        mqa_calls=mqa_calls,
        topk_calls=topk_calls,
    )


def _simulate_tp_indexer(
    monkeypatch,
    *,
    tp_size: int,
    tc: int,
    blocks: list[SimpleNamespace],
    idx_topk: int = _IDX_TOPK,
    q_split_threshold: int = 8192,
    indexer_prefill_q_split_fn=None,
    prefill_logits_budget: int = 1 << 28,
    num_contexts: int = 1,
    num_seqs: int | None = None,
    skip_ctx: bool = False,
    enable_context_mla_with_cached_kv: bool = True,
    rows: int | None = None,
    layers: list[SimpleNamespace] | None = None,
    tp_pg: object | None = None,
    ctx_qsplit_enabled: bool | None = None,
    ctx_qsplit_min_work: int | None = None,
):
    """Run all TP ranks through PrefillTarget._indexer with a synchronized allgather double."""
    total_rows = tc if rows is None else rows
    if layers is None:
        layers = [_make_layer(0, has_indexer=True)]
    targets = [
        _make_target(
            tp_rank=r,
            tp_size=tp_size,
            tp_pg=tp_pg,
            idx_topk=idx_topk,
            prefill_logits_budget=prefill_logits_budget,
            ctx_qsplit_enabled=ctx_qsplit_enabled,
            ctx_qsplit_min_work=ctx_qsplit_min_work,
        )
        for r in range(tp_size)
    ]
    steps = []
    topk_bufs = []
    for r in range(tp_size):
        eng_split = indexer_prefill_q_split_fn(r) if indexer_prefill_q_split_fn else None
        step = _make_step(
            tc=tc,
            blocks=blocks,
            num_contexts=num_contexts,
            num_seqs=num_seqs,
            skip_ctx=skip_ctx,
            enable_context_mla_with_cached_kv=enable_context_mla_with_cached_kv,
            q_split_threshold=q_split_threshold,
            indexer_prefill_q_split=eng_split,
        )
        for L in layers:
            if L.indexer is not None:
                step["ix_pools"][L.index] = torch.tensor([L.index], dtype=torch.uint8)
        steps.append(step)
        topk_bufs.append(torch.full((total_rows, idx_topk), -77, dtype=torch.int32))

    # Execute per layer in two passes (select per rank -> collective exchange) using a barrier
    # recording every rank's send tensor, sizes, group, process_group, and input data_ptr.
    per_layer_allgather_records: list[
        list[tuple[int, tuple[int, ...], object, list[int], object, int]]
    ] = []
    per_layer_topk_snapshots: list[list[torch.Tensor]] = []
    x = torch.zeros((total_rows, 16), dtype=torch.bfloat16)
    pos = torch.arange(total_rows, dtype=torch.int32)

    for L in layers:
        if L.indexer is None:
            continue
        send_payloads: list[torch.Tensor | None] = [None] * tp_size
        layer_calls: list[tuple[int, tuple[int, ...], object, list[int], object, int]] = []

        def _capture_pass(rank: int):
            def _mock_allgather(inp, sizes, group, process_group=None):
                assert inp.is_contiguous(), "allgather send buffer must be contiguous"
                assert inp.dtype == torch.int32
                send_payloads[rank] = inp.clone()
                layer_calls.append(
                    (rank, tuple(inp.shape), sizes, list(group), process_group, inp.data_ptr())
                )
                out_rows = sum(sizes) if sizes is not None else inp.shape[0] * len(group)
                return torch.full((out_rows, inp.shape[1]), -55, dtype=torch.int32)

            return _mock_allgather

        # Clone initial buffers so Pass 1 only captures send tensors and Pass 2 replays with cat.
        pre_bufs = [b.clone() for b in topk_bufs]
        for r in range(tp_size):
            monkeypatch.setattr(M, "allgather", _capture_pass(r))
            targets[r]._indexer(steps[r], x, pos, L, topk_bufs[r], tc, skip_ctx, True)

        if any(p is not None for p in send_payloads):
            assert all(p is not None for p in send_payloads), (
                "Collective mismatch: some TP ranks entered allgather and others did not"
            )
            sizes_set = {tuple(c[2]) if c[2] is not None else None for c in layer_calls}
            groups_set = {tuple(c[3]) for c in layer_calls}
            pg_set = {c[4] for c in layer_calls}
            assert len(sizes_set) == 1, f"Divergent allgather sizes across ranks: {sizes_set}"
            assert len(groups_set) == 1, f"Divergent allgather groups across ranks: {groups_set}"
            assert len(pg_set) == 1, f"Divergent process_group across ranks: {pg_set}"
            if next(iter(sizes_set)) is None:
                shapes = {p.shape for p in send_payloads if p is not None}
                assert len(shapes) == 1, f"Uniform allgather shapes diverged: {shapes}"
            gathered_all = torch.cat([p for p in send_payloads if p is not None], dim=0)
            for r in range(tp_size):
                topk_bufs[r].copy_(pre_bufs[r])

                def _replay_allgather(inp, sizes, group, process_group=None, _r=r):
                    del sizes, group, process_group
                    assert torch.equal(inp, send_payloads[_r])
                    return gathered_all.clone()

                monkeypatch.setattr(M, "allgather", _replay_allgather)
                targets[r]._indexer(steps[r], x, pos, L, topk_bufs[r], tc, skip_ctx, True)
        per_layer_allgather_records.append(layer_calls)
        per_layer_topk_snapshots.append([b.clone() for b in topk_bufs])

    return SimpleNamespace(
        targets=targets,
        steps=steps,
        topk_bufs=topk_bufs,
        allgather_records=per_layer_allgather_records,
        layer_topk_snapshots=per_layer_topk_snapshots,
    )


@pytest.mark.parametrize(
    "q,k,engine_threshold,expect_local_split",
    [
        # 60M rectangular work boundary at K=131072:
        # 457 * 131072 = 59,899,904 (< 60M), 458 * 131072 = 60,030,976 (>= 60M).
        (457, 131_072, 8192, False),
        (458, 131_072, 8192, True),
        # Divisibility / tail-padding boundaries around Q=512 at K=131072.
        (511, 131_072, 8192, True),
        (512, 131_072, 8192, True),
        (513, 131_072, 8192, True),
        # Engine threshold boundaries (default 8192):
        # 8191 < 8192 -> local fallback eligible; 8192/8193 >= 8192 -> engine split owns.
        (8191, 131_072, 8192, True),
        (8192, 131_072, 8192, False),
        (8193, 131_072, 8192, False),
        # Minimum row boundary at K=1048576:
        # 63 * 1048576 = 66,060,288 (>= 60M, but Q < 64) -> off; 64 -> on.
        (63, 1_048_576, 8192, False),
        (64, 1_048_576, 8192, True),
    ],
)
def test_work_row_and_engine_threshold_boundaries(
    q: int, k: int, engine_threshold: int, expect_local_split: bool
) -> None:
    """Verify exact 60M work, 64-row floor, 511/512/513 divisibility, and 8191/8192/8193 cutoffs."""
    target = _make_target(
        tp_rank=0,
        tp_size=4,
    )
    blocks = [_make_block(0, q, 0, k)]
    step = _make_step(tc=q, blocks=blocks, q_split_threshold=engine_threshold)
    plan = target._local_ctx_q_split(step, q, q, False)
    if expect_local_split:
        assert plan is not None
        assert plan.per == (q + 3) // 4
        assert plan.total_work == q * k
    else:
        assert plan is None


@pytest.mark.parametrize("disabled_threshold", [-1, -8192])
def test_user_disabled_negative_threshold_is_honored(disabled_threshold: int) -> None:
    """VR200 engine semantics: threshold < 0 disables Q-split on both engine and model fallback."""
    md_disabled = SimpleNamespace(
        sparse_metadata_params=SimpleNamespace(q_split_threshold=disabled_threshold)
    )
    assert M._md_q_split_threshold(md_disabled) == disabled_threshold
    assert M._md_q_split_threshold(SimpleNamespace(sparse_metadata_params=None)) == 8192

    target = _make_target(
        tp_rank=0,
        tp_size=4,
    )
    blocks = [_make_block(0, 512, 0, 131_072)]
    step = _make_step(tc=512, blocks=blocks, q_split_threshold=disabled_threshold)
    assert target._local_ctx_q_split(step, 512, 512, False) is None


def test_zero_threshold_is_engine_delegated_not_disabled(monkeypatch) -> None:
    """threshold == 0 splits all counts on the engine path and leaves [64, 0) empty for fallback."""
    _install_indexer_mocks(monkeypatch, idx_topk=16)
    md_zero = SimpleNamespace(sparse_metadata_params=SimpleNamespace(q_split_threshold=0))
    assert M._md_q_split_threshold(md_zero) == 0

    # When engine split is absent (e.g. non-chunked prefill), tc >= threshold (512 >= 0) keeps
    # model fallback outside [64, threshold) without falsely treating 0 as negative/disabled.
    target = _make_target(
        tp_rank=0,
        tp_size=4,
        idx_topk=16,
    )
    blocks = [_make_block(0, 512, 0, 131_072)]
    step_no_eng = _make_step(tc=512, blocks=blocks, q_split_threshold=0)
    assert target._local_ctx_q_split(step_no_eng, 512, 512, False) is None

    # When engine supplies indexer_prefill_q_split at threshold == 0 (e.g. tc=512 >= 0), the
    # engine split runs verbatim.
    sizes = [128, 128, 128, 128]
    step_eng = _make_step(
        tc=512,
        blocks=[_make_block(0, 128, 0, 131_072)],
        q_split_threshold=0,
        indexer_prefill_q_split=(0, 128, sizes),
    )
    ag_calls = []

    def _ag(inp, ag_sizes, group, process_group=None):
        ag_calls.append((tuple(inp.shape), list(ag_sizes), list(group), process_group))
        return torch.zeros((512, 16), dtype=torch.int32)

    monkeypatch.setattr(M, "allgather", _ag)
    topk_buf = torch.full((512, 16), -1, dtype=torch.int32)
    target._indexer(
        step_eng,
        torch.zeros((512, 16), dtype=torch.bfloat16),
        torch.arange(512, dtype=torch.int32),
        _make_layer(0),
        topk_buf,
        512,
        False,
        True,
    )
    assert ag_calls == [((128, 16), sizes, [0, 1, 2, 3], None)]


def test_engine_split_untouched_when_present_and_forwards_tp_pg(monkeypatch) -> None:
    """Existing engine split (indexer_prefill_q_split) runs verbatim and forwards tp_pg."""
    _install_indexer_mocks(monkeypatch, idx_topk=16)

    # Q=8193 across TP4: engine floor partition sizes [2048, 2048, 2048, 2049].
    tc = 8193
    sizes = [(r + 1) * tc // 4 - r * tc // 4 for r in range(4)]
    assert sizes == [2048, 2048, 2048, 2049]
    starts = [r * tc // 4 for r in range(4)]
    ends = [(r + 1) * tc // 4 for r in range(4)]
    fake_pg = object()

    allgather_calls = []
    for r in range(4):
        target = _make_target(
            tp_rank=r,
            tp_size=4,
            tp_pg=fake_pg,
            idx_topk=16,
        )
        eng_blocks = [_make_block(starts[r], ends[r], 0, 131_072)]
        step = _make_step(
            tc=tc,
            blocks=eng_blocks,
            q_split_threshold=8192,
            indexer_prefill_q_split=(starts[r], ends[r], sizes),
        )
        assert target._local_ctx_q_split(step, tc, tc, False) is None

        def _check_ag(inp, ag_sizes, group, process_group=None, _r=r):
            allgather_calls.append(
                (_r, tuple(inp.shape), list(ag_sizes), list(group), process_group)
            )
            return torch.zeros((tc, 16), dtype=torch.int32)

        monkeypatch.setattr(M, "allgather", _check_ag)
        topk_buf = torch.full((tc, 16), -1, dtype=torch.int32)
        target._indexer(
            step,
            torch.zeros((tc, 16), dtype=torch.bfloat16),
            torch.arange(tc, dtype=torch.int32),
            _make_layer(0),
            topk_buf,
            tc,
            False,
            True,
        )

    assert len(allgather_calls) == 4
    for r, shape, ag_sizes, group, pg in allgather_calls:
        assert shape == (sizes[r], 16)
        assert ag_sizes == sizes
        assert group == [0, 1, 2, 3]
        assert pg is fake_pg


@pytest.mark.parametrize("tp_size", [1, 2, 8, 16])
def test_non_tp4_invalid_group_and_attention_dp_bypass(tp_size: int) -> None:
    """Only TP4 with enable_attention_dp=False enters local Q-split; other layouts stay off."""
    blocks = [_make_block(0, 512, 0, 131_072)]
    target = _make_target(
        tp_rank=0,
        tp_size=tp_size,
    )
    assert target._local_ctx_q_split(_make_step(tc=512, blocks=blocks), 512, 512, False) is None

    # Defensive enable_attention_dp=True bypass even at tp_size=4.
    adp_target = _make_target(
        tp_rank=0,
        tp_size=4,
        enable_attention_dp=True,
    )
    assert adp_target._local_ctx_q_split(_make_step(tc=512, blocks=blocks), 512, 512, False) is None

    # TP4 with mismatched tp_group length or out-of-range tp_rank also bypasses safely.
    bad_group = _make_target(
        tp_rank=0,
        tp_size=4,
        tp_group=[0, 1],
    )
    assert bad_group._local_ctx_q_split(_make_step(tc=512, blocks=blocks), 512, 512, False) is None
    bad_rank = _make_target(
        tp_rank=4,
        tp_size=4,
        tp_group=[0, 1, 2, 3],
    )
    assert bad_rank._local_ctx_q_split(_make_step(tc=512, blocks=blocks), 512, 512, False) is None


def test_uncached_mla_dense_skip_and_mixed_tail_bypass(monkeypatch) -> None:
    """Uncached MLA, dense skip, and mixed context+GEN tail must bypass local Q-split."""
    blocks = [_make_block(0, 512, 0, 131_072)]
    target = _make_target(
        tp_rank=0,
        tp_size=4,
        idx_topk=16,
    )

    # 1. Uncached MLA (enable_context_mla_with_cached_kv=False) bypasses.
    step_uncached = _make_step(tc=512, blocks=blocks, enable_context_mla_with_cached_kv=False)
    assert target._local_ctx_q_split(step_uncached, 512, 512, False) is None

    # 2. Dense skip (skip_ctx=True) bypasses and never enters allgather.
    step_skip = _make_step(tc=512, blocks=blocks, skip_ctx=True)
    assert target._local_ctx_q_split(step_skip, 512, 512, True) is None

    # 3. Mixed context + GEN tail (rows > tc or num_seqs > num_contexts) bypasses cleanly and
    # does NOT gather or clobber the GEN tail topk_buf[tc:].
    step_mixed = _make_step(tc=512, blocks=blocks, num_contexts=1, num_seqs=2)
    assert target._local_ctx_q_split(step_mixed, 516, 512, False) is None
    assert target._local_ctx_q_split(step_mixed, 512, 512, False) is None

    _install_indexer_mocks(monkeypatch, idx_topk=16)
    ag_mock = Mock(side_effect=AssertionError("allgather must not be called on mixed-tail step"))
    monkeypatch.setattr(M, "allgather", ag_mock)
    paged_mqa_mock = Mock(return_value=torch.zeros((4, 32), dtype=torch.float32))
    gen_sentinel = torch.full((4, 16), 9876, dtype=torch.int32)

    def _decode_topk(_logits, _kv_lens, out, *_a, **_kw):
        # Verify context scoring did not disturb GEN tail before decode topk runs.
        assert torch.all(out == -99)
        out.copy_(gen_sentinel)

    decode_topk_mock = Mock(side_effect=_decode_topk)
    monkeypatch.setattr(M, "cute_dsl_fp8_paged_mqa_logits", paged_mqa_mock)
    monkeypatch.setattr(M, "dsa_indexer_topk_decode", decode_topk_mock)

    step_mixed.update(
        kv_lens_cuda=torch.tensor([131_072, 4096], dtype=torch.int32),
        indexer_k_cache_block_offsets=torch.zeros((2, 4), dtype=torch.int32),
        scheduler_metadata_buffer=object(),
        radix_aux_indices=object(),
        radix_aux_logits=object(),
    )
    topk_buf = torch.full((516, 16), -99, dtype=torch.int32)
    target._indexer(
        step_mixed,
        torch.zeros((516, 16), dtype=torch.bfloat16),
        torch.arange(516, dtype=torch.int32),
        _make_layer(0),
        topk_buf,
        512,
        False,
        False,
    )
    ag_mock.assert_not_called()
    paged_mqa_mock.assert_called_once()
    decode_topk_mock.assert_called_once()
    assert torch.equal(topk_buf[:512, 0], torch.arange(512, dtype=torch.int32))
    assert torch.equal(topk_buf[512:], gen_sentinel)

    # Also verify skip_gen=True leaves mixed-tail topk_buf[tc:] completely untouched.
    topk_buf_skip_gen = torch.full((516, 16), -42, dtype=torch.int32)
    target._indexer(
        step_mixed,
        torch.zeros((516, 16), dtype=torch.bfloat16),
        torch.arange(516, dtype=torch.int32),
        _make_layer(0),
        topk_buf_skip_gen,
        512,
        False,
        True,
    )
    assert torch.equal(topk_buf_skip_gen[:512, 0], torch.arange(512, dtype=torch.int32))
    assert torch.all(topk_buf_skip_gen[512:] == -42)


@pytest.mark.parametrize("tc", [458, 511, 512, 513])
def test_tp4_uniform_and_fastpath_allgather_exact_reconstruction(monkeypatch, tc: int) -> None:
    """TP4 local Q-split matches unsplit reference, skips pad on tc%4==0, and forwards tp_pg."""
    _install_indexer_mocks(monkeypatch, idx_topk=_IDX_TOPK)
    k_len = 131_072
    ks = torch.zeros(tc, dtype=torch.int32)
    ke = torch.arange(1, tc + 1, dtype=torch.int32) + 130_000
    blocks = [_make_block(0, tc, 0, k_len, ks=ks, ke=ke)]
    fake_pg = object()

    ref = _simulate_tp_indexer(
        monkeypatch,
        tp_size=4,
        tc=tc,
        blocks=blocks,
        idx_topk=_IDX_TOPK,
        ctx_qsplit_enabled=False,
    )
    assert ref.allgather_records == [[]]

    cand = _simulate_tp_indexer(
        monkeypatch,
        tp_size=4,
        tc=tc,
        blocks=blocks,
        idx_topk=_IDX_TOPK,
        tp_pg=fake_pg,
    )
    per = (tc + 3) // 4
    assert len(cand.allgather_records) == 1
    assert len(cand.allgather_records[0]) == 4
    for r, shape, sizes, group, pg, send_ptr in cand.allgather_records[0]:
        assert shape == (per, _IDX_TOPK)
        assert sizes is None
        assert group == [0, 1, 2, 3]
        assert pg is fake_pg
        assert torch.equal(cand.topk_bufs[r], ref.topk_bufs[0])
        if tc == 4 * per:
            # Divisible fast path: no local_pad allocated, direct slice of topk_buf passed.
            assert "ix_local_qsplit_pad" not in cand.steps[r]
            expected_slice = cand.topk_bufs[r][r * per : (r + 1) * per]
            assert send_ptr == expected_slice.data_ptr()
        else:
            pad = cand.steps[r]["ix_local_qsplit_pad"]
            assert pad.shape == (per, _IDX_TOPK)
            assert send_ptr == pad.data_ptr()
            local_n = min((r + 1) * per, tc) - min(r * per, tc)
            if local_n < per:
                assert torch.all(pad[local_n:] == -1)


def test_tp4_multi_tile_rebased_windows_and_q64_k1m(monkeypatch) -> None:
    """Sub-block tiling under tight logits budget preserves original block window slicing."""
    _install_indexer_mocks(monkeypatch, idx_topk=_IDX_TOPK)
    tc = 64
    k_len = 1_048_576
    # Budget allows only 8 query rows per tile at K=1M -> 2 tiles per TP4 rank (16 rows/rank).
    tight_budget = 8 * k_len
    ks = torch.arange(tc, dtype=torch.int32) * 3
    ke = ks + 1000
    blocks = [_make_block(0, tc, 0, k_len, ks=ks, ke=ke)]

    ref = _simulate_tp_indexer(
        monkeypatch,
        tp_size=4,
        tc=tc,
        blocks=blocks,
        idx_topk=_IDX_TOPK,
        prefill_logits_budget=tight_budget,
        ctx_qsplit_enabled=False,
    )
    cand = _simulate_tp_indexer(
        monkeypatch,
        tp_size=4,
        tc=tc,
        blocks=blocks,
        idx_topk=_IDX_TOPK,
        prefill_logits_budget=tight_budget,
    )
    for r in range(4):
        plan = cand.steps[r]["ix_plan"]
        assert len(plan) == 1
        assert [(lo, hi) for lo, hi, _, _ in plan[0].tiles] == [
            (r * 16, r * 16 + 8),
            (r * 16 + 8, r * 16 + 16),
        ]
        assert "ix_local_qsplit_pad" not in cand.steps[r]
        assert torch.equal(cand.topk_bufs[r], ref.topk_bufs[0])


def test_step_args_integration_with_real_indexer_blocks_splitting(monkeypatch) -> None:
    """Unmocked common._indexer_blocks splits >max_seq_len chunks with shift + local_split."""
    _install_indexer_mocks(monkeypatch, idx_topk=16)

    # 3 context requests totaling tc=563 with total K=271_000 > max_seq_len=131_072 so real
    # common._indexer_blocks must split the single engine chunk at request boundaries and shift
    # cu_seqlen_ks / cu_seqlen_ke by each request's k_lo:
    #   req 0: q=[0, 63),    k=[0, 10_000)         (10K keys,   0.63M work)
    #   req 1: q=[63, 363),  k=[10_000, 140_000)   (130K keys, 39.00M work)
    #   req 2: q=[363, 563), k=[140_000, 271_000)  (131K keys, 26.20M work) -> 65.83M >= 60M.
    tc = 563
    max_seq_len = 131_072
    host_cu_new = [0, 63, 363, 563]
    host_cu_kv = [0, 10_000, 140_000, 271_000]
    total_kv = host_cu_kv[-1]

    # Global chunk cu_seqlen_ks / cu_seqlen_ke before common._indexer_blocks shifts them per req.
    ks_global = torch.empty(tc, dtype=torch.int32)
    ke_global = torch.empty(tc, dtype=torch.int32)
    for r_idx in range(3):
        q0, q1 = host_cu_new[r_idx], host_cu_new[r_idx + 1]
        k0, k1 = host_cu_kv[r_idx], host_cu_kv[r_idx + 1]
        ks_global[q0:q1] = k0 + torch.arange(q1 - q0, dtype=torch.int32)
        ke_global[q0:q1] = k1 - torch.arange(q1 - q0, dtype=torch.int32)

    single_chunk = SimpleNamespace(
        token_start=0,
        token_end=tc,
        k_token_start=0,
        k_token_end=total_kv,
        cu_seqlen_ks=ks_global,
        cu_seqlen_ke=ke_global,
    )

    def _build_md(q_split_threshold: int = 8192):
        return SimpleNamespace(
            num_seqs=3,
            num_contexts=3,
            num_tokens=tc,
            num_ctx_tokens=tc,
            max_seq_len=max_seq_len,
            seq_lens=torch.tensor([63, 300, 200], dtype=torch.int32),
            skip_indexer_for_ctx_reqs=False,
            enable_context_mla_with_cached_kv=True,
            sparse_metadata_params=(
                SimpleNamespace(q_split_threshold=q_split_threshold)
                if q_split_threshold is not None
                else None
            ),
            cu_seqlen_ks=ks_global,
            cu_seqlen_ke=ke_global,
            indexer_prefill_chunks=[single_chunk],
            indexer_prefill_q_split=None,
            num_ctx_kv_tokens=total_kv,
            slot_mapping_fp8_fullkv=torch.zeros(1, dtype=torch.int64),
            slot_mapping_scale_fullkv=torch.zeros(1, dtype=torch.int64),
            host_ctx_uncached_token_indptr=torch.tensor(host_cu_new, dtype=torch.int32),
            host_ctx_kv_indptr=torch.tensor(host_cu_kv, dtype=torch.int32),
            ctx_cached_token_indptr=torch.zeros(4, dtype=torch.int64),
            ctx_kv_indptr=torch.tensor(host_cu_kv, dtype=torch.int64),
            max_ctx_seq_len=300,
            num_ctx_cached_tokens=total_kv - tc,
        )

    # Stub only _step_common (needs KV cache manager pools) while exercising REAL _ctx_kv_offsets,
    # REAL _ctx_host_offsets, and REAL common._indexer_blocks.
    monkeypatch.setattr(
        M,
        "_step_common",
        lambda md, layers: dict(
            num_seqs=md.num_seqs,
            num_tokens=md.num_tokens,
            max_seq_len=md.max_seq_len,
            ix_pools={0: torch.tensor([0], dtype=torch.uint8)},
            slot_mapping_fp8=torch.zeros(1, dtype=torch.int64),
            slot_mapping_scale=torch.zeros(1, dtype=torch.int64),
        ),
    )

    target0 = _make_target(
        tp_rank=0,
        tp_size=4,
        idx_topk=16,
    )
    target0.core.indexer_layers = [0]
    step_zero = target0.step_args(_build_md(q_split_threshold=0))
    assert step_zero["enable_context_mla_with_cached_kv"] is True
    assert step_zero["q_split_threshold"] == 0
    step_default = target0.step_args(_build_md(q_split_threshold=None))
    assert step_default["q_split_threshold"] == 8192

    # Real common._indexer_blocks must have split into 3 request-bounded blocks with shifted ks/ke.
    blocks = step_default["indexer_blocks"]
    assert [(b.token_start, b.token_end, b.k_token_start, b.k_token_end) for b in blocks] == [
        (0, 63, 0, 10_000),
        (63, 363, 10_000, 140_000),
        (363, 563, 140_000, 271_000),
    ]
    assert int(blocks[1].cu_seqlen_ks[0].item()) == 0
    assert int(blocks[1].cu_seqlen_ke[0].item()) == 130_000
    assert int(blocks[2].cu_seqlen_ks[0].item()) == 0
    assert int(blocks[2].cu_seqlen_ke[0].item()) == 131_000

    # End-to-end TP4 comparison using the real split blocks from step_args.
    ref = _simulate_tp_indexer(
        monkeypatch,
        tp_size=4,
        tc=tc,
        blocks=blocks,
        idx_topk=16,
        num_contexts=3,
        ctx_qsplit_enabled=False,
    )
    cand = _simulate_tp_indexer(
        monkeypatch,
        tp_size=4,
        tc=tc,
        blocks=blocks,
        idx_topk=16,
        num_contexts=3,
    )
    assert len(cand.allgather_records[0]) == 4
    for r in range(4):
        assert torch.equal(cand.topk_bufs[r], ref.topk_bufs[0])


def test_asymmetric_packed_multi_request_blocks_and_empty_intersections(monkeypatch) -> None:
    """Packed multi-request blocks with heavy skew, cross-block cuts, and empty intersections."""
    _install_indexer_mocks(monkeypatch, idx_topk=16)
    # 3 packed blocks totaling tc=513 across TP4 -> p=129:
    #   rank 0: [0, 129)   -> intersects block 0 [0, 100) and block 1 [100, 129); skips block 2
    #   rank 1: [129, 258) -> intersects block 1 [129, 258) only; skips block 0 and block 2
    #   rank 2: [258, 387) -> intersects block 1 [258, 300) and block 2 [300, 387); skips block 0
    #   rank 3: [387, 513) -> intersects block 2 [387, 513) only (126 rows, 3 padded tail rows)
    b0 = _make_block(
        0,
        100,
        0,
        1000,
        ks=torch.arange(0, 100, dtype=torch.int32),
        ke=torch.arange(10, 110, dtype=torch.int32),
    )
    b1 = _make_block(
        100,
        300,
        1000,
        301_000,
        ks=torch.full((200,), 5, dtype=torch.int32),
        ke=torch.arange(200, dtype=torch.int32) + 299_000,
    )
    b2 = _make_block(
        300,
        513,
        301_000,
        305_000,
        ks=torch.full((213,), 7, dtype=torch.int32),
        ke=torch.arange(213, dtype=torch.int32) + 3000,
    )
    blocks = [b0, b1, b2]
    tc = 513

    ref = _simulate_tp_indexer(
        monkeypatch,
        tp_size=4,
        tc=tc,
        blocks=blocks,
        idx_topk=16,
        num_contexts=3,
        ctx_qsplit_enabled=False,
    )
    cand = _simulate_tp_indexer(
        monkeypatch,
        tp_size=4,
        tc=tc,
        blocks=blocks,
        idx_topk=16,
        num_contexts=3,
    )

    expected_plan_ranges = [
        [(0, 100, 0), (100, 129, 1000)],
        [(129, 258, 1000)],
        [(258, 300, 1000), (300, 387, 301_000)],
        [(387, 513, 301_000)],
    ]
    for r in range(4):
        got = [(pb.token_start, pb.token_end, pb.k_token_start) for pb in cand.steps[r]["ix_plan"]]
        assert got == expected_plan_ranges[r]
        assert torch.equal(cand.topk_bufs[r], ref.topk_bufs[0])


def test_uncovered_block_gap_falls_back_safely_and_tail_padding_boundary(monkeypatch) -> None:
    """Uncovered [0, tc) block gaps fall back without propagating uninitialized _topk_buf rows."""
    _install_indexer_mocks(monkeypatch, idx_topk=16)

    # (A) Incomplete coverage: trailing gap [48, 65), leading gap [0, 4), and interior gap [20, 24).
    # Must refuse local_split so garbage from torch.empty _topk_buf is never copied & allgathered.
    tc = 65
    gap_cases = [
        [_make_block(0, 48, 0, 1_300_000)],
        [_make_block(4, 65, 0, 1_048_576)],
        [_make_block(0, 20, 0, 1_048_576), _make_block(24, 65, 0, 1_048_576)],
    ]
    for gappy_blocks in gap_cases:
        assert M._blocks_cover_range(gappy_blocks, tc) is False
        res = _simulate_tp_indexer(
            monkeypatch,
            tp_size=4,
            tc=tc,
            blocks=gappy_blocks,
            idx_topk=16,
        )
        assert res.allgather_records == [[]]
        for r in range(4):
            assert res.steps[r]["local_ctx_q_split"] is None

    # (B) Realistic full-coverage boundary at tc=65 across TP4 (per=17):
    #   rank 0: [0, 17), rank 1: [17, 34), rank 2: [34, 51), rank 3: [51, 65) (14 valid + 3 pad)
    #   Block 0 [0, 48) has full keys (48 * 1.3M = 62.4M >= 60M); Block 1 [48, 65) has n_k=0
    #   so rank 3 has zero scored MQA tiles (only zero-key -1 fill) and 3 trailing pad rows.
    #   Assert FULL [0, tc) output without slicing off any rows!
    full_blocks = [
        _make_block(0, 48, 0, 1_300_000),
        _make_block(
            48,
            65,
            1_300_000,
            1_300_000,
            ks=torch.zeros(17, dtype=torch.int32),
            ke=torch.zeros(17, dtype=torch.int32),
        ),
    ]
    assert M._blocks_cover_range(full_blocks, tc) is True
    ref = _simulate_tp_indexer(
        monkeypatch,
        tp_size=4,
        tc=tc,
        blocks=full_blocks,
        idx_topk=16,
        num_contexts=2,
        ctx_qsplit_enabled=False,
    )
    cand = _simulate_tp_indexer(
        monkeypatch,
        tp_size=4,
        tc=tc,
        blocks=full_blocks,
        idx_topk=16,
        num_contexts=2,
    )
    assert len(cand.allgather_records[0]) == 4
    # Rank 3's plan contains only the zero-key block [51, 65) with zero MQA tiles.
    rank3_plan = [
        (pb.token_start, pb.token_end, pb.n_k, len(pb.tiles)) for pb in cand.steps[3]["ix_plan"]
    ]
    assert rank3_plan == [(51, 65, 0, 0)]
    # Full [0, 65) bit-exact equality on every rank: [0, 48) scored, [48, 65) filled with -1.
    for r in range(4):
        assert torch.equal(cand.topk_bufs[r], ref.topk_bufs[0])
        assert torch.equal(cand.topk_bufs[r][:48, 0], torch.arange(48, dtype=torch.int32))
        assert torch.all(cand.topk_bufs[r][48:tc] == -1)
    # Rank 3's local_pad trailing pad rows [14:17] remain -1.
    assert torch.all(cand.steps[3]["ix_local_qsplit_pad"][14:17] == -1)


def test_zero_key_rows_filled_with_minus_one(monkeypatch) -> None:
    """Blocks with n_k <= 0 fill -1 on their local slice and reconstruct -1 across all ranks."""
    _install_indexer_mocks(monkeypatch, idx_topk=16)
    b0 = _make_block(
        0,
        32,
        0,
        0,
        ks=torch.zeros(32, dtype=torch.int32),
        ke=torch.zeros(32, dtype=torch.int32),
    )
    b1 = _make_block(32, 96, 0, 1_048_576)
    b2 = _make_block(
        96,
        129,
        1_048_576,
        1_048_576,
        ks=torch.zeros(33, dtype=torch.int32),
        ke=torch.zeros(33, dtype=torch.int32),
    )
    blocks = [b0, b1, b2]
    tc = 129

    ref = _simulate_tp_indexer(
        monkeypatch,
        tp_size=4,
        tc=tc,
        blocks=blocks,
        idx_topk=16,
        num_contexts=3,
        ctx_qsplit_enabled=False,
    )
    cand = _simulate_tp_indexer(
        monkeypatch,
        tp_size=4,
        tc=tc,
        blocks=blocks,
        idx_topk=16,
        num_contexts=3,
    )

    for r in range(4):
        assert torch.equal(cand.topk_bufs[r], ref.topk_bufs[0])
        assert torch.all(cand.topk_bufs[r][:32] == -1)
        assert torch.equal(cand.topk_bufs[r][32:96, 0], torch.arange(32, 96, dtype=torch.int32))
        assert torch.all(cand.topk_bufs[r][96:129] == -1)


def test_reused_shared_indexer_layers_layer_distinct_and_single_pad_init(monkeypatch) -> None:
    """Layer-distinct mock catches stale reuse; shared layers skip gather; pad inits once."""
    _install_indexer_mocks(monkeypatch, idx_topk=16)

    # Layer 0 (full) -> Layer 1 (shared) -> Layer 2 (shared) -> Layer 3 (full).
    layers = [
        _make_layer(0, has_indexer=True),
        _make_layer(1, has_indexer=False),
        _make_layer(2, has_indexer=False),
        _make_layer(3, has_indexer=True),
    ]
    tc = 513
    blocks = [_make_block(0, tc, 0, 131_072)]

    # Reference without local split.
    ref = _simulate_tp_indexer(
        monkeypatch,
        tp_size=4,
        tc=tc,
        blocks=blocks,
        idx_topk=16,
        layers=layers,
        ctx_qsplit_enabled=False,
    )
    # Candidate with local split: spy on torch.full to verify pad allocation happens once/rank.
    orig_full = torch.full
    pad_alloc_calls = 0

    def _counting_full(size, fill_value, *args, **kwargs):
        nonlocal pad_alloc_calls
        if list(size) == [129, 16] and fill_value == -1:
            pad_alloc_calls += 1
        return orig_full(size, fill_value, *args, **kwargs)

    monkeypatch.setattr(M.torch, "full", _counting_full)
    cand = _simulate_tp_indexer(
        monkeypatch,
        tp_size=4,
        tc=tc,
        blocks=blocks,
        idx_topk=16,
        layers=layers,
    )
    monkeypatch.setattr(M.torch, "full", orig_full)

    # Exactly 2 collectives (layers 0 and 3), 0 for shared layers 1 and 2.
    assert len(cand.allgather_records) == 2
    assert all(len(rec) == 4 for rec in cand.allgather_records)
    # One pad allocation per rank across both selecting layers (Pass 1 + Pass 2 share step dict).
    assert pad_alloc_calls == 4

    # Layer 0 and Layer 3 outputs MUST differ (col 4 holds layer_tag) and match unsplit reference
    # on EVERY rank, proving local_pad / topk_buf reuse across selecting layers is never stale.
    for r in range(4):
        snap_l0 = cand.layer_topk_snapshots[0][r]
        snap_l3 = cand.layer_topk_snapshots[1][r]
        assert torch.all(snap_l0[:, 4] == 0)
        assert torch.all(snap_l3[:, 4] == 3)
        assert not torch.equal(snap_l0, snap_l3)
        assert torch.equal(snap_l0, ref.layer_topk_snapshots[0][0])
        assert torch.equal(snap_l3, ref.layer_topk_snapshots[1][0])
        # Layer 0's trailing pad rows [126:129] on rank 3 were initialized once when local_pad was
        # allocated, never overwritten by layer 0 or layer 3, and never re-filled on later layers.
        if r == 3:
            assert torch.all(cand.steps[r]["ix_local_qsplit_pad"][126:129] == -1)

    # Verify _attention passes the gathered topk_buf[:tc] to _attn_ctx on BOTH selecting and
    # shared (reused) layers, and never triggers an extra allgather on shared layers.
    target = _make_target(
        tp_rank=1,
        tp_size=4,
        idx_topk=16,
    )
    target.core.heads = 16
    target.core.qk_dim = 128
    target.core.kv_lora = 512
    target.core.v_dim = 128
    target.core.lat_dim = 576
    target.core._pool_row = [0, 1]
    seen_topk_in_mla: list[tuple[int, torch.Tensor]] = []

    monkeypatch.setattr(
        M, "cute_dsl_fp8_block_scale_linear", lambda x, *a: torch.zeros((x.shape[0], 16 * 128))
    )
    monkeypatch.setattr(M, "ssmax_scaling_fused_q", lambda *a: None)
    monkeypatch.setattr(M, "bmm_out", lambda *a: None)
    monkeypatch.setattr(M, "ds_mla_rope_append", lambda *a: None)

    gather_calls = []

    def _ag(inp, sizes, group, process_group=None):
        del sizes, group, process_group
        gather_calls.append(inp.shape)
        full = torch.full((4 * inp.shape[0], 16), -1, dtype=torch.int32)
        full[:tc, 0] = torch.arange(tc, dtype=torch.int32)
        return full

    monkeypatch.setattr(M, "allgather", _ag)
    monkeypatch.setattr(
        target,
        "_attn_ctx",
        lambda step, L, fq, lat_out, req_idx, topk_buf, ctx: seen_topk_in_mla.append(
            (L.index, topk_buf[:tc].clone())
        ),
    )

    step = _make_step(tc=tc, blocks=blocks)
    step["block_table"] = torch.zeros((1, 4), dtype=torch.int32)
    step["latent_pool"] = torch.zeros((1, 2, 1, 576), dtype=torch.bfloat16)
    topk_buf = torch.full((tc, 16), -77, dtype=torch.int32)
    scratch = SimpleNamespace(
        attn_out=torch.zeros((tc, 16 * 128), dtype=torch.bfloat16),
        fused_q=torch.zeros((tc, 64, 576), dtype=torch.bfloat16),
        lat_out=torch.zeros((tc, 16, 512), dtype=torch.bfloat16),
        nope_lat=torch.zeros((tc, 576), dtype=torch.bfloat16),
    )
    x = torch.zeros((tc, 16), dtype=torch.bfloat16)
    pos = torch.arange(tc, dtype=torch.int32)
    req_idx = torch.zeros(tc, dtype=torch.int32)

    layer_full = SimpleNamespace(
        index=0,
        rope=True,
        nope=64,
        owner=False,
        kv_source=0,
        wq=None,
        wq_s=None,
        ssmax_s=None,
        ssmax_b=None,
        k_b=torch.zeros((16, 64, 512)),
        v_b_t=torch.zeros((16, 512, 128)),
        indexer=_make_layer(0, has_indexer=True).indexer,
    )
    layer_shared = SimpleNamespace(
        index=1,
        rope=True,
        nope=64,
        owner=False,
        kv_source=1,
        wq=None,
        wq_s=None,
        ssmax_s=None,
        ssmax_b=None,
        k_b=torch.zeros((16, 64, 512)),
        v_b_t=torch.zeros((16, 512, 128)),
        indexer=None,
    )

    target._attention(step, layer_full, x, pos, req_idx, topk_buf, scratch, None, tc, False, True)
    target._attention(step, layer_shared, x, pos, req_idx, topk_buf, scratch, None, tc, False, True)

    assert len(gather_calls) == 1
    assert [idx for idx, _ in seen_topk_in_mla] == [0, 1]
    assert torch.equal(seen_topk_in_mla[0][1][:, 0], torch.arange(tc, dtype=torch.int32))
    assert torch.equal(seen_topk_in_mla[1][1], seen_topk_in_mla[0][1])
