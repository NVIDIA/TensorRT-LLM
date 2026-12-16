# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The q strides of the target's request-grouped sparse GQA calls.

The request-grouped kernel compiles per q strides, and the engine's warm-up runs decode steps
only. Over an fp8 pool a mixed or draft-extend step's grouped call reads q with the strides the
decode step at its layout reads q with, so it runs the kernels that step's warm-up compiled, and
it takes the step's generation rows' q and request indices. The kernels are stubbed over CPU
tensors; the grouped entry's own `serves` decides.
"""

import contextlib
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp import archs
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_nvfp4__sm_10x__default import (  # noqa: E501
    modeling as M,
)

_D, _TPB = 256, 32
#: (q heads, KV heads, fused input projection row heads): one rank, and a tp2 / tep2 rank.
_LAYOUT = {True: (24, 2, 55), False: (12, 1, 29)}
_NO_STREAM = SimpleNamespace(wait_stream=lambda other: None)
#: The draft layer's fused input projection weight, as `_draft_mm` is handed it at one rank.
_DRAFT_ATTN_IN = object()


def _ids(rows: int, width: int) -> torch.Tensor:
    """`[rows, width]` bf16, every element of row r equal to r: a row's identifier wherever it
    goes (exact to 256 rows)."""
    return torch.arange(rows).to(torch.bfloat16)[:, None].expand(rows, width).contiguous()


def _gqa_stubs(monkeypatch) -> SimpleNamespace:
    """Stub the sparse GQA kernels the attention paths reach over an e4m3 pool: each returns
    zeros, and `strides`, `q` and `requests` collect the grouped calls' q row strides, q and
    request indices. The grouped entry keeps its own `serves`, on SM103; CUDA streams are
    no-ops."""
    rec = SimpleNamespace(strides=[], q=[], requests=[])

    class Grouped:
        serves = staticmethod(M.qsa_sparse_gqa_grouped_cute.serves)

        def __call__(self, q, k, v, table, selected, request_indices, *args):
            rec.strides.append(q.stride(0))
            rec.q.append(q.float().clone())
            rec.requests.append(request_indices.clone())
            return torch.zeros(q.shape, dtype=q.dtype)

    class PerRow:
        @staticmethod
        def fuses_output_gate(q, k, sel, gate):
            return True

        def __call__(self, *, q, **_):
            return torch.zeros(q.shape, dtype=q.dtype)

    _stub(
        monkeypatch,
        qsa_sparse_gqa_grouped_cute=Grouped(),
        qsa_paged_sparse_gqa=PerRow(),
        _sparse_decode_supports=lambda q, k, sel: False,
        fused_sigmoid_mul_inplace=lambda out, gate, **k: None,
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: archs.SM_103)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: _NO_STREAM)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    return rec


def _stub(monkeypatch, **stubs) -> None:
    for name, value in stubs.items():
        monkeypatch.setattr(M, name, value)


def _dsp_core(one_rank: bool):
    """A core at one rank (24 q / 2 KV heads) or at a tep2 rank (12 / 1 heads) over one layer of
    an e4m3 pool of 4 pages, with what the attention paths read; returns `(core, kv)`."""
    hq, hk, row = _LAYOUT[one_rank]
    data = torch.empty(4, hk, _TPB, _D, dtype=torch.float8_e4m3fn)
    kv = SimpleNamespace(k=data, v=data, k_scale=None, v_scale=None)
    pools = SimpleNamespace(kv=[kv], index_cache=[None], position_cache=None, pool_idx=[0])
    core = SimpleNamespace(
        one_rank=one_rank, heads_q=hq, heads_kv=hk, head_dim=_D, attn_in_width=row * _D,
        attn_in_tail_heads=row - hq - hk, qkv_width=(hq + 2 * hk) * _D, q_width=hq * _D,
        index_scratch_width=(row - 2 * hq - 2 * hk) * _D, index_col=(2 * hq + 2 * hk) * _D,
        index_heads=4, index_kv_heads=1, index_head_dim=128, token_topk=2048, compress_ratio=4,
        softmax_scale=_D**-0.5, rotary_dim=64, eps=1e-6, mrope_section1=11, mrope_section2=10,
        kv_scale_quant_orig=None, kv_scale_orig_quant=None, quant_mode=0, dense_threshold=0,
        mtp_enabled=True, mtp_index_share=False, dp_size=1, stream=8, decode_mm=None,
        _cos_sin=None, _mtp_cos_sin=None, _side_stream=_NO_STREAM,
        _bound=SimpleNamespace(pools=pools),
        _mtp=SimpleNamespace(q_norm=None, k_norm=None, idx_qn=None, idx_kn=None, o=None),
        _mtp_attn_in=_DRAFT_ATTN_IN, _mtp_gemv8={}, tp_sum=lambda t: t,
    )  # fmt: skip
    return core, kv


def _selection_stubs(monkeypatch, rows: int) -> None:
    """The index side of a step: no stores, zero scores, the selection left as allocated."""
    _stub(
        monkeypatch,
        _index_query=lambda core, scratch: scratch,
        _index_plane=lambda *a: None,
        _store_kv=lambda *a: None,
        _score_and_select=lambda *a: None,
        qsa_paged_index_scores=lambda **k: torch.zeros(rows, 8),
        _topk_expand_supports=lambda scores: False,
        _selection=lambda *a: None,
        _live_score_columns=lambda core, md, batch: 0,
    )


_LAYER = SimpleNamespace(
    **dict.fromkeys(
        ("attn_in", "attn_in8", "attn_in_g", "attn_in_m", "o", "o8", "o_g", "o_m", "q_norm",
         "k_norm", "idx_qn", "idx_kn")
    )
)  # fmt: skip


def _decode_step(monkeypatch, one_rank: bool, requests: int, rpr: int):
    """A generation-only step, `requests` requests of `rpr` rows, through the decode target's
    attention block (`_attention_one_rank` at one rank)."""
    rec = _gqa_stubs(monkeypatch)
    core, _ = _dsp_core(one_rank)
    rows = requests * rpr
    proj = _ids(rows, core.attn_in_width)
    _selection_stubs(monkeypatch, rows)
    _stub(
        monkeypatch,
        _dense_mm=lambda x, w, w8, mm, kind, *a, **k: proj if kind == "in" else x,
        one_rank_attn_decode_prologue=lambda *a, **k: None,
        qwen4_exp_attn_decode_prologue=lambda *a, **k: None,
        _attention_rope=lambda *a: None,
    )
    z = torch.zeros(rows, dtype=torch.int32)
    table = torch.zeros(64, 8, dtype=torch.int32)
    req = torch.arange(rows, dtype=torch.int32)
    qsa = (req, z.long(), z, z, z, z, table, _TPB, None, None, None, True)
    target = SimpleNamespace(core=core, _kv_probe=None, _attention_prologue=lambda *a: None)
    target._attention_one_rank = lambda *a: M.DecodeTarget._attention_one_rank(target, *a)
    bf16 = torch.bfloat16
    M.DecodeTarget._attention_block(
        target, torch.zeros(rows, 8, dtype=bf16), 0, _LAYER,
        _ids(rows, core.qkv_width), torch.zeros(rows, core.index_scratch_width, dtype=bf16),
        torch.zeros(rows, core.q_width, dtype=bf16), qsa, {"predicted_tokens_per_seq": rpr}, False,
    )  # fmt: skip
    return rec


def _mixed_step(monkeypatch, one_rank: bool, requests: int, rpr: int):
    """A step with 5 context rows, then `requests` generation requests of `rpr` rows, through
    the prefill target's attention core."""
    rec = _gqa_stubs(monkeypatch)
    core, _ = _dsp_core(one_rank)
    num_ctx = 5
    rows = num_ctx + requests * rpr
    _selection_stubs(monkeypatch, rows)
    z = torch.zeros(rows, dtype=torch.int32)
    table = torch.zeros(64, 8, dtype=torch.int32)
    step = SimpleNamespace(
        qsa=(torch.arange(rows, dtype=torch.int32), z.long(), z, z, z, z, table, _TPB, None, True),
        num_tokens=rows, stage=False, nvfp4_context=None, fp8_pages=None, live_cols=None,
        attn={"num_ctx_tokens": num_ctx, "predicted_tokens_per_seq": rpr},
    )  # fmt: skip
    target = SimpleNamespace(core=core, _layers=[None], _step=step, _kv_probe=None)
    t, bf16 = rows + 3, torch.bfloat16
    M.PrefillTarget._attention_core(
        target, _ids(t, core.attn_in_width), _ids(t, core.qkv_width),
        torch.zeros(t, core.index_scratch_width, dtype=bf16),
        torch.zeros(t, core.q_width, dtype=bf16), 0,
    )  # fmt: skip
    return rec


def _draft_stubs(monkeypatch, core, rows: int, contexts: list, requests: int, rpr: int):
    """The draft layer's step around its attention: projections, index branch and tail stubbed
    (packed q, k, v rows and the interleaved gate, as `_mtp_qkv` returns them). Returns the
    step's metadata (`contexts`: the context requests' row counts) and the draft binding."""
    _selection_stubs(monkeypatch, rows)
    proj = _ids(rows, core.attn_in_width)
    qkv = _ids(rows, core.qkv_width)
    qg = _ids(rows, core.heads_q * 2 * _D).view(rows, core.heads_q, 2 * _D)
    _stub(
        monkeypatch,
        TrtllmAttentionMetadata=object,
        _draft_mm=lambda x, w, packed, gemm: proj if w is _DRAFT_ATTN_IN else x,
        qwen4_exp_qk_norm_rope=lambda *a, **k: None,
        qsa_paged_index_store=lambda *a, **k: None,
        qsa_prefill_compress=lambda *a, **k: None,
        _draft_pad_rows=lambda core, counts, rows: 0,
        _draft_positions=lambda positions: (None, None, None),
        _mtp_front=lambda core, mtp, embed, ids, hidden: (hidden, hidden, hidden),
        _mtp_qkv=lambda core, mtp, mixed, pos3: (qkv, qg[:, :, _D:], None, None),
        _mtp_index_branch=lambda *a: torch.zeros(rows, 4, 128),
        _mtp_tail=lambda core, mtp, x, attn, inject, pad_rows: x,
    )
    z = torch.zeros(rows, dtype=torch.int32)
    seqs = len(contexts) + requests
    md = SimpleNamespace(
        num_ctx_tokens=sum(contexts), num_contexts=len(contexts), num_seqs=seqs, num_tokens=rows,
        kv_lens_runtime=torch.ones(seqs, dtype=torch.int32),
        seq_lens_cuda=torch.tensor(contexts + [rpr] * requests, dtype=torch.int32),
        qsa_in_mtp_draft_loop=False, qsa_indexer_skip_topk=False,
        qsa_req_idx_per_token=torch.arange(rows, dtype=torch.int32),
        qsa_logical_positions=z.long(), qsa_block_table=torch.zeros(64, 8, dtype=torch.int32),
        tokens_per_block=_TPB, qsa_topk_indices=z, qsa_visible_blocks=z, qsa_sequence_lengths=z,
        qsa_topk_row_starts=z,
    )  # fmt: skip
    draft = SimpleNamespace(kv=core._bound.pools.kv[0], index_cache=None, position_cache=None)
    core._draft_step_bind = lambda md: (draft, 0)
    return md, draft


def _draft_decode_step(monkeypatch, one_rank: bool, requests: int, rpr: int):
    """The draft loop's draft-extend step over a generation-only batch, `rpr` rows a request:
    `_mtp_attention` at one rank, `mtp_forward` at a tep2 rank."""
    rec = _gqa_stubs(monkeypatch)
    core, _ = _dsp_core(one_rank)
    rows = requests * rpr
    md, draft = _draft_stubs(monkeypatch, core, rows, [], requests, rpr)
    hidden = torch.zeros(rows, core.stream, dtype=torch.bfloat16)
    if one_rank:
        M.DecodeTarget._mtp_attention(
            SimpleNamespace(core=core), hidden, md, {}, draft, 0, rows, requests, rpr, True,
            False, False, None, None, None,
        )  # fmt: skip
    else:
        target = SimpleNamespace(core=core, step_args=lambda md: {}, _trunk_pos3=None)
        positions = torch.zeros(3, rows, dtype=torch.int32)
        M.DecodeTarget.mtp_forward(target, None, None, positions[0], positions, hidden, md)
    return rec


def _draft_extend_step(monkeypatch, one_rank: bool, requests: int, rpr: int):
    """The draft-extend step of a batch with two context requests (3 and 4 rows) and `requests`
    generation requests of `rpr` rows: each context request's last row and every generation row
    are attended."""
    rec = _gqa_stubs(monkeypatch)
    core, _ = _dsp_core(one_rank)
    rows = 7 + requests * rpr
    md, _ = _draft_stubs(monkeypatch, core, rows, [3, 4], requests, rpr)
    target = SimpleNamespace(core=core, step_args=lambda md: {})
    hidden = torch.zeros(rows, core.stream, dtype=torch.bfloat16)
    ids = torch.zeros(rows, dtype=torch.int32)
    M.PrefillTarget.mtp_forward(target, None, None, ids, None, hidden, md)
    return rec


@pytest.mark.cpu_only
@pytest.mark.parametrize("one_rank", [True, False], ids=["one rank", "tep2"])
def test_mixed_grouped_calls_read_q_with_the_decode_steps_strides(one_rank, monkeypatch) -> None:
    """The grouped kernel compiles per q strides, and the engine's warm-up runs decode steps
    only: a mixed step's grouped call reads q with the strides of the decode step at its layout
    (off the projection row at one rank, off the packed rows elsewhere), the trunk's and the
    draft layer's alike. Each grouped call takes its step's generation rows, q and request
    indices alike (every row's inputs carry its row number): all rows of a decode step, the rows
    past the 5 context rows of a mixed step, past the two context requests' 7 of a draft-extend
    step."""
    core, _ = _dsp_core(one_rank)
    want = core.attn_in_width if one_rank else core.qkv_width
    requests, rpr = 32, 4
    rows = requests * rpr
    first_gen = {_decode_step: 0, _mixed_step: 5, _draft_decode_step: 0, _draft_extend_step: 7}
    for decode, mixed in ((_decode_step, _mixed_step), (_draft_decode_step, _draft_extend_step)):
        recs = [step(monkeypatch, one_rank, requests, rpr) for step in (decode, mixed)]
        strides = [rec.strides for rec in recs]
        assert strides == [[want], [want]], (decode.__name__, strides)
        for step, rec in zip((decode, mixed), recs):
            gen = torch.arange(first_gen[step], first_gen[step] + rows)
            (q,), (req,) = rec.q, rec.requests
            assert torch.equal(q, gen.float()[:, None, None].expand(rows, *q.shape[1:])), (
                step.__name__
            )
            assert torch.equal(req.long(), gen), step.__name__


@pytest.mark.cpu_only
@pytest.mark.parametrize("one_rank", [True, False], ids=["one rank", "tep2"])
def test_draft_decode_q_is_the_rows_packed_q(one_rank) -> None:
    """A draft-extend step's generation rows' q, gathered with the draft decode step's strides."""
    core, _ = _dsp_core(one_rank)
    qkv = torch.randn(9, core.qkv_width).to(torch.bfloat16)
    rows = torch.tensor([2, 6, 7, 8])
    q = M._draft_decode_q(core, qkv, rows)
    assert torch.equal(q, M._packed_q(core, qkv)[rows])
    assert q.stride(0) == (core.attn_in_width if one_rank else core.qkv_width)
