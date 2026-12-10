# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The helix8 target's MLA generation path with the query chain beside the Helix indexer
(``K31MLA._forward_generation_beside_indexer``), built without its constructor on stand-in ops.

A generation step of up to ``_QUERY_CHAIN_BESIDE_INDEXER_MAX_ROWS`` rows predicts its Top-K on the calling stream
while the auxiliary stream runs the deferred ``q_b``, the padding heads, the W_UK absorption and the generation RoPE;
the attention call takes that prediction, and the step ends as on the one-stream path: the CP combine and the V
projection, or the Helix value exchange. Which steps take the path, where each launch is issued, and that the
attention call, the value exchange and the output see the same bits as on the one-stream path.
"""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

if not IS_CUTLASS_DSL_AVAILABLE:
    pytest.skip("the helix8 target imports the CuTe DSL kernels", allow_module_level=True)

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__helix8 import (  # noqa: E402, E501
    modeling,
)
from tensorrt_llm._torch.modules.multi_stream_utils import with_multi_stream  # noqa: E402

#: The stand-in MLA: 6 query heads padded to 8 for the kernel, 2 of them this rank's after the CP combine.
_HEADS, _PADDED, _RANK_HEADS = 6, 8, 2
_Q_LORA, _KV_LORA, _NOPE, _ROPE = 5, 4, 3, 2
_WIDTH = _KV_LORA + _ROPE
#: A step of 2 requests with 3-row verify windows.
_REQUESTS, _ROWS = 2, 6
_MAX_ROWS = modeling._QUERY_CHAIN_BESIDE_INDEXER_MAX_ROWS


def _order(calls, *names):
    """The positions of ``names`` in ``calls`` (each present once), asserted increasing."""
    positions = []
    for name in names:
        assert calls.count(name) == 1, (name, calls)
        positions.append(calls.index(name))
    assert positions == sorted(positions), (names, calls)


def _step(rows: int = _ROWS, **changes):
    step = dict(num_contexts=0, num_tokens=rows, num_seqs=_REQUESTS, is_ragged_verify=False)
    step.update(changes)
    return SimpleNamespace(**step)


def _mla(
    *, helix_cp: bool = True, fp8_pool: bool = True, offload: bool = False, absorb=torch.bfloat16
):
    """A ``K31MLA`` with the state its generation path reads, without the constructor."""
    gen = torch.Generator().manual_seed(7)
    mla = modeling.K31MLA.__new__(modeling.K31MLA)
    nn.Module.__init__(mla)
    mla.num_heads_tp, mla.num_heads_attn, mla.num_heads_tp_cp = _HEADS, _PADDED, _RANK_HEADS
    mla.q_lora_rank, mla.kv_lora_rank = _Q_LORA, _KV_LORA
    mla.qk_nope_head_dim, mla.qk_rope_head_dim, mla.qk_head_dim = _NOPE, _ROPE, _NOPE + _ROPE
    mla.mapping = SimpleNamespace(has_cp_helix=lambda: helix_cp)
    mla.mqa = SimpleNamespace(
        has_fp8_kv_cache=fp8_pool,
        sparse_params=SimpleNamespace(enable_kv_cache_offload=offload),
    )
    mla.q_b_proj = SimpleNamespace(
        weight=torch.randn(_HEADS * (_NOPE + _ROPE), _Q_LORA, generator=gen).bfloat16()
    )
    mla.k_b_proj_trans = nn.Parameter(
        torch.randn(_HEADS, _KV_LORA, _NOPE, generator=gen).to(absorb), requires_grad=False
    )
    return mla


@pytest.mark.parametrize("rows", [1, _ROWS, _MAX_ROWS])
def test_generation_steps_up_to_the_row_cap_take_the_path(rows: int) -> None:
    mla = _mla()
    assert mla._query_chain_beside_indexer(_step(rows), rows)
    # Op 2 asks with Op 1's rows whether the generation path projects the deferred q_b.
    assert mla._k31_gen_projects_q_b(torch.empty(rows, _Q_LORA), _step(rows))


@pytest.mark.parametrize(
    "mla_changes, step_changes, rows",
    [
        ({}, {}, 0),
        ({}, {}, _MAX_ROWS + 1),
        ({}, dict(num_contexts=1), _ROWS),  # a step with context rows
        ({}, dict(num_tokens=_ROWS - 1), _ROWS),  # padded rows
        (dict(helix_cp=False), {}, _ROWS),
        (dict(fp8_pool=False), {}, _ROWS),
        (dict(offload=True), {}, _ROWS),  # the prediction also fills the call's runtime parameters
        (dict(absorb=torch.float32), {}, _ROWS),
    ],
    ids=["no_rows", "over_cap", "contexts", "padded", "no_helix", "bf16_pool", "offload", "absorb"],
)
def test_other_steps_keep_the_one_stream_path(mla_changes, step_changes, rows: int) -> None:
    mla = _mla(**mla_changes)
    step = _step(rows, **step_changes)
    assert not mla._query_chain_beside_indexer(step, rows)
    assert not mla._k31_gen_projects_q_b(torch.empty(rows, _Q_LORA), step)


@pytest.mark.parametrize("value_exchange", [False, True], ids=["combine", "exchange"])
@pytest.mark.parametrize("multi_stream", [True, False], ids=["forked", "serial"])
def test_generation_runs_the_query_chain_beside_the_indexer(
    monkeypatch: pytest.MonkeyPatch, multi_stream: bool, value_exchange: bool
) -> None:
    calls = []
    current_stream = "main"
    aux_stream = object()
    predictions = []
    seen = []
    exchanged = []

    class _Event:
        def __init__(self, name: str) -> None:
            self.name = name
            self.count = 0

        def record(self) -> None:
            self.count += 1
            calls.append((f"{self.name}{self.count}_record", current_stream))

        def wait(self) -> None:
            calls.append((f"{self.name}{self.count}_wait", current_stream))

    @contextmanager
    def use_stream(stream: object):
        nonlocal current_stream
        assert stream is aux_stream
        previous_stream, current_stream = current_stream, "aux"
        try:
            yield
        finally:
            current_stream = previous_stream

    def fake_low_m_linear(x, weight, plan, pdl):
        assert plan is None and pdl is True
        calls.append(("q_b", current_stream))
        return F.linear(x.float(), weight.float()).to(x.dtype)

    def fake_bmm_out(a, b, out):
        calls.append(("absorb", current_stream))
        out.copy_(torch.bmm(a.float(), b.float()).to(out.dtype))

    def fake_rope(fused_q, q_pe, latent_cache, md, cu_q, cu_kv, counter, bmm1, bmm2, q8):
        """What mla_rope_generation leaves over an FP8 pool: the FP8 query of the real heads and the scheduler
        buffers; the rope half of ``fused_q`` stays unwritten."""
        calls.append(("rope", current_stream))
        assert q_pe.shape == (_ROWS, _PADDED, _ROPE) and not q_pe[:, _HEADS:].any()
        latent = fused_q[:, :_HEADS, :_KV_LORA].float()
        q8[:, :_HEADS, :_KV_LORA] = latent.abs().clamp(max=255).to(torch.uint8)
        q8[:, :_HEADS, _KV_LORA:] = q_pe[:, :_HEADS].float().abs().clamp(max=255).to(torch.uint8)
        cu_q.copy_(torch.arange(cu_q.numel(), dtype=torch.int32) * 3)
        cu_kv.copy_(torch.arange(cu_kv.numel(), dtype=torch.int32) * 5)
        counter.zero_()
        bmm1.fill_(0.5)
        bmm2.fill_(2.0)

    def fake_predict(mla_, q, md, **kwargs):
        calls.append(("predict", current_stream))
        assert q.shape[0] == _ROWS
        assert kwargs == dict(
            attention_input_type=modeling.AttentionInputType.generation_only,
            sparse_backend_args="args",
        )
        predictions.append((torch.arange(_ROWS * 2).view(_ROWS, 2), None))
        return predictions[-1]

    def fake_partials(mla_, q, md, *, predicted=None, **kwargs):
        """The attention call before the CP combine: the partials of the padded heads and their statistics."""
        calls.append(("attention", current_stream))
        if predicted is None:
            # The engine predicts inside the call.
            predicted = fake_predict(
                mla_,
                q,
                md,
                attention_input_type=kwargs["attention_input_type"],
                sparse_backend_args=kwargs["sparse_backend_args"],
            )
        fused = q.view(_ROWS, _PADDED, _WIDTH)
        seen.append(
            dict(
                predicted=predicted,
                latent_query=fused[:, :_HEADS, :_KV_LORA].clone(),
                padding_query=fused[:, _HEADS:].clone(),
                q_pe=kwargs["q_pe"].clone(),
                q8=kwargs["quant_q_buffer"].clone(),
                cu_q=kwargs["cu_q_seqlens"].clone(),
                cu_kv=kwargs["cu_kv_seqlens"].clone(),
                counter=kwargs["fmha_scheduler_counter"].clone(),
                bmm1=kwargs["mla_bmm1_scale"].clone(),
                bmm2=kwargs["mla_bmm2_scale"].clone(),
                latent_cache=kwargs["latent_cache"],
            )
        )
        partial = (
            fused[:, :, :_KV_LORA].float() + kwargs["quant_q_buffer"].sum() + predicted[0].sum()
        )
        stats = kwargs["quant_q_buffer"][:, :, :2].float()
        return partial.reshape(_ROWS, _PADDED * _KV_LORA), stats

    def rank_heads(partial, stats):
        heads = partial.view(_ROWS, _PADDED, _KV_LORA)[:, :_RANK_HEADS]
        return (heads + stats[:, :_RANK_HEADS, :1]).reshape(_ROWS, _RANK_HEADS * _KV_LORA)

    def fake_combine(mla_, partial, stats, md):
        calls.append(("combine", current_stream))
        return rank_heads(partial, stats)

    def fake_exchange(partial, stats, md, output):
        """``K31MLA._helix_value_exchange``: asked with the call's partials, their statistics, the step and the V
        projection's output buffer; a step it serves ends in that buffer."""
        calls.append(("exchange", current_stream))
        exchanged.append(dict(partial=partial.clone(), stats=stats.clone(), step=md, output=output))
        if value_exchange:
            output.copy_(2 * rank_heads(partial, stats))
        return value_exchange

    def fake_value_projection(attn_out_latent, output, *, fuse_gate=False):
        calls.append(("value", current_stream))
        assert fuse_gate is True
        output.copy_(attn_out_latent)
        return output

    mla = _mla()
    mla.aux_stream = aux_stream
    mla.ln_events = [_Event("fork"), _Event("join")]
    mla._rope_generation = fake_rope
    mla._helix_value_exchange = fake_exchange
    mla._value_projection = fake_value_projection
    monkeypatch.setattr(modeling, "k31_low_m_linear", fake_low_m_linear)
    monkeypatch.setattr(modeling, "bmm_out", fake_bmm_out)
    monkeypatch.setattr(modeling, "helix_mla_predict", fake_predict)
    monkeypatch.setattr(modeling, "helix_mla_partials", fake_partials)
    monkeypatch.setattr(modeling, "helix_mla_combine", fake_combine)
    monkeypatch.setattr(torch.cuda, "stream", use_stream)
    # maybe_execute_in_parallel records the auxiliary outputs on the calling stream after the join: keep that
    # query and lookup off the CUDA runtime.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: current_stream)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)

    step = _step()
    latent_cache = torch.zeros(_ROWS, _WIDTH)
    q_normed = torch.randn(_ROWS, _Q_LORA, generator=torch.Generator().manual_seed(11)).bfloat16()
    # After the attention call: the value exchange is asked on the calling stream; the CP combine and the V
    # projection follow only where it does not serve the step.
    ending = [("attention", "main"), ("exchange", "main")]
    if not value_exchange:
        ending += [("combine", "main"), ("value", "main")]

    def run(q):
        calls.clear()
        mla.ln_events[0].count = mla.ln_events[1].count = 0
        output = torch.zeros(_ROWS, _RANK_HEADS * _KV_LORA)
        with with_multi_stream(multi_stream):
            returned = mla.forward_absorption_generation(
                q, None, None, step, output, latent_cache=latent_cache, sparse_backend_args="args"
            )
        assert returned is output
        return output

    def ended_as_the_step_ends():
        _order(calls, *ending)
        if value_exchange:
            assert not {"combine", "value"} & {name for name, _ in calls}

    # Op 1 left q_b to the generation path: the normed q_a comes in.
    beside = run(q_normed)
    side = "aux" if multi_stream else "main"
    # The Top-K is predicted on the calling stream, ahead of the attention call, which takes it: one prediction.
    _order(calls, ("predict", "main"), ("attention", "main"))
    ended_as_the_step_ends()
    assert seen[0]["predicted"] is predictions[0] and len(predictions) == 1
    # The value exchange is asked with the step and with the V projection's output buffer.
    assert exchanged[0]["step"] is step and exchanged[0]["output"] is beside
    # The query chain runs beside it and is joined before the attention call.
    _order(calls, ("q_b", side), ("absorb", side), ("rope", side), ("attention", "main"))
    if multi_stream:
        _order(
            calls,
            ("fork1_record", "main"),
            ("predict", "main"),
            ("fork1_wait", "aux"),
            ("q_b", "aux"),
            ("rope", "aux"),
            ("join1_record", "aux"),
            ("join1_wait", "main"),
            ("attention", "main"),
        )
    else:
        assert not any(name.endswith(("_record", "_wait")) for name, _ in calls)

    # The one-stream path (no rows under the cap) on the q that Op 2 then projects: the attention call predicts
    # inside, after the query chain, and sees the same bits; so do the value exchange and the output.
    monkeypatch.setattr(modeling, "_QUERY_CHAIN_BESIDE_INDEXER_MAX_ROWS", 0)
    with pytest.raises(AssertionError, match="q_b was deferred"):
        run(q_normed)
    one_stream = run(mla._k31_q_b(q_normed))
    _order(calls, ("absorb", "main"), ("rope", "main"), ("attention", "main"), ("predict", "main"))
    _order(calls, ("predict", "main"), ("exchange", "main"))
    ended_as_the_step_ends()
    ahead, inside = seen
    assert ahead.keys() == inside.keys()
    for name in ahead:
        if name == "predicted":
            assert torch.equal(ahead[name][0], inside[name][0]) and ahead[name][1] is None
        elif name == "latent_cache":
            assert ahead[name] is latent_cache and inside[name] is latent_cache
        else:
            assert torch.equal(ahead[name], inside[name]), name
    # The padding heads are zero in the query and in its FP8 copy.
    assert not ahead["padding_query"].any() and not ahead["q8"][:, _HEADS:].any()
    asked_ahead, asked_inside = exchanged
    assert torch.equal(asked_ahead["partial"], asked_inside["partial"])
    assert torch.equal(asked_ahead["stats"], asked_inside["stats"])
    assert asked_inside["step"] is step and asked_inside["output"] is one_stream
    assert torch.equal(beside, one_stream) and beside.any()
