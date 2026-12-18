# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the dep8 entry vocab_topk_fold (gen lever ``drafter_logit_fold``).

Every cell of ``VocabTopKFold.CELLS``, with the table built by ``transform_table`` from the drafter's own
``DFlashForCausalLM.apply_draft_logit_transform`` (on a stand-in carrying the served multiplier and softcap), against
``torch.topk(apply_draft_logit_transform(x), 16, dim=-1)`` -- the built-in computation, not the entry's
``reference`` -- values bit for bit (NaN payloads included) and indices equal, as [rows, V] and as the drafter's
[B, 7, V], eagerly and as a CUDA-graph replay. The exhaustive cell returns every one of the 65,536 transformed values.

The built-in transform is the one-pass soft cap (``modules/logit_soft_cap.soft_capped_logits``, in place
on the processor's FP32 logits); the table and the reference both call it, so the fold follows it bit for bit (it is
elementwise: a value's result does not depend on the tensor's shape).

The worker side (``speculative/dflash.py``): ``DFlashWorker._dflash2_global_top_k`` with the fold chosen for the step
gives the built-in path's candidate ids and unary logits bit for bit, and an FP32 block-logits buffer of the built-in
shape; a fold that declines the call runs the built-in transform and top-k.

The served call site: the drafter's head output reaches the worker through the stock ``LogitsProcessor``
(``lm_head(h).float()`` on the return_context_logits path) and the target's ``LMHead``, built as the gen role builds it
(attention DP with ``enable_lm_head_tp_in_adp``, column mode -> no tensor-parallel mode under attention DP, the full
vocabulary, a plain GEMM). With the fold ready the worker calls ``lm_head(h)`` itself (``_logit_fold_ready``): its BF16
output is the processor's input to the cast, and the fold (and a fold that declines: the transform's ``.float()`` of the
same tensor) gives the built-in processor -> transform -> top-k bits.

The lever's fold (``gen_levers.install_drafter_logit_fold``) never builds its table inside a CUDA-graph capture: a first
call under a capture declines (the worker then runs the built-in path in that graph), the next eager call builds the
table and folds bitwise, and a graph captured after that folds bitwise on replay.
"""

from __future__ import annotations

import zlib
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    gen_levers,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.spec.vocab_topk import (  # noqa: E501
    TOP_K,
    transform_table,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.spec.vocab_topk import (  # noqa: E501
    vocab_topk_fold as op,
)
from tensorrt_llm._torch.models.modeling_dflash import DFlashForCausalLM
from tensorrt_llm._torch.speculative import dflash as _dflash

__extra_import_path__ = ["../../../../..", "."]
from _validating import certifying  # noqa: E402,F401

assert torch.cuda.is_available(), "vocab_topk_fold requires a CUDA device"
VOCAB = 202048
#: The Muse Spark Open DFlash 2 drafter's transform (its config: output_multiplier, final_logit_softcapping).
MULTIPLIER, SOFTCAP = 0.1767766952966369, 20.0


def drafter(transform):
    if transform == "identity":
        return SimpleNamespace(logit_multiplier=1.0, logit_softcap=None)
    return SimpleNamespace(logit_multiplier=MULTIPLIER, logit_softcap=SOFTCAP)


def builtin_transform(model, logits):
    """The drafter's own method (unbound, on a stand-in with its two attributes); FP32 out. The identity stand-in
    returns the BF16 logits unchanged, which the built-in top-k then ranks as BF16 -> here as FP32 (exact)."""
    out = DFlashForCausalLM.apply_draft_logit_transform(model, logits)
    return out.float()


def make_inputs(spec, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    rows, vocab = spec["rows"], spec.get("vocab", VOCAB)
    if spec.get("exhaustive"):
        bits = torch.arange(65536, dtype=torch.int32, device="cuda").to(torch.int16)
        perm = torch.randperm(65536, generator=g, device="cuda")
        return bits[perm].view(torch.bfloat16).reshape(rows, vocab).contiguous()
    x = torch.randn(rows, vocab, generator=g, device="cuda") * 12
    if spec.get("saturated"):
        x = (
            x * 40
        )  # |logit| x multiplier / softcap >> 1: tanh rounds to exactly 1 for most of the top
    if spec.get("special"):
        cols = torch.randint(0, vocab, (rows, 6), generator=g, device="cuda")
        x.scatter_(1, cols[:, :2], float("nan"))
        x.scatter_(1, cols[:, 2:3], float("inf"))
        x.scatter_(1, cols[:, 3:4], float("-inf"))
        x.scatter_(1, cols[:, 4:5], 0.0)
        x.scatter_(1, cols[:, 5:6], -0.0)
    x = x.to(torch.bfloat16)
    if spec.get("special"):
        x.view(torch.int16)[0, 7] = 0x7FC1  # a second NaN payload
    return x.contiguous()


def check(out, ref):
    (v, i), (rv, ri) = out, ref
    assert torch.equal(i, ri), f"{int((i != ri).sum())} indices differ"
    assert torch.equal(v.view(torch.int32), rv.view(torch.int32)), "values differ"


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
def test_cell(cell, certifying):  # noqa: F811  (pytest fixture)
    certifying(op)
    model = drafter(cell.spec["transform"])
    x = make_inputs(cell.spec, zlib.crc32(cell.why.encode()))
    table = transform_table(lambda v: builtin_transform(model, v), x.device)
    op.is_valid(x, TOP_K, table)
    builtin = torch.topk(builtin_transform(model, x), TOP_K, dim=-1)
    check(op(x, TOP_K, table), builtin)
    check(op.reference(x, TOP_K, table), builtin)
    if x.shape[0] % 7 == 0:  # the drafter's [B, 7, V] layout
        x3 = x.view(-1, 7, x.shape[-1])
        check(op(x3, TOP_K, table), torch.topk(builtin_transform(model, x3), TOP_K, dim=-1))
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        op(x, TOP_K, table)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = op(x, TOP_K, table)
    graph.replay()
    torch.cuda.synchronize()
    check(replay, builtin)


def test_is_valid_refuses():
    x = torch.zeros(2, 64, device="cuda", dtype=torch.bfloat16)
    table = torch.zeros(65536, device="cuda")
    with pytest.raises(ValueError, match="serves k"):
        op.is_valid(x, 8, table)
    with pytest.raises(ValueError, match="contiguous CUDA BF16"):
        op.is_valid(x.float(), TOP_K, table)
    with pytest.raises(ValueError, match="FP32 \\[65536\\] table"):
        op.is_valid(x, TOP_K, table[:100])


class _Worker(SimpleNamespace):
    """The two DFlashWorker attributes _dflash2_global_top_k reads on the full-vocabulary path."""


@pytest.mark.parametrize("declines", [False, True])
def test_the_worker_takes_the_fold_bitwise(monkeypatch, declines):
    model = SimpleNamespace(logit_multiplier=MULTIPLIER, logit_softcap=SOFTCAP)
    model.apply_draft_logit_transform = (
        lambda logits: DFlashForCausalLM.apply_draft_logit_transform(model, logits)
    )
    x = make_inputs(dict(rows=56), 11).view(8, 7, VOCAB)
    table = transform_table(model.apply_draft_logit_transform, x.device)
    calls = []

    def fold(logits, k, draft_model):
        calls.append((logits.dtype, draft_model is model))
        return None if declines else op(logits, k, table)

    monkeypatch.setattr(_dflash, "_DRAFT_LOGIT_FOLD", fold)
    monkeypatch.setattr(_dflash, "_DRAFT_TOPK", None)
    worker = _Worker(_fold_draft_model=model, mapping=None)
    ids, unary, block = _dflash.DFlashWorker._dflash2_global_top_k(worker, x, None, TOP_K, VOCAB)
    assert calls == [(torch.bfloat16, True)] and worker._fold_draft_model is None
    builtin_logits = model.apply_draft_logit_transform(x.clone())
    ref_unary, ref_ids = torch.topk(builtin_logits, TOP_K, dim=-1)
    assert torch.equal(ids, ref_ids) and torch.equal(
        unary.view(torch.int32), ref_unary.view(torch.int32)
    )
    assert block.dtype == torch.float32 and block.shape == builtin_logits.shape
    if declines:  # the built-in transform ran: the block logits are the transformed logits, as without the fold
        assert torch.equal(block.view(torch.int32), builtin_logits.view(torch.int32))


def test_the_fold_applies_only_where_the_selector_takes_the_full_vocab_top_k(monkeypatch):
    worker = _dflash.DFlashWorker.__new__(_dflash.DFlashWorker)
    model = SimpleNamespace(has_candidate_selector=True)
    transform = object()
    bf16 = torch.zeros(1, dtype=torch.bfloat16)
    monkeypatch.setattr(_dflash, "_DRAFT_LOGIT_FOLD", None)
    assert not worker._logit_fold_applies(model, transform, bf16)  # not installed
    monkeypatch.setattr(_dflash, "_DRAFT_LOGIT_FOLD", lambda *a: None)
    assert worker._logit_fold_applies(model, transform, bf16)
    assert not worker._logit_fold_applies(model, None, bf16)  # no declared transform
    assert not worker._logit_fold_applies(
        SimpleNamespace(has_candidate_selector=False), transform, bf16
    )
    assert not worker._logit_fold_applies(model, transform, bf16.float())  # FP32 head output
    worker._d2t = torch.zeros(1)
    assert not worker._logit_fold_applies(model, transform, bf16)  # a draft-to-target vocab map
    worker._d2t = None

    class Refining(_dflash.DFlashWorker):
        def _refine_block_logits(self, draft_model, gen_logits, inputs, spec_metadata):
            return gen_logits

    refining = Refining.__new__(Refining)
    assert not refining._logit_fold_applies(
        model, transform, bf16
    )  # a drafter family that refines the logits


def test_the_lever_never_builds_its_table_inside_a_capture(monkeypatch):
    installed = []
    monkeypatch.setattr(_dflash, "set_draft_logit_fold", lambda fn, source: installed.append(fn))
    dflash7 = SimpleNamespace(
        spec_config=SimpleNamespace(spec_dec_mode=SimpleNamespace(name="DFLASH"), max_draft_len=7)
    )
    gen_levers.install_drafter_logit_fold(dflash7)
    fold = installed[0]
    model = SimpleNamespace(logit_multiplier=MULTIPLIER, logit_softcap=SOFTCAP)
    model.apply_draft_logit_transform = (
        lambda logits: DFlashForCausalLM.apply_draft_logit_transform(model, logits)
    )
    x = make_inputs(dict(rows=56), 21)
    builtin = torch.topk(builtin_transform(model, x), TOP_K, dim=-1)

    def captured(fn):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            with torch.cuda.graph(graph, stream=stream):
                out = fn()
        torch.cuda.current_stream().wait_stream(stream)
        return graph, out

    _, first = captured(lambda: fold(x, TOP_K, model))
    assert first is None  # no table yet: declined under the capture, nothing built
    check(fold(x, TOP_K, model), builtin)  # the eager call builds the table and folds
    graph, later = captured(lambda: fold(x, TOP_K, model))
    graph.replay()
    torch.cuda.synchronize()
    check(later, builtin)  # a graph captured after the eager build reads the eagerly built table


@pytest.mark.parametrize("declines", [False, True])
def test_the_worker_folds_the_served_head_output_bitwise(monkeypatch, declines):
    from tensorrt_llm._torch.modules.embedding import LMHead
    from tensorrt_llm._torch.modules.linear import TensorParallelMode
    from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor
    from tensorrt_llm.mapping import Mapping

    vocab, hidden, requests = 24576, 512, 8
    served = Mapping(
        world_size=8, rank=0, tp_size=8, enable_attention_dp=True, enable_lm_head_tp_in_adp=True
    )
    # as modeling_utils builds the target's head on the gen role (enable_lm_head_tp_in_adp: the TP branch's arguments)
    head = LMHead(
        vocab,
        hidden,
        dtype=torch.bfloat16,
        mapping=served,
        tensor_parallel_mode=TensorParallelMode.COLUMN,
        gather_output=True,
        reduce_output=False,
        use_custom_cublas_mm=False,
        quant_config=None,
    ).cuda()
    assert head.tp_mode is None and tuple(head.weight.shape) == (
        vocab,
        hidden,
    )  # attention DP: the full vocabulary
    g = torch.Generator(device="cuda").manual_seed(31)
    with torch.no_grad():
        head.weight.copy_(
            (torch.randn(vocab, hidden, generator=g, device="cuda") * 0.05).to(torch.bfloat16)
        )
    model = SimpleNamespace(
        logit_multiplier=MULTIPLIER,
        logit_softcap=SOFTCAP,
        has_candidate_selector=True,
        lm_head=head,
        logits_processor=LogitsProcessor(),
    )
    model.apply_draft_logit_transform = (
        lambda logits: DFlashForCausalLM.apply_draft_logit_transform(model, logits)
    )
    worker = _dflash.DFlashWorker.__new__(_dflash.DFlashWorker)
    worker._d2t = None
    table = transform_table(model.apply_draft_logit_transform, torch.device("cuda"))
    monkeypatch.setattr(
        _dflash,
        "_DRAFT_LOGIT_FOLD",
        lambda logits, k, m: None if declines else op(logits, k, table),
    )
    monkeypatch.setattr(_dflash, "_DRAFT_TOPK", None)
    assert worker._logit_fold_ready(model)
    h = (torch.randn(requests * 7, hidden, generator=g, device="cuda") * 3).to(torch.bfloat16)
    # the served chain: processor (lm_head(h).float()) -> transform -> top-k
    builtin_logits = model.logits_processor(h, head, None, True)
    builtin = model.apply_draft_logit_transform(builtin_logits.clone()).reshape(requests, 7, vocab)
    ref_unary, ref_ids = torch.topk(builtin, TOP_K, dim=-1)
    # the bypass: the same module call, before the cast
    bypass = head(h)
    assert bypass.dtype == torch.bfloat16 and torch.equal(bypass.float(), builtin_logits)
    assert worker._logit_fold_applies(model, model.apply_draft_logit_transform, bypass)
    worker._fold_draft_model = model
    ids, unary, block = _dflash.DFlashWorker._dflash2_global_top_k(
        worker, bypass.reshape(requests, 7, vocab), None, TOP_K, vocab
    )
    assert torch.equal(ids, ref_ids) and torch.equal(
        unary.view(torch.int32), ref_unary.view(torch.int32)
    )
    assert block.dtype == torch.float32 and block.shape == builtin.shape
    if declines:  # the transform's .float() of the same head output: the built-in values
        assert torch.equal(block.view(torch.int32), builtin.view(torch.int32))
    model.logits_processor = SimpleNamespace(
        forward=None
    )  # another processor: the worker keeps the built-in call
    assert not worker._logit_fold_ready(model)
