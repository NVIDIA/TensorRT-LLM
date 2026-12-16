# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which calls of the FP8 tp4 target's MTP worker take its sampling kernels (``ops/sampling``) and which keep the
built-in worker's: host-side decisions on shapes and flags, so a CUDA graph keeps the one it was captured with."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4 import (
    spec_worker,
)
from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor
from tensorrt_llm._torch.speculative import interface as spec_interface
from tensorrt_llm._torch.speculative.eagle3 import Eagle3OneModelWorker
from tensorrt_llm._torch.speculative.interface import SpecWorkerBase

pytestmark = pytest.mark.cpu_only

_Worker = spec_worker.Glm53MTPEagleWorker
VOCAB = 1024


def _worker(own_tail: bool = True) -> _Worker:
    worker = object.__new__(_Worker)
    nn.Module.__init__(worker)
    worker._pass_graphs = None
    worker._own_tail = own_tail
    worker._graph_passes = False
    worker._d2t = None
    worker._vocab_parallel_argmax = False
    worker._samples_sharded_temperature = False
    return worker


def _spec(rows: int = 4, **change) -> SimpleNamespace:
    fields = dict(
        use_rejection_sampling=True,
        draft_probs=torch.zeros(9, 3, VOCAB),
        batch_slot_ids=torch.zeros(8, dtype=torch.int64),
        request_temperatures=torch.ones(8),
        request_seeds=torch.zeros(8, dtype=torch.int64),
        request_offsets=torch.zeros(8, dtype=torch.int64),
        dummy_slot_row=8,
        is_ragged_verify=False,
    )
    fields.update(change)
    return SimpleNamespace(**fields)


@pytest.mark.parametrize(
    "change, takes",
    [
        ({}, True),
        ({"own_tail": False}, False),
        ({"draft_step": None}, False),
        ({"use_rejection_sampling": False}, False),
        ({"watermark_ready": True}, False),
        ({"d2t": True}, False),
        ({"draft_probs": None}, False),
        ({"batch_slot_ids": None}, False),
        ({"logits": torch.zeros(4, VOCAB, dtype=torch.float16)}, False),
        ({"logits": torch.zeros(4, 2 * VOCAB)[:, ::2]}, False),
        ({"logits": torch.zeros(5, VOCAB)}, False),
        ({"logits": torch.zeros(4, 3 * VOCAB)}, False),
        ({"draft_step": 3}, False),
        ({"request_temperatures": torch.ones(2)}, False),
        ({"request_seeds": torch.zeros(8, dtype=torch.int32)}, False),
        ({"logits": torch.zeros(4, VOCAB, dtype=torch.float32)}, True),
    ],
    ids=[
        "rejection-step",
        "disabled",
        "no-draft-step",
        "strict-acceptance",
        "watermark",
        "d2t-map",
        "no-probs-buffer",
        "no-slots",
        "fp16-logits",
        "strided-logits",
        "rows-not-requests",
        "wider-than-the-buffer",
        "past-the-draft-steps",
        "short-temperatures",
        "int32-seeds",
        "fp32-logits",
    ],
)
def test_which_draft_steps_take_the_draft_sampler(change, takes):
    worker = _worker(change.pop("own_tail", True))
    if change.pop("d2t", False):
        worker._d2t = torch.zeros(VOCAB, dtype=torch.int64)
    logits = change.pop("logits", torch.zeros(4, VOCAB, dtype=torch.bfloat16))
    draft_step = change.pop("draft_step", 1)
    watermark = change.pop("watermark_ready", False)
    spec = _spec(**change)
    if watermark:
        spec.watermark_ready = True
        spec.watermark = SimpleNamespace()
    assert worker._takes_draft_sample(logits, spec, 4, draft_step) is takes


def test_the_chain_override_is_installed_only_while_the_worker_runs(monkeypatch):
    seen = []

    def body(self, *args, **kwargs):
        seen.append(spec_interface._CHAIN_SPEC_SLOT_OVERRIDE)
        return "out"

    monkeypatch.setattr(Eagle3OneModelWorker, "_forward_impl", body)
    monkeypatch.setattr(_Worker, "_replays_later_passes", lambda self, *a: False)
    sentinel = object()
    monkeypatch.setattr(spec_interface, "_CHAIN_SPEC_SLOT_OVERRIDE", sentinel)
    worker = _worker()
    assert worker._forward_impl(*[None] * 7) == "out"
    assert seen[-1] == worker._chain_accept
    assert spec_interface._CHAIN_SPEC_SLOT_OVERRIDE is sentinel
    off = _worker(own_tail=False)
    off._forward_impl(*[None] * 7)
    assert seen[-1] is sentinel


def test_the_chain_override_declines_operands_it_does_not_take(monkeypatch):
    calls = []
    monkeypatch.setattr(
        spec_worker._chain, "chain_accept", lambda *args: calls.append(args) or "mine"
    )
    worker = _worker()
    buf = torch.zeros(9, 4, VOCAB)
    slots = torch.zeros(2, dtype=torch.int64)
    tokens = torch.zeros(2, 3, dtype=torch.int32)
    target = torch.zeros(2, 4, VOCAB)
    seed = torch.zeros(2, dtype=torch.int64)
    assert worker._chain_accept(buf, slots, 3, tokens, target, seed, seed) == "mine"
    for bad in (
        dict(
            num_draft=8,
            tokens=torch.zeros(2, 8, dtype=torch.int32),
            target=torch.zeros(2, 9, VOCAB),
        ),
        dict(target=torch.zeros(2, 4, VOCAB, dtype=torch.float16)),
        dict(tokens=tokens.long()),
        dict(seed=seed.int()),
        dict(target=torch.zeros(2, 4, 2 * VOCAB)[..., ::2]),
    ):
        args = dict(num_draft=3, tokens=tokens, target=target, seed=seed)
        args.update(bad)
        out = worker._chain_accept(
            buf, slots, args["num_draft"], args["tokens"], args["target"], args["seed"], seed
        )
        assert out is None, bad
    assert len(calls) == 1


@pytest.mark.parametrize(
    "change, in_place",
    [
        ({}, True),
        ({"own_tail": False}, False),
        ({"ragged": True}, False),
        ({"cheap_rows": True}, False),
        ({"fill_override": True}, False),
    ],
    ids=["eligible", "disabled", "ragged", "cheap-padding-rows", "fill-override"],
)
def test_which_padding_fills_run_in_place(monkeypatch, change, in_place):
    calls = []
    monkeypatch.setattr(
        spec_worker, "zero_padding_rows", lambda *args: calls.append(args) or args[0]
    )
    monkeypatch.setattr(
        SpecWorkerBase, "_zero_padding_rows", staticmethod(lambda logits, *a, **k: "built-in")
    )
    if change.get("cheap_rows"):
        monkeypatch.setattr(spec_interface, "_CHEAP_PADDING_ROWS", True)
    if change.get("fill_override"):
        monkeypatch.setattr(spec_interface, "_PADDING_FILL_OVERRIDE", lambda *a: None)
    worker = _worker(change.get("own_tail", True))
    spec = _spec(is_ragged_verify=change.get("ragged", False))
    logits = torch.zeros(3 * 4, VOCAB)
    out = worker._zero_padding_rows(logits, spec, 2, 5, 4, packed_verify=True)
    if in_place:
        assert out is logits and len(calls) == 1
        assert calls[0][2:] == (2, 4, 8)
    else:
        assert out == "built-in" and not calls


def test_the_in_place_fill_keeps_the_built_in_no_op_cases(monkeypatch):
    calls = []
    monkeypatch.setattr(
        spec_worker, "zero_padding_rows", lambda *args: calls.append(args) or args[0]
    )
    worker = _worker()
    logits = torch.zeros(8, VOCAB)
    for spec, rows in (
        (_spec(batch_slot_ids=None), 8),
        (_spec(dummy_slot_row=0), 8),
        (_spec(), 7),
    ):
        assert worker._zero_padding_rows(logits[:rows], spec, 0, 2, 4) is not None
    assert not calls


def test_target_logits_take_the_widening_gather_only_for_the_plain_processor(monkeypatch):
    worker = _worker()
    hidden = torch.zeros(4, 8)
    head = SimpleNamespace(widened=lambda h: ("widened", h.shape[0]))
    processor = LogitsProcessor()
    monkeypatch.setattr(
        SpecWorkerBase, "target_logits", lambda self, h, *args: ("built-in", h.shape[0])
    )
    spec = SimpleNamespace()
    assert worker.target_logits(hidden, head, processor, None, spec, None) == ("widened", 4)
    worker._vocab_parallel_argmax = True
    assert worker.target_logits(hidden, head, processor, None, spec, None) == ("built-in", 4)
    worker._vocab_parallel_argmax = False

    class Edited(LogitsProcessor):
        pass

    assert worker.target_logits(hidden, head, Edited(), None, spec, None) == ("built-in", 4)
    assert worker.target_logits(hidden, SimpleNamespace(), processor, None, spec, None) == (
        "built-in",
        4,
    )
    assert _worker(False).target_logits(hidden, head, processor, None, spec, None) == (
        "built-in",
        4,
    )


def test_a_generation_only_first_pass_reads_the_accepted_tokens_in_place(monkeypatch):
    monkeypatch.setattr(
        Eagle3OneModelWorker, "prepare_1st_drafter_inputs", lambda self, *args: {"built_in": True}
    )
    worker = _worker()
    worker.is_mtp_eagle = True
    accepted = torch.arange(3 * 5, dtype=torch.int32).view(3, 5)
    spec = SimpleNamespace(runtime_draft_len=3)
    inputs = worker.prepare_1st_drafter_inputs(
        None, "pos", "hidden", accepted, SimpleNamespace(num_contexts=0), spec, None
    )
    assert torch.equal(inputs["input_ids"], accepted[:, :4].flatten())
    assert inputs["position_ids"] == "pos" and inputs["hidden_states"] == "hidden"
    with_context = worker.prepare_1st_drafter_inputs(
        None, "pos", "hidden", accepted, SimpleNamespace(num_contexts=1), spec, None
    )
    assert with_context == {"built_in": True}
    assert _worker(own_tail=False).prepare_1st_drafter_inputs(
        None, "pos", "hidden", accepted, SimpleNamespace(num_contexts=0), spec, None
    ) == {"built_in": True}


def test_the_row_bookkeeping_keeps_the_built_in_ops_for_other_operands(monkeypatch):
    calls = []
    monkeypatch.setattr(
        spec_worker._draft_rows, "step0_rows", lambda *a: calls.append("rows") or "mine"
    )
    monkeypatch.setattr(
        spec_worker._draft_rows, "next_new_tokens", lambda *a: calls.append("next") or "mine"
    )
    monkeypatch.setattr(
        Eagle3OneModelWorker, "_step0_gather_ids", staticmethod(lambda *a: "built-in")
    )
    monkeypatch.setattr(SpecWorkerBase, "_prepare_next_new_tokens", lambda self, *a: "built-in")
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: True))
    worker = _worker()
    i32 = torch.zeros(8, dtype=torch.int32)
    spec = SimpleNamespace(max_num_requests=8, batch_indices_cuda=i32)
    assert worker._step0_gather_ids(i32, i32, spec, 2, 3, 3, 10) == "mine"
    assert worker._step0_gather_ids(i32.long(), i32, spec, 2, 3, 3, 10) == "built-in"
    assert worker._step0_gather_ids(i32, i32, spec, 9, 9, 3, 10) == "built-in"
    accepted = torch.zeros(8, 4, dtype=torch.int32)
    drafts = torch.zeros(3, 3, dtype=torch.int32)
    assert worker._prepare_next_new_tokens(accepted, drafts, i32, 3, i32[:3]) == "mine"
    assert worker._prepare_next_new_tokens(accepted.long(), drafts, i32, 3, i32[:3]) == "built-in"
    assert worker._prepare_next_new_tokens(accepted, drafts.t(), i32, 3, i32[:3]) == "built-in"
    assert _worker(own_tail=False)._step0_gather_ids(i32, i32, spec, 2, 3, 3, 10) == "built-in"
    assert calls == ["rows", "next"]


def test_the_mtp_layer_takes_the_first_step_row_pick():
    from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.modeling import (  # noqa: E501
        MTPLayer,
    )
    from tensorrt_llm._torch.speculative.interface import draft_layer_picks_rows

    seen = {}

    class Core:
        def mtp_forward(self, input_ids, hidden_states, attn_metadata, graphs, pick_rows):
            seen.update(graphs=graphs, pick_rows=pick_rows)
            return hidden_states

    layer = MTPLayer(Core())
    assert draft_layer_picks_rows(layer)
    rows = torch.tensor([3, 7])
    layer(
        input_ids=None, hidden_states="h", attn_metadata=None, pick_rows=rows, generation_graphs="g"
    )
    assert seen == {"graphs": "g", "pick_rows": rows}
