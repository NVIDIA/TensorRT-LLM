# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test of decode under a CUDA graph on a small Inkling 2 model (`_inkling2_small_model.py`).

The engine captures a decode step once and replays it for later steps of the same batch size: a
replay runs no Python, refills only the input ids, positions and the attention metadata's device
buffers, and runs the target's pre-replay hook, which stages the step's convolution slots and
page tables. Replayed steps give the logits of the same steps run eagerly, also when a step's
token starts a new KV cache block, and when the engine pads the batch up to a captured size.

The padding rows hold a slot and a page of their own, so the real rows of a padded batch get the
logits of the same batch without padding. Only nearly: a padded batch can take other GEMM and MoE
tiles, which round differently, and the model amplifies a rounding difference (see
`test_chunked_prefill.py`). So that comparison bounds the mean absolute logit difference, which
padding rows that write a real request's windows exceed many times over (the negative control).
"""

from types import SimpleNamespace

import _inkling2_small_model as small
import pytest
import torch

from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDA_GRAPH_DUMMY_REQUEST_ID
from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 103,
    reason="the target's kernels are certified on sm_103 only",
)

#: Past the 64-token window, across a 32-token block boundary on the third decode step, and a
#: one-token prompt.
PROMPT_LENS = (93, 29, 1)
STEPS = 6
VOCAB = small.SMALL_TEXT["unpadded_vocab_size"]
ATOL, RTOL = 0.05, 0.02
#: Bound on the mean absolute logit difference a padded batch makes in the real rows. Measured, the
#: padded batch makes about 0.02, and padding rows that share the first row's slot about 2.4.
PADDING_MEAN_DIFFERENCE = 0.5


@pytest.fixture(scope="module")
def model():
    with small.SmallModel(seed=0) as m:
        yield m


@pytest.fixture(scope="module")
def batch():
    g = torch.Generator().manual_seed(2)
    prompts = [torch.randint(0, VOCAB, (n,), generator=g).tolist() for n in PROMPT_LENS]
    tokens = torch.randint(0, VOCAB, (STEPS, len(PROMPT_LENS)), generator=g).tolist()
    return prompts, tokens


def _prefilled(model, prompts):
    requests = [model.new_request(p) for p in prompts]
    for request, prompt in zip(requests, prompts):
        model.prefill(request, [len(prompt)])
    return requests


@torch.inference_mode()
def _decode_steps(model, prompts, tokens, *, padding=0, replay=False):
    """The real rows' logits of each decode step, `[R, vocab]` per step.

    `padding` rows of the engine's CUDA-graph padding request follow the real ones, as the engine
    pads a batch: one request, never advanced, repeated in every padding row. Without `replay`
    every step runs eagerly. With it, step 0 runs eagerly through the graph's buffers (the
    engine's warmup), step 1 is captured, and every step from 1 on is a replay after the
    pre-replay hook."""
    requests = _prefilled(model, prompts)
    dummies = []
    if padding:
        (dummy,) = model.manager.add_dummy_requests([CUDA_GRAPH_DUMMY_REQUEST_ID], is_gen=True)
        dummies = [dummy] * padding
    rows = len(requests) + padding
    md = hook = graph = static_logits = static_ids = static_positions = None
    if replay:
        hooks = []
        model.model.register_cuda_graph_pre_replay_hooks(
            SimpleNamespace(register_pre_replay_hook=hooks.append)
        )
        (hook,) = hooks
        template = model.metadata(
            requests + dummies,
            [1] * rows,
            [len(p) for p in prompts] + [0] * padding,
            is_context=False,
        )
        md = template.create_cuda_graph_metadata(rows)
        static_ids = torch.zeros(rows, dtype=torch.int, device="cuda")
        static_positions = torch.zeros((1, rows), dtype=torch.int, device="cuda")
    out = []
    try:
        for step, step_tokens in enumerate(tokens):
            past = model.begin_decode(requests, step_tokens)
            # The padding request's one token is never committed: every step it is at position 0.
            cached = past + [0] * padding
            step_md = model.metadata(
                requests + dummies, [1] * rows, cached, is_context=False, md=md
            )
            ids, positions = model.inputs([[t] for t in step_tokens] + [[0]] * padding, cached)
            if not replay:
                logits = model.model.forward(step_md, input_ids=ids, position_ids=positions)
            else:
                static_ids.copy_(ids)
                static_positions.copy_(positions)
                if step == 0:
                    logits = model.model.forward(
                        md, input_ids=static_ids, position_ids=static_positions
                    )
                else:
                    if graph is None:
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            static_logits = model.model.forward(
                                md, input_ids=static_ids, position_ids=static_positions
                            )
                    hook(None, rows, {}, {"attn_metadata": md})
                    graph.replay()
                    logits = static_logits
            out.append(logits.float()[: len(requests), :VOCAB].clone())
            model.end_decode(requests, past)
    finally:
        for request in requests + dummies[:1]:
            model.release(request)
    return out


def _assert_steps_close(actual, expected):
    for step, (a, b) in enumerate(zip(actual, expected)):
        torch.testing.assert_close(
            a, b, atol=ATOL, rtol=RTOL, msg=lambda m, s=step: f"step {s}: {m}"
        )


def test_replayed_decode_steps_give_the_eager_logits(model, batch):
    prompts, tokens = batch
    eager = _decode_steps(model, prompts, tokens)
    replayed = _decode_steps(model, prompts, tokens, replay=True)
    assert all(torch.isfinite(step).all() for step in eager)
    _assert_steps_close(replayed, eager)


def _two_rows(batch):
    prompts, tokens = batch
    return prompts[:2], [step[:2] for step in tokens]


def _mean_difference(actual, expected):
    return (torch.cat(actual) - torch.cat(expected)).abs().mean().item()


def test_a_padded_replay_gives_the_padded_eager_logits(model, batch):
    """Two padding rows share the padding request's slot and page; replayed, the two real rows
    get the logits of the same padded batch run eagerly."""
    prompts, tokens = _two_rows(batch)
    eager = _decode_steps(model, prompts, tokens, padding=2)
    replayed = _decode_steps(model, prompts, tokens, padding=2, replay=True)
    _assert_steps_close(replayed, eager)


def test_padding_rows_leave_the_real_rows_alone(model, batch):
    prompts, tokens = _two_rows(batch)
    eager = _decode_steps(model, prompts, tokens)
    padded = _decode_steps(model, prompts, tokens, padding=2)
    mean = _mean_difference(padded, eager)
    assert mean <= PADDING_MEAN_DIFFERENCE, f"mean logit difference {mean:.3f}"


def test_the_comparison_sees_padding_rows_in_a_real_requests_slot(model, batch):
    """Negative control: padding rows staged with the first row's slot overwrite its windows."""
    prompts, tokens = _two_rows(batch)
    eager = _decode_steps(model, prompts, tokens)
    slots = model.manager._conv_slots
    lookup = slots.lookup

    def padding_takes_the_first_rows_slot(request_ids):
        request_ids = list(request_ids)
        found = lookup(request_ids)
        return [
            found[0] if request_id == CUDA_GRAPH_DUMMY_REQUEST_ID else slot
            for request_id, slot in zip(request_ids, found)
        ]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(slots, "lookup", padding_takes_the_first_rows_slot)
        shared = _decode_steps(model, prompts, tokens, padding=2)
    mean = _mean_difference(shared, eager)
    assert mean > PADDING_MEAN_DIFFERENCE, f"mean logit difference {mean:.3f}"
