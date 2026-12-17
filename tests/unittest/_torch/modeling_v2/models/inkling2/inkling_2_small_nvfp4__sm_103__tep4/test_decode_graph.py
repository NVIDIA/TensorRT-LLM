# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test of decode under a CUDA graph on a small Inkling 2 model (`_inkling2_small_model.py`).

The engine captures a decode step once and replays it for later steps of the same batch size: a
replay runs no Python, refills only the input ids, positions and the attention metadata's device
buffers, and runs the target's pre-replay hook, which stages the step's convolution slots and
page tables. Replayed steps give the logits of the same steps run eagerly, also when a step's
token starts a new KV cache block, and when the engine pads the batch up to a captured size. In
the padded schedule a request joins between two replays and takes a padding row: the row changes
request, slot and convolution history at the same batch size.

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

pytestmark = small.REQUIRES_SM103

#: Past the 64-token window, across a 32-token block boundary on the third decode step, and a
#: one-token prompt.
PROMPT_LENS = (93, 29, 1)
STEPS = 6
VOCAB = small.VOCAB
ATOL, RTOL = 0.05, 0.02
#: Bound on the mean absolute logit difference a padded batch makes in the real rows. Measured over
#: three model and three input seeds, a padded batch makes at most 0.022, and padding rows that share
#: the first row's slot make 1.3 to 3.0.
PADDING_MEAN_DIFFERENCE = 0.5
#: Each schedule by its padding rows. Unpadded, the three requests decode from the first step.
#: Padded, the first two decode beside two padding rows, and the third joins before step 3.
SCHEDULES = {0: dict(padding=0, join=None), 2: dict(padding=2, join=3)}
#: The requests that decode from the first step in every schedule.
FIRST_ROWS = 2

model = small.model_fixture()


@pytest.fixture(scope="module")
def batch():
    g = torch.Generator().manual_seed(2)
    prompts = [torch.randint(0, VOCAB, (n,), generator=g).tolist() for n in PROMPT_LENS]
    tokens = torch.randint(0, VOCAB, (STEPS, len(PROMPT_LENS)), generator=g).tolist()
    return prompts, tokens


@pytest.fixture(scope="module")
def eager_runs(model, batch):
    """Each schedule's decode steps, run eagerly, by its padding rows."""
    prompts, tokens = batch
    return {
        padding: _decode_steps(model, prompts, tokens, **schedule)
        for padding, schedule in SCHEDULES.items()
    }


@torch.inference_mode()
def _decode_steps(model, prompts, tokens, *, padding=0, join=None, replay=False):
    """The real rows' logits of each decode step, `[R, vocab]` per step.

    `padding` rows of the engine's CUDA-graph padding request follow the real ones, as the engine
    pads a batch: one request, never advanced, repeated in every padding row. With `join`, the last
    prompt is prefilled before step `join`, and its request takes the first padding row from then
    on. Without `replay` every step runs eagerly. With it, step 0 runs eagerly through the graph's
    buffers (the engine's warmup), step 1 is captured, and every step from 1 on is a replay after
    the pre-replay hook. Every request is released, also when a step fails."""
    assert join is None or padding, "a joining request takes a padding row"
    first = prompts[:-1] if join is not None else prompts
    requests, dummy, out = [], None, []
    md = hook = graph = static_logits = static_ids = static_positions = None
    try:
        for prompt in first:
            requests.append(model.new_request(prompt))
            model.prefill(requests[-1], [len(prompt)])
        if padding:
            (dummy,) = model.manager.add_dummy_requests([CUDA_GRAPH_DUMMY_REQUEST_ID], is_gen=True)
        rows = len(requests) + padding
        if replay:
            hooks = []
            model.model.register_cuda_graph_pre_replay_hooks(
                SimpleNamespace(register_pre_replay_hook=hooks.append)
            )
            (hook,) = hooks
            template = model.metadata(
                requests + [dummy] * padding,
                [1] * rows,
                [len(p) for p in first] + [0] * padding,
                is_context=False,
            )
            md = template.create_cuda_graph_metadata(rows)
            static_ids = torch.zeros(rows, dtype=torch.int, device="cuda")
            static_positions = torch.zeros((1, rows), dtype=torch.int, device="cuda")
        for step, step_tokens in enumerate(tokens):
            if step == join:
                requests.append(model.new_request(prompts[-1]))
                model.prefill(requests[-1], [len(prompts[-1])])
            dummies = [dummy] * (rows - len(requests))
            real_tokens = step_tokens[: len(requests)]
            past = model.begin_decode(requests, real_tokens)
            # The padding request's one token is never committed: every step it is at position 0.
            cached = past + [0] * len(dummies)
            step_md = model.metadata(
                requests + dummies, [1] * rows, cached, is_context=False, md=md
            )
            ids, positions = model.inputs([[t] for t in real_tokens] + [[0]] * len(dummies), cached)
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
        for request in requests + ([dummy] if dummy is not None else []):
            model.release(request)
    return out


def _first_rows(steps):
    return torch.cat([step[:FIRST_ROWS] for step in steps])


@pytest.mark.parametrize("padding", sorted(SCHEDULES), ids=lambda p: f"padding{p}")
def test_replayed_decode_steps_give_the_eager_logits(model, batch, eager_runs, padding):
    """Replayed, every real row gets the logits of its schedule run eagerly. In the padded schedule
    the padding rows share one slot and page, and a request joins in a padding row."""
    prompts, tokens = batch
    eager = eager_runs[padding]
    replayed = _decode_steps(model, prompts, tokens, replay=True, **SCHEDULES[padding])
    assert all(torch.isfinite(step).all() for step in eager)
    assert [step.shape for step in replayed] == [step.shape for step in eager]
    for step, (actual, expected) in enumerate(zip(replayed, eager)):
        torch.testing.assert_close(
            actual, expected, atol=ATOL, rtol=RTOL, msg=lambda m, s=step: f"step {s}: {m}"
        )


def test_padding_rows_leave_the_real_rows_alone(eager_runs):
    mean = (_first_rows(eager_runs[2]) - _first_rows(eager_runs[0])).abs().mean().item()
    assert mean <= PADDING_MEAN_DIFFERENCE, f"mean logit difference {mean:.3f}"


def test_the_comparison_sees_padding_rows_in_a_real_requests_slot(model, batch, eager_runs):
    """Negative control: padding rows staged with the first row's slot overwrite its windows."""
    prompts, tokens = batch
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
        shared = _decode_steps(model, prompts, tokens, **SCHEDULES[2])
    mean = (_first_rows(shared) - _first_rows(eager_runs[0])).abs().mean().item()
    assert mean > PADDING_MEAN_DIFFERENCE, f"mean logit difference {mean:.3f}"
