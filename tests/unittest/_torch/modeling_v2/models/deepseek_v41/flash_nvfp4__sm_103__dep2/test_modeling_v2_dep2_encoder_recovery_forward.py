# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep2 target's forward hands the engine's `context_requests` to its core, which reads their Encoder recovery plans
and consumes them only after a successful forward (stock's `DeepseekV41ForCausalLM.forward` contract).

The engine's `DecoderModelForCausalLM.forward` drops every extra keyword: through it the core never saw a recovery, the
plan stayed unconsumed and the request's next chunk failed `prepare_context_replay`'s Global-claim check (`Encoder
recovery input does not match its Global claim`). Host-only: the real outer and core forwards around a stub body and
logits processor.
"""

import importlib
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn

from tensorrt_llm._torch.pyexecutor.ced_replay import EncoderCheckpoint, EncoderReplay

modeling = importlib.import_module(
    "tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_103__dep2.modeling"
)


def _core(fail=False):
    """The real core's `forward` (its recovery bookkeeping) around a stub body that records what it ran with."""
    core = object.__new__(modeling.ModelingV2Core)
    nn.Module.__init__(core)
    core._recovery, core._recovery_logged, core.seen = None, False, []
    core.serves_images = False

    def body(attn_metadata, input_ids, position_ids, inputs_embeds, **kwargs):
        core.seen.append((core._recovery, dict(kwargs)))
        if fail:
            raise RuntimeError("forward failed")
        return torch.zeros(1)

    core._forward = body
    return core


def _outer(core):
    outer = object.__new__(modeling.ModelingV2DeepseekV41FlashNvfp4Sm103Dep2)
    nn.Module.__init__(outer)
    outer.model = core
    outer.spec_worker = None
    outer.lm_head = None
    outer.logits_processor = NS(
        forward=lambda out, head, md, ctx_logits: ("logits", out, ctx_logits)
    )
    return outer


def _requests():
    replay = EncoderReplay(request_id=7, cache_identity=1, global_end=4, start=0)
    checkpoint = EncoderCheckpoint(request_id=8, cache_identity=2, global_end=512)
    return [
        NS(py_request_id=7, py_ced_replay=replay),
        NS(py_request_id=8, py_ced_replay=checkpoint),
    ]


def test_context_requests_reach_the_core_and_the_replay_is_consumed():
    core, reqs = _core(), _requests()
    md = NS(seq_lens=[32516, 208])
    out = _outer(core)(md, input_ids=torch.zeros(4, dtype=torch.int32), context_requests=reqs)
    assert out[0] == "logits"
    ((recovery, kwargs),) = core.seen
    assert recovery == (
        [4, 0],
        [0, 0],
    )  # the replay's Global end and floor, read before the body ran
    assert "context_requests" not in kwargs and core._recovery is None
    assert reqs[0].py_ced_replay.consumed and reqs[0].py_ced_replay.num_tokens == 0


def test_a_failed_forward_leaves_the_replay_unconsumed():
    core, reqs = _core(fail=True), _requests()
    with pytest.raises(RuntimeError):
        _outer(core)(
            NS(seq_lens=[36, 208]),
            input_ids=torch.zeros(4, dtype=torch.int32),
            context_requests=reqs,
        )
    assert not reqs[0].py_ced_replay.consumed and reqs[0].py_ced_replay.num_tokens == 4
    assert core._recovery is None  # the failed step's plan is not left for the next forward


@pytest.mark.cpu_only
def test_draft_capture_preserves_original_rows_and_ignores_graph_padding():
    """A compacted decoder pass writes only its live suffix into the full prompt buffer."""
    spec = object.__new__(modeling.DSparkSpecMetadata)
    spec._capture_layer_set = frozenset({20})
    spec._layer_to_idx = {20: 0}
    spec.hidden_size = 2
    spec.captured_hidden_states = torch.full((5, 2), -1.0)
    positions = torch.arange(5, dtype=torch.int32)
    ctx = modeling._LayerContext(
        pos=positions,
        rid=torch.zeros(5, dtype=torch.long),
        cs=positions,
        ce=positions,
        segs=[(0, 5, 0, 5)],
        kvm=None,
        rope={},
        nreq=1,
        spec_metadata=spec,
    )
    plan = NS(
        replays_local_tokens=True,
        rows=torch.tensor([3, 4]),
        replay_seq_lens=torch.tensor([2]),
        swa_floors=[3],
    )
    core = _core()
    metadata = NS(seq_lens=[5], num_contexts=1, decoder_replay_plan=plan)
    core(metadata, spec_metadata=spec)
    assert spec.context_capture_lens == (2,)
    layer = NS(
        layer_idx=20, publish_global=lambda *args: None, attn=lambda h, ctx, out: out.copy_(h)
    )
    residual = torch.arange(20, dtype=torch.float32).view(5, 2, 2)
    kept, _, compact, _ = core._enter_decoder(layer, residual, residual[:, 0], ctx, plan)
    padded = torch.cat((kept, torch.zeros_like(kept)))
    live = NS(rows=2, ctx=compact)
    modeling._Layer._attn_live(layer, torch.zeros(4, 2), padded, live)
    expected = torch.full((5, 2), -1.0)
    expected[3:] = residual[3:].mean(dim=1)
    torch.testing.assert_close(spec.captured_hidden_states, expected)

    metadata.decoder_replay_plan = None
    core(metadata, spec_metadata=spec)
    assert spec.context_capture_lens is None
