# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""dep2ctx large prefill breakable graphs (CPU, fakes): the pointer guard raises before the first captured segment
replays when a noted address moved."""

import types

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops import bcg_ptr_guard
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops import prefill_pad_rows as ppr

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep2ctx import (  # noqa: E501
        modeling,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

pytestmark = pytest.mark.cpu_only


class _Segment:
    """A recorded captured segment: replay() logs its name instead of launching kernels."""

    def __init__(self, name, events):
        self.name, self.events = name, events

    def replay(self):
        self.events.append(self.name)


class _Body(torch.nn.Module):
    def __init__(self, events):
        super().__init__()
        self.events = events

    def forward(self, input_ids):
        self.events.append("eager body")
        return "eager"


def _swap_later_index_k(md):
    """Only the second noted layer's view moves; the first noted layer still matches."""
    kv, index_k, scale = md.msa_layer_cache_tensors[4]
    md.msa_layer_cache_tensors[4] = (kv, torch.zeros(4), scale)


@pytest.mark.parametrize(
    "swap",
    [
        lambda md: setattr(md, "msa_out_cache_loc", torch.zeros(16, dtype=torch.int32)),
        _swap_later_index_k,
    ],
    ids=["loc", "later-layer-index-k"],
)
def test_a_moved_buffer_raises_before_the_producer_segment_replays(monkeypatch, swap):
    """Through the real BreakableCUDAGraphRunner.execute, with segment 0 as the A1 producer's KV insert: a moved
    buffer raises before segment 0 replays."""
    from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import BreakableCUDAGraph
    from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph_runner import (
        BreakableCUDAGraphRunner,
        BreakableCUDAGraphRunnerState,
    )

    monkeypatch.setattr(torch.cuda, "Stream", lambda *a, **k: object())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: object())
    monkeypatch.setattr(
        modeling.MiniMaxM3ForCausalLM,
        "forward",
        lambda self, attn_metadata, input_ids=None, **kwargs: self.model(input_ids),
    )
    events = []
    graph = BreakableCUDAGraph()
    graph._segments.extend([_Segment("producer", events), _Segment("tail", events)])
    graph._break_functions.append(lambda: events.append("attention break"))
    cls = modeling.ModelingV2MiniMaxM31FlashNvfp4Sm107Dep2ctx
    model = cls.__new__(cls)
    torch.nn.Module.__init__(model)
    model._pad_rows = ppr.PrefillPadRows(
        8, enabled=True, in_graph=modeling.is_in_breakable_cuda_graph
    )
    model._pad_rows.allocate("cpu")
    model._bcg_reserved_logged = set()
    model._bcg_ptrs = guard = bcg_ptr_guard.StaticPointerGuard("t")
    model.model = _Body(events)
    runner = BreakableCUDAGraphRunner(model.model)
    runner._graphs[8] = graph
    runner._outputs[8] = "replayed"
    caches = {i: (torch.zeros(4), torch.zeros(4), torch.zeros(4)) for i in (3, 4)}
    md = types.SimpleNamespace(
        msa_layer_cache_tensors=caches,
        msa_out_cache_loc=torch.full((16,), -1, dtype=torch.int32),
        num_tokens=5,
        padded_num_tokens=8,
    )
    # What the capture noted: layer 3's producer in segment 0, layer 4's in a later one.
    for layer in (3, 4):
        guard.note(layer, modeling._a1_bcg_ptrs(md, layer))

    def replay():
        return runner.execute(
            8, lambda: model.forward(md, input_ids=torch.zeros(8, dtype=torch.int32))
        )

    assert replay() == "replayed"
    events.clear()
    kept = (md.msa_out_cache_loc, dict(md.msa_layer_cache_tensors))  # keep the old buffers live
    swap(md)
    with pytest.raises(RuntimeError, match="buffers moved since capture"):
        replay()
    assert events == []  # no segment and no break ran
    assert model._pad_rows._rows == 0 and model._pad_rows.writes == 1
    assert runner.state is BreakableCUDAGraphRunnerState.IDLE
    del kept
