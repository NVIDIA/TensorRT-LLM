# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test of the Inkling 2 KV cache manager's short-convolution windows, on the small geometry
(`_inkling2_small_model.py`).

The windows are the recurrent state of the decoder layers' twins in `MambaHybridCacheManagerV2`:
a request holds a slot from when its resources are first prepared until its KV cache is freed,
and the slot is its row in every layer's windows. The manager keeps a slot for every request that
holds a KV cache at once, and one for the CUDA-graph padding request.
"""

import contextlib
import tempfile

import _inkling2_small_model as small
import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.inkling2.inkling_2_small_nvfp4__sm_103__tep4 import (
    cache,
)
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDA_GRAPH_DUMMY_REQUEST_ID
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm.bindings.executor import SamplingConfig
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

_WIDTHS = {
    "k": small.SMALL_TEXT["num_key_value_heads"] * small.SMALL_TEXT["head_dim"],
    "v": small.SMALL_TEXT["num_key_value_heads"] * small.SMALL_TEXT["head_dim"],
    "attn": small.SMALL_TEXT["hidden_size"],
    "mlp": small.SMALL_TEXT["hidden_size"],
}
_LAYERS = small.SMALL_TEXT["num_hidden_layers"]


@contextlib.contextmanager
def _small_manager(**deployment):
    """The small geometry's manager at TP1; `deployment` is `small_manager`'s keywords."""
    with tempfile.TemporaryDirectory() as directory:
        manager = small.small_manager(
            small.small_config(directory), Mapping(world_size=1, tp_size=1, rank=0), **deployment
        )
        try:
            yield manager
        finally:
            manager.shutdown()


@pytest.fixture
def manager():
    """A manager without the overlap scheduler: `MAX_BATCH_SIZE` requests hold a KV cache at once."""
    with _small_manager() as manager:
        yield manager


def _new_contexts(manager, *request_ids):
    """Bring requests in as the executor does: their first context step's resources."""
    requests = []
    for request_id in request_ids:
        request = LlmRequest(
            request_id=request_id,
            max_new_tokens=4,
            input_tokens=[1, 2, 3, 4],
            sampling_config=SamplingConfig(beam_width=1),
            is_streaming=False,
        )
        request.context_chunk_size = 4
        assert manager.prepare_context(request)
        assert manager.resize_context(request, 4)
        requests.append(request)
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = requests
    manager.prepare_resources(batch)
    return requests


def test_every_layer_keeps_windows_of_each_stream_in_every_slot(manager):
    slots = None
    for layer in range(_LAYERS):
        windows = manager.conv_state(layer)
        assert set(windows) == set(_WIDTHS)
        for name, window in windows.items():
            assert window.dtype == torch.bfloat16
            assert window.shape[1:] == (cache.WINDOW, _WIDTHS[name])
            slots = window.shape[0] if slots is None else slots
            assert window.shape[0] == slots
    # One slot per resident request, and one for the CUDA-graph padding request.
    assert manager.max_admissible_sequences == small.MAX_BATCH_SIZE
    assert slots >= small.MAX_BATCH_SIZE + 1


@pytest.mark.parametrize(
    "deployment",
    [dict(disable_overlap_scheduler=False), dict(is_disagg=True)],
    ids=["overlap_scheduler", "disaggregated"],
)
def test_every_request_the_index_pool_admits_holds_a_slot_of_its_own(deployment):
    """Under the overlap scheduler a request that retires keeps its KV cache while the request
    that replaces it starts, so two batches of requests hold windows at once. A disaggregated
    server admits the same number."""
    residents = 2 * small.MAX_BATCH_SIZE
    with _small_manager(**deployment) as manager:
        assert manager.max_admissible_sequences == residents
        assert manager._max_resident_sequences() == residents
        assert manager.conv_state(0)["k"].shape[0] >= residents + 1
        # A step holds `MAX_BATCH_SIZE` requests: the residents come in as two steps.
        first = range(31, 31 + small.MAX_BATCH_SIZE)
        second = range(51, 51 + small.MAX_BATCH_SIZE)
        _new_contexts(manager, *first)
        _new_contexts(manager, *second)
        held = manager.state_slots([*first, *second])
        assert len(set(held)) == residents
        # The requests of the first step keep their slots while the second step's are resident.
        assert manager.state_slots(list(first)) == held[: small.MAX_BATCH_SIZE]
        manager.add_dummy_requests([CUDA_GRAPH_DUMMY_REQUEST_ID], is_gen=True)
        (padding,) = manager.state_slots([CUDA_GRAPH_DUMMY_REQUEST_ID])
        assert padding not in held


def test_the_windows_of_one_slot_layer_and_stream_are_their_own(manager):
    """Writing one slot of one layer's stream leaves every other window as it was."""
    for layer in range(_LAYERS):
        for window in manager.conv_state(layer).values():
            window.zero_()
    manager.conv_state(2)["v"][1].fill_(1.0)
    for layer in range(_LAYERS):
        for name, window in manager.conv_state(layer).items():
            expected = torch.zeros_like(window)
            if (layer, name) == (2, "v"):
                expected[1] = 1.0
            assert torch.equal(window, expected), (layer, name)


def test_live_requests_hold_their_own_slots_until_their_cache_is_freed(manager):
    a, _ = _new_contexts(manager, 11, 12)
    slot_a, slot_b = manager.state_slots([11, 12])
    assert slot_a != slot_b
    manager.free_resources(a)
    with pytest.raises(RuntimeError, match="request 11 holds no short-convolution slot"):
        manager.state_slots([11])
    _new_contexts(manager, 13)
    slot_b_again, slot_c = manager.state_slots([12, 13])
    assert slot_b_again == slot_b and slot_c != slot_b


def test_the_padding_request_holds_a_slot_of_its_own(manager):
    _new_contexts(manager, 21)
    (dummy,) = manager.add_dummy_requests([CUDA_GRAPH_DUMMY_REQUEST_ID], is_gen=True)
    padding, live = manager.state_slots([CUDA_GRAPH_DUMMY_REQUEST_ID, 21])
    assert padding != live
    # A padded step repeats the padding request; its rows share the slot.
    manager.stage_step([21, dummy.py_request_id, dummy.py_request_id], [4, 0, 0], [1, 1, 1])
    assert manager.step_slots[:3].tolist() == [live, padding, padding]
