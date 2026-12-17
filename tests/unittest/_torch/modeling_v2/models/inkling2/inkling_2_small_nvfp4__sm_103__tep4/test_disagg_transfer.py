# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test of a disaggregated handoff of the Inkling 2 KV cache manager's short-convolution
windows, on one node.

A context server and a generation server at TP4 are four managers each, of the small geometry
(`_inkling2_small_model.py`), in one process on one GPU. The Python NIXL transceiver moves
requests between them through a loopback, with one transceiver per rank
(`kv_transfer_harness.py`).

The transceiver builds its page table from a manager's `page_table_spec` and `get_disagg_*`
hooks. The tests read that page table from a real manager, and then compare the windows of each
generation request with the windows the context request held, bit for bit.
"""

import contextlib
import tempfile
import uuid

import _inkling2_small_model as small
import pytest
import torch

__extra_import_path__ = ["~/tests/unittest/disaggregated"]

from kv_transfer_harness import create_instance_transceivers, get_ctx_info_endpoint, run_concurrent

from tensorrt_llm import DisaggregatedParams, SamplingParams
from tensorrt_llm._torch.disaggregation.resource.kv_extractor import build_page_table_from_manager
from tensorrt_llm._torch.disaggregation.resource.page import MambaLayerGroup, MapperKind
from tensorrt_llm._torch.modeling_v2.models.inkling2.inkling_2_small_nvfp4__sm_103__tep4 import (
    cache,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestType
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm.bindings import SamplingConfig
from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

_TP = 4
_LAYERS = small.SMALL_TEXT["num_hidden_layers"]
#: The channels of each stream's windows on one rank of `_TP`: this rank's KV heads, or the hidden
#: width.
_WIDTHS = {
    "k": small.SMALL_TEXT["num_key_value_heads"] * small.SMALL_TEXT["head_dim"] // _TP,
    "v": small.SMALL_TEXT["num_key_value_heads"] * small.SMALL_TEXT["head_dim"] // _TP,
    "attn": small.SMALL_TEXT["hidden_size"],
    "mlp": small.SMALL_TEXT["hidden_size"],
}
_BYTES = torch.bfloat16.itemsize
#: A prompt inside one KV cache block, and one that is longer than the sliding layers' window.
_PROMPT_LENGTHS = [20, 100]


@contextlib.contextmanager
def _servers(count: int = 2):
    """The managers of `count` disaggregated servers, one per rank of `_TP`: a context server
    and a generation server."""
    managers = []
    with tempfile.TemporaryDirectory() as directory:
        config = small.small_config(directory)
        try:
            for _ in range(count):
                managers.append(
                    [
                        small.small_manager(
                            config, Mapping(world_size=_TP, rank=rank, tp_size=_TP), is_disagg=True
                        )
                        for rank in range(_TP)
                    ]
                )
            yield managers
        finally:
            for manager in (m for server in managers for m in server):
                manager.shutdown()


def _requests(ctx_endpoint):
    """A context-only and a generation-only request for each prompt, paired as the router pairs
    them."""
    ctx, gen = [], []
    for index, length in enumerate(_PROMPT_LENGTHS):
        pair_id = uuid.uuid4().int & 0x7FFFFFFFFFFFFFFF
        common = dict(
            max_new_tokens=1,
            input_tokens=list(range(length)),
            sampling_config=SamplingConfig(SamplingParams()._get_sampling_config()),
            is_streaming=False,
        )
        ctx_request = LlmRequest(
            request_id=2 * index,
            llm_request_type=LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY,
            **common,
        )
        ctx_request.py_disaggregated_params = DisaggregatedParams(disagg_request_id=pair_id)
        gen_request = LlmRequest(
            request_id=2 * index + 1,
            llm_request_type=LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY,
            **common,
        )
        gen_request.py_disaggregated_params = DisaggregatedParams(
            ctx_request_id=ctx_request.py_request_id,
            ctx_dp_rank=0,
            ctx_info_endpoint=ctx_endpoint,
            disagg_request_id=pair_id,
        )
        ctx.append(ctx_request)
        gen.append(gen_request)
    return ctx, gen


def _batch(requests) -> ScheduledRequests:
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = list(requests)
    return batch


def _windows(seed: int, rank: int) -> dict:
    """The windows of one request on one rank, per (layer, stream), with values of their own.

    The key and value windows hold this rank's KV heads, so each rank has other values. The
    attention and MoE outputs are all-reduced, so every rank holds the same values.
    """
    windows = {}
    for layer in range(_LAYERS):
        for name, width in _WIDTHS.items():
            sharded = name in ("k", "v")
            generator = torch.Generator().manual_seed(
                1000 * seed + 10 * layer + list(_WIDTHS).index(name) + 100000 * rank * sharded
            )
            windows[layer, name] = torch.randn(cache.WINDOW, width, generator=generator).to(
                torch.bfloat16
            )
    return windows


def test_the_page_table_states_the_windows_as_the_manager_lays_them_out():
    """The transceiver builds this page table when a server starts. The build fails if the
    sections of a view do not sum to its bytes for a layer."""
    with _servers(1) as (managers,):
        manager = managers[1]
        table = build_page_table_from_manager(manager)
        (twins,) = [group for group in table.layer_groups if isinstance(group, MambaLayerGroup)]
        assert len(twins.local_layers) == _LAYERS
        row = _WIDTHS["k"] * _BYTES
        views = {name: [] for name in _WIDTHS}
        for view in twins.pool_views:
            for name in _WIDTHS:
                if str(cache.CONV_ROLES[name]) in view.pool_role:
                    views[name].append(view)
        for name in ("k", "v"):
            # A view of its own: its sections are the 3 rows of this rank's KV heads.
            (view,) = views[name]
            assert view.pool_role == frozenset({str(cache.CONV_ROLES[name])})
            assert view.mapper_kind == MapperKind.SECTIONED
            assert view.section_bytes == [row] * cache.WINDOW
            assert view.bytes_per_layer == cache.WINDOW * row
        for name in ("attn", "mlp"):
            (view,) = views[name]
            assert view.mapper_kind == MapperKind.REPLICATED
            assert view.section_bytes is None and view.bytes_per_head is None
        # The views state every byte of a slot's windows, and no other state.
        stated = {id(view): view for found in views.values() for view in found}
        assert all(id(view) in stated for view in twins.pool_views)
        per_layer = sum(_WIDTHS.values()) * cache.WINDOW * _BYTES
        assert sum(view.bytes_per_layer for view in stated.values()) == per_layer
        assert per_layer * _LAYERS == manager._mamba_state_bytes_per_slot()


@pytest.mark.timeout(300)
def test_a_handoff_moves_every_window_bit_exact():
    """Each rank of the generation server receives the windows its context rank held: its own KV
    heads' keys and values, and the attention and MoE outputs. No other slot changes."""
    with _servers() as (ctx_managers, gen_managers):
        for manager in ctx_managers + gen_managers:
            for layer in range(_LAYERS):
                for window in manager.conv_state(layer).values():
                    window.zero_()
        config = CacheTransceiverConfig(
            backend="NIXL", transceiver_runtime="PYTHON", max_tokens_in_buffer=512
        )
        transceivers = []
        try:
            ctx_transceivers = create_instance_transceivers(_TP, 1, False, ctx_managers, config)
            transceivers += ctx_transceivers
            gen_transceivers = create_instance_transceivers(_TP, 1, False, gen_managers, config)
            transceivers += gen_transceivers
            ctx_requests, gen_requests = _requests(get_ctx_info_endpoint(ctx_transceivers[0]))
            # The cache side of a context step on the context server, and of the handoff's
            # arrival on the generation server, as the executor runs them.
            for manager in ctx_managers:
                for request in ctx_requests:
                    assert manager.prepare_context(request)
                    assert manager.resize_context(request, request.context_chunk_size)
                manager.prepare_resources(_batch(ctx_requests))
            for manager in gen_managers:
                for request in gen_requests:
                    assert manager.prepare_disagg_gen_init(request)
                manager.prepare_resources(_batch(gen_requests))
            for request in ctx_requests + gen_requests:
                request.context_current_position = request.prompt_len
                request.add_new_token(request.prompt_len, 0)
            for manager in ctx_managers:
                manager.update_resources(_batch(ctx_requests))
            for manager in gen_managers:
                manager.update_resources(_batch(gen_requests))

            for rank, manager in enumerate(ctx_managers):
                slots = manager.state_slots([r.py_request_id for r in ctx_requests])
                assert len(set(slots)) == len(slots)
                for index, slot in enumerate(slots):
                    for (layer, name), window in _windows(index, rank).items():
                        manager.conv_state(layer)[name][slot] = window.cuda()
            torch.cuda.synchronize()

            for rank in range(_TP):
                for request in gen_requests:
                    gen_transceivers[rank].request_and_receive_async(request)
            for rank in range(_TP):
                for request in ctx_requests:
                    ctx_transceivers[rank].respond_and_send_async(request)
            run_concurrent(
                ctx_transceivers,
                lambda tc: tc.check_context_transfer_status(None, mark_complete=True),
            )
            run_concurrent(gen_transceivers, lambda tc: tc.check_gen_transfer_status(None))
            torch.cuda.synchronize()

            for rank, manager in enumerate(gen_managers):
                slots = manager.state_slots([r.py_request_id for r in gen_requests])
                assert len(set(slots)) == len(slots)
                for index, slot in enumerate(slots):
                    for (layer, name), expected in _windows(index, rank).items():
                        arrived = manager.conv_state(layer)[name][slot].cpu()
                        # Bits, not values: a window may hold any bf16 pattern.
                        assert torch.equal(arrived.view(torch.int16), expected.view(torch.int16)), (
                            f"rank {rank}, request {index}, layer {layer}, {name}"
                        )
                for layer in range(_LAYERS):
                    for name, window in manager.conv_state(layer).items():
                        others = [s for s in range(window.shape[0]) if s not in slots]
                        assert not window[others].any(), f"rank {rank}, layer {layer}, {name}"
        finally:
            for transceiver in transceivers:
                transceiver.shutdown()
