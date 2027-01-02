# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import contextlib
import threading
import unittest
from copy import deepcopy
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock, call, patch

import pytest
import torch
from _torch.pyexecutor.engine.runners.decoder.utils import decoder_config, input_preparer
from _torch.pyexecutor.engine_test_utils import (
    DummyModel,
    _create_request,
    _create_request_with_tokens,
    _make_request_stub,
    create_model_engine_and_kvcache,
)
from _torch.pyexecutor.engine_test_utils import kv_cache_manager as managed_kv_cache
from utils.util import skip_pre_blackwell_unittest, skip_ray

from tensorrt_llm._torch.attention.backends.interface import (
    AttentionMetadata,
    AttentionRuntimeFeatures,
)
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.attention.backends.vanilla import VanillaAttention
from tensorrt_llm._torch.host_staging import HostUploader
from tensorrt_llm._torch.models.modeling_multimodal_mixin import MultimodalModelMixin
from tensorrt_llm._torch.models.modeling_multimodal_utils import get_multimodal_embeddings
from tensorrt_llm._torch.models.modeling_utils import DecoderModelForCausalLM
from tensorrt_llm._torch.pyexecutor import (
    device_copy,
    numa_pinned,
    steady_spec_prepare,
    step_inputs,
)
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import DecoderRunner
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import inputs as inputs_module
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs import (
    _NO_EXTRA_INPUTS,
    DecoderInputBuffers,
    DecoderInputPreparer,
    DraftChunkRows,
    HostInputs,
    HostLists,
    _coalesce_device_mrope_spans,
    _get_context_prompt_lookahead_token,
    _zero_fill_row_spans,
)
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.metadata import DecoderMetadata
from tensorrt_llm._torch.pyexecutor.engine.runners.interface import PreparedInputs
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import MambaHybridCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManager, ResourceManagerType
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.speculative.interface import INVALID_PROMPT_LOOKAHEAD_TOKEN, SpecWorkerBase
from tensorrt_llm._torch.speculative.spec_sampler_base import SampleStateTensorsSpec
from tensorrt_llm._torch.utils import (
    get_per_request_prefill_cuda_graph_flag,
    set_per_request_prefill_cuda_graph_flag,
)
from tensorrt_llm.bindings import SamplingConfig
from tensorrt_llm.inputs.multimodal import (
    MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
    MultimodalItemMetadata,
    MultimodalRuntimeData,
    strip_mm_data_for_generation,
)
from tensorrt_llm.llmapi import (
    MTPDecodingConfig,
    NGramDecodingConfig,
    SADecodingConfig,
    SamplingParams,
)
from tensorrt_llm.llmapi.llm_args import KvCacheConfig, PrefillCudaGraphBackend
from tensorrt_llm.mapping import CpType, Mapping

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from typing import Any

    from tensorrt_llm._torch.kernels.spec_step_copies.op import StepInputGather
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.config import DecoderRunnerConfig
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm.llmapi.llm_args import DecodingBaseConfig


# `torch.cuda._sleep` spins for this many GPU clock cycles: long enough to outlast the host
# side of a test, so that the stream it blocks is still pending when the other stream reads.
_SIDE_STREAM_DELAY_CYCLES = 2_000_000_000
_ORDER_NOT_EXERCISED = "the delayed stream finished before the other stream read"


@pytest.mark.cpu_only
@pytest.mark.parametrize("extend_as_context", [False, True])
def test_bulk_verifying_prefix_matches_per_request_packing(extend_as_context: bool) -> None:
    host = HostInputs(
        use_mrope=False,
        mrope_dummy_seq_slot=0,
        extra_inputs=_NO_EXTRA_INPUTS,
        context_prompt_lookahead=None,
    )
    host.lists.input_ids.extend([10, 11])
    host.lists.position_ids.extend([0, 1])
    host.lists.gather_ids.append(1)
    host.lists.sequence_lengths.append(2)
    host.lists.prompt_lengths.append(2)
    host.lists.request_ids.append(99)
    host.lists.num_cached_tokens_per_seq.append(0)
    for previous, slot, length, compressed in ((9, 5, 17, 3), (4, 2, 41, 7), (None, 0, 9, 0)):
        host.lists.extend_requests.append(
            SimpleNamespace(
                py_request_id=100 + slot,
                py_batch_idx=previous,
                py_seq_slot=slot,
                max_beam_num_tokens=length,
                py_num_compressed_tokens=compressed,
                py_prompt_len=length - 2,
                py_needs_onehot_draft_probs=slot == 5,
                is_dummy=previous is None,
                is_cuda_graph_dummy=previous is None,
                is_attention_dp_dummy=False,
                py_draft_tokens=[1, 2, 3],
                py_draft_tokens_effective_len=None,
                py_verify_len=None,
            )
        )
    per_request = deepcopy(host)
    per_request.extra_inputs = _NO_EXTRA_INPUTS
    preparer = object.__new__(DecoderInputPreparer)
    preparer._config = SimpleNamespace(attention_backend="TRTLLM")
    preparer._dspark_trims_submitted_tokens = False
    spec_config = SimpleNamespace(
        is_linear_tree=True,
        spec_dec_mode=SimpleNamespace(extend_ctx=lambda _: extend_as_context),
    )

    def pack(inputs: HostInputs) -> None:
        preparer._pack_extend_requests(
            inputs, frozenset(), object(), 4, spec_config, enable_spec_decode=True
        )

    pack(host)
    with patch.object(DecoderInputPreparer, "_pack_verifying_prefix", return_value=0):
        pack(per_request)

    assert host.lists == per_request.lists
    assert host.previous_batch_token_start == per_request.previous_batch_token_start == 0
    assert host.previous_batch_tokens_per_request == per_request.previous_batch_tokens_per_request
    assert host.lists.previous_batch_indices == [9, 4]
    assert host.lists.padding_gen_slots == [5]
    assert not host.lists.extend_requests[0].py_needs_onehot_draft_probs


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("mark_real_drafts", "draft_prob_lens"),
    [
        (True, [0]),
        (True, []),
        (False, []),
    ],
)
def test_prepare_context_draft_publishes_and_consumes_once(
    mark_real_drafts: bool, draft_prob_lens: list[int]
) -> None:
    class _StubWorker(SpecWorkerBase):
        supports_context_draft = True

        @property
        def max_draft_len(self) -> int:
            return 8

        def _forward_impl(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("not called")

    worker = object.__new__(_StubWorker)

    preparer = object.__new__(DecoderInputPreparer)
    preparer._config = SimpleNamespace(disable_overlap_scheduler=False)
    preparer._context_draft = None
    preparer._mark_real_drafts = mark_real_drafts
    preparer._get_spec_worker = lambda: worker

    req_id = 42
    slot = 3
    width = 8
    metadata = SimpleNamespace(use_rejection_sampling=True, context_draft=None)

    def make_host() -> HostInputs:
        return HostInputs(
            use_mrope=False,
            mrope_dummy_seq_slot=0,
            extra_inputs=_NO_EXTRA_INPUTS,
            context_prompt_lookahead=None,
        )

    # Step 1: final context chunk publishes a ContextDraft.
    ctx_host = make_host()
    ctx_host.lists.request_ids.append(req_id)
    ctx_req = SimpleNamespace(
        is_dummy=False,
        is_last_context_chunk=True,
        py_seq_slot=slot,
        py_request_id=req_id,
    )
    ctx_scheduled = SimpleNamespace(
        num_context_requests=1,
        context_requests=[ctx_req],
        generation_requests=[],
    )
    preparer._prepare_context_draft(ctx_host, ctx_scheduled, metadata, width)
    assert metadata.context_draft is not None
    assert metadata.context_draft.request_id == req_id
    assert metadata.context_draft.slot == slot

    # Simulate the worker storing context KV and emitting a full block.
    metadata.context_draft.stored = True
    metadata.context_draft.width = width

    # Step 2: first generation step on the same slot consumes the pending proposal.
    gen_host = make_host()
    gen_host.lists.request_ids.append(req_id)
    gen_host.lists.previous_batch_indices.append(slot)
    gen_host.lists.draft_prob_lens.extend(draft_prob_lens)
    gen_host.lists.real_draft_rows.append(False)
    gen_host.lists.padding_gen_slots.append(slot)
    gen_req = SimpleNamespace(py_seq_slot=slot)
    gen_scheduled = SimpleNamespace(
        num_context_requests=0,
        context_requests=[],
        generation_requests=[gen_req],
    )
    preparer._prepare_context_draft(gen_host, gen_scheduled, metadata, width)
    assert metadata.context_draft is None
    assert gen_host.lists.real_draft_rows == [False]
    if mark_real_drafts:
        assert gen_host.lists.draft_prob_lens == ([width] if draft_prob_lens else [])
        assert gen_host.lists.padding_gen_slots == [slot]
    else:
        assert gen_host.lists.padding_gen_slots == []

    # Step 3: pending proposal is consumed once and does not apply again.
    next_host = make_host()
    next_host.lists.request_ids.append(req_id)
    next_host.lists.previous_batch_indices.append(slot)
    next_host.lists.draft_prob_lens.append(0)
    next_host.lists.padding_gen_slots.append(slot)
    preparer._prepare_context_draft(next_host, gen_scheduled, metadata, width)
    assert next_host.lists.draft_prob_lens == [0]
    assert next_host.lists.padding_gen_slots == [slot]


def _input_preparer(**config_changes: Any) -> DecoderInputPreparer:
    return input_preparer(decoder_config(is_spec_decode=False, **config_changes), model=None)


@pytest.mark.cpu_only
@pytest.mark.parametrize("enabled", [False, True])
def test_numa_hook_covers_steady_mtp_inputs_and_rng(enabled: bool) -> None:
    config = decoder_config(
        spec_config=MTPDecodingConfig(max_draft_len=1),
        max_batch_size=2,
        max_num_tokens=4,
        steady_decode_prepare=True,
        enable_attention_dp=True,
    )
    hooks = RuntimeHooks(numa_local_pinned_buffers=enabled, pack_spec_rng_uploads=True)
    inputs = input_preparer(
        config,
        model=SimpleNamespace(runtime_hooks=hooks),
        buffers=Mock(gather_ids_cuda=torch.empty(4, dtype=torch.int32)),
    )
    with (
        patch.object(steady_spec_prepare, "prefer_pinned", return_value=True),
        patch.object(steady_spec_prepare.SteadyMtpPrepare, "_warm_stage_kernel"),
        patch.object(torch, "zeros") as native,
        patch.object(numa_pinned, "numa_pinned_zeros") as numa,
    ):
        inputs.attach_cuda_graph_runners(Mock(enabled=True), None)

    assert inputs._steady_mtp is not None
    selected, unused = (numa, native) if enabled else (native, numa)
    unused.assert_not_called()
    options = {"enabled": True} if enabled else {}
    slab = call(inputs._steady_mtp.slab_capacity, dtype=torch.int32, pin_memory=True, **options)
    rng = call(2 * config.max_batch_size, dtype=torch.int64, pin_memory=True, **options)
    depth = steady_spec_prepare._RING
    assert selected.call_args_list == [slab] * depth + [rng] * depth


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("enabled", "fused"), [(None, False), (False, True), (True, False), (True, True)]
)
def test_input_preparer_configured_confidence_flags(enabled: bool | None, fused: bool) -> None:
    spec_config = (
        None
        if enabled is None
        else SimpleNamespace(
            enable_confidence_scheduling=enabled, enable_fused_confidence_scheduler=fused
        )
    )
    config = SimpleNamespace(is_spec_decode=False, spec_config=spec_config)
    inputs = DecoderInputPreparer(
        buffers=None,
        config=config,
        mapping=Mapping(),
        dist=None,
        model=None,
        get_runtime_tokens_per_gen_step=None,
        iter_states={},
        lora=None,
        use_beam_search=False,
        steady_gen_cache_supported=True,
    )

    assert inputs._config is config
    assert inputs._dspark_confidence_enabled is bool(enabled)
    assert inputs._dspark_trims_submitted_tokens is bool(enabled)
    assert inputs._dspark_device_windows is bool(enabled and fused)
    assert inputs.previous_verify_lens == ([] if enabled else None)
    assert inputs.has_previous_device_draft is False


@pytest.mark.cpu_only
def test_input_preparer_without_config_keeps_confidence_disabled() -> None:
    inputs = DecoderInputPreparer(
        buffers=None,
        config=None,
        mapping=Mapping(),
        dist=None,
        model=None,
        get_runtime_tokens_per_gen_step=None,
        iter_states={},
        lora=None,
        use_beam_search=False,
        steady_gen_cache_supported=True,
    )

    assert inputs._config is None
    assert inputs._dspark_confidence_enabled is False
    assert inputs._dspark_trims_submitted_tokens is False
    assert inputs._dspark_device_windows is False
    assert inputs.previous_verify_lens is None
    assert inputs.has_previous_device_draft is False


@pytest.mark.cpu_only
@pytest.mark.parametrize("beams", [0, 1, 2])
def test_pinned_context_chunks_match_list_packing(beams: int) -> None:
    buffers = SimpleNamespace(
        input_ids_cuda=torch.empty(16, dtype=torch.int32),
        position_ids_cuda=torch.empty(16, dtype=torch.int32),
    )
    preparer = input_preparer(
        decoder_config(max_beam_width=max(1, beams), max_num_tokens=6 + 2 * beams),
        model=SimpleNamespace(position_id_offset=7),
        buffers=buffers,
    )

    def prepare(fast: bool, starts: tuple[int, int]) -> HostInputs:
        buffers.input_ids_cuda.fill_(-1 if fast else -2)
        buffers.position_ids_cuda.fill_(-1 if fast else -2)
        preparer._sm103 = fast
        scheduled = ScheduledRequests()
        for slot, begin in enumerate(starts):
            req = _make_request_stub(slot)
            tokens = torch.arange(6, dtype=torch.int32) + 10 * slot
            req.py_seq_slot = slot
            req.context_current_position = begin
            req.context_chunk_size = 3
            req.py_num_compressed_tokens = 1
            req.get_tokens_view = Mock(return_value=tokens.numpy())
            req.get_num_tokens = Mock(return_value=6)
            req.get_tokens_range = Mock(return_value=tokens[begin : begin + 3].tolist())
            req.is_last_context_chunk = False
            req.get_token = Mock(return_value=int(tokens[begin + 3]))
            scheduled.context_requests_chunking.append(req)
        if beams:
            for dummy in (False, True):
                req = _make_request_stub(2 + int(dummy))
                req.py_seq_slot = req.py_request_id
                req.py_beam_width = beams
                req.get_beam_width_by_iter = Mock(return_value=beams)
                req.is_dummy = req.is_cuda_graph_dummy = dummy
                req.get_last_tokens = Mock(side_effect=lambda beam: 30 + beam)
                req.py_num_compressed_tokens = 0
                scheduled.generation_requests.append(req)
        host = HostInputs(False, 0, _NO_EXTRA_INPUTS, [])
        with patch("torch.cuda.is_current_stream_capturing", return_value=False):
            preparer._pack_context_requests(host, scheduled)
        for request in scheduled.context_requests:
            assert request.get_tokens_view.called == fast
            assert request.get_tokens_range.called != fast
            assert request.py_ctx_computed_tokens == 3
            assert (
                request.py_ctx_first_begin
                == request.cached_tokens
                == request.context_current_position
            )
            assert request.py_ctx_num_chunks == 1
            assert request.py_batch_idx == request.py_seq_slot
        preparer._classify_generation_requests(host, scheduled, frozenset(), None, False)
        preparer._pack_generation_requests(host, frozenset(), None)
        preparer._copy_token_ids_to_device(
            host,
            scheduled,
            None,
            None,
            None,
            0,
            attn_metadata=Mock(),
            enable_spec_decode=False,
        )
        preparer._copy_position_ids_to_device(host)
        return host

    # Change both chunks on every rotation. Check the views before the slot is reused.
    slots = []
    for starts in ((2, 1), (1, 0), (0, 2)):
        plain = prepare(False, starts)
        ids = buffers.input_ids_cuda[: plain.total_num_tokens].clone()
        packed = prepare(True, starts)
        assert packed.ctx_slot is not None
        slots.append(packed.ctx_slot)
        assert packed.num_ctx_tokens == 6
        assert packed.total_num_tokens == plain.total_num_tokens == 6 + 2 * beams
        assert packed.num_tokens == plain.num_tokens == 6 + beams
        assert packed.lists.gather_ids == plain.lists.gather_ids == [2, 5, *range(6, 6 + 2 * beams)]
        assert packed.lists.unwritten_input_id_rows == plain.lists.unwritten_input_id_rows
        assert packed.lists.num_cached_tokens_per_seq == plain.lists.num_cached_tokens_per_seq
        assert (
            packed.context_prompt_lookahead
            == plain.context_prompt_lookahead
            == [starts[0] + 3, starts[1] + 13]
        )
        assert torch.equal(ids, buffers.input_ids_cuda[: packed.total_num_tokens])
        assert torch.equal(packed.host_position_ids, plain.host_position_ids)
        assert torch.equal(
            buffers.position_ids_cuda[: packed.total_num_tokens], plain.host_position_ids
        )
        assert packed.host_position_ids[:6].tolist() == [
            start + 7 + i for start in starts for i in range(3)
        ]
    assert slots[0] is slots[2] and slots[0] is not slots[1]


@pytest.mark.cpu_only
@pytest.mark.parametrize("enabled", [False, True])
def test_pinned_context_uses_numa_hook(enabled: bool) -> None:
    model = SimpleNamespace(runtime_hooks=RuntimeHooks(numa_local_pinned_buffers=enabled))
    with patch.object(
        numa_pinned, "numa_pinned_empty", return_value=torch.empty(2, 4, dtype=torch.int32)
    ) as allocate:
        preparer = input_preparer(decoder_config(max_num_tokens=4), model=model)
        allocate.assert_not_called()
        preparer._acquire_context_slot()
        allocate.assert_called_once_with(2, 4, dtype=torch.int32, device=None, enabled=enabled)


@pytest.mark.cpu_only
@pytest.mark.parametrize("failed_index", [0, 1])
def test_pinned_context_retries_slot_allocation(failed_index: int) -> None:
    preparer = input_preparer(
        decoder_config(max_num_tokens=32),
        model=SimpleNamespace(position_id_offset=7),
        buffers=Mock(),
    )
    preparer._sm103 = True
    slots = [preparer._acquire_context_slot() for _ in range(failed_index)]
    errors = [torch.OutOfMemoryError(), RuntimeError("CUDA error: out of memory")]
    with (
        patch("torch.cuda.is_current_stream_capturing", return_value=False),
        patch.object(numa_pinned, "numa_pinned_empty", side_effect=errors) as allocate,
    ):
        for start in range(2):
            output = torch.full((2, 2), -1, dtype=torch.int32)
            assert _upload_context_chunk(preparer, output, start) is None
            assert output.tolist() == [[10 + start, 11 + start], [7 + start, 8 + start]]
        assert allocate.call_count == 2

    # Retry on the same preparer and retain both slots in their original order.
    slots.extend(preparer._acquire_context_slot() for _ in range(2 - failed_index))
    assert None not in slots and slots[0] is not slots[1]
    assert preparer._acquire_context_slot() is slots[0]
    assert preparer._acquire_context_slot() is slots[1]


@pytest.mark.cpu_only
def test_pinned_context_propagates_non_memory_errors() -> None:
    preparer = _input_preparer(max_num_tokens=4)
    with patch.object(numa_pinned, "numa_pinned_empty", side_effect=RuntimeError("invalid device")):
        with pytest.raises(RuntimeError, match="invalid device"):
            preparer._acquire_context_slot()


@pytest.mark.cpu_only
def test_pinned_context_checks_window_and_capacity() -> None:
    from tensorrt_llm._torch.pyexecutor.ced_replay import EncoderReplay

    preparer = _input_preparer(max_num_tokens=4)
    preparer._sm103 = True
    req = _create_request_with_tokens([11, 12, 13, 14], 1)
    req.py_seq_slot = 0
    req.context_current_position = 2
    req.context_chunk_size = 2
    req.py_ced_replay = EncoderReplay(1, 123, 2, 0)
    scheduled = ScheduledRequests()
    scheduled.context_requests_last_chunk = [req]

    def pack() -> HostInputs:
        host = HostInputs(False, 0, _NO_EXTRA_INPUTS, None)
        with patch("torch.cuda.is_current_stream_capturing", return_value=False):
            preparer._pack_context_requests(host, scheduled)
        return host

    host = pack()
    assert host.ctx_slot is not None
    assert host.ctx_slot.ids.tolist() == [11, 12, 13, 14]
    assert host.ctx_slot.positions.tolist() == [0, 1, 2, 3]

    extra = _create_request_with_tokens([15], 2)
    extra.py_seq_slot = 1
    scheduled.context_requests_last_chunk = [req, extra]
    with pytest.raises(AssertionError, match="total_num_tokens.*5.*max_num_tokens.*4"):
        pack()

    invalid = _make_request_stub(3)
    invalid.get_tokens_view = Mock(return_value=torch.arange(4).numpy())
    scheduled.context_requests_last_chunk = [invalid]
    for begin in (-1, 4):
        invalid.context_current_position = begin
        with pytest.raises(AssertionError, match="invalid window"):
            pack()


def _upload_context_chunk(
    preparer: DecoderInputPreparer, output: torch.Tensor, start: int
) -> inputs_module._ContextSlot | None:
    preparer._buffers.input_ids_cuda, preparer._buffers.position_ids_cuda = output.unbind()
    req = _create_request_with_tokens(list(range(10, 15)), start + 1)
    req.py_seq_slot = start
    req.context_current_position = start
    req.context_chunk_size = 2
    scheduled = ScheduledRequests()
    scheduled.context_requests_chunking = [req]
    host = HostInputs(False, 0, _NO_EXTRA_INPUTS, None)
    preparer._pack_context_requests(host, scheduled)
    preparer._copy_token_ids_to_device(
        host, scheduled, None, None, None, 0, attn_metadata=Mock(), enable_spec_decode=False
    )
    preparer._copy_position_ids_to_device(host)
    return host.ctx_slot


@contextlib.contextmanager
def _hold_context_upload(stream: torch.cuda.Stream) -> Iterator[Callable[[], None]]:
    """Hold the stream on a host flag. The watchdog only releases a stuck test."""
    from cuda.bindings import driver

    flag = torch.zeros(1, dtype=torch.int32, pin_memory=True).numpy()

    def release() -> None:
        flag[0] = 1

    def release_pending() -> None:
        assert flag[0] == 0, "Upload watchdog expired before slot reuse"
        release()

    watchdog = threading.Timer(30, release)
    (error,) = driver.cuStreamWaitValue32(
        driver.CUstream(stream.cuda_stream),
        driver.CUdeviceptr(flag.ctypes.data),
        1,
        driver.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ,
    )
    if error == driver.CUresult.CUDA_ERROR_NOT_SUPPORTED:
        pytest.skip("This device cannot hold a stream on a host flag")
    assert error == driver.CUresult.CUDA_SUCCESS, error
    watchdog.start()
    try:
        yield release_pending
    finally:
        release()
        watchdog.cancel()
        watchdog.join()
        stream.synchronize()


def test_pinned_context_waits_for_async_upload_before_reuse() -> None:
    """Release the first upload only when the third prepare waits on its event."""
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        output = torch.empty((3, 2, 2), dtype=torch.int32, device="cuda")
        preparer = input_preparer(decoder_config(max_num_tokens=2), model=None, buffers=Mock())
        preparer._sm103 = True
        # Allocate both pinned slots before blocking the stream.
        for _ in range(2):
            preparer._acquire_context_slot()
        with _hold_context_upload(stream) as release:
            first = _upload_context_chunk(preparer, output[0], 0)
            second = _upload_context_chunk(preparer, output[1], 1)
            assert first is not None and second is not None and second is not first
            uploaded = first.uploaded
            assert uploaded is not None
            synchronize = uploaded.synchronize

            def release_and_wait() -> None:
                assert not uploaded.query()
                release()
                synchronize()

            with patch.object(uploaded, "synchronize", side_effect=release_and_wait) as wait:
                third = _upload_context_chunk(preparer, output[2], 2)
                wait.assert_called_once_with()
                assert third is first

    expected = torch.tensor([[0, 1], [1, 2], [2, 3]], dtype=torch.int32)
    assert torch.equal(output.cpu(), torch.stack((expected + 10, expected), dim=1))


@pytest.mark.parametrize("mode", ["replay", "positions_only", "both"])
def test_pinned_context_deferred_copies_snapshot_slots(mode: str) -> None:
    """Exercise the snapshot contract even if the runner only opens packs for decode.

    Keep the pack open across slot reuse so a borrowed source would change.
    """
    device = torch.device("cuda", torch.cuda.current_device())
    preparer = input_preparer(decoder_config(max_num_tokens=2), model=None, buffers=Mock())
    preparer._sm103 = True
    positions = torch.tensor([[0, 1], [1, 2], [2, 3]], dtype=torch.int32, device=device)
    expected = torch.stack((positions + 10, positions), dim=1)
    actual = torch.full_like(expected, -1)

    pack = copier = None
    if mode == "replay":
        pack = step_inputs.StepInputPack(device)
    else:
        sites = {inputs_module.CopySite.INPUT_POSITION_IDS}
        if mode == "both":
            sites.add(inputs_module.CopySite.INPUT_IDS)
        copier = device_copy.DeviceCopier(device_copy.CopyPlan(merge=frozenset(sites)), device)

    with step_inputs.active(pack), device_copy.active(copier):
        step_inputs.begin()
        device_copy.begin()
        for i in range(3):
            assert _upload_context_chunk(preparer, actual[i], i) is not None
        # Replay defers positions only. CopyPlan can also defer token IDs.
        if mode != "both":
            assert torch.equal(actual[:, 0], expected[:, 0])
        pending = actual if mode == "both" else actual[:, 1:]
        if mode == "positions_only":
            # Each eager ID copy flushes positions from the preceding batch.
            assert torch.equal(actual[:-1, 1], expected[:-1, 1])
            pending = pending[-1:]
        if copier is not None and copier.check:
            # Check mode poisons pending destinations until the copy lands.
            assert all(copier.writes_pending(row) for batch in pending for row in batch)
        else:
            assert (pending == -1).all().item()
        step_inputs.flush()
        device_copy.flush()
    assert torch.equal(actual, expected)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "field",
    [
        "py_multimodal_data",
        "py_multimodal_params",
        "py_mm_encoder_state",
        "py_mm_encoder_event",
        "multimodal_positions",
        "multimodal_hashes",
        "py_prompt_embeds",
    ],
)
def test_pinned_context_excludes_context_payload(field: str) -> None:
    preparer = _input_preparer()
    preparer._sm103 = True
    scheduled = ScheduledRequests()
    req = _make_request_stub(1)
    req.get_tokens_view = Mock()
    scheduled.context_requests_last_chunk = [req]
    host = HostInputs(False, 0, _NO_EXTRA_INPUTS, None)
    with patch("torch.cuda.is_current_stream_capturing", return_value=False):
        assert preparer._can_fast_pack_context(host, scheduled)
        setattr(req, field, object())
        assert not preparer._can_fast_pack_context(host, scheduled)


@pytest.mark.cpu_only
def test_pinned_context_excludes_special_inputs() -> None:
    preparer = _input_preparer()
    scheduled = ScheduledRequests()
    req = _make_request_stub(1)
    scheduled.context_requests_last_chunk = [req]
    host = HostInputs(False, 0, _NO_EXTRA_INPUTS, None)

    def eligible() -> bool:
        return preparer._can_fast_pack_context(host, scheduled)

    with patch("torch.cuda.is_current_stream_capturing", return_value=False):
        preparer._sm103 = True
        assert not eligible()
        req.get_tokens_view = Mock()
        assert eligible()
        with patch("torch.cuda.is_current_stream_capturing", return_value=True):
            assert not eligible()
        with patch.object(preparer, "_config", decoder_config(is_multimodal=True)):
            assert not eligible()
            wrapper = SimpleNamespace(model_config=SimpleNamespace(disable_mm_encoder=True))
            with patch.object(preparer, "model", wrapper):
                assert eligible()
                with patch.object(req, "py_multimodal_data", {"image": [1]}, create=True):
                    assert not eligible()
        with patch.object(preparer.mapping, "has_cp_helix", return_value=True):
            assert not eligible()
        with patch.object(host, "use_mrope", True):
            assert not eligible()
        with patch.object(scheduled, "is_attention_dp_phase_idle", True):
            assert not eligible()
        with patch.object(preparer, "_sm103", False):
            assert not eligible()
        with patch.object(preparer, "_config", decoder_config(is_spec_decode=True)):
            assert eligible()
            scheduled.generation_requests = [_make_request_stub(2)]
            assert not eligible()
        assert eligible()
        gen = scheduled.generation_requests[0]
        gen.py_multimodal_data = {"image": [1]}
        assert not eligible()
        gen.py_multimodal_data = None
        assert eligible()
        gen.py_draft_tokens = [1]
        assert not eligible()


@pytest.mark.cpu_only
@pytest.mark.parametrize("chunked_prefill", [False, True])
def test_pack_context_requests_orders_by_locality_domain(chunked_prefill: bool) -> None:
    inputs = DecoderInputPreparer(
        buffers=None,
        config=None,
        mapping=Mapping(),
        dist=None,
        model=None,
        get_runtime_tokens_per_gen_step=None,
        iter_states={},
        lora=None,
        use_beam_search=False,
        steady_gen_cache_supported=True,
        attention_runtime_features=AttentionRuntimeFeatures(chunked_prefill=chunked_prefill),
    )
    requests = [SimpleNamespace(py_locality_domain_id=1), SimpleNamespace(py_locality_domain_id=0)]
    scheduled = Mock(num_context_requests=0, context_requests=[] if chunked_prefill else requests)
    scheduled.reset_context_requests.side_effect = lambda _: setattr(
        scheduled, "context_requests", []
    )
    host = SimpleNamespace(
        lists=HostLists(),
        extra_inputs=None,
        context_prompt_lookahead=None,
        locality_domain_reorder=True,
    )

    inputs._pack_context_requests(host, scheduled)

    if chunked_prefill:
        scheduled.reset_context_requests.assert_not_called()
    else:
        scheduled.reset_context_requests.assert_called_once_with([requests[1], requests[0]])


@contextlib.contextmanager
def input_preparer_and_kv_cache(
    config: DecoderRunnerConfig | None = None,
    *,
    spec_config: DecodingBaseConfig | None = None,
    model: DummyModel | None = None,
    max_tokens: int = 258,
    max_batch_size: int = 13,
) -> Iterator[tuple[DecoderInputPreparer, KVCacheManagerV2]]:
    config = config or decoder_config(spec_config=spec_config)
    model = (
        model
        if model is not None
        else DummyModel(config.dtype, rope_scaling={"type": "mrope"} if config.use_mrope else None)
    )
    inputs = input_preparer(
        config,
        model=model,
        buffers=DecoderInputBuffers.for_config(config, config.max_beam_width > 1),
    )
    with managed_kv_cache(
        model=model, max_tokens=max_tokens, max_batch_size=max_batch_size
    ) as manager:
        yield inputs, manager


@pytest.mark.cpu_only
class TestCachedKvTokenLogging(unittest.TestCase):
    def setUp(self) -> None:
        self.inputs = _input_preparer()
        self.real = SimpleNamespace(is_cuda_graph_dummy=False)
        self.padding = SimpleNamespace(is_cuda_graph_dummy=True)

    def check_counts(
        self,
        counts: list[int],
        groups: tuple[tuple[list[SimpleNamespace], int], ...],
        expected: list[int],
        padding: int,
    ) -> None:
        self.inputs.iter_states["cached_kv_tokens"] = sum(counts)
        self.inputs.record_cached_kv_tokens_per_req(counts, groups)
        self.assertEqual(
            self.inputs.iter_states,
            {
                "cached_kv_tokens": sum(counts),
                "cached_kv_tokens_per_req": expected,
                "cached_kv_tokens_cuda_graph_padding": padding,
            },
        )
        counts[:] = [999]
        self.assertEqual(self.inputs.iter_states["cached_kv_tokens_per_req"], expected)

    def test_mtp_padding_before_generation(self) -> None:
        # Input packing is context, extend (including padding), gen.
        self.check_counts(
            [10, 100, 7, 200],
            (([self.real], 1), ([self.real, self.padding], 1), ([self.real], 1)),
            [10, 100, 200],
            7,
        )

    def test_beams_preserved_after_context_and_padding(self) -> None:
        self.check_counts(
            [10, 100, 101, 7, 7, 200, 201],
            (([self.real], 1), ([self.real, self.padding, self.real], 2)),
            [10, 100, 101, 200, 201],
            14,
        )

    def test_attention_dp_dummy_is_not_graph_padding(self) -> None:
        adp_dummy = SimpleNamespace(
            is_dummy=True, is_attention_dp_dummy=True, is_cuda_graph_dummy=False
        )
        self.check_counts([10, 1, 7], (([self.real, adp_dummy, self.padding], 1),), [10, 1], 7)

    def test_padding_only(self) -> None:
        self.check_counts([7, 7], (([self.padding, self.padding], 1),), [], 14)

    def test_group_row_count_must_match_counts(self) -> None:
        for counts, groups in (
            ([100, 200], (([self.real], 1),)),
            ([100, 101, 200], (([self.real, self.real], 2),)),
        ):
            with self.subTest(counts=counts, groups=groups):
                with self.assertRaises(AssertionError):
                    self.inputs.record_cached_kv_tokens_per_req(counts, groups)

    def test_steady_batch_clears_previous_padding(self) -> None:
        self.inputs.iter_states["cached_kv_tokens_cuda_graph_padding"] = 7
        self.check_counts([100, 200], (), [100, 200], 0)

    def test_empty_batch_clears_previous_values(self) -> None:
        self.inputs.iter_states["cached_kv_tokens_per_req"] = [100]
        self.inputs.iter_states["cached_kv_tokens_cuda_graph_padding"] = 7
        self.check_counts([], (([], 1),), [], 0)


@pytest.mark.cpu_only
@pytest.mark.parametrize("stages_inputs", [False, True])
@pytest.mark.parametrize(
    "multimodal_params, delta_read_slots, decoder_model, requires_staging",
    [
        pytest.param([], [], False, False, id="text"),
        pytest.param([object()], [], False, True, id="multimodal-params"),
        pytest.param([], [1], False, True, id="cached-mrope-delta"),
        pytest.param([], [1], True, False, id="cached-mrope-delta-decoder-model"),
    ],
)
@pytest.mark.parametrize("draft_rows", [False, True])
def test_breakable_prefill_replays_multimodal_or_mrope_delta_batches_only_with_staged_inputs(
    stages_inputs: bool,
    multimodal_params: list[object],
    delta_read_slots: list[int],
    decoder_model: bool,
    requires_staging: bool,
    draft_rows: bool,
) -> None:
    """Multimodal parameters require fresh inputs on replay, and so do cached mRoPE deltas
    when a wrapper builds them outside the text body it replays. A batch whose only
    prompt-embedding row is a draft row replays: the drafter runs outside the graph."""
    body = object.__new__(DecoderModelForCausalLM)
    preparer = object.__new__(DecoderInputPreparer)
    preparer._config = SimpleNamespace(
        enable_attention_dp=False,
        prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE,
        prefill_cuda_graph_num_tokens=[8],
        use_mrope=True,
    )
    preparer.model = body if decoder_model else SimpleNamespace(llm=body)
    preparer.mapping = None
    preparer.dist = None
    preparer._buffers = SimpleNamespace(
        input_ids_cuda=torch.ones(16, dtype=torch.int),
        mrope_position_ids_cuda=torch.ones(3, 1, 16, dtype=torch.int),
    )
    preparer.breakable_cuda_graph_runner = SimpleNamespace(
        is_capturing=False,
        is_warming_up=False,
        is_capturing_break_graphs=False,
        captured_num_tokens=[8],
        has_graph=lambda num_tokens: num_tokens == 8,
        stages_inputs=stages_inputs,
    )
    host = SimpleNamespace(
        total_num_tokens=5,
        num_ctx_requests=1,
        remote_tail_modes=set(),
        lists=HostLists(
            multimodal_params_list=multimodal_params,
            mrope_delta_read_seq_slots=delta_read_slots,
            prompt_embeds_draft_chunks=(
                [DraftChunkRows(None, (0, (object(), 0)))] if draft_rows else []
            ),
        ),
    )
    attn_metadata = SimpleNamespace(padded_num_tokens=None)
    incoming_flag = get_per_request_prefill_cuda_graph_flag()
    try:
        preparer._pad_inputs(
            host,
            SimpleNamespace(attention_dp_phase=None, context_requests=[]),
            attn_metadata,
            None,
            False,
            is_dummy=False,
        )
        replays = stages_inputs or not requires_staging
        assert host.virtual_num_tokens == (8 if replays else 5)
        assert attn_metadata.padded_num_tokens == (8 if replays else None)
        assert get_per_request_prefill_cuda_graph_flag() is replays
    finally:
        set_per_request_prefill_cuda_graph_flag(incoming_flag)


# Context chunks of one batch: (prompt length, embedded positions, chunk begin,
# chunk length). The case names say what the draft input reads.
_DRAFT_CHUNKS = {
    "whole_prompt": (6, [1, 2, 4], 0, 6),
    "row_at_chunk_start_and_embedded_tail": (8, [2, 3, 5], 2, 3),
    "token_tail": (8, [2, 3], 2, 3),
    "tail_only": (8, [5], 2, 3),
    "no_rows": (4, [], 0, 4),
    "last_chunk": (6, [4, 5], 3, 3),
}


@pytest.mark.parametrize("tp_size", [1, 2])
@pytest.mark.parametrize("drafts", [False, True], ids=["target_only", "drafts"])
@pytest.mark.parametrize(
    "cases",
    [[name] for name in _DRAFT_CHUNKS] + [list(_DRAFT_CHUNKS)],
    ids=[*_DRAFT_CHUNKS, "mixed_batch"],
)
def test_prompt_embeds_rows_of_target_and_draft_inputs(
    monkeypatch: pytest.MonkeyPatch, cases: list[str], drafts: bool, tp_size: int
) -> None:
    """Check row placement against a brute-force placement.

    Every target input row takes the row of its own position. Every step-0
    draft input row takes the row of the next position. Rows past the chunk
    come from the stored rows. With TP, rank 0 sends every row. The peers hold
    the requests without rows (as broadcast) and select theirs from what they
    receive. Each pass replaces the drafter's rows, so a pass without any
    clears what an earlier pass left."""
    from tensorrt_llm.inputs.prompt_embeds import build_prompt_embeds

    if not torch.cuda.is_available():
        pytest.skip("rows ship to the GPU")
    hidden = 4
    # One host per TP rank: rank 0 packs the requests' rows, the peers their
    # broadcast copies without them.
    hosts = [
        SimpleNamespace(lists=HostLists(), prompt_embeds_num_rows=0, pack_draft_rows=drafts)
        for _ in range(tp_size)
    ]
    expected_target, expected_draft, context_start = [], [], 0
    for name in cases:
        prompt_len, positions, begin, num_tokens = _DRAFT_CHUNKS[name]
        if positions:
            rows = torch.arange(1, len(positions) * hidden + 1, dtype=torch.float32)
            rows = rows.reshape(-1, hidden) + 100 * context_start
            mask = [p in positions for p in range(prompt_len)]
            _, prompt_embeds = build_prompt_embeds([7] * prompt_len, rows, mask)
            for tp_rank, host in enumerate(hosts):
                snapshot = prompt_embeds if tp_rank == 0 else prompt_embeds.for_peer_ranks()
                assert (snapshot.embeds is None) == (tp_rank > 0)
                DecoderInputPreparer._pack_context_prompt_embeds(
                    host,
                    SimpleNamespace(py_prompt_embeds=snapshot),
                    begin,
                    num_tokens,
                    context_start,
                )
        else:
            rows = torch.empty(0, hidden)
        row_of = {p: rows[i] for i, p in enumerate(positions)}
        zero = torch.zeros(hidden)
        for p in range(begin, begin + num_tokens):
            expected_target.append(row_of.get(p, zero))
            expected_draft.append(row_of.get(p + 1, zero) if drafts else zero)
        context_start += num_tokens

    # A pass with any row on either input ships rows, the tail-only chunk included.
    has_rows = any(bool(row.any()) for row in expected_target + expected_draft)
    assert [host.lists.has_prompt_embeds_rows() for host in hosts] == [has_rows] * tp_size
    sent = []
    sizes_of = {}

    def allgather(rows: torch.Tensor, mapping: SimpleNamespace, dim: int, sizes: list[int]):
        # Rank 0 runs first and sends everything; the peers send nothing. Every
        # rank enters once with rank 0's sizes.
        assert dim == 0 and mapping.tp_rank not in sizes_of
        sizes_of[mapping.tp_rank] = sizes
        assert sizes == sizes_of[0] and sizes[1:] == [0] * (tp_size - 1)
        assert rows.shape[0] == sizes[mapping.tp_rank]
        if mapping.tp_rank == 0:
            sent.append(rows.clone())
        return sent[0]

    monkeypatch.setattr(inputs_module, "allgather", allgather)
    for tp_rank, host in enumerate(hosts):
        preparer = object.__new__(DecoderInputPreparer)
        preparer._config = SimpleNamespace(dtype=torch.float32)
        preparer.mapping = SimpleNamespace(
            tp_size=tp_size, tp_rank=tp_rank, is_first_pp_rank=lambda: True
        )
        preparer._drafter_takes_prompt_embeds = drafts
        inputs = {}
        spec_metadata = SimpleNamespace(prompt_embeds_draft_rows="stale") if drafts else None
        preparer._attach_prompt_embeds(host, inputs, spec_metadata)
        target, draft = torch.zeros(context_start, hidden), torch.zeros(context_start, hidden)
        pairs = (
            inputs.get("prompt_embeds_overlay"),
            spec_metadata.prompt_embeds_draft_rows if drafts else None,
        )
        for out, pair in zip((target, draft), pairs):
            if pair is not None:
                out.index_copy_(0, pair[0].cpu(), pair[1].cpu())
        assert torch.equal(target, torch.stack(expected_target)), tp_rank
        assert torch.equal(draft, torch.stack(expected_draft)), tp_rank
    assert sorted(sizes_of) == (list(range(tp_size)) if has_rows and tp_size > 1 else [])


@pytest.mark.cpu_only
def test_context_prompt_lookahead_stops_at_prompt_boundary() -> None:
    """An internal chunk hands back the next prompt token; the last one does not.

    The boundary is read off the request's live chunking state rather than a
    Python-side prompt length, which a preemption leaves stale.
    """
    request = _create_request_with_tokens([10, 11, 12, 13, 14], 1)

    request.context_chunk_size = 2
    assert _get_context_prompt_lookahead_token(request, 2) == 12

    # A reused prefix advances the live cursor while py_prompt_len remains the
    # original prompt length. Internal chunk [2, 4) still looks up token 4.
    request.context_current_position = 2
    request.context_chunk_size = 2
    assert _get_context_prompt_lookahead_token(request, 4) == 14

    # Final chunk [2, 5): nothing follows in the prompt, so the drafter falls
    # back to the token the target just sampled.
    request.context_chunk_size = 3
    assert _get_context_prompt_lookahead_token(request, 5) == INVALID_PROMPT_LOOKAHEAD_TOKEN


@pytest.mark.cpu_only
def test_zero_fill_row_spans_merges_unsorted_and_adjacent_spans() -> None:
    buffer = torch.arange(1, 13, dtype=torch.int32)
    _zero_fill_row_spans(buffer, [(9, 11), (2, 4), (4, 5), (7, 8)])
    assert buffer.tolist() == [1, 2, 0, 0, 0, 6, 7, 0, 9, 0, 0, 12]


@pytest.mark.cpu_only
def test_zero_fill_row_spans_without_spans_is_noop() -> None:
    buffer = torch.arange(4, dtype=torch.int32)
    _zero_fill_row_spans(buffer, [])
    assert buffer.tolist() == [0, 1, 2, 3]


@pytest.mark.cpu_only
def test_spec_decode_zero_draft_without_previous_tensors_clears_stale_offsets() -> None:
    """Retiring previous_batch clears next_draft_tokens_device while enable_spec_decode stays True.
    When dynamic draft scheduling drops runtime_draft_len to 0, surviving generation rows move to
    generation_requests (extend_requests empty) and must zero stale speculative offsets."""
    config = decoder_config(spec_config=MTPDecodingConfig(num_nextn_predict_layers=2))
    buffers = SimpleNamespace(
        input_ids_cuda=torch.zeros(16, dtype=torch.int32),
        draft_tokens_cuda=torch.zeros(16, dtype=torch.int32),
        position_ids_cuda=torch.zeros(16, dtype=torch.int32),
        gather_ids_cuda=torch.zeros(16, dtype=torch.int32),
        previous_pos_id_offsets_cuda=torch.full((16,), 2, dtype=torch.int32),
        previous_kv_lens_offsets_cuda=torch.full((8,), -1, dtype=torch.int32),
    )
    model = SimpleNamespace(
        model_config=SimpleNamespace(pretrained_config=SimpleNamespace(rope_scaling=None)),
        extra_attrs={},
    )
    preparer = input_preparer(config, model=model, buffers=buffers)

    ctx_req = _create_request_with_tokens([5, 6, 7, 8], 2)
    ctx_req.py_seq_slot = 1
    gen_req = _create_request_with_tokens([1, 2, 3, 4], 1)
    gen_req.move_to_next_context_chunk()
    gen_req.add_new_token(11, 0)
    gen_req.py_draft_tokens = []
    gen_req.py_seq_slot = 0
    gen_req.py_batch_idx = None

    scheduled = ScheduledRequests()
    scheduled.append_context_request(ctx_req)
    scheduled.append_generation_request(gen_req)

    host = HostInputs(
        use_mrope=False,
        mrope_dummy_seq_slot=0,
        extra_inputs=_NO_EXTRA_INPUTS,
        context_prompt_lookahead=None,
    )
    attn_metadata = SimpleNamespace(
        kv_cache_manager=object(),
        num_seqs=2,
        num_contexts=1,
        num_generations=1,
        num_ctx_tokens=4,
        num_chunked_ctx_requests=0,
        kv_lens_cuda=torch.tensor([4, 5], dtype=torch.int32),
        on_update_kv_lens=Mock(),
    )

    preparer._pack_context_requests(host, scheduled)
    preparer._classify_generation_requests(
        host, scheduled, frozenset(), next_draft_tokens_device=None, enable_spec_decode=True
    )
    preparer._pack_generation_requests(host, frozenset(), new_tokens_device=None)
    preparer._copy_token_ids_to_device(
        host,
        scheduled,
        new_tokens_device=None,
        new_tokens_lens_device=None,
        next_draft_tokens_device=None,
        runtime_draft_len=0,
        attn_metadata=attn_metadata,
        enable_spec_decode=True,
    )
    preparer._copy_position_ids_to_device(host)

    assert host.lists.extend_requests == []
    assert host.lists.generation_requests == [gen_req]
    inputs = {
        "input_ids": buffers.input_ids_cuda[: host.total_num_tokens],
        "position_ids": buffers.position_ids_cuda[: host.total_num_tokens].unsqueeze(0),
        "attn_metadata": attn_metadata,
    }
    preparer.preprocess_inputs(inputs, enable_spec_decode=True, runtime_draft_len=0)

    assert buffers.previous_pos_id_offsets_cuda[: host.total_num_tokens].tolist() == [0] * 5
    assert buffers.previous_kv_lens_offsets_cuda[:2].tolist() == [0, 0]
    assert inputs["position_ids"][0, 4].item() == 4
    assert attn_metadata.kv_lens_cuda[1].item() == 5


def test_recurrent_chunk_size_reaches_graph_metadata_on_attention_only_rank() -> None:
    config = decoder_config(attention_backend=VanillaAttention, max_batch_size=1, max_num_tokens=64)
    model = DummyModel(config.dtype)
    model.config.chunk_size = 64
    manager = object.__new__(MambaHybridCacheManagerV2)
    manager.local_num_mamba_layers = 0
    manager.get_batch_cache_indices = Mock(return_value=[[0]])
    mapping = Mapping(world_size=2, tp_size=1, pp_size=2, rank=1)
    buffers = DecoderInputBuffers.for_config(config, False)
    decoder = DecoderMetadata(
        config=config,
        mapping=mapping,
        model=model,
        buffers=buffers,
        attention_runtime_features=AttentionRuntimeFeatures(),
    )

    metadata = decoder.setup_attention(manager)
    graph = metadata.create_cuda_graph_metadata(max_batch_size=1)
    assert graph.is_cuda_graph and graph is not metadata
    request = _create_request_with_tokens([1, 2], 1)
    request.py_seq_slot = 0
    batch = ScheduledRequests()
    batch.generation_requests = [request]
    preparer = input_preparer(config, model=model, mapping=mapping, buffers=buffers)
    preparer.prepare_inputs(
        batch,
        manager,
        graph,
        maybe_graph=True,
        enable_spec_decode=False,
        runtime_draft_len=0,
        is_dummy=False,
    )
    metadata.seq_lens = torch.ones(1, dtype=torch.int)
    metadata._prepare_mamba_metadata()

    assert graph.mamba_metadata.chunk_size == metadata.mamba_metadata.chunk_size == 64
    assert decoder.setup_attention(manager) is metadata


@pytest.mark.cpu_only
def test_metadata_v2_prepare_and_preprocess_overlap_offsets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.attention.backends import interface as interface_module
    from tensorrt_llm._torch.attention.backends.fmha import registry as fmha_registry
    from tensorrt_llm._torch.attention.metadata import core as core_module
    from tensorrt_llm._torch.attention.metadata.base import build_metadata
    from tensorrt_llm._torch.attention.metadata.batch_inputs import MetadataConfig
    from tensorrt_llm._torch.attention.metadata.core import TrtllmCoreMetadata
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import inputs as inputs_module

    orig_empty = torch.empty

    def cpu_empty(*args: object, **kwargs: object) -> torch.Tensor:
        if kwargs.get("device") == "cuda":
            kwargs = {**kwargs, "device": "cpu"}
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(
        interface_module.AttentionMetadata,
        "get_empty",
        staticmethod(
            lambda buffers, tensor_shape, dtype, cache_name, capture_graph=False: torch.zeros(
                tensor_shape, dtype=dtype
            )
        ),
    )
    monkeypatch.setattr(torch, "empty", cpu_empty)
    monkeypatch.setattr(core_module, "prefer_pinned", lambda: False)
    monkeypatch.setattr(inputs_module, "prefer_pinned", lambda: False)
    monkeypatch.setattr(fmha_registry, "step_planning_fmha_lib_classes", lambda: ())

    kv_mgr = SimpleNamespace(
        num_pools=1,
        max_blocks_per_seq=4,
        max_seq_len=64,
        tokens_per_block=16,
        host_kv_cache_block_offsets=torch.zeros((1, 4, 2, 4), dtype=torch.int32),
        copy_batch_block_offsets=lambda *args, **kwargs: None,
    )
    cfg = MetadataConfig(
        max_num_requests=4,
        max_num_tokens=16,
        max_num_sequences=4,
        kv_cache_manager=kv_mgr,
    )
    attn_metadata = build_metadata([TrtllmCoreMetadata], cfg)
    assert isinstance(attn_metadata, TrtllmCoreMetadata)

    preparer = object.__new__(DecoderInputPreparer)
    preparer._backend_step_inputs = lambda *args, **kwargs: None
    preparer._buffers = SimpleNamespace(
        previous_pos_id_offsets_cuda=torch.tensor([-2, -1], dtype=torch.int32),
        previous_kv_lens_offsets_cuda=torch.tensor([-2, -1], dtype=torch.int32),
    )

    host = HostInputs(
        use_mrope=False,
        mrope_dummy_seq_slot=0,
        extra_inputs=_NO_EXTRA_INPUTS,
        context_prompt_lookahead=None,
    )
    host.lists.sequence_lengths.extend([1, 1])
    host.lists.request_ids.extend([10, 20])
    host.lists.prompt_lengths.extend([5, 8])
    host.lists.num_cached_tokens_per_seq.extend([10, 20])
    scheduled = ScheduledRequests()

    for jit_warmup in (True, False):
        preparer._prepare_metadata_v2(
            host,
            scheduled,
            attn_metadata,
            spec_config=None,
            enable_spec_decode=False,
            trtllm_gen_jit_warmup=jit_warmup,
        )
        assert attn_metadata.trtllm_gen_jit_warmup is jit_warmup
        assert attn_metadata.kv_lens_cuda_runtime.tolist() == [11, 21]

    for _ in range(2):
        step_inputs_dict = {
            "input_ids": torch.zeros(2, dtype=torch.int32),
            "position_ids": torch.tensor([[10, 20]], dtype=torch.int32),
        }
        preparer._preprocess_metadata_v2(
            step_inputs_dict, attn_metadata, has_kv_lens_correction=True
        )
        assert step_inputs_dict["position_ids"][0].tolist() == [8, 19]
        assert attn_metadata.kv_lens_cuda_runtime.tolist() == [9, 20]


class DecoderInputPreparerTestCase(unittest.TestCase):
    def test_mrope_adjacent_device_spans_preserve_positions_and_metadata(self) -> None:
        config = decoder_config(max_batch_size=4, max_num_tokens=32, use_mrope=True)
        preparer = input_preparer(
            config,
            model=DummyModel(torch.half, rope_scaling={"type": "mrope"}),
            buffers=DecoderInputBuffers.for_config(config, False),
        )
        first = torch.arange(18, dtype=torch.int32, device="cuda").view(3, 1, 6)[:, :, ::2]
        second = (
            torch.tensor([50, 51, 52, 999], dtype=torch.int32, device="cuda")
            .view(1, 1, 4)
            .expand(3, 1, 4)
        )
        cpu = torch.full((3, 1, 1), 70, dtype=torch.int32, device="cpu")
        tail = torch.full((3, 1, 2), 80, dtype=torch.int64, device="cuda")
        last = torch.full((3, 1, 1), 82, dtype=torch.int32, device="cuda")
        spans = [(0, 3, first), (3, 6, second), (7, 8, cpu), (8, 10, tail), (10, 11, last)]
        original = tuple(spans)
        merged = list(_coalesce_device_mrope_spans(spans))
        self.assertEqual([(s, e) for s, e, _ in merged], [(0, 6), (7, 8), (8, 10), (10, 11)])
        self.assertIs(merged[1][2], cpu)
        self.assertIs(merged[2][2], tail)
        host = HostInputs(
            use_mrope=True,
            mrope_dummy_seq_slot=config.num_seq_slots,
            extra_inputs=preparer._new_extra_inputs(),
            context_prompt_lookahead=None,
        )
        host.lists.position_ids.extend(range(11))
        host.lists.mrope_position_ids.extend(original)
        host.total_num_tokens = 11
        positions = preparer._buffers.mrope_position_ids_cuda
        assert positions is not None
        positions.fill_(123)
        preparer._copy_position_ids_to_device(host)
        expected = (
            torch.arange(11, dtype=torch.int32, device="cuda")
            .view(1, 1, 11)
            .expand(3, 1, 11)
            .clone()
        )
        for start, end, source in original:
            expected[:, :, start:end].copy_(source[:, :, : end - start])
        torch.testing.assert_close(positions[:, :, :11], expected, atol=0, rtol=0)
        self.assertTrue(torch.all(positions[:, :, 11:] == 123).item())
        for actual in (spans, host.lists.mrope_position_ids):
            self.assertEqual(len(actual), len(original))
            for got, saved in zip(actual, original, strict=True):
                self.assertEqual(got[:2], saved[:2])
                self.assertIs(got[2], saved[2])

    def test_prepare_inputs_returns_steady_gen_fast_inputs(self) -> None:
        for backend in PrefillCudaGraphBackend:
            for maybe_graph in (False, True):
                with self.subTest(backend=backend.name, maybe_graph=maybe_graph):
                    inputs = _input_preparer(prefill_cuda_graph_backend=backend)
                    inputs.guided_decoder = Mock()
                    inputs._can_use_steady_gen_fast_prepare = Mock(return_value=True)
                    fast_inputs = PreparedInputs({"prepared": True})
                    inputs._apply_steady_gen_fast_prepare = Mock(return_value=fast_inputs)
                    batch = ScheduledRequests()
                    new_tokens = torch.zeros(1)

                    result = inputs.prepare_inputs(
                        batch,
                        Mock(),
                        Mock(),
                        new_tensors_device=SimpleNamespace(new_tokens=new_tokens),
                        maybe_graph=maybe_graph,
                        enable_spec_decode=False,
                        runtime_draft_len=3,
                        is_dummy=True,
                    )

                    self.assertIsNot(result, fast_inputs)
                    self.assertIs(result.kwargs, fast_inputs.kwargs)
                    self.assertEqual(result.runtime_draft_len, 3)
                    self.assertEqual(fast_inputs.runtime_draft_len, 0)
                    inputs.guided_decoder.add_batch.assert_called_once_with(
                        batch, new_tokens=new_tokens, runtime_draft_len=3, is_cuda_graph=maybe_graph
                    )
                    inputs._can_use_steady_gen_fast_prepare.assert_called_once_with(
                        batch, new_tokens, None, None, True
                    )

    def test_prepare_inputs_single_cp_rank_ignores_cp_type(self) -> None:
        for cp_type in (CpType.ULYSSES, CpType.RING):
            with self.subTest(cp_type=cp_type.name):
                inputs = _input_preparer()
                inputs.mapping = Mapping(world_size=1, cp_size=1, cp_config={"cp_type": cp_type})
                inputs._config = SimpleNamespace(spec_config=None)
                inputs._can_use_steady_gen_fast_prepare = Mock(return_value=True)
                fast_inputs = PreparedInputs({"prepared": True})
                inputs._apply_steady_gen_fast_prepare = Mock(return_value=fast_inputs)

                result = inputs.prepare_inputs(
                    ScheduledRequests(),
                    Mock(),
                    Mock(),
                    new_tensors_device=SimpleNamespace(new_tokens=torch.zeros(1)),
                    enable_spec_decode=False,
                    runtime_draft_len=0,
                    is_dummy=True,
                )

                self.assertIs(result, fast_inputs)

    def test_prepare_inputs_rejects_unsupported_cp_type_with_context_parallelism(self) -> None:
        inputs = _input_preparer()
        inputs.mapping = Mapping(world_size=2, cp_size=2, cp_config={"cp_type": CpType.RING})

        with self.assertRaisesRegex(NotImplementedError, "Unsupported cp_type RING"):
            inputs.prepare_inputs(
                ScheduledRequests(),
                Mock(),
                Mock(),
                enable_spec_decode=False,
                runtime_draft_len=0,
                is_dummy=True,
            )

    def test_prepare_inputs_reports_tree_draft_length(self) -> None:
        inputs = _input_preparer(
            spec_config=SimpleNamespace(is_linear_tree=False, tokens_per_gen_step=8)
        )
        inputs._can_use_steady_gen_fast_prepare = Mock(return_value=True)
        inputs._apply_steady_gen_fast_prepare = Mock(return_value=PreparedInputs({}))

        for enable_spec_decode, expected in ((True, 7), (False, 2)):
            with self.subTest(enable_spec_decode=enable_spec_decode):
                result = inputs.prepare_inputs(
                    ScheduledRequests(),
                    Mock(),
                    Mock(),
                    enable_spec_decode=enable_spec_decode,
                    runtime_draft_len=2,
                    is_dummy=True,
                )
                self.assertEqual(result.runtime_draft_len, expected)

    def test_steady_gen_fast_prepare_skips_dummy_passes(self) -> None:
        inputs = _input_preparer()
        request = _make_request_stub(7)
        inputs._steady_gen_cache = {
            "num_requests": 1,
            "request_ids": [request.py_request_id],
        }
        batch = ScheduledRequests()
        batch.generation_requests = [request]
        new_tokens = torch.zeros(1)

        self.assertTrue(
            inputs._can_use_steady_gen_fast_prepare(batch, new_tokens, None, None, False)
        )
        self.assertFalse(
            inputs._can_use_steady_gen_fast_prepare(batch, new_tokens, None, None, True)
        )

    def test_padding_request_input_id_rows_are_zeroed(self) -> None:
        (preparer, kv_cache_manager) = self.enterContext(input_preparer_and_kv_cache())
        resource_manager = ResourceManager({ResourceManagerType.KV_CACHE_MANAGER: kv_cache_manager})
        attn_metadata = AttentionMetadata(
            max_num_requests=4, max_num_tokens=32, kv_cache_manager=kv_cache_manager
        )
        attn_metadata.is_cuda_graph = False

        generation = _create_request_with_tokens([50, 51, 52, 53, 54], 1)
        generation.py_seq_slot = 0
        generation.py_batch_idx = 0
        padding = _create_request_with_tokens([60, 61, 62], 2)
        padding.is_cuda_graph_dummy = True
        padding.py_seq_slot = 1

        graph_batch = ScheduledRequests()
        graph_batch.generation_requests = [generation, padding]
        new_tokens = torch.zeros((1, 4, 1), dtype=torch.int32, device="cuda")
        new_tokens[0, 0, 0] = 777
        overlap_state = SimpleNamespace(new_tokens=new_tokens)
        inputs = preparer
        inputs._can_use_steady_gen_fast_prepare = Mock(return_value=False)
        # The padding row is written by neither input-id copy, so poison the
        # buffer with an out-of-vocabulary id to catch a stale read.
        preparer._buffers.input_ids_cuda.fill_(1 << 30)

        prepared = inputs.prepare_inputs(
            scheduled_requests=graph_batch,
            kv_cache_manager=kv_cache_manager,
            attn_metadata=attn_metadata,
            new_tensors_device=overlap_state,
            resource_manager=resource_manager,
            enable_spec_decode=False,
            runtime_draft_len=0,
            is_dummy=False,
        )

        self.assertEqual(prepared.kwargs["input_ids"][:2].cpu().tolist(), [777, 0])

    def test_promoted_context_precedes_speculative_overlap_generation(self) -> None:
        spec_config = SADecodingConfig(
            max_draft_len=1,
            draft_len_schedule={1: 1},
        )
        (preparer, kv_cache_manager) = self.enterContext(
            input_preparer_and_kv_cache(spec_config=spec_config)
        )
        resource_manager = ResourceManager({ResourceManagerType.KV_CACHE_MANAGER: kv_cache_manager})
        attn_metadata = AttentionMetadata(
            max_num_requests=4, max_num_tokens=32, kv_cache_manager=kv_cache_manager
        )
        attn_metadata.is_cuda_graph = False
        # A bare Mock auto-vivifies every attribute, so optional metadata
        # fields read by prepare_inputs must be pinned off explicitly.
        spec_metadata = Mock(
            _force_non_greedy_for_capture=False,
            context_prompt_lookahead_tokens=None,
        )

        context = _create_request_with_tokens([11, 22, 33, 44], 1)
        context.context_current_position = 3
        context.context_chunk_size = 1
        context.py_seq_slot = 0
        # A promoted context row must ignore any stale overlap slot.
        context.py_batch_idx = 3

        generation = _create_request_with_tokens([50, 51, 52, 53, 54], 2)
        generation.py_seq_slot = 1
        generation.py_batch_idx = 1
        generation.py_needs_onehot_draft_probs = True

        graph_batch = ScheduledRequests()
        graph_batch.generation_requests = [context, generation]
        new_tokens = torch.zeros((1, 4, 1), dtype=torch.int32, device="cuda")
        new_tokens[0, 0, 0] = 999
        new_tokens[0, 1, 0] = 777
        overlap_state = SampleStateTensorsSpec(
            new_tokens=new_tokens,
            new_tokens_lens=torch.ones(4, dtype=torch.int32, device="cuda"),
            next_draft_tokens=torch.zeros((4, 1), dtype=torch.int32, device="cuda"),
        )

        prepared = preparer.prepare_inputs(
            scheduled_requests=graph_batch,
            kv_cache_manager=kv_cache_manager,
            attn_metadata=attn_metadata,
            spec_metadata=spec_metadata,
            new_tensors_device=overlap_state,
            resource_manager=resource_manager,
            promoted_context_request_ids=frozenset({context.py_request_id}),
            enable_spec_decode=True,
            runtime_draft_len=0,
            is_dummy=False,
        )

        inputs = prepared.kwargs
        self.assertEqual(inputs["input_ids"][:2].cpu().tolist(), [44, 777])
        self.assertEqual(inputs["position_ids"][0, :2].cpu().tolist(), [3, 4])
        self.assertEqual(
            attn_metadata.request_ids, [context.py_request_id, generation.py_request_id]
        )
        self.assertEqual(attn_metadata.kv_cache_params.num_cached_tokens_per_seq, [3, 5])
        self.assertEqual(preparer._buffers.previous_batch_indices_cuda[:1].cpu().tolist(), [1])
        self.assertEqual(preparer._buffers.previous_pos_id_offsets_cuda[:2].cpu().tolist(), [0, 1])
        self.assertEqual(attn_metadata.num_contexts, 0)
        self.assertEqual(
            spec_metadata.request_ids, [context.py_request_id, generation.py_request_id]
        )
        self.assertFalse(generation.py_needs_onehot_draft_probs)
        spec_metadata.write_padding_onehot_draft_probs.assert_called_once_with(
            [generation.py_seq_slot], 0
        )

    def test_spec_decode_graph_step_gather_kernel_matches_torch_path(self) -> None:
        """A CUDA graph decode step of a speculative engine whose overlap
        gathers run as one StepInputGather launch writes what the torch path
        writes."""
        from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
        from tensorrt_llm._torch.kernels.spec_step_copies import op as spec_step_copies

        if not spec_step_copies.is_supported():
            self.skipTest("the step-copy kernels run on SM 100")
        max_draft_len = 3
        tokens_per_step = max_draft_len + 1
        (preparer, kv_cache_manager) = self.enterContext(
            input_preparer_and_kv_cache(spec_config=SADecodingConfig(max_draft_len=max_draft_len))
        )
        inputs = preparer
        buffers = preparer._buffers
        step_gather = inputs._step_input_gather
        self.assertIsNotNone(step_gather)
        resource_manager = ResourceManager({ResourceManagerType.KV_CACHE_MANAGER: kv_cache_manager})

        # Three requests that ran in the previous step, in slots out of order.
        slots = [5, 2, 7]
        requests = kv_cache_manager.add_dummy_requests(
            [1, 2, 3], token_nums=[10, 17, 33], is_gen=True, max_num_draft_tokens=max_draft_len
        )
        for request, slot in zip(requests, slots):
            request.is_dummy_request = False
            request.py_seq_slot = slot
        batch = ScheduledRequests()
        batch.generation_requests = requests
        attn_metadata = DecoderMetadata(
            config=preparer._config,
            mapping=Mapping(),
            model=preparer.model,
            buffers=preparer._buffers,
            attention_runtime_features=AttentionRuntimeFeatures(),
        ).setup_attention(kv_cache_manager)
        self.assertIs(type(attn_metadata), TrtllmAttentionMetadata)
        graph_metadata = attn_metadata.create_cuda_graph_metadata(
            len(requests), False, max_draft_len
        )
        spec_metadata = Mock(
            _force_non_greedy_for_capture=False,
            context_prompt_lookahead_tokens=None,
            supports_steady_prepare=False,
        )

        # The sampler's slot stores as the previous step left them.
        num_slots = 8
        generator = torch.Generator(device="cuda").manual_seed(0)
        previous = SampleStateTensorsSpec(
            new_tokens=torch.randint(
                0,
                1000,
                (tokens_per_step, num_slots, 1),
                generator=generator,
                dtype=torch.int32,
                device="cuda",
            ),
            new_tokens_lens=torch.randint(
                1,
                tokens_per_step + 1,
                (num_slots,),
                generator=generator,
                dtype=torch.int32,
                device="cuda",
            ),
            next_draft_tokens=torch.randint(
                0,
                1000,
                (num_slots, max_draft_len),
                generator=generator,
                dtype=torch.int32,
                device="cuda",
            ),
        )

        def step_inputs(step_input_gather: StepInputGather | None) -> list[torch.Tensor]:
            """The buffers one step writes, from a filler they all start at."""
            inputs._step_input_gather = step_input_gather
            for request, slot in zip(requests, slots):
                request.py_batch_idx = slot
            written = (
                buffers.input_ids_cuda,
                buffers.position_ids_cuda,
                buffers.draft_tokens_cuda,
                buffers.previous_pos_id_offsets_cuda,
                buffers.previous_kv_lens_offsets_cuda,
            )
            for buffer in written:
                buffer.fill_(-3)
            inputs.prepare_inputs(
                scheduled_requests=batch,
                kv_cache_manager=kv_cache_manager,
                attn_metadata=graph_metadata,
                spec_metadata=spec_metadata,
                new_tensors_device=previous,
                resource_manager=resource_manager,
                enable_spec_decode=True,
                runtime_draft_len=max_draft_len,
                is_dummy=False,
            )
            torch.cuda.synchronize()
            return [buffer.clone() for buffer in written]

        torch_path = step_inputs(None)
        launched = []
        launch = step_gather.gather

        def recorded_launch(*args: object, **kwargs: object) -> bool:
            launched.append(launch(*args, **kwargs))
            return launched[-1]

        with patch.object(step_gather, "gather", side_effect=recorded_launch):
            kernel_path = step_inputs(step_gather)
        self.assertEqual(launched, [True])
        for expected, actual in zip(torch_path, kernel_path):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        # The previous rows' input ids came from the stores, by slot.
        num_tokens = len(requests) * tokens_per_step
        expected_input_ids = previous.new_tokens[:, slots, 0].t().reshape(-1)
        self.assertEqual(kernel_path[0][:num_tokens].tolist(), expected_input_ids.tolist())

    def test_staged_speculative_overlap_inputs_match_per_buffer_copies(self) -> None:
        """Compare both staged and early-packed overlap inputs with direct copies."""
        model_engine, kv_cache_manager = self.enterContext(
            create_model_engine_and_kvcache(spec_config=SADecodingConfig(max_draft_len=3))
        )
        runner = model_engine._runner
        assert isinstance(runner, DecoderRunner)
        preparer = runner._inputs
        buffers = preparer._buffers
        resource_manager = ResourceManager({ResourceManagerType.KV_CACHE_MANAGER: kv_cache_manager})
        tokens_per_step = 4
        slots = 6
        generator = torch.Generator(device="cuda").manual_seed(0)
        previous = SampleStateTensorsSpec(
            new_tokens=torch.randint(
                0,
                1000,
                (tokens_per_step, slots, 1),
                dtype=torch.int32,
                device="cuda",
                generator=generator,
            ),
            new_tokens_lens=torch.randint(
                1,
                tokens_per_step + 1,
                (slots,),
                dtype=torch.int32,
                device="cuda",
                generator=generator,
            ),
            next_draft_tokens=torch.randint(
                0,
                1000,
                (slots, tokens_per_step - 1),
                dtype=torch.int32,
                device="cuda",
                generator=generator,
            ),
        )

        def batch(include_context: bool = True) -> ScheduledRequests:
            fresh = _create_request_with_tokens([50, 51, 52, 53, 54], 2)
            fresh.py_seq_slot = 1
            fresh.py_draft_tokens = [7, 8, 9]
            verifying = []
            for request_id, (seq_slot, previous_slot) in enumerate(((2, 4), (3, 2)), start=3):
                request = _create_request_with_tokens(list(range(20 + request_id)), request_id)
                request.py_seq_slot = seq_slot
                request.py_batch_idx = previous_slot
                verifying.append(request)
            dummy = _create_request_with_tokens([1, 1, 1], 6)
            dummy.py_seq_slot = 5
            dummy.py_draft_tokens = [1, 1, 1]
            dummy.is_cuda_graph_dummy = True
            scheduled = ScheduledRequests()
            if include_context:
                context = _create_request_with_tokens(list(range(100, 107)), 1)
                context.py_seq_slot = 0
                scheduled.context_requests_last_chunk = [context]
            scheduled.generation_requests = [fresh, *verifying, dummy]
            return scheduled

        # The gather ids take their cached upload on both paths.
        written = (
            "input_ids_cuda",
            "draft_tokens_cuda",
            "previous_batch_indices_cuda",
            "position_ids_cuda",
            "previous_pos_id_offsets_cuda",
            "previous_kv_lens_offsets_cuda",
        )
        # The staging runs for models that opt in (RuntimeHooks.stage_decode_inputs).
        preparer._host_uploader = HostUploader()

        from tensorrt_llm._torch.pyexecutor import device_copy
        from tensorrt_llm._torch.pyexecutor.device_copy import CopyPlan, CopySite, DeviceCopier

        def prepare(
            *,
            staging: bool = False,
            include_context: bool = True,
            copier: DeviceCopier | None = None,
        ) -> dict[str, torch.Tensor]:
            preparer._spec_overlap_staging = staging
            preparer._staged_previous_batch_indices = None
            preparer._staged_previous_pos_indices = None
            for name in written:
                getattr(buffers, name).fill_(-7)
            attn_metadata = AttentionMetadata(
                max_num_requests=8, max_num_tokens=64, kv_cache_manager=kv_cache_manager
            )
            attn_metadata.is_cuda_graph = False
            with device_copy.active(copier):
                device_copy.begin()
                inputs = preparer.prepare_inputs(
                    scheduled_requests=batch(include_context),
                    kv_cache_manager=kv_cache_manager,
                    attn_metadata=attn_metadata,
                    new_tensors_device=previous,
                    resource_manager=resource_manager,
                    enable_spec_decode=True,
                    runtime_draft_len=tokens_per_step - 1,
                    is_dummy=False,
                ).kwargs
                if copier is not None:
                    pending = {dst for dst, _, _ in copier._pack.h2d}
                    self.assertIn(buffers.input_ids_cuda.data_ptr(), pending)
                    self.assertIn(buffers.draft_tokens_cuda.data_ptr(), pending)
                device_copy.flush()
            torch.cuda.synchronize()
            return {
                "input_ids": inputs["input_ids"].cpu(),
                "position_ids": inputs["position_ids"].cpu(),
                "gather_ids": preparer._gather_ids_buffer.tensor.cpu(),
                "draft_tokens": buffers.draft_tokens_cuda[:9].cpu(),
                "previous_slots": buffers.previous_batch_indices_cuda[:2].cpu(),
                "position_offsets": buffers.previous_pos_id_offsets_cuda.cpu(),
                "kv_lens_offsets": buffers.previous_kv_lens_offsets_cuda.cpu(),
            }

        staged = prepare(staging=True)
        plain = prepare()
        for name, expected in plain.items():
            self.assertTrue(torch.equal(staged[name], expected), name)
        # The verifying rows take the previous step's tokens and corrections.
        lens = previous.new_tokens_lens.cpu()
        self.assertEqual(staged["previous_slots"].tolist(), [4, 2])
        self.assertEqual(staged["input_ids"][11:15].tolist(), previous.new_tokens[:, 4, 0].tolist())
        self.assertEqual(
            staged["kv_lens_offsets"][:4].tolist(),
            [0, lens[4].item() - tokens_per_step, lens[2].item() - tokens_per_step, 0],
        )

        decode_plain = prepare(include_context=False)
        copy_plan = CopyPlan(
            merge={
                CopySite.INPUT_IDS,
                CopySite.INPUT_DRAFT_TOKENS,
                CopySite.INPUT_POSITION_IDS,
            },
            parallel_scatter=True,
        )
        decode_copy_plan = prepare(
            include_context=False,
            copier=DeviceCopier(copy_plan, buffers.input_ids_cuda.device),
        )
        for name, expected in decode_plain.items():
            self.assertTrue(torch.equal(decode_copy_plan[name], expected), f"copy_plan:{name}")
        # The first request is uploaded from the host, the next two come from
        # the previous step, and the trailing graph padding is cleared.
        self.assertEqual(decode_copy_plan["input_ids"][:4].tolist(), [54, 7, 8, 9])
        self.assertEqual(
            decode_copy_plan["input_ids"][4:8].tolist(), previous.new_tokens[:, 4, 0].tolist()
        )
        self.assertEqual(
            decode_copy_plan["input_ids"][8:12].tolist(), previous.new_tokens[:, 2, 0].tolist()
        )
        self.assertEqual(decode_copy_plan["input_ids"][12:].tolist(), [0] * tokens_per_step)
        self.assertEqual(decode_copy_plan["draft_tokens"][:3].tolist(), [7, 8, 9])
        self.assertEqual(
            decode_copy_plan["draft_tokens"][3:6].tolist(), previous.next_draft_tokens[4].tolist()
        )

    @skip_ray
    def test_prepare_inputs_with_helix_parallelism(self) -> None:
        """Test prepare_inputs with helix parallelism."""

        # Create model engine with helix parallelism.

        # Provide mapping for model engine.
        cp_size = 2
        cp_rank = 0
        cp_config = {"cp_type": CpType.HELIX, "tokens_per_block": 4}
        mapping = Mapping(
            world_size=cp_size,
            tp_size=1,
            pp_size=1,
            cp_size=cp_size,
            cp_config=cp_config,
            rank=cp_rank,
        )
        config = decoder_config(max_num_tokens=512)
        preparer = input_preparer(
            config,
            model=DummyModel(torch.half),
            mapping=mapping,
            buffers=DecoderInputBuffers.for_config(config, False),
        )

        # Create scheduled requests with two generation requests.
        scheduled_requests = ScheduledRequests()
        scheduled_requests.context_requests_last_chunk = []
        prompt_lens = [20, 15]
        gen_requests = []
        for idx in range(len(prompt_lens)):
            req = _create_request(num_tokens=prompt_lens[idx], req_id=idx + 1)
            req.py_prompt_len = prompt_lens[idx]
            req.py_batch_idx = None
            req.is_dummy_request = False
            req.py_seq_slot = idx
            req.sampling_config.beam_width = 1
            req.py_multimodal_data = {}
            req.total_input_len_cp = prompt_lens[idx] * 2
            req.seqlen_this_rank_cp = prompt_lens[idx]
            req.py_decoding_iter = 1
            gen_requests.append(req)
        scheduled_requests.generation_requests = gen_requests

        # Create KV cache manager for attention metadata.
        kv_cache_config = KvCacheConfig(max_tokens=512, enable_block_reuse=False)
        kv_cache_manager = self.enterContext(
            managed_kv_cache(
                model=preparer.model,
                max_tokens=512,
                max_batch_size=4,
                mapping=mapping,
                config=kv_cache_config,
            )
        )
        kv_cache_manager.add_dummy_requests([1, 2], prompt_lens, is_gen=True)
        attn_metadata = TrtllmAttentionMetadata(
            max_num_requests=4,
            max_num_tokens=512,
            kv_cache_manager=kv_cache_manager,
            mapping=mapping,
        )
        attn_metadata.is_cuda_graph = False

        # Initialize model engine buffers.

        result = preparer.prepare_inputs(
            scheduled_requests=scheduled_requests,
            kv_cache_manager=kv_cache_manager,
            attn_metadata=attn_metadata,
            enable_spec_decode=False,
            runtime_draft_len=0,
            is_dummy=False,
        ).kwargs

        # Verify expected keys are present.
        self.assertIsNotNone(result)
        self.assertIn("input_ids", result)
        self.assertIn("position_ids", result)
        self.assertIn("attn_metadata", result)

        # Also, verify that position_ids are properly calculated.
        position_ids = result["position_ids"]
        self.assertIsInstance(position_ids, torch.Tensor)
        expected_positions = [40, 30]
        actual_positions = position_ids.squeeze(0).cpu().tolist()[:2]
        self.assertEqual(
            actual_positions,
            expected_positions,
            f"Position IDs should reflect CP allgather results. Expected: {expected_positions}, "
            f"Got: {actual_positions}",
        )

        # Verify attention metadata is properly configured.
        self.assertEqual(attn_metadata.request_ids, [1, 2])
        self.assertEqual(attn_metadata.prompt_lens, [20, 15])
        self.assertEqual(attn_metadata.num_contexts, 0)

        # Verify KV cache parameters
        self.assertIsNotNone(attn_metadata.kv_cache_params)
        self.assertTrue(attn_metadata.kv_cache_params.use_cache)

        # Verify sequence lengths are correct.
        expected_seq_lens = [1, 1]
        if hasattr(attn_metadata, "seq_lens") and attn_metadata.seq_lens is not None:
            actual_seq_lens = attn_metadata.seq_lens.cpu().tolist()
            self.assertEqual(actual_seq_lens, expected_seq_lens)

    def test_mrope_multi_beam_generation_positions(self) -> None:
        """Every beam row gets its request's `past + delta` on all 3 axes."""
        beam_width = 2
        config = decoder_config(
            max_batch_size=4, max_num_tokens=64, max_beam_width=beam_width, use_mrope=True
        )
        preparer = input_preparer(
            config,
            model=DummyModel(torch.half, rope_scaling={"type": "mrope"}),
            buffers=DecoderInputBuffers.for_config(config, config.max_beam_width > 1),
        )
        # (num_tokens, delta): one delta arrives on the host and one is
        # already a CUDA int32 scalar.
        cases = (
            (4, torch.tensor([[10]], dtype=torch.int32)),
            (7, torch.tensor([[-3]], dtype=torch.int32, device="cuda")),
        )
        requests = []
        for seq_slot, (num_tokens, delta) in enumerate(cases):
            request = LlmRequest(
                request_id=seq_slot + 1,
                max_new_tokens=1,
                input_tokens=list(range(1, num_tokens + 1)),
                sampling_config=SamplingConfig(
                    SamplingParams(n=beam_width, use_beam_search=True)._get_sampling_config()
                ),
                is_streaming=False,
            )
            request.py_seq_slot = seq_slot
            request.py_multimodal_data = {"mrope_config": {"mrope_position_deltas": delta}}
            requests.append(request)
        host = HostInputs(
            use_mrope=True,
            mrope_dummy_seq_slot=config.num_seq_slots,
            extra_inputs=preparer._new_extra_inputs(),
            context_prompt_lookahead=None,
        )
        host.lists.generation_requests.extend(requests)

        batched_mrope_generation_updates: list[tuple[int, int, torch.Tensor, int]] = []
        preparer._pack_generation_requests(
            host,
            frozenset(),
            None,
            batched_mrope_generation_updates=batched_mrope_generation_updates,
        )
        host.total_num_tokens = len(host.lists.position_ids)
        preparer._copy_position_ids_to_device(
            host, batched_mrope_generation_updates=batched_mrope_generation_updates
        )

        # Both deltas take the batched scalar path, one row per beam.
        self.assertEqual([row for row, *_ in batched_mrope_generation_updates], [0, 1, 2, 3])
        self.assertEqual(host.lists.mrope_position_ids, [])
        # Without a previous tensor the past length is num_tokens - 1.
        expected_row = [
            num_tokens - 1 + int(delta) for num_tokens, delta in cases for _ in range(beam_width)
        ]
        self.assertEqual(expected_row, [13, 13, 3, 3])
        torch.testing.assert_close(
            preparer._buffers.mrope_position_ids_cuda[:, :, :4],
            torch.tensor([[expected_row]] * 3, dtype=torch.int32, device="cuda"),
            atol=0,
            rtol=0,
        )

    def test_mrope_mixed_batched_and_fallback_positions_match_fallback(self) -> None:
        """Mixed scalar batching matches the old per-request writes exactly."""
        config = decoder_config(max_batch_size=2, max_num_tokens=64, use_mrope=True)
        preparer = input_preparer(
            config,
            model=DummyModel(torch.half, rope_scaling={"type": "mrope"}),
            buffers=DecoderInputBuffers.for_config(config, config.max_beam_width > 1),
        )
        sentinel = 123

        def run(
            delta_dtypes: tuple[torch.dtype, torch.dtype],
        ) -> tuple[HostInputs, list[tuple[int, int, torch.Tensor, int]], torch.Tensor]:
            requests = []
            for seq_slot, (num_tokens, delta, dtype) in enumerate(
                zip((4, 7), (10, -3), delta_dtypes)
            ):
                request = LlmRequest(
                    request_id=seq_slot + 1,
                    max_new_tokens=1,
                    input_tokens=list(range(1, num_tokens + 1)),
                    sampling_config=SamplingConfig(SamplingParams()._get_sampling_config()),
                    is_streaming=False,
                )
                request.py_seq_slot = seq_slot
                request.py_multimodal_data = {
                    "mrope_config": {
                        "mrope_position_deltas": torch.tensor([[delta]], dtype=dtype, device="cuda")
                    }
                }
                requests.append(request)
            host = HostInputs(
                use_mrope=True,
                mrope_dummy_seq_slot=config.num_seq_slots,
                extra_inputs=preparer._new_extra_inputs(),
                context_prompt_lookahead=None,
            )
            host.lists.generation_requests.extend(requests)
            batched_mrope_generation_updates: list[tuple[int, int, torch.Tensor, int]] = []
            preparer._pack_generation_requests(
                host,
                frozenset(),
                None,
                batched_mrope_generation_updates=batched_mrope_generation_updates,
            )
            host.total_num_tokens = len(host.lists.position_ids)
            preparer._buffers.mrope_position_ids_cuda.fill_(sentinel)
            preparer._copy_position_ids_to_device(
                host, batched_mrope_generation_updates=batched_mrope_generation_updates
            )
            positions = preparer._buffers.mrope_position_ids_cuda.clone()
            return host, batched_mrope_generation_updates, positions

        mixed_host, mixed_updates, mixed = run((torch.int32, torch.int64))
        _, fallback_updates, fallback = run((torch.int64, torch.int64))

        self.assertEqual([row for row, *_ in mixed_updates], [0])
        self.assertEqual(
            [(start, end) for start, end, _ in mixed_host.lists.mrope_position_ids], [(1, 2)]
        )
        self.assertEqual(fallback_updates, [])
        torch.testing.assert_close(mixed, fallback, atol=0, rtol=0)
        self.assertTrue(torch.all(mixed[:, :, 2:] == sentinel).item())

    def _setup_mrope_inputs(
        self,
        max_num_tokens: int = 32,
        spec_config: DecodingBaseConfig | None = None,
        **config_changes: Any,
    ) -> tuple[DecoderInputPreparer, KVCacheManagerV2, AttentionMetadata]:
        config = decoder_config(
            **{
                "max_num_tokens": max_num_tokens,
                "num_seq_slots": 40,
                "spec_config": spec_config,
                "use_mrope": True,
                **config_changes,
            }
        )
        inputs, manager = self.enterContext(
            input_preparer_and_kv_cache(
                config,
                max_tokens=max_num_tokens,
                max_batch_size=4,
            )
        )
        metadata = AttentionMetadata(
            max_num_requests=4, max_num_tokens=max_num_tokens, kv_cache_manager=manager
        )
        metadata.is_cuda_graph = False
        return inputs, manager, metadata

    @staticmethod
    def _make_mrope_gen_request(
        num_tokens: int, req_id: int, seq_slot: int, delta: int | None
    ) -> LlmRequest:
        """Generation request carrying an MRoPE delta when `delta` is not None,
        and no multimodal data at all otherwise (a text-only prompt)."""
        request = _create_request(num_tokens, req_id)
        request.py_prompt_len = num_tokens
        request.py_batch_idx = None
        request.py_seq_slot = seq_slot
        request.sampling_config.beam_width = 1
        if delta is None:
            request.py_multimodal_data = {}
        else:
            request.py_multimodal_data = {
                "mrope_config": {
                    "mrope_position_deltas": torch.tensor([[delta]], dtype=torch.int32)
                },
            }
        return request

    def _make_mrope_spec_batch(
        self, previous_batch: bool
    ) -> tuple[ScheduledRequests, list[LlmRequest]]:
        """Two multimodal verify groups around a text-only one, plus a CUDA graph
        padding dummy, each carrying one draft token.

        Returns the scheduled batch and the multimodal requests."""
        # (num_tokens, req_id, seq_slot, delta); the middle request is text-only.
        requests = [
            self._make_mrope_gen_request(4, 1, 0, 10),
            self._make_mrope_gen_request(5, 2, 1, None),
            self._make_mrope_gen_request(6, 3, 2, 20),
        ]
        for request in requests:
            request.py_draft_tokens = [7]
            if previous_batch:
                # The overlap scheduler's previous step ran these requests at
                # their current slots, which also seeded the delta cache.
                request.py_batch_idx = request.py_seq_slot
                if request.py_multimodal_data:
                    request.py_mrope_delta_cache_slot = request.py_seq_slot
        # The padding dummy carries the zero delta that `add_dummy_requests`
        # attaches on MRoPE models.
        dummy = self._make_mrope_gen_request(2, 4, 3, 0)
        dummy.is_cuda_graph_dummy = True
        dummy.py_draft_tokens = [0]

        scheduled_requests = ScheduledRequests()
        scheduled_requests.context_requests_last_chunk = []
        scheduled_requests.generation_requests = requests + [dummy]
        return scheduled_requests, [requests[0], requests[2]]

    def test_prepare_inputs_spec_decode_adds_mrope_delta(self) -> None:
        """One-model speculative verify groups get the request's MRoPE delta.

        Every token a generation step feeds is text after the prompt's vision
        spans, so its three coordinates are `seq_index + delta`, as for an
        ordinary generation request. Read slots stay dense, one per verify
        group, and a generation-only request seeds the delta cache.
        """
        preparer, kv_cache_manager, attn_metadata = self._setup_mrope_inputs(
            spec_config=SADecodingConfig(max_draft_len=1)
        )
        scheduled_requests, multimodal_requests = self._make_mrope_spec_batch(previous_batch=False)
        spec_metadata = Mock(
            _force_non_greedy_for_capture=False,
            context_prompt_lookahead_tokens=None,
        )

        result = preparer.prepare_inputs(
            scheduled_requests=scheduled_requests,
            kv_cache_manager=kv_cache_manager,
            attn_metadata=attn_metadata,
            spec_metadata=spec_metadata,
            enable_spec_decode=True,
            runtime_draft_len=1,
            is_dummy=False,
        ).kwargs

        # Each verify group is [last token, draft token] at past_seen + 0/1;
        # the text-only request and the zero-delta dummy keep the scalar
        # positions.
        position_ids = result["position_ids"]
        self.assertEqual(tuple(position_ids.shape), (3, 1, 8))
        expected = torch.tensor(
            [[[13, 14, 4, 5, 25, 26, 1, 2]]] * 3, dtype=torch.int32, device="cuda"
        )
        torch.testing.assert_close(position_ids, expected, atol=0, rtol=0)
        # Text-only and padding requests read the reserved zero slot.
        self.assertEqual(result["mrope_delta_read_seq_slots"].cpu().tolist(), [0, 40, 2, 40])
        self.assertEqual(result["mrope_delta_write_seq_slots"].cpu().tolist(), [0, 2])
        self.assertEqual(
            [request.py_mrope_delta_cache_slot for request in multimodal_requests], [0, 2]
        )

    def test_prepare_inputs_spec_decode_overlap_keeps_mrope_delta(self) -> None:
        """Under the overlap scheduler the accepted-token correction applied in
        `preprocess_inputs` lands on top of the delta, on all three axes."""
        preparer, kv_cache_manager, attn_metadata = self._setup_mrope_inputs(
            spec_config=SADecodingConfig(max_draft_len=1)
        )
        scheduled_requests, _ = self._make_mrope_spec_batch(previous_batch=True)
        spec_metadata = Mock(
            _force_non_greedy_for_capture=False,
            context_prompt_lookahead_tokens=None,
        )
        # The previous step accepted 2, 1 and 2 tokens in slots 0, 1 and 2.
        overlap_state = SampleStateTensorsSpec(
            new_tokens=torch.zeros((2, 4, 1), dtype=torch.int32, device="cuda"),
            new_tokens_lens=torch.tensor([2, 1, 2, 1], dtype=torch.int32, device="cuda"),
            next_draft_tokens=torch.zeros((4, 1), dtype=torch.int32, device="cuda"),
        )

        inputs = preparer.prepare_inputs(
            scheduled_requests=scheduled_requests,
            kv_cache_manager=kv_cache_manager,
            attn_metadata=attn_metadata,
            spec_metadata=spec_metadata,
            new_tensors_device=overlap_state,
            enable_spec_decode=True,
            runtime_draft_len=1,
            is_dummy=False,
        ).kwargs

        # The host packs positions from the stale base (past_seen + delta).
        stale = torch.tensor([[[13, 14, 4, 5, 25, 26, 1, 2]]] * 3, dtype=torch.int32, device="cuda")
        torch.testing.assert_close(inputs["position_ids"], stale, atol=0, rtol=0)
        self.assertEqual(inputs["mrope_delta_read_seq_slots"].cpu().tolist(), [0, 40, 2, 40])
        # The delta cache already holds both multimodal requests' deltas.
        self.assertNotIn("mrope_delta_write_seq_slots", inputs)

        inputs = preparer.preprocess_inputs(inputs, enable_spec_decode=True, runtime_draft_len=1)
        corrected = torch.tensor(
            [[[15, 16, 5, 6, 27, 28, 1, 2]]] * 3, dtype=torch.int32, device="cuda"
        )
        torch.testing.assert_close(inputs["position_ids"], corrected, atol=0, rtol=0)

    @staticmethod
    def _make_mrope_ctx_request(
        num_tokens: int, req_id: int, seq_slot: int, delta: int
    ) -> LlmRequest:
        """Single-chunk context request carrying MRoPE metadata.

        Its position on axis `a` of token `i` is `100 + 1000 * a + i`, so a
        spliced span says which axis and token it came from."""
        request = _create_request(num_tokens, req_id)
        request.py_prompt_len = num_tokens
        request.py_batch_idx = None
        request.py_seq_slot = seq_slot
        request.context_current_position = 0
        request.context_chunk_size = num_tokens
        request.sampling_config.beam_width = 1
        positions = (
            100 + 1000 * torch.arange(3).view(3, 1, 1) + torch.arange(num_tokens).view(1, 1, -1)
        ).to(torch.int32)
        request.py_multimodal_data = {
            "mrope_config": {
                "mrope_position_ids": positions,
                "mrope_position_deltas": torch.tensor([[delta]], dtype=torch.int32),
            },
        }
        return request

    @staticmethod
    def _prepare_mrope_spec_inputs(
        preparer: DecoderInputPreparer,
        kv_cache_manager: KVCacheManagerV2,
        attn_metadata: AttentionMetadata,
        scheduled_requests: ScheduledRequests,
    ) -> dict[str, Any]:
        spec_metadata = Mock(
            _force_non_greedy_for_capture=False,
            context_prompt_lookahead_tokens=None,
        )
        result = preparer.prepare_inputs(
            scheduled_requests=scheduled_requests,
            kv_cache_manager=kv_cache_manager,
            attn_metadata=attn_metadata,
            spec_metadata=spec_metadata,
            enable_spec_decode=True,
            runtime_draft_len=1,
            is_dummy=False,
        ).kwargs
        return result

    def _assert_mrope_positions(
        self, result: dict[str, Any], rows: list[int] | list[list[int]]
    ) -> None:
        """`rows` is one list for all three axes, or one list per axis."""
        if not isinstance(rows[0], list):
            rows = [rows] * 3
        position_ids = result["position_ids"]
        self.assertEqual(tuple(position_ids.shape), (3, 1, len(rows[0])))
        expected = torch.tensor([rows[0:1], rows[1:2], rows[2:3]], dtype=torch.int32, device="cuda")
        torch.testing.assert_close(position_ids, expected, atol=0, rtol=0)

    def test_prepare_inputs_spec_decode_mrope_plain_rows_follow_verify_groups(self) -> None:
        """Verify groups are packed ahead of plain generation requests, and the
        MRoPE delta read slots follow that packing rather than scheduler order.

        The attention kernel indexes the deltas by generation batch index: row
        i of the packed generation batch must read the delta of the request
        packed i-th, so a verify group's slot comes before every plain
        request's, whatever order the scheduler listed them in.
        """
        preparer, kv_cache_manager, attn_metadata = self._setup_mrope_inputs(
            spec_config=MTPDecodingConfig(max_draft_len=1)
        )
        # `verify_*` carry a draft token, `plain_*` do not; `*_mm` have an
        # MRoPE delta, `*_text` none.
        plain_mm = self._make_mrope_gen_request(6, 1, 0, 20)
        verify_mm = self._make_mrope_gen_request(4, 2, 1, 10)
        plain_text = self._make_mrope_gen_request(5, 3, 2, None)
        verify_text = self._make_mrope_gen_request(3, 4, 3, None)
        verify_mm.py_draft_tokens = [7]
        verify_text.py_draft_tokens = [7]

        scheduled_requests = ScheduledRequests()
        scheduled_requests.context_requests_last_chunk = []
        scheduled_requests.generation_requests = [plain_mm, verify_mm, plain_text, verify_text]
        result = self._prepare_mrope_spec_inputs(
            preparer, kv_cache_manager, attn_metadata, scheduled_requests
        )

        # Packed order: verify_mm, verify_text, plain_mm, plain_text. The
        # verify groups hold two rows each, the plain requests one.
        self._assert_mrope_positions(result, [13, 14, 2, 3, 25, 4])
        # The text-only requests read the reserved zero slot.
        self.assertEqual(result["mrope_delta_read_seq_slots"].cpu().tolist(), [1, 40, 0, 40])
        self.assertEqual(result["mrope_delta_write_seq_slots"].cpu().tolist(), [1, 0])

    def test_prepare_inputs_spec_decode_mrope_batched_verify_groups_match_per_request(
        self,
    ) -> None:
        """Verify groups join the batched MRoPE update and write the same
        positions as one span per verify group.

        The step mixes a multimodal context request, verify groups of one to
        three draft tokens (one with a negative delta, one text-only, one whose
        int64 delta keeps its own span), plain generation rows with and without
        a delta, an attention-DP dummy and two rows of CUDA graph padding.
        """

        def prepare(batched: bool) -> tuple[dict[str, Any], HostInputs, list[Any]]:
            preparer, kv_cache_manager, attn_metadata = self._setup_mrope_inputs(
                max_num_tokens=64, spec_config=MTPDecodingConfig(max_draft_len=3)
            )
            # A context request with multimodal content takes the
            # placeholder-token split, which reads the vocabulary size.
            preparer.model.config.vocab_size = 1000
            context = self._make_mrope_ctx_request(5, 1, 0, 30)
            # (num_tokens, req_id, seq_slot, delta)
            verify = [
                self._make_mrope_gen_request(4, 2, 1, 10),
                self._make_mrope_gen_request(6, 3, 2, -2),
                self._make_mrope_gen_request(5, 4, 3, None),
                self._make_mrope_gen_request(7, 5, 4, None),
            ]
            for request, num_draft_tokens in zip(verify, (1, 3, 2, 2)):
                request.py_draft_tokens = list(range(7, 7 + num_draft_tokens))
            # An int64 delta needs a dtype conversion, so this group keeps its span.
            verify[3].py_multimodal_data = {
                "mrope_config": {
                    "mrope_position_deltas": torch.tensor([[20]], dtype=torch.int64, device="cuda")
                },
            }
            plain_mm = self._make_mrope_gen_request(9, 6, 5, 5)
            plain_text = self._make_mrope_gen_request(3, 7, 6, None)
            # Dummies carry the zero delta that `add_dummy_requests` attaches on
            # MRoPE models; CUDA graph padding repeats one dummy request.
            adp_dummy = self._make_mrope_gen_request(2, 8, 7, 0)
            adp_dummy.is_attention_dp_dummy = True
            padding = self._make_mrope_gen_request(2, 9, 8, 0)
            padding.is_cuda_graph_dummy = True
            for dummy in (adp_dummy, padding):
                dummy.py_draft_tokens = [0, 0, 0]

            scheduled_requests = ScheduledRequests()
            scheduled_requests.context_requests_last_chunk = [context]
            scheduled_requests.generation_requests = [
                *verify[:2],
                plain_mm,
                adp_dummy,
                *verify[2:],
                plain_text,
                padding,
                padding,
            ]
            spec_metadata = Mock(
                _force_non_greedy_for_capture=False,
                context_prompt_lookahead_tokens=None,
            )
            pack_extend_requests = preparer._pack_extend_requests

            def pack_per_request(*args: Any, **kwargs: Any) -> None:
                kwargs.pop("batched_mrope_generation_updates")
                pack_extend_requests(*args, **kwargs)

            with (
                patch.object(
                    preparer,
                    "_pack_extend_requests",
                    pack_extend_requests if batched else pack_per_request,
                ),
                patch.object(
                    preparer,
                    "_copy_position_ids_to_device",
                    wraps=preparer._copy_position_ids_to_device,
                ) as copy_position_ids,
            ):
                result = preparer.prepare_inputs(
                    scheduled_requests=scheduled_requests,
                    kv_cache_manager=kv_cache_manager,
                    attn_metadata=attn_metadata,
                    spec_metadata=spec_metadata,
                    enable_spec_decode=True,
                    runtime_draft_len=3,
                    is_dummy=False,
                ).kwargs
            (host,) = copy_position_ids.call_args.args
            updates = copy_position_ids.call_args.kwargs["batched_mrope_generation_updates"]
            return result, host, updates

        def spans(host: HostInputs) -> list[tuple[int, int]]:
            return [(start, end) for start, end, _ in host.lists.mrope_position_ids]

        batched, batched_host, batched_updates = prepare(batched=True)
        reference, reference_host, reference_updates = prepare(batched=False)

        # Rows: context 0-4; verify groups 5-6, 7-10, 11-13 (text-only) and
        # 14-16 (int64 delta); dummies 17-20, 21-24 and 25-28; plain rows 29-30.
        self.assertEqual(
            spans(reference_host),
            [(0, 5), (5, 7), (7, 11), (14, 17), (17, 21), (21, 25), (25, 29)],
        )
        self.assertEqual([(row, rows) for row, _, _, rows in reference_updates], [(29, 1)])
        self.assertEqual(spans(batched_host), [(0, 5), (14, 17)])
        self.assertEqual(
            [(row, rows) for row, _, _, rows in batched_updates],
            [(5, 2), (7, 4), (17, 4), (21, 4), (25, 4), (29, 1)],
        )
        torch.testing.assert_close(
            batched["position_ids"], reference["position_ids"], atol=0, rtol=0
        )
        generation_rows = [13, 14, 3, 4, 5, 6, 4, 5, 6, 26, 27, 28] + [1, 2, 3, 4] * 3 + [13, 2]
        self._assert_mrope_positions(
            batched,
            [[100 + 1000 * axis + i for i in range(5)] + generation_rows for axis in range(3)],
        )
        for key in ("mrope_delta_read_seq_slots", "mrope_delta_write_seq_slots"):
            self.assertEqual(batched[key].cpu().tolist(), reference[key].cpu().tolist())

    def test_prepare_inputs_spec_decode_mrope_context_takes_no_read_slot(self) -> None:
        """A context request packs ahead of the verify groups with its own
        MRoPE positions and takes no generation read slot, so the verify
        groups' slots start the list."""
        preparer, kv_cache_manager, attn_metadata = self._setup_mrope_inputs(
            spec_config=MTPDecodingConfig(max_draft_len=1)
        )
        # A context request with multimodal content takes the placeholder-token
        # split, which reads the vocabulary size.
        preparer.model.config.vocab_size = 1000
        context = self._make_mrope_ctx_request(5, 1, 0, 30)
        verify_mm = self._make_mrope_gen_request(4, 2, 1, 10)
        verify_mm.py_draft_tokens = [7]
        plain_mm = self._make_mrope_gen_request(6, 3, 2, 20)

        scheduled_requests = ScheduledRequests()
        scheduled_requests.context_requests_last_chunk = [context]
        scheduled_requests.generation_requests = [plain_mm, verify_mm]
        result = self._prepare_mrope_spec_inputs(
            preparer, kv_cache_manager, attn_metadata, scheduled_requests
        )

        # The context span keeps the processor's per-axis positions; the
        # generation rows after it are text at position + delta on all axes.
        self._assert_mrope_positions(
            result,
            [
                [100, 101, 102, 103, 104, 13, 14, 25],
                [1100, 1101, 1102, 1103, 1104, 13, 14, 25],
                [2100, 2101, 2102, 2103, 2104, 13, 14, 25],
            ],
        )
        self.assertEqual(result["mrope_delta_read_seq_slots"].cpu().tolist(), [1, 2])
        # The context request seeds the delta cache first, then the verify
        # group and the plain request seed theirs.
        self.assertEqual(result["mrope_delta_write_seq_slots"].cpu().tolist(), [0, 1, 2])
        self.assertEqual(context.py_mrope_delta_cache_slot, 0)

    @staticmethod
    def _stage_on_side_stream(
        values: torch.Tensor, side_stream: torch.cuda.Stream, delay_cycles: int = 0
    ) -> tuple[torch.Tensor, torch.cuda.Event]:
        """Write `values` into side-stream storage the way a cross-iter prefetch
        stages a request's tensors, optionally behind a spin of `delay_cycles`."""
        values = values.cuda()
        torch.cuda.synchronize()
        event = torch.cuda.Event()
        with torch.cuda.stream(side_stream):
            # The delayed copy reads `values` after this function has dropped it.
            values.record_stream(side_stream)
            staged = torch.zeros_like(values)
            if delay_cycles:
                torch.cuda._sleep(delay_cycles)
            staged.copy_(values)
            event.record()
        return staged, event

    @staticmethod
    def _current_stream_runs_after(event: torch.cuda.Event) -> bool:
        """Whether work queued on the current stream now runs only after `event`,
        for an `event` that is still pending."""
        probe = torch.cuda.Event()
        probe.record()
        probe.synchronize()
        return event.query()

    def _prepare_prefetched_mrope_chunk(
        self,
        preparer: DecoderInputPreparer,
        kv_cache_manager: KVCacheManagerV2,
        attn_metadata: AttentionMetadata,
        context: LlmRequest,
        *,
        last_chunk: bool,
    ) -> dict[str, Any]:
        scheduled_requests = ScheduledRequests()
        if last_chunk:
            scheduled_requests.context_requests_last_chunk = [context]
        else:
            scheduled_requests.context_requests_chunking = [context]
        return preparer.prepare_inputs(
            scheduled_requests=scheduled_requests,
            kv_cache_manager=kv_cache_manager,
            attn_metadata=attn_metadata,
            enable_spec_decode=False,
            runtime_draft_len=0,
            is_dummy=False,
        ).kwargs

    def _read_prefetch_staged_mrope(
        self, delay_cycles: int, *, first_chunk_without_mm_rows: bool = False
    ) -> tuple[torch.Tensor, torch.cuda.Event]:
        preparer, kv_cache_manager, attn_metadata = self._setup_mrope_inputs()
        preparer.model.config.vocab_size = 1000
        context = self._make_mrope_ctx_request(4, 1, 0, 30)
        if first_chunk_without_mm_rows:
            context.context_chunk_size = 2
            context.py_multimodal_data["multimodal_embed_mask_cumsum"] = torch.tensor([0, 0, 1, 2])
        mrope_config = context.py_multimodal_data["mrope_config"]
        mrope_config["mrope_position_ids"], event = self._stage_on_side_stream(
            mrope_config["mrope_position_ids"], torch.cuda.Stream(), delay_cycles
        )
        context.py_mm_encoder_event = event

        result = self._prepare_prefetched_mrope_chunk(
            preparer,
            kv_cache_manager,
            attn_metadata,
            context,
            last_chunk=not first_chunk_without_mm_rows,
        )
        return result["position_ids"].clone(), event

    def test_prefetch_staged_mrope_is_read_after_the_prefetch_event(self) -> None:
        """The MRoPE positions a cross-iter prefetch staged on its side stream
        are sliced into the runner buffer during prepare, ahead of any wait in
        the model forward."""
        # The first pass through this path does one-time CUDA setup that blocks the host.
        self._read_prefetch_staged_mrope(0)
        position_ids, event = self._read_prefetch_staged_mrope(_SIDE_STREAM_DELAY_CYCLES)
        staging_was_pending = not event.query()

        expected = (100 + 1000 * torch.arange(3).view(3, 1, 1) + torch.arange(4).view(1, 1, -1)).to(
            dtype=torch.int32, device="cuda"
        )
        torch.testing.assert_close(position_ids, expected, atol=0, rtol=0)
        if not staging_was_pending:
            self.skipTest(_ORDER_NOT_EXERCISED)

    def test_prefetch_staged_mrope_is_read_in_order_by_a_chunk_without_multimodal_rows(
        self,
    ) -> None:
        """A first chunk with no multimodal rows still slices its MRoPE positions
        out of what the prefetch staged, so it has to wait for the prefetch."""
        # The first pass through this path does one-time CUDA setup that blocks the host.
        self._read_prefetch_staged_mrope(0, first_chunk_without_mm_rows=True)
        position_ids, event = self._read_prefetch_staged_mrope(
            _SIDE_STREAM_DELAY_CYCLES, first_chunk_without_mm_rows=True
        )
        staging_was_pending = not event.query()

        expected = (100 + 1000 * torch.arange(3).view(3, 1, 1) + torch.arange(2).view(1, 1, -1)).to(
            dtype=torch.int32, device="cuda"
        )
        torch.testing.assert_close(position_ids, expected, atol=0, rtol=0)
        if not staging_was_pending:
            self.skipTest(_ORDER_NOT_EXERCISED)

    def _order_after_chunk_with_prefetch_staged_mrope_delta(self, delay_cycles: int) -> bool | None:
        """Prepare a first chunk that has no multimodal rows and carries an MRoPE
        delta but no positions. Returns whether this stream then runs after the
        prefetch, or None if the prefetch had already finished."""
        preparer, kv_cache_manager, attn_metadata = self._setup_mrope_inputs()
        preparer.model.config.vocab_size = 1000
        context = self._make_mrope_ctx_request(4, 1, 0, 30)
        context.context_chunk_size = 2
        context.py_multimodal_data["multimodal_embed_mask_cumsum"] = torch.tensor([0, 0, 1, 2])
        mrope_config = context.py_multimodal_data["mrope_config"]
        del mrope_config["mrope_position_ids"]
        mrope_config["mrope_position_deltas"], event = self._stage_on_side_stream(
            mrope_config["mrope_position_deltas"], torch.cuda.Stream(), delay_cycles
        )
        context.py_mm_encoder_event = event

        self._prepare_prefetched_mrope_chunk(
            preparer, kv_cache_manager, attn_metadata, context, last_chunk=False
        )
        if event.query():
            return None
        return self._current_stream_runs_after(event)

    def test_prefetch_staged_mrope_delta_is_read_in_order_by_a_chunk_without_multimodal_rows(
        self,
    ) -> None:
        """The model forward writes a chunk's MRoPE delta into the seq-slot cache
        even when the chunk has no multimodal rows and no MRoPE positions."""
        # The first pass through this path does one-time CUDA setup that blocks the host.
        self._order_after_chunk_with_prefetch_staged_mrope_delta(0)
        runs_after_prefetch = self._order_after_chunk_with_prefetch_staged_mrope_delta(
            _SIDE_STREAM_DELAY_CYCLES
        )

        if runs_after_prefetch is None:
            self.skipTest(_ORDER_NOT_EXERCISED)
        self.assertTrue(runs_after_prefetch)

    def _gather_prefetch_staged_embedding(
        self, delay_cycles: int, *, mrope: bool = True, probe_first_chunk: bool = False
    ) -> tuple[
        list[torch.Tensor],
        torch.Tensor,
        torch.cuda.Event,
        list[torch.cuda.Event | None],
        bool | None,
    ]:
        """With `probe_first_chunk`, the last item says whether this stream ran
        after the prefetch once the first chunk was prepared, or None if the
        prefetch had already finished by then."""
        preparer, kv_cache_manager, attn_metadata = self._setup_mrope_inputs()
        preparer.model.config.vocab_size = 1000
        context = self._make_mrope_ctx_request(4, 1, 0, 30)
        if not mrope:
            del context.py_multimodal_data["mrope_config"]
        context.context_chunk_size = 2
        embedding = torch.arange(1, 5, dtype=torch.float16).view(2, 2)
        context.py_multimodal_data["multimodal_embed_mask_cumsum"] = torch.tensor([0, 0, 1, 2])
        context.py_multimodal_data["multimodal_embedding"], event = self._stage_on_side_stream(
            embedding, torch.cuda.Stream(), delay_cycles
        )
        context.py_mm_encoder_event = event
        model = MultimodalModelMixin()

        gathered = []
        request_events = []
        first_chunk_waited = None
        for last_chunk in (False, True):
            result = self._prepare_prefetched_mrope_chunk(
                preparer, kv_cache_manager, attn_metadata, context, last_chunk=last_chunk
            )
            request_events.append(context.py_mm_encoder_event)
            if probe_first_chunk and not last_chunk and not event.query():
                first_chunk_waited = self._current_stream_runs_after(event)
            selected = model.select_multimodal_params(result["multimodal_params"], 1)
            if selected:
                gathered.append(
                    get_multimodal_embeddings(
                        encoder_forward_fn=lambda _: self.fail("the embedding is attached"),
                        multimodal_params=list(selected),
                    )[0].clone()
                )
            context.context_current_position = 2
        return gathered, embedding, event, request_events, first_chunk_waited

    def test_prefetch_event_survives_a_first_chunk_without_multimodal_rows(self) -> None:
        """A first chunk with no multimodal rows is dropped before the wait in
        the model forward, so the chunk that does read the prefetched embedding
        has to find the stream already ordered after the prefetch."""
        # The first pass through this path does one-time CUDA setup that blocks the host.
        self._gather_prefetch_staged_embedding(0)
        gathered, embedding, event, *_ = self._gather_prefetch_staged_embedding(
            _SIDE_STREAM_DELAY_CYCLES
        )
        staging_was_pending = not event.query()

        self.assertEqual(len(gathered), 1)
        torch.testing.assert_close(gathered[0], embedding.cuda(), atol=0, rtol=0)
        if not staging_was_pending:
            self.skipTest(_ORDER_NOT_EXERCISED)

    def test_prefetch_event_stays_on_the_request_until_a_chunk_reads_staged_tensors(self) -> None:
        """Without MRoPE positions, a first chunk with no multimodal rows reads
        nothing the prefetch staged, so it must not wait for the prefetch; the
        event stays on the request for the chunk that reads the embedding."""
        # The first pass through this path does one-time CUDA setup that blocks the host.
        self._gather_prefetch_staged_embedding(0, mrope=False, probe_first_chunk=True)
        gathered, embedding, event, request_events, first_chunk_waited = (
            self._gather_prefetch_staged_embedding(
                _SIDE_STREAM_DELAY_CYCLES, mrope=False, probe_first_chunk=True
            )
        )
        staging_was_pending = not event.query()

        self.assertEqual(request_events, [event, None])
        self.assertEqual(len(gathered), 1)
        torch.testing.assert_close(gathered[0], embedding.cuda(), atol=0, rtol=0)
        if first_chunk_waited is None:
            self.skipTest(_ORDER_NOT_EXERCISED)
        self.assertFalse(first_chunk_waited)
        if not staging_was_pending:
            self.skipTest(_ORDER_NOT_EXERCISED)

    def _read_staged_mrope_then_release(
        self, delay_cycles: int
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        preparer, kv_cache_manager, attn_metadata = self._setup_mrope_inputs()
        preparer.model.config.vocab_size = 1000
        context = self._make_mrope_ctx_request(4, 1, 0, 30)
        mrope_config = context.py_multimodal_data["mrope_config"]
        side_stream = torch.cuda.Stream()
        staged, event = self._stage_on_side_stream(mrope_config["mrope_position_ids"], side_stream)
        mrope_config["mrope_position_ids"] = staged
        context.py_mm_encoder_event = event
        event.synchronize()
        expected = staged.clone()
        torch.cuda.synchronize()

        if delay_cycles:
            torch.cuda._sleep(delay_cycles)
        result = self._prepare_prefetched_mrope_chunk(
            preparer, kv_cache_manager, attn_metadata, context, last_chunk=True
        )
        position_ids = result["position_ids"].clone()
        read = torch.cuda.Event()
        read.record()
        del staged, mrope_config, result
        strip_mm_data_for_generation(context.py_multimodal_data)
        with torch.cuda.stream(side_stream):
            reused = torch.full_like(expected, -1)
        read_was_pending = not read.query()
        torch.cuda.synchronize()
        del reused
        return position_ids, expected, read_was_pending

    def test_prefetch_staged_storage_outlives_the_request_while_still_read(self) -> None:
        """Post-prefill cleanup drops the request's side-stream tensors while
        this stream's reads of them can still be queued; the side stream must
        not get their storage back before those reads ran."""
        # The first pass through this path does one-time CUDA setup that blocks the host.
        self._read_staged_mrope_then_release(0)
        position_ids, expected, read_was_pending = self._read_staged_mrope_then_release(
            _SIDE_STREAM_DELAY_CYCLES
        )

        torch.testing.assert_close(position_ids, expected, atol=0, rtol=0)
        if not read_was_pending:
            self.skipTest(_ORDER_NOT_EXERCISED)

    def _setup_extend_as_context_inputs(
        self,
    ) -> tuple[DecoderInputPreparer, KVCacheManagerV2, AttentionMetadata]:
        inputs, manager, metadata = self._setup_mrope_inputs(
            spec_config=NGramDecodingConfig(max_draft_len=1),
            attention_backend=VanillaAttention,
            disable_overlap_scheduler=True,
        )
        spec_config = inputs._config.spec_config
        self.assertTrue(spec_config.spec_dec_mode.extend_ctx(VanillaAttention))
        self.assertTrue(spec_config.is_linear_tree)
        return inputs, manager, metadata

    def test_prepare_inputs_mrope_verify_as_context_takes_no_read_slot(self) -> None:
        """When the kernel runs verify groups as chunked context rows, their
        rotary comes from `position_ids` alone and only the plain generation
        requests take read slots."""
        preparer, kv_cache_manager, attn_metadata = self._setup_extend_as_context_inputs()
        verify_mm = self._make_mrope_gen_request(4, 1, 0, 10)
        verify_text = self._make_mrope_gen_request(3, 2, 1, None)
        plain_mm = self._make_mrope_gen_request(6, 3, 2, 20)
        plain_text = self._make_mrope_gen_request(5, 4, 3, None)
        verify_mm.py_draft_tokens = [7]
        verify_text.py_draft_tokens = [7]

        scheduled_requests = ScheduledRequests()
        scheduled_requests.context_requests_last_chunk = []
        scheduled_requests.generation_requests = [verify_mm, verify_text, plain_mm, plain_text]
        result = self._prepare_mrope_spec_inputs(
            preparer, kv_cache_manager, attn_metadata, scheduled_requests
        )

        self._assert_mrope_positions(result, [13, 14, 2, 3, 25, 4])
        self.assertEqual(result["mrope_delta_read_seq_slots"].cpu().tolist(), [2, 40])
        # The verify group still seeds the delta cache for the plain steps
        # that follow it.
        self.assertEqual(result["mrope_delta_write_seq_slots"].cpu().tolist(), [0, 2])

    def test_prepare_inputs_mrope_verify_as_context_alone_emits_no_read_slots(self) -> None:
        """A batch whose only delta carriers are verify groups run as context
        rows has nothing for the generation-indexed read."""
        preparer, kv_cache_manager, attn_metadata = self._setup_extend_as_context_inputs()
        verify_mm = self._make_mrope_gen_request(4, 1, 0, 10)
        verify_mm.py_draft_tokens = [7]
        plain_text = self._make_mrope_gen_request(5, 2, 1, None)

        scheduled_requests = ScheduledRequests()
        scheduled_requests.context_requests_last_chunk = []
        scheduled_requests.generation_requests = [verify_mm, plain_text]
        result = self._prepare_mrope_spec_inputs(
            preparer, kv_cache_manager, attn_metadata, scheduled_requests
        )

        self._assert_mrope_positions(result, [13, 14, 4])
        self.assertNotIn("mrope_delta_read_seq_slots", result)
        self.assertEqual(result["mrope_delta_write_seq_slots"].cpu().tolist(), [0])

    @skip_pre_blackwell_unittest
    def test_ced_warmup_passes_dummy_context_requests(self) -> None:
        for warmup in (False, True):
            with self.subTest(warmup=warmup):
                preparer, manager, metadata = self._setup_mrope_inputs(
                    1024, use_mrope=False, disable_overlap_scheduler=True
                )
                self.enterContext(
                    patch.object(manager, "has_private_swa_suffix", return_value=True, create=True)
                )
                preparer.model.model_config.pretrained_config.rope_scaling = None
                preparer.model.model = SimpleNamespace(
                    ced_kv_precompute=True, decoder_replay_split=20
                )
                scheduled = ScheduledRequests()
                scheduled.reset_context_requests(
                    manager.add_dummy_requests([0], token_nums=[257], is_gen=False)
                )
                try:
                    prepared = preparer.prepare_inputs(
                        scheduled,
                        manager,
                        metadata,
                        enable_spec_decode=False,
                        runtime_draft_len=0,
                        is_dummy=warmup,
                    )
                    inputs = prepared.kwargs
                    self.assertEqual(inputs["context_requests"], scheduled.context_requests)
                    self.assertTrue(inputs["context_requests"][0].is_dummy)
                    self.assertEqual(metadata.seq_lens.tolist(), [257])
                    self.assertEqual(inputs["input_ids"].numel(), 257)
                finally:
                    for req in scheduled.context_requests:
                        manager.free_resources(req)

    @skip_pre_blackwell_unittest
    def test_ced_inputs_preserve_physical_rows_and_token_sources(self) -> None:
        from tensorrt_llm._torch.pyexecutor.ced_replay import EncoderReplay

        for overlap, mixed, fast in (
            (False, True, False),
            (False, True, True),
            (True, True, False),
            (True, True, True),
            (True, False, False),
        ):
            with self.subTest(overlap=overlap, mixed=mixed, fast=fast):
                preparer, manager, metadata = self._setup_mrope_inputs(
                    5001, use_mrope=False, disable_overlap_scheduler=not overlap
                )
                self.assertEqual(preparer._sm103, torch.cuda.get_device_capability() == (10, 3))
                preparer._sm103 = fast
                self.enterContext(
                    patch.object(manager, "has_private_swa_suffix", return_value=True, create=True)
                )
                preparer.model.model_config.pretrained_config.rope_scaling = None
                preparer.model.model = SimpleNamespace(
                    ced_kv_precompute=True, decoder_replay_split=20
                )
                scheduled = ScheduledRequests()
                context = None
                if mixed:
                    context = _create_request_with_tokens(list(range(5000)), 7)
                    context.context_current_position = 4000
                    context.context_chunk_size = 1000
                    context.py_seq_slot = 0
                    context.py_ced_replay = EncoderReplay(7, 123, 4000, 3872)
                    scheduled.context_requests_last_chunk = [context]
                for index, (length, previous_index) in enumerate(((20, 2), (30, 0))):
                    req = _create_request(length, 8 + index)
                    req.py_seq_slot = index + 1
                    req.py_batch_idx = previous_index
                    scheduled.generation_requests.append(req)
                self.assertEqual(
                    preparer._can_fast_pack_context(
                        HostInputs(False, 0, _NO_EXTRA_INPUTS, None), scheduled
                    ),
                    fast,
                )
                new_tokens = torch.tensor([[[222], [999], [111]]], dtype=torch.int32, device="cuda")
                prepared = preparer.prepare_inputs(
                    scheduled,
                    manager,
                    metadata,
                    new_tensors_device=SimpleNamespace(new_tokens=new_tokens) if overlap else None,
                    enable_spec_decode=False,
                    runtime_draft_len=0,
                    is_dummy=False,
                )
                inputs = prepared.kwargs
                expected_context = list(range(3872, 5000)) if mixed else []
                self.assertEqual(
                    inputs["input_ids"].cpu().tolist(),
                    expected_context + ([111, 222] if overlap else [0, 0]),
                )
                self.assertEqual(
                    inputs["position_ids"].view(-1).cpu().tolist(),
                    expected_context + ([20, 30] if overlap else [19, 29]),
                )
                if mixed:
                    self.assertEqual(inputs["context_requests"], [context])
                    self.assertEqual(metadata.seq_lens.tolist(), [1128, 1, 1])
                    self.assertEqual(context.context_current_position, 4000)
                    self.assertEqual(context.context_chunk_size, 1000)
                    self.assertEqual(context.cached_tokens, 4000)
                    if not overlap:
                        self.assertEqual(
                            list(metadata.kv_cache_params.num_cached_tokens_per_seq),
                            [3872, 19, 29],
                        )
                else:
                    self.assertNotIn("context_requests", inputs)
                # GPU sampling is one step ahead of CPU token append.
                self.assertEqual(
                    [r.max_beam_num_tokens for r in scheduled.generation_requests], [20, 30]
                )

    def test_item_scheduled_chunk_embedding_is_not_retained(self) -> None:
        """The per-forward item-scheduler payload must not replace the
        request's own multimodal data, or each chunked prefill would keep its
        last chunk's joined embedding rows until prefill completes. Attached
        embeddings have no encoder state but are sliced the same way."""
        for attached in (False, True):
            with self.subTest(attached=attached):
                self._check_chunk_embedding_is_not_retained(attached)

    def test_attached_embedding_is_sliced_without_item_scheduling(self) -> None:
        """Without the item scheduler (disable_mm_encoder, an unsupported model
        or PP), a model with the chunk-aware gather still gets only the
        forward's rows of an attachment, unless it opts out; other models get
        it whole."""
        for chunk_aware, opts_in in ((True, True), (True, False), (False, True)):
            with self.subTest(chunk_aware=chunk_aware, opts_in=opts_in):
                (preparer, _) = self.enterContext(input_preparer_and_kv_cache())
                preparer._mm_item_scheduler = None
                preparer._slices_attached_embeddings = chunk_aware
                preparer.model.slices_attached_embeddings = opts_in
                attachment = torch.arange(6, dtype=torch.float16).reshape(3, 2)
                request = _create_request_with_tokens([11, 22, 33, 44], 1)
                request.py_multimodal_data = {
                    "multimodal_embedding": attachment,
                    "multimodal_embed_mask_cumsum": torch.tensor([0, 1, 2, 3]),
                }
                runtime = MultimodalRuntimeData(
                    embed_mask_cumsum=request.py_multimodal_data["multimodal_embed_mask_cumsum"],
                    past_seen_token_num=2,
                    chunk_end_pos=4,
                )

                multimodal_data = preparer._build_multimodal_data_for_llm(request, runtime)

                if chunk_aware and opts_in:
                    torch.testing.assert_close(
                        multimodal_data["multimodal_embedding"], attachment[1:3]
                    )
                    self.assertTrue(multimodal_data["multimodal_embedding_is_chunk"])
                    self.assertIs(request.py_multimodal_data["multimodal_embedding"], attachment)
                else:
                    self.assertIs(multimodal_data, request.py_multimodal_data)

    def test_compiled_mixin_model_slices_attached_embedding(self) -> None:
        """Whole-model torch.compile keeps a mixin model's attachment slicing."""

        class MixinModel(MultimodalModelMixin, DummyModel):
            pass

        model = torch.compile(MixinModel(torch.float16), backend="eager")
        (preparer, _) = self.enterContext(input_preparer_and_kv_cache(model=model))
        preparer._mm_item_scheduler = None
        attachment = torch.arange(6, dtype=torch.float16).reshape(3, 2)
        request = _create_request_with_tokens([11, 22, 33, 44], 1)
        request.py_multimodal_data = {
            "multimodal_embedding": attachment,
            "multimodal_embed_mask_cumsum": torch.tensor([0, 1, 2, 3]),
        }
        runtime = MultimodalRuntimeData(
            embed_mask_cumsum=request.py_multimodal_data["multimodal_embed_mask_cumsum"],
            past_seen_token_num=2,
            chunk_end_pos=4,
        )

        multimodal_data = preparer._build_multimodal_data_for_llm(request, runtime)

        torch.testing.assert_close(multimodal_data["multimodal_embedding"], attachment[1:3])

    def _check_chunk_embedding_is_not_retained(self, attached: bool) -> None:
        (preparer, kv_cache_manager) = self.enterContext(input_preparer_and_kv_cache())
        preparer.model.config.vocab_size = 100
        attn_metadata = AttentionMetadata(
            max_num_requests=4, max_num_tokens=32, kv_cache_manager=kv_cache_manager
        )
        attn_metadata.is_cuda_graph = False

        context = _create_request_with_tokens([11, 22, 33, 44], 1)
        context.context_chunk_size = 2
        context.py_seq_slot = 0
        context.py_mm_encoder_state = None if attached else object()
        multimodal_data = {
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                [("image", 0)], output_embedding_lengths=[2]
            )
        }
        context.py_multimodal_data = multimodal_data
        preparer._mm_item_scheduler = Mock()
        preparer._mm_item_scheduler.build_multimodal_data_for_llm.return_value = {
            "multimodal_embedding": torch.ones((2, 1), dtype=torch.float16),
            "multimodal_embedding_is_chunk": True,
        }
        scheduled_requests = ScheduledRequests()
        scheduled_requests.context_requests_chunking = [context]

        preparer.prepare_inputs(
            scheduled_requests=scheduled_requests,
            kv_cache_manager=kv_cache_manager,
            attn_metadata=attn_metadata,
            enable_spec_decode=False,
            runtime_draft_len=0,
            is_dummy=False,
        )

        preparer._mm_item_scheduler.build_multimodal_data_for_llm.assert_called_once()
        self.assertIs(context.py_multimodal_data, multimodal_data)
        self.assertNotIn("multimodal_embedding", multimodal_data)

    def test_device_window_prologue_flushes_open_copy_plan_pack(self) -> None:
        """``_apply_device_window_prologue`` must barrier any open ``device_copy`` pack before
        reading or overwriting staged input / KV-length buffers so ``CHECK_MODE`` passes and a
        later ``device_copy.flush()`` cannot overwrite the device-selected windows."""
        from unittest.mock import patch

        from tensorrt_llm._torch.pyexecutor import device_copy
        from tensorrt_llm._torch.pyexecutor.device_copy import CopyPlan, CopySite, DeviceCopier
        from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs import (
            DecoderInputPreparer,
        )
        from tensorrt_llm._torch.speculative import dspark_select

        if not torch.cuda.is_available():
            self.skipTest("needs CUDA")

        dev = torch.device("cuda")
        preparer = object.__new__(DecoderInputPreparer)
        preparer._dspark_device_budget = 2
        preparer._dspark_prev_covers_batch = True
        preparer._dspark_last_padded_bs = 2
        preparer._dspark_last_num_real = 2
        preparer._config = SimpleNamespace(use_mrope=False, enable_attention_dp=False)
        preparer.mapping = SimpleNamespace(tp_size=1)
        preparer.cuda_graph_runner = SimpleNamespace(
            agreed_ragged_bucket=4, ragged_pad_verify_len=1
        )
        worker = SimpleNamespace(
            verify_planner=SimpleNamespace(
                cfg=SimpleNamespace(min_verify_len=0), apply_calibration=False
            ),
            staged_confidence_buffer=lambda: torch.zeros((2, 2), device=dev),
            batch_slot_view=lambda n: torch.arange(n, dtype=torch.int32, device=dev),
            verified_draft_seq_cuda=lambda: None,
            confidence_stamp_buffer=lambda: None,
        )
        preparer._get_spec_worker = lambda: worker
        preparer._buffers = SimpleNamespace(
            ragged_verify_lens_cuda=torch.tensor([2, 2], dtype=torch.int32, device=dev),
            ragged_qo_indptr_cuda=torch.tensor([0, 2, 4], dtype=torch.int32, device=dev),
            position_ids_cuda=torch.full((4,), -1, dtype=torch.int32, device=dev),
            input_ids_cuda=torch.full((4,), -1, dtype=torch.int32, device=dev),
            draft_tokens_cuda=torch.full((4,), -1, dtype=torch.int32, device=dev),
            previous_batch_indices_cuda=torch.tensor([0, 1], dtype=torch.int32, device=dev),
            previous_pos_indices_cuda=torch.zeros((4,), dtype=torch.int32, device=dev),
            previous_pos_id_offsets_cuda=torch.zeros((4,), dtype=torch.int32, device=dev),
            previous_kv_lens_offsets_cuda=torch.zeros((2,), dtype=torch.int32, device=dev),
        )

        applied_layout = []
        attn_metadata = SimpleNamespace(
            num_contexts=0,
            kv_lens_cuda=torch.full((2,), -1, dtype=torch.int32, device=dev),
            apply_device_ragged_layout=lambda v, r, k: applied_layout.append(v.tolist()),
        )
        spec_metadata = SimpleNamespace(remap_expanded_sampling_params=lambda req_idx, bucket: None)
        new_tensors = SimpleNamespace(
            new_tokens=torch.tensor([[11, 22], [12, 23], [13, 24]], dtype=torch.int32, device=dev),
            new_tokens_lens=torch.tensor([1, 2], dtype=torch.int32, device=dev),
            next_draft_tokens=torch.tensor([[101, 102], [201, 202]], dtype=torch.int32, device=dev),
        )
        fake_result = SimpleNamespace(
            verify_lens=torch.tensor([3, 1], dtype=torch.int32, device=dev),
            qo_indptr=torch.tensor([0, 3, 4], dtype=torch.int32, device=dev),
            req_idx=torch.tensor([0, 0, 0, 1], dtype=torch.long, device=dev),
            kv_correction=torch.zeros((4,), dtype=torch.int32, device=dev),
        )

        plan = CopyPlan(
            merge={
                CopySite.INPUT_IDS,
                CopySite.INPUT_DRAFT_TOKENS,
                CopySite.INPUT_POSITION_IDS,
                CopySite.ATTN_KV_LENS,
            },
            parallel_scatter=True,
        )
        with (
            patch.object(device_copy, "CHECK_MODE", True),
            patch.object(dspark_select, "select_windows_device", return_value=fake_result),
            patch.object(
                dspark_select,
                "gather_packed_draft_tokens",
                return_value=torch.tensor([101, 102], dtype=torch.int32, device=dev),
            ),
        ):
            copier = DeviceCopier(plan, dev)
            with device_copy.active(copier):
                copier.begin()
                device_copy.copy(
                    CopySite.INPUT_POSITION_IDS,
                    preparer._buffers.position_ids_cuda[:4],
                    torch.tensor([10, 11, 20, 21], dtype=torch.int32),
                )
                device_copy.copy(
                    CopySite.ATTN_KV_LENS,
                    attn_metadata.kv_lens_cuda[:2],
                    torch.tensor([14, 24], dtype=torch.int32),
                )
                self.assertEqual(len(copier._pack.h2d), 2)
                ok = preparer._apply_device_window_prologue(
                    {"spec_metadata": spec_metadata, "attn_metadata": attn_metadata},
                    new_tensors,
                )
                self.assertTrue(ok)
                self.assertEqual(len(copier._pack.h2d), 0)
                self.assertTrue(device_copy.is_open())
                copier.flush()
                torch.cuda.synchronize()

        self.assertEqual(applied_layout, [[3, 1]])
        # past_seen=[10, 20] + offsets [0, 1, 2, 0] -> [10, 11, 12, 20]; flush did not overwrite.
        self.assertEqual(preparer._buffers.position_ids_cuda[:4].tolist(), [10, 11, 12, 20])
        # kv_lens=[14, 24] + 2 * ([3, 1] - [2, 2]) = [16, 22].
        self.assertEqual(attn_metadata.kv_lens_cuda[:2].tolist(), [16, 22])

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_idle_attention_dp_input_ids_stages_cleanly_with_copy_plan(self) -> None:
        """An idle attention-DP rank clears unwritten_input_id_rows before staging INPUT_IDS.

        Staging INPUT_IDS into an open pack stays consistent with _zero_fill_row_spans and
        device_copy.CHECK_MODE.
        """
        from tensorrt_llm._torch.pyexecutor import device_copy
        from tensorrt_llm._torch.pyexecutor.device_copy import CopyPlan, CopySite, DeviceCopier

        dev = torch.device("cuda")
        preparer = object.__new__(DecoderInputPreparer)
        preparer._config = SimpleNamespace(
            max_num_tokens=8,
            is_spec_decode=False,
            disable_overlap_scheduler=True,
        )
        preparer._spec_overlap_staging = False
        preparer._step_input_gather = None
        preparer._dspark_trims_submitted_tokens = False
        preparer.runtime_hooks = SimpleNamespace(spec_step_fold=None)
        preparer._buffers = SimpleNamespace(
            input_ids_cuda=torch.full((4,), 99, dtype=torch.int32, device=dev),
        )
        host = SimpleNamespace(
            ctx_slot=None,
            lists=SimpleNamespace(
                input_ids=[],
                draft_tokens=[],
                position_ids=[0, 0, 0],
                draft_lens=[],
                previous_batch_indices=[],
                extend_requests=[],
                extend_dummy_requests=[],
                unwritten_input_id_rows=[(1, 3)],
            ),
            num_tokens=0,
            total_num_tokens=0,
            previous_batch_len=0,
        )
        scheduled = SimpleNamespace(
            is_attention_dp_phase_idle=True,
            num_context_requests=0,
        )
        plan = CopyPlan(merge={CopySite.INPUT_IDS}, parallel_scatter=True)
        with patch.object(device_copy, "CHECK_MODE", True):
            copier = DeviceCopier(plan, dev)
            with device_copy.active(copier):
                copier.begin()
                preparer._copy_token_ids_to_device(
                    host,
                    scheduled,
                    None,
                    None,
                    None,
                    0,
                    attn_metadata=SimpleNamespace(is_cuda_graph=False),
                    enable_spec_decode=False,
                )
                self.assertEqual(host.lists.unwritten_input_id_rows, [])
                self.assertEqual(len(copier._pack.h2d), 1)
                copier.flush()
                torch.cuda.synchronize()

        self.assertEqual(preparer._buffers.input_ids_cuda[:3].tolist(), [1, 1, 1])
