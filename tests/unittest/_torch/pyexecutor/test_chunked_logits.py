# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Unit tests for chunked logits functionality in TensorRT-LLM.

This module tests the chunked logits storage system that provides memory-efficient
logits handling through device-side fragments and batched host transfers.
"""

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.context_logits_plan import (
    FULL_CONTEXT_LOGITS_KEY, ContextLogitsPlan)
from tensorrt_llm._torch.pyexecutor.handle_logits import HandleLogits
from tensorrt_llm._torch.pyexecutor.llm_request import (LlmRequest,
                                                        LogitsStorage, PyResult)
from tensorrt_llm.bindings import SamplingConfig


# Test fixtures
@pytest.fixture
def sample_logits():
    """Generate sample logits for testing"""
    return torch.randn(1, 1, 1000, device='cuda')


class TestLogitsStorage:
    """Unit tests for LogitsStorage class"""

    def test_initialization_chunked_mode(self):
        """Test LogitsStorage initialization in chunked mode"""
        storage = LogitsStorage(seq_length=10,
                                use_chunked_generation_logits=True,
                                chunk_size=4)

        assert storage.use_chunked_generation_logits is True
        assert storage.chunk_size == 4
        assert hasattr(storage, '_device_fragments')
        assert hasattr(storage, '_current_position')
        assert storage._device_fragments == []
        assert storage._current_position == 0

    def test_append_chunked_mode_streaming(self, sample_logits):
        """Test append behavior in chunked streaming mode"""
        storage = LogitsStorage(seq_length=10,
                                use_chunked_generation_logits=True,
                                chunk_size=1)
        storage.append(sample_logits)

        # Should transfer immediately in streaming mode
        assert len(storage._device_fragments) == 0
        assert storage._current_position == 1

    def test_append_chunked_mode_non_streaming(self, sample_logits):
        """Test append behavior in chunked non-streaming mode"""
        storage = LogitsStorage(seq_length=10,
                                use_chunked_generation_logits=True,
                                chunk_size=2)

        # Add first fragment
        storage.append(sample_logits)
        assert len(storage._device_fragments) == 1

        # Add second fragment - should trigger transfer
        storage.append(sample_logits)
        assert len(storage._device_fragments) == 0
        assert storage._current_position == 2

    def test_finalize_chunked_transfer_chunked_mode(self, sample_logits):
        """Test finalize_chunked_transfer in chunked mode"""
        storage = LogitsStorage(seq_length=10,
                                use_chunked_generation_logits=True,
                                chunk_size=5)
        storage.append(sample_logits)

        # Should have fragment pending
        assert len(storage._device_fragments) == 1

        storage.finalize_chunked_transfer()

        # Should transfer remaining fragments
        assert len(storage._device_fragments) == 0

    def test_finalize_chunked_transfer_non_chunked_mode(self):
        """Test finalize_chunked_transfer in non-chunked mode (should be no-op)"""
        storage = LogitsStorage(seq_length=10,
                                use_chunked_generation_logits=False)

        # Should not raise any errors
        storage.finalize_chunked_transfer()


class TestPyResult:
    """Unit tests for PyResult class"""

    def test_initialization(self):
        """Test PyResult initialization"""
        result = PyResult(prompt_len=5,
                          max_new_tokens=10,
                          use_device_memory=True,
                          streaming=False,
                          return_log_probs=True,
                          return_context_logits=True,
                          return_generation_logits=True,
                          exclude_last_generation_logits=False,
                          use_chunked_generation_logits=True,
                          chunk_size=4)

        assert result._streaming is False
        assert result._context_logits is not None
        assert result._generation_logits is not None
        assert result._log_probs is not None
        assert result._mm_embeddings is None

    def test_append_logits_no_storage(self, sample_logits):
        """Test append methods when storage is not enabled"""
        result = PyResult(prompt_len=5,
                          max_new_tokens=10,
                          return_context_logits=False,
                          return_generation_logits=False)

        # Should not raise errors
        result.append_context_logits(sample_logits)
        result.append_generation_logits(sample_logits)

    def test_transfer_remaining_device_logits(self, sample_logits):
        """Test transfer_remaining_device_logits method"""
        result = PyResult(prompt_len=5,
                          max_new_tokens=10,
                          return_generation_logits=True,
                          use_chunked_generation_logits=True)

        result.append_generation_logits(sample_logits)
        result.transfer_remaining_device_logits()

        # Should not raise errors

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_get_diff_moves_encoder_output_to_cpu(self):
        """Test get_diff normalizes encoder_output for cross-rank sync."""
        result = PyResult(prompt_len=5, max_new_tokens=10)
        encoder_output = torch.arange(6, dtype=torch.float32,
                                      device="cuda").reshape(2, 3)

        result.set_encoder_output(encoder_output)
        diff = result.get_diff()

        assert diff.encoder_output is not None
        assert diff.encoder_output.device.type == "cpu"
        assert result.encoder_output is encoder_output
        torch.testing.assert_close(diff.encoder_output, encoder_output.cpu())


@pytest.mark.cpu_only
@pytest.mark.usefixtures("host_completion_mode")
@pytest.mark.parametrize("consumer", ["property", "diff", "snapshot", "drop"])
def test_pending_context_logits_host_copy(monkeypatch: pytest.MonkeyPatch,
                                          consumer: str) -> None:

    class DeviceRows(torch.Tensor):

        @property
        def is_cuda(self) -> bool:
            return True

    pending = []
    original_copy = torch.Tensor.copy_

    def defer_copy(destination: torch.Tensor, source: torch.Tensor, *,
                   non_blocking: bool) -> None:
        assert isinstance(source, DeviceRows)
        assert non_blocking
        pending.append((destination, source.as_subclass(torch.Tensor)))

    created = []

    class CopyEvent:
        recorded = False

        def __init__(self, **flags: bool) -> None:
            created.append(flags)

        def record(self) -> None:
            assert len(pending) == 1
            self.recorded = True

        def synchronize(self) -> None:
            assert self.recorded
            destination, source = pending.pop()
            original_copy(destination, source)

    monkeypatch.setattr(torch.Tensor, "copy_", defer_copy)
    monkeypatch.setattr(torch.cuda, "Event", CopyEvent)
    expected = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    result = PyResult(prompt_len=2,
                      max_new_tokens=1,
                      use_device_memory=False,
                      return_context_logits=True)
    result.append_context_logits(expected.as_subclass(DeviceRows),
                                 retain_owned=True)
    assert len(pending) == 1
    assert result._context_logits_copy_event is not None
    # The host waits on this copy, so the event blocks (the "result" kind).
    assert created == [{"blocking": True}]
    diff_entry, = result.diff.context_logits_list
    assert diff_entry.data_ptr() != expected.data_ptr()

    if consumer == "property":
        actual = result.context_logits
    elif consumer == "diff":
        actual, = result.get_diff().context_logits_list
    elif consumer == "snapshot":
        snapshot = result.snapshot(beam_width=1)
        assert snapshot._context_logits_copy_event is None
        actual = snapshot.context_logits
    else:
        result.drop_context_logits()
        assert result.context_logits is None
        assert not result.diff.context_logits_list
        actual = None

    assert not pending
    assert result._context_logits_copy_event is None
    if consumer != "drop":
        torch.testing.assert_close(actual, expected)
        assert actual.data_ptr() == diff_entry.data_ptr()


@pytest.mark.cpu_only
def test_beam_pause_resets_generation_logits_and_disagg_prepend_skips_diff(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Beam pause replay, PP disagg prepend, chunked publication, and wire streaming."""
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
    from tensorrt_llm.bindings.executor import SamplingConfig

    # 1. Beam search pause with both context and generation logits enabled and
    # cache reuse disabled: replay re-runs prefill from position 0 without
    # overflowing context storage, while dropping stale generation logits and
    # keeping existing snapshots intact.
    beam_req = LlmRequest(
        request_id=99,
        max_new_tokens=3,
        input_tokens=[1, 2, 3, 4],
        sampling_config=SamplingConfig(beam_width=2),
        is_streaming=False,
        return_context_logits=True,
        return_generation_logits=True,
        return_logits_device_memory=False,
        use_chunked_generation_logits=True,
        logits_chunk_size=2,
    )
    beam_res = beam_req.py_result
    ctx_orig = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    beam_res.append_context_logits(ctx_orig[:2])
    beam_res.append_context_logits(ctx_orig[2:])
    beam_res.append_generation_logits(torch.full((1, 2, 4), 7.0))
    beam_res.append_generation_logits(torch.full((1, 2, 4), 8.0))
    snap = beam_res.snapshot(beam_width=2)
    beam_req.pause(16)
    assert beam_res.diff.generation_logits_list == []
    # Replaying the full prompt (cache reuse disabled) skips already-stored context rows.
    beam_res.append_context_logits(ctx_orig + 100.0)
    assert beam_res.context_logits is not None
    torch.testing.assert_close(beam_res.context_logits, ctx_orig)
    # Replaying max_new_tokens=3 rows after pause succeeds without overflow or overwriting snapshots.
    for i in range(3):
        beam_res.append_generation_logits(torch.full((1, 2, 4), float(i)))
    snap_logits = snap.generation_logits
    assert snap_logits is not None and snap_logits.shape == (2, 2, 4)
    expected_snap = torch.cat(
        [torch.full((1, 2, 4), 7.0),
         torch.full((1, 2, 4), 8.0)], dim=0).transpose(0, 1)
    torch.testing.assert_close(snap_logits, expected_snap)
    stored = beam_res.generation_logits
    assert stored is not None and stored.shape == (2, 3, 4)
    expected_replay = torch.cat(
        [torch.full((1, 2, 4), float(i)) for i in range(3)],
        dim=0).transpose(0, 1)
    torch.testing.assert_close(stored, expected_replay)

    # 2. Disagg PP>1 non-streaming with default chunk_size=8 and no manual flush:
    # receiving rank 0 keeps the prepended row on CPU (no CUDA/CPU mismatch on
    # torch.cat when 8 rows flush), and a 3-token response publishes all 3 rows.
    rank0 = PyResult(prompt_len=4,
                     max_new_tokens=10,
                     use_device_memory=True,
                     streaming=False,
                     return_generation_logits=True,
                     use_chunked_generation_logits=True,
                     chunk_size=8)
    last_rank = PyResult(prompt_len=4,
                         max_new_tokens=10,
                         use_device_memory=True,
                         streaming=False,
                         return_generation_logits=True,
                         use_chunked_generation_logits=True,
                         chunk_size=8)
    first_rows = [
        torch.full((1, 1, 4), 10.0),
        torch.full((1, 1, 4), 20.0),
        torch.full((1, 1, 4), 30.0),
    ]
    # Multiple context sequences (n > 1 / best_of > 1): each beam-1 generation
    # sequence prepends only entry 0 so total stored rows stay within max_tokens.
    disagg_params = SimpleNamespace(first_gen_log_probs=None,
                                    first_gen_logits=first_rows)
    exe_rank0 = object.__new__(PyExecutor)
    exe_rank0.device_id = 0
    exe_rank0.dist = SimpleNamespace(pp_size=2, is_last_pp_rank=False)
    req_rank0 = SimpleNamespace(py_request_id=1,
                                streaming=False,
                                py_use_chunked_generation_logits=True,
                                py_disaggregated_params=disagg_params,
                                py_result=rank0)
    # Default logits_device=None must pick CPU on receiving PP rank 0.
    PyExecutor._maybe_prepend_logprobs_and_logits(exe_rank0,
                                                  req_rank0,
                                                  beam_width=1)
    exe_last = object.__new__(PyExecutor)
    exe_last.device_id = 0
    exe_last.dist = SimpleNamespace(pp_size=2, is_last_pp_rank=True)
    req_last = SimpleNamespace(py_request_id=1,
                               streaming=False,
                               py_use_chunked_generation_logits=True,
                               py_disaggregated_params=disagg_params,
                               py_result=last_rank)
    PyExecutor._maybe_prepend_logprobs_and_logits(
        exe_last, req_last, beam_width=1, logits_device=torch.device("cpu"))
    assert last_rank.diff.generation_logits_list == []
    # Simulate 2 generated decode steps on last rank relayed to rank 0 (3 tokens < chunk_size=8).
    for val in (11.0, 12.0):
        last_rank.append_generation_logits(torch.full((1, 1, 4), val))
        rank0.apply_diff(last_rank.get_diff())
        last_rank.reset_diff()
    # Snapshot and publish on rank 0 without any manual transfer_remaining_device_logits().
    rank0_snap = rank0.snapshot(beam_width=1)
    published = rank0_snap.generation_logits
    assert published is not None and published.shape == (1, 3, 4)
    torch.testing.assert_close(published[0, :, 0],
                               torch.tensor([10.0, 11.0, 12.0]))
    # Continue to 8 total rows on rank 0 so chunk transfer executes torch.cat cleanly on CPU.
    for val in range(13, 18):
        last_rank.append_generation_logits(torch.full((1, 1, 4), float(val)))
        rank0.apply_diff(last_rank.get_diff())
        last_rank.reset_diff()
    rank0_all = rank0.snapshot(beam_width=1).generation_logits
    assert rank0_all is not None and rank0_all.shape == (1, 8, 4)
    torch.testing.assert_close(rank0_all[0, :, 0],
                               torch.arange(10.0, 18.0, dtype=torch.float32))

    # Streaming chunked disagg prepend keeps first row on host by default (logits_device=None).
    stream_res = PyResult(prompt_len=4,
                          max_new_tokens=3,
                          use_device_memory=True,
                          streaming=True,
                          return_generation_logits=True,
                          use_chunked_generation_logits=True,
                          chunk_size=1)
    stream_req = SimpleNamespace(py_request_id=2,
                                 streaming=True,
                                 py_use_chunked_generation_logits=True,
                                 py_disaggregated_params=disagg_params,
                                 py_result=stream_res)
    PyExecutor._maybe_prepend_logprobs_and_logits(exe_last,
                                                  stream_req,
                                                  beam_width=1)
    assert stream_res.get_latest_logits_unexcluded() is not None
    assert stream_res._generation_logits._copy_event is None

    # 3. Multi-chunk host-fallback context logits: get_diff clones partial views so PP pickling
    # relays only each chunk's storage rather than the full prompt buffer.
    ctx_res = PyResult(prompt_len=6,
                       max_new_tokens=1,
                       use_device_memory=False,
                       return_context_logits=True)
    ctx_res.append_context_logits(torch.full((2, 4), 1.0), retain_owned=True)
    diff1 = ctx_res.get_diff()
    (chunk1, ) = diff1.context_logits_list
    assert chunk1.shape == (2, 4)
    assert chunk1.untyped_storage().nbytes() == chunk1.nbytes
    ctx_res.reset_diff()
    ctx_res.append_context_logits(torch.full((4, 4), 2.0), retain_owned=True)
    diff2 = ctx_res.get_diff()
    (chunk2, ) = diff2.context_logits_list
    assert chunk2.shape == (4, 4)
    assert chunk2.untyped_storage().nbytes() == chunk2.nbytes

    # 4. Non-streaming beam search: GenerationResultBase._handle_response reads
    # generation_logits once per response (including when it is None) so all beams
    # share one joined storage and never repeat property lookups.
    from tensorrt_llm.bindings import executor as tllm
    from tensorrt_llm.llmapi.engine_client.result import GenerationResultBase
    from tensorrt_llm.sampling_params import SamplingParams

    multi_chunk_res = PyResult(prompt_len=2,
                               max_new_tokens=10,
                               use_device_memory=False,
                               return_generation_logits=True,
                               use_chunked_generation_logits=True,
                               chunk_size=8)
    for step in range(10):
        row = torch.stack([
            torch.full((4, ), float(step)),
            torch.full((4, ), float(step + 100)),
        ]).unsqueeze(0)
        multi_chunk_res.append_generation_logits(row)
    multi_chunk_res.transfer_remaining_device_logits()
    assert len(multi_chunk_res._generation_logits._host_chunks) == 2

    class _BeamResponseResult:
        is_final = True
        context_phase_params = None
        decoding_iter = 10
        cached_tokens = 0
        avg_decoded_tokens_per_iter = 1.0
        finish_reasons = [tllm.FinishReason.LENGTH, tllm.FinishReason.LENGTH]
        output_token_ids = [list(range(10)), list(range(10, 20))]
        request_perf_metrics = None
        sequence_index = 0
        cum_log_probs = None
        log_probs = None
        per_pos_drafted = None
        per_pos_accepted = None
        spec_dec_totals = None
        additional_context_outputs = None
        additional_generation_outputs = None
        time_breakdown_metrics = None
        context_logits = None

        def __init__(self, source: PyResult | None) -> None:
            self._source = source
            self.logits_reads = 0

        @property
        def generation_logits(self) -> torch.Tensor | None:
            self.logits_reads += 1
            return None if self._source is None else self._source.generation_logits

    gen_result = GenerationResultBase(
        id=42,
        sampling_params=SamplingParams(use_beam_search=True,
                                       best_of=2,
                                       n=2,
                                       max_tokens=10,
                                       return_generation_logits=True),
    )
    beam_result = _BeamResponseResult(multi_chunk_res)
    gen_result._handle_response(
        SimpleNamespace(has_error=lambda: False, result=beam_result))
    assert beam_result.logits_reads == 1
    beam0_logits = gen_result.outputs[0].generation_logits
    beam1_logits = gen_result.outputs[1].generation_logits
    assert beam0_logits is not None and beam1_logits is not None
    assert beam0_logits.shape == (10, 4) and beam1_logits.shape == (10, 4)
    assert beam0_logits.untyped_storage().data_ptr(
    ) == beam1_logits.untyped_storage().data_ptr()

    none_beam_result = _BeamResponseResult(None)
    gen_result_none = GenerationResultBase(
        id=43,
        sampling_params=SamplingParams(use_beam_search=True,
                                       best_of=2,
                                       n=2,
                                       max_tokens=10),
    )
    gen_result_none._handle_response(
        SimpleNamespace(has_error=lambda: False, result=none_beam_result))
    assert none_beam_result.logits_reads == 1

    # 5. ZMQ wire encoding writes multi-chunk generation_logits directly into the
    # wire payload (SHM and inline) without concatenating a full intermediate tensor.
    from tensorrt_llm.contracts.engine.v1 import bindings as pb
    from tensorrt_llm.executor.zmq_wire import codec as zmq_codec

    chunks = multi_chunk_res.generation_logits_chunks
    assert chunks is not None and len(chunks) == 2
    expected_wire = multi_chunk_res.generation_logits
    assert expected_wire is not None
    with monkeypatch.context() as mp:

        def forbid_cat(*_args: Any, **_kwargs: Any) -> torch.Tensor:
            raise AssertionError("wire chunk encoding must not call torch.cat")

        mp.setattr(torch, "cat", forbid_cat)
        shm_ref = zmq_codec.encode_generation_logits_chunks_ref(
            chunks,
            delivery_pref=(pb.common_pb2.TENSOR_DELIVERY_SHM, ),
            max_inline_bytes=0,
        )
        inline_ref = zmq_codec.encode_generation_logits_chunks_ref(
            chunks,
            delivery_pref=(pb.common_pb2.TENSOR_DELIVERY_INLINE, ),
            max_inline_bytes=1024 * 1024,
        )
    decoded_shm = zmq_codec.decode_tensor_ref(shm_ref, unlink_shm=True)
    decoded_inline = zmq_codec.decode_tensor_ref(inline_ref)
    torch.testing.assert_close(decoded_shm, expected_wire)
    torch.testing.assert_close(decoded_inline, expected_wire)


@pytest.mark.cpu_only
@pytest.mark.parametrize("path", [
    "direct_context", "handle_logits_full", "handle_logits_direct",
    "store_full_logits", "generation_non_chunked"
])
def test_logits_storage_init_oom_falls_back_to_cpu(
        monkeypatch: pytest.MonkeyPatch, path: str) -> None:
    """Bypassing ContextLogitsPlan.prepare still falls back to host RAM on CUDA OOM."""
    original_empty = torch.empty
    cuda_attempts: list[tuple[int, ...]] = []
    pinned_requests: list[bool] = []

    def fail_cuda_storage(shape: tuple[int, ...], *args: Any,
                          **kwargs: Any) -> torch.Tensor:
        device = torch.device(kwargs.get("device", "cpu"))
        if device.type == "cuda":
            cuda_attempts.append(tuple(shape))
            raise torch.OutOfMemoryError("injected CUDA OOM in _init")
        pinned_requests.append(bool(kwargs.get("pin_memory", False)))
        return original_empty(shape, *args, **kwargs)

    monkeypatch.setattr(torch, "empty", fail_cuda_storage)

    if path == "generation_non_chunked":
        expected = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
        result = PyResult(prompt_len=3,
                          max_new_tokens=4,
                          use_device_memory=True,
                          return_generation_logits=True,
                          use_chunked_generation_logits=False)
        result.append_generation_logits(expected[:1])
        result.append_generation_logits(expected[1:])
        assert cuda_attempts == [(4, 2, 3)]
        assert pinned_requests == [False]
        actual = result.generation_logits
        assert actual is not None and actual.device.type == "cpu"
        torch.testing.assert_close(actual, expected.transpose(0, 1))
        return

    expected = torch.arange(15, dtype=torch.float32).reshape(5, 3)
    result = PyResult(prompt_len=5,
                      max_new_tokens=2,
                      use_device_memory=True,
                      return_context_logits=True)
    request = SimpleNamespace(
        request_id=7,
        prepopulated_prompt_len=0,
        context_chunk_size=5,
        context_current_position=0,
        py_prompt_len=5,
        py_return_context_logits=True,
        py_context_logits_explicit=True,
        py_prompt_logprobs=None,
        py_return_generation_logits=False,
        py_use_chunked_generation_logits=False,
        is_last_context_chunk=True,
        py_result=result,
    )

    if path == "direct_context":
        result.append_context_logits(expected[:2])
        result.append_context_logits(expected[2:])
    elif path == "handle_logits_full":
        HandleLogits()([request], [],
                       expected[-1:],
                       1, [0, 1],
                       context_logits_handled=True,
                       full_context_logits=expected)
    elif path == "handle_logits_direct":
        HandleLogits()([request], [],
                       expected,
                       1, [0, 5],
                       context_logits_handled=False)
    else:
        plan = ContextLogitsPlan(SimpleNamespace(context_requests=[request]),
                                 project_in_forward=False)
        sampling = plan.store_full_logits(expected)
        torch.testing.assert_close(sampling, expected[-1:])

    assert cuda_attempts == [(5, 1, 3)]
    assert pinned_requests == [False]
    actual = result.context_logits
    assert actual is not None and actual.device.type == "cpu"
    assert not actual.is_pinned()
    torch.testing.assert_close(actual, expected)
    assert result.context_logits_on_cpu is True
    diff = result.get_diff()
    assert diff.context_logits_on_cpu is True
    if path in ("handle_logits_full", "handle_logits_direct",
                "store_full_logits"):
        (diff_logits, ) = diff.context_logits_list
        assert diff_logits.data_ptr() == actual.data_ptr()


@pytest.mark.cpu_only
def test_logits_storage_init_re_raises_oom_without_cpu_fallback(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Direct LogitsStorage without cpu_fallback keeps raising CUDA OOM."""
    original_empty = torch.empty

    def fail_cuda(shape: tuple[int, ...], *args: Any,
                  **kwargs: Any) -> torch.Tensor:
        if torch.device(kwargs.get("device", "cpu")).type == "cuda":
            raise torch.OutOfMemoryError("injected CUDA OOM")
        return original_empty(shape, *args, **kwargs)

    monkeypatch.setattr(torch, "empty", fail_cuda)
    storage = LogitsStorage(seq_length=4,
                            use_device_memory=True,
                            use_chunked_generation_logits=False)
    with pytest.raises(torch.OutOfMemoryError):
        storage.append(torch.ones(2, 1, 3))
    # Failed _init must not leave partial metadata behind.
    assert storage._storage is None
    assert storage.beam_width == -1
    assert storage.vocab_size == -1


@pytest.mark.cpu_only
def test_chunked_storage_grows_lazily_and_falls_back_from_pinned(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Chunked host storage starts at chunk_size, doubles on demand, and degrades from pinned."""
    import tensorrt_llm._torch.pyexecutor.llm_request as llm_request_mod

    monkeypatch.setattr(llm_request_mod, "prefer_pinned", lambda: True)
    original_empty = torch.empty
    alloc_shapes: list[tuple[tuple[int, ...], bool]] = []

    def fail_pinned_empty(shape: tuple[int, ...], *args: Any,
                          **kwargs: Any) -> torch.Tensor:
        pin = bool(kwargs.get("pin_memory", False))
        alloc_shapes.append((tuple(shape), pin))
        if pin:
            raise RuntimeError("CUDA error: out of memory (cuMemHostAlloc)")
        return original_empty(shape, *args, **kwargs)

    monkeypatch.setattr(torch, "empty", fail_pinned_empty)
    storage = LogitsStorage(seq_length=20,
                            use_device_memory=True,
                            use_chunked_generation_logits=True,
                            chunk_size=3)
    chunks = [
        torch.full((1, 2, 4), float(i), dtype=torch.float32) for i in range(10)
    ]
    for i, chunk in enumerate(chunks):
        storage.append(chunk)
        if i == 0:
            # First allocation covers only chunk_size=3, not seq_length=20.
            assert storage._storage is not None
            assert storage._storage.shape == (3, 2, 4)
            assert not storage._storage.is_pinned()
    storage.finalize_chunked_transfer()

    # Append-only host chunks grew 3 -> +3 -> +6 (total 12 < 20) without migrating
    # prior rows, and after the initial pinned failure subsequent chunks stayed pageable.
    assert alloc_shapes == [
        ((3, 2, 4), True),
        ((3, 2, 4), False),
        ((3, 2, 4), False),
        ((6, 2, 4), False),
    ]
    assert storage._total_host_capacity == 12
    stored = storage.get(all_logits=True, exclude_last=False)
    assert stored is not None
    torch.testing.assert_close(stored, torch.cat(chunks, dim=0))


@pytest.mark.cpu_only
def test_chunked_storage_re_raises_non_oom_pin_memory_error(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-OOM CUDA runtime errors during pinned allocation must not be swallowed."""
    import tensorrt_llm._torch.pyexecutor.llm_request as llm_request_mod

    monkeypatch.setattr(llm_request_mod, "prefer_pinned", lambda: True)

    def fail_illegal_access(shape: tuple[int, ...], *args: Any,
                            **kwargs: Any) -> torch.Tensor:
        if kwargs.get("pin_memory", False):
            raise RuntimeError(
                "CUDA error: an illegal memory access was encountered")
        raise AssertionError("should not fall back for non-OOM RuntimeError")

    monkeypatch.setattr(torch, "empty", fail_illegal_access)
    storage = LogitsStorage(seq_length=8,
                            use_device_memory=True,
                            use_chunked_generation_logits=True,
                            chunk_size=2)
    with pytest.raises(RuntimeError, match="illegal memory access"):
        storage.append(torch.ones(1, 1, 4))
    assert storage._storage is None
    assert storage.beam_width == -1


@pytest.mark.cpu_only
def test_chunked_storage_overflow_raises_value_error() -> None:
    storage = LogitsStorage(seq_length=3,
                            use_device_memory=True,
                            use_chunked_generation_logits=True,
                            chunk_size=2)
    for i in range(3):
        storage.append(torch.full((1, 1, 4), float(i)))
    assert len(storage._device_fragments) == 1
    with pytest.raises(ValueError, match="LogitsStorage overflow"):
        storage.append(torch.full((1, 1, 4), 3.0))
    # Failed append must not corrupt pending fragments or earlier tokens.
    assert len(storage._device_fragments) == 1
    storage.finalize_chunked_transfer()
    stored = storage.get(all_logits=True, exclude_last=False)
    expected = torch.cat([torch.full((1, 1, 4), float(i)) for i in range(3)],
                         dim=0)
    assert stored is not None and stored.shape == (3, 1, 4)
    torch.testing.assert_close(stored, expected)


@pytest.mark.cpu_only
def test_pooling_completion_retains_owned_context_logits(
        monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.pyexecutor.scheduled_encoder_executor import \
        PoolingCompletion

    original_empty = torch.empty

    def fail_cuda(shape: tuple[int, ...], *args: Any,
                  **kwargs: Any) -> torch.Tensor:
        if torch.device(kwargs.get("device", "cpu")).type == "cuda":
            raise torch.OutOfMemoryError("injected CUDA OOM")
        return original_empty(shape, *args, **kwargs)

    monkeypatch.setattr(torch, "empty", fail_cuda)
    result = PyResult(prompt_len=1,
                      max_new_tokens=1,
                      use_device_memory=True,
                      return_context_logits=True)
    req = SimpleNamespace(py_return_context_logits=True, py_result=result)
    batch_logits = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    PoolingCompletion().store([req], {"logits": batch_logits})
    stored = result.context_logits
    assert stored is not None and stored.device.type == "cpu"
    torch.testing.assert_close(stored, batch_logits[:1])
    (diff_logits, ) = result.get_diff().context_logits_list
    assert diff_logits.data_ptr() == stored.data_ptr()
    assert diff_logits.data_ptr() != batch_logits.data_ptr()


@pytest.mark.cpu_only
def test_sample_async_pops_full_context_logits_before_sampling() -> None:
    """PyExecutor._sample_async drops FULL_CONTEXT_LOGITS_KEY after HandleAdditionalOutputs."""
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    executor = object.__new__(PyExecutor)
    executor._maybe_record_hang_diagnostic_phase = lambda *args, **kwargs: None
    executor.dist = SimpleNamespace(pp_size=1)
    seen_keys: list[set[str]] = []

    def fake_sample_async(scheduled_batch: Any, batch_outputs: dict[str, Any],
                          prefix_sum: list[int]) -> SimpleNamespace:
        seen_keys.append(set(batch_outputs.keys()))
        return SimpleNamespace(sampled=True)

    executor.sampler = SimpleNamespace(
        beam_width=lambda _reqs: 1,
        sample_async=fake_sample_async,
    )
    # 1. With both context and generation logits enabled on pp_size=1, generation
    # diff recording is skipped so the diff does not pin the prefill tensor, and
    # FULL_CONTEXT_LOGITS_KEY is removed before sampler.sample_async.
    result = PyResult(prompt_len=2,
                      max_new_tokens=2,
                      use_device_memory=False,
                      return_context_logits=True,
                      return_generation_logits=True,
                      use_chunked_generation_logits=True,
                      chunk_size=8)
    req = SimpleNamespace(
        request_id=1,
        prepopulated_prompt_len=0,
        context_chunk_size=2,
        context_current_position=0,
        py_prompt_len=2,
        py_return_context_logits=True,
        py_context_logits_explicit=True,
        py_prompt_logprobs=None,
        py_return_generation_logits=True,
        py_use_chunked_generation_logits=True,
        py_additional_outputs=None,
        is_last_context_chunk=True,
        py_result=result,
    )
    scheduled_batch = SimpleNamespace(
        context_requests=[req],
        generation_requests=[],
        all_requests=lambda: [req],
    )
    full_logits = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    batch_outputs: dict[str, Any] = {
        "logits": full_logits[-1:],
        "context_logits_handled": True,
        FULL_CONTEXT_LOGITS_KEY: full_logits,
    }
    sample_state = PyExecutor._sample_async(executor, scheduled_batch,
                                            batch_outputs)
    assert sample_state is not None
    assert FULL_CONTEXT_LOGITS_KEY not in batch_outputs
    assert seen_keys == [{"logits", "context_logits_handled"}]
    assert result.diff.generation_logits_list == []
    torch.testing.assert_close(result.context_logits, full_logits)

    # 2. A custom additional output named FULL_CONTEXT_LOGITS_KEY still reaches
    # HandleAdditionalOutputs even when both logits flags are disabled.
    add_result = PyResult(prompt_len=2,
                          max_new_tokens=1,
                          use_device_memory=False,
                          additional_outputs=[FULL_CONTEXT_LOGITS_KEY])
    add_req = SimpleNamespace(
        request_id=2,
        prepopulated_prompt_len=0,
        context_chunk_size=2,
        context_current_position=0,
        py_prompt_len=2,
        py_return_context_logits=False,
        py_context_logits_explicit=False,
        py_prompt_logprobs=None,
        py_return_generation_logits=False,
        py_use_chunked_generation_logits=False,
        py_additional_outputs=[FULL_CONTEXT_LOGITS_KEY],
        is_last_context_chunk=True,
        py_result=add_result,
    )
    add_batch = SimpleNamespace(
        context_requests=[add_req],
        generation_requests=[],
        all_requests=lambda: [add_req],
    )
    custom_out = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    add_outputs: dict[str, Any] = {
        "logits": custom_out[-1:],
        FULL_CONTEXT_LOGITS_KEY: custom_out,
    }
    add_state = PyExecutor._sample_async(executor, add_batch, add_outputs)
    assert add_state is not None
    assert FULL_CONTEXT_LOGITS_KEY not in add_outputs
    assert add_result.additional_context_outputs is not None
    torch.testing.assert_close(
        add_result.additional_context_outputs[FULL_CONTEXT_LOGITS_KEY],
        custom_out)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_handle_logits_cuda_oom_falls_back_to_cpu_and_syncs_copy(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Real CUDA HandleLogits path falls back to CPU on OOM and syncs D2H copy."""
    original_empty = torch.empty

    def fail_context_storage(shape: tuple[int, ...], *args: Any,
                             **kwargs: Any) -> torch.Tensor:
        if (tuple(shape) == (8, 1, 64)
                and torch.device(kwargs.get("device", "cpu")).type == "cuda"):
            raise torch.OutOfMemoryError("injected CUDA OOM")
        return original_empty(shape, *args, **kwargs)

    monkeypatch.setattr(torch, "empty", fail_context_storage)
    full_logits = torch.randn(8, 64, dtype=torch.float32, device="cuda")
    expected = full_logits.cpu().clone()
    result = PyResult(prompt_len=8,
                      max_new_tokens=2,
                      use_device_memory=True,
                      return_context_logits=True)
    req = SimpleNamespace(
        request_id=11,
        prepopulated_prompt_len=0,
        context_chunk_size=8,
        context_current_position=0,
        py_prompt_len=8,
        py_return_context_logits=True,
        py_context_logits_explicit=True,
        py_prompt_logprobs=None,
        py_return_generation_logits=False,
        py_use_chunked_generation_logits=False,
        is_last_context_chunk=True,
        py_result=result,
    )
    HandleLogits()([req], [],
                   full_logits[-1:],
                   1, [0, 1],
                   context_logits_handled=True,
                   full_context_logits=full_logits)
    assert result._context_logits_copy_event is not None
    # Overwriting or freeing the transient GPU tensor must not corrupt stored logits
    # once synchronized, and diff retains the owned CPU view rather than GPU memory.
    (diff_entry, ) = result.diff.context_logits_list
    assert diff_entry.device.type == "cpu"
    stored = result.context_logits
    assert stored is not None and stored.device.type == "cpu"
    assert not stored.is_pinned()
    assert result._context_logits_copy_event is None
    torch.testing.assert_close(stored, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_chunked_cuda_storage_growth_preserves_earlier_chunks() -> None:
    """Append-only host chunks grow geometrically on CUDA D2H transfers with zero migration copies."""
    storage = LogitsStorage(seq_length=32,
                            use_device_memory=True,
                            use_chunked_generation_logits=True,
                            chunk_size=3)
    expected_chunks = [
        torch.randn(1, 2, 128, dtype=torch.float32, device="cuda")
        for _ in range(11)
    ]
    first_chunk_ptr = None
    for idx, chunk in enumerate(expected_chunks):
        storage.append(chunk)
        if idx == 0:
            assert storage._storage is not None
            assert storage._storage.shape == (3, 2, 128)
            first_chunk_ptr = storage._storage.data_ptr()
    storage.finalize_chunked_transfer()
    torch.cuda.current_stream().synchronize()
    stored = storage.get(all_logits=True, exclude_last=False)
    assert stored is not None
    assert storage._total_host_capacity == 12
    assert [c.shape[0] for _, c in storage._host_chunks] == [3, 3, 6]
    # Earlier chunk storage is never migrated or replaced on growth.
    assert storage._host_chunks[0][1].data_ptr() == first_chunk_ptr
    torch.testing.assert_close(stored, torch.cat(expected_chunks, dim=0).cpu())


class TestGetLatestLogitsUnexcluded:
    """Tests for PyResult.get_latest_logits_unexcluded"""

    def test_returns_none_when_logits_disabled(self):
        result = PyResult(prompt_len=5,
                          max_new_tokens=10,
                          return_generation_logits=False)
        assert result.get_latest_logits_unexcluded() is None

    def test_returns_none_when_no_logits_appended(self):
        result = PyResult(prompt_len=5,
                          max_new_tokens=10,
                          return_generation_logits=True,
                          exclude_last_generation_logits=False)
        assert result.get_latest_logits_unexcluded() is None

    def test_returns_single_entry_with_exclude_last_enabled(
            self, sample_logits):
        result = PyResult(prompt_len=5,
                          max_new_tokens=10,
                          return_generation_logits=True,
                          exclude_last_generation_logits=True,
                          use_chunked_generation_logits=False)
        result.append_generation_logits(sample_logits)

        assert result.generation_logits is None
        unexcluded = result.get_latest_logits_unexcluded()
        assert unexcluded is not None
        assert unexcluded.shape == (1, 1, 1000)

    def test_returns_latest_chunk_not_all(self, sample_logits):
        result = PyResult(prompt_len=5,
                          max_new_tokens=10,
                          return_generation_logits=True,
                          exclude_last_generation_logits=False,
                          use_chunked_generation_logits=False)
        logits_a = torch.randn(1, 1, 1000, device='cuda')
        logits_b = torch.randn(1, 1, 1000, device='cuda')
        result.append_generation_logits(logits_a)
        result.append_generation_logits(logits_b)

        unexcluded = result.get_latest_logits_unexcluded()
        assert unexcluded is not None
        assert unexcluded.shape == (1, 1, 1000)
        expected = logits_b.unsqueeze(1).transpose(0, 1)
        assert torch.allclose(unexcluded.cuda(), expected, atol=1e-6)

    def test_bypasses_exclude_last_with_multiple_entries(self, sample_logits):
        result = PyResult(prompt_len=5,
                          max_new_tokens=10,
                          return_generation_logits=True,
                          exclude_last_generation_logits=True,
                          use_chunked_generation_logits=False)
        logits_a = torch.randn(1, 1, 1000, device='cuda')
        logits_b = torch.randn(1, 1, 1000, device='cuda')
        result.append_generation_logits(logits_a)
        result.append_generation_logits(logits_b)

        # generation_logits with exclude_last drops the second entry.
        gen_logits = result.generation_logits
        assert gen_logits is not None
        expected_a = logits_a.unsqueeze(1).transpose(0, 1)
        assert torch.allclose(gen_logits.cuda(), expected_a, atol=1e-6)

        # get_latest_logits_unexcluded returns the second entry.
        unexcluded = result.get_latest_logits_unexcluded()
        expected_b = logits_b.unsqueeze(1).transpose(0, 1)
        assert torch.allclose(unexcluded.cuda(), expected_b, atol=1e-6)

    def test_correct_transpose(self, sample_logits):
        result = PyResult(prompt_len=5,
                          max_new_tokens=10,
                          return_generation_logits=True,
                          exclude_last_generation_logits=False,
                          use_chunked_generation_logits=False)
        result.append_generation_logits(sample_logits)

        unexcluded = result.get_latest_logits_unexcluded()
        # sample_logits is [1, 1, 1000] -> storage [seq=1, beam=1, vocab=1000].
        # transposed to [beam=1, seq=1, vocab=1000].
        assert unexcluded.shape == (1, 1, 1000)


class TestLlmRequest:
    """Unit tests for LlmRequest class"""

    def test_initialization_chunked_logits(self):
        """Test LlmRequest initialization with default chunked logits"""
        request_non_streaming = LlmRequest(request_id=2,
                                           max_new_tokens=10,
                                           input_tokens=[1, 2, 3],
                                           sampling_config=SamplingConfig(),
                                           is_streaming=False,
                                           return_generation_logits=True)

        # Should use default values
        assert request_non_streaming.py_use_chunked_generation_logits is True  # Default is True
        assert request_non_streaming.py_logits_chunk_size == 8  # Default is 8

        request_streaming = LlmRequest(request_id=3,
                                       max_new_tokens=10,
                                       input_tokens=[1, 2, 3],
                                       sampling_config=SamplingConfig(),
                                       is_streaming=True,
                                       return_generation_logits=True)

        assert request_streaming.py_use_chunked_generation_logits is True
        assert request_streaming.py_logits_chunk_size == 1  # 1 in streaming mode


class TestChunkedLogitsComplicated:
    """Integration tests for chunked logits functionality"""

    def test_chunked_vs_non_chunked_equivalence(self, sample_logits):
        """Test that chunked and non-chunked modes produce equivalent results"""
        # Create chunked request
        chunked_request = LlmRequest(request_id=5,
                                     max_new_tokens=5,
                                     input_tokens=[1, 2, 3],
                                     sampling_config=SamplingConfig(),
                                     is_streaming=False,
                                     return_generation_logits=True,
                                     use_chunked_generation_logits=True,
                                     logits_chunk_size=2)

        # Create non-chunked request
        non_chunked_request = LlmRequest(request_id=6,
                                         max_new_tokens=5,
                                         input_tokens=[1, 2, 3],
                                         sampling_config=SamplingConfig(),
                                         is_streaming=False,
                                         return_generation_logits=True,
                                         use_chunked_generation_logits=False)

        # Add same logits to both
        for _ in range(5):
            chunked_request.py_result.append_generation_logits(sample_logits)
            non_chunked_request.py_result.append_generation_logits(
                sample_logits)

        # Finalize chunked request
        chunked_request.py_result.transfer_remaining_device_logits()
        torch.cuda.current_stream().synchronize()

        # Get results
        chunked_logits = chunked_request.py_result.generation_logits
        non_chunked_logits = non_chunked_request.py_result.generation_logits.cpu(
        )

        # Should be equivalent
        assert chunked_logits is not None
        assert non_chunked_logits is not None
        assert chunked_logits.shape == non_chunked_logits.shape
        assert torch.allclose(chunked_logits, non_chunked_logits, atol=1e-6)

    def test_streaming_vs_non_streaming_behavior(self, sample_logits):
        """Test different behavior between streaming and non-streaming modes"""
        # Create streaming request
        streaming_request = LlmRequest(request_id=7,
                                       max_new_tokens=5,
                                       input_tokens=[1, 2, 3],
                                       sampling_config=SamplingConfig(),
                                       is_streaming=True,
                                       return_generation_logits=True,
                                       use_chunked_generation_logits=True,
                                       logits_chunk_size=3)

        # Create non-streaming request
        non_streaming_request = LlmRequest(request_id=8,
                                           max_new_tokens=5,
                                           input_tokens=[1, 2, 3],
                                           sampling_config=SamplingConfig(),
                                           is_streaming=False,
                                           return_generation_logits=True,
                                           use_chunked_generation_logits=True,
                                           logits_chunk_size=3)

        # Add logits one by one
        for i in range(5):
            streaming_request.py_result.append_generation_logits(sample_logits)
            non_streaming_request.py_result.append_generation_logits(
                sample_logits)

            # Check fragment counts
            streaming_fragments = len(streaming_request.py_result.
                                      _generation_logits._device_fragments)
            non_streaming_fragments = len(non_streaming_request.py_result.
                                          _generation_logits._device_fragments)

            if i < 4:  # Before final transfer
                # Streaming should have 0 fragments (immediate transfer)
                # Non-streaming should accumulate fragments
                assert streaming_fragments == 0
                assert non_streaming_fragments == (i +
                                                   1) % 3  # Modulo chunk_size

        # Finalize both
        streaming_request.py_result.transfer_remaining_device_logits()
        non_streaming_request.py_result.transfer_remaining_device_logits()
        torch.cuda.current_stream().synchronize()

        # Both should have same final result
        streaming_logits = streaming_request.py_result.generation_logits
        non_streaming_logits = non_streaming_request.py_result.generation_logits

        assert streaming_logits is not None
        assert non_streaming_logits is not None
        # In non-streaming mode, logits are retrieved as a single tensor, where in streaming mode, logits is the last token.
        assert torch.allclose(streaming_logits,
                              non_streaming_logits[-1],
                              atol=1e-6)

    def test_memory_management(self, sample_logits):
        """Test memory management in chunked mode"""
        request = LlmRequest(
            request_id=9,
            max_new_tokens=10,
            input_tokens=[1, 2, 3],
            sampling_config=SamplingConfig(),
            is_streaming=False,
            return_generation_logits=True,
            use_chunked_generation_logits=True,
            logits_chunk_size=2,
            return_logits_device_memory=False  # Use host memory
        )

        # Add logits
        for _ in range(5):
            request.py_result.append_generation_logits(sample_logits)

        # Check that storage is on CPU (host memory)
        assert request.py_result._generation_logits._storage is not None
        assert request.py_result._generation_logits._storage.device.type == 'cpu'

        # Finalize
        request.py_result.transfer_remaining_device_logits()

        # Should have no pending fragments
        assert len(request.py_result._generation_logits._device_fragments) == 0

    def test_large_sequence_handling(self):
        """Test handling of large sequences"""
        request = LlmRequest(request_id=10,
                             max_new_tokens=100,
                             input_tokens=[1, 2, 3],
                             sampling_config=SamplingConfig(),
                             is_streaming=False,
                             return_generation_logits=True,
                             use_chunked_generation_logits=True,
                             logits_chunk_size=10)

        # Add many logits
        for i in range(50):
            logits = torch.randn(1, 1, 1000, device='cuda')
            request.py_result.append_generation_logits(logits)

            # Check fragment management
            fragments = len(
                request.py_result._generation_logits._device_fragments)
            expected_fragments = (i + 1) % 10  # Modulo chunk_size
            assert fragments == expected_fragments

        # Finalize
        request.py_result.transfer_remaining_device_logits()

        # Should have final result
        final_logits = request.py_result.generation_logits
        assert final_logits is not None
        assert final_logits.shape == (1, 50, 1000)


if __name__ == "__main__":
    pytest.main([__file__])
