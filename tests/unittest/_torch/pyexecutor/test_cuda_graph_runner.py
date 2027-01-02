# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import contextlib
import gc
import unittest
import weakref
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest
import torch
from _torch.pyexecutor.engine_test_utils import _make_request_stub

import tensorrt_llm._torch.pyexecutor.cuda_graph_runner as cuda_graph_runner_module
from tensorrt_llm._torch.attention.backends.flashinfer import FlashInferAttentionMetadata
from tensorrt_llm._torch.attention.backends.fp4_mla.graph_resolvers import (
    PackedSplitDecisions,
    kv_regime_variant,
    packed_split_variant,
)
from tensorrt_llm._torch.memory_buffer_utils import BufferBlock, Buffers, get_memory_buffers
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import (
    CUDAGraphRunner,
    CUDAGraphRunnerConfig,
    EncoderCUDAGraphRunner,
    EncoderCUDAGraphRunnerConfig,
    GraphVariant,
    KeyType,
    MultiItemCaptureSkip,
    MultiItemEncoderKey,
    SampleType,
    _draft_loop_advances_host_lens,
    _restore_spec_decode_capture_state,
    _save_spec_decode_capture_state,
)
from tensorrt_llm._torch.pyexecutor.engine.runners.encoder import EncoderRunner
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode
from tensorrt_llm._torch.speculative.spec_sampler_base import SampleStateTensorsSpec
from tensorrt_llm.bindings import SamplingConfig
from tensorrt_llm.llmapi.llm_args import (
    BaseSparseAttentionConfig,
    DeepSeekSparseAttentionConfig,
    EncodeExtraInputSpec,
    SeqLenAwareSparseAttentionConfig,
)
from tensorrt_llm.mapping import Mapping

if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = pytest.mark.cpu_only


def _empty_runner() -> CUDAGraphRunner:
    runner = object.__new__(CUDAGraphRunner)
    runner.memory_pool = None
    runner.graphs = {}
    runner.graph_outputs = {}
    runner.graph_metadata = {}
    runner._step_input_prologue_keys = {}
    runner._prologue_copiers = {}
    runner._hostfunc_graph_keys = set()
    runner.forward_scratch_buffers = Buffers()
    return runner


def _feature_encoder_runner(
    batch_sizes: list[int], fixed_seq_len: int = 1_500
) -> EncoderCUDAGraphRunner:
    """Build a feature-mode backend without enabling CUDA capture."""
    config = EncoderCUDAGraphRunnerConfig(
        use_cuda_graph=False,
        cuda_graph_padding_enabled=True,
        cuda_graph_batch_sizes=batch_sizes,
        cuda_graph_num_tokens=[],
        cuda_graph_seq_lens=[],
        max_cuda_graph_batch_size=max(batch_sizes),
        max_cuda_graph_num_tokens=max(batch_sizes) * fixed_seq_len,
        max_num_tokens=max(batch_sizes) * fixed_seq_len,
        max_seq_len=fixed_seq_len,
        is_encoder_decoder=True,
        use_fixed_sequence_slots=False,
        feature_shape=(480_000,),
        feature_dtype=torch.float32,
        fixed_seq_len=fixed_seq_len,
    )
    return EncoderCUDAGraphRunner(config)


class GraphOwnerTeardownTestCase(unittest.TestCase):
    def test_cuda_graph_runner_destructor_does_not_release_window_owner(self) -> None:
        runner = Mock()

        CUDAGraphRunner.__del__(runner)

        runner.clear.assert_called_once_with(release_nccl_window_owners=False)


class SleepPaddingTestCase(unittest.TestCase):
    def test_release_snapshots_variants_without_clearing_graphs(self) -> None:
        """Release uses the existing all-manager path once per draft length."""
        runner = Mock(spec=CUDAGraphRunner)
        low = {0: Mock(py_request_id=4), 2: Mock(py_request_id=5)}
        high = {2: Mock(py_request_id=6)}
        runner._padding_dummy_caches.return_value = (low, high)
        owners = Mock()
        main, draft = Mock(), Mock()
        runner._padding_dummy_managers.return_value = [main, draft]
        for owner in (main, draft):
            self.assertEqual(CUDAGraphRunner.retiring_padding_ids(runner, owners, owner), {4, 5, 6})
        self.assertEqual(CUDAGraphRunner.retiring_padding_ids(runner, owners, Mock()), set())
        variants = CUDAGraphRunner.release_padding_dummies(runner, owners)
        self.assertEqual(variants, ((0, 0), (2, 0), (2, 1)))
        self.assertEqual(runner.release_padding_dummy.call_count, 2)
        runner.clear.assert_not_called()

    def test_restore_initializes_every_saved_variant(self) -> None:
        """Recreation goes through normal creation, including the high-row dummy."""
        runner = Mock(spec=CUDAGraphRunner)
        variants = ((0, 0), (2, 0), (2, 1))
        owners = Mock()
        CUDAGraphRunner.restore_padding_dummies(runner, owners, variants)
        for draft_len, variant in variants:
            runner._get_or_create_padding_dummy.assert_any_call(owners, draft_len, variant=variant)
        self.assertEqual(runner._get_or_create_padding_dummy.call_count, 3)
        runner.clear.assert_not_called()

    def test_restore_requires_each_prior_dummy(self) -> None:
        """Required padding cannot silently disappear after wake."""
        runner = Mock(spec=CUDAGraphRunner)
        runner._get_or_create_padding_dummy.side_effect = [Mock(), None]
        with self.assertRaisesRegex(RuntimeError, "draft_len=2, variant=1"):
            CUDAGraphRunner.restore_padding_dummies(runner, Mock(), ((2, 0), (2, 1)))


class GraphKeyTestCase(unittest.TestCase):
    def test_graph_key_forwards_promoted_context_ids(self) -> None:
        runner = Mock()
        runner.config = SimpleNamespace()
        runner._resolve_sample_type.return_value = SampleType.FULL
        runner._get_seq_len_mode.return_value = True
        runner._ragged_verify_bucket.return_value = None
        runner._graph_variants_for_batch.return_value = ()
        request = _make_request_stub(7)
        batch = ScheduledRequests()
        batch.generation_requests = [request]
        promoted_ids = frozenset({request.py_request_id})

        key = CUDAGraphRunner.get_graph_key(
            runner,
            batch,
            new_tensors_device=None,
            promoted_context_request_ids=promoted_ids,
        )

        runner._get_seq_len_mode.assert_called_once_with(batch, None, promoted_ids)
        self.assertEqual(
            key, KeyType(batch_size=1, draft_len=0, short_seq_len_mode=True, num_encoder_tokens=0)
        )

    def test_graph_key_aggregates_encoder_tokens(self) -> None:
        runner = Mock()
        runner.config = SimpleNamespace()
        runner._resolve_sample_type.return_value = SampleType.FULL
        runner.max_beam_width = 1
        runner._get_seq_len_mode.return_value = False
        runner._ragged_verify_bucket.return_value = None
        runner._graph_variants_for_batch.return_value = ()
        context = _make_request_stub(1)
        context.encoder_output_len = 7
        context.py_skip_cross_kv_projection = False
        skipped_context = _make_request_stub(2)
        skipped_context.encoder_output_len = 11
        skipped_context.py_skip_cross_kv_projection = True
        batch = ScheduledRequests()
        batch.context_requests_last_chunk = [context, skipped_context]
        batch.generation_requests = [_make_request_stub(3)]

        key = CUDAGraphRunner.get_graph_key(runner, batch)

        assert key is not None
        self.assertEqual(key.num_contexts, 2)
        self.assertEqual(key.context_query_len, 1)
        self.assertEqual(key.num_encoder_tokens, 7)
        self.assertEqual(CUDAGraphRunner._get_num_tokens_for_key(runner, key), 3)

    def test_graph_key_rejects_nonuniform_context_query_lengths(self) -> None:
        runner = Mock()
        runner.config = SimpleNamespace()
        runner._resolve_sample_type.return_value = SampleType.FULL
        runner._get_seq_len_mode.return_value = False
        runner._ragged_verify_bucket.return_value = None
        runner._graph_variants_for_batch.return_value = ()
        first_context = _make_request_stub(1)
        first_context.encoder_output_len = 7
        first_context.py_skip_cross_kv_projection = False
        second_context = _make_request_stub(2)
        second_context.context_chunk_size = 2
        second_context.encoder_output_len = 11
        second_context.py_skip_cross_kv_projection = False
        batch = ScheduledRequests()
        batch.context_requests_last_chunk = [first_context, second_context]
        batch.generation_requests = [_make_request_stub(3)]

        key = CUDAGraphRunner.get_graph_key(runner, batch)

        self.assertIsNone(key)

    def test_graph_key_rounds_encoder_tokens_up_to_captured_extent(self) -> None:
        key = KeyType(
            batch_size=2, draft_len=0, num_contexts=1, context_query_len=1, num_encoder_tokens=7
        )
        smaller_key = key._replace(num_encoder_tokens=6)
        compatible_key = key._replace(num_encoder_tokens=8)
        larger_key = key._replace(num_encoder_tokens=16)
        runner = SimpleNamespace(
            padding_enabled=True,
            _capture_allowed=False,
            graph_metadata={},
            graph_outputs={
                smaller_key: object(),
                compatible_key: object(),
                larger_key: object(),
            },
        )

        actual_key = CUDAGraphRunner._get_compatible_mixed_encoder_decoder_key(runner, key)

        self.assertEqual(actual_key, compatible_key)

    def test_graph_key_includes_peft_cache_dtype(self) -> None:
        runner = Mock()
        runner.config = SimpleNamespace()
        runner._resolve_sample_type.return_value = SampleType.FULL
        runner._get_seq_len_mode.return_value = False
        runner._ragged_verify_bucket.return_value = None
        runner._graph_variants_for_batch.return_value = ()
        request = _make_request_stub(7)
        batch = ScheduledRequests()
        batch.generation_requests = [request]

        model_dtype_key = CUDAGraphRunner.get_graph_key(
            runner, batch, peft_cache_data_type=torch.bfloat16
        )
        fp8_key = CUDAGraphRunner.get_graph_key(
            runner, batch, peft_cache_data_type=torch.float8_e4m3fn
        )

        self.assertNotEqual(model_dtype_key, fp8_key)
        self.assertEqual(
            model_dtype_key._replace(peft_cache_data_type=None),
            fp8_key._replace(peft_cache_data_type=None),
        )

    def test_graph_dtype_change_falls_back_to_eager(self) -> None:
        runner = Mock()
        runner.enabled = True
        runner._agree_graph_shape = CUDAGraphRunner._agree_graph_shape.__get__(runner)
        runner._dspark_confidence_enabled = False
        runner.config = SimpleNamespace(
            enable_attention_dp=False,
            use_mrope=False,
        )
        model_dtype_key = KeyType(batch_size=1, draft_len=0, peft_cache_data_type=torch.bfloat16)
        fp8_key = KeyType(batch_size=1, draft_len=0, peft_cache_data_type=torch.float8_e4m3fn)
        runner.get_graph_key.return_value = fp8_key
        runner.graph_metadata = {model_dtype_key: object()}
        runner._capture_allowed = False
        runner._is_mixed_encoder_decoder_batch.return_value = False
        runner._can_run_cuda_graph_batch.return_value = True
        runner._resolve_sample_type.return_value = SampleType.FULL
        runner._graph_variants_for_batch.return_value = ()

        request = _make_request_stub(7)
        batch = ScheduledRequests()
        batch.generation_requests = [request]

        with patch(
            "tensorrt_llm._torch.pyexecutor.cuda_graph_runner.ExpertStatistic.should_record",
            return_value=False,
        ):
            result = CUDAGraphRunner.maybe_get_cuda_graph(
                runner,
                batch,
                enable_spec_decode=False,
                attn_metadata=object(),
                peft_cache_data_type=torch.float8_e4m3fn,
            )

        self.assertEqual(result, (None, None, None))
        runner.get_graph_key.assert_called_once_with(
            batch,
            None,
            None,
            None,
            frozenset(),
            torch.float8_e4m3fn,
            False,
            resolved_graph_shape=(SampleType.FULL, ()),
        )

    def test_graph_key_includes_lora_variant(self) -> None:
        runner = Mock()
        runner.config = SimpleNamespace()
        runner._resolve_sample_type.return_value = SampleType.FULL
        runner._get_seq_len_mode.return_value = False
        runner._ragged_verify_bucket.return_value = None
        runner._graph_variants_for_batch.return_value = ()
        request = _make_request_stub(7)
        batch = ScheduledRequests()
        batch.generation_requests = [request]

        key = CUDAGraphRunner.get_graph_key(
            runner,
            batch,
            use_lora_graph=True,
        )

        self.assertEqual(
            key,
            KeyType(batch_size=1, draft_len=0, use_lora_graph=True),
        )

    def test_graph_lookup_forwards_promoted_context_ids(self) -> None:
        runner = Mock()
        runner.enabled = True
        runner._agree_graph_shape = CUDAGraphRunner._agree_graph_shape.__get__(runner)
        runner._dspark_confidence_enabled = False
        runner.config = SimpleNamespace(
            enable_attention_dp=False,
            use_mrope=False,
        )
        key = KeyType(batch_size=1, draft_len=0, short_seq_len_mode=True, num_encoder_tokens=0)
        graph_attn_metadata = object()
        graph_spec_metadata = object()
        runner.get_graph_key.return_value = key
        runner.graphs = {key: object()}
        runner.graph_metadata = {
            key: {
                "attn_metadata": graph_attn_metadata,
                "spec_metadata": graph_spec_metadata,
            }
        }
        runner._is_mixed_encoder_decoder_batch.return_value = False
        runner._resolve_sample_type.return_value = SampleType.FULL
        runner._graph_variants_for_batch.return_value = ()
        request = _make_request_stub(7)
        batch = ScheduledRequests()
        batch.generation_requests = [request]
        promoted_ids = frozenset({request.py_request_id})

        with patch(
            "tensorrt_llm._torch.pyexecutor.cuda_graph_runner.ExpertStatistic.should_record",
            return_value=False,
        ):
            result = CUDAGraphRunner.maybe_get_cuda_graph(
                runner,
                batch,
                enable_spec_decode=False,
                attn_metadata=object(),
                promoted_context_request_ids=promoted_ids,
            )

        runner.get_graph_key.assert_called_once_with(
            batch,
            None,
            None,
            None,
            promoted_ids,
            None,
            False,
            resolved_graph_shape=(SampleType.FULL, ()),
        )
        self.assertEqual(result, (graph_attn_metadata, graph_spec_metadata, key))


class CaptureStateTestCase(unittest.TestCase):
    def test_spec_decode_capture_restores_kv_lens_between_warmups(self) -> None:
        attn_metadata = Mock()
        attn_metadata.num_seqs = 1
        attn_metadata.kv_lens_cuda = torch.tensor([4095], dtype=torch.int32)
        attn_metadata.kv_lens_runtime = torch.tensor([4096, 7], dtype=torch.int32)

        saved = _save_spec_decode_capture_state(
            attn_metadata, enable_spec_decode=True, save_host_lens=True
        )

        # CUDA graph capture performs two eager warmup forwards. A speculative
        # draft loop may advance the static attention metadata during each
        # forward, but the next warmup must start from the original input. That
        # holds for the host lengths too, which bound the device lengths.
        for _ in range(2):
            attn_metadata.kv_lens_cuda.add_(1)
            attn_metadata.kv_lens_runtime.add_(1)
            _restore_spec_decode_capture_state(attn_metadata, saved)
            self.assertEqual(attn_metadata.kv_lens_cuda.tolist(), [4095])
            self.assertEqual(attn_metadata.kv_lens_runtime.tolist(), [4096, 7])

        self.assertEqual(attn_metadata.on_update_kv_lens.call_count, 2)

    def test_spec_decode_capture_leaves_the_host_lengths_of_other_drafters(self) -> None:
        attn_metadata = Mock()
        attn_metadata.num_seqs = 1
        attn_metadata.kv_lens_cuda = torch.tensor([4095], dtype=torch.int32)
        attn_metadata.kv_lens_runtime = torch.tensor([4096, 7], dtype=torch.int32)

        saved = _save_spec_decode_capture_state(attn_metadata, enable_spec_decode=True)
        attn_metadata.kv_lens_cuda.add_(1)
        attn_metadata.kv_lens_runtime.add_(1)
        _restore_spec_decode_capture_state(attn_metadata, saved)

        self.assertEqual(attn_metadata.kv_lens_cuda.tolist(), [4095])
        self.assertEqual(attn_metadata.kv_lens_runtime.tolist(), [4097, 8])

    def test_only_one_model_drafters_with_a_draft_loop_advance_host_lengths(self) -> None:
        for mode, expected in (
            (SpeculativeDecodingMode.EAGLE3_ONE_MODEL, True),
            (SpeculativeDecodingMode.DRAFT_TARGET_ONE_MODEL, True),
            (SpeculativeDecodingMode.MTP, False),
            (SpeculativeDecodingMode.MTP_EAGLE_ONE_MODEL, False),
            (SpeculativeDecodingMode.NGRAM, False),
            (SpeculativeDecodingMode.NONE, False),
        ):
            with self.subTest(mode=mode):
                spec_config = SimpleNamespace(spec_dec_mode=mode)
                self.assertEqual(_draft_loop_advances_host_lens(spec_config), expected)
        self.assertFalse(_draft_loop_advances_host_lens(None))

    def test_spec_decode_capture_without_host_lengths_restores_the_device_lengths(self) -> None:
        attn_metadata = Mock()
        attn_metadata.num_seqs = 1
        attn_metadata.kv_lens_cuda = torch.tensor([4095], dtype=torch.int32)

        saved = _save_spec_decode_capture_state(attn_metadata, enable_spec_decode=True)
        attn_metadata.kv_lens_cuda.add_(1)
        _restore_spec_decode_capture_state(attn_metadata, saved)

        self.assertEqual(attn_metadata.kv_lens_cuda.tolist(), [4095])


@pytest.mark.parametrize("fusion_enabled", [False, True])
@pytest.mark.parametrize("prioritize,decode_priority", [(False, 0), (True, 0), (True, -1)])
@pytest.mark.parametrize(
    "warmup_only,fail_warmup,skip_after_warmup",
    [
        (False, False, False),
        (False, True, False),
        (True, False, False),
        (True, True, False),
        (True, False, True),
    ],
)
def test_capture_warms_stream_local_resources(
    monkeypatch: pytest.MonkeyPatch,
    fusion_enabled: bool,
    prioritize: bool,
    decode_priority: int,
    warmup_only: bool,
    fail_warmup: bool,
    skip_after_warmup: bool,
) -> None:
    caller, capture = Mock(name="caller_stream"), Mock(name="capture_stream")
    implicit_capture = Mock(name="pytorch_capture_stream")
    current = caller
    capturing = False
    warmed = set()
    calls = []
    events = []
    capture_stream_args = []
    caller.wait_stream.side_effect = lambda stream: events.append(("wait", caller, stream))
    capture.wait_stream.side_effect = lambda stream: events.append(("wait", capture, stream))

    @contextlib.contextmanager
    def use_stream(stream):
        nonlocal current
        previous = current
        current = stream
        try:
            yield
        finally:
            current = previous

    @contextlib.contextmanager
    def capture_graph(graph, pool, *, stream):
        nonlocal capturing
        capture_stream_args.append(stream)
        with use_stream(implicit_capture if stream is None else stream):
            capturing = True
            try:
                yield
            finally:
                capturing = False

    def forward(inputs):
        calls.append((current, capturing))
        events.append(("forward", current, capturing))
        if capturing and fusion_enabled:
            assert current in warmed, "stream-local allocation attempted during capture"
        elif not capturing:
            warmed.add(current)
            if fail_warmup:
                events.append(("failure", current))
                raise ValueError("warmup failed after submitting work")
        return inputs["input_ids"] + 1

    stream_factory = Mock(return_value=capture)
    monkeypatch.setattr(torch.cuda, "Stream", stream_factory)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: current)
    monkeypatch.setattr(torch.cuda, "stream", use_stream)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", MagicMock())
    monkeypatch.setattr(
        cuda_graph_runner_module, "decode_stream_priority", lambda _: decode_priority
    )
    monkeypatch.setattr(cuda_graph_runner_module, "nccl_window_graph_capture", capture_graph)
    monkeypatch.setattr(cuda_graph_runner_module, "make_weak_ref", lambda output: output)
    monkeypatch.setattr(cuda_graph_runner_module, "_STRICT_BUFFER_CHECK", False)
    monkeypatch.setattr(
        cuda_graph_runner_module,
        "discard_nccl_window_tensor_outputs",
        lambda _: contextlib.nullcontext(),
    )
    if fusion_enabled:
        monkeypatch.setenv("TRTLLM_GEMM_ALLREDUCE_FUSION_ENABLED", "1")
    else:
        monkeypatch.delenv("TRTLLM_GEMM_ALLREDUCE_FUSION_ENABLED", raising=False)
    runner = _empty_runner()
    runner.memory_pool = (1, 2)
    runner.config = SimpleNamespace(
        use_mrope=False, prioritize_decode_graphs=prioritize, max_num_tokens=1
    )
    runner._capture_stream = None
    runner.max_beam_width = 1
    runner.is_warmup_only = warmup_only
    runner.sparse_config = None
    runner._pre_replay_hooks = [object()]
    runner.shared_static_tensors = {
        "input_ids": torch.tensor([1]),
        "position_ids": torch.tensor([[0]]),
    }
    key = KeyType(batch_size=1, draft_len=0)
    if fail_warmup:
        with pytest.raises(ValueError, match="warmup failed after submitting work"):
            runner.capture(key, forward, {"attn_metadata": object()})
    else:
        result = runner.capture(key, forward, {"attn_metadata": object()})
        assert result.tolist() == [2]
    expected_stream = capture if fusion_enabled else caller
    explicit_capture = fusion_enabled or (prioritize and decode_priority != 0)
    expected_capture_stream = capture if explicit_capture else implicit_capture
    warmup_steps = 1 if fail_warmup else runner.WARMUP_STEPS
    captured_calls = [] if warmup_only or fail_warmup else [(expected_capture_stream, True)]
    assert calls == [(expected_stream, False)] * warmup_steps + captured_calls
    assert events == (
        ([("wait", expected_stream, caller)] if fusion_enabled else [])
        + [("forward", expected_stream, False)] * warmup_steps
        + ([("failure", expected_stream)] if fail_warmup else [])
        + ([("wait", caller, expected_stream)] if fusion_enabled else [])
        + [("forward", stream, capturing) for stream, capturing in captured_calls]
    )
    assert capture_stream_args == (
        [capture if explicit_capture else None] if captured_calls else []
    )
    assert current is caller
    if skip_after_warmup:
        calls.clear()
        events.clear()
        runner.is_warmup_only = False
        runner.skip_capture_warmup = True
        result = runner.capture(key, forward, {"attn_metadata": object()})
        assert result.tolist() == [2]
        assert calls == [(expected_capture_stream, True)]
        assert events == (
            ([("wait", capture, caller), ("wait", caller, capture)] if fusion_enabled else [])
            + [("forward", expected_capture_stream, True)]
        )
        assert capture_stream_args == [capture if explicit_capture else None]
        assert current is caller
    created_stream = fusion_enabled or (
        explicit_capture and not fail_warmup and (not warmup_only or skip_after_warmup)
    )
    if created_stream:
        stream_factory.assert_called_once_with(priority=decode_priority if prioritize else 0)
        assert runner._get_capture_stream() is capture
        stream_factory.assert_called_once()
    else:
        stream_factory.assert_not_called()


def test_encoder_capture_discards_warmup_and_capture_outputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    discarded = []

    @contextlib.contextmanager
    def discard(inputs: dict[str, object]) -> Iterator[None]:
        discarded.append(inputs)
        yield

    capture_inputs = {"attn_metadata": object()}
    graph = MagicMock()
    graph.pool.return_value = (1, 2)
    monkeypatch.setattr(cuda_graph_runner_module, "discard_nccl_window_tensor_outputs", discard)
    monkeypatch.setattr(cuda_graph_runner_module.torch.cuda, "CUDAGraph", lambda: graph)
    monkeypatch.setattr(
        cuda_graph_runner_module,
        "nccl_window_graph_capture",
        lambda *args, **kwargs: contextlib.nullcontext(),
    )

    runner = EncoderCUDAGraphRunner.__new__(EncoderCUDAGraphRunner)
    runner.feature_mode = False
    runner.is_warmup_only = False
    runner.memory_pool = (1, 2)
    runner.graph_metadata = {}
    runner.graphs = {}
    runner.graph_outputs = {}
    runner._prepare_token_capture = Mock(return_value=(capture_inputs, None))
    runner._get_capture_stream = Mock(return_value=object())
    runner._contains_nested_tensor = Mock(return_value=False)

    runner.capture((1, 1, 1), Mock(return_value=torch.tensor(1)), {})

    assert discarded == [capture_inputs] * (runner.WARMUP_STEPS + 1)


def _multi_item_extra_runner(
    token_buckets: list[int], supports_token_graphs: bool
) -> EncoderCUDAGraphRunner:
    config = EncoderCUDAGraphRunnerConfig(
        use_cuda_graph=True,
        cuda_graph_padding_enabled=True,
        cuda_graph_batch_sizes=[128],
        cuda_graph_num_tokens=token_buckets,
        cuda_graph_seq_lens=[2] if token_buckets else [],
        max_cuda_graph_batch_size=128,
        max_cuda_graph_num_tokens=max(token_buckets, default=0),
        max_num_tokens=256,
        max_seq_len=20,
        supports_token_graphs=supports_token_graphs,
        multi_item_seq_lens=((19, 20), (4,)),
        cuda_graph_extra_inputs=[
            EncodeExtraInputSpec(name="bias", shape=("batch_size",), dtype="float32"),
            EncodeExtraInputSpec(name="features", shape=("num_tokens",), dtype="float32"),
        ],
    )

    def allocate(shape: tuple[int, ...], *, dtype: torch.dtype, **kwargs: object) -> torch.Tensor:
        return torch.empty(shape, dtype=dtype, device="cpu")

    with patch("torch.ones", allocate), patch("torch.zeros", allocate):
        return EncoderCUDAGraphRunner(config)


@pytest.mark.parametrize(
    ("token_buckets", "supports_token_graphs", "expected"),
    [([], True, (2, 39)), ([256], False, (2, 39)), ([256], True, (128, 256))],
)
def test_multi_item_extra_input_capacities(
    token_buckets: list[int], supports_token_graphs: bool, expected: tuple[int, int]
) -> None:
    runner = _multi_item_extra_runner(token_buckets, supports_token_graphs)
    for buffers in (runner.shared_static_tensors, runner.shared_static_tensors_cpu):
        assert (buffers["bias"].size(0), buffers["features"].size(0)) == expected
    views = runner._extra_input_views(MultiItemEncoderKey((4,)).bucket_shape)
    assert views["bias"].shape == (1,)
    assert views["features"].shape == (4,)


def test_multi_item_extra_inputs_follow_capture_lifetime() -> None:
    runner = _multi_item_extra_runner([], False)
    device, host = runner.shared_static_tensors, runner.shared_static_tensors_cpu
    key = MultiItemEncoderKey((4,))
    runner._extra_input_h2d_events["bias"] = Mock()
    with patch("torch.cuda.synchronize") as sync:
        runner.release_unused_extra_inputs()
        sync.assert_called_once_with(device["input_ids"].device)
    assert not runner._extra_input_h2d_events
    for buffers in (device, host):
        assert {"bias", "features"}.isdisjoint(buffers)

    # Retry the short layout first. The larger layout needs the same addresses.
    with patch.object(cuda_graph_runner_module, "prefer_pinned", return_value=False):
        views = runner._extra_input_views(key.bucket_shape)
    assert device["features"].shape == host["features"].shape == (39,)
    graph = Mock()
    runner.graphs[key] = graph
    with patch("torch.cuda.synchronize") as sync, patch("torch.cuda.empty_cache"):
        runner.release_unused_extra_inputs()
        sync.assert_not_called()
        assert views["features"].data_ptr() == device["features"].data_ptr()
        assert host["bias"].shape == (2,)
        forget = Mock(side_effect=lambda: sync.assert_called_once_with(device["input_ids"].device))
        runner.graph_metadata[key] = {"attn_metadata": SimpleNamespace(forget_copy_records=forget)}
        graph.reset.side_effect = forget.assert_called_once_with
        runner.clear()
        graph.reset.assert_called_once_with()


def _multi_item_runner() -> EncoderCUDAGraphRunner:
    runner = EncoderCUDAGraphRunner.__new__(EncoderCUDAGraphRunner)
    runner.enabled = True
    runner.config = SimpleNamespace(multi_item_seq_lens=((4,), (5,)))
    runner.memory_pool = (1, 2)
    runner._get_capture_stream = Mock(return_value=object())
    runner.is_warmup_only = False
    runner.padding_enabled = False
    runner.extra_input_specs = []
    runner.graph_metadata = {}
    runner.graphs = {}
    runner.graph_outputs = {}
    return runner


def test_multi_item_capture_rejects_unsupported_warmup_outputs() -> None:
    runner = _multi_item_runner()
    key = MultiItemEncoderKey((4,))
    nested = torch.nested.nested_tensor([torch.ones(1), torch.ones(2)])
    with patch("torch.cuda.CUDAGraph") as graph:
        for output in (
            {},
            {"logits": torch.tensor(0.0)},
            {"logits": torch.ones(3, 2)},
            {"logits": nested},
        ):
            assert (
                runner.capture(key, Mock(return_value=output), {"attn_metadata": object()})
                is MultiItemCaptureSkip.NO_TOKEN_LOGITS
            )
            assert key not in runner.graphs
            assert key not in runner.graph_metadata
            assert key not in runner.graph_outputs
        graph.assert_not_called()


@pytest.mark.parametrize(
    "case", ["no_logits", "aux", "nested_aux", "capture_aux", "host", "other_gpu", "mixed", "mask"]
)
def test_multi_item_startup_skips_incompatible_layout(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = _multi_item_runner()
    encoder = object.__new__(EncoderRunner)
    encoder._config = SimpleNamespace(max_seq_len=5, without_logits=False)
    encoder._encoder_cuda_graph_runner = runner

    def make_metadata(**kwargs) -> FlashInferAttentionMetadata:
        metadata = object.__new__(FlashInferAttentionMetadata)
        metadata.prepare_multi_item_cuda_graph = Mock()
        metadata._plan_params_to_wrappers = {Mock(attention_mask_data=None): Mock()}
        return metadata

    encoder._create_attention_metadata = make_metadata
    encoder._stage_encoder_tokens = lambda ids, *_: {
        "input_ids": SimpleNamespace(shape=(len(ids),), device=torch.device("cuda:0"))
    }
    calls = []

    def score(input_ids, attn_metadata, **kwargs):
        rows = input_ids.shape[0]
        calls.append(rows)
        logits = Mock(
            spec=torch.Tensor,
            shape=(rows, 2),
            ndim=2,
            is_nested=False,
            layout=torch.strided,
            is_cuda=True,
            device=input_ids.device,
        )
        output = {"logits": logits}
        if rows == 4:
            if case == "no_logits":
                return {}
            if case == "host":
                output["logits"] = torch.ones(rows, 2)
            if case == "other_gpu":
                logits.device = torch.device("cuda:1")
            if case == "mixed":
                output["aux"] = torch.ones(1)
            if case == "mask":
                plan = Mock(attention_mask_data=torch.ones(rows, rows, dtype=torch.bool))
                attn_metadata._plan_params_to_wrappers[plan] = Mock()
            if case == "aux" or (case == "capture_aux" and len(calls) > runner.WARMUP_STEPS):
                output["aux"] = MultiItemEncoderKey((rows,))  # A dataclass cannot be retained.
            if case == "nested_aux":
                output["aux"] = torch.nested.nested_tensor([torch.ones(1), torch.ones(2)])
        return output

    def retain(output):
        assert not runner.graphs and not runner.graph_outputs and not runner.graph_metadata
        assert output.keys() == {"logits"} and output["logits"].shape[0] == 5
        return output

    encoder._model_caller = score
    graph = MagicMock()
    monkeypatch.setattr(torch.cuda, "CUDAGraph", graph)
    monkeypatch.setattr(cuda_graph_runner_module, "make_weak_ref", retain)
    monkeypatch.setattr(
        cuda_graph_runner_module, "discard_nccl_window_tensor_outputs", contextlib.nullcontext
    )
    monkeypatch.setattr(
        cuda_graph_runner_module,
        "nccl_window_graph_capture",
        lambda *a, **kw: contextlib.nullcontext(),
    )
    encoder._capture_multi_item_cuda_graphs()

    assert runner.multi_item_graph_metadata([4]) == (None, None)
    if case == "no_logits":
        assert calls == [4] * runner.WARMUP_STEPS
        graph.assert_not_called()
        return
    key = MultiItemEncoderKey((5,))
    assert set(runner.graphs) == set(runner.graph_metadata) == set(runner.graph_outputs) == {key}
    assert graph.call_count == (2 if case == "capture_aux" else 1)
    assert graph.return_value.reset.call_count == (1 if case == "capture_aux" else 0)
    assert runner.replay(key, {})["logits"].shape == (5, 2)
    runner.graphs[key].replay.assert_called_once()


def test_multi_item_upload_waits_before_overwriting_host_shadow() -> None:
    runner = EncoderCUDAGraphRunner.__new__(EncoderCUDAGraphRunner)
    runner.extra_input_specs = [
        EncodeExtraInputSpec(name="bias", shape=("batch_size",), dtype="float32")
    ]
    shadow = torch.zeros(1)
    runner.shared_static_tensors_cpu = {"bias": shadow}
    destination = torch.zeros_like(shadow)
    runner.shared_static_tensors = {"bias": destination}
    event = Mock()
    event.query.side_effect = [True, False]
    observed = []
    event.synchronize.side_effect = lambda: observed.append(shadow.item())
    recorded = []
    event.record.side_effect = lambda stream: recorded.append((stream, destination.item()))
    runner._extra_input_h2d_events = {"bias": event}

    for bias in (1.0, 2.0):
        with patch("torch.cuda.current_stream") as current_stream:
            runner._stage_extra_inputs((1, 4, 4), {"bias": torch.tensor([bias])})
            current_stream.assert_called_once_with(destination.device)
            assert recorded[-1] == (current_stream.return_value, bias)

    assert observed == [1.0]
    assert event.record.call_count == 2
    assert shadow.item() == 2.0


@pytest.mark.parametrize("add_single", [False, True])
def test_multi_item_padding_uses_widths_from_all_layouts(add_single: bool) -> None:
    layouts = ((20, 32), (19,)) if add_single else ((20, 32),)
    runner = EncoderCUDAGraphRunner(
        EncoderCUDAGraphRunnerConfig(
            use_cuda_graph=False,
            cuda_graph_padding_enabled=True,
            cuda_graph_batch_sizes=[1, 2],
            cuda_graph_num_tokens=[],
            cuda_graph_seq_lens=[],
            max_cuda_graph_batch_size=2,
            max_cuda_graph_num_tokens=0,
            max_num_tokens=52,
            max_seq_len=32,
            multi_item_seq_lens=layouts,
        )
    )
    runner.enabled = True
    for layout in layouts:
        key = MultiItemEncoderKey(layout)
        runner.graphs[key] = Mock()
        runner.graph_metadata[key] = {"attn_metadata": object()}

    pair = MultiItemEncoderKey((20, 32))
    assert runner.multi_item_graph_metadata([19, 31])[1] == (None if add_single else pair)
    assert runner.multi_item_graph_metadata([20, 32])[1] == pair
    runner.padding_enabled = False
    assert runner.multi_item_graph_metadata([19, 31]) == (None, None)
    assert runner.multi_item_graph_metadata([20, 32])[1] == pair


def test_feature_encoder_capture_keys_are_reachable() -> None:
    fixed_seq_len = 1_500
    batch_sizes = [1, 2, 4, 8]
    runner = _feature_encoder_runner(batch_sizes, fixed_seq_len)

    assert runner._capture_sequence_lengths == {
        (batch_size, batch_size * fixed_seq_len, fixed_seq_len): [fixed_seq_len] * batch_size
        for batch_size in batch_sizes
    }
    assert runner.capture_keys == frozenset(runner._capture_sequence_lengths)


def test_feature_encoder_padding_rejects_excessive_extra_work() -> None:
    fixed_seq_len = 1_500
    runner = _feature_encoder_runner([1, 2, 4, 9], fixed_seq_len)
    runner.enabled = True

    cases = [
        (4, [fixed_seq_len] * 4),
        (8, [fixed_seq_len] * 9),
        (3, [fixed_seq_len] * 3),
        (5, [fixed_seq_len] * 5),
    ]
    for batch_size, expected_sequence_lengths in cases:
        inputs = {"seq_lens": [fixed_seq_len] * batch_size}
        with runner.pad_batch(inputs, batch_size) as padded:
            assert padded["seq_lens"] == expected_sequence_lengths
        assert padded["seq_lens"] == expected_sequence_lengths
        assert inputs["seq_lens"] == [fixed_seq_len] * batch_size


def test_token_encoder_padding_survives_context_exit_without_mutating_inputs() -> None:
    runner = EncoderCUDAGraphRunner.__new__(EncoderCUDAGraphRunner)
    runner.enabled = True
    runner.padding_enabled = True
    runner.is_encoder_decoder = False
    runner.feature_mode = False
    runner.capture_keys = frozenset()
    runner.supported_batch_sizes = [2]
    runner.max_supported_num_tokens = 4
    inputs = {"input_ids": [11, 12], "seq_lens": [2]}

    with runner.pad_batch(inputs, 1) as padded:
        assert padded["seq_lens"] == [2, 1]

    assert padded["seq_lens"] == [2, 1]
    assert inputs["seq_lens"] == [2]


def test_captured_feature_metadata_avoids_eager_metadata_build() -> None:
    fixed_seq_len = 1_500
    runner = _feature_encoder_runner([1, 2], fixed_seq_len)
    runner.enabled = True
    runner.retire_staging = Mock()
    metadata = object()
    key = (2, 2 * fixed_seq_len, fixed_seq_len)
    runner.graph_metadata[key] = {"attn_metadata": metadata}

    actual_metadata, actual_key = runner.captured_graph_metadata({"seq_lens": [fixed_seq_len] * 2})

    assert actual_metadata is metadata
    assert actual_key == key
    runner.retire_staging.assert_called_once_with()

    runner.retire_staging.reset_mock()
    assert runner.captured_graph_metadata({"seq_lens": [fixed_seq_len]}) == (None, None)
    runner.retire_staging.assert_not_called()


@pytest.mark.usefixtures("host_completion_mode")
def test_token_encoder_replay_records_staging_retirement_on_a_blocking_event(
    monkeypatch: pytest.MonkeyPatch, cuda_event_calls: list[tuple[dict, Mock]]
) -> None:
    # The next replay waits on this event before reusing the staging buffers.
    stream = object()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    key = (1, 4, 4)
    metadata = object()
    runner = EncoderCUDAGraphRunner.__new__(EncoderCUDAGraphRunner)
    runner.feature_mode = False
    runner._staging_retirement_event = None
    runner._capture_h2d_copy = True
    runner._stage_inputs = Mock()
    runner.graph_metadata = {key: {"attn_metadata": metadata}}
    runner.graphs = {key: Mock()}
    runner.graph_outputs = {key: "outputs"}

    assert runner.replay(key, {"attn_metadata": metadata}) == "outputs"

    assert [flags for flags, _ in cuda_event_calls] == [{"blocking": True}]
    runner._staging_retirement_event.record.assert_called_once_with(stream)


@pytest.mark.parametrize(
    ("padding_enabled", "feature_mode", "expect_zero_fill"),
    [
        (True, False, True),
        (False, False, False),
        (True, True, False),
    ],
)
def test_encoder_graph_zero_fill_attention_output(
    padding_enabled: bool,
    feature_mode: bool,
    expect_zero_fill: bool,
) -> None:
    from tensorrt_llm._torch.attention.backends.interface import PredefinedAttentionMask
    from tensorrt_llm._torch.attention.backends.trtllm import (
        TrtllmAttention,
        TrtllmAttentionMetadata,
    )

    runner = EncoderCUDAGraphRunner.__new__(EncoderCUDAGraphRunner)
    runner.enabled = True
    runner.padding_enabled = padding_enabled
    runner.feature_mode = feature_mode
    runner.is_encoder_decoder = False
    runner.use_fixed_sequence_slots = False
    runner.capture_keys = frozenset()
    runner.supported_batch_sizes = [2]
    runner.supported_num_tokens = [4]
    runner.supported_seq_lens = [2]
    runner.max_supported_num_tokens = 4
    runner.config = SimpleNamespace(max_seq_len=2)
    runner.graph_metadata = {}
    runner._capture_allowed = True
    runner.cuda_graph_meta_buffers = None
    runner.shared_static_tensors_cpu = {"seq_lens": torch.zeros(2, dtype=torch.int32)}
    runner.retire_staging = Mock()

    graph_metadata = TrtllmAttentionMetadata.__new__(TrtllmAttentionMetadata)
    graph_metadata.is_cuda_graph = True
    graph_metadata.zero_fill_attention_output = False
    graph_metadata.bind_encoder_cuda_graph_seq_lens = Mock()
    eager_metadata = TrtllmAttentionMetadata.__new__(TrtllmAttentionMetadata)
    eager_metadata.cross = None
    eager_metadata.create_cuda_graph_metadata = Mock(return_value=graph_metadata)

    with patch(
        "tensorrt_llm._torch.pyexecutor.cuda_graph_runner.ExpertStatistic.should_record",
        return_value=False,
    ):
        returned_metadata, key = runner.maybe_get_cuda_graph({"seq_lens": [2, 2]}, eager_metadata)

    assert key == (2, 4, 2)
    assert returned_metadata is graph_metadata
    assert graph_metadata.zero_fill_attention_output is expect_zero_fill

    attn = TrtllmAttention.__new__(TrtllmAttention)
    attn.is_mla_enable = False
    attn.num_heads = 2
    attn.head_dim = 4
    q = torch.ones((4, 8), dtype=torch.float32)

    with (
        patch.object(torch.Tensor, "new_zeros", wraps=q.new_zeros) as mock_new_zeros,
        patch.object(torch.Tensor, "new_empty", wraps=q.new_empty) as mock_new_empty,
    ):
        outputs = attn.create_output(
            q,
            is_quantize_output=False,
            metadata=graph_metadata,
            attention_mask=PredefinedAttentionMask.CAUSAL,
            is_gen_only=False,
        )

    assert len(outputs) == 1
    if expect_zero_fill:
        mock_new_zeros.assert_called_once()
        mock_new_empty.assert_not_called()
        assert torch.equal(outputs[0], torch.zeros((4, 8), dtype=torch.float32))
    else:
        mock_new_empty.assert_called_once()
        mock_new_zeros.assert_not_called()


def test_encoder_decoder_fixed_slots_restore_source_order() -> None:
    runner = EncoderCUDAGraphRunner.__new__(EncoderCUDAGraphRunner)
    runner.is_encoder_decoder = True
    runner.use_fixed_sequence_slots = True
    runner.supported_batch_sizes = [2]
    runner.supported_seq_lens = [512]
    runner.max_supported_num_tokens = 1_024
    small_key = (2, 512, 512)
    compatible_key = (2, 1_024, 512)
    runner._capture_sequence_lengths = {
        small_key: [511, 1],
        compatible_key: [512, 512],
    }
    runner._capture_keys_by_batch_size = {2: [small_key, compatible_key]}
    runner._arange_max = torch.arange(1_024, dtype=torch.int32)

    assert runner._get_dynamic_capture_key([200, 300], allow_batch_padding=False) == compatible_key

    source_sequence_lengths = [1, 400]
    key = runner._get_dynamic_capture_key(source_sequence_lengths, allow_batch_padding=False)
    assert key == small_key
    assert runner._get_capture_sequence_offsets(key) == [0, 511, 512]

    input_ids = torch.arange(401, dtype=torch.int32)
    inputs = runner.prepare_encoder_decoder_inputs(
        {
            "input_ids": input_ids,
            "position_ids": input_ids,
            "seq_lens": source_sequence_lengths,
        },
        key,
        source_sequence_lengths,
    )
    assert inputs["seq_lens"] == [400, 1]
    assert inputs["_encoder_source_to_slot"] == [1, 0]

    static_tensors = {
        "input_ids": torch.empty(512, dtype=torch.int32),
        "position_ids": torch.empty((1, 512), dtype=torch.int32),
    }
    runner._stage_encoder_decoder_inputs(key, inputs, static_tensors)
    expected_staged_ids = torch.zeros(512, dtype=torch.int32)
    expected_staged_ids[:400] = input_ids[1:]
    expected_staged_ids[511] = input_ids[0]
    torch.testing.assert_close(static_tensors["input_ids"], expected_staged_ids)
    torch.testing.assert_close(static_tensors["position_ids"][0], expected_staged_ids)

    fixed_slot_output = torch.arange(512).unsqueeze(1)
    restored_output = runner.restore_encoder_decoder_output(key, fixed_slot_output, inputs)
    expected_output = torch.cat((fixed_slot_output[511:512], fixed_slot_output[:400]))
    torch.testing.assert_close(restored_output, expected_output)


def _decoder_runner(
    *,
    short_long_seq_len_threshold: int | None = None,
    sparse_attention_config: BaseSparseAttentionConfig | None = None,
    private_metadata_buffers: bool = False,
) -> CUDAGraphRunner:
    """A generation-graph runner with capture disabled, so it allocates no device buffers."""
    config = CUDAGraphRunnerConfig(
        use_cuda_graph=False,
        cuda_graph_padding_enabled=False,
        cuda_graph_batch_sizes=[1, 2],
        max_cuda_graph_batch_size=2,
        batch_size=2,
        max_beam_width=1,
        max_num_tokens=2,
        num_seq_slots=2,
        use_mrope=False,
        spec_config=None,
        enable_attention_dp=False,
        original_max_total_draft_tokens=0,
        is_encoder_decoder=False,
        mapping=Mapping(),
        dist=None,
        sparse_attention_config=sparse_attention_config,
        short_long_seq_len_threshold=short_long_seq_len_threshold,
        private_metadata_buffers=private_metadata_buffers,
    )
    return CUDAGraphRunner(config)


def test_decoder_config_preserves_positional_arguments() -> None:
    mapping = Mapping()
    args = (True, False, [1, 2], 2, 1, 8, None, True, 0, False, False, 4, mapping, None, {1: 2})
    config = CUDAGraphRunnerConfig(*args, num_seq_slots=6)

    assert config.spec_config is None
    assert config.use_mrope
    assert config.mapping is mapping
    assert config.dynamic_draft_len_mapping == {1: 2}
    assert config.num_seq_slots == 6


def test_runner_can_clear_after_static_input_initialization_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace

    config = replace(_decoder_runner().config, use_cuda_graph=True)
    partially_built: list[CUDAGraphRunner] = []

    def fail_initialization(runner: CUDAGraphRunner) -> None:
        partially_built.append(runner)
        raise ValueError("static inputs rejected")

    monkeypatch.setattr(CUDAGraphRunner, "_create_shared_static_tensors", fail_initialization)
    with pytest.raises(ValueError, match="static inputs rejected"):
        CUDAGraphRunner(config)
    runner = partially_built.pop()
    runner.clear()
    assert not runner.forward_scratch_buffers.buffers


def _dsa_config(skip_indexer_for_short_seqs: bool) -> DeepSeekSparseAttentionConfig:
    return DeepSeekSparseAttentionConfig(
        index_topk=512, skip_indexer_for_short_seqs=skip_indexer_for_short_seqs
    )


def test_short_long_threshold_from_the_runner_config_wins() -> None:
    runner = _decoder_runner(
        short_long_seq_len_threshold=2_048, sparse_attention_config=_dsa_config(True)
    )

    assert runner.short_long_seq_len_threshold == 2_048


def test_short_long_threshold_is_derived_from_a_sparse_config_that_asks_for_the_split() -> None:
    runner = _decoder_runner(sparse_attention_config=_dsa_config(True))

    assert runner.short_long_seq_len_threshold == 512


@pytest.mark.parametrize(
    "sparse_attention_config",
    [None, _dsa_config(False)],
    ids=["dense", "dsa_without_split"],
)
def test_short_long_threshold_is_none_for_a_single_graph_family(sparse_attention_config) -> None:
    runner = _decoder_runner(sparse_attention_config=sparse_attention_config)

    assert runner.short_long_seq_len_threshold is None


def test_graph_metadata_uses_the_process_buffer_pool_by_default() -> None:
    assert _decoder_runner().cuda_graph_meta_buffers is get_memory_buffers()


def test_private_metadata_buffers_give_each_runner_its_own_pool() -> None:
    first = _decoder_runner(private_metadata_buffers=True)
    second = _decoder_runner(private_metadata_buffers=True)

    assert first.cuda_graph_meta_buffers is not get_memory_buffers()
    assert first.cuda_graph_meta_buffers is not second.cuda_graph_meta_buffers


def _patch_topk_single_pass_runner(
    monkeypatch: pytest.MonkeyPatch,
    runner_cls: type,
    runner_bufs: Buffers,
) -> list[torch.Tensor]:
    """Patch a CuTe-DSL top-k single-pass runner for CPU-only row_states zeroing tests."""

    from tensorrt_llm._torch.custom_ops import cute_dsl_custom_ops

    seen_states: list[torch.Tensor] = []

    def _fake_kernel(
        _input_values,
        row_states,
        _seq_lens,
        _output_indices,
        _output_values,
        *,
        _seen: list[torch.Tensor] = seen_states,
    ) -> None:
        _seen.append(row_states.clone())
        # Simulate an uninitialized / dirty storage state only cleared by zero_().
        row_states.fill_(0)

    def _dirty_empty(
        shape: tuple[int, ...],
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.uint8,
    ) -> torch.Tensor:
        return torch.full(shape, 0xFF, dtype=dtype)

    monkeypatch.setattr(runner_cls, "buffers", runner_bufs)
    monkeypatch.setattr(runner_cls, "_initialized_row_states_storages", weakref.WeakSet())
    monkeypatch.setattr(cute_dsl_custom_ops, "_get_num_sms", lambda: 2)
    monkeypatch.setattr(cute_dsl_custom_ops, "_query_max_cluster_size", lambda: 8)
    monkeypatch.setattr(
        runner_cls, "_get_chunk_config", classmethod(lambda cls, *a, **k: (16, 1, 1))
    )
    monkeypatch.setattr(runner_cls, "_compute_max_chunk", classmethod(lambda cls, *a, **k: (16, 1)))
    monkeypatch.setattr(runner_cls, "_compile", classmethod(lambda cls, *a, **k: None))
    key = (
        cute_dsl_custom_ops._TORCH_TO_CUTLASS_DTYPE[torch.float32],
        16,
        4,
        1,
        256,
        1,
        2,
        False,
    )
    monkeypatch.setitem(runner_cls.kernel_cache, key, _fake_kernel)
    monkeypatch.setattr(torch, "empty", _dirty_empty)
    return seen_states


def test_buffers_hardening_shared_pool_device_and_oom_eviction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch import memory_buffer_utils as mbu

    orig_empty = torch.empty

    def _cpu_empty(
        shape: tuple[int, ...],
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.uint8,
    ) -> torch.Tensor:
        return orig_empty(shape, dtype=dtype)

    use_pool_calls: list[object] = []
    active_pool: list[object] = []

    @contextlib.contextmanager
    def _track_use_mem_pool(pool: object):
        use_pool_calls.append(pool)
        active_pool.append(pool)
        try:
            yield
        finally:
            active_pool.pop()

    monkeypatch.setattr(torch.cuda.memory, "use_mem_pool", _track_use_mem_pool)
    monkeypatch.setattr(mbu, "_current_cuda_device_index", lambda: -1)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch, "empty", _cpu_empty)

    # 1. None or tuple graph-pool handles must not enter torch.cuda.memory.use_mem_pool;
    #    a valid MemPool enters use_mem_pool, falls back once on pool OOM, and propagates non-OOM.
    class _FakeMemPool:
        pass

    monkeypatch.setattr(torch.cuda, "MemPool", _FakeMemPool)
    fake_pool = _FakeMemPool()
    bufs = Buffers()
    with mbu.with_shared_pool(None):
        assert bufs.get_buffer([4], torch.int32, "a_none", reserve_buffer=False).shape == (4,)
    with mbu.with_shared_pool((0, 1)):
        view = bufs.get_buffer([4], torch.int32, "a_tuple", reserve_buffer=False)
    assert view.shape == (4,)
    assert use_pool_calls == []

    seen_pools: list[object] = []

    def _record_pool_empty(
        shape: tuple[int, ...],
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.uint8,
    ) -> torch.Tensor:
        seen_pools.append(active_pool[-1] if active_pool else None)
        return orig_empty(shape, dtype=dtype)

    monkeypatch.setattr(torch, "empty", _record_pool_empty)
    with mbu.with_shared_pool(fake_pool):
        assert bufs.get_buffer([4], torch.int32, "a_mempool", reserve_buffer=False).shape == (4,)
        with mbu.with_shared_pool(None):
            assert bufs.get_buffer([4], torch.int32, "a_override", reserve_buffer=False).shape == (
                4,
            )
        assert mbu.get_shared_pool() is fake_pool
    assert mbu.get_shared_pool() is None
    assert use_pool_calls == [fake_pool]
    assert seen_pools == [fake_pool, None]

    # Pool OOM retries once outside use_mem_pool.
    pool_oom_pools: list[object] = []

    def _pool_oom_then_default(
        shape: tuple[int, ...],
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.uint8,
    ) -> torch.Tensor:
        current = active_pool[-1] if active_pool else None
        pool_oom_pools.append(current)
        if current is fake_pool:
            raise torch.OutOfMemoryError("pool OOM")
        return orig_empty(shape, dtype=dtype)

    monkeypatch.setattr(torch, "empty", _pool_oom_then_default)
    with mbu.with_shared_pool(fake_pool):
        assert bufs.get_buffer([4], torch.int32, "a_pool_oom", reserve_buffer=False).shape == (4,)
    assert pool_oom_pools == [fake_pool, None]

    # Non-OOM errors inside use_mem_pool propagate without retrying outside the pool.
    non_oom_calls: list[object] = []

    def _pool_runtime_error(
        shape: tuple[int, ...],
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.uint8,
    ) -> torch.Tensor:
        non_oom_calls.append(active_pool[-1] if active_pool else None)
        raise RuntimeError("non-oom pool failure")

    monkeypatch.setattr(torch, "empty", _pool_runtime_error)
    with mbu.with_shared_pool(fake_pool):
        with pytest.raises(RuntimeError, match="non-oom pool failure"):
            bufs.get_buffer([4], torch.int32, "a_pool_err", reserve_buffer=False)
    assert non_oom_calls == [fake_pool]
    monkeypatch.setattr(torch, "empty", _cpu_empty)

    # 2. Blocks on another device are neither reused nor evicted for this device.
    other_dev_tensor = SimpleNamespace(numel=lambda: 64, get_device=lambda: 1)
    bufs.buffers["dev_buf"] = [BufferBlock(buffer=other_dev_tensor, is_reserved=False)]
    view_dev = bufs.get_buffer([4], torch.int32, "dev_buf", reserve_buffer=False)
    assert view_dev.numel() == 4
    assert any(b.buffer is other_dev_tensor for b in bufs.buffers["dev_buf"])

    # 3. OOM on allocation evicts unreserved blocks from OTHER buffer names, preserves
    #    reserved and foreign-device blocks, and retries once without empty_cache().
    bufs.buffers["idle_other"] = [
        BufferBlock(buffer=orig_empty((32,), dtype=torch.uint8), is_reserved=False)
    ]
    reserved_other = orig_empty((32,), dtype=torch.uint8)
    bufs.buffers["reserved_other"] = [BufferBlock(buffer=reserved_other, is_reserved=True)]
    empty_cache_calls: list[int] = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_cache_calls.append(1))

    attempts = {"count": 0}

    def _oom_once(
        shape: tuple[int, ...],
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.uint8,
    ) -> torch.Tensor:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise torch.OutOfMemoryError("simulated OOM")
        return orig_empty(shape, dtype=dtype)

    monkeypatch.setattr(torch, "empty", _oom_once)
    recovered = bufs.get_buffer([8], torch.int32, "new_buf", reserve_buffer=False)
    assert recovered.shape == (8,)
    assert attempts["count"] == 2
    assert empty_cache_calls == []
    assert "idle_other" not in bufs.buffers
    assert bufs.buffers["reserved_other"][0].buffer is reserved_other
    assert any(b.buffer is other_dev_tensor for b in bufs.buffers["dev_buf"])

    # 4. When only reserved or other-device blocks remain, OOM propagates without retry.
    bufs.buffers["new_buf"][0].is_reserved = True
    oom_calls = {"count": 0}

    def _always_oom(
        shape: tuple[int, ...],
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.uint8,
    ) -> torch.Tensor:
        oom_calls["count"] += 1
        raise torch.OutOfMemoryError("unrecoverable OOM")

    monkeypatch.setattr(torch, "empty", _always_oom)
    with pytest.raises(torch.OutOfMemoryError, match="unrecoverable OOM"):
        bufs.get_buffer([4], torch.int32, "no_evict_buf", reserve_buffer=False)
    assert oom_calls["count"] == 1
    assert empty_cache_calls == []

    # 5. During stream capture, same-name and cross-name eviction are both skipped
    #    (even when an unreserved same-name block is >= 1 GiB) so empty_cache() cannot run.
    bufs.buffers["idle_capture"] = [
        BufferBlock(buffer=orig_empty((16,), dtype=torch.uint8), is_reserved=False)
    ]
    large_same_name = SimpleNamespace(numel=lambda: 1024 * 1024 * 1024, get_device=lambda: -1)
    bufs.buffers["capture_buf"] = [BufferBlock(buffer=large_same_name, is_reserved=False)]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(torch.OutOfMemoryError, match="unrecoverable OOM"):
        bufs.get_buffer([1024 * 1024 * 1024 + 16], torch.uint8, "capture_buf", reserve_buffer=True)
    assert empty_cache_calls == []
    assert "idle_capture" in bufs.buffers
    assert any(b.buffer is large_same_name for b in bufs.buffers["capture_buf"])

    # 6. Top-k single-pass multi-CTA runners re-zero replacement row_states storage after
    #    eviction instead of relying on a process-wide boolean flag.
    from tensorrt_llm._torch.custom_ops import cute_dsl_custom_ops

    if hasattr(cute_dsl_custom_ops, "CuteDSLTopKDecodeSinglePassMultiCTARunner"):
        for runner_cls in (
            cute_dsl_custom_ops.CuteDSLTopKDecodeSinglePassMultiCTARunner,
            cute_dsl_custom_ops.CuteDSLTopKDecodeSinglePassMultiCTAClusterRunner,
        ):
            runner_bufs = Buffers()
            seen_states = _patch_topk_single_pass_runner(monkeypatch, runner_cls, runner_bufs)
            monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

            inp = torch.zeros((2, 16), dtype=torch.float32)
            seq_lens = torch.tensor([16, 16], dtype=torch.int32)
            # Capture-time zero_() must not mark the storage initialized before an eager launch.
            monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
            runner_cls.forward(inp, seq_lens, top_k=4, next_n=1)
            assert len(seen_states) == 1
            assert torch.all(seen_states[0] == 0)
            assert len(runner_cls._initialized_row_states_storages) == 0

            # Eager call on the same unexecuted storage re-zeros it and marks it initialized.
            for blk in runner_bufs.buffers[runner_cls._row_states_buffer_name]:
                blk.buffer.fill_(0xFF)
                blk.is_reserved = False
            monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
            runner_cls.forward(inp, seq_lens, top_k=4, next_n=1)
            assert len(seen_states) == 2
            assert torch.all(seen_states[1] == 0)
            assert len(runner_cls._initialized_row_states_storages) == 1

            # Evict the unreserved row_states block; replacement storage arrives filled with -1.
            runner_bufs._evict_unreserved()
            runner_cls.forward(inp, seq_lens, top_k=4, next_n=1)
            assert len(seen_states) == 3
            assert torch.all(seen_states[2] == 0)


def _generation_batch(*num_tokens: int) -> ScheduledRequests:
    batch = ScheduledRequests()
    batch.generation_requests = [
        LlmRequest(
            request_id=request_id,
            max_new_tokens=4,
            input_tokens=list(range(tokens)),
            sampling_config=SamplingConfig(),
            seq_slot=request_id,
            is_streaming=False,
        )
        for request_id, tokens in enumerate(num_tokens)
    ]
    return batch


@pytest.mark.parametrize(
    ("num_tokens", "short"),
    [((100,), True), ((100, 2_048), True), ((100, 2_049), False), ((4_000,), False)],
)
def test_seq_len_mode_splits_at_the_configured_threshold(num_tokens, short) -> None:
    runner = _decoder_runner(short_long_seq_len_threshold=2_048)

    assert runner._get_seq_len_mode(_generation_batch(*num_tokens)) is short


def test_seq_len_mode_is_long_without_a_threshold() -> None:
    runner = _decoder_runner()

    assert runner._get_seq_len_mode(_generation_batch(1)) is False


class SparseGraphKeyTestCase(unittest.TestCase):
    def test_sparse_sequence_mode_uses_promoted_context_cursor(self) -> None:
        sparse_config = Mock(spec=SeqLenAwareSparseAttentionConfig)
        sparse_config.needs_separate_short_long_cuda_graphs.return_value = True
        sparse_config.seq_len_threshold = 16
        runner = _empty_runner()
        runner.sparse_config = sparse_config
        runner.spec_config = None
        runner.graphs = {}
        runner.graph_outputs = {}
        runner.graph_metadata = {}
        runner.padding_dummy_requests = {}
        runner.memory_pool = None

        request = _make_request_stub(7, prompt_len=8)
        request.py_batch_idx = 0
        request.max_beam_num_tokens = 64
        batch = ScheduledRequests()
        batch.generation_requests = [request]
        overlap_state = SimpleNamespace(new_tokens=object())

        self.assertTrue(
            runner._get_seq_len_mode(batch, overlap_state, frozenset({request.py_request_id}))
        )
        self.assertFalse(runner._get_seq_len_mode(batch, overlap_state, frozenset()))


def _overlap_spec_batch(max_draft_len: int, *num_tokens: int) -> tuple:
    """A decode batch under the overlap scheduler with speculative decoding: each request has a previous batch, and the
    in-flight step's sampled tokens and drafts are device tensors the host has not read yet."""
    batch = _generation_batch(*num_tokens)
    for request in batch.generation_requests:
        request.py_batch_idx = 0
    tensors = object.__new__(SampleStateTensorsSpec)
    tensors.new_tokens = torch.zeros(1, len(num_tokens), 1, dtype=torch.int32)
    tensors.next_draft_tokens = torch.zeros(len(num_tokens), max_draft_len, dtype=torch.int32)
    return batch, tensors


@pytest.mark.parametrize("max_draft_len", [1, 3])
def test_identity_short_mode_keeps_every_attended_token_within_the_topk_span(max_draft_len) -> None:
    """With the identity threshold (top-k span minus one generation step's tokens), a decode step the runner keys short
    attends at most top-k blocks for every verify token, whatever the in-flight step accepted. The host knows a
    request's tokens up to the step before the in-flight one; the in-flight step accepts a in [1, draft + 1] tokens and
    this step adds draft more, so its last verify token attends T + a + draft tokens. The bare top-k span let a
    request attend one block past it (bug B: identity steps at 2049 tokens)."""
    span = 16 * 128
    tokens_per_step = max_draft_len + 1
    spec_config = SimpleNamespace(max_draft_len=max_draft_len, _use_shared_kv_cache=True)

    def worst_attended(host_tokens: int) -> int:
        return host_tokens + tokens_per_step + max_draft_len

    def short(threshold: int, host_tokens: int) -> bool:
        runner = _decoder_runner(short_long_seq_len_threshold=threshold)
        runner.spec_config = spec_config
        batch, tensors = _overlap_spec_batch(max_draft_len, host_tokens)
        return runner._get_seq_len_mode(batch, tensors)

    for host_tokens in range(span - 4 * tokens_per_step, span + 1):
        if short(span - tokens_per_step, host_tokens):
            assert worst_attended(host_tokens) <= span, host_tokens
    # The unpadded span keys a request short whose worst case attends past it.
    assert any(
        short(span, t) and worst_attended(t) > span
        for t in range(span - 4 * tokens_per_step, span + 1)
    )


@pytest.mark.parametrize("same_pack", [False, True])
@pytest.mark.parametrize("replay_fails", [False, True])
def test_replay_defers_copies_only_to_its_captured_pack(monkeypatch, same_pack, replay_fails):
    key = KeyType(batch_size=1, draft_len=0)
    captured = Mock()
    active = captured if same_pack else Mock()
    queued = []
    metadata = object()
    inputs = {
        "attn_metadata": metadata,
        "input_ids": torch.zeros(1),
        "position_ids": torch.zeros(1, 1),
    }
    runner = _empty_runner()
    runner.graph_metadata = {key: {"attn_metadata": metadata, "spec_metadata": None}}
    runner.shared_static_tensors = inputs
    runner.config = SimpleNamespace(use_mrope=False, stage_decode_inputs=False)
    runner._check_strict_buffer_stability = lambda meta: None
    runner._get_num_tokens_for_key = lambda key: 1
    runner._step_input_prologue_keys = {key: captured}
    runner._prologue_copiers = {}
    runner._pre_replay_hooks = []
    runner._hostfunc_graph_keys = set()

    def replay():
        queued.append("replay")
        if replay_fails:
            raise RuntimeError("replay failed")

    runner.graphs = {key: SimpleNamespace(replay=replay, reset=lambda: None)}
    runner.graph_outputs = {key: None}
    captured.on_graph_replay.side_effect = lambda: queued.append("release")
    monkeypatch.setattr(
        cuda_graph_runner_module.step_inputs, "is_active", lambda pack: pack is active
    )
    monkeypatch.setattr(
        cuda_graph_runner_module.step_inputs, "flush", lambda *, in_graph: queued.append(in_graph)
    )
    if replay_fails:
        with pytest.raises(RuntimeError, match="replay failed"):
            runner.replay(key, inputs)
    else:
        runner.replay(key, inputs)
    assert queued == [same_pack, "replay", "release"]
    if same_pack:
        captured.quiesce_graph_window.assert_not_called()
    else:
        captured.quiesce_graph_window.assert_called_once_with()


@pytest.mark.cpu_only
def test_forward_scratch_is_released_with_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch import nccl_window_graph

    runner = _empty_runner()
    runner.memory_pool = (77, 1)
    runner.graphs = {}
    runner.graph_outputs = {}
    runner._step_input_prologue_keys = {}
    runner._prologue_copiers = {}
    runner._hostfunc_graph_keys = set()
    runner.forward_scratch_buffers = Buffers()
    runner.cuda_graph_meta_buffers = Buffers()
    scratch = torch.empty(16)
    private_meta = torch.empty(16)
    pool_owned = torch.empty(16)
    other_pool_owned = torch.empty(16)
    untagged = torch.empty(16)
    scratch_ref = weakref.ref(scratch)
    private_meta_ref = weakref.ref(private_meta)
    pool_owned_ref = weakref.ref(pool_owned)
    other_pool_ref = weakref.ref(other_pool_owned)
    untagged_ref = weakref.ref(untagged)

    runner.forward_scratch_buffers.buffers["scratch"] = [
        BufferBlock(buffer=scratch, is_reserved=True)
    ]
    runner.cuda_graph_meta_buffers.buffers["meta"] = [
        BufferBlock(buffer=private_meta, is_reserved=True)
    ]
    global_buffers = get_memory_buffers()
    global_buffers.buffers["__test_graph_pool_lifecycle__"] = [
        BufferBlock(buffer=pool_owned, is_reserved=True, pool_id=(77, 1)),
        BufferBlock(buffer=other_pool_owned, is_reserved=True, pool_id=(77, 2)),
        BufferBlock(buffer=untagged, is_reserved=True, pool_id=None),
    ]
    runner.graph_metadata = {
        0: {"attn_metadata": SimpleNamespace(forward_scratch={"scratch": scratch})}
    }
    runner.reset_padding_dummies = lambda: None
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        nccl_window_graph.torch.ops.trtllm, "release_nccl_window_graph_owner", lambda _: None
    )
    del scratch, private_meta, pool_owned, other_pool_owned, untagged

    try:
        # 1. Finalizer path (release_nccl_window_owners=False) clears only private Buffers
        #    and queues the dead pool via lock-free retire_pool() without mutating global
        #    Buffers in place; the next outermost Buffers operation flushes it.
        runner.clear(release_nccl_window_owners=False)
        assert scratch_ref() is None
        assert private_meta_ref() is None
        assert pool_owned_ref() is not None
        assert other_pool_ref() is not None
        assert untagged_ref() is not None
        assert not runner.forward_scratch_buffers.buffers
        assert not runner.cuda_graph_meta_buffers.buffers
        global_buffers.clear_for_pool((77, 99))
        assert pool_owned_ref() is None
        assert other_pool_ref() is not None
        assert untagged_ref() is not None

        # 2. Coordinated clear() with shared cuda_graph_meta_buffers releases only blocks
        #    owned by runner.memory_pool and keeps untagged and other-pool blocks intact.
        pool_owned_coord = torch.empty(16)
        pool_owned_coord_ref = weakref.ref(pool_owned_coord)
        global_buffers.buffers["__test_graph_pool_lifecycle__"].append(
            BufferBlock(buffer=pool_owned_coord, is_reserved=True, pool_id=(77, 1))
        )
        del pool_owned_coord
        runner.memory_pool = (77, 1)
        runner.cuda_graph_meta_buffers = global_buffers
        runner.clear()
        assert pool_owned_coord_ref() is None
        assert other_pool_ref() is not None
        assert untagged_ref() is not None
        assert len(global_buffers.buffers["__test_graph_pool_lifecycle__"]) == 2
    finally:
        global_buffers.buffers.pop("__test_graph_pool_lifecycle__", None)


@pytest.mark.cpu_only
def test_buffers_capture_pool_isolation_and_reentrant_clears(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Capture-pool tagging, retired-pool deferral, re-entrant clears, and finalization safety."""

    from tensorrt_llm._torch import memory_buffer_utils as mbu

    orig_empty = torch.empty
    monkeypatch.setattr(mbu, "_current_cuda_device_index", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(
        torch,
        "empty",
        lambda shape, *, device=None, dtype=torch.uint8: orig_empty(shape, dtype=dtype),
    )
    local_bufs = Buffers()
    pool_a_unreserved = orig_empty((8,), dtype=torch.uint8)
    local_bufs.buffers["iso"] = [
        BufferBlock(buffer=pool_a_unreserved, is_reserved=False, pool_id=(1, 1)),
        BufferBlock(buffer=orig_empty((64,), dtype=torch.uint8), is_reserved=True, pool_id=(1, 2)),
    ]
    with mbu.with_capture_pool((1, 2)):
        reused = local_bufs.get_buffer([4], torch.uint8, "iso", True)
        assert reused.untyped_storage().data_ptr() == (
            local_bufs.buffers["iso"][1].buffer.untyped_storage().data_ptr()
        )
        fresh = local_bufs.get_buffer([128], torch.uint8, "iso", True)
        assert fresh.numel() == 128
        assert local_bufs.buffers["iso"][-1].pool_id == (1, 2)
    # Plain torch.cuda.graph capture (is_capturing=True, capture_pool=None) must
    # skip tagged blocks in both lookup and eviction.
    with mbu.with_capture_pool(None):
        plain_capture = local_bufs.get_buffer([4], torch.uint8, "iso", True)
        assert plain_capture.untyped_storage().data_ptr() not in {
            b.buffer.untyped_storage().data_ptr()
            for b in local_bufs.buffers["iso"]
            if b.pool_id is not None
        }
        assert local_bufs.buffers["iso"][-1].pool_id is None
    # Pool (1, 2)'s and plain capture's misses must not evict pool (1, 1)'s unreserved block.
    assert any(b.buffer is pool_a_unreserved for b in local_bufs.buffers["iso"])
    with mbu.with_capture_pool((1, 1)):
        reused_a = local_bufs.get_buffer([8], torch.uint8, "iso", False)
        assert reused_a.untyped_storage().data_ptr() == (
            pool_a_unreserved.untyped_storage().data_ptr()
        )

    # Retired pool blocks must be flushed before the first lookup after a finalizer.
    retired_block = orig_empty((16,), dtype=torch.uint8)
    retired_ref = weakref.ref(retired_block)
    local_bufs.buffers["retired_first_lookup"] = [
        BufferBlock(buffer=retired_block, is_reserved=True, pool_id=(9, 1))
    ]
    del retired_block
    local_bufs.retire_pool((9, 1))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    fresh_after_retire = local_bufs.get_buffer([8], torch.uint8, "retired_first_lookup", False)
    assert fresh_after_retire.shape == (8,)
    assert retired_ref() is None
    assert all(b.pool_id != (9, 1) for b in local_bufs.buffers["retired_first_lookup"])

    # Re-entrant clear_for_pool (e.g. from a GC finalizer during get_buffer)
    # defers release until get_buffer exits instead of mutating live blocks.
    reentrant_backing = orig_empty((16,), dtype=torch.uint8)
    reentrant_triggered = {"done": False}

    class _TriggerBuf:
        def numel(self) -> int:
            if not reentrant_triggered["done"]:
                reentrant_triggered["done"] = True
                local_bufs.clear_for_pool((2, 1))
            return reentrant_backing.numel()

        def __getitem__(self, item: slice) -> torch.Tensor:
            return reentrant_backing[item]

    local_bufs.buffers["reentrant"] = [
        BufferBlock(buffer=_TriggerBuf(), is_reserved=True, pool_id=(2, 1))
    ]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    reentrant_view = local_bufs.get_buffer([4], torch.uint8, "reentrant", False)
    assert reentrant_view.shape == (4,)
    assert "reentrant" not in local_bufs.buffers

    # Re-entrant clear_for_pool triggered during another clear (via __del__ on a
    # released buffer) must defer and flush cleanly without restoring buffer=None blocks.
    class _ClearOnDel:
        def numel(self) -> int:
            return 8

        def __del__(self) -> None:
            local_bufs.clear_for_pool((3, 2))

    local_bufs.buffers["clear_outer"] = [
        BufferBlock(buffer=_ClearOnDel(), is_reserved=True, pool_id=(3, 1))
    ]
    local_bufs.buffers["clear_inner"] = [
        BufferBlock(buffer=orig_empty((8,), dtype=torch.uint8), is_reserved=True, pool_id=(3, 2))
    ]
    local_bufs.clear_for_pool((3, 1))
    assert "clear_outer" not in local_bufs.buffers
    assert "clear_inner" not in local_bufs.buffers

    # Pending retired pools are NOT flushed (no CUDA tensor drop) during stream capture,
    # retired blocks are skipped on capture lookup, and flush happens on the next eager call.
    local_bufs.buffers["retired_during_capture"] = [
        BufferBlock(buffer=orig_empty((16,), dtype=torch.uint8), is_reserved=True, pool_id=(4, 1))
    ]
    local_bufs.retire_pool((4, 1))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with mbu.with_capture_pool((4, 2)):
        cap_view = local_bufs.get_buffer([8], torch.uint8, "retired_during_capture", True)
    assert cap_view.shape == (8,)
    assert (4, 1) in local_bufs._pending_clear_pools
    assert any(blk.pool_id == (4, 1) for blk in local_bufs.buffers["retired_during_capture"])
    assert any(blk.pool_id == (4, 2) for blk in local_bufs.buffers["retired_during_capture"])
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    local_bufs.get_buffer([4], torch.uint8, "retired_during_capture", False)
    assert (4, 1) not in local_bufs._pending_clear_pools
    assert all(blk.pool_id != (4, 1) for blk in local_bufs.buffers["retired_during_capture"])

    # Buffers._allocate_raw tags shared_pool allocations with shared_pool's id,
    # even when an ambient capture pool is bound.
    class _SharedMemPool:
        id = (55, 7)

    monkeypatch.setattr(torch.cuda, "MemPool", _SharedMemPool)
    monkeypatch.setattr(mbu, "_shared_pool", _SharedMemPool())
    monkeypatch.setattr(
        torch.cuda.memory,
        "use_mem_pool",
        lambda _pool: contextlib.nullcontext(),
    )
    _, shared_tag = Buffers._allocate_raw(16, active_capture_pool=(99, 1))
    assert shared_tag == (55, 7)
    monkeypatch.setattr(mbu, "_shared_pool", None)

    # defer_cyclic_gc() and Buffers.clear_all() bypass locks while finalizing.
    assert isinstance(mbu.defer_cyclic_gc(_is_finalizing=lambda: True), contextlib.nullcontext)
    fin_bufs = Buffers()
    fin_bufs.buffers["fin"] = [
        BufferBlock(buffer=orig_empty((8,), dtype=torch.uint8), is_reserved=True, pool_id=(6, 1))
    ]
    fin_bufs.retire_pool((6, 1))

    class _NeverLock:
        def __enter__(self) -> None:
            raise AssertionError("_lock acquired while finalizing")

        def __exit__(self, *args: object) -> None:
            raise AssertionError("_lock released while finalizing")

    fin_bufs._lock = _NeverLock()
    fin_bufs.clear_all(_is_finalizing=lambda: True)
    assert not fin_bufs.buffers
    assert not fin_bufs._pending_clear_pools


@pytest.mark.cpu_only
def test_runner_clear_forgets_minimax_m3_block_offsets(monkeypatch: pytest.MonkeyPatch) -> None:
    """clear() asks target and draft managers to drop unchanged-copy entries for retired offsets."""
    from tensorrt_llm._torch import nccl_window_graph
    from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.cache_manager import (
        MiniMaxM3DraftKVCacheView,
        MiniMaxM3KVCacheManagerV2,
    )

    runner = _empty_runner()
    runner.memory_pool = None
    runner.graphs = {}
    runner.graph_outputs = {}
    runner._step_input_prologue_keys = {}
    runner._prologue_copiers = {}
    runner._hostfunc_graph_keys = set()
    runner.forward_scratch_buffers = Buffers()
    runner.cuda_graph_meta_buffers = Buffers()
    runner.reset_padding_dummies = lambda: None
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        nccl_window_graph.torch.ops.trtllm, "release_nccl_window_graph_owner", lambda _: None
    )

    target_offsets = torch.empty((8,), dtype=torch.int32)
    draft_offsets = torch.empty((8,), dtype=torch.int32)
    target_ptr = target_offsets.untyped_storage().data_ptr()
    draft_ptr = draft_offsets.untyped_storage().data_ptr()
    target_mgr = object.__new__(MiniMaxM3KVCacheManagerV2)
    target_mgr._unchanged_copies = {target_ptr: object(), 999: object()}
    draft_mgr = object.__new__(MiniMaxM3DraftKVCacheView)
    draft_mgr._unchanged_copies = {draft_ptr: object(), 888: object()}
    runner.graph_metadata = {
        0: {
            "attn_metadata": SimpleNamespace(
                kv_cache_manager=target_mgr,
                kv_cache_block_offsets=target_offsets,
                draft_kv_cache_manager=draft_mgr,
                draft_kv_cache_block_offsets=draft_offsets,
            )
        }
    }
    runner.clear()
    assert target_ptr not in target_mgr._unchanged_copies
    assert 999 in target_mgr._unchanged_copies
    assert draft_ptr not in draft_mgr._unchanged_copies
    assert 888 in draft_mgr._unchanged_copies


@pytest.mark.cpu_only
@pytest.mark.parametrize("initial_gc_enabled", [True, False])
def test_defer_cyclic_gc_epoch_and_interrupt_recovery(
    monkeypatch: pytest.MonkeyPatch, initial_gc_enabled: bool
) -> None:
    """_DeferCyclicGC preserves GC enabled state across overlapping epochs and interrupts."""
    from tensorrt_llm._torch import memory_buffer_utils as mbu

    original_gc_enabled = gc.isenabled()
    monkeypatch.setattr(mbu, "_gc_defer_depth", 0)
    monkeypatch.setattr(mbu, "_gc_deferred_enable", False)
    monkeypatch.setattr(mbu, "_gc_defer_was_enabled", False)
    monkeypatch.setattr(mbu, "_gc_waiters", set())

    class _InterruptingWaiters(set):
        def __init__(self) -> None:
            super().__init__()
            self.raise_on_add = False
            self.raise_on_discard = False

        def add(self, value: object) -> None:
            super().add(value)
            if self.raise_on_add:
                self.raise_on_add = False
                raise RuntimeError("interrupt after add")

        def discard(self, value: object) -> None:
            super().discard(value)
            if self.raise_on_discard:
                self.raise_on_discard = False
                raise RuntimeError("interrupt after discard")

    try:
        # 1. Overlapping epoch change keeps GC enabled when an earlier scope enabled it.
        if initial_gc_enabled:
            after_isenabled: list[object] = []
            after_disable: list[object] = []

            class _EpochGcProxy:
                def isenabled(self) -> bool:
                    res = gc.isenabled()
                    if after_isenabled:
                        step = after_isenabled.pop(0)
                        assert callable(step)
                        step()
                    return res

                def disable(self) -> None:
                    gc.disable()
                    if after_disable:
                        step = after_disable.pop(0)
                        assert callable(step)
                        step()

                def enable(self) -> None:
                    gc.enable()

            gc.enable()
            monkeypatch.setattr(mbu, "gc", _EpochGcProxy())
            scope_a, scope_b, scope_c = (
                mbu.defer_cyclic_gc(),
                mbu.defer_cyclic_gc(),
                mbu.defer_cyclic_gc(),
            )
            scope_a.__enter__()
            after_isenabled.append(lambda: scope_a.__exit__(None, None, None))
            after_disable.append(lambda: scope_c.__enter__())
            scope_b.__enter__()
            scope_c.__exit__(None, None, None)
            scope_b.__exit__(None, None, None)
            assert gc.isenabled()
            assert mbu._gc_defer_depth == 0
            assert not mbu._gc_waiters
            monkeypatch.setattr(mbu, "gc", gc)

        if initial_gc_enabled:
            gc.enable()
        else:
            gc.disable()

        # 2. Interrupt after _gc_waiters.add / _gc_waiters.discard restores state.
        waiters = _InterruptingWaiters()
        monkeypatch.setattr(mbu, "_gc_waiters", waiters)
        waiters.raise_on_add = True
        with pytest.raises(RuntimeError, match="interrupt after add"):
            with mbu.defer_cyclic_gc():
                pytest.fail("body must not run")
        assert gc.isenabled() == initial_gc_enabled
        assert mbu._gc_defer_depth == 0
        assert not waiters

        waiters.raise_on_discard = True
        with pytest.raises(RuntimeError, match="interrupt after discard"):
            with mbu.defer_cyclic_gc():
                pytest.fail("body must not run")
        assert gc.isenabled() == initial_gc_enabled
        assert mbu._gc_defer_depth == 0
        assert not waiters

        # 3. Pre-lock disable() interrupted while another scope registers concurrently,
        #    and last-exit re-disable interrupted for a racing waiter.
        monkeypatch.setattr(mbu, "_gc_waiters", set())
        disable_hooks: list[object] = []
        enable_hooks: list[object] = []

        class _HookGcProxy:
            def isenabled(self) -> bool:
                return gc.isenabled()

            def disable(self) -> None:
                gc.disable()
                if disable_hooks:
                    fn = disable_hooks.pop(0)
                    assert callable(fn)
                    fn()

            def enable(self) -> None:
                gc.enable()
                if enable_hooks:
                    fn = enable_hooks.pop(0)
                    assert callable(fn)
                    fn()

        monkeypatch.setattr(mbu, "gc", _HookGcProxy())
        scope_other = mbu.defer_cyclic_gc()

        def _enter_other_then_raise() -> None:
            scope_other.__enter__()
            raise RuntimeError("interrupt after pre-lock disable")

        disable_hooks.append(_enter_other_then_raise)
        with pytest.raises(RuntimeError, match="interrupt after pre-lock disable"):
            with mbu.defer_cyclic_gc():
                pytest.fail("body must not run")
        scope_other.__exit__(None, None, None)
        assert gc.isenabled() == initial_gc_enabled
        assert mbu._gc_defer_depth == 0
        assert not mbu._gc_waiters

        if initial_gc_enabled:
            stand_in = object()

            def _add_stand_in() -> None:
                mbu._gc_waiters.add(stand_in)
                disable_hooks.append(
                    lambda: (_ for _ in ()).throw(RuntimeError("interrupt after re-disable"))
                )

            enable_hooks.append(_add_stand_in)
            with pytest.raises(RuntimeError, match="interrupt after re-disable"):
                with mbu.defer_cyclic_gc():
                    pass
            mbu._gc_waiters.discard(stand_in)
            with mbu.defer_cyclic_gc():
                pass
            assert gc.isenabled() is True
            assert mbu._gc_defer_depth == 0
            assert not mbu._gc_waiters

        # 4. Persistent disable failure terminates promptly instead of retrying forever.
        class _AlwaysFailDisable:
            def isenabled(self) -> bool:
                return gc.isenabled()

            def disable(self) -> None:
                gc.disable()
                raise RuntimeError("persistent disable failure")

            def enable(self) -> None:
                gc.enable()

        monkeypatch.setattr(mbu, "gc", _AlwaysFailDisable())
        with pytest.raises(RuntimeError, match="persistent disable failure"):
            with mbu.defer_cyclic_gc():
                pytest.fail("body must not run")
        assert gc.isenabled() == initial_gc_enabled
        assert mbu._gc_defer_depth == 0
        assert not mbu._gc_waiters
    finally:
        if original_gc_enabled:
            gc.enable()
        else:
            gc.disable()


@pytest.mark.cpu_only
def test_nccl_window_graph_and_breakable_capture_pool_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """nccl_window_graph_capture and BreakableCUDAGraphCapture bind and release pool-tagged Buffers."""
    from tensorrt_llm._torch import nccl_window_graph
    from tensorrt_llm._torch.memory_buffer_utils import get_capture_pool
    from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph.breakable_cuda_graph import (
        BreakableCUDAGraph,
        BreakableCUDAGraphCapture,
    )

    with nccl_window_graph._pool_owners_lock:
        saved_owners = dict(nccl_window_graph._pool_owners)
        nccl_window_graph._pool_owners.clear()

    @contextlib.contextmanager
    def _fake_graph(_graph: object, *, pool: tuple[int, int], **_kwargs: object) -> Iterator[None]:
        yield

    monkeypatch.setattr(
        nccl_window_graph.torch.ops.trtllm, "set_nccl_window_graph_owner", lambda _: None
    )
    monkeypatch.setattr(
        nccl_window_graph.torch.ops.trtllm, "get_nccl_window_buffer_release_epoch", lambda: 0
    )
    monkeypatch.setattr(
        nccl_window_graph.torch.ops.trtllm,
        "promote_nccl_window_buffer_releases",
        lambda _dev, _ep: None,
    )
    monkeypatch.setattr(
        nccl_window_graph.torch.ops.trtllm, "release_nccl_window_graph_owner", lambda _: None
    )
    monkeypatch.setattr(nccl_window_graph.torch.cuda, "graph", _fake_graph)
    monkeypatch.setattr(nccl_window_graph.torch.cuda, "current_device", lambda: 0)

    bufs = get_memory_buffers()
    try:
        pool = (54321, 9876)
        other_pool = (54321, 9877)
        seen_pools: list[tuple[int, int] | None] = []
        assert get_capture_pool() is None
        with nccl_window_graph.nccl_window_graph_capture(object(), pool):
            seen_pools.append(get_capture_pool())
        assert seen_pools == [pool]
        assert get_capture_pool() is None

        bufs.buffers["__test_nccl_graph_pool__"] = [
            BufferBlock(buffer=torch.empty(8), is_reserved=True, pool_id=pool),
            BufferBlock(buffer=torch.empty(8), is_reserved=True, pool_id=other_pool),
        ]
        nccl_window_graph.release_nccl_window_graph_owner(pool)
        assert [b.pool_id for b in bufs.buffers["__test_nccl_graph_pool__"]] == [other_pool]
        nccl_window_graph.abandon_nccl_window_graph_owner(other_pool)
        assert "__test_nccl_graph_pool__" not in bufs.buffers

        # BreakableCUDAGraphCapture allocates distinct default pools and releases standalone
        # local pools on reset while leaving caller-supplied pools intact.
        handles = iter([(101, 1), (101, 2), (101, 3), (101, 4)])
        monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: next(handles))
        assert BreakableCUDAGraphCapture(BreakableCUDAGraph())._pool == (101, 1)
        assert BreakableCUDAGraphCapture(BreakableCUDAGraph())._pool == (101, 2)

        class _FakeSegment:
            def capture_begin(self, *, pool: object, capture_error_mode: str = "global") -> None:
                pass

            def capture_end(self) -> None:
                pass

            def reset(self) -> None:
                pass

        monkeypatch.setattr(torch.cuda, "CUDAGraph", _FakeSegment)
        monkeypatch.setattr(torch.cuda, "current_stream", lambda: object())
        for _ in range(2):
            g = BreakableCUDAGraph()
            with BreakableCUDAGraphCapture(g) as cap:
                bufs.buffers["__test_standalone_bcg__"] = [
                    BufferBlock(buffer=torch.empty(8), is_reserved=True, pool_id=cap._pool)
                ]
            assert cap._pool in nccl_window_graph._pool_owners
            g.reset()
            assert cap._pool not in nccl_window_graph._pool_owners
            assert "__test_standalone_bcg__" not in bufs.buffers

        caller_pool = (101, 99)
        g_caller = BreakableCUDAGraph()
        with BreakableCUDAGraphCapture(g_caller, pool=caller_pool):
            bufs.buffers["__test_standalone_bcg__"] = [
                BufferBlock(buffer=torch.empty(8), is_reserved=True, pool_id=caller_pool)
            ]
        g_caller.reset()
        assert caller_pool in nccl_window_graph._pool_owners
        assert "__test_standalone_bcg__" in bufs.buffers
    finally:
        bufs.buffers.pop("__test_nccl_graph_pool__", None)
        bufs.buffers.pop("__test_standalone_bcg__", None)
        with nccl_window_graph._pool_owners_lock:
            nccl_window_graph._pool_owners.clear()
            nccl_window_graph._pool_owners.update(saved_owners)


@pytest.mark.cpu_only
def test_capture_failure_rollback_in_encoder_and_breakable_runners(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failed initial captures reset partial graphs and abandon/clear newly created pools."""
    from tensorrt_llm._torch.models import multimodal_encoder_graph as mm_graph_mod
    from tensorrt_llm._torch.pyexecutor import breakable_cuda_graph_runner as bcg_runner_mod

    abandoned: list[object] = []
    reset_graphs: list[object] = []

    class _FakeGraph:
        def __init__(self, pool_val: tuple[int, int]) -> None:
            self._pool_val = pool_val

        def pool(self) -> tuple[int, int]:
            return self._pool_val

        def reset(self) -> None:
            reset_graphs.append(self)

    # 1. EncoderCUDAGraphRunner post-capture failure abandons pool only on first capture.
    monkeypatch.setattr(
        cuda_graph_runner_module, "abandon_nccl_window_graph_owner", abandoned.append
    )
    monkeypatch.setattr(
        cuda_graph_runner_module,
        "nccl_window_graph_capture",
        lambda *_a, **_k: contextlib.nullcontext(),
    )
    monkeypatch.setattr(
        cuda_graph_runner_module,
        "discard_nccl_window_tensor_outputs",
        lambda *_a, **_k: contextlib.nullcontext(),
    )
    monkeypatch.setattr(
        cuda_graph_runner_module, "with_multi_stream", lambda *_a: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        cuda_graph_runner_module, "piecewise_cuda_graph", lambda *_a: contextlib.nullcontext()
    )
    enc = EncoderCUDAGraphRunner.__new__(EncoderCUDAGraphRunner)
    enc.feature_mode = False
    enc.is_warmup_only = False
    enc.WARMUP_STEPS = 0
    enc.memory_pool = None
    enc.graphs = {}
    enc.graph_outputs = {}
    enc.graph_metadata = {}
    enc._prepare_token_capture = lambda key, inp: (inp, None)
    enc._get_capture_stream = lambda: None
    enc._contains_nested_tensor = lambda _out: True
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: (31, 1))
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: _FakeGraph((31, 1)))
    with pytest.raises(TypeError, match="nested tensor"):
        enc.capture((1, 1, 1), lambda _inp: object(), {"attn_metadata": object()})
    assert len(reset_graphs) == 1
    assert abandoned == [(31, 1)]
    assert enc.memory_pool is None

    # Existing pool with prior graphs is preserved when a later capture fails post-capture.
    enc.memory_pool = (31, 2)
    enc.graphs[(1, 2, 1)] = _FakeGraph((31, 2))
    with pytest.raises(TypeError, match="nested tensor"):
        enc.capture((1, 3, 1), lambda _inp: object(), {"attn_metadata": object()})
    assert len(reset_graphs) == 2
    assert abandoned == [(31, 1)]
    assert enc.memory_pool == (31, 2)

    # 2. MultimodalEncoderGraphRunner.capture_all() failure on the second bucket resets
    #    the first bucket's graph and abandons the newly created pool.
    mm_abandoned: list[object] = []
    mm_resets: list[object] = []
    monkeypatch.setattr(mm_graph_mod, "abandon_nccl_window_graph_owner", mm_abandoned.append)
    mm_runner = mm_graph_mod.MultimodalEncoderGraphRunner.__new__(
        mm_graph_mod.MultimodalEncoderGraphRunner
    )
    bucket_1 = mm_graph_mod.EncoderGraphKey(total_tokens=16, num_contexts=1)
    bucket_2 = mm_graph_mod.EncoderGraphKey(total_tokens=32, num_contexts=1)
    mm_runner._buckets = [bucket_1, bucket_2]
    mm_runner._captured = {}
    mm_runner._memory_pool = None
    mm_runner._padded_key_for_bucket = lambda b: b
    mm_runner._dummy_padded_seq_lengths = lambda b, k: [b.total_tokens]
    mm_attempts = {"n": 0}

    def _fake_mm_capture_key(key, _seq_lens, _dev) -> None:
        mm_attempts["n"] += 1
        if mm_attempts["n"] == 1:
            g = SimpleNamespace(reset=lambda: mm_resets.append(key))
            mm_runner._captured[key] = SimpleNamespace(graph=g)
            mm_runner._memory_pool = (41, 1)
            return
        raise RuntimeError("second bucket failed")

    mm_runner._capture_key = _fake_mm_capture_key
    with pytest.raises(RuntimeError, match="second bucket failed"):
        mm_runner.capture_all(torch.device("cpu"))
    assert mm_resets == [bucket_2]
    assert mm_runner._captured == {}
    assert mm_abandoned == [(41, 1)]
    assert mm_runner._memory_pool is None

    # 3. BreakableCUDAGraphRunner.capture_break_graphs() rolls back partial break graphs
    #    captured during a failing attempt before abandoning the newly created break pool.
    bcg_abandoned: list[object] = []
    bcg_resets: list[str] = []
    bcg_promoted: list[str] = []
    monkeypatch.setattr(bcg_runner_mod, "abandon_nccl_window_graph_owner", bcg_abandoned.append)
    monkeypatch.setattr(
        bcg_runner_mod,
        "promote_synchronized_nccl_window_releases",
        lambda: bcg_promoted.append("promote"),
    )
    monkeypatch.setattr(
        bcg_runner_mod,
        "discard_nccl_window_tensor_outputs",
        lambda *_a, **_k: contextlib.nullcontext(),
    )
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: (51, 1))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())

    break_fn = SimpleNamespace(
        graphs={"existing": SimpleNamespace(reset=lambda: bcg_resets.append("existing"))}
    )
    bcg_runner = bcg_runner_mod.BreakableCUDAGraphRunner.__new__(
        bcg_runner_mod.BreakableCUDAGraphRunner
    )
    bcg_runner._state = bcg_runner_mod.BreakableCUDAGraphRunnerState.IDLE
    bcg_runner._break_graph_pool = None
    bcg_runner._capture_stream = None
    bcg_runner._capturing_break_graphs = False
    bcg_runner._graphs = {1: SimpleNamespace(_break_functions=[break_fn])}

    def _failing_engine_forward() -> None:
        bcg_promoted.append("forward")
        break_fn.graphs["new_break"] = SimpleNamespace(reset=lambda: bcg_resets.append("new_break"))
        raise RuntimeError("second break failed")

    with pytest.raises(RuntimeError, match="second break failed"):
        bcg_runner.capture_break_graphs(_failing_engine_forward)
    assert bcg_promoted == ["promote", "forward"]
    assert bcg_resets == ["new_break"]
    assert list(break_fn.graphs.keys()) == ["existing"]
    assert bcg_abandoned == [(51, 1)]
    assert bcg_runner._break_graph_pool is None


@pytest.mark.cpu_only
def test_breakable_runner_clear_releases_both_pools_after_graph_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.pyexecutor import breakable_cuda_graph_runner as bcg_runner_mod

    runner = bcg_runner_mod.BreakableCUDAGraphRunner(
        torch.nn.Identity(), capture_on_current_stream=True
    )
    pool = (12345, 67890)
    break_pool = (54321, 98765)
    events: list[object] = []
    runner._graphs[4] = SimpleNamespace(reset=lambda: events.append("reset"))
    runner._memory_pool = pool
    runner._break_graph_pool = break_pool
    monkeypatch.setattr(
        bcg_runner_mod,
        "release_nccl_window_graph_owner",
        lambda released_pool: events.append(("release", released_pool)),
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty_cache"))

    runner.clear()

    assert events == ["reset", ("release", pool), ("release", break_pool), "empty_cache"]
    assert runner._memory_pool is None
    assert runner._break_graph_pool is None


@pytest.mark.cpu_only
@pytest.mark.parametrize("fail_at", [None, "capture_begin", "body", "capture_end"])
def test_graphed_break_capture_binds_and_unwinds_nccl_window_graph_owner(
    monkeypatch: pytest.MonkeyPatch, fail_at: str | None
) -> None:
    from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import breakable_cuda_graph as bcg

    events: list[object] = []
    pool = (777, 1)

    @contextlib.contextmanager
    def _record_owner(bound_pool: object):
        events.append(("owner_enter", bound_pool))
        try:
            yield
        finally:
            events.append(("owner_exit", bound_pool))

    class _FakeGraph:
        def capture_begin(self, *, pool: object) -> None:
            events.append(("capture_begin", pool))
            if fail_at == "capture_begin":
                raise RuntimeError("capture_begin boom")

        def capture_end(self) -> None:
            events.append("capture_end")
            if fail_at == "capture_end":
                raise RuntimeError("capture_end boom")

        def reset(self) -> None:
            events.append("reset")

    monkeypatch.setattr(bcg, "nccl_window_graph_owner", _record_owner)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _FakeGraph)

    calls = {"n": 0}

    def _body() -> None:
        calls["n"] += 1
        events.append(("body", calls["n"]))
        if fail_at == "body" and calls["n"] == 2:
            raise RuntimeError("body boom")

    graphed_break = bcg._GraphedBreak(_body, _body, lambda: "key")
    if fail_at is None:
        graphed_break(capture_pool=pool)
        assert events == [
            ("body", 1),
            ("owner_enter", pool),
            ("capture_begin", pool),
            ("body", 2),
            "capture_end",
            ("owner_exit", pool),
        ]
        assert "key" in graphed_break.graphs
    else:
        with pytest.raises(RuntimeError, match=f"{fail_at} boom"):
            graphed_break(capture_pool=pool)
        assert ("owner_exit", pool) in events
        assert "reset" in events
        assert events.index(("owner_exit", pool)) < events.index("reset")
        assert "key" not in graphed_break.graphs


@pytest.mark.cpu_only
def test_encoder_runner_clear_releases_private_and_pool_owned_buffers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch import nccl_window_graph

    runner = EncoderCUDAGraphRunner.__new__(EncoderCUDAGraphRunner)
    runner.memory_pool = (88, 1)
    runner.graphs = {}
    runner.graph_outputs = {}
    runner.graph_metadata = {}
    runner.cuda_graph_meta_buffers = Buffers()
    private_meta = torch.empty(16)
    pool_owned = torch.empty(16)
    private_meta_ref = weakref.ref(private_meta)
    pool_owned_ref = weakref.ref(pool_owned)

    runner.cuda_graph_meta_buffers.buffers["meta"] = [
        BufferBlock(buffer=private_meta, is_reserved=True)
    ]
    global_buffers = get_memory_buffers()
    global_buffers.buffers["__test_encoder_graph_pool_lifecycle__"] = [
        BufferBlock(buffer=pool_owned, is_reserved=True, pool_id=(88, 1))
    ]
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        nccl_window_graph.torch.ops.trtllm, "release_nccl_window_graph_owner", lambda _: None
    )
    del private_meta, pool_owned

    try:
        # Finalizer path retires the pool without mutating global Buffers in place.
        runner.clear(release_nccl_window_owners=False)
        assert private_meta_ref() is None
        assert pool_owned_ref() is not None
        assert not runner.cuda_graph_meta_buffers.buffers
        global_buffers.clear_for_pool((88, 99))
        assert pool_owned_ref() is None
        assert "__test_encoder_graph_pool_lifecycle__" not in global_buffers.buffers

        # Coordinated clear() frees pool-owned blocks immediately.
        pool_owned_coord = torch.empty(16)
        pool_owned_coord_ref = weakref.ref(pool_owned_coord)
        global_buffers.buffers["__test_encoder_graph_pool_lifecycle__"] = [
            BufferBlock(buffer=pool_owned_coord, is_reserved=True, pool_id=(88, 1))
        ]
        del pool_owned_coord
        runner.memory_pool = (88, 1)
        runner.clear()
        assert pool_owned_coord_ref() is None
        assert "__test_encoder_graph_pool_lifecycle__" not in global_buffers.buffers
    finally:
        global_buffers.buffers.pop("__test_encoder_graph_pool_lifecycle__", None)


@pytest.mark.cpu_only
@pytest.mark.parametrize("runner_kind", ["decoder", "encoder"])
def test_runner_clear_skips_release_lock_when_finalizing(
    runner_kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import contextlib

    from tensorrt_llm._torch import memory_buffer_utils as mbu

    lock_events: list[str] = []
    guard_held_during_clear: list[bool] = []

    class _TrackingLock:
        def __init__(self) -> None:
            self.held = False

        def __enter__(self) -> None:
            self.held = True
            lock_events.append("enter")

        def __exit__(self, *args: object) -> None:
            self.held = False
            lock_events.append("exit")

    class _ObservedDict(dict):
        def clear(self) -> None:
            guard_held_during_clear.append(tracker.held)
            super().clear()

    if runner_kind == "decoder":
        runner = _empty_runner()
        runner.reset_padding_dummies = lambda: None
    else:
        runner = _feature_encoder_runner([1])
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    # Normal teardown: both runners must hold release_guard() while clearing graph_metadata.
    tracker = _TrackingLock()
    runner.graph_metadata = _ObservedDict({0: {"attn_metadata": object()}})
    monkeypatch.setattr(
        mbu.release_guard, "__defaults__", (lambda: False, contextlib.nullcontext())
    )
    monkeypatch.setattr(mbu, "_release_lock", tracker)
    runner.clear(release_nccl_window_owners=False)
    assert lock_events == ["enter", "exit"]
    assert guard_held_during_clear == [True]

    # Finalizing teardown: both runners must bypass _release_lock.
    class _MustNotAcquire:
        def __enter__(self) -> None:
            raise AssertionError("_release_lock acquired while finalizing")

        def __exit__(self, *args: object) -> None:
            raise AssertionError("_release_lock released while finalizing")

    monkeypatch.setattr(mbu.release_guard, "__defaults__", (lambda: True, contextlib.nullcontext()))
    monkeypatch.setattr(mbu, "_release_lock", _MustNotAcquire())
    runner.clear(release_nccl_window_owners=False)


class KvRegimeGraphKeyTestCase(unittest.TestCase):
    """Decode graphs keyed by the KV regime of the step's longest live KV (FP4 MLA dispatcher)."""

    CEILINGS = (8192, 16384, 32768)

    def _runner(self, ceilings: tuple[int, ...] | None = CEILINGS) -> CUDAGraphRunner:
        runner = _empty_runner()
        runner.config = SimpleNamespace(enable_in_graph_sampling=False, enable_attention_dp=False)
        runner.enabled = True
        runner.sparse_config = None
        runner.spec_config = SimpleNamespace(
            max_draft_len=3, spec_dec_mode=SimpleNamespace(use_one_engine=lambda: False)
        )
        runner.set_graph_variants(
            () if ceilings is None else (kv_regime_variant(lambda batch_size, draft_len: ceilings),)
        )
        runner._capture_allowed = False
        runner.graph_metadata = {}
        return runner

    @staticmethod
    def _batch(*requests: SimpleNamespace) -> ScheduledRequests:
        batch = ScheduledRequests()
        batch.generation_requests = list(requests)
        return batch

    def test_key_without_regimes_is_unchanged(self) -> None:
        runner = self._runner(ceilings=None)
        key = runner.get_graph_key(self._batch(_make_request_stub(1, prompt_len=9000)))
        self.assertEqual(key, KeyType(batch_size=1, draft_len=0))
        self.assertEqual(key.variants, ())

    def test_key_rounds_the_longest_live_kv_up_to_a_regime(self) -> None:
        runner = self._runner()
        short = _make_request_stub(1, prompt_len=100)
        long = _make_request_stub(2, prompt_len=9000)
        self.assertEqual(runner.get_graph_key(self._batch(short)).variants, (8192,))
        self.assertEqual(runner.get_graph_key(self._batch(short, long)).variants, (16384,))
        beyond = _make_request_stub(3, prompt_len=40000)
        self.assertEqual(runner.get_graph_key(self._batch(beyond)).variants, (32768,))
        self.assertEqual(
            runner.get_graph_key(self._batch(short)),
            KeyType(batch_size=1, draft_len=0, variants=(8192,)),
        )

    def test_key_counts_overlap_draft_and_promoted_rows(self) -> None:
        runner = self._runner()
        # a row the overlap scheduler already assigned to a batch carries one more token
        request = _make_request_stub(1, prompt_len=8192)
        overlap_state = SimpleNamespace(new_tokens=object())
        self.assertEqual(
            runner.get_graph_key(self._batch(request), overlap_state).variants, (8192,)
        )
        request.py_batch_idx = 0
        self.assertEqual(
            runner.get_graph_key(self._batch(request), overlap_state).variants, (16384,)
        )
        # speculative rows add max_draft_len
        spec_request = _make_request_stub(2, prompt_len=8190)
        spec_request.py_draft_tokens = [0, 0, 0]
        self.assertEqual(runner.get_graph_key(self._batch(spec_request)).variants, (16384,))
        # a promoted final-context row uses its context cursor, not its request state
        promoted = _make_request_stub(3, prompt_len=20000)
        promoted.context_current_position = 8191
        key = runner.get_graph_key(
            self._batch(promoted), promoted_context_request_ids=frozenset({3})
        )
        self.assertEqual(key.variants, (8192,))
        # one-engine speculation reads max_draft_len - 1 KV tokens beyond the row length
        runner.spec_config.spec_dec_mode = SimpleNamespace(use_one_engine=lambda: True)
        self.assertEqual(
            runner.get_graph_key(self._batch(_make_request_stub(4, prompt_len=8190))).variants,
            (8192,),
        )
        self.assertEqual(
            runner.get_graph_key(self._batch(_make_request_stub(5, prompt_len=8191))).variants,
            (16384,),
        )

    def test_capture_pass_pins_the_regime(self) -> None:
        runner = self._runner()
        batch = self._batch(_make_request_stub(1, prompt_len=100))
        runner.set_capture_variant("kv_regime", 32768)
        self.assertEqual(runner.get_graph_key(batch).variants, (32768,))
        # a pinned or an agreed value is taken without reading the requests
        self.assertEqual(runner._graph_variants_for_batch(None), (32768,))
        runner.set_capture_variant("kv_regime", None)
        self.assertEqual(runner.get_graph_key(batch).variants, (8192,))
        self.assertEqual(runner._graph_variants_for_batch(None, forced=(16384,)), (16384,))
        # an agreed (attention-DP) regime wins over the local one
        self.assertEqual(runner.get_graph_key(batch, forced_variants=(16384,)).variants, (16384,))
        # a variant the ranks did not agree keeps the local value
        self.assertEqual(runner.get_graph_key(batch, forced_variants=(None,)).variants, (8192,))
        runner.set_graph_variants(())
        self.assertEqual(runner.get_graph_key(batch).variants, ())

    def test_regimes_are_resolved_per_graph_shape(self) -> None:
        runner = self._runner()
        shapes = []

        def resolver(batch_size: int, draft_len: int) -> tuple[int, ...]:
            shapes.append((batch_size, draft_len))
            return (16384, 32768) if batch_size > 1 else self.CEILINGS

        runner.set_graph_variants((kv_regime_variant(resolver),))
        single = _make_request_stub(1, prompt_len=100)
        self.assertEqual(runner.get_graph_key(self._batch(single)).variants, (8192,))
        spec_a = _make_request_stub(2, prompt_len=100)
        spec_b = _make_request_stub(3, prompt_len=200)
        spec_a.py_draft_tokens = spec_b.py_draft_tokens = [0, 0, 0]
        self.assertEqual(runner.get_graph_key(self._batch(spec_a, spec_b)).variants, (16384,))
        self.assertEqual(sorted(set(shapes)), [(1, 0), (2, 3)])
        # a shape with a single regime always keys it, without measuring the step's KV
        runner.set_graph_variants((kv_regime_variant(lambda batch_size, draft_len: (30080,)),))
        with patch.object(runner, "_total_seq_lens", side_effect=AssertionError("measured")):
            self.assertEqual(runner.get_graph_key(self._batch(single)).variants, (30080,))

    def test_missing_regime_rounds_up_to_a_captured_graph(self) -> None:
        runner = self._runner()
        captured = [KeyType(batch_size=1, draft_len=0, variants=(r,)) for r in (16384, 32768)]
        runner.graph_metadata = {key: object() for key in captured}
        missing = KeyType(batch_size=1, draft_len=0, variants=(8192,))
        self.assertEqual(runner._get_compatible_variant_key(missing), captured[0])
        self.assertEqual(runner._get_compatible_variant_key(captured[1]), captured[1])
        beyond = KeyType(batch_size=1, draft_len=0, variants=(65536,))
        self.assertEqual(runner._get_compatible_variant_key(beyond), captured[1])
        other_shape = KeyType(batch_size=2, draft_len=0, variants=(8192,))
        self.assertEqual(runner._get_compatible_variant_key(other_shape), other_shape)
        # a capture pass captures the exact regime instead of rounding
        runner._capture_allowed = True
        self.assertEqual(runner._get_compatible_variant_key(missing), missing)

    def test_attention_dp_ranks_agree_on_the_largest_regime(self) -> None:
        runner = self._runner()
        exchanges = []

        def allgather(values: list[int]) -> np.ndarray:
            exchanges.append(list(values))
            peer = list(values)
            if len(peer) > 3:
                peer[3] = 32768
            return np.array([list(values), peer], dtype=np.int64)

        runner.config = SimpleNamespace(
            enable_in_graph_sampling=False,
            enable_attention_dp=True,
            skip_adp_count_gather=False,
            mapping=SimpleNamespace(tp_size=2),
            dist=SimpleNamespace(tp_allgather_int64=allgather),
        )
        runner._resolve_sample_type = lambda *_args: SampleType.FULL
        batch = self._batch(_make_request_stub(1, prompt_len=100))
        # the regime rides on the one shape exchange; the largest regime wins
        self.assertEqual(
            runner._agree_graph_shape(batch, True, frozenset()),
            (True, SampleType.FULL, (32768,)),
        )
        self.assertEqual(exchanges, [[True, 1, SampleType.FULL.value, 8192]])
        # a capture pass exchanges its pinned regime
        runner.set_capture_variant("kv_regime", 16384)
        self.assertEqual(runner._agree_graph_shape(batch, True, frozenset())[2], (32768,))
        self.assertEqual(exchanges[-1], [True, 1, SampleType.FULL.value, 16384])
        runner.set_capture_variant("kv_regime", None)
        # without variants the exchange keeps its three fields and agrees on none
        runner.set_graph_variants(())
        self.assertEqual(
            runner._agree_graph_shape(batch, True, frozenset()),
            (True, SampleType.FULL, ()),
        )
        self.assertEqual(exchanges[-1], [True, 1, SampleType.FULL.value])
        # a runner without attention DP never exchanges
        runner.config.enable_attention_dp = False
        self.assertEqual(runner._agree_graph_shape(batch, True, frozenset()), (True, None, None))
        self.assertEqual(len(exchanges), 3)

    def _lookup_runner(self) -> Mock:
        """A mocked runner whose graph lookup, shape agreement and variant fallback are the real ones."""
        runner = Mock()
        runner.enabled = True
        runner._dspark_confidence_enabled = False
        runner.config = SimpleNamespace(enable_attention_dp=False, use_mrope=False)
        runner.graph_variants = (kv_regime_variant(lambda batch_size, draft_len: self.CEILINGS),)
        runner._agree_graph_shape = CUDAGraphRunner._agree_graph_shape.__get__(runner)
        runner._get_compatible_variant_key = CUDAGraphRunner._get_compatible_variant_key.__get__(
            runner
        )
        runner._is_mixed_encoder_decoder_batch.return_value = False
        runner._can_run_cuda_graph_batch.return_value = True
        runner.supported_batch_sizes = {1}
        runner.max_beam_width = 1
        return runner

    def test_lookup_rounds_a_missing_regime_up_to_a_captured_graph(self) -> None:
        runner = self._lookup_runner()
        runner._capture_allowed = False
        captured_key = KeyType(batch_size=1, draft_len=0, variants=(16384,))
        captured = {"attn_metadata": object(), "spec_metadata": None}
        runner.graph_metadata = {captured_key: captured}
        runner.get_graph_key.return_value = KeyType(batch_size=1, draft_len=0, variants=(8192,))
        batch = self._batch(_make_request_stub(1, prompt_len=100))

        with patch(
            "tensorrt_llm._torch.pyexecutor.cuda_graph_runner.ExpertStatistic.should_record",
            return_value=False,
        ):
            result = CUDAGraphRunner.maybe_get_cuda_graph(
                runner, batch, enable_spec_decode=False, attn_metadata=object()
            )

        self.assertEqual(result, (captured["attn_metadata"], None, captured_key))

    def test_strict_replay_rejects_metadata_of_another_regime(self) -> None:
        runner = self._runner()
        key = KeyType(batch_size=1, draft_len=0, variants=(8192,))

        def stored(value):
            return {"attn_metadata": SimpleNamespace(decode_graph_variant=lambda name: value)}

        same, other = stored(8192), stored(16384)
        # a backend whose decode does not depend on the KV length ignores the regime
        ignored = stored(None)
        with patch.object(cuda_graph_runner_module, "_STRICT_BUFFER_CHECK", True):
            runner._check_graph_variant_metadata(key, same)
            runner._check_graph_variant_metadata(key, ignored)
            runner._check_graph_variant_metadata(key._replace(variants=()), other)
            with self.assertRaises(AssertionError):
                runner._check_graph_variant_metadata(key, other)
        with patch.object(cuda_graph_runner_module, "_STRICT_BUFFER_CHECK", False):
            runner._check_graph_variant_metadata(key, other)


class PackedSplitGraphKeyTestCase(unittest.TestCase):
    """Decode graphs keyed by the FP4 MLA packed split decision of the step."""

    def _split_variant(self, variants: tuple[bool, ...]) -> GraphVariant:
        def decide(batch_size: int, draft_len: int, kv_lens: list[int]) -> bool:
            self.decisions.append((batch_size, draft_len, list(kv_lens)))
            return max(kv_lens) > 4096

        return packed_split_variant(
            PackedSplitDecisions(variants=lambda batch_size, draft_len: variants, decide=decide)
        )

    def _runner(self, variants: tuple[bool, ...] | None = (False, True)) -> CUDAGraphRunner:
        runner = _empty_runner()
        runner.config = SimpleNamespace(enable_in_graph_sampling=False, enable_attention_dp=False)
        runner.enabled = True
        runner.sparse_config = None
        runner.spec_config = SimpleNamespace(
            max_draft_len=3, spec_dec_mode=SimpleNamespace(use_one_engine=lambda: False)
        )
        self.decisions = []
        runner.set_graph_variants(() if variants is None else (self._split_variant(variants),))
        runner._capture_allowed = False
        runner.graph_metadata = {}
        return runner

    @staticmethod
    def _batch(*requests: SimpleNamespace) -> ScheduledRequests:
        batch = ScheduledRequests()
        batch.generation_requests = list(requests)
        return batch

    def test_key_carries_the_decision_on_the_rows_kv_lengths(self) -> None:
        runner = self._runner()
        short = _make_request_stub(1, prompt_len=100)
        long = _make_request_stub(2, prompt_len=9000)
        self.assertEqual(runner.get_graph_key(self._batch(short)).variants, (0,))
        self.assertEqual(runner.get_graph_key(self._batch(short, long)).variants, (1,))
        # the resolver decides on every row's KV length, not only the longest
        self.assertEqual(self.decisions, [(1, 0, [100]), (2, 0, [100, 9000])])
        self.assertEqual(
            runner.get_graph_key(self._batch(long)),
            KeyType(batch_size=1, draft_len=0, variants=(1,)),
        )
        # one-engine speculation reads max_draft_len - 1 KV tokens beyond each row
        runner.spec_config.spec_dec_mode = SimpleNamespace(use_one_engine=lambda: True)
        self.assertEqual(
            runner.get_graph_key(self._batch(_make_request_stub(3, prompt_len=4095))).variants,
            (1,),
        )
        self.assertEqual(self.decisions[-1], (1, 0, [4097]))

    def test_a_missing_unsplit_graph_falls_back_to_the_split_graph(self) -> None:
        runner = self._runner()
        split = KeyType(batch_size=1, draft_len=0, variants=(1,))
        unsplit = split._replace(variants=(0,))
        runner.graph_metadata = {split: object()}
        self.assertEqual(runner._get_compatible_variant_key(unsplit), split)
        self.assertEqual(runner._get_compatible_variant_key(split), split)
        # a capture pass captures the exact decision instead of falling back
        runner._capture_allowed = True
        self.assertEqual(runner._get_compatible_variant_key(unsplit), unsplit)

    def test_attention_dp_ranks_replay_the_split_graph_when_any_rank_splits(self) -> None:
        runner = self._runner()
        exchanges = []
        peer_split = [1]

        def allgather(values: list[int]) -> np.ndarray:
            exchanges.append(list(values))
            peer = list(values)
            peer[-1] = peer_split[0]
            return np.array([list(values), peer], dtype=np.int64)

        runner.config = SimpleNamespace(
            enable_in_graph_sampling=False,
            enable_attention_dp=True,
            skip_adp_count_gather=False,
            mapping=SimpleNamespace(tp_size=2),
            dist=SimpleNamespace(tp_allgather_int64=allgather),
        )
        runner._resolve_sample_type = lambda *_args: SampleType.FULL
        batch = self._batch(_make_request_stub(1, prompt_len=100))
        # this rank keeps its rows whole, the peer splits: both replay the split graph
        self.assertEqual(
            runner._agree_graph_shape(batch, True, frozenset()),
            (True, SampleType.FULL, (1,)),
        )
        self.assertEqual(exchanges[-1], [True, 1, SampleType.FULL.value, 0])
        # no rank splits: the unsplit graph
        peer_split[0] = 0
        self.assertEqual(runner._agree_graph_shape(batch, True, frozenset())[2], (0,))
        # the decision rides after the KV regime when both key the graphs
        runner.set_graph_variants(
            (
                kv_regime_variant(lambda batch_size, draft_len: (8192, 16384)),
                self._split_variant((False, True)),
            )
        )
        peer_split[0] = 1
        self.assertEqual(
            runner._agree_graph_shape(batch, True, frozenset()),
            (True, SampleType.FULL, (8192, 1)),
        )
        self.assertEqual(exchanges[-1], [True, 1, SampleType.FULL.value, 8192, 0])

    def test_a_missing_graph_of_two_variants_keeps_the_decision_and_rounds_the_regime_up(
        self,
    ) -> None:
        runner = self._runner()
        runner.set_graph_variants(
            (
                kv_regime_variant(lambda batch_size, draft_len: (8192, 16384)),
                self._split_variant((False, True)),
            )
        )
        captured = [
            KeyType(batch_size=1, draft_len=0, variants=variants)
            for variants in ((16384, 0), (8192, 1))
        ]
        runner.graph_metadata = {key: object() for key in captured}
        # the decision is settled first: the unsplit graph exists, in the larger regime only
        missing = KeyType(batch_size=1, draft_len=0, variants=(8192, 0))
        self.assertEqual(runner._get_compatible_variant_key(missing), captured[0])
        self.assertEqual(runner._get_compatible_variant_key(captured[1]), captured[1])

    def test_capture_writes_the_key_values_into_the_fp4_mla_state(self) -> None:
        from tensorrt_llm._torch.attention.backends.fp4_mla.state import Fp4MlaState

        runner = Mock()
        runner.enabled = True
        runner._dspark_confidence_enabled = False
        runner.config = SimpleNamespace(enable_attention_dp=False, use_mrope=False)
        runner.graph_variants = (
            kv_regime_variant(lambda batch_size, draft_len: (8192, 16384)),
            self._split_variant((False, True)),
        )
        runner._agree_graph_shape = CUDAGraphRunner._agree_graph_shape.__get__(runner)
        runner._get_compatible_variant_key = CUDAGraphRunner._get_compatible_variant_key.__get__(
            runner
        )
        runner._is_mixed_encoder_decoder_batch.return_value = False
        runner._can_run_cuda_graph_batch.return_value = True
        runner.supported_batch_sizes = {1}
        runner.max_beam_width = 1
        runner._capture_allowed = True
        runner.graph_metadata = {}
        key = KeyType(batch_size=1, draft_len=0, variants=(8192, 0))
        runner.get_graph_key.return_value = key
        # the state the FP4 MLA decode reads, behind the metadata's own entry point
        state = Fp4MlaState()
        graph_metadata = SimpleNamespace(
            is_cuda_graph=True, set_decode_graph_variant=state.set_decode_graph_variant
        )
        attn_metadata = SimpleNamespace(
            create_cuda_graph_metadata=Mock(return_value=graph_metadata)
        )
        batch = self._batch(_make_request_stub(1, prompt_len=100))

        with patch(
            "tensorrt_llm._torch.pyexecutor.cuda_graph_runner.ExpertStatistic.should_record",
            return_value=False,
        ):
            result = CUDAGraphRunner.maybe_get_cuda_graph(
                runner, batch, enable_spec_decode=False, attn_metadata=attn_metadata
            )

        self.assertEqual(result, (graph_metadata, None, key))
        # the decode captured in this graph decides on the regime ceiling and launches one task per request
        self.assertEqual(state.kv_regime_max_kv, 8192)
        self.assertIs(state.packed_split, False)
        # a variant the decode does not serve is an error instead of a graph that ignores its key
        with self.assertRaises(ValueError):
            state.set_decode_graph_variant("other", 1)
