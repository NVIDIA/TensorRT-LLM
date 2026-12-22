# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import contextlib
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
    _restore_spec_decode_capture_state,
    _save_spec_decode_capture_state,
)
from tensorrt_llm._torch.pyexecutor.engine.runners.encoder import EncoderRunner
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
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

        saved_kv_lens_cuda = _save_spec_decode_capture_state(attn_metadata, enable_spec_decode=True)

        # CUDA graph capture performs two eager warmup forwards. A speculative
        # draft loop may advance the static attention metadata during each
        # forward, but the next warmup must start from the original input.
        for _ in range(2):
            attn_metadata.kv_lens_cuda.add_(1)
            _restore_spec_decode_capture_state(attn_metadata, saved_kv_lens_cuda)
            self.assertEqual(attn_metadata.kv_lens_cuda.tolist(), [4095])

        self.assertEqual(attn_metadata.on_update_kv_lens.call_count, 2)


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
            monkeypatch.setattr(
                runner_cls, "_compute_max_chunk", classmethod(lambda cls, *a, **k: (16, 1))
            )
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
            monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
            monkeypatch.setattr(torch, "empty", _dirty_empty)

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
    import weakref

    runner = _empty_runner()
    runner.memory_pool = None
    runner.graphs = {}
    runner.graph_outputs = {}
    runner._step_input_prologue_keys = {}
    runner._prologue_copiers = {}
    runner._hostfunc_graph_keys = set()
    runner.forward_scratch_buffers = Buffers()
    scratch = torch.empty(16)
    reference = weakref.ref(scratch)
    runner.forward_scratch_buffers.buffers["scratch"] = [
        BufferBlock(buffer=scratch, is_reserved=True)
    ]
    runner.graph_metadata = {
        0: {"attn_metadata": SimpleNamespace(forward_scratch={"scratch": scratch})}
    }
    runner.reset_padding_dummies = lambda: None
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    del scratch

    runner.clear()
    assert reference() is None
    assert not runner.forward_scratch_buffers.buffers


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
