# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import collections
import contextlib
import unittest
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

import pytest
import torch
from _torch.pyexecutor.engine.runners.decoder.utils import (
    decoder_config,
    decoder_graphs,
    generation_graph_runner,
)
from _torch.pyexecutor.engine_test_utils import _create_request_with_tokens, _make_request_stub

import tensorrt_llm._torch.pyexecutor.cuda_graph_runner as cuda_graph_runner_module
from tensorrt_llm._torch.attention.backends.fp4_mla import graph_resolvers
from tensorrt_llm._torch.attention.backends.fp4_mla.graph_resolvers import (
    PackedSplitDecisions,
    kv_regime_variant,
    packed_split_variant,
)
from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDAGraphRunner, KeyType
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.graphs import (
    DecoderCudaGraphs,
    _make_single_token_context_graph_batch,
)
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner import DecoderRunner
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup import WarmupAgreement
from tensorrt_llm._torch.pyexecutor.engine.runners.encoder_decoder import EncoderDecoderRunner
from tensorrt_llm._torch.pyexecutor.executor_request_queue import RequestQueueItem
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.request_utils import merge_helix_requests
from tensorrt_llm._torch.pyexecutor.resource_manager import (
    KVCacheManager,
    ResourceManager,
    ResourceManagerType,
)
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm.bindings.executor import Request, SamplingConfig
from tensorrt_llm.inputs.prompt_embeds import build_prompt_embeds
from tensorrt_llm.llmapi.llm_args import MTPDecodingConfig, PrefillCudaGraphBackend
from tensorrt_llm.mapping import CpType, Mapping


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("model_kind", "has_ple"),
    [
        ("plain", False),
        ("text", False),
        ("text", True),
        ("vlm", False),
        ("vlm", True),
        ("compiled_text", False),
        ("compiled_text", True),
        ("compiled_vlm", False),
        ("compiled_vlm", True),
    ],
)
def test_context_promotion_follows_qwen4_exp_ple(model_kind: str, has_ple: bool) -> None:
    from tensorrt_llm._torch.models.modeling_qwen4_exp import (
        Qwen4ExpForCausalLM,
        Qwen4ExpForConditionalGeneration,
    )

    model = torch.nn.Identity()
    if model_kind != "plain":
        text_model = Qwen4ExpForCausalLM.__new__(Qwen4ExpForCausalLM)
        torch.nn.Module.__init__(text_model)
        text_model.resets_recurrent_state_in_context = False
        text_model.model = torch.nn.Identity()
        text_model.model.has_ple = has_ple
        if model_kind.startswith("compiled"):
            # Production compiles the decoder inside the causal LM.
            text_model.model = torch.compile(text_model.model, backend="eager")
        model = text_model
        if "vlm" in model_kind:
            model = Qwen4ExpForConditionalGeneration.__new__(Qwen4ExpForConditionalGeneration)
            torch.nn.Module.__init__(model)
            model.llm = text_model

    graphs = decoder_graphs(decoder_config(), model=model)
    graphs.cuda_graph_runner.enabled = True
    context = _make_request_stub(10, prompt_len=1)
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = [context]

    graph_batch, promoted_ids = graphs.promote_final_contexts(
        batch,
        SimpleNamespace(context_swa_layer_limit=None),
        enable_spec_decode=False,
        runtime_draft_len=0,
        ced_enabled=False,
    )

    blocked = model_kind != "plain" and has_ple
    assert promoted_ids == (frozenset() if blocked else frozenset({10}))
    assert (graph_batch is batch) is blocked


@pytest.mark.cpu_only
@pytest.mark.parametrize("promotes", [True, False])
def test_context_promotion_follows_the_cache_capability(promotes: bool) -> None:
    """A cache whose decode needs state that its prefill sets up keeps final contexts as contexts."""
    graphs = decoder_graphs(decoder_config(), model=torch.nn.Identity())
    graphs.cuda_graph_runner.enabled = True
    context = _make_request_stub(10, prompt_len=1)
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = [context]

    graph_batch, promoted_ids = graphs.promote_final_contexts(
        batch,
        SimpleNamespace(context_swa_layer_limit=None, promotes_final_contexts=promotes),
        enable_spec_decode=False,
        runtime_draft_len=0,
        ced_enabled=False,
    )

    assert promoted_ids == (frozenset({10}) if promotes else frozenset())
    assert (graph_batch is batch) is not promotes


@pytest.mark.cpu_only
@pytest.mark.parametrize("keeps_recurrent_state", [False, True])
def test_context_promotion_skips_recurrent_caches(keeps_recurrent_state: bool) -> None:
    """A recurrent cache keeps final contexts as contexts, even if the model has no flag."""
    graphs = decoder_graphs(decoder_config(), model=torch.nn.Identity())
    graphs.cuda_graph_runner.enabled = True
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = [_make_request_stub(10, prompt_len=1)]

    graph_batch, promoted_ids = graphs.promote_final_contexts(
        batch,
        SimpleNamespace(context_swa_layer_limit=None, keeps_recurrent_state=keeps_recurrent_state),
        enable_spec_decode=False,
        runtime_draft_len=0,
        ced_enabled=False,
    )

    assert promoted_ids == (frozenset() if keeps_recurrent_state else frozenset({10}))
    assert (graph_batch is batch) is keeps_recurrent_state


@pytest.mark.cpu_only
@pytest.mark.parametrize("model_kind", ["plain", "qwen3-next", "qwen3.5-vl", "qwen4-exp"])
def test_zero_draft_context_promotion_preserves_gdn_state_reset(model_kind: str) -> None:
    from tensorrt_llm._torch.models.modeling_qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5VLModel
    from tensorrt_llm._torch.models.modeling_qwen3_next import Qwen3NextForCausalLM
    from tensorrt_llm._torch.models.modeling_qwen4_exp import Qwen4ExpForCausalLM

    text_cls = {
        "plain": torch.nn.Identity,
        "qwen3-next": Qwen3NextForCausalLM,
        "qwen3.5-vl": Qwen3_5ForCausalLM,
        "qwen4-exp": Qwen4ExpForCausalLM,
    }[model_kind]
    text_model = text_cls.__new__(text_cls)
    torch.nn.Module.__init__(text_model)
    model: torch.nn.Module = text_model
    if model_kind == "qwen3.5-vl":
        wrapper = Qwen3_5VLModel.__new__(Qwen3_5VLModel)
        torch.nn.Module.__init__(wrapper)
        wrapper.llm = text_model
        model = wrapper

    spec_config = MTPDecodingConfig(max_draft_len=3, draft_len_schedule={1: 3, 2: 0})
    graphs = decoder_graphs(decoder_config(spec_config=spec_config), model=model)
    graphs.cuda_graph_runner.enabled = True
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = [_make_request_stub(10, prompt_len=1)]
    batch.generation_requests = [_make_request_stub(11)]

    graph_batch, promoted_ids = graphs.promote_final_contexts(
        batch,
        SimpleNamespace(context_swa_layer_limit=None),
        enable_spec_decode=True,
        runtime_draft_len=0,
        ced_enabled=False,
    )

    blocked = model_kind != "plain"
    assert promoted_ids == (frozenset() if blocked else frozenset({10}))
    assert (graph_batch is batch) is blocked


@pytest.mark.cpu_only
@pytest.mark.parametrize("prompt_len", [1, 4], ids=["fresh", "cached"])
@pytest.mark.parametrize("zero_draft_spec", [False, True], ids=["no-spec", "zero-draft-mtp"])
@pytest.mark.parametrize(
    "model_kind",
    ["plain", "nemotron-h", "kimi-linear", "kimi-k3-vl", "glm5-next", "glm5-next-vl"],
)
def test_context_promotion_preserves_recurrent_state_reset(
    model_kind: str, zero_draft_spec: bool, prompt_len: int
) -> None:
    """These models reset a fresh slot's Mamba2 or KDA state only in the context forward.

    A final one-token context row therefore stays a context row. With three cached tokens, a
    zero-draft KDA MTP replay step would otherwise store a stale prompt-end snapshot. The plain
    model is the control: its row is promoted.
    """
    from tensorrt_llm._torch.models.modeling_glm5_next import Glm5NextForCausalLM
    from tensorrt_llm._torch.models.modeling_glm5_next_vision import Glm5NextVLM
    from tensorrt_llm._torch.models.modeling_kimi_k3_vl import KimiK3ForConditionalGeneration
    from tensorrt_llm._torch.models.modeling_kimi_linear import KimiLinearForCausalLM
    from tensorrt_llm._torch.models.modeling_nemotron_h import NemotronHForCausalLM

    text_cls, wrapper_cls = {
        "plain": (torch.nn.Identity, None),
        "nemotron-h": (NemotronHForCausalLM, None),
        "kimi-linear": (KimiLinearForCausalLM, None),
        "kimi-k3-vl": (KimiLinearForCausalLM, KimiK3ForConditionalGeneration),
        "glm5-next": (Glm5NextForCausalLM, None),
        "glm5-next-vl": (Glm5NextForCausalLM, Glm5NextVLM),
    }[model_kind]
    text_model = text_cls.__new__(text_cls)
    torch.nn.Module.__init__(text_model)
    model: torch.nn.Module = text_model
    if wrapper_cls is not None:
        # KimiK3ForConditionalGeneration's `model` property returns `llm.model`.
        text_model.model = torch.nn.Identity()
        wrapper = wrapper_cls.__new__(wrapper_cls)
        torch.nn.Module.__init__(wrapper)
        wrapper.llm = text_model
        model = wrapper

    spec_config = (
        MTPDecodingConfig(max_draft_len=3, draft_len_schedule={1: 3, 2: 0})
        if zero_draft_spec
        else None
    )
    graphs = decoder_graphs(decoder_config(spec_config=spec_config), model=model)
    graphs.cuda_graph_runner.enabled = True
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = [_make_request_stub(10, prompt_len=prompt_len)]
    batch.generation_requests = [_make_request_stub(11)]

    graph_batch, promoted_ids = graphs.promote_final_contexts(
        batch,
        # The KDA managers promote final contexts unless KDA 2FP4 is on.
        SimpleNamespace(context_swa_layer_limit=None, promotes_final_contexts=True),
        enable_spec_decode=zero_draft_spec,
        runtime_draft_len=0,
        ced_enabled=False,
    )

    blocked = model_kind != "plain"
    assert promoted_ids == (frozenset() if blocked else frozenset({10}))
    assert (graph_batch is batch) is blocked


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("runner_type", "graphs_path"),
    [
        (
            DecoderRunner,
            "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner.DecoderCudaGraphs",
        ),
        (
            EncoderDecoderRunner,
            "tensorrt_llm._torch.pyexecutor.engine.runners.encoder_decoder.EncoderDecoderCudaGraphs",
        ),
    ],
)
def test_cuda_graph_factory_preserves_input_preparer(
    runner_type: type[DecoderRunner], graphs_path: str
) -> None:
    runner = Mock()
    runner._inputs = object()
    runner._cuda_graphs_kwargs.side_effect = lambda: DecoderRunner._cuda_graphs_kwargs(runner)

    with patch(graphs_path) as graphs_type:
        graphs = runner_type._make_cuda_graphs(runner)

    graphs_type.assert_called_once()
    assert graphs_type.call_args.kwargs["inputs"] is runner._inputs
    assert graphs_type.call_args.kwargs["warmup_inputs"] is runner._buffers.input_ids_cuda
    assert graphs is graphs_type.return_value


@pytest.mark.cpu_only
class SingleTokenContextGraphBatchTestCase(unittest.TestCase):
    def test_generation_only_is_identity(self) -> None:
        generation = _make_request_stub(1)
        batch = ScheduledRequests()
        batch.generation_requests = [generation]

        graph_batch, promoted_ids = _make_single_token_context_graph_batch(batch)

        self.assertIs(graph_batch, batch)
        self.assertEqual(promoted_ids, frozenset())

    def test_eligible_batch_has_independent_lists_and_stable_order(self) -> None:
        context_0 = _make_request_stub(10, prompt_len=1)
        context_1 = _make_request_stub(11, prompt_len=8)
        generation = _make_request_stub(12, prompt_len=16)
        paused = object()
        batch = ScheduledRequests()
        batch.context_requests_last_chunk = [context_0, context_1]
        batch.generation_requests = [generation]
        batch.paused_requests = [paused]
        semantic_lists = (
            batch.encoder_requests,
            batch.context_requests_chunking,
            batch.context_requests_last_chunk,
            batch.generation_requests,
            batch.paused_requests,
        )
        semantic_snapshot = vars(context_1).copy()

        graph_batch, promoted_ids = _make_single_token_context_graph_batch(batch)

        self.assertIsNot(graph_batch, batch)
        self.assertEqual(graph_batch.context_requests, [])
        self.assertEqual(graph_batch.generation_requests, [context_0, context_1, generation])
        self.assertEqual(graph_batch.paused_requests, [paused])
        graph_lists = (
            graph_batch.encoder_requests,
            graph_batch.context_requests_chunking,
            graph_batch.context_requests_last_chunk,
            graph_batch.generation_requests,
            graph_batch.paused_requests,
        )
        for semantic_list, graph_list in zip(semantic_lists, graph_lists):
            self.assertIsNot(semantic_list, graph_list)
        self.assertEqual(promoted_ids, frozenset({10, 11}))
        self.assertEqual(vars(context_1), semantic_snapshot)

        graph_batch.generation_requests.append(object())
        self.assertEqual(batch.context_requests_last_chunk, [context_0, context_1])
        self.assertEqual(batch.generation_requests, [generation])

    def test_structural_fallbacks_return_semantic_batch(self) -> None:
        context = _make_request_stub(1)

        encoder_batch = ScheduledRequests()
        encoder_batch.encoder_requests = [object()]
        encoder_batch.context_requests_last_chunk = [context]
        graph_batch, promoted_ids = _make_single_token_context_graph_batch(encoder_batch)
        self.assertIs(graph_batch, encoder_batch)
        self.assertFalse(promoted_ids)

        chunking_batch = ScheduledRequests()
        chunking_batch.context_requests_chunking = [context]
        graph_batch, promoted_ids = _make_single_token_context_graph_batch(chunking_batch)
        self.assertIs(graph_batch, chunking_batch)
        self.assertFalse(promoted_ids)

    def test_context_shape_and_mode_fallback_matrix(self) -> None:
        cases = (
            ("multi_token_chunk", "context_chunk_size", 2),
            ("more_context_remaining", "context_remaining_length", 2),
            ("cursor_prompt_mismatch", "py_prompt_len", 5),
            ("beam", "py_beam_width", 2),
            ("draft", "py_draft_tokens", [9]),
            ("context_only", "is_context_only_request", True),
            ("disaggregated", "py_disaggregated_params", object()),
            ("multimodal", "py_multimodal_data", {}),
            ("multimodal_event", "py_mm_encoder_event", object()),
        )
        for name, attribute, value in cases:
            with self.subTest(name=name):
                context = _make_request_stub(1)
                setattr(context, attribute, value)
                batch = ScheduledRequests()
                batch.context_requests_last_chunk = [context]

                graph_batch, promoted_ids = _make_single_token_context_graph_batch(batch)

                self.assertIs(graph_batch, batch)
                self.assertFalse(promoted_ids)

    def test_context_logits_use_final_token_graph_candidate(self) -> None:
        context = _make_request_stub(1)
        context.py_return_context_logits = True
        batch = ScheduledRequests()
        batch.context_requests_last_chunk = [context]

        graph_batch, promoted_ids = _make_single_token_context_graph_batch(batch)

        self.assertIsNot(graph_batch, batch)
        self.assertEqual(graph_batch.generation_requests, [context])
        self.assertEqual(promoted_ids, frozenset({context.py_request_id}))

    def test_prompt_embeds_row_on_final_token_falls_back(self) -> None:
        # A decode row embeds the placeholder id, so only a final token without a row is promoted.
        for row_on_final_token in (True, False):
            with self.subTest(row_on_final_token=row_on_final_token):
                context = _make_request_stub(1)
                mask = [p == context.context_current_position for p in range(4)]
                if not row_on_final_token:
                    mask = mask[::-1]
                context.py_prompt_embeds = build_prompt_embeds([0] * 4, torch.ones(1, 2), mask)[1]
                batch = ScheduledRequests()
                batch.context_requests_last_chunk = [context]

                graph_batch, promoted_ids = _make_single_token_context_graph_batch(batch)

                if row_on_final_token:
                    self.assertIs(graph_batch, batch)
                    self.assertFalse(promoted_ids)
                else:
                    self.assertEqual(graph_batch.generation_requests, [context])
                    self.assertEqual(promoted_ids, frozenset({context.py_request_id}))

    def test_generation_only_request_in_context_list_falls_back(self) -> None:
        context = _make_request_stub(1)
        context.is_generation_only_request = True
        batch = ScheduledRequests()
        batch.context_requests_last_chunk = [context]
        graph_batch, promoted_ids = _make_single_token_context_graph_batch(batch)
        self.assertIs(graph_batch, batch)
        self.assertFalse(promoted_ids)

    def test_generation_shape_fallback_matrix(self) -> None:
        cases = (
            ("beam", "py_beam_width", 2),
            ("draft", "py_draft_tokens", [9]),
            ("disaggregated", "py_disaggregated_params", object()),
        )
        for name, attribute, value in cases:
            with self.subTest(name=name):
                context = _make_request_stub(1)
                generation = _make_request_stub(2)
                setattr(generation, attribute, value)
                batch = ScheduledRequests()
                batch.context_requests_last_chunk = [context]
                batch.generation_requests = [generation]

                graph_batch, promoted_ids = _make_single_token_context_graph_batch(batch)

                self.assertIs(graph_batch, batch)
                self.assertFalse(promoted_ids)

    def test_mixed_one_and_two_token_contexts_fall_back_together(self) -> None:
        one_token = _make_request_stub(1)
        two_tokens = _make_request_stub(2)
        two_tokens.context_current_position -= 1
        two_tokens.context_remaining_length = 2
        two_tokens.context_chunk_size = 2
        batch = ScheduledRequests()
        batch.context_requests_last_chunk = [one_token, two_tokens]

        graph_batch, promoted_ids = _make_single_token_context_graph_batch(batch)

        self.assertIs(graph_batch, batch)
        self.assertFalse(promoted_ids)
        self.assertEqual(batch.context_requests_last_chunk, [one_token, two_tokens])

    def test_mrope_delta_is_supported_by_decode_provider(self) -> None:
        context = _make_request_stub(1)
        context.py_mrope_position_delta = object()
        batch = ScheduledRequests()
        batch.context_requests_last_chunk = [context]

        graph_batch, promoted_ids = _make_single_token_context_graph_batch(batch)

        self.assertIsNot(graph_batch, batch)
        self.assertEqual(graph_batch.generation_requests, [context])
        self.assertEqual(promoted_ids, frozenset({context.py_request_id}))

    def test_multimodal_context_requires_compatible_decode_token(self) -> None:
        context = _make_request_stub(1)
        context.py_multimodal_data = {}
        batch = ScheduledRequests()
        batch.context_requests_last_chunk = [context]

        graph_batch, promoted_ids = _make_single_token_context_graph_batch(batch)
        self.assertIs(graph_batch, batch)
        self.assertFalse(promoted_ids)

        incompatible = Mock(return_value=False)
        graph_batch, promoted_ids = _make_single_token_context_graph_batch(batch, incompatible)
        self.assertIs(graph_batch, batch)
        self.assertFalse(promoted_ids)
        incompatible.assert_called_once_with(context)

        compatible = Mock(return_value=True)
        graph_batch, promoted_ids = _make_single_token_context_graph_batch(batch, compatible)
        self.assertIsNot(graph_batch, batch)
        self.assertEqual(graph_batch.generation_requests, [context])
        self.assertEqual(promoted_ids, frozenset({context.py_request_id}))
        compatible.assert_called_once_with(context)

    def test_multimodal_pending_event_is_rechecked(self) -> None:
        context = _make_request_stub(1)
        context.py_multimodal_data = {}
        context.py_mm_encoder_event = object()
        batch = ScheduledRequests()
        batch.context_requests_last_chunk = [context]
        compatible = Mock(return_value=True)

        graph_batch, promoted_ids = _make_single_token_context_graph_batch(batch, compatible)
        self.assertIs(graph_batch, batch)
        self.assertFalse(promoted_ids)
        compatible.assert_not_called()

        context.py_mm_encoder_event = None
        graph_batch, promoted_ids = _make_single_token_context_graph_batch(batch, compatible)
        self.assertIsNot(graph_batch, batch)
        self.assertEqual(promoted_ids, frozenset({context.py_request_id}))
        compatible.assert_called_once_with(context)

    def test_multimodal_decode_compatibility_uses_final_prompt_token(self) -> None:
        graphs = decoder_graphs(decoder_config())
        graphs.model = SimpleNamespace(
            config=SimpleNamespace(vocab_size=100),
            mm_token_ids=torch.tensor([99], dtype=torch.int32),
        )
        request = _create_request_with_tokens([11, 99, 22], 1)

        request.context_current_position = 2
        self.assertTrue(graphs._is_final_multimodal_context_decode_compatible(request))

        request.context_current_position = 1
        self.assertFalse(graphs._is_final_multimodal_context_decode_compatible(request))

        graphs.model.mm_token_ids = None
        request = _create_request_with_tokens([11, 100], 2)
        request.context_current_position = 1
        self.assertFalse(graphs._is_final_multimodal_context_decode_compatible(request))

        graphs.model.mm_token_ids = torch.tensor([99], dtype=torch.int32)
        graphs.model.model_config = SimpleNamespace(
            pretrained_config=SimpleNamespace(rope_scaling={"type": "mrope"})
        )
        graphs = decoder_graphs(decoder_config(use_mrope=True), model=graphs.model)
        request = _create_request_with_tokens([11, 22], 3)
        request.context_current_position = 1
        request.py_multimodal_data = {"mrope_config": {}}
        self.assertTrue(graphs._is_final_multimodal_context_decode_compatible(request))

        request.py_multimodal_data["multimodal_embedding"] = object()
        self.assertFalse(graphs._is_final_multimodal_context_decode_compatible(request))

        request.py_multimodal_data["mrope_config"]["mrope_position_deltas"] = object()
        self.assertTrue(graphs._is_final_multimodal_context_decode_compatible(request))

    def test_lora_graph_variant_selection(self) -> None:
        graphs = decoder_graphs(decoder_config())
        graphs._lora = SimpleNamespace(cuda_graph_manager=object())
        graphs._force_lora_graph_for_capture = None
        graphs = decoder_graphs(decoder_config(cuda_graph_specialize_lora=True), lora=graphs._lora)
        request = _make_request_stub(7)
        batch = ScheduledRequests()
        batch.generation_requests = [request]

        self.assertFalse(graphs.use_lora_cuda_graph(batch))

        request.lora_task_id = 42
        self.assertTrue(graphs.use_lora_cuda_graph(batch))

        request.lora_task_id = None
        graphs = decoder_graphs(decoder_config(cuda_graph_specialize_lora=False), lora=graphs._lora)
        self.assertTrue(graphs.use_lora_cuda_graph(batch))

        graphs._force_lora_graph_for_capture = False
        self.assertFalse(graphs.use_lora_cuda_graph(batch))


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("capacities", "threshold", "expected_modes"),
    [
        pytest.param((64, 128, 192, 256), 128, {True}, id="mixed-families"),
        pytest.param((256, 256, 256, 256), 128, {False, True}, id="matching-families"),
        pytest.param((64, None, 192, 256), 128, set(), id="missing-batch"),
        pytest.param((64, 128, 192, 256), None, {False}, id="single-family"),
    ],
)
def test_generation_capture_agrees_on_sequence_family(
    capacities: tuple[int | None, ...], threshold: int | None, expected_modes: set[bool]
) -> None:
    class GatherGroup:
        def __init__(self, world_size: int) -> None:
            self.values = [0] * world_size
            self.barrier = Barrier(world_size, timeout=30)

        def allgather(self, rank: int, value: int) -> list[int]:
            self.values[rank] = value
            self.barrier.wait()
            result = list(self.values)
            self.barrier.wait()
            return result

    group = GatherGroup(len(capacities))

    def capture_rank(rank: int) -> tuple[tuple[bool, ...], tuple[bool, ...]]:
        mapping = Mapping(
            world_size=len(capacities),
            cp_size=len(capacities),
            rank=rank,
            cp_config={"cp_type": CpType.HELIX},
        )
        cuda_runner = generation_graph_runner(mapping, threshold)
        captured_modes = []

        def create_request(
            resources: ResourceManager,
            batch_size: int,
            draft_len: int,
            max_seq_len: int,
            **kwargs: object,
        ) -> ScheduledRequests | None:
            capacity = capacities[rank]
            if capacity is None:
                return None
            request = _create_request_with_tokens([1] * min(capacity, max_seq_len), rank)
            batch = ScheduledRequests()
            batch.generation_requests = [request]
            return batch

        def forward(batch: ScheduledRequests, *args: object, **kwargs: object) -> None:
            key = cuda_runner.get_graph_key(batch)
            assert key is not None
            captured_modes.append(key.short_seq_len_mode)
            cuda_runner.graph_metadata[key] = {"attn_metadata": object(), "spec_metadata": None}

        dummy_requests = Mock()
        dummy_requests.create_cuda_graph_warmup_request.side_effect = create_request
        dummy_requests.release_batch_context.side_effect = (
            lambda request, resources: contextlib.nullcontext(request)
        )
        runner = decoder_graphs(
            decoder_config(
                max_batch_size=1,
                max_seq_len=512,
                cuda_graph_batch_sizes=[1],
                enable_autotuner=False,
            ),
            mapping=mapping,
            cuda_graph_runner=cuda_runner,
            dummy_requests=dummy_requests,
            agreement=WarmupAgreement(
                Mock(
                    world_size=len(capacities),
                    rank=rank,
                    allgather=partial(group.allgather, rank),
                ),
                mapping,
            ),
            forward_warmup=forward,
        )
        runner._capture_generation_cuda_graphs(
            ResourceManager({ResourceManagerType.KV_CACHE_MANAGER: Mock(spec=KVCacheManagerV2)})
        )
        live_graphs = []
        for prompt_len in (64, 320):
            for child_ids in ([], [101, 102]):
                requests = merge_helix_requests(
                    [
                        RequestQueueItem(
                            100,
                            Request(
                                input_token_ids=[1] * prompt_len,
                                max_tokens=4,
                                sampling_config=SamplingConfig(
                                    num_return_sequences=1 + len(child_ids)
                                ),
                            ),
                            child_req_ids=child_ids,
                        )
                    ],
                    cp_rank=rank,
                    cp_size=len(capacities),
                    tokens_per_block=64,
                    exclude_last_generation_logits=False,
                )
                assert len(requests) == 1 + len(child_ids)
                for request in requests:
                    local_prompt_len = 64 * len(range(rank, prompt_len // 64, len(capacities)))
                    assert request.py_prompt_len == local_prompt_len
                    assert request.seqlen_this_rank_cp == local_prompt_len
                    request.add_new_token(1, 0)
                    batch = ScheduledRequests()
                    batch.generation_requests = [request]
                    for overlap in (False, True):
                        request.py_batch_idx = 0 if overlap else None
                        state = SimpleNamespace(new_tokens=torch.empty(1)) if overlap else None
                        _, _, key = cuda_runner.maybe_get_cuda_graph(
                            batch,
                            enable_spec_decode=False,
                            attn_metadata=Mock(),
                            new_tensors_device=state,
                        )
                        expected_mode = (
                            threshold is not None and prompt_len + 1 + overlap <= threshold
                        )
                        assert (key is not None) is (expected_mode in expected_modes)
                        if key is not None:
                            assert key.short_seq_len_mode is expected_mode
                        live_graphs.append(key is not None)
        return tuple(captured_modes), tuple(live_graphs)

    with (
        patch.object(torch.cuda, "synchronize"),
        ThreadPoolExecutor(max_workers=len(capacities)) as workers,
    ):
        futures = [workers.submit(capture_rank, rank) for rank in range(len(capacities))]
        results = [future.result(timeout=60) for future in futures]
    assert all(result == results[0] for result in results)
    assert set(results[0][0]) == expected_modes


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("ready", "warmup_only"),
    [
        pytest.param((False, True), False, id="rank-local-fallback"),
        pytest.param((False, False), False, id="all-ranks-unready"),
        pytest.param((True, True), False, id="all-ranks-ready"),
        pytest.param((False, True), True, id="eager-profiling"),
    ],
)
def test_generation_capture_agrees_on_backend_readiness(
    monkeypatch: pytest.MonkeyPatch, ready: tuple[bool, bool], warmup_only: bool
) -> None:
    monkeypatch.delenv("TRTLLM_GEMM_ALLREDUCE_FUSION_ENABLED", raising=False)
    captured_ranks = []
    outcomes = []
    submitted_votes = []
    native_graph = MagicMock()
    native_graph.pool.return_value = (1, 2)
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: native_graph)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: (1, 2))

    for rank in range(len(ready)):
        mapping = Mapping(
            world_size=len(ready),
            cp_size=len(ready),
            rank=rank,
            cp_config={"cp_type": CpType.HELIX},
        )
        cuda_runner = generation_graph_runner(mapping, None)
        cuda_runner.is_warmup_only = warmup_only
        cuda_runner.shared_static_tensors = {
            "input_ids": torch.ones(1, dtype=torch.int32),
            "position_ids": torch.zeros(1, 1, dtype=torch.int32),
        }
        monkeypatch.setattr(cuda_runner, "replay", lambda *args, **kwargs: torch.ones(1))

        class BackendMetadata(AttentionMetadata):
            warmed = False

            def is_cuda_graph_capture_ready(self) -> bool:
                assert self.warmed, "Readiness must be checked after the eager forward"
                return ready[rank]

        metadata = BackendMetadata(
            num_contexts=0,
            max_num_requests=1,
            max_num_tokens=1,
        )

        def forward(inputs: dict[str, object]) -> torch.Tensor:
            metadata.warmed = True
            return torch.ones(1)

        @contextlib.contextmanager
        def capture(*args: object, **kwargs: object) -> Iterator[None]:
            captured_ranks.append(rank)
            yield

        monkeypatch.setattr(cuda_graph_runner_module, "nccl_window_graph_capture", capture)

        def allgather(value: int) -> list[int]:
            assert value == int(ready[rank])
            submitted_votes.append(bool(value))
            return [int(flag) for flag in ready]

        agreement = WarmupAgreement(
            Mock(world_size=len(ready), allgather=allgather),
            mapping,
        )
        graphs = decoder_graphs(
            decoder_config(), mapping=mapping, cuda_graph_runner=cuda_runner, agreement=agreement
        )
        key = KeyType(batch_size=1, draft_len=0)
        inputs = {**cuda_runner.shared_static_tensors, "attn_metadata": metadata}
        try:
            with cuda_runner.allow_capture():
                graphs._run(
                    key,
                    inputs,
                    forward,
                    lambda inputs: None,
                    attn_metadata=metadata,
                    draft_kv_cache_manager=None,
                    moe_load_balancer=None,
                    enable_spec_decode=False,
                    gather_context_logits=False,
                    position_id_offsets=None,
                )
        except RuntimeError as error:
            outcomes.append(str(error))
        else:
            outcomes.append(None)
        assert metadata.warmed
        if outcomes[-1] is not None:
            assert key not in cuda_runner.graph_metadata
            assert key not in cuda_runner.graphs
    if not warmup_only and not all(ready):
        assert all(
            error is not None and "not ready" in error and "every rank" in error
            for error in outcomes
        ), outcomes
    else:
        assert outcomes == [None] * len(ready)
    assert submitted_votes == ([] if warmup_only else list(ready))
    assert captured_ranks == (list(range(len(ready))) if not warmup_only and all(ready) else [])


@pytest.mark.cpu_only
@pytest.mark.parametrize("fails", [False, True], ids=["success", "failure"])
def test_generation_capture_passes_local_speculation_state(fails: bool) -> None:
    runner = decoder_graphs(
        decoder_config(),
        cuda_graph_runner=Mock(
            spec_set=[
                "enabled",
                "is_warmup_only",
                "short_long_seq_len_threshold",
                "set_capture_sample_type",
            ],
            enabled=True,
            is_warmup_only=False,
            short_long_seq_len_threshold=None,
        ),
    )
    resource_manager = Mock()
    assert not runner._config.is_spec_decode
    batches = {}

    def create_request(
        resources: ResourceManager, batch_size: int, draft_len: int, *args: object, **kwargs: object
    ) -> ScheduledRequests:
        return batches.setdefault(draft_len, ScheduledRequests())

    forward_warmup = Mock(side_effect=RuntimeError("capture failure") if fails else None)
    with (
        patch.object(runner, "_get_graphs_to_capture", return_value=[(1, 0), (1, 2)]),
        patch.object(
            runner._dummy_requests, "create_cuda_graph_warmup_request", side_effect=create_request
        ),
        patch.object(
            runner._dummy_requests,
            "release_batch_context",
            side_effect=lambda request, resources: contextlib.nullcontext(request),
        ),
        patch.object(runner, "_forward_warmup", forward_warmup),
        patch.object(torch.cuda, "synchronize"),
    ):
        if fails:
            with pytest.raises(RuntimeError, match="capture failure"):
                runner._capture_generation_cuda_graphs(resource_manager)
        else:
            runner._capture_generation_cuda_graphs(resource_manager)

    expected_calls = [
        call(batches[2], resource_manager, enable_spec_decode=True, runtime_draft_len=2)
    ]
    if not fails:
        expected_calls.append(
            call(batches[0], resource_manager, enable_spec_decode=False, runtime_draft_len=0)
        )
    assert forward_warmup.call_args_list == expected_calls
    assert runner.force_lora_graph_for_capture is None


@pytest.mark.cpu_only
def test_generation_capture_runs_one_pass_per_kv_regime() -> None:
    runner = decoder_graphs(
        decoder_config(max_seq_len=20000),
        cuda_graph_runner=Mock(
            enabled=True, is_warmup_only=False, short_long_seq_len_threshold=None
        ),
    )
    resource_manager = Mock()
    warmup_lengths = []

    def create_request(
        resources: ResourceManager,
        batch_size: int,
        draft_len: int,
        max_seq_len: int,
        **kwargs: object,
    ) -> ScheduledRequests:
        warmup_lengths.append(max_seq_len)
        return ScheduledRequests()

    def resolver(batch_size: int, draft_len: int) -> tuple[int, ...]:
        return (8192, 16384, 20096) if batch_size == 2 else (20096,)

    variants = [kv_regime_variant(resolver)]
    with (
        patch.object(runner, "_decode_graph_variants", return_value=variants),
        patch.object(runner, "_get_graphs_to_capture", return_value=[(2, 0), (1, 0)]),
        patch.object(
            runner._dummy_requests, "create_cuda_graph_warmup_request", side_effect=create_request
        ),
        patch.object(
            runner._dummy_requests,
            "release_batch_context",
            side_effect=lambda request, resources: contextlib.nullcontext(request),
        ),
        patch.object(runner, "_forward_warmup", Mock()),
        patch.object(torch.cuda, "synchronize"),
    ):
        runner._capture_generation_cuda_graphs(resource_manager)

    graph_runner = runner.cuda_graph_runner
    graph_runner.set_graph_variants.assert_called_once_with(tuple(variants))
    # one pass per regime of the shape, largest first; the warmup request never exceeds the engine's
    # max_seq_len; a shape with a single regime runs one pass
    assert warmup_lengths == [20000, 16384, 8192, 20000]
    pinned = [c.args for c in graph_runner.set_capture_variant.call_args_list]
    assert pinned == [("kv_regime", value) for value in (20096, 16384, 8192, 20096, None)]


@pytest.mark.cpu_only
def test_generation_capture_runs_one_pass_per_packed_split_variant() -> None:
    runner = decoder_graphs(
        decoder_config(max_seq_len=20000),
        cuda_graph_runner=Mock(
            enabled=True, is_warmup_only=False, short_long_seq_len_threshold=None
        ),
    )
    resource_manager = Mock()
    warmups = []

    def create_request(
        resources: ResourceManager,
        batch_size: int,
        draft_len: int,
        max_seq_len: int,
        **kwargs: object,
    ) -> ScheduledRequests:
        warmups.append((batch_size, max_seq_len))
        return ScheduledRequests()

    variants = [
        packed_split_variant(
            PackedSplitDecisions(
                variants=lambda batch_size, draft_len: (False, True)
                if batch_size == 2
                else (True,),
                decide=lambda batch_size, draft_len, kv_lens: True,
            )
        )
    ]

    with (
        patch.object(runner, "_decode_graph_variants", return_value=variants),
        patch.object(runner, "_get_graphs_to_capture", return_value=[(2, 0), (1, 0)]),
        patch.object(
            runner._dummy_requests, "create_cuda_graph_warmup_request", side_effect=create_request
        ),
        patch.object(
            runner._dummy_requests,
            "release_batch_context",
            side_effect=lambda request, resources: contextlib.nullcontext(request),
        ),
        patch.object(runner, "_forward_warmup", Mock()),
        patch.object(torch.cuda, "synchronize"),
    ):
        runner._capture_generation_cuda_graphs(resource_manager)

    graph_runner = runner.cuda_graph_runner
    graph_runner.set_graph_variants.assert_called_once_with(tuple(variants))
    # one pass per decision of the shape; a shape with the split graph alone runs one pass
    assert warmups == [(2, 20000), (2, 20000), (1, 20000)]
    pinned = [c.args for c in graph_runner.set_capture_variant.call_args_list]
    assert pinned == [("packed_split", value) for value in (0, 1, 1, None)]


def _kv_regimes(
    runner: DecoderCudaGraphs, resource_manager: Mock, four_x_unavailable: str | None = None
):
    """The KV regimes of the FP4 MLA decode on a device that can host the 4x kernel unless a reason says not."""
    return graph_resolvers.resolve_fp4_mla_kv_regimes(
        kv_cache_manager=resource_manager.get_resource_manager(None),
        model=runner.model,
        mapping=runner.mapping,
        sm_count_fn=runner._decode_sm_count,
        four_x_unavailable_fn=lambda: four_x_unavailable,
    )


def _packed_split_decisions(runner: DecoderCudaGraphs, resource_manager: Mock):
    """The packed split decisions of the FP4 MLA decode, resolved with what the graph component passes."""
    return graph_resolvers.resolve_fp4_mla_packed_split(
        kv_cache_manager=resource_manager.get_resource_manager(None),
        model=runner.model,
        mapping=runner.mapping,
        sm_count_fn=runner._decode_sm_count,
    )


@pytest.mark.cpu_only
def test_packed_split_resolver_resolves_only_for_the_fp4_mla_packed_decode(monkeypatch) -> None:
    from tensorrt_llm._torch.attention.mla import MLA

    monkeypatch.delenv("TRTLLM_FP4_MLA_SPLIT_KV", raising=False)
    mla_layer = Mock(spec=MLA)
    mla_layer.num_heads_tp = 128
    model = Mock()
    model.modules.return_value = [torch.nn.Identity(), mla_layer, mla_layer]
    runner = decoder_graphs(decoder_config(), model=model)
    fp4_kv_cache_manager = Mock(spec=["max_blocks_per_seq", "fp4_mla_layout"])
    resource_manager = Mock()
    config_module = "tensorrt_llm._torch.attention.backends.fp4_mla.config"

    # a KV cache without the FP4 MLA page table (every other model) resolves nothing and never
    # probes the FP4 MLA switches
    resource_manager.get_resource_manager.return_value = Mock(spec=["max_blocks_per_seq"])
    with patch(f"{config_module}._fp4_mla_split_on_demand_enabled", return_value=True) as enabled:
        assert _packed_split_decisions(runner, resource_manager) is None
    enabled.assert_not_called()
    resource_manager.get_resource_manager.return_value = fp4_kv_cache_manager

    # TRTLLM_FP4_MLA_SPLIT_ON_DEMAND=0 resolves nothing
    with patch(f"{config_module}._fp4_mla_split_on_demand_enabled", return_value=False):
        assert _packed_split_decisions(runner, resource_manager) is None

    with (
        patch(f"{config_module}._fp4_mla_split_on_demand_enabled", return_value=True),
        patch(f"{config_module}._fp4_mla_packed_q_enabled", return_value=True),
        patch.object(runner, "_decode_sm_count", return_value=212),
    ):
        resolver = _packed_split_decisions(runner, resource_manager)
        # q = 4 (4 m-tiles, 26 tasks per wave): an unsplit graph from 18 requests; q = 1 from 71
        assert resolver.variants(128, 3) == (False, True)
        assert resolver.variants(16, 3) == (True,)
        assert resolver.variants(106, 0) == (False, True)
        assert resolver.variants(70, 0) == (True,)
        # the step decides on its rows' KV lengths through the plan mirror (tested with the plan)
        from tensorrt_llm._torch.attention.backends.fp4_mla import packed_plan

        with patch.object(packed_plan, "packed_split_needed", return_value=False) as needed:
            assert resolver.decide(32, 3, [2048] * 32) is False
        needed.assert_called_once_with([2048] * 32, query_len=4, m_tiles=4, sm_count=212)
        # a fixed TRTLLM_FP4_MLA_SPLIT_KV keeps the budget: nothing to key by
        monkeypatch.setenv("TRTLLM_FP4_MLA_SPLIT_KV", "3")
        assert _packed_split_decisions(runner, resource_manager) is None
        monkeypatch.delenv("TRTLLM_FP4_MLA_SPLIT_KV")
        # Helix keeps its split budget: nothing to key by
        with patch.object(runner.mapping, "has_cp_helix", return_value=True):
            assert _packed_split_decisions(runner, resource_manager) is None
        # a model without MLA layers has no FP4 MLA decode to key by
        model.modules.return_value = [torch.nn.Identity()]
        assert _packed_split_decisions(runner, resource_manager) is None
        model.modules.return_value = [mla_layer]
    # the decision only exists behind the packed-Q cutedsl decode
    with (
        patch(f"{config_module}._fp4_mla_split_on_demand_enabled", return_value=True),
        patch(f"{config_module}._fp4_mla_packed_q_enabled", return_value=False),
    ):
        assert _packed_split_decisions(runner, resource_manager) is None


@pytest.mark.cpu_only
def test_kv_regime_capture_passes_cover_every_family_a_step_can_key() -> None:
    capture_passes = graph_resolvers.kv_regime_capture_passes
    # one warm-up length: every regime below it and the one covering it, largest first
    assert capture_passes([30080], (12287, 16384, 30080)) == [
        (30080, 30080),
        (16384, 16384),
        (12287, 12287),
    ]
    # an engine max_seq_len under a ceiling captures that regime at max_seq_len and nothing above it
    assert capture_passes([20000], (12287, 16384, 32768, 65536)) == [
        (20000, 32768),
        (16384, 16384),
        (12287, 12287),
    ]
    # a sparse short/long split adds the short family in the regime covering the short length only
    assert capture_passes([30080, 2044], (12287, 16384, 30080)) == [
        (30080, 30080),
        (16384, 16384),
        (12287, 12287),
        (2044, 12287),
    ]


@pytest.mark.cpu_only
def test_kv_regime_resolver_resolves_only_for_the_fp4_mla_4x_decode() -> None:
    from tensorrt_llm._torch.attention.mla import MLA

    mla_layer = Mock(spec=MLA)
    mla_layer.num_heads_tp = 128
    model = Mock()
    model.modules.return_value = [torch.nn.Identity(), mla_layer, mla_layer]
    runner = decoder_graphs(decoder_config(), model=model)
    fp4_kv_cache_manager = Mock(spec=["max_blocks_per_seq", "fp4_mla_layout"])
    fp4_kv_cache_manager.max_blocks_per_seq = 235
    resource_manager = Mock()
    resource_manager.get_resource_manager.return_value = fp4_kv_cache_manager
    config_module = "tensorrt_llm._torch.attention.backends.fp4_mla.config"

    # a KV cache without the FP4 MLA page table (every other model) resolves nothing and never
    # probes the FP4 MLA switches, even when they are set
    resource_manager.get_resource_manager.return_value = Mock(spec=["max_blocks_per_seq"])
    with patch(f"{config_module}._fp4_mla_cutedsl_4x_enabled", return_value=True) as enabled:
        assert _kv_regimes(runner, resource_manager) is None
        # the graph component asks the attention backend, which declares no variant for such a cache
        assert runner._decode_graph_variants(resource_manager) == []
    enabled.assert_not_called()
    resource_manager.get_resource_manager.return_value = fp4_kv_cache_manager

    # the default (4x off) resolves nothing
    with patch(f"{config_module}._fp4_mla_cutedsl_4x_enabled", return_value=False):
        assert _kv_regimes(runner, resource_manager) is None

    with (
        patch(f"{config_module}._fp4_mla_cutedsl_4x_enabled", return_value=True),
        patch(f"{config_module}._fp4_mla_packed_q_enabled", return_value=True),
        patch.object(runner, "_decode_sm_count", return_value=212),
    ):
        resolver = _kv_regimes(runner, resource_manager)
        # capacity = blocks per sequence x 128 tokens; the regimes of a shape follow its 4x KV floor: 128 requests
        # of q = 4 (5.6 waves) split at 8K, 16 requests (one wave) and q = 1 (no 4x path) keep one regime
        assert resolver(128, 3) == (8191, 30080)
        assert resolver(32, 3) == (2047, 30080)
        assert resolver(16, 3) == (30080,)
        assert resolver(128, 0) == (30080,)
        # a KV cache without the FP4 MLA page table carries no fp4_mla_state: no regimes
        resource_manager.get_resource_manager.return_value = Mock(spec=["max_blocks_per_seq"])
        assert _kv_regimes(runner, resource_manager) is None
        resource_manager.get_resource_manager.return_value = fp4_kv_cache_manager
        # Helix decodes on the 2x kernel: no regimes
        with patch.object(runner.mapping, "has_cp_helix", return_value=True):
            assert _kv_regimes(runner, resource_manager) is None
        # a model without MLA layers (or with unequal head counts) has no FP4 MLA decode to key by
        model.modules.return_value = [torch.nn.Identity()]
        assert _kv_regimes(runner, resource_manager) is None
        other_layer = Mock(spec=MLA)
        other_layer.num_heads_tp = 64
        model.modules.return_value = [mla_layer, other_layer]
        assert _kv_regimes(runner, resource_manager) is None
        model.modules.return_value = [mla_layer]
        # a device that cannot host the 4x kernel decodes every step on 2x: no regimes, as with Helix
        assert _kv_regimes(runner, resource_manager, "too little shared memory") is None
    # the dispatcher runs only behind the packed-Q cutedsl decode
    with (
        patch(f"{config_module}._fp4_mla_cutedsl_4x_enabled", return_value=True),
        patch(f"{config_module}._fp4_mla_packed_q_enabled", return_value=False),
    ):
        assert _kv_regimes(runner, resource_manager) is None


@pytest.mark.cpu_only
def test_kv_regime_resolver_resolves_each_graph_shape_once() -> None:
    from tensorrt_llm._torch.attention.backends.fp4_mla import fp4_mla_dispatch
    from tensorrt_llm._torch.attention.mla import MLA

    mla_layer = Mock(spec=MLA)
    mla_layer.num_heads_tp = 128
    model = Mock()
    model.modules.return_value = [mla_layer]
    runner = decoder_graphs(decoder_config(), model=model)
    fp4_kv_cache_manager = Mock(spec=["max_blocks_per_seq", "fp4_mla_layout"])
    fp4_kv_cache_manager.max_blocks_per_seq = 235
    resource_manager = Mock()
    resource_manager.get_resource_manager.return_value = fp4_kv_cache_manager
    config_module = "tensorrt_llm._torch.attention.backends.fp4_mla.config"

    with (
        patch(f"{config_module}._fp4_mla_cutedsl_4x_enabled", return_value=True),
        patch(f"{config_module}._fp4_mla_packed_q_enabled", return_value=True),
        patch.object(runner, "_decode_sm_count", return_value=212),
        patch.object(
            fp4_mla_dispatch, "kv_regimes_for_batch", return_value=(12345, 30080)
        ) as regimes,
    ):
        resolver = _kv_regimes(runner, resource_manager)
        # the graph runner resolves every decode step; each shape is computed once
        for _ in range(3):
            assert resolver(64, 3) == (12345, 30080)
        assert resolver(32, 3) == (12345, 30080)
        assert regimes.call_count == 2
    # replay keeps the ceilings its graphs were captured for, whatever the dispatcher says later
    assert resolver(64, 3) == (12345, 30080)
    assert regimes.call_count == 2


@pytest.mark.cpu_only
@pytest.mark.parametrize("schedule", [{4: 4, 8: 2, 16: 1}, {4: 2}, {16: 4}, {4: 0}])
def test_dynamic_warmup_graphs_match_replay_schedule(schedule: dict[int, int]) -> None:
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.graphs import (
        compute_dynamic_draft_len_mapping,
    )
    from tensorrt_llm._torch.speculative.utils import get_draft_len_for_batch_size

    batch_sizes = [1, 2, 4, 8, 16]
    mode = SimpleNamespace(support_dynamic_draft_len=lambda: True)
    runner = decoder_graphs(
        decoder_config(
            is_spec_decode=False,
            spec_config=SimpleNamespace(draft_len_schedule=schedule, spec_dec_mode=mode),
            cuda_graph_batch_sizes=batch_sizes,
            original_max_draft_len=max(schedule.values()),
        )
    )
    runner._dynamic_draft_len_mapping = compute_dynamic_draft_len_mapping(runner._config)
    graphs = runner._get_graphs_to_capture(batch_sizes)
    replay = object.__new__(CUDAGraphRunner)
    replay.clear = Mock()
    replay.supported_batch_sizes = batch_sizes
    replay.dynamic_draft_len_mapping = runner._dynamic_draft_len_mapping

    reachable_graphs = set()
    for batch_size in range(1, max(batch_sizes) + 1):
        draft_len = get_draft_len_for_batch_size(schedule, batch_size, max(schedule.values()))
        padded_size = replay._round_up_batch_size_with_draft_len(batch_size, draft_len)
        assert padded_size >= batch_size
        reachable_graphs.add((padded_size, draft_len))

    assert set(graphs) == reachable_graphs
    assert len(graphs) == len(reachable_graphs)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "manager_cls",
    [pytest.param(KVCacheManager, marks=pytest.mark.post_merge), KVCacheManagerV2],
)
@pytest.mark.parametrize(("max_seq_len", "threshold"), [(1024, 128), (2051, 2048)])
def test_helix_graph_warmup_uses_cache_token_units(
    manager_cls, max_seq_len: int, threshold: int
) -> None:
    requests = Mock()
    requests.release_batch_context.return_value = contextlib.nullcontext(None)
    graphs = decoder_graphs(
        decoder_config(max_seq_len=max_seq_len, cuda_graph_batch_sizes=[1]),
        mapping=Mapping(world_size=4, cp_size=4, cp_config={"cp_type": "HELIX"}),
        cuda_graph_runner=Mock(
            enabled=True, is_warmup_only=False, short_long_seq_len_threshold=None
        ),
        dummy_requests=requests,
    )
    manager = Mock(spec=manager_cls, context_swa_layer_limit=None)
    resources = ResourceManager({ResourceManagerType.KV_CACHE_MANAGER: manager})
    graphs.run_cuda_graph_warmup(resources)
    lengths = [call.args[3] for call in requests.create_cuda_graph_warmup_request.call_args_list]
    assert lengths == [max_seq_len]

    requests.create_cuda_graph_warmup_request.reset_mock()
    graphs.cuda_graph_runner.short_long_seq_len_threshold = threshold
    graphs.run_cuda_graph_warmup(resources)
    lengths = [call.args[3] for call in requests.create_cuda_graph_warmup_request.call_args_list]
    assert lengths == [max_seq_len, threshold - 1]


@pytest.fixture
def lora_graph_warmup(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[DecoderCudaGraphs, ResourceManager, list[str]]:
    events: list[str] = []
    requests = Mock()
    requests.create_cuda_graph_warmup_request.return_value = ScheduledRequests()
    requests.release_batch_context.side_effect = lambda request, resources: (
        contextlib.nullcontext(request)
    )
    graphs = decoder_graphs(
        decoder_config(cuda_graph_batch_sizes=[1, 2]),
        mapping=Mapping(world_size=2, rank=0, pp_size=2),
        cuda_graph_runner=Mock(
            enabled=True, is_warmup_only=True, short_long_seq_len_threshold=None
        ),
        dummy_requests=requests,
        metadata=SimpleNamespace(spec_metadata=None),
        lora=SimpleNamespace(cuda_graph_manager=object()),
        forward_warmup=Mock(side_effect=lambda *args, **kwargs: events.append("forward")),
    )
    tuner = SimpleNamespace(
        cache_pp_recv=lambda: events.append("cache_pp_recv"),
        cache_pp_send=lambda: events.append("cache_pp_send"),
        clean_pp_flag=lambda: events.append("clean_pp_flag"),
    )
    module = "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.graphs"
    monkeypatch.delenv("TLLM_AUTOTUNER_CACHE_PATH", raising=False)
    monkeypatch.setattr(f"{module}.AutoTuner.get", lambda: tuner)
    monkeypatch.setattr(f"{module}.autotune", lambda **kwargs: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: events.append("synchronize"))
    return graphs, ResourceManager({}), events


@pytest.mark.cpu_only
@pytest.mark.parametrize("mode", ["lora", "disabled", "no_lora", "capture"])
def test_lora_graph_warmup_hands_pp_cache_off_before_each_gpu_wait(
    lora_graph_warmup: tuple[DecoderCudaGraphs, ResourceManager, list[str]], mode: str
) -> None:
    graphs, resources, events = lora_graph_warmup
    if mode == "disabled":
        graphs._config = replace(graphs._config, enable_autotuner=False)
    elif mode == "no_lora":
        graphs._lora.cuda_graph_manager = None
    elif mode == "capture":
        graphs.cuda_graph_runner.is_warmup_only = False

    graphs.run_cuda_graph_warmup(resources)

    if mode == "lora":
        assert events == [
            "forward",
            "cache_pp_recv",
            "cache_pp_send",
            "clean_pp_flag",
            "synchronize",
        ] * 2 + ["clean_pp_flag"]
    else:
        assert events == ["forward", "synchronize"] * 2


@pytest.mark.cpu_only
@pytest.mark.parametrize("graphs_enabled", [True, False])
def test_lora_graph_warmup_without_a_forward_hands_pp_cache_off_once(
    lora_graph_warmup: tuple[DecoderCudaGraphs, ResourceManager, list[str]],
    graphs_enabled: bool,
) -> None:
    graphs, resources, events = lora_graph_warmup
    graphs.cuda_graph_runner.enabled = graphs_enabled
    graphs._dummy_requests.create_cuda_graph_warmup_request.return_value = None

    graphs.run_cuda_graph_warmup(resources)

    assert events == ["cache_pp_recv", "cache_pp_send", "clean_pp_flag"]


@pytest.mark.cpu_only
def test_lora_graph_warmup_failure_does_not_repeat_a_completed_handoff(
    lora_graph_warmup: tuple[DecoderCudaGraphs, ResourceManager, list[str]],
) -> None:
    graphs, resources, events = lora_graph_warmup
    graphs._forward_warmup = Mock(side_effect=[None, RuntimeError("warmup failed")])

    with pytest.raises(RuntimeError, match="warmup failed"):
        graphs.run_cuda_graph_warmup(resources)

    assert events == [
        "cache_pp_recv",
        "cache_pp_send",
        "clean_pp_flag",
        "synchronize",
        "clean_pp_flag",
    ]


@pytest.mark.cpu_only
@pytest.mark.parametrize("graphs_enabled", [True, False])
def test_lora_graph_warmup_failed_handoff_is_not_retried(
    lora_graph_warmup: tuple[DecoderCudaGraphs, ResourceManager, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    graphs_enabled: bool,
) -> None:
    graphs, resources, events = lora_graph_warmup
    graphs.cuda_graph_runner.enabled = graphs_enabled
    receive = Mock(side_effect=RuntimeError("cache receive failed"))
    send = Mock()
    tuner = SimpleNamespace(
        cache_pp_recv=receive,
        cache_pp_send=send,
        clean_pp_flag=lambda: events.append("clean_pp_flag"),
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.graphs.AutoTuner.get",
        lambda: tuner,
    )

    with pytest.raises(RuntimeError, match="cache receive failed"):
        graphs.run_cuda_graph_warmup(resources)

    receive.assert_called_once_with()
    send.assert_not_called()
    assert events == (["forward"] if graphs_enabled else []) + ["clean_pp_flag"]


@pytest.mark.cpu_only
def test_lora_graph_handoff_covers_additional_warmup_forwards_only_in_scope(
    lora_graph_warmup: tuple[DecoderCudaGraphs, ResourceManager, list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graphs, resources, events = lora_graph_warmup

    def additional_warmup(resource_manager: ResourceManager) -> None:
        graphs.forward_discarded_warmup(
            ScheduledRequests(), resource_manager, enable_spec_decode=False, runtime_draft_len=0
        )
        torch.cuda.synchronize()

    monkeypatch.setattr(graphs, "_capture_additional_cuda_graphs", additional_warmup)

    graphs.run_cuda_graph_warmup(resources)
    graphs.forward_discarded_warmup(
        ScheduledRequests(), resources, enable_spec_decode=False, runtime_draft_len=0
    )

    assert events == [
        "forward",
        "cache_pp_recv",
        "cache_pp_send",
        "clean_pp_flag",
        "synchronize",
    ] * 3 + ["clean_pp_flag", "forward"]


class TestWarmupCleanup(unittest.TestCase):
    @pytest.mark.cpu_only
    def test_cuda_graph_metrics_exclude_piecewise_stages(self) -> None:
        """Verify generation graph timing excludes prefill and includes LoRA warmup cleanup."""
        graphs = DecoderCudaGraphs(
            cuda_graph_runner=SimpleNamespace(enabled=True, is_warmup_only=False),
            breakable_cuda_graph_runner=None,
            config=SimpleNamespace(
                enable_autotuner=True, prefill_cuda_graph_backend=PrefillCudaGraphBackend.PIECEWISE
            ),
            mapping=Mapping(),
            model=SimpleNamespace(modules=lambda: []),
            sparse_attention_config=None,
            metrics={},
            dummy_requests=None,
            agreement=None,
            metadata=None,
            get_runtime_tokens_per_gen_step=None,
            dynamic_draft_len_mapping=None,
            lora=SimpleNamespace(cuda_graph_manager=object()),
            forward_warmup=None,
            torch_compile_bypass=contextlib.nullcontext,
            context_promotion_supported=True,
        )
        resource_manager = ResourceManager({})
        events = []

        @contextlib.contextmanager
        def record_metric_scope(metric_name: str, _metrics: dict[str, float]) -> Iterator[None]:
            events.append(("enter", metric_name))
            try:
                yield
            finally:
                events.append(("exit", metric_name))

        autotuner = SimpleNamespace(
            cache_pp_recv=lambda: events.append(("lora", "cache_pp_recv")),
            cache_pp_send=lambda: events.append(("lora", "cache_pp_send")),
            clean_pp_flag=lambda: events.append(("lora", "clean_pp_flag")),
        )
        lora_cleanup_events = [
            ("lora", "cache_pp_recv"),
            ("lora", "cache_pp_send"),
            ("lora", "clean_pp_flag"),
            ("exit", "lora_autotune"),
            ("exit", "gen_cuda_graph_warmup_seconds"),
        ]

        with (
            patch(
                "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.graphs.autotune",
                side_effect=lambda **_: record_metric_scope("lora_autotune", {}),
            ),
            patch(
                "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.graphs.AutoTuner.get",
                return_value=autotuner,
            ),
            patch(
                "tensorrt_llm._torch.modules.linear.flashinfer_mxfp8_decode_graph_capture",
                side_effect=contextlib.nullcontext,
            ),
            patch(
                "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.graphs.timing_metric",
                side_effect=record_metric_scope,
            ),
            patch.object(
                graphs,
                "_capture_generation_cuda_graphs",
                side_effect=lambda _, **kwargs: events.append(("stage", "generation")),
            ) as generation,
            patch.object(
                graphs,
                "_capture_additional_cuda_graphs",
                side_effect=lambda _: events.append(("stage", "additional")),
            ),
            patch.object(
                graphs,
                "_capture_prefill_cuda_graphs",
                side_effect=lambda _: events.append(("stage", "piecewise")),
            ) as piecewise,
        ):
            graphs.run_cuda_graph_warmup(resource_manager)

            self.assertEqual(
                events,
                [
                    ("enter", "gen_cuda_graph_capture_seconds"),
                    ("stage", "generation"),
                    ("stage", "additional"),
                    ("exit", "gen_cuda_graph_capture_seconds"),
                    ("stage", "piecewise"),
                ],
            )

            events.clear()
            piecewise.reset_mock()
            graphs.cuda_graph_runner.is_warmup_only = True
            graphs.run_cuda_graph_warmup(resource_manager)

            self.assertEqual(
                events,
                [
                    ("enter", "gen_cuda_graph_warmup_seconds"),
                    ("enter", "lora_autotune"),
                    ("stage", "generation"),
                    ("stage", "additional"),
                    *lora_cleanup_events,
                ],
            )
            piecewise.assert_not_called()

            events.clear()
            generation.side_effect = RuntimeError("warmup failed")
            with self.assertRaisesRegex(RuntimeError, "warmup failed"):
                graphs.run_cuda_graph_warmup(resource_manager)
            self.assertEqual(
                events,
                [
                    ("enter", "gen_cuda_graph_warmup_seconds"),
                    ("enter", "lora_autotune"),
                    *lora_cleanup_events,
                ],
            )
            piecewise.assert_not_called()

            events.clear()
            generation.reset_mock()
            graphs.cuda_graph_runner.enabled = False
            graphs._config.prefill_cuda_graph_backend = PrefillCudaGraphBackend.DISABLED
            graphs.run_cuda_graph_warmup(resource_manager)
            self.assertEqual(
                events,
                [
                    ("enter", "gen_cuda_graph_warmup_seconds"),
                    ("enter", "lora_autotune"),
                    *lora_cleanup_events,
                ],
            )
            generation.assert_not_called()
            piecewise.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("graphable_breaks", [False, True])
def test_prefill_capture_skips_break_graphs_without_graphable_breaks(
    graphable_breaks: bool,
) -> None:
    """Only a bucket whose breakable graph has graphable breaks captures break graphs."""
    dummy_requests = MagicMock()
    dummy_requests.release_batch_context.return_value.__enter__.return_value = object()
    graphs = decoder_graphs(
        decoder_config(
            prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE,
            prefill_cuda_graph_num_tokens=[16, 128],
            max_num_tokens=256,
        ),
        dummy_requests=dummy_requests,
    )
    runner = Mock(metrics={}, num_break_graphs=0)
    runner.has_graphable_breaks.return_value = graphable_breaks
    graphs.breakable_cuda_graph_runner = runner
    graphs._metrics = collections.defaultdict(float)

    with (
        patch.object(graphs, "_capture_break_graphs") as capture_break_graphs,
        patch("torch.cuda.mem_get_info", return_value=(0, 0)),
        patch("torch.cuda.synchronize"),
    ):
        graphs._capture_prefill_cuda_graphs(ResourceManager({}))

    assert [c.args[0] for c in runner.capture.call_args_list] == [128, 16]
    # Bucket 128 exceeds max_num_tokens // 4, so only bucket 16 is a candidate.
    captured = [c.args[1] for c in capture_break_graphs.call_args_list]
    assert captured == ([16] if graphable_breaks else [])


@pytest.mark.cpu_only
@pytest.mark.parametrize("peers_agree", [False, True])
def test_prefill_capture_gates_are_agreed_across_ranks(peers_agree: bool) -> None:
    """Each bucket is captured, and its break graphs too, on all ranks or none, so the
    ranks keep the same buckets and the prefill graph vote picks one for all of them."""
    dummy_requests = MagicMock()
    dummy_requests.release_batch_context.return_value.__enter__.return_value = object()
    graphs = decoder_graphs(
        decoder_config(
            prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE,
            prefill_cuda_graph_num_tokens=[16],
            max_num_tokens=256,
        ),
        dummy_requests=dummy_requests,
    )
    graphs._metadata.attn_metadata.decoder_replay_plan = None
    runner = Mock(metrics={}, num_break_graphs=0)
    runner.capture.side_effect = lambda num_tokens, forward, scope, can_capture: can_capture()
    runner.has_graphable_breaks.return_value = True
    graphs.breakable_cuda_graph_runner = runner
    graphs._metrics = collections.defaultdict(float)
    local_flags = []

    def agree_flag(flag: bool) -> bool:
        # Stand-in for the all-gather: a peer answers peers_agree.
        local_flags.append(flag)
        return flag and peers_agree

    with (
        patch.object(graphs._agreement, "agree_flag", side_effect=agree_flag),
        patch.object(graphs, "_capture_break_graphs") as capture_break_graphs,
        patch("torch.cuda.mem_get_info", return_value=(0, 0)),
        patch("torch.cuda.synchronize"),
    ):
        graphs._capture_prefill_cuda_graphs(ResourceManager({}))

    # Capture, then break graphs: this rank says yes to both, and its peer decides.
    assert local_flags == [True, True]
    assert capture_break_graphs.call_count == int(peers_agree)


@pytest.mark.cpu_only
@pytest.mark.parametrize("vote_passed", [False, True])
def test_prefill_step_reaches_the_staged_input_vote_only_after_the_graph_vote(
    vote_passed: bool,
) -> None:
    """The staged-input agreement runs inside BreakableCUDAGraphRunner.execute, so a step
    the prefill graph vote turned down runs eagerly with no added all-gather."""
    from tensorrt_llm._torch.utils import (
        get_per_request_prefill_cuda_graph_flag,
        set_per_request_prefill_cuda_graph_flag,
    )

    graphs = decoder_graphs(
        decoder_config(
            prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE,
            prefill_cuda_graph_num_tokens=[8],
        )
    )
    runner = Mock(is_capturing_break_graphs=False, is_warming_up=False)
    runner.has_graph.return_value = True
    graphs.breakable_cuda_graph_runner = runner
    run_model = Mock()
    incoming_flag = get_per_request_prefill_cuda_graph_flag()
    set_per_request_prefill_cuda_graph_flag(vote_passed)
    try:
        graphs._run(
            None,
            {"input_ids": torch.zeros(8, dtype=torch.int)},
            run_model,
            Mock(),
            attn_metadata=None,
            draft_kv_cache_manager=None,
            moe_load_balancer=None,
            enable_spec_decode=False,
            gather_context_logits=False,
            position_id_offsets=None,
        )
    finally:
        set_per_request_prefill_cuda_graph_flag(incoming_flag)

    assert runner.execute.call_count == int(vote_passed)
    assert run_model.call_count == int(not vote_passed)


class _SplitMetadata:
    """resolve_mamba_metadata_cls stand-in: records whether a warmup forward ran under the split knob."""

    splitting = False

    @classmethod
    @contextlib.contextmanager
    def inforward_split_for_warmup(cls) -> Iterator[None]:
        cls.splitting = True
        try:
            yield
        finally:
            cls.splitting = False


def _split_warmup_graphs(plans_splits: bool, max_num_tokens: int = 258):
    kv = Mock(spec=KVCacheManagerV2)
    kv.inforward_snapshot_rows = 2 if plans_splits else 0
    kv.inforward_snapshot_min_main, kv.inforward_snapshot_max_tail = 3, 64
    dummy_requests = MagicMock()
    batch = object()
    dummy_requests.create_warmup_request.return_value = batch
    dummy_requests.release_batch_context.return_value.__enter__.return_value = batch
    forwards = []
    graphs = decoder_graphs(
        decoder_config(max_num_tokens=max_num_tokens),
        cuda_graph_runner=MagicMock(enabled=False, is_warmup_only=False),
        dummy_requests=dummy_requests,
        forward_warmup=lambda b, rm, **kw: forwards.append((b, _SplitMetadata.splitting)),
    )
    return graphs, ResourceManager({ResourceManagerType.KV_CACHE_MANAGER: kv}), forwards


@pytest.mark.cpu_only
@pytest.mark.parametrize("plans_splits", [False, True])
def test_split_kernels_warm_up_without_prefill_graphs(plans_splits):
    """With the prefill CUDA graphs off (the default), no break-graph capture runs a snapshot split: the warmup runs
    one eager context request under the split knob, so the split's kernels compile before serving; once."""
    graphs, resource_manager, forwards = _split_warmup_graphs(plans_splits)
    with (
        patch(
            "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.graphs.resolve_mamba_metadata_cls",
            return_value=_SplitMetadata,
        ),
        patch("torch.cuda.synchronize"),
        patch.object(graphs, "run_cuda_graph_warmup"),
    ):
        graphs.warmup_and_capture(resource_manager)
        graphs.warmup_and_capture(resource_manager)
    assert len(forwards) == (1 if plans_splits else 0)
    if plans_splits:
        assert forwards[0][1], "the warmup forward must plan a split"
        kwargs = graphs._dummy_requests.create_warmup_request.call_args
        assert kwargs.args[1:] == (3 + 64, 0) and kwargs.kwargs == {"num_context_requests": 1}


@pytest.mark.cpu_only
def test_split_warmup_skipped_after_break_graph_capture_or_without_room():
    """A break-graph capture that ran the split variant already compiled the kernels; a token budget below the
    shortest split request cannot plan one."""
    graphs, resource_manager, forwards = _split_warmup_graphs(True)
    graphs._inforward_split_warmed = True
    graphs._warm_inforward_split(resource_manager)
    graphs, resource_manager, forwards_small = _split_warmup_graphs(True, max_num_tokens=32)
    graphs._warm_inforward_split(resource_manager)
    assert forwards == [] and forwards_small == []


@pytest.mark.cpu_only
def test_mrope_dummy_slot_fill_skips_rows_that_hold_it(monkeypatch) -> None:
    """A replay without MRoPE read slots fills the static buffer with the dummy seq slot only
    where it does not hold it already; a copy of real slots, another dummy slot value, more rows,
    another buffer or a capture fill again. A skip writes nothing (the sentinel stays)."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    runner = object.__new__(CUDAGraphRunner)
    runner.clear = Mock()  # This fixture allocates no graph pool.
    runner._mrope_dummy_rows = None
    buf = torch.zeros(16, dtype=torch.long)
    fill = runner._fill_mrope_dummy_slots

    fill(buf, 4, 7)
    assert buf[:4].tolist() == [7] * 4 and int(buf[4]) == 0
    assert runner._mrope_dummy_rows == (buf.data_ptr(), 7, 4)
    buf[0] = -1  # a sentinel no real fill leaves
    fill(buf, 4, 7)  # the rows hold the slot: skipped
    fill(buf, 2, 7)  # fewer rows: skipped
    assert int(buf[0]) == -1
    runner.on_engine_memory_change()
    fill(buf, 4, 7)
    assert buf[:4].tolist() == [7] * 4
    fill(buf, 8, 7)  # more rows: filled
    assert buf[:8].tolist() == [7] * 8
    buf[0] = -1
    runner._mrope_dummy_rows = None  # what replay()'s copy of real slots does
    fill(buf, 4, 7)
    assert buf[:4].tolist() == [7] * 4
    fill(buf, 4, 9)  # another dummy slot value
    assert buf[:4].tolist() == [9] * 4
    other = torch.zeros(16, dtype=torch.long)
    fill(other, 4, 9)  # another buffer
    assert other[:4].tolist() == [9] * 4 and runner._mrope_dummy_rows[0] == other.data_ptr()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    other[0] = -1
    fill(other, 4, 9)  # a capture always fills
    assert int(other[0]) == 9


def _capture_pass_runner() -> MagicMock:
    runner = MagicMock(enabled=True, is_warmup_only=False, skip_capture_warmup=False)
    runner.allow_capture.return_value = contextlib.nullcontext()
    return runner


def _capture_pass_skips(graphs: DecoderCudaGraphs, **kwargs: bool) -> list[bool]:
    """Run both CUDA graph passes and return the skip_capture_warmup flag of the capture pass."""
    runner = graphs.cuda_graph_runner
    observed: list[bool] = []

    def record_pass(_rm: object) -> None:
        if not runner.is_warmup_only:
            observed.append(runner.skip_capture_warmup)

    with (
        patch.object(graphs, "run_cuda_graph_warmup", side_effect=record_pass),
        patch.object(graphs, "_warm_inforward_split"),
    ):
        graphs.warmup_and_capture(ResourceManager({}), **kwargs)
    assert runner.skip_capture_warmup is False
    return observed


def _pass_flags(graphs: DecoderCudaGraphs, **kwargs: bool) -> list[tuple[bool, bool, bool]]:
    """Run both CUDA graph passes and return, per pass, whether it is warmup-only, whether it
    agrees on its tuned tactics after each shape, and whether it skips the eager forwards."""
    runner = graphs.cuda_graph_runner
    observed: list[tuple[bool, bool, bool]] = []

    def record_pass(_rm: object) -> None:
        observed.append(
            (runner.is_warmup_only, graphs._agree_tactics_per_shape, runner.skip_capture_warmup)
        )

    with (
        patch.object(graphs, "run_cuda_graph_warmup", side_effect=record_pass),
        patch.object(graphs, "_warm_inforward_split"),
    ):
        graphs.warmup_and_capture(ResourceManager({}), **kwargs)
    assert runner.skip_capture_warmup is False
    assert graphs._agree_tactics_per_shape is False
    return observed


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "rank_flags,expected_skip",
    [
        ([True, True], True),
        ([True, False], False),
        ([False, True], False),
        ([False, False], False),
    ],
)
def test_skip_capture_warmup_requires_forward_group_agreement(
    rank_flags: list[bool], expected_skip: bool
) -> None:
    """The capture pass drops its eager forwards only when every rank of the forward group
    asks to; a mixed pair keeps them on both ranks. The ranks agree before the warmup-only
    pass, so its collective per-shape tactic agreement runs on both ranks or on neither, and
    both ranks make the same calls to the allgather."""
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup import WarmupAgreement

    mapping = Mapping(world_size=2, tp_size=2)
    allgathers: list[list[object]] = []
    for rank, flag in enumerate(rank_flags):
        peer_dist = MagicMock(world_size=2)
        # The group answers each call with the ranks' votes: their requests, and no FlashInfer
        # MXFP8 tuning. No rank's tactics change at the end of the warmup-only pass, so that
        # answer also holds for the vote on them.
        peer_dist.allgather.side_effect = lambda value: [[int(f), 0] for f in rank_flags]
        graphs = decoder_graphs(
            decoder_config(), mapping=mapping, cuda_graph_runner=_capture_pass_runner()
        )
        graphs._agreement = WarmupAgreement(peer_dist, mapping)
        observed = _pass_flags(graphs, warm_up_before_capture=not flag)
        assert observed == [(True, expected_skip, False), (False, False, expected_skip)], (
            f"rank {rank} disagreed with the group"
        )
        allgathers.append([value for (value,), _ in peer_dist.allgather.call_args_list])
    # The request, then only after a unanimous one, the vote on the tactics.
    assert [len(values) for values in allgathers] == [2 if expected_skip else 1] * 2
    assert [values[0] for values in allgathers] == [[int(flag), 0] for flag in rank_flags]


def _rank_of_two_passes(
    tunes_mxfp8: bool, votes: list[list[int]]
) -> tuple[list[tuple[bool, bool]], list[object]]:
    """Run both CUDA graph passes over two generation shapes on one rank of a pair that asks to
    skip the capture pass's eager forwards. The pair answers the first allgather with ``votes``;
    on every later one the peer sends what this rank sends, as both build the same batches and
    no tactics change. Returns, per forward, whether it is warmup-only and whether its pass skips
    the eager forwards, and the values this rank sent to the allgathers."""
    from tensorrt_llm._torch.modules import linear
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup import WarmupAgreement

    mapping = Mapping(world_size=2, tp_size=2)
    runner = _capture_pass_runner()
    runner.short_long_seq_len_threshold = None
    graphs = decoder_graphs(decoder_config(), mapping=mapping, cuda_graph_runner=runner)
    peer_dist = MagicMock(world_size=2)
    first_answer = [votes]
    peer_dist.allgather.side_effect = lambda value: (
        first_answer.pop() if first_answer else [value, value]
    )
    graphs._agreement = WarmupAgreement(peer_dist, mapping)
    methods = [SimpleNamespace(tune_mxfp8_backends=False)] if tunes_mxfp8 else []
    forwards: list[tuple[bool, bool]] = []

    def forward(batch: ScheduledRequests, resources: ResourceManager, **kwargs: object) -> None:
        forwards.append((runner.is_warmup_only, runner.skip_capture_warmup))

    with (
        patch.object(graphs, "_flashinfer_mxfp8_autotune_methods", return_value=methods),
        patch.object(linear, "flashinfer_mxfp8_autotune", contextlib.nullcontext),
        patch.object(graphs, "_get_graphs_to_capture", return_value=[(2, 0), (1, 0)]),
        patch.object(
            graphs._dummy_requests,
            "create_cuda_graph_warmup_request",
            side_effect=lambda *args, **kwargs: ScheduledRequests(),
        ),
        patch.object(
            graphs._dummy_requests,
            "release_batch_context",
            side_effect=lambda request, resources: contextlib.nullcontext(request),
        ),
        patch.object(graphs, "forward_discarded_warmup", side_effect=forward),
        patch.object(graphs, "_forward_warmup", side_effect=forward),
        patch.object(graphs, "_capture_prefill_cuda_graphs"),
        patch.object(graphs, "_warm_inforward_split"),
        patch.object(torch.cuda, "synchronize"),
    ):
        graphs.warmup_and_capture(ResourceManager({}), warm_up_before_capture=False)
    return forwards, [value for (value,), _ in peer_dist.allgather.call_args_list]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "rank_tunes_mxfp8,expected_skip",
    [([True, True], True), ([True, False], False), ([False, True], False)],
    ids=["both_tune", "only_rank_0_tunes", "only_rank_1_tunes"],
)
def test_skip_capture_warmup_requires_the_same_mxfp8_tuning_on_every_rank(
    rank_tunes_mxfp8: list[bool], expected_skip: bool
) -> None:
    """Both ranks ask to skip the capture pass's eager forwards, but only a rank that tunes
    FlashInfer MXFP8 decode GEMMs agrees on their tactics after each warmup shape, and a rank
    without the optional FlashInfer op tunes none. A pair that differs in it keeps the eager
    forwards on both ranks and neither agrees per shape, so both make the same collective calls
    through both passes."""
    votes = [[1, int(tunes)] for tunes in rank_tunes_mxfp8]
    runs = [_rank_of_two_passes(tunes, votes) for tunes in rank_tunes_mxfp8]
    for rank, (forwards, _) in enumerate(runs):
        assert forwards == [(True, False)] * 2 + [(False, expected_skip)] * 2, f"rank {rank}"
    # Each rank's vote; per warmup shape, every rank's batch and, where the skip may happen, the
    # agreement on the shape's tuned tactics; then only after an agreed request, the vote on
    # the tactics; and per capture shape, every rank's batch.
    warmup_shape = [1, 1] if expected_skip else [1]
    rest = warmup_shape * 2 + ([[1, 0]] if expected_skip else []) + [1] * 2
    assert [sent for _, sent in runs] == [[vote] + rest for vote in votes]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "enable_autotuner,lora_graphs,warm_up_before_capture,expected_skip",
    [
        (True, False, False, True),
        (True, False, True, False),
        (True, True, False, False),
        (False, True, False, True),
    ],
    ids=["skip_requested", "warm_up_before_capture", "lora_autotune", "lora_without_autotuner"],
)
def test_skip_capture_warmup_on_a_single_rank(
    enable_autotuner: bool, lora_graphs: bool, warm_up_before_capture: bool, expected_skip: bool
) -> None:
    """A single rank skips the capture pass's eager forwards unless asked to run them or its
    warmup-only pass ran in the AutoTuner's tuning mode (LoRA CUDA graphs with the autotuner)."""
    graphs = decoder_graphs(
        decoder_config(enable_autotuner=enable_autotuner),
        cuda_graph_runner=_capture_pass_runner(),
        lora=SimpleNamespace(cuda_graph_manager=object() if lora_graphs else None),
    )
    observed = _capture_pass_skips(graphs, warm_up_before_capture=warm_up_before_capture)
    assert observed == [expected_skip]


@pytest.mark.cpu_only
@pytest.mark.parametrize("value,expected", [(None, False), ("0", False), ("1", True)])
def test_skip_capture_warmup_is_opt_in(
    monkeypatch: pytest.MonkeyPatch, value: str | None, expected: bool
) -> None:
    """Only TLLM_CUDA_GRAPH_SKIP_CAPTURE_PASS_EAGER_FWD=1 asks the capture passes to skip their
    eager forwards; by default both executors run them."""
    monkeypatch.delenv("TLLM_CUDA_GRAPH_SKIP_WARMUP_PASS", raising=False)
    if value is None:
        monkeypatch.delenv("TLLM_CUDA_GRAPH_SKIP_CAPTURE_PASS_EAGER_FWD", raising=False)
    else:
        monkeypatch.setenv("TLLM_CUDA_GRAPH_SKIP_CAPTURE_PASS_EAGER_FWD", value)
    assert decoder_graphs(decoder_config()).skip_capture_warmup_requested is expected


@pytest.mark.cpu_only
def test_skip_capture_warmup_rejects_the_single_pass_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TLLM_CUDA_GRAPH_SKIP_CAPTURE_PASS_EAGER_FWD=1 and TLLM_CUDA_GRAPH_SKIP_WARMUP_PASS=1 are
    alternatives: building the CUDA graph component with both raises, either alone does not."""
    monkeypatch.setenv("TLLM_CUDA_GRAPH_SKIP_WARMUP_PASS", "1")
    monkeypatch.delenv("TLLM_CUDA_GRAPH_SKIP_CAPTURE_PASS_EAGER_FWD", raising=False)
    assert decoder_graphs(decoder_config()).skip_capture_warmup_requested is False
    monkeypatch.setenv("TLLM_CUDA_GRAPH_SKIP_CAPTURE_PASS_EAGER_FWD", "1")
    with pytest.raises(ValueError, match="cannot be set together"):
        decoder_graphs(decoder_config())


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "skip_requested", [False, True], ids=["default", "skip_capture_pass_eager_fwd"]
)
def test_a_load_balancer_calibrates_between_the_passes_when_the_capture_skips_its_eager_forwards(
    skip_requested: bool,
) -> None:
    """A load balancer's before_capture (adaptive EPLB's time model calibration) runs once, after
    the warmup-only pass launched every shape and before the capture pass, also when the capture
    pass skips its eager forwards (TLLM_CUDA_GRAPH_SKIP_CAPTURE_PASS_EAGER_FWD=1): the switch only
    drops those forwards, and the ranks settle the skip after the calibration."""
    runner = _capture_pass_runner()
    graphs = decoder_graphs(decoder_config(), cuda_graph_runner=runner)
    events: list[tuple[str, bool, bool]] = []
    graphs._moe_load_balancer = SimpleNamespace(
        calibrates_before_capture=True,
        before_capture=lambda: events.append(
            ("calibrate", runner.is_warmup_only, runner.skip_capture_warmup)
        ),
    )

    def record_pass(_rm: object) -> None:
        events.append(("pass", runner.is_warmup_only, runner.skip_capture_warmup))

    with (
        patch.object(graphs, "run_cuda_graph_warmup", side_effect=record_pass),
        patch.object(graphs, "_warm_inforward_split"),
    ):
        graphs.warmup_and_capture(ResourceManager({}), warm_up_before_capture=not skip_requested)
    assert events == [
        ("pass", True, False),
        ("calibrate", False, False),
        ("pass", False, skip_requested),
    ]
    assert runner.skip_capture_warmup is False


@pytest.mark.cpu_only
@pytest.mark.parametrize("cause", ["retune", "qsa_plan_drop"])
def test_skip_capture_warmup_keeps_the_eager_forwards_after_a_retune_or_a_plan_drop(
    monkeypatch: pytest.MonkeyPatch, cause: str
) -> None:
    """A rank whose tuned tactics the ranks' agreement changed after the warmup-only pass has
    not run them yet, and one whose QSA PrimTS core dropped prepared plans during that pass (a
    later shape needed a larger workspace) cannot prepare them inside a capture, so its capture
    pass runs the eager forwards."""
    from tensorrt_llm._torch.attention.backends.sparse.qsa import prims_ts_core

    core = prims_ts_core._PrimsTSSparseCore()
    monkeypatch.setattr(prims_ts_core, "_CORE", core)
    graphs = decoder_graphs(decoder_config(), cuda_graph_runner=_capture_pass_runner())
    runner = graphs.cuda_graph_runner
    observed: list[bool] = []

    def record_pass(_rm: object) -> None:
        if not runner.is_warmup_only:
            observed.append(runner.skip_capture_warmup)
        elif cause == "retune":
            graphs._retuned_tactics += 1
        else:
            core.plan_drops += 1

    with (
        patch.object(graphs, "run_cuda_graph_warmup", side_effect=record_pass),
        patch.object(graphs, "_warm_inforward_split"),
    ):
        graphs.warmup_and_capture(ResourceManager({}), warm_up_before_capture=False)
    assert observed == [False]


@pytest.mark.cpu_only
def test_skip_capture_warmup_needs_a_forward_group_allgather() -> None:
    """A distributed forward group that cannot allgather (DWDP) keeps the eager forwards."""
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup import WarmupAgreement

    mapping = MagicMock(dwdp_enabled=True)
    graphs = decoder_graphs(
        decoder_config(), mapping=mapping, cuda_graph_runner=_capture_pass_runner()
    )
    graphs._agreement = WarmupAgreement(MagicMock(world_size=2), mapping)
    assert _capture_pass_skips(graphs, warm_up_before_capture=False) == [False]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "warm_up_before_capture,lora_autotune,dwdp,expected",
    [
        (False, False, False, True),
        (True, False, False, False),
        (False, True, False, False),
        (False, False, True, False),
    ],
    ids=["skip_requested", "warm_up_before_capture", "lora_autotune", "dwdp"],
)
def test_warmup_only_pass_agrees_per_shape_only_for_a_capture_that_may_skip(
    warm_up_before_capture: bool, lora_autotune: bool, dwdp: bool, expected: bool
) -> None:
    """The warmup-only pass agrees on its tuned tactics after each shape only where the capture
    pass may run without its eager forwards, and the capture pass never does."""
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup import WarmupAgreement

    mapping = MagicMock(dwdp_enabled=True) if dwdp else Mapping()
    graphs = decoder_graphs(
        decoder_config(enable_autotuner=True),
        mapping=mapping,
        cuda_graph_runner=_capture_pass_runner(),
        lora=SimpleNamespace(cuda_graph_manager=object() if lora_autotune else None),
    )
    if dwdp:
        graphs._agreement = WarmupAgreement(MagicMock(world_size=2), mapping)
    observed: list[tuple[bool, bool]] = []

    def record_pass(_rm: object) -> None:
        observed.append((graphs.cuda_graph_runner.is_warmup_only, graphs._agree_tactics_per_shape))

    with (
        patch.object(graphs, "run_cuda_graph_warmup", side_effect=record_pass),
        patch.object(graphs, "_warm_inforward_split"),
    ):
        graphs.warmup_and_capture(
            ResourceManager({}), warm_up_before_capture=warm_up_before_capture
        )
    assert observed == [(True, expected), (False, False)]
    assert graphs._agree_tactics_per_shape is False


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "is_warmup_only,agree_per_shape,has_mxfp8,expected",
    [
        (True, True, True, True),
        (True, False, True, False),
        (True, True, False, False),
        (False, True, True, False),
    ],
    ids=["mxfp8_warmup", "eager_forwards_kept", "no_mxfp8_tuning", "capture_pass"],
)
def test_only_a_warmup_only_pass_tuning_mxfp8_agrees_per_shape(
    monkeypatch: pytest.MonkeyPatch,
    is_warmup_only: bool,
    agree_per_shape: bool,
    has_mxfp8: bool,
    expected: bool,
) -> None:
    """The generation graphs get the per-shape tactic agreement only in a warmup-only pass that
    tunes FlashInfer MXFP8 decode tactics and may be followed by a capture without eager
    forwards."""
    from tensorrt_llm._torch.modules import linear

    graphs = decoder_graphs(
        decoder_config(),
        cuda_graph_runner=Mock(
            enabled=True, is_warmup_only=is_warmup_only, short_long_seq_len_threshold=None
        ),
    )
    graphs._agree_tactics_per_shape = agree_per_shape
    methods = [SimpleNamespace(tune_mxfp8_backends=False)] if has_mxfp8 else []
    monkeypatch.setattr(graphs, "_flashinfer_mxfp8_autotune_methods", lambda: methods)
    monkeypatch.setattr(linear, "flashinfer_mxfp8_autotune", contextlib.nullcontext)
    monkeypatch.setattr(graphs, "_capture_prefill_cuda_graphs", lambda resource_manager: None)
    agreements: list[object] = []
    monkeypatch.setattr(
        graphs,
        "_capture_generation_cuda_graphs",
        lambda resource_manager, *, agree_tuned_tactics: agreements.append(agree_tuned_tactics),
    )

    graphs.run_cuda_graph_warmup(ResourceManager({}))

    assert len(agreements) == 1
    if expected:
        assert agreements[0].func == graphs._agree_tuned_tactics
        assert agreements[0].args == (methods,)
    else:
        assert agreements[0] is None


@pytest.mark.cpu_only
def test_skip_capture_warmup_ends_before_the_prefill_phase(monkeypatch: pytest.MonkeyPatch) -> None:
    """A capture pass skips the eager forwards only for the graphs the warmup-only pass ran: the
    prefill phase, which only a capture pass runs, keeps them for any graph its forwards capture."""
    graphs = decoder_graphs(
        decoder_config(),
        cuda_graph_runner=Mock(
            enabled=True, is_warmup_only=False, short_long_seq_len_threshold=None
        ),
    )
    graphs.cuda_graph_runner.skip_capture_warmup = True
    monkeypatch.setattr(graphs, "_flashinfer_mxfp8_autotune_methods", lambda: [])
    skips: list[tuple[str, bool]] = []
    monkeypatch.setattr(
        graphs,
        "_capture_generation_cuda_graphs",
        lambda resource_manager, *, agree_tuned_tactics: skips.append(
            ("generation", graphs.cuda_graph_runner.skip_capture_warmup)
        ),
    )
    monkeypatch.setattr(
        graphs,
        "_capture_prefill_cuda_graphs",
        lambda resource_manager: skips.append(
            ("prefill", graphs.cuda_graph_runner.skip_capture_warmup)
        ),
    )

    graphs.run_cuda_graph_warmup(ResourceManager({}))

    assert skips == [("generation", True), ("prefill", False)]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "own_changes,peer_answers,shape_2_runs",
    [
        ([0, 2, 0, 0], None, 2),
        # The peer answers each shape's batch line-up, then each agreement on its tactics.
        ([0, 0, 0, 0], [1, 1, 1, 0, 1, 1, 1], 2),
        ([0, 2, 1, 0, 0], None, 3),
    ],
    ids=["this_rank_changed", "a_peer_changed", "the_rerun_changed_more"],
)
def test_warmup_only_pass_runs_a_shape_again_while_the_agreement_changes_its_tactics(
    own_changes: list[int], peer_answers: list[int] | None, shape_2_runs: int
) -> None:
    """After each shape's warmup forward the forward group agrees on the tactics tuned so far;
    while that changes any rank's, every rank runs the shape again, on the agreed tactics,
    before the next shape. The capture then records only tactics the pass has run."""
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup import WarmupAgreement

    runner = decoder_graphs(
        decoder_config(),
        cuda_graph_runner=Mock(
            enabled=True, is_warmup_only=True, short_long_seq_len_threshold=None
        ),
    )
    answers = iter(peer_answers or ())
    if peer_answers is not None:
        mapping = Mapping(world_size=2, tp_size=2)
        peer_dist = MagicMock(world_size=2)
        peer_dist.allgather.side_effect = lambda value: [value, next(answers)]
        runner._agreement = WarmupAgreement(peer_dist, mapping)
    events: list[object] = []
    batches: dict[int, ScheduledRequests] = {}
    changes = iter(own_changes)

    def create_request(
        resources: ResourceManager, batch_size: int, draft_len: int, *args: object, **kwargs: object
    ) -> ScheduledRequests:
        return batches.setdefault(batch_size, ScheduledRequests())

    def forward(batch: ScheduledRequests, resources: ResourceManager, **kwargs: object) -> None:
        events.append(next(size for size, known in batches.items() if known is batch))

    def agree() -> int:
        events.append("agree")
        return next(changes)

    with (
        patch.object(runner, "_get_graphs_to_capture", return_value=[(4, 0), (2, 0), (1, 0)]),
        patch.object(
            runner._dummy_requests, "create_cuda_graph_warmup_request", side_effect=create_request
        ),
        patch.object(
            runner._dummy_requests,
            "release_batch_context",
            side_effect=lambda request, resources: contextlib.nullcontext(request),
        ),
        patch.object(runner, "forward_discarded_warmup", side_effect=forward),
        patch.object(torch.cuda, "synchronize"),
    ):
        runner._capture_generation_cuda_graphs(Mock(), agree_tuned_tactics=agree)

    assert events == [4, "agree"] + [2, "agree"] * shape_2_runs + [1, "agree"]
    assert next(changes, None) is None
    assert next(answers, None) is None
