# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import contextlib
import gc
import unittest
import weakref
from collections import OrderedDict
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock, call, patch

import pytest
import torch
from _torch.pyexecutor.engine.runners.decoder.utils import cpu_decoder_runner, decoder_config
from _torch.pyexecutor.engine_test_utils import _make_request_stub

import tensorrt_llm._torch.pyexecutor.engine.model_call as model_call_module
import tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner as decoder_runner_module
from tensorrt_llm._torch.models.checkpoints.hf.weight_mapper import HfWeightMapper
from tensorrt_llm._torch.models.modeling_utils import DecoderModelForCausalLM
from tensorrt_llm._torch.pyexecutor import device_copy, numa_pinned, step_inputs
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import KeyType
from tensorrt_llm._torch.pyexecutor.engine.model_call import ModelCaller
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import DecoderRunner
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner import PrefillCompiledModel
from tensorrt_llm._torch.pyexecutor.engine.runners.interface import PreparedInputs, ScheduledInputs
from tensorrt_llm._torch.pyexecutor.model_loader import ModelLoader
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.utils import (
    get_model_extra_attrs,
    is_torch_compiling,
    model_extra_attrs,
    set_per_request_prefill_cuda_graph_flag,
    torch_compiling,
)
from tensorrt_llm.mapping import Mapping

if TYPE_CHECKING:
    from typing import Any

    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManager

_TWO_MODEL_SPEC_MODE = SimpleNamespace(use_one_engine=lambda: False)


def _make_decoder_runner(
    graph_key: KeyType | None,
    runner_enabled: bool = True,
    private_decoder: bool = False,
    runtime_hooks: RuntimeHooks | None = None,
    mapping: Mapping | None = None,
    **config_changes: Any,
) -> tuple[DecoderRunner, Mock, Mock, Mock, dict[str, object]]:
    config = decoder_config(
        **{
            "disable_overlap_scheduler": True,
            "is_spec_decode": False,
            **config_changes,
        }
    )
    if config.compile_only_piecewise_graphs:
        model = DecoderModelForCausalLM.__new__(DecoderModelForCausalLM)
        torch.nn.Module.__init__(model)
        model.model = PrefillCompiledModel(torch.nn.Identity(), torch.nn.Identity())
        model.extra_attrs = {}
        model.model_config = SimpleNamespace(pretrained_config=SimpleNamespace(rope_scaling=None))
    else:
        model = torch.nn.Module()
        model.extra_attrs = {}
        model.model_config = SimpleNamespace(pretrained_config=SimpleNamespace(rope_scaling=None))
    if runtime_hooks is not None:
        model.runtime_hooks = runtime_hooks
    outputs = {"logits": object()}
    backend = Mock()
    backend.enabled = runner_enabled
    backend.pad_batch.side_effect = lambda batch, *_args: nullcontext(batch)
    graph_metadata = Mock()
    backend.maybe_get_cuda_graph.return_value = (
        (graph_metadata, None, graph_key) if graph_key is not None else (None, None, None)
    )
    backend.get_graph_pool.return_value = None
    backend.needs_capture.return_value = False
    backend.is_warmup_only = False
    backend.replay.return_value = outputs
    decoder, input_ids = cpu_decoder_runner(
        config,
        model=model,
        backend=backend,
        get_runtime_tokens_per_gen_step=Mock(return_value=1),
        mapping=mapping,
    )
    metadata = Mock()
    decoder._metadata.attn_metadata = metadata
    decoder._metadata.setup_attention = Mock(return_value=metadata)
    spec_mode = Mock()
    spec_mode.attention_need_spec_dec_mode.return_value = False
    spec_mode.is_parallel_draft.return_value = False
    spec_metadata = Mock(
        spec_dec_mode=spec_mode, is_spec_dec_tree=False, is_spec_dec_dynamic_tree=False
    )
    decoder._metadata.spec_metadata = spec_metadata
    decoder._metadata.setup_speculative = Mock(return_value=spec_metadata)
    decoder._inputs.prepare_inputs = Mock(
        return_value=PreparedInputs(
            {
                "prepared": True,
                "input_ids": input_ids,
            }
        )
    )
    decoder._inputs.record_promoted_iter_states = Mock()
    decoder._inputs.record_input_copy = Mock()
    decoder._forward_step = Mock(return_value=outputs)
    decoder._execute_logit_post_processors = Mock()
    resources = Mock()
    peft_cache_manager = Mock(data_type=torch.bfloat16)

    def get_resource_manager(resource_type: ResourceManagerType) -> object:
        if resource_type == ResourceManagerType.PEFT_CACHE_MANAGER:
            return peft_cache_manager
        if resource_type == ResourceManagerType.KV_CACHE_MANAGER:
            return SimpleNamespace(has_private_swa_suffix=Mock(return_value=private_decoder))
        return object()

    resources.get_resource_manager.side_effect = get_resource_manager
    return decoder, backend, resources, metadata, outputs


@pytest.mark.cpu_only
@pytest.mark.parametrize("mode", ["disabled", "stock", "factory"])
def test_step_pack_is_issued_at_the_declared_point(mode: str) -> None:
    custom = mode == "factory"
    pack = Mock(
        parallel_scatter=False,
        in_graph=False,
        early_copy=False,
        epoch=None,
        prologue_op=None,
    )
    factory = Mock(return_value=pack)
    hooks = RuntimeHooks(
        pack_step_inputs=mode != "disabled",
        step_input_pack_factory=factory if custom else None,
        numa_local_pinned_buffers=custom,
    )
    with (
        patch.object(torch.cuda, "current_device", return_value=0) as current_device,
        patch.object(decoder_runner_module, "StepInputPack", return_value=pack) as stock,
    ):
        engine, graph, resources, _, outputs = _make_decoder_runner(
            KeyType(batch_size=1, draft_len=0), runtime_hooks=hooks
        )
    assert current_device.call_count == int(mode != "disabled")
    assert factory.call_count == int(custom)
    if custom:
        factory.assert_called_once_with(torch.device("cuda", 0))
    assert stock.call_count == int(mode == "stock")
    assert engine._step_pack is (None if mode == "disabled" else pack)

    prepared = engine._inputs.prepare_inputs.return_value

    def prepare(*args: object, **kwargs: object) -> PreparedInputs:
        assert pack.begin.call_count == int(mode != "disabled")
        pack.flush.assert_not_called()
        return prepared

    def record_input_copy() -> None:
        engine._inputs.prepare_inputs.assert_called_once()
        pack.flush.assert_not_called()

    def replay(*args: object, **kwargs: object) -> dict[str, object]:
        engine._inputs.record_input_copy.assert_called_once()
        pack.flush.assert_not_called()
        return outputs

    engine._inputs.prepare_inputs.side_effect = prepare
    engine._inputs.record_input_copy.side_effect = record_input_copy
    graph.replay.side_effect = replay
    batch = ScheduledRequests()
    batch.generation_requests = [_make_request_stub(1)]
    with patch.object(torch.cuda, "Event", return_value=Mock()):
        engine.forward(ScheduledInputs(batch=batch), resource_manager=resources)
    graph.replay.assert_called_once()


@pytest.mark.cpu_only
@pytest.mark.parametrize("use_plan", [False, True], ids=["step-pack", "copy-plan"])
@pytest.mark.parametrize("enabled", [False, True])
def test_numa_hook_only_affects_host_buffers_in_copy_packs(use_plan: bool, enabled: bool) -> None:
    module = device_copy if use_plan else step_inputs
    pack = device_copy._Pack if use_plan else step_inputs.StepInputPack
    hooks = RuntimeHooks(
        pack_step_inputs=not use_plan,
        pack_parallel_scatter=not use_plan,
        pack_in_graph=not use_plan,
        numa_local_pinned_buffers=enabled,
    )
    plan = device_copy.CopyPlan()
    if use_plan:
        plan = device_copy.CopyPlan(
            merge=frozenset({device_copy.CopySite.INPUT_POSITION_IDS}),
            parallel_scatter=True,
            final_flush=device_copy.InGraph(),
        )
    device = torch.device("cuda", 2)
    with (
        patch.object(decoder_runner_module, "copy_plan_of", return_value=plan),
        patch.object(torch.cuda, "current_device", return_value=device.index),
        patch.object(module, "torch", uint8=torch.uint8) as native,
        patch.object(module, "prefer_pinned", return_value=True),
        patch.object(pack, "_warm_up"),
        patch.object(pack, "_warm_up_graph_kernel"),
        patch.object(numa_pinned, "numa_pinned_empty") as empty,
        patch.object(numa_pinned, "numa_pinned_zeros") as zeros,
    ):
        _make_decoder_runner(None, runtime_hooks=hooks)

    options = dict(dtype=torch.uint8, pin_memory=True)
    device_buffer = call(pack.CAPACITY, dtype=torch.uint8, device=device)
    if enabled:
        slot = call(pack.CAPACITY, **options, device=device, enabled=True)
        assert empty.call_args_list == [slot] * pack.RING
        zeros.assert_called_once_with(pack.GRAPH_WINDOW, **options, device=device, enabled=True)
        assert native.empty.call_args_list == [device_buffer]
        native.zeros.assert_not_called()
    else:
        empty.assert_not_called()
        zeros.assert_not_called()
        slot = call(pack.CAPACITY, **options)
        assert native.empty.call_args_list == [slot] * pack.RING + [device_buffer]
        native.zeros.assert_called_once_with(pack.GRAPH_WINDOW, **options)


@pytest.mark.cpu_only
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize(
    "ordinary_capture,eligible",
    [(False, True), (False, False), (True, True), (True, False)],
)
def test_decoder_forward_routes_compile_bypass(
    enabled: bool, ordinary_capture: bool, eligible: bool
) -> None:
    """Exercise both the regular forward and ordinary-graph capture callbacks."""
    key = KeyType(batch_size=1, draft_len=0) if ordinary_capture else None
    engine, graph_runner, resources, _, outputs = _make_decoder_runner(
        key, compile_only_piecewise_graphs=enabled
    )
    eager = torch.nn.Identity()
    compiled = torch.nn.Identity()
    eager.forward = Mock(return_value=outputs)
    compiled.forward = Mock(return_value=outputs)
    wrapper = PrefillCompiledModel(eager, compiled)
    engine._model.model = wrapper
    engine._forward_step.side_effect = lambda *args, **kwargs: wrapper()
    graph_runner.needs_capture.return_value = ordinary_capture
    graph_runner.is_warmup_only = ordinary_capture
    graph_runner.capture.side_effect = lambda key, forward, inputs, **kwargs: forward(inputs)
    batch = ScheduledRequests()
    batch.generation_requests = [_make_request_stub(1)]

    with (
        patch(
            "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs.torch.cuda.Event",
            return_value=Mock(),
        ),
        patch(
            "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner.get_per_request_prefill_cuda_graph_flag",
            return_value=eligible,
        ),
    ):
        result = engine.forward(ScheduledInputs(batch=batch), resource_manager=resources)

    assert result["logits"] is outputs["logits"]
    expected_compiled = eligible and not (enabled and ordinary_capture)
    selected = compiled.forward if expected_compiled else eager.forward
    other = eager.forward if expected_compiled else compiled.forward
    selected.assert_called_once_with()
    other.assert_not_called()
    assert not wrapper._bypass_active


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("has_workspace", "has_processor"),
    [
        pytest.param(True, True, id="post-processor"),
        pytest.param(True, False, id="bounded-projection"),
        pytest.param(False, False, id="no-workspace"),
    ],
)
def test_encoder_replay_with_context_logits(has_workspace: bool, has_processor: bool) -> None:
    from tensorrt_llm._torch.modules.context_logits import (
        ContextLogitsWorkspace,
        project_context_logits,
    )
    from tensorrt_llm._torch.pyexecutor.ced_replay import EncoderReplay
    from tensorrt_llm._torch.pyexecutor.context_logits_plan import FULL_CONTEXT_LOGITS_KEY
    from tensorrt_llm._torch.pyexecutor.llm_request import PyResult

    engine, _, resources, _, _ = _make_decoder_runner(None)
    replay = _make_request_stub(1)
    scoring = _make_request_stub(2, prompt_len=2)
    decode = _make_request_stub(3)
    replay.py_ced_replay = EncoderReplay(replay.py_request_id, 0, 3, 1)
    scoring.context_current_position = 0
    scoring.context_chunk_size = scoring.context_remaining_length = 2
    scoring.py_return_context_logits = scoring.py_context_logits_explicit = True
    scoring.prepopulated_prompt_len = 0
    scoring.py_prompt_logprobs = None
    scoring.py_result = PyResult(
        prompt_len=2, max_new_tokens=1, return_context_logits=True, use_device_memory=False
    )
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = [scoring, replay]
    batch.generation_requests = [decode]
    # Physical rows after packing: two replay rows, one new prompt row,
    # the two rows to score, and one decode row.
    hidden = torch.eye(6)
    head = SimpleNamespace(
        weight=torch.eye(6), output_dtype=None, num_embeddings=6, tp_size=1, mapping=None
    )
    head.context_logits_workspace = ContextLogitsWorkspace(head) if has_workspace else None
    engine._context_logits_heads = (head,)
    processor_rows: list[torch.Tensor] = []

    def process_logits(request_id, logits, token_ids, stream_ptr, client_id):
        assert request_id == scoring.py_request_id
        processor_rows.append(logits.clone())
        logits.zero_()

    if has_processor:
        scoring.is_last_context_chunk = True
        scoring.get_tokens = lambda beam: [1, 2]
        scoring.py_logits_post_processors = [process_logits]
        decode.get_beam_width_by_iter = lambda **kwargs: 1
        engine._execute_logit_post_processors.side_effect = partial(
            DecoderRunner._execute_logit_post_processors, engine
        )

    def forward(*args, **kwargs) -> dict[str, torch.Tensor]:
        replay.py_ced_replay.consumed = True
        projected = project_context_logits(hidden, head)
        assert (projected is not None) == (has_workspace and not has_processor)
        return {"logits": hidden if projected is None else projected}

    # Input preparation can reorder the requests after the plan was created.
    def prepare(*args, **kwargs) -> PreparedInputs:
        batch.context_requests_last_chunk = [replay, scoring]
        return PreparedInputs({"input_ids": torch.arange(len(hidden))})

    engine._inputs.prepare_inputs.side_effect = prepare
    engine._forward_step.side_effect = forward
    with patch("tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs.torch.cuda.Event"):
        outputs = engine.forward(
            ScheduledInputs(batch=batch, gather_context_logits=True), resource_manager=resources
        )

    expected = hidden[[2, 4, 5]]
    if has_processor:
        assert len(processor_rows) == 1
        torch.testing.assert_close(processor_rows[0], hidden[4].view(1, 1, -1))
        expected[1].zero_()
    torch.testing.assert_close(outputs["logits"], expected)
    assert outputs["context_logits_handled"]
    # The plan stored this step's context logits; nothing is left for
    # HandleLogits to store again.
    assert FULL_CONTEXT_LOGITS_KEY not in outputs
    stored = scoring.py_result.context_logits
    assert stored is not None
    torch.testing.assert_close(stored, hidden[3:5])
    (diff_logits,) = scoring.py_result.get_diff().context_logits_list
    assert diff_logits.data_ptr() == stored.data_ptr()


@pytest.mark.cpu_only
def test_full_context_logits_mixed_with_decode() -> None:
    """Only B requests prompt scores. A and B both occupy their full token spans."""
    engine, _, resources, _, forward_outputs = _make_decoder_runner(None)
    engine._model.returns_full_context_logits = True
    a, b, c = _make_request_stub(1, 3), _make_request_stub(2, 2), _make_request_stub(3)
    for request in (a, b):
        request.context_current_position = 0
        request.context_remaining_length = request.context_chunk_size = request.py_prompt_len
        request.py_result = Mock()
    b.py_return_context_logits = b.py_context_logits_explicit = True
    b.prepopulated_prompt_len = 0
    b.py_prompt_logprobs = None
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = [a, b]
    batch.generation_requests = [c]

    raw = torch.tensor(
        [[8, 0, 0], [0, 7, 1], [1, 6, 0], [9, 1, 0], [0, 8, 2], [1, 0, 10]], dtype=torch.float32
    )
    forward_outputs["logits"] = raw
    with patch("tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs.torch.cuda.Event"):
        outputs = engine.forward(
            ScheduledInputs(batch=batch, gather_context_logits=True), resource_manager=resources
        )

    a.py_result.append_context_logits.assert_not_called()
    b.py_result.append_context_logits.assert_called_once()
    torch.testing.assert_close(b.py_result.append_context_logits.call_args.args[0], raw[3:5])
    assert outputs["context_logits_handled"]
    torch.testing.assert_close(outputs["logits"], raw[[2, 4, 5]])
    assert outputs["logits"][-1].argmax().item() == 2


@pytest.mark.cpu_only
class DecoderGraphForwardTestCase(unittest.TestCase):
    def test_ced_final_context_cannot_promote_to_decode_graph(self) -> None:
        key = KeyType(batch_size=1, draft_len=0)
        engine, runner, resource_manager, metadata, outputs = _make_decoder_runner(
            key, private_decoder=True
        )
        engine._model.model = SimpleNamespace(ced_kv_precompute=True, decoder_replay_split=20)
        batch = ScheduledRequests()
        batch.context_requests_last_chunk = [_make_request_stub(1)]
        with (
            patch("tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs.torch.cuda.Event"),
            patch(
                "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.graphs._make_single_token_context_graph_batch"
            ) as promote,
        ):
            actual_outputs = engine.forward(
                ScheduledInputs(batch=batch), resource_manager=resource_manager
            )
            self.assertEqual(actual_outputs, {**outputs, "runtime_draft_len": 0})
            self.assertIs(actual_outputs["logits"], outputs["logits"])
        promote.assert_not_called()
        runner.replay.assert_not_called()
        engine._forward_step.assert_called_once()
        self.assertIs(engine._inputs.prepare_inputs.call_args.args[2], metadata)

    def test_zero_runtime_draft_speculation_commits_graph_candidate(self) -> None:
        key = KeyType(batch_size=2, draft_len=0)
        engine, runner, resource_manager, semantic_attn_metadata, outputs = _make_decoder_runner(
            key,
            spec_config=SimpleNamespace(
                draft_len_schedule=None,
                spec_dec_mode=_TWO_MODEL_SPEC_MODE,
                is_linear_tree=True,
                get_runtime_tokens_per_gen_step=Mock(return_value=1),
            ),
        )
        graph_attn_metadata = runner.maybe_get_cuda_graph.return_value[0]
        graph_rows = torch.tensor([1, 0], dtype=torch.int32)
        graph_attn_metadata.sparse_offload_state = SimpleNamespace(batch_rows=graph_rows)
        outputs["new_tokens_lens"] = torch.ones(2, dtype=torch.int32)
        runner.maybe_get_cuda_graph.return_value = (
            graph_attn_metadata,
            engine._metadata.spec_metadata,
            key,
        )
        context = _make_request_stub(1)
        generation = _make_request_stub(2)
        batch = ScheduledRequests()
        batch.context_requests_last_chunk = [context]
        batch.generation_requests = [generation]

        with patch(
            "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs.torch.cuda.Event",
            return_value=Mock(),
        ):
            actual_outputs = engine.forward(
                ScheduledInputs(batch=batch, enable_spec_decode=True),
                resource_manager=resource_manager,
            )

        self.assertIs(actual_outputs["sparse_batch_rows"], graph_rows)
        self.assertNotIn("sparse_batch_rows", outputs)
        self.assertEqual(
            actual_outputs, {**outputs, "sparse_batch_rows": graph_rows, "runtime_draft_len": 0}
        )
        self.assertIsNot(actual_outputs, outputs)
        graph_batch = runner.maybe_get_cuda_graph.call_args.args[0]
        self.assertEqual(graph_batch.generation_requests, [context, generation])
        self.assertTrue(runner.maybe_get_cuda_graph.call_args.kwargs["enable_spec_decode"])
        engine._metadata.spec_metadata.update_is_all_greedy_sample.assert_called_once_with(
            graph_batch.all_requests()
        )
        prepare_args = engine._inputs.prepare_inputs.call_args.args
        self.assertIs(prepare_args[0], graph_batch)
        self.assertIs(prepare_args[3], engine._metadata.spec_metadata)
        self.assertEqual(prepare_args[-1], frozenset({context.py_request_id}))
        semantic_attn_metadata.update_spec_dec_param.assert_called_once()
        self.assertEqual(
            semantic_attn_metadata.update_spec_dec_param.call_args.kwargs["num_contexts"], 1
        )
        prepared_inputs = engine._inputs.prepare_inputs.return_value.kwargs
        runner.replay.assert_called_once_with(
            key,
            prepared_inputs,
            position_id_offsets=None,
            static_inputs_staged=0,
            pre_replay_staged=False,
        )

    def test_zero_runtime_draft_speculation_graph_miss_is_semantic_eager(self) -> None:
        engine, runner, resource_manager, semantic_attn_metadata, outputs = _make_decoder_runner(
            None,
            spec_config=SimpleNamespace(
                draft_len_schedule=None,
                spec_dec_mode=_TWO_MODEL_SPEC_MODE,
                is_linear_tree=True,
                get_runtime_tokens_per_gen_step=Mock(return_value=1),
            ),
        )
        context = _make_request_stub(1)
        batch = ScheduledRequests()
        batch.context_requests_last_chunk = [context]

        with patch(
            "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs.torch.cuda.Event",
            return_value=Mock(),
        ):
            actual_outputs = engine.forward(
                ScheduledInputs(batch=batch, enable_spec_decode=True),
                resource_manager=resource_manager,
            )

        self.assertEqual(actual_outputs, {**outputs, "runtime_draft_len": 0})
        self.assertIsNot(actual_outputs, outputs)
        graph_batch = runner.maybe_get_cuda_graph.call_args.args[0]
        self.assertEqual(graph_batch.generation_requests, [context])
        prepare_args = engine._inputs.prepare_inputs.call_args.args
        self.assertIs(prepare_args[0], batch)
        self.assertIs(prepare_args[2], semantic_attn_metadata)
        self.assertIs(prepare_args[3], engine._metadata.spec_metadata)
        self.assertEqual(prepare_args[-1], frozenset())
        engine._forward_step.assert_called_once()
        runner.replay.assert_not_called()

    def test_zero_runtime_non_linear_tree_speculation_uses_semantic_eager_batch(self) -> None:
        engine, runner, resource_manager, semantic_attn_metadata, outputs = _make_decoder_runner(
            None,
            spec_config=SimpleNamespace(
                draft_len_schedule=None,
                spec_dec_mode=_TWO_MODEL_SPEC_MODE,
                is_linear_tree=False,
                tokens_per_gen_step=8,
                get_runtime_tokens_per_gen_step=Mock(return_value=1),
            ),
        )
        context = _make_request_stub(1)
        generation = _make_request_stub(2)
        batch = ScheduledRequests()
        batch.context_requests_last_chunk = [context]
        batch.generation_requests = [generation]

        with patch(
            "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs.torch.cuda.Event",
            return_value=Mock(),
        ):
            actual_outputs = engine.forward(
                ScheduledInputs(batch=batch, enable_spec_decode=True),
                resource_manager=resource_manager,
            )

        self.assertEqual(actual_outputs, {**outputs, "runtime_draft_len": 0})
        self.assertIsNot(actual_outputs, outputs)
        lookup = runner.maybe_get_cuda_graph.call_args
        self.assertIs(lookup.args[0], batch)
        self.assertEqual(lookup.kwargs["promoted_context_request_ids"], frozenset())
        prepare_args = engine._inputs.prepare_inputs.call_args.args
        self.assertIs(prepare_args[0], batch)
        self.assertIs(prepare_args[2], semantic_attn_metadata)
        self.assertIs(prepare_args[3], engine._metadata.spec_metadata)
        self.assertEqual(prepare_args[-1], frozenset())
        engine._forward_step.assert_called_once()
        runner.replay.assert_not_called()

    def test_multimodal_graph_miss_preserves_semantic_payload(self) -> None:
        engine, runner, resource_manager, _, _ = _make_decoder_runner(None)
        engine._model.config = SimpleNamespace(vocab_size=100)
        engine._model.mm_token_ids = torch.tensor([99], dtype=torch.int32)
        context = _make_request_stub(1, prompt_len=3)
        context.get_tokens = Mock(return_value=[99, 11, 22])
        multimodal_data = {
            "multimodal_embedding": object(),
            "mrope_config": {"mrope_position_deltas": object()},
        }
        context.py_multimodal_data = multimodal_data
        batch = ScheduledRequests()
        batch.context_requests_last_chunk = [context]

        with patch(
            "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs.torch.cuda.Event",
            return_value=Mock(),
        ):
            engine.forward(ScheduledInputs(batch=batch), resource_manager=resource_manager)

        graph_batch = runner.maybe_get_cuda_graph.call_args.args[0]
        self.assertIsNot(graph_batch, batch)
        self.assertEqual(graph_batch.generation_requests, [context])
        self.assertIs(engine._inputs.prepare_inputs.call_args.args[0], batch)
        self.assertIs(context.py_multimodal_data, multimodal_data)
        self.assertIn("multimodal_embedding", multimodal_data)

    def test_breakable_graph_falls_back_for_context_logits(self) -> None:
        for return_context_logits in (True, False):
            with self.subTest(return_context_logits=return_context_logits):
                engine, _, resource_manager, _, outputs = _make_decoder_runner(None)
                breakable_runner = Mock()
                breakable_runner.is_capturing = False
                breakable_runner.is_warming_up = False
                breakable_runner.has_graph.return_value = True
                breakable_runner.execute.return_value = outputs
                engine._graphs.breakable_cuda_graph_runner = breakable_runner
                prepared = engine._inputs.prepare_inputs.return_value

                def prepare_prefill_graph_batch(*args: object, **kwargs: object) -> PreparedInputs:
                    set_per_request_prefill_cuda_graph_flag(True)
                    return prepared

                engine._inputs.prepare_inputs.side_effect = prepare_prefill_graph_batch
                self.addCleanup(set_per_request_prefill_cuda_graph_flag, False)

                batch = ScheduledRequests()
                batch.context_requests_last_chunk = [_make_request_stub(1)]
                batch.context_requests_last_chunk[
                    0
                ].py_return_context_logits = return_context_logits

                with patch(
                    "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs.torch.cuda.Event",
                    return_value=Mock(),
                ):
                    actual_outputs = engine.forward(
                        ScheduledInputs(batch=batch, gather_context_logits=return_context_logits),
                        resource_manager=resource_manager,
                    )

                self.assertEqual(actual_outputs, {**outputs, "runtime_draft_len": 0})
                self.assertIsNot(actual_outputs, outputs)
                if return_context_logits:
                    breakable_runner.execute.assert_not_called()
                    engine._forward_step.assert_called_once()
                else:
                    breakable_runner.execute.assert_called_once()
                    engine._forward_step.assert_not_called()

    def test_context_logits_plan_runs_unpadded_batch(self) -> None:
        """A bounded context-logits plan never sees decode-graph padding rows.

        The plan derives its generation-row count from the hidden-state rows,
        so the forward must run the scheduled batch rather than the batch
        padded up to a captured graph size.
        """
        for has_plan in (True, False):
            with self.subTest(has_plan=has_plan):
                key = KeyType(batch_size=4, draft_len=0)
                engine, graph_runner, resource_manager, _, _ = _make_decoder_runner(key)
                context = _make_request_stub(1)
                # A multi-row chunk is not promoted to a decode row, so the plan
                # stays active.
                context.context_chunk_size = 4
                context.context_remaining_length = 4
                context.context_current_position = 0
                context.py_return_context_logits = True
                batch = ScheduledRequests()
                batch.context_requests_last_chunk = [context]
                batch.generation_requests = [_make_request_stub(2)]
                padded = ScheduledRequests()
                padded.context_requests_last_chunk = [context]
                padded.generation_requests = [
                    *batch.generation_requests,
                    _make_request_stub(3),
                    _make_request_stub(4),
                ]
                graph_runner.pad_batch.side_effect = lambda *_args: nullcontext(padded)
                plan = Mock(handled=False) if has_plan else None

                with (
                    patch.object(
                        decoder_runner_module.ContextLogitsPlan, "for_batch", return_value=plan
                    ),
                    patch(
                        "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs.torch.cuda.Event",
                        return_value=Mock(),
                    ),
                ):
                    engine.forward(
                        ScheduledInputs(batch=batch, gather_context_logits=True),
                        resource_manager=resource_manager,
                    )

                self.assertIs(graph_runner.maybe_get_cuda_graph.call_args.args[0], padded)
                executed = engine._inputs.prepare_inputs.call_args.args[0]
                if has_plan:
                    self.assertIs(executed, batch)
                    graph_runner.replay.assert_not_called()
                    engine._forward_step.assert_called_once()
                else:
                    self.assertIs(executed, padded)
                    graph_runner.replay.assert_called_once()

    def test_context_logits_plan_bypasses_piecewise_compile(self) -> None:
        """A bounded context-logits plan runs eagerly instead of a padded compiled prefill."""
        for has_plan in (True, False):
            with self.subTest(has_plan=has_plan):
                engine, _, resource_manager, _, outputs = _make_decoder_runner(
                    None, compile_only_piecewise_graphs=True
                )
                eager = torch.nn.Identity()
                compiled = torch.nn.Identity()
                eager.forward = Mock(return_value=outputs)
                compiled.forward = Mock(return_value=outputs)
                wrapper = PrefillCompiledModel(eager, compiled)
                engine._model.model = wrapper
                engine._forward_step.side_effect = lambda *args, **kwargs: wrapper()
                context = _make_request_stub(1)
                context.py_return_context_logits = True
                batch = ScheduledRequests()
                batch.context_requests_last_chunk = [context]
                plan = Mock(handled=False) if has_plan else None

                with (
                    patch.object(
                        decoder_runner_module.ContextLogitsPlan, "for_batch", return_value=plan
                    ),
                    patch(
                        "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs.torch.cuda.Event",
                        return_value=Mock(),
                    ),
                    patch(
                        "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner.get_per_request_prefill_cuda_graph_flag",
                        return_value=True,
                    ),
                ):
                    engine.forward(
                        ScheduledInputs(batch=batch, gather_context_logits=True),
                        resource_manager=resource_manager,
                    )

                selected = eager.forward if has_plan else compiled.forward
                other = compiled.forward if has_plan else eager.forward
                selected.assert_called_once_with()
                other.assert_not_called()
                self.assertFalse(wrapper._bypass_active)

    def test_generation_only_forward_does_not_call_new_selector(self) -> None:
        key = KeyType(batch_size=1, draft_len=0)
        engine, runner, resource_manager, _, _ = _make_decoder_runner(key)
        generation = _make_request_stub(2)
        batch = ScheduledRequests()
        batch.generation_requests = [generation]

        with patch(
            "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs.torch.cuda.Event",
            return_value=Mock(),
        ):
            engine.forward(ScheduledInputs(batch=batch), resource_manager=resource_manager)

        lookup = runner.maybe_get_cuda_graph.call_args
        self.assertIs(lookup.args[0], batch)
        self.assertEqual(lookup.kwargs["promoted_context_request_ids"], frozenset())
        self.assertFalse(lookup.kwargs["use_lora_graph"])
        self.assertIs(engine._inputs.prepare_inputs.call_args.args[0], batch)
        self.assertEqual(engine._inputs.prepare_inputs.call_args.args[-1], frozenset())

    def test_generation_lora_request_selects_lora_graph(self) -> None:
        key = KeyType(batch_size=1, draft_len=0, use_lora_graph=True)
        engine, runner, resource_manager, _, _ = _make_decoder_runner(
            key, cuda_graph_specialize_lora=True
        )
        engine._lora = engine._graphs._lora = SimpleNamespace(cuda_graph_manager=object())
        generation = _make_request_stub(2)
        generation.lora_task_id = 42
        batch = ScheduledRequests()
        batch.generation_requests = [generation]

        with patch(
            "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs.torch.cuda.Event",
            return_value=Mock(),
        ):
            engine.forward(ScheduledInputs(batch=batch), resource_manager=resource_manager)

        self.assertTrue(runner.maybe_get_cuda_graph.call_args.kwargs["use_lora_graph"])
        self.assertEqual(
            runner.maybe_get_cuda_graph.call_args.kwargs["peft_cache_data_type"], torch.bfloat16
        )
        self.assertTrue(engine._inputs.prepare_inputs.call_args.kwargs["use_lora_graph"])

    def test_global_incompatibilities_bypass_candidate_selection(self) -> None:
        cases = (
            "graphs_disabled",
            "speculative_nonzero_runtime_draft",
            "beam",
            "extra_inputs",
            "ple_recurrent_state",
            "nested_ple_recurrent_state",
            "declared_recurrent_state",
            "declared_recurrent_state_on_the_multimodal_llm",
            "context_parallel",
            "context_only_cache",
        )
        for case in cases:
            with self.subTest(case=case):
                engine, runner, resource_manager, _, _ = _make_decoder_runner(
                    None,
                    max_beam_width=2 if case == "beam" else 1,
                    spec_config=SimpleNamespace(
                        draft_len_schedule=None,
                        spec_dec_mode=_TWO_MODEL_SPEC_MODE,
                        is_linear_tree=True,
                        get_runtime_tokens_per_gen_step=Mock(return_value=1),
                    )
                    if case == "speculative_nonzero_runtime_draft"
                    else None,
                )
                spec_state = {}
                if case == "graphs_disabled":
                    runner.enabled = False
                elif case == "speculative_nonzero_runtime_draft":
                    spec_state = dict(enable_spec_decode=True, runtime_draft_len=1)
                elif case == "extra_inputs":
                    engine._graphs._context_promotion_supported = False
                elif case == "ple_recurrent_state":
                    engine._model.has_ple = True
                elif case == "nested_ple_recurrent_state":
                    engine._model.model = SimpleNamespace(
                        llm=SimpleNamespace(model=SimpleNamespace(has_ple=True))
                    )
                elif case == "declared_recurrent_state":
                    # The causal LM declares it; the decoder inside it does not.
                    engine._model.model = torch.nn.Identity()
                    engine._model.resets_recurrent_state_in_context = True
                elif case == "declared_recurrent_state_on_the_multimodal_llm":
                    engine._model.model = SimpleNamespace(
                        llm=SimpleNamespace(resets_recurrent_state_in_context=True)
                    )
                elif case == "context_parallel":
                    engine._mapping.cp_size = 2
                elif case == "context_only_cache":
                    resource_manager.get_resource_manager.side_effect = lambda _: SimpleNamespace(
                        context_swa_layer_limit=20
                    )

                batch = ScheduledRequests()
                batch.context_requests_last_chunk = [_make_request_stub(1)]
                with patch(
                    "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs.torch.cuda.Event",
                    return_value=Mock(),
                ):
                    engine.forward(
                        ScheduledInputs(batch=batch, **spec_state),
                        resource_manager=resource_manager,
                    )

                lookup = runner.maybe_get_cuda_graph.call_args
                self.assertIs(lookup.args[0], batch)
                self.assertEqual(lookup.kwargs["promoted_context_request_ids"], frozenset())
                self.assertIs(engine._inputs.prepare_inputs.call_args.args[0], batch)

    def test_forward_threads_call_state_and_returns_prepared_length(self) -> None:
        engine, runner, resource_manager, _, outputs = _make_decoder_runner(
            None,
            spec_config=SimpleNamespace(
                draft_len_schedule=None,
                spec_dec_mode=_TWO_MODEL_SPEC_MODE,
                is_linear_tree=False,
                tokens_per_gen_step=8,
                get_runtime_tokens_per_gen_step=Mock(return_value=1),
            ),
        )
        # A non-linear tree widens the length to its total draft tokens during
        # preparation, after graph selection.
        prepared = engine._inputs.prepare_inputs.return_value
        engine._inputs.prepare_inputs.return_value = replace(prepared, runtime_draft_len=7)
        batch = ScheduledRequests()
        batch.generation_requests = [_make_request_stub(2)]

        with patch(
            "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs.torch.cuda.Event",
            return_value=Mock(),
        ):
            actual_outputs = engine.forward(
                ScheduledInputs(batch=batch, enable_spec_decode=True, runtime_draft_len=2),
                resource_manager=resource_manager,
            )

        self.assertEqual(actual_outputs, {**outputs, "runtime_draft_len": 7})
        self.assertEqual(runner.pad_batch.call_args.args[2], 2)
        self.assertTrue(runner.maybe_get_cuda_graph.call_args.kwargs["enable_spec_decode"])
        prepare_kwargs = engine._inputs.prepare_inputs.call_args.kwargs
        self.assertEqual(
            (
                prepare_kwargs["enable_spec_decode"],
                prepare_kwargs["runtime_draft_len"],
                prepare_kwargs["is_dummy"],
            ),
            (True, 2, False),
        )
        step_kwargs = engine._forward_step.call_args.kwargs
        self.assertEqual(
            (
                step_kwargs["enable_spec_decode"],
                step_kwargs["runtime_draft_len"],
                step_kwargs["is_dummy"],
            ),
            (True, 7, False),
        )

    def test_logits_processor_runs_on_the_last_context_chunk_only(self) -> None:
        # After a pause the prompt also holds the tokens generated so far, so
        # get_tokens(0) is longer than the prompt on every chunk and only the
        # chunk bookkeeping tells the final chunk apart.
        engine, _, _, _, _ = _make_decoder_runner(None)
        for last_chunk in (False, True):
            with self.subTest(last_chunk=last_chunk):
                calls: list[int] = []

                def processor(
                    req_id: int,
                    logits: torch.Tensor,
                    token_ids: list[list[int]],
                    stream_ptr: int | None,
                    client_id: int | None,
                ) -> None:
                    calls.append(req_id)

                request = SimpleNamespace(
                    py_request_id=1,
                    context_chunk_size=1,
                    py_return_context_logits=False,
                    py_logits_post_processors=[processor],
                    is_last_context_chunk=last_chunk,
                    py_orig_prompt_len=2,
                    get_tokens=lambda beam: [1, 2, 3, 4],
                )
                batch = ScheduledRequests()
                if last_chunk:
                    batch.context_requests_last_chunk = [request]
                else:
                    batch.context_requests_chunking = [request]

                DecoderRunner._execute_logit_post_processors(
                    engine, batch, {"logits": torch.zeros(1, 4)}
                )

                self.assertEqual(calls, [1] if last_chunk else [])


@pytest.mark.cpu_only
class TestDecodeGraphMetadataPreparation(unittest.TestCase):
    @staticmethod
    def _metadata() -> CSA2TrtllmMetadata:
        from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata

        metadata = object.__new__(CSA2TrtllmMetadata)
        metadata.is_cuda_graph = True
        return metadata

    def test_scope_requires_selected_ordinary_decode_graph(self) -> None:
        key = KeyType(batch_size=1, draft_len=0)
        cases = (
            "ordinary",
            "ordinary_overlap",
            "graph_miss",
            "eager_metadata",
            "context",
            "promoted_context",
            "speculative",
            "beam",
            "encoder_decoder",
            "context_parallel",
            "draft_key",
        )
        for case in cases:
            with self.subTest(case=case):
                engine, _, _, _, _ = _make_decoder_runner(
                    key,
                    disable_overlap_scheduler=case != "ordinary_overlap",
                    max_beam_width=2 if case == "beam" else 1,
                )
                enable_spec_decode = False
                metadata = self._metadata()
                batch = ScheduledRequests()
                batch.generation_requests = [_make_request_stub(1)]
                selected = key
                promoted = frozenset()
                if case == "graph_miss":
                    selected = None
                elif case == "eager_metadata":
                    metadata.is_cuda_graph = False
                elif case == "context":
                    batch.context_requests_last_chunk = [_make_request_stub(2)]
                elif case == "promoted_context":
                    promoted = frozenset({1})
                elif case == "speculative":
                    enable_spec_decode = True
                    selected = key._replace(draft_len=1)
                elif case == "encoder_decoder":
                    engine._deferred_decode_outputs_supported = False
                elif case == "context_parallel":
                    engine._mapping.cp_size = 2
                elif case == "draft_key":
                    selected = key._replace(draft_len=1)
                with engine._cuda_graph_metadata_prepare_scope(
                    metadata, selected, batch, promoted, enable_spec_decode=enable_spec_decode
                ):
                    self.assertEqual(
                        metadata._csa2_defer_decode_outputs,
                        case in ("ordinary", "ordinary_overlap", "speculative"),
                    )
                self.assertFalse(metadata._csa2_defer_decode_outputs)

    def test_forward_scopes_proof_to_prepare_for_capture_replay_and_fallback(self) -> None:
        key = KeyType(batch_size=1, draft_len=0)
        for mode in ("warmup", "capture", "replay", "fallback", "prepare_error"):
            with self.subTest(mode=mode):
                selected = None if mode == "fallback" else key
                engine, runner, resource_manager, _, outputs = _make_decoder_runner(selected)
                metadata = self._metadata()
                engine.attn_metadata = metadata
                engine._metadata.setup_attention.return_value = metadata
                runner.maybe_get_cuda_graph.return_value = (metadata, None, selected)
                runner.needs_capture.return_value = mode in ("warmup", "capture")
                runner.is_warmup_only = mode == "warmup"
                runner.capture.return_value = outputs
                batch = ScheduledRequests()
                batch.generation_requests = [_make_request_stub(1)]
                prepared = engine._inputs.prepare_inputs.return_value

                def prepare(*args: object, **kwargs: object) -> PreparedInputs:
                    self.assertIs(metadata.trtllm_gen_jit_warmup, False)
                    self.assertEqual(metadata._csa2_defer_decode_outputs, mode != "fallback")
                    if mode == "prepare_error":
                        raise RuntimeError("prepare failed")
                    return prepared

                engine._inputs.prepare_inputs.side_effect = prepare
                with patch(
                    "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs.torch.cuda.Event",
                    return_value=Mock(),
                ):
                    if mode == "prepare_error":
                        with self.assertRaisesRegex(RuntimeError, "prepare failed"):
                            engine.forward(
                                ScheduledInputs(batch=batch), resource_manager=resource_manager
                            )
                    else:
                        actual_outputs = engine.forward(
                            ScheduledInputs(batch=batch), resource_manager=resource_manager
                        )
                        self.assertEqual(actual_outputs, {**outputs, "runtime_draft_len": 0})
                        self.assertIs(actual_outputs["logits"], outputs["logits"])
                self.assertFalse(metadata._csa2_defer_decode_outputs)
                engine._inputs.record_input_copy.assert_called_once()
                if mode in ("warmup", "capture"):
                    runner.capture.assert_called_once()
                if mode in ("capture", "replay"):
                    runner.replay.assert_called_once()
                if mode == "fallback":
                    engine._forward_step.assert_called_once()

    def test_jit_warmup_flag_marks_only_the_warmup_forward(self) -> None:
        engine, _, resource_manager, _, _ = _make_decoder_runner(None)
        runner = engine
        metadata = self._metadata()
        runner.attn_metadata = metadata
        runner._metadata.setup_attention.return_value = metadata
        prepared = runner._inputs.prepare_inputs.return_value
        observed = []

        def prepare(*args: object, **kwargs: object) -> PreparedInputs:
            self.assertIs(kwargs["trtllm_gen_jit_warmup"], metadata.trtllm_gen_jit_warmup)
            observed.append(metadata.trtllm_gen_jit_warmup)
            return prepared

        runner._inputs.prepare_inputs.side_effect = prepare
        batch = ScheduledRequests()
        batch.generation_requests = [_make_request_stub(1)]
        for jit_warmup in (True, False):
            runner._forward_warmup(
                batch,
                resource_manager,
                enable_spec_decode=False,
                runtime_draft_len=0,
                trtllm_gen_jit_warmup=jit_warmup,
            )
        self.assertEqual(observed, [True, False])
        self.assertFalse(runner._trtllm_gen_jit_warmup)


@pytest.mark.cpu_only
@pytest.mark.parametrize("local_contexts", [0, 1])
def test_prefill_compile_uses_all_rank_prefill_decision(
    monkeypatch: pytest.MonkeyPatch,
    local_contexts: int,
) -> None:
    """Route using the global prefill decision, regardless of local contexts."""
    eager = torch.nn.Linear(4, 4)
    compiled = torch.nn.Module()
    compiled.shared = eager
    expected = torch.ones((2, 4))
    eager.forward = Mock(return_value=expected)
    compiled.forward = Mock(return_value=expected)
    router = PrefillCompiledModel(eager, compiled)
    assert router.weight is eager.weight
    assert list(router.parameters()) == list(eager.parameters())
    # Local decode-only ranks participate when another attention-DP rank
    # prefills; an over-ceiling local context batch uses eager instead.
    metadata = SimpleNamespace(num_contexts=local_contexts)
    for eligible in (True, False):
        monkeypatch.setattr(
            decoder_runner_module, "get_per_request_prefill_cuda_graph_flag", lambda: eligible
        )
        assert router(expected, attn_metadata=metadata) is expected
        selected = compiled if eligible else eager
        selected.forward.assert_called_once_with(expected, attn_metadata=metadata)
    assert compiled.forward.call_count == eager.forward.call_count == 1


@pytest.mark.cpu_only
def test_prefill_compile_preserves_partial_weight_reload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reload selected weights by original names into both model entry points."""
    import tensorrt_llm._torch.models.modeling_utils as modeling_utils

    eager = torch.nn.Sequential(OrderedDict(layers=torch.nn.Sequential(torch.nn.Linear(4, 4))))
    compiled = torch.compile(eager, backend="eager")
    model = DecoderModelForCausalLM.__new__(DecoderModelForCausalLM)
    torch.nn.Module.__init__(model)
    model.model_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(tie_word_embeddings=False)
    )
    model.model = PrefillCompiledModel(eager, compiled)
    mapper = HfWeightMapper()
    mapper._model = model
    loader = ModelLoader.__new__(ModelLoader)
    loader.weight_mapper = mapper
    monkeypatch.setenv("TRT_LLM_DISABLE_LOAD_WEIGHTS_IN_PARALLEL", "True")
    monkeypatch.setattr(modeling_utils, "local_mpi_rank", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    weight = eager.layers[0].weight
    old_bias = eager.layers[0].bias.detach().clone()
    replacement = torch.full_like(weight, 3)
    for remove_duplicate in (False, True):
        names = dict(model.named_modules(remove_duplicate=remove_duplicate))
        assert names["model.layers.0"] is eager.layers[0]
        assert not any("eager_model" in name or "compiled_model" in name for name in names)
    assert list(model.model.children()) == [eager]
    assert list(model.model.state_dict()) == [
        "eager_model.layers.0.weight",
        "eager_model.layers.0.bias",
    ]
    apply_tensor = Mock(side_effect=lambda tensor: tensor)
    model.model._apply(apply_tensor)
    assert apply_tensor.call_count == 2
    loader.reload(model, {"model.layers.0.weight": replacement}, allow_partial_loading=True)

    assert eager.layers[0].weight is weight
    assert compiled.layers[0].weight is weight
    torch.testing.assert_close(weight, replacement)
    torch.testing.assert_close(eager.layers[0].bias, old_bias)
    inputs = torch.ones(2, 4)
    for eligible in (False, True):
        monkeypatch.setattr(
            decoder_runner_module, "get_per_request_prefill_cuda_graph_flag", lambda: eligible
        )
        torch.testing.assert_close(model.model(inputs), inputs @ replacement.t() + old_bias)


@pytest.mark.cpu_only
@pytest.mark.parametrize("prefill_only", [False, True])
@pytest.mark.parametrize("eligible", [False, True])
@pytest.mark.parametrize("bypass", [False, True])
@pytest.mark.parametrize("raises", [False, True])
def test_prefill_compile_scopes_whole_model_forward(
    monkeypatch: pytest.MonkeyPatch,
    prefill_only: bool,
    eligible: bool,
    bypass: bool,
    raises: bool,
) -> None:
    """Scope compile dispatch by phase independently of the model wrapper."""
    observed = []

    def forward(**kwargs: object) -> str:
        """Record compile state as a stand-in for a model-specific epilogue."""
        observed.append(is_torch_compiling())
        # This represents work after the transformer, such as Eagle3 drafting.
        if raises:
            raise RuntimeError("epilogue failure")
        observed.append(is_torch_compiling())
        return "done"

    eager_model = torch.nn.Identity()
    eager_model.model_config = SimpleNamespace(extra_attrs={})
    eager_model.forward = forward
    compiled_model = torch.nn.Identity()
    compiled_model.forward = forward
    prefill_compiled_model = PrefillCompiledModel(eager_model, compiled_model)
    model = prefill_compiled_model if prefill_only else eager_model
    engine = SimpleNamespace(
        _model_caller=ModelCaller(model, prefill_compile_only=prefill_only),
        _eager_workspace_reclaimer=None,
        _moe_workspace_reclaimer=None,
        _inputs=SimpleNamespace(moe_graph_padding=None),
    )
    monkeypatch.setattr(model_call_module, "get_model_extra_attrs", lambda: {})
    monkeypatch.setattr(
        model_call_module, "get_per_request_prefill_cuda_graph_flag", lambda: eligible
    )
    monkeypatch.setattr(model_call_module, "is_trace_enabled", lambda name: False)
    bypass_scope = (
        prefill_compiled_model.bypass() if prefill_only and bypass else contextlib.nullcontext()
    )
    with torch_compiling(True), bypass_scope:
        if raises:
            with pytest.raises(RuntimeError, match="epilogue failure"):
                DecoderRunner._model_forward(engine, is_dummy=False, attn_metadata=Mock())
        else:
            assert (
                DecoderRunner._model_forward(engine, is_dummy=False, attn_metadata=Mock()) == "done"
            )
        assert is_torch_compiling()
    expected = eligible if prefill_only else True
    assert observed == [expected] * (1 if raises else 2)


@pytest.mark.cpu_only
def test_model_forward_publishes_and_clears_moe_padding() -> None:
    padding = torch.tensor([False, True])
    observed = []
    metadata = Mock()

    def forward(*, attn_metadata: object) -> None:
        assert attn_metadata is metadata
        observed.append(model_call_module.get_model_extra_attrs()["moe_graph_padding"])

    model = SimpleNamespace(
        model_config=SimpleNamespace(extra_attrs={"moe_graph_padding": padding}),
        forward=forward,
    )
    caller = ModelCaller(model)
    inputs_holder = SimpleNamespace(moe_graph_padding=padding)
    engine = SimpleNamespace(
        _model_caller=caller,
        _eager_workspace_reclaimer=None,
        _moe_workspace_reclaimer=None,
        _inputs=inputs_holder,
    )
    with model_extra_attrs({}):
        DecoderRunner._model_forward(engine, is_dummy=False, attn_metadata=metadata)
        inputs_holder.moe_graph_padding = None
        DecoderRunner._model_forward(engine, is_dummy=False, attn_metadata=metadata)
        caller(attn_metadata=metadata)
    assert observed[0] is padding
    assert observed[1:] == [None, None]


@pytest.mark.cpu_only
@pytest.mark.parametrize("is_dummy", [False, True])
def test_decoder_runner_passes_call_state_without_engine_writes(is_dummy: bool) -> None:
    engine, _, resources, _, _ = _make_decoder_runner(None)
    # The dummy flag comes from the caller, not from the warmup scope.
    inputs = ScheduledInputs(
        batch=ScheduledRequests(), enable_spec_decode=True, runtime_draft_len=2
    )
    expected = {"logits": object(), "runtime_draft_len": 4}
    engine._forward_decoder = Mock(return_value=expected)

    outputs = engine.forward(inputs, resource_manager=resources, is_dummy=is_dummy)

    assert outputs is expected
    engine._forward_decoder.assert_called_once_with(inputs, resources, is_dummy=is_dummy)
    assert (inputs.enable_spec_decode, inputs.runtime_draft_len) == (True, 2)


@pytest.mark.cpu_only
def test_forward_warmup_runs_local_call_state_in_forward_context() -> None:
    engine, _, resources, _, _ = _make_decoder_runner(None)
    batch = ScheduledRequests()

    def decoder_forward(
        inputs: ScheduledInputs, resource_manager: ResourceManager, *, is_dummy: bool
    ) -> dict[str, object]:
        assert torch.is_inference_mode_enabled()
        assert get_model_extra_attrs() is engine._model.extra_attrs
        return {"logits": object(), "runtime_draft_len": 3}

    engine._forward_decoder = Mock(side_effect=decoder_forward)

    outputs = engine._forward_warmup(batch, resources, enable_spec_decode=True, runtime_draft_len=1)

    inputs = engine._forward_decoder.call_args.args[0]
    assert inputs.batch is batch
    assert inputs.new_tensors_device is None
    assert inputs.cache_indirection_buffer is None
    assert (inputs.enable_spec_decode, inputs.runtime_draft_len) == (True, 1)
    assert engine._forward_decoder.call_args.kwargs == {"is_dummy": True}
    assert outputs["runtime_draft_len"] == 3
    assert get_model_extra_attrs() is None


@pytest.mark.cpu_only
def test_decoder_runner_forward_enters_model_context() -> None:
    engine, _, resources, _, _ = _make_decoder_runner(None)
    inputs = ScheduledInputs(batch=ScheduledRequests())

    def decoder_forward(
        inputs: ScheduledInputs, resource_manager: ResourceManager, *, is_dummy: bool
    ) -> dict[str, object]:
        assert torch.is_inference_mode_enabled()
        assert get_model_extra_attrs() is engine._model.extra_attrs
        return {"logits": object()}

    engine._forward_decoder = Mock(side_effect=decoder_forward)

    engine.forward(inputs, resource_manager=resources)

    engine._forward_decoder.assert_called_once_with(inputs, resources, is_dummy=False)
    assert get_model_extra_attrs() is None


# A padded decode of one-model MTP with three draft tokens: 8 requests of 4 rows each, the
# last 3 of them CUDA graph padding, so the forward's word is R/P = 5/8 over 32 rows.
_LIVE_REAL, _LIVE_REQUESTS, _LIVE_ROWS_PER_REQUEST = 5, 8, 4


def _padded_decode(
    mapping: Mapping | None = None,
) -> tuple[DecoderRunner, Mock, Mock, ScheduledInputs]:
    """A runner whose graph batch pads ``_LIVE_REAL`` generation requests to ``_LIVE_REQUESTS``."""
    key = KeyType(batch_size=_LIVE_REQUESTS, draft_len=0)
    engine, backend, resources, _, _ = _make_decoder_runner(key, mapping=mapping)
    requests = [_make_request_stub(i) for i in range(_LIVE_REQUESTS)]
    for request in requests[_LIVE_REAL:]:
        request.is_dummy = True
    padded = ScheduledRequests()
    padded.generation_requests = requests
    backend.pad_batch.side_effect = lambda batch, *_args: nullcontext(padded)
    graph_metadata = backend.maybe_get_cuda_graph.return_value[0]
    graph_metadata.num_contexts = 0
    graph_metadata.seq_lens = torch.full(
        (_LIVE_REQUESTS,), _LIVE_ROWS_PER_REQUEST, dtype=torch.int32
    )
    batch = ScheduledRequests()
    batch.generation_requests = requests[:_LIVE_REAL]
    return engine, backend, resources, ScheduledInputs(batch=batch)


@pytest.mark.cpu_only
@pytest.mark.parametrize("is_dummy", [False, True])
def test_decoder_writes_the_live_row_word_before_the_graph_runs(is_dummy: bool) -> None:
    """The padded decode writes R/P once, before the replay; a dummy forward keeps every row."""
    from tensorrt_llm._torch.moe import live_rows

    engine, backend, resources, inputs = _padded_decode()
    word = Mock()
    engine._live_row_word = word
    order = Mock()
    order.attach_mock(word.write, "write")
    order.attach_mock(backend.replay, "replay")
    with patch(
        "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs.torch.cuda.Event",
        return_value=Mock(),
    ):
        engine.forward(inputs, resource_manager=resources, is_dummy=is_dummy)
    expected = live_rows.ALL_ROWS if is_dummy else live_rows.encode(_LIVE_REAL, _LIVE_REQUESTS)
    word.write.assert_called_once_with(expected)
    assert [call[0] for call in order.mock_calls][:2] == ["write", "replay"]


@pytest.mark.cpu_only
@pytest.mark.parametrize("helix", [False, True])
def test_live_row_word_keeps_every_row_of_a_helix_cp_slice(helix: bool) -> None:
    """Helix CP: each CP rank's MoE runs on a slice of the forward's rows, so it keeps them all."""
    from tensorrt_llm._torch.moe import live_rows
    from tensorrt_llm.mapping import CpType

    if helix:
        mapping = Mapping(
            world_size=2,
            tp_size=1,
            cp_size=2,
            cp_config={"cp_type": CpType.HELIX},
            enable_attention_dp=True,
        )
    else:
        mapping = Mapping(world_size=2, tp_size=2, enable_attention_dp=True)
    engine, *_ = _make_decoder_runner(None, mapping=mapping)
    # What the runner writes for the padded decode above.
    engine._live_row_word.write(live_rows.encode(_LIVE_REAL, _LIVE_REQUESTS))
    with (
        patch.object(live_rows.LiveRowWord, "tensor", lambda word, device: word),
        model_extra_attrs(engine._model.extra_attrs),
    ):
        word = live_rows.current_word("cuda:0")._value
    rows = _LIVE_REQUESTS * _LIVE_ROWS_PER_REQUEST
    if helix:
        # CP rank 0 launches over rows 0-15 (requests 0-3, all real); read with the forward's
        # word it would keep 16 / 8 * 5 = 10 of them.
        assert live_rows.live_row_count(word, rows // 2) == rows // 2
    else:
        # A launch over the whole forward keeps the 20 rows of the 5 real requests.
        assert live_rows.live_row_count(word, rows) == 20


@pytest.mark.cpu_only
def test_full_context_rows_reach_their_own_requests() -> None:
    """Without the context-logits plan, each request keeps its own prompt rows and sampling row."""
    from tensorrt_llm._torch.pyexecutor.context_logits_plan import (
        context_logits_rows,
        sampling_rows_from_full_rows,
    )
    from tensorrt_llm._torch.pyexecutor.handle_logits import HandleLogits

    stored: dict[int, torch.Tensor] = {}

    def request(
        request_id: int, chunk: int, *, returns: bool, guided: object | None = None
    ) -> SimpleNamespace:
        def append_context_logits(
            logits: torch.Tensor, reusable: bool = False, retain_owned: bool = False
        ) -> None:
            stored[request_id] = logits.clone()

        return SimpleNamespace(
            request_id=request_id,
            context_chunk_size=chunk,
            prepopulated_prompt_len=0,
            py_return_context_logits=returns,
            py_context_logits_explicit=returns,
            py_prompt_logprobs=None,
            py_return_generation_logits=False,
            py_use_chunked_generation_logits=False,
            py_logits_post_processors=None,
            py_guided_decoding_params=guided,
            py_draft_tokens=[],
            state=None,
            py_result=SimpleNamespace(append_context_logits=append_context_logits),
        )

    # Prompt chunks of 2, 3 and 4 tokens (the middle request returns no
    # context logits), then one generation row; every row holds its own values.
    first = request(1, 2, returns=True)
    middle = request(2, 3, returns=False)
    last = request(3, 4, returns=True)
    generation = request(4, 1, returns=False)
    contexts = [first, middle, last]
    full = torch.arange(10 * 3, dtype=torch.float32).reshape(10, 3)

    kept = sampling_rows_from_full_rows(contexts, full)
    torch.testing.assert_close(kept, full[[1, 4, 8, 9]])

    prefix_sum = [0]
    for context in contexts:
        prefix_sum.append(
            prefix_sum[-1] + context_logits_rows(context, context_logits_handled=True)
        )
    HandleLogits()(
        contexts,
        [generation],
        kept,
        1,
        prefix_sum,
        context_logits_handled=True,
        full_context_logits=full,
    )
    assert stored.keys() == {1, 3}
    torch.testing.assert_close(stored[1], full[0:2])
    torch.testing.assert_close(stored[3], full[5:9])

    # When every prompt request returns its context logits, the every-token
    # rows stay, unless a guided-decoding mask would read one row per request.
    plain = request(5, 2, returns=True)
    guided = request(6, 3, returns=True, guided=object())
    for requests, expected in (([plain], False), ([plain, guided], True)):
        batch = SimpleNamespace(context_requests=requests, all_requests=lambda r=requests: r)
        assert decoder_runner_module._needs_sampling_row_copy(batch) is expected


@pytest.mark.cpu_only
def test_release_graphs_clears_retired_primts_arenas_after_cuda_sync(monkeypatch) -> None:
    """DecoderRunner.release_graphs delegates to attn_metadata.release_graph_arenas,
    and clear_retired_main_arenas synchronizes each retired CUDA device before dropping arenas."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2._prims_ts_bank import (
        _CAPTURED_RECORDS_CACHE_KEY,
        _RETIRED_RECORDS_CACHE_KEY,
        clear_retired_main_arenas,
    )

    events: list[tuple] = []
    dev0 = torch.device("cuda", 0)
    arenas: dict = {
        (_RETIRED_RECORDS_CACHE_KEY, dev0): [torch.empty(1)],
        (_CAPTURED_RECORDS_CACHE_KEY, dev0): True,
    }

    def _fake_sync(device=None) -> None:
        # Arenas must still be present while CUDA sync runs.
        assert (_RETIRED_RECORDS_CACHE_KEY, dev0) in arenas
        events.append(("sync", device))

    monkeypatch.setattr(torch.cuda, "synchronize", _fake_sync)

    class _FakeAttnMetadata:
        def release_graph_arenas(self) -> None:
            events.append(("release_graph_arenas",))
            clear_retired_main_arenas(arenas)

    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.graphs import DecoderCudaGraphs

    runner = object.__new__(DecoderRunner)
    runner._host_uploader = None
    runner._h2d_cache = None
    graphs = object.__new__(DecoderCudaGraphs)
    graphs.cuda_graph_runner = SimpleNamespace(
        clear=lambda *, release_nccl_window_owners=True: events.append(
            ("graphs.clear", release_nccl_window_owners)
        )
    )
    graphs.breakable_cuda_graph_runner = None
    graphs._metadata = SimpleNamespace(attn_metadata=_FakeAttnMetadata())
    runner._graphs = graphs
    runner._metadata = graphs._metadata

    runner.release_graphs(release_nccl_window_owners=False)

    assert events == [
        ("graphs.clear", False),
        ("release_graph_arenas",),
        ("sync", dev0),
    ]
    assert (_RETIRED_RECORDS_CACHE_KEY, dev0) not in arenas
    assert arenas[(_CAPTURED_RECORDS_CACHE_KEY, dev0)] is False

    # No-op when nothing was retired: must not synchronize CUDA.
    events.clear()
    clear_retired_main_arenas(arenas)
    assert events == []

    # Single-pass discard path also releases retired arenas after clearing graphs.
    arenas[(_RETIRED_RECORDS_CACHE_KEY, dev0)] = [torch.empty(1)]
    arenas[(_CAPTURED_RECORDS_CACHE_KEY, dev0)] = True
    graphs._release_metadata_graph_arenas()
    assert events == [("release_graph_arenas",), ("sync", dev0)]
    assert (_RETIRED_RECORDS_CACHE_KEY, dev0) not in arenas


def _make_ngram_runner_and_requests(
    *,
    include_non_requesting: bool,
    gen_specs: list[tuple[list[int], list[int]]],
) -> tuple[
    DecoderRunner,
    Mock,
    list[LlmRequest],
    LlmRequest,
    list[LlmRequest],
]:
    import tensorrt_llm
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState
    from tensorrt_llm.llmapi.llm_args import NGramDecodingConfig
    from tensorrt_llm.sampling_params import SamplingParams

    spec_config = NGramDecodingConfig(max_draft_len=2, max_matching_ngram_size=2)
    engine, _, resources, _, _ = _make_decoder_runner(
        None, is_spec_decode=True, without_logits=False, spec_config=spec_config
    )
    engine._inputs.preprocess_inputs = lambda model_inputs, **kwargs: model_inputs
    engine._forward_step = partial(DecoderRunner._forward_step, engine)
    engine._execute_logit_post_processors = partial(
        DecoderRunner._execute_logit_post_processors, engine
    )
    sampling_cfg = tensorrt_llm.bindings.SamplingConfig(SamplingParams()._get_sampling_config())

    def make_req(
        request_id: int,
        tokens: list[int],
        *,
        return_context_logits: bool = False,
        return_generation_logits: bool = False,
        draft_tokens: list[int] | None = None,
    ) -> LlmRequest:
        req = LlmRequest(
            request_id=request_id,
            max_new_tokens=4,
            input_tokens=tokens,
            sampling_config=sampling_cfg,
            is_streaming=False,
            return_context_logits=return_context_logits,
            return_generation_logits=return_generation_logits,
            return_logits_device_memory=False,
            use_chunked_generation_logits=False,
        )
        if draft_tokens is not None:
            req.state = LlmRequestState.GENERATION_IN_PROGRESS
            req.py_draft_tokens = list(draft_tokens)
        return req

    contexts: list[LlmRequest] = []
    if include_non_requesting:
        contexts.append(make_req(1, [1, 2, 3]))
    scoring_ctx = make_req(2, [4, 5, 6, 7], return_context_logits=True)
    contexts.append(scoring_ctx)
    if include_non_requesting:
        contexts.append(make_req(3, [8, 9]))

    generations = [
        make_req(
            10 + idx,
            tokens,
            return_generation_logits=(idx == len(gen_specs) - 1),
            draft_tokens=drafts,
        )
        for idx, (tokens, drafts) in enumerate(gen_specs)
    ]
    return engine, resources, contexts, scoring_ctx, generations


def _sample_and_select_logits(
    batch: ScheduledRequests,
    outputs: dict[str, object],
) -> tuple[list[int], torch.Tensor]:
    from tensorrt_llm._torch.pyexecutor.context_logits_plan import FULL_CONTEXT_LOGITS_KEY
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
    from tensorrt_llm._torch.pyexecutor.sampler.sampler import TorchSampler

    full_logits = outputs.get(FULL_CONTEXT_LOGITS_KEY)
    full_logits_ref = weakref.ref(full_logits) if isinstance(full_logits, torch.Tensor) else None
    del full_logits

    captured: dict[str, object] = {}

    def sample_async(
        scheduled_batch: ScheduledRequests,
        batch_outputs: dict[str, object],
        num_context_logits_prefix_sum: list[int],
    ) -> object:
        raw_logits = batch_outputs["logits"]
        assert isinstance(raw_logits, torch.Tensor)
        _, _, selected_logits = TorchSampler._select_generated_logits(
            scheduled_batch,
            raw_logits,
            num_context_logits_prefix_sum=num_context_logits_prefix_sum,
        )
        captured["prefix_sum"] = list(num_context_logits_prefix_sum)
        captured["selected_logits"] = selected_logits
        return object()

    def fail_on_error(error_msg: str) -> None:
        raise AssertionError(error_msg)

    executor = SimpleNamespace(
        _maybe_record_hang_diagnostic_phase=lambda phase, scheduled_batch: None,
        _handle_errors=fail_on_error,
        sampler=SimpleNamespace(
            beam_width=TorchSampler.beam_width,
            sample_async=sample_async,
        ),
    )
    PyExecutor._sample_async(executor, batch, outputs)

    assert FULL_CONTEXT_LOGITS_KEY not in outputs
    if full_logits_ref is not None:
        gc.collect()
        assert full_logits_ref() is None

    prefix_sum = captured["prefix_sum"]
    selected_logits = captured["selected_logits"]
    assert isinstance(prefix_sum, list)
    assert isinstance(selected_logits, torch.Tensor)
    return prefix_sum, selected_logits


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("include_non_requesting", "with_processor"),
    [
        (True, True),
        (False, False),
    ],
)
def test_spec_decode_gather_ids_preserves_context_logits_and_offsets(
    include_non_requesting: bool, with_processor: bool
) -> None:
    """Draft-token gather keeps packed context/generation ownership and avoids speculative processor edits."""
    from tensorrt_llm._torch.pyexecutor.context_logits_plan import FULL_CONTEXT_LOGITS_KEY
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs import (
        _NO_EXTRA_INPUTS,
        HostInputs,
    )
    from tensorrt_llm._torch.speculative import SpecMetadata
    from tensorrt_llm._torch.speculative.ngram import NGramDrafter, NGramPoolManager
    from tensorrt_llm.llmapi.thinking_budget import ThinkingBudgetLogitsProcessor

    engine, resources, contexts, scoring_ctx, generations = _make_ngram_runner_and_requests(
        include_non_requesting=include_non_requesting,
        gen_specs=[([1, 3], [3, 3]), ([4, 0], [])],
    )
    gen_with_drafts, gen_plain = generations

    batch = ScheduledRequests()
    batch.context_requests_last_chunk = contexts
    batch.generation_requests = generations

    # Run production drafter padding and host input packing to obtain packed gather_ids.
    spec_config = engine._config.spec_config
    drafter = NGramDrafter(spec_config, NGramPoolManager(spec_config, max_num_requests=8))
    drafter.pad_draft_tokens_for_cuda_graph(batch, resource_manager=None)
    assert len(gen_with_drafts.py_draft_tokens) == 2
    assert len(gen_plain.py_draft_tokens) == 2

    host = HostInputs(
        use_mrope=False,
        mrope_dummy_seq_slot=0,
        extra_inputs=_NO_EXTRA_INPUTS,
        context_prompt_lookahead=None,
    )
    engine._inputs._pack_context_requests(host, batch)
    host.lists.extend_requests.extend(generations)
    engine._inputs._pack_extend_requests(
        host,
        frozenset(),
        None,
        spec_config.tokens_per_gen_step,
        spec_config,
        enable_spec_decode=True,
    )
    total_rows = len(host.lists.input_ids)
    gather_ids = torch.tensor(host.lists.gather_ids, dtype=torch.long)

    recorded_edits: dict[int, list[torch.Tensor]] = {}
    budget_processor = ThinkingBudgetLogitsProcessor(
        thinking_token_budget=2,
        reasoning_start_token_ids=[1],
        reasoning_end_token_ids=[2],
    )
    budget_rows: list[torch.Tensor] = []

    def budget_wrapper(
        request_id: int,
        logits: torch.Tensor,
        token_ids: list[list[int]],
        stream_ptr: int | None,
        client_id: int | None,
    ) -> None:
        assert request_id == gen_with_drafts.py_request_id
        budget_rows.append(logits.clone())
        budget_processor(request_id, logits, token_ids, stream_ptr, client_id)

    def make_marker(
        expected_id: int, fill_value: float
    ) -> Callable[[int, torch.Tensor, list[list[int]], int | None, int | None], None]:
        def edit_logits(
            request_id: int,
            logits: torch.Tensor,
            token_ids: list[list[int]],
            stream_ptr: int | None,
            client_id: int | None,
        ) -> None:
            assert request_id == expected_id
            recorded_edits.setdefault(request_id, []).append(logits.clone())
            logits.fill_(fill_value)

        return edit_logits

    if with_processor:
        scoring_ctx.py_logits_post_processors = [make_marker(scoring_ctx.py_request_id, -1.0)]
        gen_with_drafts.py_logits_post_processors = [budget_wrapper]
        gen_plain.py_logits_post_processors = [make_marker(gen_plain.py_request_id, -3.0)]

    full_logits = torch.arange(total_rows * 5, dtype=torch.float32).reshape(total_rows, 5)
    spec_metadata = SpecMetadata(
        max_num_requests=8,
        max_draft_len=2,
        max_total_draft_tokens=2,
        spec_dec_mode=spec_config.spec_dec_mode,
        gather_ids=gather_ids,
    )
    engine._metadata.spec_metadata = spec_metadata
    engine._metadata.setup_speculative = Mock(return_value=spec_metadata)
    engine._inputs.prepare_inputs.return_value = PreparedInputs(
        {
            "input_ids": torch.tensor(host.lists.input_ids, dtype=torch.int32),
            "spec_metadata": spec_metadata,
        }
    )

    def model_forward(
        *, is_dummy: bool, return_context_logits: bool, **kwargs: object
    ) -> dict[str, torch.Tensor]:
        assert return_context_logits is True
        return {"logits": full_logits.clone()}

    engine._model_forward = model_forward

    with (
        patch("tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs.torch.cuda.Event"),
        patch("tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner.update_spec_metadata"),
    ):
        outputs = engine.forward(
            ScheduledInputs(
                batch=batch,
                gather_context_logits=True,
                enable_spec_decode=True,
                runtime_draft_len=2,
            ),
            resource_manager=resources,
        )

    assert outputs.get("context_logits_handled") is True
    assert FULL_CONTEXT_LOGITS_KEY in outputs

    scoring_idx = contexts.index(scoring_ctx)
    scoring_begin = sum(req.context_chunk_size for req in contexts[:scoring_idx])
    scoring_end = scoring_begin + scoring_ctx.context_chunk_size
    gen_plain_idx = len(contexts) + 1 + len(gen_with_drafts.py_draft_tokens)

    expected_sampling = full_logits[gather_ids].clone()
    if with_processor:
        assert len(recorded_edits[scoring_ctx.py_request_id]) == 1
        torch.testing.assert_close(
            recorded_edits[scoring_ctx.py_request_id][0],
            full_logits[scoring_end - 1].view(1, 1, -1),
        )
        expected_sampling[scoring_idx].fill_(-1.0)

        # Stateful processor runs once on the base sampling row, never on tentative drafts.
        assert len(budget_rows) == 1
        torch.testing.assert_close(
            budget_rows[0],
            full_logits[int(gather_ids[len(contexts)])].view(1, 1, -1),
        )

        assert len(recorded_edits[gen_plain.py_request_id]) == 1
        torch.testing.assert_close(
            recorded_edits[gen_plain.py_request_id][0],
            full_logits[int(gather_ids[gen_plain_idx])].view(1, 1, -1),
        )
        expected_sampling[gen_plain_idx].fill_(-3.0)

    torch.testing.assert_close(outputs["logits"], expected_sampling)

    prefix_sum, selected_logits = _sample_and_select_logits(batch, outputs)
    assert prefix_sum == list(range(len(contexts) + 1))
    torch.testing.assert_close(selected_logits, expected_sampling)

    assert scoring_ctx.py_result.context_logits is not None
    torch.testing.assert_close(
        scoring_ctx.py_result.context_logits, full_logits[scoring_begin:scoring_end]
    )
    (diff_logits,) = scoring_ctx.py_result.get_diff().context_logits_list
    assert diff_logits.data_ptr() == scoring_ctx.py_result.context_logits.data_ptr()
    for req in contexts:
        if req is not scoring_ctx:
            assert req.py_result.context_logits is None

    assert gen_with_drafts.py_result.generation_logits is None
    assert gen_plain.py_result.generation_logits is not None
    torch.testing.assert_close(
        gen_plain.py_result.generation_logits,
        expected_sampling[gen_plain_idx : gen_plain_idx + 1].unsqueeze(1),
    )

    if with_processor:
        # Target token sampled from the base row differs from the first draft
        # proposal, so both drafts are rejected; advancing with that token
        # reaches budget=2 and must still force the closing token id (2).
        sampled_token = int(outputs["logits"][len(contexts)].argmax().item())
        assert sampled_token != gen_with_drafts.py_draft_tokens[0]
        gen_with_drafts.add_new_token(sampled_token, 0)
        next_batch = ScheduledRequests()
        next_batch.generation_requests = [gen_with_drafts]
        next_logits = torch.zeros((3, 5), dtype=torch.float32)
        DecoderRunner._execute_logit_post_processors(engine, next_batch, {"logits": next_logits})
        assert int(next_logits[0].argmax().item()) == 2


@pytest.mark.cpu_only
@pytest.mark.parametrize("returns_full_context_logits", [False, True])
def test_spec_decode_disabled_step_aligns_context_logits_rows(
    returns_full_context_logits: bool,
) -> None:
    """When a speculative engine runs a step with enable_spec_decode=False, context and generation rows stay aligned."""
    from tensorrt_llm._torch.pyexecutor.context_logits_plan import FULL_CONTEXT_LOGITS_KEY

    engine, resources, contexts, scoring_ctx, generations = _make_ngram_runner_and_requests(
        include_non_requesting=not returns_full_context_logits,
        gen_specs=[([4, 0], [])],
    )
    if returns_full_context_logits:
        engine._model.returns_full_context_logits = True
    (gen_plain,) = generations

    batch = ScheduledRequests()
    batch.context_requests_last_chunk = contexts
    batch.generation_requests = generations

    total_rows = sum(req.context_chunk_size for req in contexts) + len(generations)
    full_logits = torch.arange(total_rows * 5, dtype=torch.float32).reshape(total_rows, 5)
    engine._inputs.prepare_inputs.return_value = PreparedInputs(
        {"input_ids": torch.arange(total_rows)}
    )
    engine._model_forward = lambda *, is_dummy, return_context_logits, **kwargs: {
        "logits": full_logits.clone()
    }

    with patch("tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs.torch.cuda.Event"):
        outputs = engine.forward(
            ScheduledInputs(
                batch=batch,
                gather_context_logits=True,
                enable_spec_decode=False,
                runtime_draft_len=0,
            ),
            resource_manager=resources,
        )

    assert outputs.get("context_logits_handled") is True
    ctx_ends: list[int] = []
    offset = 0
    for req in contexts:
        offset += req.context_chunk_size
        ctx_ends.append(offset - 1)
    expected_rows = ctx_ends + list(range(offset, total_rows))
    torch.testing.assert_close(outputs["logits"], full_logits[expected_rows])
    if returns_full_context_logits:
        assert FULL_CONTEXT_LOGITS_KEY not in outputs
    else:
        assert FULL_CONTEXT_LOGITS_KEY in outputs

    prefix_sum, selected_logits = _sample_and_select_logits(batch, outputs)
    assert prefix_sum == list(range(len(contexts) + 1))
    torch.testing.assert_close(selected_logits, full_logits[expected_rows])

    for req in contexts:
        if req is not scoring_ctx:
            assert req.py_result.context_logits is None
    assert scoring_ctx.py_result.context_logits is not None
    scoring_idx = contexts.index(scoring_ctx)
    scoring_begin = sum(req.context_chunk_size for req in contexts[:scoring_idx])
    scoring_slice = slice(scoring_begin, scoring_begin + scoring_ctx.context_chunk_size)
    torch.testing.assert_close(scoring_ctx.py_result.context_logits, full_logits[scoring_slice])
    (diff_logits,) = scoring_ctx.py_result.get_diff().context_logits_list
    assert diff_logits.data_ptr() == scoring_ctx.py_result.context_logits.data_ptr()
    assert gen_plain.py_result.generation_logits is not None
    gen_row = total_rows - 1
    torch.testing.assert_close(
        gen_plain.py_result.generation_logits, full_logits[gen_row : gen_row + 1].unsqueeze(1)
    )
