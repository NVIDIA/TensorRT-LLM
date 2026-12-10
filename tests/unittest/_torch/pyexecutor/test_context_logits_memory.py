# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Context output storage, bounded projection and mixed-request row ownership."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modules.context_logits import ContextLogitsWorkspace, context_logits_heads
from tensorrt_llm._torch.pyexecutor.context_logits_plan import (
    ContextLogitsPlan,
    store_context_logits,
)
from tensorrt_llm._torch.pyexecutor.engine.runners.interface import PreparedInputs
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, PyResult, SamplingConfig
from tensorrt_llm._torch.pyexecutor.py_executor import _UNBOUNDED_PAUSE_MAX_INPUT_LEN
from tensorrt_llm.llmapi.engine_client.result import compute_prompt_logprobs


def make_head(
    vocab: int = 97,
    hidden: int = 32,
    dtype: torch.dtype = torch.bfloat16,
    output_dtype: torch.dtype | None = None,
) -> SimpleNamespace:
    torch.manual_seed(17)
    head = SimpleNamespace(
        weight=torch.randn(vocab, hidden, device="cuda", dtype=dtype),
        output_dtype=output_dtype,
        num_embeddings=vocab,
        tp_size=1,
        mapping=None,
    )
    head.context_logits_workspace = ContextLogitsWorkspace(head)
    return head


def make_request(
    length: int, vocab: int, *, full: bool = True, k: int | None = None, simple: bool = False
) -> SimpleNamespace:
    tokens = [i % vocab for i in range(length)]
    return SimpleNamespace(
        request_id=0,
        prepopulated_prompt_len=0,
        context_chunk_size=length,
        context_current_position=0,
        py_prompt_len=length,
        orig_prompt_len=length,
        py_return_context_logits=full or k is not None,
        py_context_logits_explicit=full,
        py_prompt_logprobs=k,
        py_prompt_logprobs_simple_format=simple,
        is_last_context_chunk=True,
        is_dummy=False,
        get_tokens=lambda beam: tokens,
        py_result=PyResult(
            prompt_len=length, max_new_tokens=2, return_context_logits=full or k is not None
        ),
    )


def assert_logprobs_equal(actual, expected) -> None:
    assert len(actual) == len(expected)
    for found, reference in zip(actual, expected):
        if isinstance(reference, float):
            assert found == pytest.approx(reference, abs=1e-5)
        else:
            assert found.keys() == reference.keys()
            for token in reference:
                assert found[token].rank == reference[token].rank
                assert found[token].logprob == pytest.approx(reference[token].logprob, abs=1e-5)


@pytest.mark.parametrize("host", [False, True])
@torch.inference_mode()
def test_storage_oom_and_chunk_output_oom(monkeypatch, host) -> None:
    from tensorrt_llm._torch.modules.context_logits import context_logits_scope
    from tensorrt_llm._torch.modules.embedding import LMHead
    from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor

    head = LMHead(97, 32, dtype=torch.bfloat16).cuda()
    head.weight.normal_()
    assert head.context_logits_workspace is None
    head.prepare_context_logits_workspace()
    request = make_request(95, head.num_embeddings)
    hidden = torch.randn(95, 32, device="cuda", dtype=head.weight.dtype)
    expected = (hidden @ head.weight.t()).float()
    workspace = head.context_logits_workspace
    original_empty = torch.empty

    def fail_storage(shape, *args, **kwargs):
        if (
            tuple(shape) == (95, 1, head.num_embeddings)
            and torch.device(kwargs.get("device", "cpu")).type == "cuda"
        ):
            raise torch.OutOfMemoryError("injected context storage failure")
        return original_empty(shape, *args, **kwargs)

    if host:
        monkeypatch.setattr(torch, "empty", fail_storage)
    attempts = []

    def fail_optional(rows):
        attempts.append(rows)
        raise torch.OutOfMemoryError("injected optional output failure")

    monkeypatch.setattr(workspace, "_allocate", fail_optional)
    pointers = [buffer.data_ptr() for buffer in workspace.resident]
    plan = ContextLogitsPlan(SimpleNamespace(context_requests=[request]))
    with context_logits_scope(plan):
        sampling = LogitsProcessor()(hidden, head, None, return_context_logits=True)
    assert plan.handled
    assert request.py_result.context_logits.device.type == ("cpu" if host else "cuda")
    torch.testing.assert_close(request.py_result.context_logits.cuda(), expected)
    torch.testing.assert_close(sampling, expected[-1:])
    assert [buffer.data_ptr() for buffer in workspace.resident] == pointers
    assert bool(attempts) is not host
    # Mutating resident scratch must not change saved results or sampling rows.
    for buffer in workspace.resident:
        buffer.fill_(123)
    torch.testing.assert_close(request.py_result.context_logits.cuda(), expected)
    torch.testing.assert_close(sampling, expected[-1:])
    # Result synchronization retains owned data, not the reusable output tensor.
    receiver = PyResult(
        prompt_len=95, max_new_tokens=2, return_context_logits=True, use_device_memory=True
    )
    diff = request.py_result.get_diff()
    assert diff.context_logits_on_cpu is host
    monkeypatch.setattr(torch, "empty", fail_storage)
    receiver.apply_diff(diff)
    assert receiver.context_logits.device.type == "cpu"
    torch.testing.assert_close(receiver.context_logits.cpu(), expected.cpu())


@torch.inference_mode()
def test_mixed_prefill_selects_only_requested_rows() -> None:
    head = make_head()
    requests = [
        make_request(7, head.num_embeddings, full=True),
        make_request(11, head.num_embeddings, full=False),
    ]
    hidden = torch.randn(20, 32, device="cuda", dtype=head.weight.dtype)
    reference = (hidden @ head.weight.t()).float()
    result = ContextLogitsPlan(SimpleNamespace(context_requests=requests)).project(hidden, head)
    torch.testing.assert_close(result, reference[[6, 17, 18, 19]])
    for request, start, end in zip(requests, [0, 7], [7, 18]):
        if request.py_context_logits_explicit:
            torch.testing.assert_close(request.py_result.context_logits, reference[start:end])
        else:
            assert request.py_result.context_logits is None


@torch.inference_mode()
def test_prompt_reduction_oom_falls_back_to_cpu(monkeypatch) -> None:
    # One row beyond the 16 MiB FP32 reduction chunk.
    logits = torch.randn(17, 262144, device="cuda")
    tokens = [11 + 7 * index for index in range(17)]
    original = torch.nn.functional.log_softmax
    expected = original(logits.cpu(), dim=-1)[torch.arange(17), tokens].tolist()
    calls = []

    def fail_cuda(input, *args, **kwargs):
        calls.append((input.device.type, input.shape[0]))
        if input.is_cuda:
            raise torch.OutOfMemoryError("injected reduction allocation failure")
        return original(input, *args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "log_softmax", fail_cuda)
    result = compute_prompt_logprobs(0, logits, tokens, True)
    assert calls == [("cuda", 16), ("cpu", 16), ("cuda", 1), ("cpu", 1)]
    assert_logprobs_equal(result.prompt, expected)


def make_model_and_mapping() -> tuple[torch.nn.Module, SimpleNamespace]:
    from tensorrt_llm._torch.modules.embedding import LMHead
    from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor

    model = torch.nn.Module()
    model.lm_head = LMHead(97, 32, dtype=torch.float32).cuda()
    with torch.no_grad():
        model.lm_head.weight.normal_()
    model.logits_processor = LogitsProcessor()
    mapping = SimpleNamespace(
        tp_size=1, cp_size=1, enable_attention_dp=False, is_last_pp_rank=lambda: True
    )
    return model, mapping


@pytest.mark.parametrize("legacy_first", [False, True])
@torch.inference_mode()
def test_prompt_logprobs_survive_batch_dependent_projection_switch(
    monkeypatch, legacy_first: bool
) -> None:
    from tensorrt_llm._torch.modules.context_logits import context_logits_scope
    from tensorrt_llm._torch.pyexecutor.handle_logits import HandleLogits
    from tensorrt_llm.executor.base_worker import (
        IncompleteContextLogitsError,
        _compute_pytorch_prompt_logprobs,
    )

    # Compare chunk boundaries with full FP32 accumulation on every GEMM shape.
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    model, mapping = make_model_and_mapping()
    model.lm_head.prepare_context_logits_workspace()
    workspace = model.lm_head.context_logits_workspace
    projected_rows = []
    project = workspace.project

    def fail_optional(rows):
        raise torch.OutOfMemoryError("injected optional output failure")

    def record_projection(head, hidden, buffers, **kwargs):
        projected_rows.append(hidden.shape[0])
        return project(head, hidden, buffers, **kwargs)

    monkeypatch.setattr(workspace, "_allocate", fail_optional)
    monkeypatch.setattr(workspace, "project", record_projection)
    request = make_request(91, 97, full=False, k=3)
    peer = make_request(1, 97, full=False)
    for item in (request, peer):
        item.py_return_generation_logits = False
        item.py_use_chunked_generation_logits = False
        item.prepopulated_prompt_len = 0
        item.state = None
    batch = SimpleNamespace(context_requests=[request], all_requests=lambda: [request, peer])
    hidden = torch.randn(92, 32, device="cuda")
    reference = hidden[:91] @ model.lm_head.weight.t()
    for index, (start, end) in enumerate([(0, 37), (37, 91)]):
        request.context_current_position = start
        request.context_chunk_size = end - start
        request.is_last_context_chunk = end == 91
        legacy = legacy_first if index == 0 else not legacy_first
        peer.py_logits_post_processors = [lambda *args: None] if legacy else None
        heads = context_logits_heads(model, mapping, is_spec_decode=False)
        plan = ContextLogitsPlan.for_batch(heads, batch, is_spec_decode=False)
        assert (plan is None) == legacy
        inputs = torch.cat([hidden[start:end], hidden[-1:]])
        with context_logits_scope(plan):
            logits = model.logits_processor(inputs, model.lm_head, None, True)
        handled = plan is not None and plan.handled
        HandleLogits()(
            [request],
            [peer],
            logits,
            1,
            [0, 1 if handled else end - start],
            context_logits_handled=handled,
        )
    assert projected_rows == ([32, 22, 1] if legacy_first else [32, 5, 1])
    targets = request.get_tokens(0)[1:] + [13]
    expected = compute_prompt_logprobs(3, reference.cpu(), targets).prompt
    response = SimpleNamespace(
        request_id=0,
        result=SimpleNamespace(
            context_logits=None,
            context_prompt_logprob_rows=request.py_result.context_prompt_logprob_rows,
            context_prompt_last_logprobs=request.py_result.context_prompt_last_logprobs,
            get_result=lambda: SimpleNamespace(output_token_ids=[[13]]),
        ),
    )
    generation = SimpleNamespace(
        _streaming=True,
        _logprob_params=SimpleNamespace(prompt_logprobs=3, prompt_logprobs_simple_format=False),
        _generation_request=SimpleNamespace(prompt_token_ids=request.get_tokens(0)),
    )
    actual = _compute_pytorch_prompt_logprobs(generation, response)
    assert_logprobs_equal(actual.prompt, expected)
    # Rows that skip a reused prefix cannot be aligned with the prompt.
    response.result.context_prompt_logprob_rows = request.py_result.context_prompt_logprob_rows[1:]
    generation._cached_prompt_logprobs = None
    with pytest.raises(IncompleteContextLogitsError, match="all 91 prompt tokens"):
        _compute_pytorch_prompt_logprobs(generation, response)
    assert request.py_result.context_logits is None
    assert request.py_result._context_logits._storage is None


@pytest.mark.parametrize("promoted_final_context", [False, True])
@pytest.mark.parametrize("eligible", [False, True])
def test_decoder_keeps_graph_replay_unless_bounded_projection_is_active(
    monkeypatch, eligible: bool, promoted_final_context: bool
) -> None:
    """Bounded projection runs eagerly, except for promoted one-row final contexts."""
    from contextlib import nullcontext
    from unittest.mock import Mock

    from transformers import Cohere2Config

    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_cohere2 import Cohere2ForCausalLM
    from tensorrt_llm._torch.modules.context_logits import context_logits_scope
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner import DecoderRunner

    model, mapping = make_model_and_mapping()
    if not eligible:
        config = Cohere2Config(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=0,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=8,
            vocab_size=97,
            logit_scale=0.5,
            torch_dtype="float32",
        )
        model = Cohere2ForCausalLM(ModelConfig(pretrained_config=config)).cuda()
        assert context_logits_heads(model, mapping, is_spec_decode=False) == ()
    else:
        assert context_logits_heads(model, mapping, is_spec_decode=False) == (model.lm_head,)
    # Even a manually prepared head must not bypass model-level logit transforms.
    model.lm_head.prepare_context_logits_workspace()
    if not eligible:
        hidden = torch.randn(3, 32, device="cuda", dtype=model.lm_head.weight.dtype)
        monkeypatch.setattr(model.model, "forward", lambda **kwargs: hidden)
        plan = ContextLogitsPlan(SimpleNamespace(context_requests=[make_request(3, 97)]))
        with torch.inference_mode(), context_logits_scope(plan):
            model.lm_head.weight.normal_()
            logits = model(input_ids=None, return_context_logits=True)
            expected = (hidden @ model.lm_head.weight.t()).float() * model.logit_scale
        assert not plan.handled
        torch.testing.assert_close(logits, expected)
    request = make_request(1, 97)
    batch = SimpleNamespace(
        context_requests=[request], num_context_requests=1, all_requests=lambda: [request]
    )
    if promoted_final_context:
        graph_batch = SimpleNamespace(
            context_requests=[], generation_requests=[request], all_requests=lambda: [request]
        )
        promoted_ids = frozenset({17})
    else:
        graph_batch, promoted_ids = batch, frozenset()
    key = object()
    metadata = SimpleNamespace(num_contexts=1, seq_lens=torch.ones(1, dtype=torch.int32))
    outputs = {"logits": object()}
    replay = Mock(return_value=outputs)
    forward = Mock(return_value=outputs)

    def run(graph_key, inputs, run_model, postprocess_inputs, **kwargs):
        return replay() if graph_key is not None else run_model(inputs)

    graphs = SimpleNamespace(
        attention_dp_execution_batch=lambda value, *args: value,
        promote_final_contexts=lambda *args, **kwargs: (graph_batch, promoted_ids),
        pad_batch=lambda *args, **kwargs: nullcontext(graph_batch),
        select=Mock(
            return_value=SimpleNamespace(
                key=key, use_lora_graph=False, attn_metadata=metadata, spec_metadata=None
            )
        ),
        captures_model_body=lambda graph_key: False,
        run=Mock(side_effect=run),
    )
    inputs = SimpleNamespace(
        prepare_inputs=Mock(return_value=PreparedInputs(kwargs={})),
        record_promoted_iter_states=Mock(),
        record_input_copy=Mock(),
        _dspark_device_budget=None,
    )
    bypass = Mock(side_effect=lambda **kwargs: nullcontext())
    live_row_word = Mock()
    runner = SimpleNamespace(
        _model=model,
        _mapping=mapping,
        runtime_hooks=SimpleNamespace(pack_step_inputs=False),
        _copier=None,
        _step_pack=None,
        _context_logits_heads=context_logits_heads(model, mapping, is_spec_decode=False),
        _config=SimpleNamespace(is_spec_decode=False, spec_config=None, use_mrope=False),
        _graphs=graphs,
        make_graph_batch=lambda *args, **kwargs: (graph_batch, promoted_ids),
        _inputs=inputs,
        _buffers=SimpleNamespace(draft_tokens_cuda=None),
        _metadata=SimpleNamespace(setup_attention=lambda *args: metadata, attn_metadata=metadata),
        _moe_load_balancer=None,
        _stage_in_graph_sampling=None,
        _cuda_graph_metadata_prepare_scope=lambda *args, **kwargs: nullcontext(),
        _start_beam_histories=lambda batch: None,
        _maybe_bypass_torch_compile=bypass,
        _forward_step=forward,
        forward_pass_callable=None,
        _execute_logit_post_processors=Mock(),
        _restore_attention_dp_semantic_outputs=lambda batch, values: values,
        _live_row_word=live_row_word,
    )
    forward_inputs = SimpleNamespace(
        batch=batch,
        new_tensors_device=None,
        cache_indirection_buffer=None,
        gather_context_logits=True,
        enable_spec_decode=False,
        runtime_draft_len=0,
    )
    manager = SimpleNamespace(get_resource_manager=lambda kind: object())
    result = DecoderRunner._forward_decoder(runner, forward_inputs, manager, is_dummy=False)
    # A promoted final context yields one decode-sized row per request, so the
    # graph replays even when the head could project context logits eagerly.
    bounded = eligible and not promoted_final_context
    assert graphs.run.call_args.args[0] is (None if bounded else key)
    assert inputs.prepare_inputs.call_args.args[0] is (batch if bounded else graph_batch)
    assert inputs.prepare_inputs.call_args.args[7] is not bounded
    assert result["logits"] is outputs["logits"]
    bypass.assert_called_once_with(bypass=bounded)
    if bounded:
        forward.assert_called_once()
        replay.assert_not_called()
    else:
        replay.assert_called_once()
        forward.assert_not_called()
    if promoted_final_context and not bounded:
        inputs.record_promoted_iter_states.assert_called_once_with(batch)
    else:
        inputs.record_promoted_iter_states.assert_not_called()


@pytest.mark.cpu_only
def test_short_compact_prompt_logprobs_fail_only_their_request() -> None:
    """Rows that skip a reused KV prefix cannot be aligned, so the request fails."""
    from unittest.mock import Mock

    from tensorrt_llm.executor.base_worker import _maybe_wrap_response
    from tensorrt_llm.executor.utils import ErrorResponse

    def response(is_final: bool) -> SimpleNamespace:
        return SimpleNamespace(
            client_id=7,
            request_id=70,
            has_error=lambda: False,
            result=SimpleNamespace(
                is_final=is_final,
                context_logits=None,
                # One row for a 4-token prompt: a 2-token prefix was reused.
                context_prompt_logprob_rows=[torch.zeros(1, 2, dtype=torch.float64)],
                context_prompt_last_logprobs=torch.zeros(1, 8),
                get_result=lambda: SimpleNamespace(output_token_ids=[[5]]),
            ),
        )

    generation = SimpleNamespace(
        _streaming=False,
        _logprob_params=SimpleNamespace(
            prompt_logprobs=0, prompt_logprobs_simple_format=False, drop_context_logits=True
        ),
        _generation_request=SimpleNamespace(prompt_token_ids=[1, 2, 3, 4]),
        clear_logprob_params=Mock(),
    )
    worker = SimpleNamespace(
        _results={7: generation}, _refused_client_ids=set(), abort_request=Mock()
    )

    wrapped = _maybe_wrap_response(worker, response(is_final=False))

    assert isinstance(wrapped, ErrorResponse)
    assert "all 4 prompt tokens, got 2" in wrapped.error_msg
    worker.abort_request.assert_called_once_with(7)
    assert worker._refused_client_ids == {7}


def make_llm_request(explicit: bool, prompt_len: int = 10, vocab: int = 31) -> LlmRequest:
    return LlmRequest(
        request_id=1,
        max_new_tokens=4,
        input_tokens=[(7 * i) % vocab for i in range(prompt_len)],
        sampling_config=SamplingConfig(1),
        is_streaming=False,
        return_context_logits=True,
        context_logits_explicit=explicit,
        prompt_logprobs=2,
        return_logits_device_memory=False,
    )


def prefill_chunks(request: LlmRequest, logits: torch.Tensor, sizes: tuple[int, ...]) -> None:
    for size in sizes:
        request.context_chunk_size = size
        begin = request.context_current_position
        store_context_logits(request, logits[begin : begin + size])
        request.move_to_next_context_chunk()


@pytest.mark.cpu_only
@pytest.mark.parametrize("explicit", [True, False], ids=["context_logits", "prompt_logprobs_only"])
def test_recompute_stores_each_prompt_row_once(explicit: bool) -> None:
    """A recompute that replays the prefill stores no context row a second time."""
    prompt_len, vocab = 10, 31
    request = make_llm_request(explicit, prompt_len, vocab)
    logits = torch.randn(prompt_len + 2, vocab, generator=torch.Generator().manual_seed(5))
    # Prefill the prompt in three chunks, so the first pass is chunked too.
    prefill_chunks(request, logits, (4, 4, 2))
    result = request.py_result
    stored_logits = result.context_logits.clone() if explicit else None
    stored_logprob_rows = torch.cat(result.context_prompt_logprob_rows)
    stored_last_logprobs = result.context_prompt_last_logprobs
    for token in (3, 4):
        request.add_new_token(token, 0)

    request.reset_for_recompute(_UNBOUNDED_PAUSE_MAX_INPUT_LEN)
    assert request.py_result is result
    request.context_chunk_size = request.context_remaining_length
    assert request.context_chunk_size == prompt_len + 2

    store_context_logits(request, logits)

    if explicit:
        torch.testing.assert_close(result.context_logits, stored_logits, rtol=0, atol=0)
    else:
        assert result.context_logits is None
    torch.testing.assert_close(
        torch.cat(result.context_prompt_logprob_rows), stored_logprob_rows, rtol=0, atol=0
    )
    assert result.context_prompt_last_logprobs is stored_last_logprobs


@pytest.mark.cpu_only
@pytest.mark.parametrize("explicit", [True, False], ids=["context_logits", "prompt_logprobs_only"])
def test_recompute_mid_prefill_stores_each_prompt_row_once(explicit: bool) -> None:
    """A replay over partly stored rows stores the remaining prompt rows once and in order."""
    prompt_len, vocab = 10, 31
    logits = torch.randn(prompt_len, vocab, generator=torch.Generator().manual_seed(6))
    reference = make_llm_request(explicit, prompt_len, vocab)
    prefill_chunks(reference, logits, (prompt_len,))
    expected = reference.py_result

    request = make_llm_request(explicit, prompt_len, vocab)
    prefill_chunks(request, logits, (4,))
    result = request.py_result
    request.reset_for_recompute(_UNBOUNDED_PAUSE_MAX_INPUT_LEN)
    assert request.py_result is result
    assert request.context_remaining_length == prompt_len

    # The first replayed chunk overlaps the 4 stored rows.
    prefill_chunks(request, logits, (6, 4))

    if explicit:
        torch.testing.assert_close(result.context_logits, expected.context_logits, rtol=0, atol=0)
    else:
        assert result.context_logits is None
    torch.testing.assert_close(
        torch.cat(result.context_prompt_logprob_rows),
        torch.cat(expected.context_prompt_logprob_rows),
    )
    torch.testing.assert_close(
        result.context_prompt_last_logprobs, expected.context_prompt_last_logprobs
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("explicit", [True, False], ids=["context_logits", "prompt_logprobs_only"])
def test_recompute_eager_offset_reusable_and_straddling_chunk(explicit: bool) -> None:
    """Eager offset slicing with reusable scratch and a replay chunk straddling orig_prompt_len."""
    prompt_len, vocab = 10, 31
    logits = torch.randn(prompt_len + 3, vocab, generator=torch.Generator().manual_seed(7))
    reference = make_llm_request(explicit, prompt_len, vocab)
    prefill_chunks(reference, logits, (prompt_len,))
    expected = reference.py_result

    request = make_llm_request(explicit, prompt_len, vocab)
    # First pass stores 4 rows using reusable scratch that is overwritten immediately.
    request.context_chunk_size = 4
    scratch = logits[:4].clone()
    store_context_logits(request, scratch, offset=0, reusable=True)
    scratch.fill_(-999.0)
    request.move_to_next_context_chunk()

    # Finish prefill and generate 3 tokens so replay straddles orig_prompt_len.
    request.context_chunk_size = 6
    for off, size in ((0, 3), (3, 3)):
        scratch = logits[4 + off : 4 + off + size].clone()
        store_context_logits(request, scratch, offset=off, reusable=True)
        scratch.fill_(-999.0)
    request.move_to_next_context_chunk()
    for token in (5, 6, 7):
        request.add_new_token(token, 0)

    # Recompute with a chunk that straddles orig_prompt_len (6..13) via eager offsets.
    request.reset_for_recompute(_UNBOUNDED_PAUSE_MAX_INPUT_LEN)
    request.context_chunk_size = 6
    store_context_logits(request, logits[0:6].clone(), offset=0, reusable=True)
    request.move_to_next_context_chunk()
    request.context_chunk_size = 7
    store_context_logits(request, logits[6:13].clone(), offset=0, reusable=True)
    request.move_to_next_context_chunk()

    result = request.py_result
    if explicit:
        torch.testing.assert_close(result.context_logits, expected.context_logits, rtol=0, atol=0)
    else:
        assert result.context_logits is None
    torch.testing.assert_close(
        torch.cat(result.context_prompt_logprob_rows),
        torch.cat(expected.context_prompt_logprob_rows),
    )
    torch.testing.assert_close(
        result.context_prompt_last_logprobs, expected.context_prompt_last_logprobs
    )
