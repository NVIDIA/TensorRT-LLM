# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Context output storage, bounded projection and mixed-request row ownership."""

from types import SimpleNamespace
from typing import NoReturn

import pytest
import torch

from tensorrt_llm._torch.modules.context_logits import ContextLogitsWorkspace, context_logits_heads
from tensorrt_llm._torch.pyexecutor.context_logits_plan import ContextLogitsPlan
from tensorrt_llm._torch.pyexecutor.engine.runners.interface import PreparedInputs
from tensorrt_llm._torch.pyexecutor.llm_request import PyResult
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
    import tensorrt_llm.executor.logprobs as logprobs_mod

    # Streaming CUDA path: verify parity across dtypes, layouts, modes, and OOV targets.
    # Also verify bounded scratch memory before injecting an OOM for CPU fallback.
    generator = torch.Generator(device="cuda").manual_seed(42)
    vocab = 4099
    fp32_strided = (
        torch.randn((5, vocab + 7), device="cuda", dtype=torch.float32, generator=generator)[
            :, :vocab
        ]
        * 4096
    ).round() / 4096
    fp32_strided[1].zero_()
    fp32_strided[2, ::2] = float("-inf")
    fp32_strided[3].fill_(float("-inf"))
    fp32_strided[3, 0] = 0.0
    # Near-tie row: 1e-8 collapses to a tie after FP32 log_softmax normalization.
    fp32_near_tie = torch.zeros((1, vocab), device="cuda", dtype=torch.float32)
    fp32_near_tie[0, 1] = 1e-8
    tokens = [3, 10, 0, 0, 4098]
    oov_tokens = [vocab, -1, 1, vocab + 5, -7]
    bf16_contig = fp32_strided.to(torch.bfloat16).contiguous()
    bf16_norm = torch.log_softmax(fp32_strided, dim=-1).to(torch.bfloat16).contiguous()

    # Prevent silent CPU fallback from masking failures in the streaming CUDA checks.
    orig_cpu_fallback = logprobs_mod._reduce_prompt_logprobs_cpu_chunked

    def _forbid_cpu_fallback(*args: object, **kwargs: object) -> NoReturn:
        raise AssertionError("Unexpected CPU fallback during streaming CUDA prompt logprobs")

    monkeypatch.setattr(logprobs_mod, "_reduce_prompt_logprobs_cpu_chunked", _forbid_cpu_fallback)

    from tensorrt_llm._torch.pyexecutor.sampler.ops.triton import streaming_prompt_logprobs

    targets = torch.tensor(oov_tokens, device="cuda")
    for src, normalized in ((fp32_strided, False), (bf16_norm, True)):
        scores, ranks, *_ = streaming_prompt_logprobs(
            src, targets, normalized=normalized, compute_rank=False
        )
        assert ranks is None
        expected = logprobs_mod.reduce_prompt_logprobs(src, oov_tokens, 0, normalized=normalized)
        assert torch.isfinite(expected[2, 0])
        assert torch.equal(scores.cpu(), expected[:, 0])

    # Representative scenarios covering every distinct branch:
    # - strided fp32 raw + targets + top_k>0 (sliced torch.topk + multi-tile LSE)
    # - strided fp32 raw + OOV targets + top_k=0 (bounds-checked OOV -> -inf)
    # - contiguous bf16 raw + targets + top_k>0 (contiguous torch.topk + bf16 load)
    # - contiguous bf16 raw + targets + top_k=0 (pure streaming kernel)
    # - contiguous bf16 normalized + targets + top_k>0 (NORMALIZED=True skip-LSE path)
    # - contiguous bf16 normalized + no targets + top_k>0 (skip Triton launch entirely)
    # - fp32 near-tie raw + target + top_k=0 (preserve FP32 normalization ties in rank)
    cases = [
        (fp32_strided, tokens, 5, False),
        (fp32_strided, oov_tokens, 0, False),
        (bf16_contig, tokens, 5, False),
        (bf16_contig, tokens, 0, False),
        (bf16_norm, tokens, 5, True),
        (bf16_norm, None, 5, True),
        (fp32_near_tie, [0], 0, False),
    ]
    if hasattr(torch, "float8_e4m3fn"):
        fp8_norm = bf16_norm[:1].to(torch.float8_e4m3fn).contiguous()
        cases.append((fp8_norm, [vocab], 1, True))

    for src, token_arg, top_k, normalized in cases:
        actual = logprobs_mod.reduce_prompt_logprobs(src, token_arg, top_k, normalized=normalized)
        expected = logprobs_mod.reduce_prompt_logprobs(
            src.cpu(), token_arg, top_k, normalized=normalized
        )
        assert actual.shape == expected.shape
        col = 0
        if token_arg is not None:
            torch.testing.assert_close(actual[:, 0], expected[:, 0], atol=2e-6, rtol=1e-6)
            torch.testing.assert_close(actual[:, 1], expected[:, 1], atol=0, rtol=0)
            for row_idx, tok in enumerate(token_arg):
                if tok < 0 or tok >= src.shape[-1]:
                    assert actual[row_idx, 0].item() == float("-inf")
            col = 2
        if top_k > 0:
            top_vals = actual[:, col : col + top_k]
            top_ids = actual[:, col + top_k : col + 2 * top_k].to(torch.int64)
            torch.testing.assert_close(
                top_vals,
                expected[:, col : col + top_k],
                atol=2e-6,
                rtol=1e-6,
            )
            ref_logprobs = src.cpu().to(torch.float32)
            if not normalized:
                ref_logprobs = torch.nn.functional.log_softmax(ref_logprobs, dim=-1)
            assert (top_ids >= 0).all() and (top_ids < src.shape[-1]).all()
            for row_idx in range(top_ids.shape[0]):
                assert top_ids[row_idx].unique().numel() == top_k
            gathered = ref_logprobs.gather(1, top_ids).to(torch.float64)
            torch.testing.assert_close(top_vals, gathered, atol=2e-6, rtol=1e-6)

    # Row-strided 4096-row chunk with top_k=1 must slice torch.topk to bound scratch (< 32 MiB).
    large_strided = torch.randn(
        (4096, vocab + 7), device="cuda", dtype=torch.float32, generator=generator
    )[:, :vocab]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    strided_base = torch.cuda.memory_allocated()
    strided_out = logprobs_mod.reduce_prompt_logprobs(large_strided, None, 1)
    strided_peak = torch.cuda.max_memory_allocated() - strided_base
    assert strided_out.shape == (4096, 2)
    assert strided_peak < 32 * 1024 * 1024, f"Unexpected strided topk scratch: {strided_peak} bytes"
    del large_strided, strided_out

    # One row beyond the 16 MiB FP32 CPU fallback chunk (17 * 262144 * 4B = 17 MiB).
    # Values on a 2**-12 grid stay distinct after FP32 normalization, so ranks do not
    # depend on the log-sum's last bits.
    logits = (torch.randn(17, 262144, device="cuda", generator=generator) * 4096).round() / 4096
    oom_tokens = [11 + 7 * index for index in range(17)]
    # Verify streaming path does not materialize a [rows, vocab] FP32 buffer
    # (which would exceed 16 MiB for this tensor; streaming scratch is < 1 MiB).
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    streaming_out = logprobs_mod.reduce_prompt_logprobs(logits, oom_tokens, 0)
    peak_delta = torch.cuda.max_memory_allocated() - base
    assert streaming_out.shape == (17, 2)
    assert peak_delta < 4 * 1024 * 1024, f"Unexpected scratch memory: {peak_delta} bytes"

    # Restore CPU fallback before the intentional OOM recovery tests.
    monkeypatch.setattr(logprobs_mod, "_reduce_prompt_logprobs_cpu_chunked", orig_cpu_fallback)

    original = torch.nn.functional.log_softmax
    cpu_oom_logprobs = original(logits.cpu(), dim=-1)
    oom_target_idx = torch.tensor(oom_tokens, dtype=torch.int64).unsqueeze(1)
    expected_oom_vals = cpu_oom_logprobs.gather(1, oom_target_idx).squeeze(1)
    expected_oom_ranks = (cpu_oom_logprobs > expected_oom_vals.unsqueeze(1)).sum(dim=1) + 1
    torch.testing.assert_close(
        streaming_out[:, 0], expected_oom_vals.to(torch.float64), atol=2e-6, rtol=1e-6
    )
    torch.testing.assert_close(
        streaming_out[:, 1], expected_oom_ranks.to(torch.float64), atol=0, rtol=0
    )
    expected_oom = expected_oom_vals.tolist()
    cuda_calls = []
    cpu_calls = []

    def fail_cuda_streaming(chunk: torch.Tensor, *args: object, **kwargs: object) -> NoReturn:
        cuda_calls.append((chunk.device.type, chunk.shape[0]))
        raise torch.OutOfMemoryError("injected reduction allocation failure")

    def record_cpu_log_softmax(
        input: torch.Tensor, *args: object, **kwargs: object
    ) -> torch.Tensor:
        cpu_calls.append((input.device.type, input.shape[0]))
        return original(input, *args, **kwargs)

    orig_cuda_streaming = logprobs_mod._reduce_prompt_logprobs_cuda_streaming
    monkeypatch.setattr(logprobs_mod, "_reduce_prompt_logprobs_cuda_streaming", fail_cuda_streaming)
    monkeypatch.setattr(torch.nn.functional, "log_softmax", record_cpu_log_softmax)
    result = compute_prompt_logprobs(0, logits, oom_tokens, True)
    assert cuda_calls == [("cuda", 17)]
    assert cpu_calls == [("cpu", 16), ("cpu", 1)]
    assert_logprobs_equal(result.prompt, expected_oom)

    # Cross the 4096-row CUDA chunk boundary: first chunk succeeds on CUDA, second OOMs to CPU.
    chunked_logits = torch.randn(4097, 3, device="cuda", generator=generator)
    chunked_tokens = [i % 3 for i in range(4097)]
    chunked_cuda_sizes: list[int] = []

    def fail_second_chunk(chunk: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        chunked_cuda_sizes.append(chunk.shape[0])
        if len(chunked_cuda_sizes) == 2:
            raise torch.OutOfMemoryError("injected second-chunk OOM")
        return orig_cuda_streaming(chunk, *args, **kwargs)

    monkeypatch.setattr(logprobs_mod, "_reduce_prompt_logprobs_cuda_streaming", fail_second_chunk)
    monkeypatch.setattr(torch.nn.functional, "log_softmax", original)
    mixed_actual = logprobs_mod.reduce_prompt_logprobs(chunked_logits, chunked_tokens, 1)
    mixed_expected = logprobs_mod.reduce_prompt_logprobs(chunked_logits.cpu(), chunked_tokens, 1)
    assert chunked_cuda_sizes == [4096, 1]
    torch.testing.assert_close(mixed_actual, mixed_expected, atol=2e-6, rtol=1e-6)

    chunked_cuda_sizes.clear()
    simple = logprobs_mod.reduce_prompt_logprobs(chunked_logits, chunked_tokens, 0, simple=True)
    assert chunked_cuda_sizes == [4096, 1]
    torch.testing.assert_close(simple, mixed_expected[:, :1], atol=2e-6, rtol=1e-6)


@pytest.mark.cpu_only
def test_simple_prompt_logprobs_include_the_generated_token() -> None:
    from tensorrt_llm._torch.pyexecutor.context_logits_plan import store_context_logits
    from tensorrt_llm.executor.base_worker import _compute_pytorch_prompt_logprobs

    request = make_request(3, 4, full=False, k=0, simple=True)
    logits = torch.eye(4)[1:]
    store_context_logits(request, logits)
    result = request.py_result
    assert torch.cat(result.context_prompt_logprob_rows).shape == (2, 1)
    response = SimpleNamespace(
        result=SimpleNamespace(
            context_logits=None,
            context_prompt_logprob_rows=result.context_prompt_logprob_rows,
            context_prompt_last_logprobs=result.context_prompt_last_logprobs,
            get_result=lambda: SimpleNamespace(output_token_ids=[[3]]),
        )
    )
    generation = SimpleNamespace(
        _streaming=False,
        _logprob_params=SimpleNamespace(prompt_logprobs=0, prompt_logprobs_simple_format=True),
        _generation_request=SimpleNamespace(prompt_token_ids=request.get_tokens(0)),
    )
    actual = _compute_pytorch_prompt_logprobs(generation, response)
    assert actual is not None
    assert actual.prompt == logits.log_softmax(-1).diagonal(offset=1).tolist()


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
        cuda_graph_runner=None,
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
        _trtllm_gen_jit_warmup=False,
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
