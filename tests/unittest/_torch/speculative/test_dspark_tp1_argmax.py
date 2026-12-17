# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Full-vocabulary BF16 Markov feedback with no distributed collective."""

from __future__ import annotations

import math
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.models import modeling_dspark
from tensorrt_llm._torch.models.modeling_dspark import CompactTPArgmax
from tensorrt_llm._torch.models.modeling_speculative import VanillaMarkov, markov_prev_embeddings
from tensorrt_llm._torch.modules.embedding import LMHead
from tensorrt_llm._torch.modules.linear import TensorParallelMode
from tensorrt_llm._torch.modules.mxfp8_draft_head import quantize_mxfp8_rows

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _capture(call):
    # Initialize GEMM, CuTe kernels and derived weights before graph capture.
    for _ in range(3):
        call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.graph(graph, stream=stream):
        output = call()
    torch.cuda.synchronize()
    return graph, output


# An FP32 lm_head_output_dtype: the chain proposes from the BF16-rounded logits.
@pytest.mark.parametrize("output_dtype", (None, torch.float32), ids=("bf16_logits", "fp32_logits"))
def test_full_vocab_five_step_chain_and_changed_input_graph(monkeypatch, output_dtype):
    # The chain on the BF16 head, without its MXFP8 copy.
    monkeypatch.setattr(CompactTPArgmax, "_fp8_head_logits", lambda *args: None)
    device = torch.device("cuda", torch.cuda.current_device())
    batch, vocab, block, hidden, markov_rank = 32, 129280, 5, 5120, 256
    with torch.inference_mode():
        head = LMHead(vocab, hidden, dtype=torch.bfloat16, output_dtype=output_dtype).to(device)
        markov = VanillaMarkov(vocab_size=vocab, markov_rank=markov_rank).to(device)
        local_generator = torch.Generator(device=device).manual_seed(
            14236 + torch.cuda.current_device()
        )
        head.weight.copy_(
            torch.randn(
                head.weight.shape, device=device, dtype=torch.bfloat16, generator=local_generator
            )
            / math.sqrt(hidden)
        )
        # Replicate checkpoint BF16 values in the original FP32 parameter storage.
        shared_generator = torch.Generator(device=device).manual_seed(35719)
        for parameter in (markov.markov_w1.weight, markov.markov_w2.weight):
            parameter.copy_(
                torch.randn(
                    parameter.shape, device=device, dtype=torch.bfloat16, generator=shared_generator
                )
                / 16
            )
        normalized = torch.randn(
            (batch, block, hidden), device=device, dtype=torch.bfloat16, generator=shared_generator
        )
        bonus = torch.arange(batch, device=device, dtype=torch.int64) % vocab
        state = CompactTPArgmax()

        def compact():
            result = state.try_propose(
                head,
                markov,
                normalized,
                bonus,
                block_size=block,
                temperature=0.0,
                return_logits=False,
            )
            assert result is not None
            return result

        def full_vocab_bf16_reference():
            base = head.apply_linear(normalized, head.bias).to(torch.bfloat16)
            previous, sampled = bonus, []
            for step in range(block):
                bias = F.linear(markov_prev_embeddings(previous, state._w1), state._w2)
                corrected = base[:, step].float() + bias.float()
                previous = corrected[:, :vocab].argmax(dim=-1)
                sampled.append(previous)
            return torch.stack(sampled, dim=1)

        def forbidden_collective(*args, **kwargs):
            raise AssertionError("The full-vocabulary TP1 path must not call a collective")

        # Guard eager execution and capture, including every dependent Markov
        # step. LMHead.apply_linear does no communication.
        with patch.object(modeling_dspark, "allgather", forbidden_collective):
            assert torch.equal(compact(), full_vocab_bf16_reference())
            compact_graph, compact_output = _capture(compact)
        for iteration in range(4):
            normalized.copy_(
                torch.randn(
                    normalized.shape,
                    device=device,
                    dtype=torch.bfloat16,
                    generator=shared_generator,
                )
            )
            # Exercise the original invalid-anchor-to-zero rule without host reads in capture.
            bonus.copy_((torch.arange(batch, device=device) + iteration) % vocab)
            if iteration == 1:
                bonus[0] = -1
            elif iteration == 2:
                bonus[0] = vocab
            compact_graph.replay()
            assert torch.equal(compact_output, full_vocab_bf16_reference())


def test_fp8_head_feeds_the_chain_its_mxfp8_logits():
    """The base logits come from an MXFP8 copy of the head (E4M3 values, one power-of-two scale
    per 32 inputs) through FlashInfer's MXFP8 GEMM on MXFP8 activations, and the copy stays within
    E4M3 rounding of the BF16 weights."""
    import flashinfer

    from tensorrt_llm._torch.custom_ops.torch_custom_ops import (
        IS_FLASHINFER_MXFP8_CUTE_DSL_AVAILABLE,
    )

    if not IS_FLASHINFER_MXFP8_CUTE_DSL_AVAILABLE or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("The MXFP8 draft head needs FlashInfer's CuTe DSL MXFP8 GEMM on SM100/SM103")
    device = torch.device("cuda", torch.cuda.current_device())
    vocab, block, hidden, markov_rank, batch = 129280, 5, 5120, 256, 4
    with torch.inference_mode():
        head = LMHead(vocab, hidden, dtype=torch.bfloat16).to(device)
        markov = VanillaMarkov(vocab_size=vocab, markov_rank=markov_rank).to(device)
        generator = torch.Generator(device=device).manual_seed(4711)
        head.weight.copy_(
            torch.randn(head.weight.shape, device=device, dtype=torch.bfloat16, generator=generator)
            / math.sqrt(hidden)
        )
        for parameter in (markov.markov_w1.weight, markov.markov_w2.weight):
            parameter.copy_(
                torch.randn(
                    parameter.shape, device=device, dtype=torch.bfloat16, generator=generator
                )
                / 16
            )
        normalized = torch.randn(
            (batch, block, hidden), device=device, dtype=torch.bfloat16, generator=generator
        )
        bonus = torch.arange(batch, device=device, dtype=torch.int64)
        state = CompactTPArgmax()

        def compact():
            result = state.try_propose(
                head,
                markov,
                normalized,
                bonus,
                block_size=block,
                temperature=0.0,
                return_logits=False,
            )
            assert result is not None
            return result

        def fp8_reference():
            _, values, swizzled = state._head_fp8
            act, act_scale = torch.ops.trtllm.mxfp8_quantize(normalized.reshape(-1, hidden), True)
            base = flashinfer.mm_mxfp8(
                act,
                values.t(),
                act_scale,
                swizzled,
                out_dtype=torch.bfloat16,
                use_8x4_sf_layout=False,
                backend="cute-dsl",
            )
            base = base.view(batch, block, -1)
            previous, sampled = bonus, []
            for step in range(block):
                bias = F.linear(markov_prev_embeddings(previous, state._w1), state._w2)
                previous = (base[:, step].float() + bias.float())[:, :vocab].argmax(dim=-1)
                sampled.append(previous)
            return torch.stack(sampled, dim=1)

        assert torch.equal(compact(), fp8_reference())
        _, values, _ = state._head_fp8
        # E4M3 rounding: 2^-4 relative for normal values, half a subnormal step of the block scale.
        for rows in (slice(0, 2048), slice(vocab - 2048, vocab)):
            _, scales = quantize_mxfp8_rows(head.weight[rows])
            weight = head.weight[rows].float().view(2048, hidden // 32, 32)
            scale = torch.exp2(scales.float() - 127)[..., None]
            dequantized = values[rows].float().view(2048, hidden // 32, 32) * scale
            bound = torch.maximum(weight.abs() * 2.0**-4, scale * 2.0**-10)
            assert bool(((dequantized - weight).abs() <= bound).all())


@pytest.mark.parametrize("use_fp8", [False, True], ids=["bf16_k1", "mxfp8_k1"])
def test_single_step_fused_add_base_argmax_and_graph(monkeypatch, use_fp8):
    """Single-step (K=1) full-vocab CompactTPArgmax fuses base + bias argmax in the GEMM epilogue."""
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

    if not IS_CUTLASS_DSL_AVAILABLE:
        pytest.skip("Fused Blackwell persistent GEMM add-base argmax requires CuTe DSL")
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("Fused Blackwell persistent GEMM add-base argmax requires SM100/SM103")
    if use_fp8:
        from tensorrt_llm._torch.custom_ops.torch_custom_ops import (
            IS_FLASHINFER_MXFP8_CUTE_DSL_AVAILABLE,
        )

        if not IS_FLASHINFER_MXFP8_CUTE_DSL_AVAILABLE:
            pytest.skip("MXFP8 draft head requires FlashInfer CuTe DSL")
    device = torch.device("cuda", torch.cuda.current_device())
    batch, vocab, block, hidden, markov_rank = 32, 8192, 1, 1024, 128
    with torch.inference_mode():
        head = LMHead(vocab, hidden, dtype=torch.bfloat16).to(device)
        markov = VanillaMarkov(vocab_size=vocab, markov_rank=markov_rank).to(device)
        gen = torch.Generator(device=device).manual_seed(9101 + int(use_fp8))
        head.weight.copy_(
            torch.randn(head.weight.shape, device=device, dtype=torch.bfloat16, generator=gen)
            / math.sqrt(hidden)
        )
        for parameter in (markov.markov_w1.weight, markov.markov_w2.weight):
            parameter.copy_(
                torch.randn(parameter.shape, device=device, dtype=torch.bfloat16, generator=gen)
                / 16
            )
        normalized = torch.randn(
            (batch, block, hidden), device=device, dtype=torch.bfloat16, generator=gen
        )
        bonus = torch.arange(batch, device=device, dtype=torch.int64) % vocab
        state = CompactTPArgmax()
        state.prepare(head, markov)
        if not use_fp8:
            state._head_fp8 = None
            monkeypatch.setattr(CompactTPArgmax, "_prepare_weights", lambda *args: None)

        from tensorrt_llm._torch.kernels.blackwell import argmax_epilogue

        launcher_name = "mxfp8_head_argmax_add_base" if use_fp8 else "bf16_head_argmax_add_base"
        real_launcher = getattr(argmax_epilogue, launcher_name)
        fused_calls = []

        def tracked_launcher(*args, **kwargs):
            fused_calls.append(torch.cuda.is_current_stream_capturing())
            return real_launcher(*args, **kwargs)

        monkeypatch.setattr(argmax_epilogue, launcher_name, tracked_launcher)

        def run():
            out = state.try_propose(
                head,
                markov,
                normalized,
                bonus,
                block_size=block,
                temperature=0.0,
                return_logits=False,
            )
            assert out is not None
            return out

        def ref():
            if use_fp8:
                base = state._fp8_head_logits(head, normalized)
                assert base is not None
                base = base[:, 0]
            else:
                base = head.apply_linear(normalized.reshape(-1, hidden), None).to(torch.bfloat16)
            bias = F.linear(markov_prev_embeddings(bonus, state._w1), state._w2)
            return (base.float() + bias.float())[:, :vocab].argmax(dim=-1).unsqueeze(1)

        assert torch.equal(run(), ref())
        assert False in fused_calls
        graph, graph_out = _capture(run)
        assert True in fused_calls
        normalized.copy_(
            torch.randn(normalized.shape, device=device, dtype=torch.bfloat16, generator=gen)
        )
        bonus.copy_((torch.arange(batch, device=device) + 7) % vocab)
        graph.replay()
        assert torch.equal(graph_out, ref())

        if use_fp8:
            # Unready capture fallback must check readiness before calling mxfp8_quantize so no
            # unused quantize kernel is recorded into the CUDA graph.
            state._fp8_head_logits(head, normalized)
            orig_quant = torch.ops.trtllm.mxfp8_quantize
            quant_calls = 0

            def _count_quant(*args, **kwargs):
                nonlocal quant_calls
                if torch.cuda.is_current_stream_capturing():
                    quant_calls += 1
                return orig_quant(*args, **kwargs)

            monkeypatch.setattr(argmax_epilogue, "is_mxfp8_argmax_ready", lambda *a, **kw: False)
            monkeypatch.setattr(torch.ops.trtllm, "mxfp8_quantize", _count_quant)
            fb_graph, fb_out = _capture(run)
            assert quant_calls == 1
            fb_graph.replay()
            assert torch.equal(fb_out, ref())


def test_vocab_shard_draft_head_streams_bf16_activations(monkeypatch):
    """A vocabulary shard of the draft head at decode rows, streamed against BF16 activations, lands
    closer to the dequantized reference than the W8A8 GEMM; a CUDA-graph replay equals eager."""
    from tensorrt_llm._torch.custom_ops.torch_custom_ops import (
        IS_FLASHINFER_MXFP8_CUTE_DSL_AVAILABLE,
    )
    from tensorrt_llm.mapping import Mapping

    if not IS_FLASHINFER_MXFP8_CUTE_DSL_AVAILABLE or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("The MXFP8 draft head needs SM100/SM103 with the CuTe DSL")
    device = torch.device("cuda", torch.cuda.current_device())
    rows, vocab, hidden, markov_rank = 5, 129280, 5120, 256
    with torch.inference_mode():
        head = LMHead(
            vocab,
            hidden,
            dtype=torch.bfloat16,
            mapping=Mapping(world_size=8, tp_size=8, rank=3),
            tensor_parallel_mode=TensorParallelMode.COLUMN,
            gather_output=True,
            reduce_output=False,
        ).to(device)
        markov = VanillaMarkov(vocab_size=vocab, markov_rank=markov_rank).to(device)
        generator = torch.Generator(device=device).manual_seed(4712)
        head.weight.copy_(
            torch.randn(head.weight.shape, device=device, dtype=torch.bfloat16, generator=generator)
            / math.sqrt(hidden)
        )
        normalized = torch.randn(
            (1, rows, hidden), device=device, dtype=torch.bfloat16, generator=generator
        )
        state = CompactTPArgmax()
        state._prepare_weights(head, markov)
        _, values, _ = state._head_fp8
        scales = state._head_fp8_linear_scales
        assert scales is not None
        stream = state._fp8_head_logits(head, normalized)
        with monkeypatch.context() as patched:
            # Rows above the GEMV's limit take the W8A8 GEMM.
            patched.setattr(modeling_dspark, "_HEAD_STREAM_MAX_ROWS", 0)
            w8a8 = state._fp8_head_logits(head, normalized)

        weight = values.float().view(values.shape[0], hidden // 32, 32)
        weight = (weight * torch.exp2(scales.float() - 127)[..., None]).view(
            values.shape[0], hidden
        )
        reference = normalized.reshape(rows, hidden).double() @ weight.double().t()
        reference = reference.view(1, rows, -1)
        # BF16 output rounding plus FP32 sums over 5120 exact products.
        bound = reference.abs() * 2.0**-8 + 1e-3
        assert bool(((stream.double() - reference).abs() <= bound).all())
        assert (stream.double() - reference).abs().mean() < (w8a8.double() - reference).abs().mean()

        graph, captured = _capture(lambda: state._fp8_head_logits(head, normalized))
        normalized.copy_(
            torch.randn(normalized.shape, device=device, dtype=torch.bfloat16, generator=generator)
        )
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured, state._fp8_head_logits(head, normalized))
