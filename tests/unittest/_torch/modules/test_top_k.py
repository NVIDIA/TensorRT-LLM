# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the reusable sparse index-selection Top-K module."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from tensorrt_llm._torch.modules.top_k import _CUTE_DSL_PREFILL_COPY_BITS, TopK, TopKImplementation


def test_prefill_torch_masks_dirty_scores_and_pads_output() -> None:
    scores = torch.tensor(
        [
            [1000.0, 9.0, 8.0, 7.0, 1000.0, 1000.0],
            [1000.0, 1000.0, 3.0, 1000.0, 1000.0, 1000.0],
            [1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0],
        ]
    )
    row_starts = torch.tensor([1, 2, 4], dtype=torch.int32)
    row_ends = torch.tensor([4, 3, 4], dtype=torch.int32)
    output = torch.full((3, 4), 77, dtype=torch.int32)

    result = TopK(4, prefill_implementation=TopKImplementation.TORCH)(
        scores,
        output,
        is_prefill=True,
        row_starts=row_starts,
        row_ends=row_ends,
    )

    assert result is output
    assert output.tolist() == [[0, 1, 2, -1], [0, -1, -1, -1], [-1, -1, -1, -1]]


def test_decode_torch_uses_scan_lengths() -> None:
    scores = torch.tensor(
        [
            [1.0, 2.0, 3.0, 1000.0, 1000.0, 1000.0],
            [1.0, 2.0, 3.0, 4.0, 1000.0, 1000.0],
        ]
    )
    logical_lengths = torch.tensor([16], dtype=torch.int32)
    scan_lengths = torch.tensor([3], dtype=torch.int32)
    output = torch.full((2, 4), 77, dtype=torch.int32)

    result = TopK(
        4,
        decode_implementation=TopKImplementation.TORCH,
        compress_ratio=4,
    )(
        scores,
        output,
        is_prefill=False,
        sequence_lengths=logical_lengths,
        scan_lengths=scan_lengths,
        next_n=2,
    )

    assert result is output
    assert output.tolist() == [[1, 0, -1, -1], [2, 1, 0, -1]]


def test_cute_dsl_radix_preserves_compressed_mtp_fallback(monkeypatch) -> None:
    cute_dsl = Mock()
    trtllm = Mock()
    monkeypatch.setattr(torch.ops.trtllm, "cute_dsl_indexer_topk_decode", cute_dsl)
    monkeypatch.setattr(torch.ops.trtllm, "indexer_topk_decode", trtllm)

    top_k = TopK(
        2,
        decode_implementation=TopKImplementation.CUTE_DSL_RADIX,
        compress_ratio=4,
    )
    logical_lengths = torch.tensor([16], dtype=torch.int32)
    scan_lengths = torch.tensor([4], dtype=torch.int32)

    scores = torch.randn(1, 4)
    output = torch.empty(1, 2, dtype=torch.int32)
    top_k(
        scores,
        output,
        is_prefill=False,
        sequence_lengths=logical_lengths,
        scan_lengths=scan_lengths,
        next_n=1,
    )
    cute_dsl.assert_called_once_with(scores, scan_lengths, output, 2, 1)
    trtllm.assert_not_called()

    cute_dsl.reset_mock()
    scores = torch.randn(2, 4)
    output = torch.empty(2, 2, dtype=torch.int32)
    radix_indices = torch.empty(2, 10, 2, dtype=torch.int32)
    radix_values = torch.empty(2, 10, 2)
    top_k(
        scores,
        output,
        is_prefill=False,
        sequence_lengths=logical_lengths,
        scan_lengths=scan_lengths,
        next_n=2,
        radix_aux_indices=radix_indices,
        radix_aux_logits=radix_values,
    )
    cute_dsl.assert_not_called()
    trtllm.assert_called_once()
    runtime_call = trtllm.call_args
    assert runtime_call.args[0] is scores
    assert runtime_call.args[1] is logical_lengths
    assert runtime_call.args[2] is output
    assert runtime_call.args[3:] == (2, 2)
    assert runtime_call.kwargs["compress_ratio"] == 4
    assert runtime_call.kwargs["radix_aux_indices"].data_ptr() == radix_indices.data_ptr()
    assert runtime_call.kwargs["radix_aux_logits"].data_ptr() == radix_values.data_ptr()


@pytest.mark.parametrize("implementation", list(TopKImplementation))
def test_ragged_decode_preserves_caller_radix_workspace(monkeypatch, implementation) -> None:
    radix = Mock()
    fallback_log = Mock()
    monkeypatch.setattr("tensorrt_llm._torch.modules.top_k.logger.info_once", fallback_log)
    monkeypatch.setattr(torch.ops.trtllm, "indexer_topk_decode", radix)
    scores = torch.randn(3, 16)
    output = torch.empty(3, 2, dtype=torch.int32)
    logical = torch.tensor([16, 12], dtype=torch.int32)
    scan = torch.tensor([4, 3], dtype=torch.int32)
    row_kv_lens = torch.tensor([15, 16, 12], dtype=torch.int32)
    indices = torch.empty(3, 10, 2, dtype=torch.int32)
    values = torch.empty(3, 10, 2)
    result = TopK(2, decode_implementation=implementation, compress_ratio=4)(
        scores,
        output,
        is_prefill=False,
        sequence_lengths=logical,
        scan_lengths=scan,
        row_kv_lens=row_kv_lens,
        next_n=2,
        radix_aux_indices=indices,
        radix_aux_logits=values,
    )
    assert result is output
    radix.assert_called_once()
    call = radix.call_args
    assert call.kwargs["radix_aux_indices"].data_ptr() == indices.data_ptr()
    assert call.kwargs["radix_aux_logits"].data_ptr() == values.data_ptr()
    assert call.kwargs["row_kv_lens"] is row_kv_lens
    assert (call.kwargs["row_kv_lens"] // 4).tolist() == [3, 4, 3]
    if implementation == TopKImplementation.CUDA_RADIX:
        fallback_log.assert_not_called()
    else:
        fallback_log.assert_called_once_with(
            "Ragged per-row KV lengths require CUDA radix decode Top-K; "
            f"using it instead of {implementation.value}.",
            key="ragged_decode_radix_fallback",
        )


@pytest.mark.parametrize("ragged", [False, True])
@pytest.mark.parametrize("compiled", [False, True])
def test_indexer_topk_decode_fake_accepts_optional_row_kv_lens(
    ragged: bool, compiled: bool
) -> None:
    """Uniform and ragged decode must bind the fake in eager and compiled calls."""
    decode = torch.ops.trtllm.indexer_topk_decode
    if compiled:
        decode = torch.compile(decode, backend="eager", fullgraph=True)
    with FakeTensorMode():
        scores = torch.empty(3, 16)
        lengths = torch.empty(2, dtype=torch.int32)
        output = torch.empty(3, 2, dtype=torch.int32)
        row_kv_lens = torch.empty(3, dtype=torch.int32) if ragged else None
        result = decode(
            scores,
            lengths,
            output,
            1,
            2,
            compress_ratio=4,
            radix_aux_indices=torch.empty(3, 10, 2, dtype=torch.int32),
            radix_aux_logits=torch.empty(3, 10, 2),
            row_kv_lens=row_kv_lens,
        )
    assert result is None
    assert output.shape == (3, 2) and output.dtype == torch.int32


@pytest.mark.parametrize("implementation", list(TopKImplementation))
def test_compiled_ragged_decode_uses_radix_without_logging(monkeypatch, implementation) -> None:
    """Fallback logging must not introduce a graph break during fake propagation."""
    fallback_log = Mock()
    monkeypatch.setattr("tensorrt_llm._torch.modules.top_k.logger.info_once", fallback_log)
    module = torch.compile(
        TopK(2, decode_implementation=implementation, compress_ratio=4),
        backend="eager",
        fullgraph=True,
    )
    with FakeTensorMode():
        output = torch.empty(3, 2, dtype=torch.int32)
        result = module(
            torch.empty(3, 16),
            output,
            is_prefill=False,
            sequence_lengths=torch.empty(2, dtype=torch.int32),
            scan_lengths=torch.empty(2, dtype=torch.int32),
            row_kv_lens=torch.empty(3, dtype=torch.int32),
            next_n=2,
            radix_aux_indices=torch.empty(3, 10, 2, dtype=torch.int32),
            radix_aux_logits=torch.empty(3, 10, 2),
        )
    assert result is output
    fallback_log.assert_not_called()


def test_gvr_uses_caller_prior_state(monkeypatch) -> None:
    gvr = Mock()
    monkeypatch.setattr(torch.ops.trtllm, "cute_dsl_gvr_topk_decode", gvr)
    top_k = TopK(
        2,
        decode_implementation=TopKImplementation.CUTE_DSL_GVR,
        compress_ratio=4,
        gvr_self_sampling=False,
    )
    scores = torch.randn(1, 8)
    logical_lengths = torch.tensor([32], dtype=torch.int32)
    scan_lengths = torch.tensor([8], dtype=torch.int32)
    output = torch.empty(1, 2, dtype=torch.int32)
    prior_indices = torch.zeros(1, 2, dtype=torch.int32)
    gvr.side_effect = lambda *args, **kwargs: output.copy_(torch.tensor([[5, 3]]))

    top_k(
        scores,
        output,
        is_prefill=False,
        sequence_lengths=logical_lengths,
        scan_lengths=scan_lengths,
        next_n=1,
        max_seq_len=16,
        gvr_ext_kwargs={"gvr_prior_indices": prior_indices},
    )

    args, kwargs = gvr.call_args
    assert args[0] is scores
    assert args[1] is prior_indices
    assert args[2] is logical_lengths
    assert args[3] is output
    assert args[4] == 2
    assert kwargs == {
        "next_n": 1,
        "compress_ratio": 4,
        "max_seq_len": 16,
        "order_row": None,
    }
    assert prior_indices.tolist() == [[0, 0]]


def test_gvr_uses_caller_prepared_row_order(monkeypatch) -> None:
    gvr = Mock(side_effect=lambda *args, **kwargs: args[3].zero_())
    monkeypatch.setattr(torch.ops.trtllm, "cute_dsl_gvr_topk_decode", gvr)
    top_k = TopK(
        2,
        decode_implementation=TopKImplementation.CUTE_DSL_GVR,
        gvr_self_sampling=False,
    )
    next_n = 2
    lengths = torch.tensor([4, 1, 8, 2], dtype=torch.int32)
    row_order = torch.tensor([2, 0, 3, 1], dtype=torch.int32)

    top_k(
        torch.randn(lengths.shape[0] * next_n, 8),
        torch.empty(lengths.shape[0] * next_n, 2, dtype=torch.int32),
        is_prefill=False,
        sequence_lengths=lengths,
        scan_lengths=lengths,
        next_n=next_n,
        max_seq_len=8,
        gvr_ext_kwargs={
            "gvr_prior_indices": torch.zeros(lengths.shape[0], 2, dtype=torch.int32),
            "gvr_row_order": row_order,
        },
    )

    assert gvr.call_args.kwargs["order_row"] is row_order


def _install_fake_selfsampling_runner(monkeypatch) -> Mock:
    """Replace the lazily imported self-sampling varlen entries with Mocks (every launcher
    compiled); return the runner Mock."""
    runner = Mock()
    monkeypatch.setitem(
        sys.modules,
        "tensorrt_llm._torch.kernels.blackwell.top_k",
        SimpleNamespace(
            selfsampling_topk_run_varlen=runner,
            selfsampling_topk_varlen_ready=Mock(return_value=True),
        ),
    )
    return runner


def _gvr_v2_device() -> bool:
    """Hopper or datacenter Blackwell: the devices the self-sampling GVR engine runs on."""
    return torch.cuda.is_available() and torch.cuda.get_device_capability() in (
        (9, 0),
        (10, 0),
        (10, 3),
    )


def _run_gvr_v2_decode(top_k: TopK, out_width: int = 2) -> None:
    scores = torch.randn(1, 8)  # satisfies the V2 hardware-format gate
    top_k(
        scores,
        torch.empty(1, out_width, dtype=torch.int32),
        is_prefill=False,
        sequence_lengths=torch.tensor([32], dtype=torch.int32),
        scan_lengths=torch.tensor([8], dtype=torch.int32),
        next_n=1,
        max_seq_len=16,
    )


def test_gvr_v2_decode_is_hint_free(monkeypatch) -> None:
    runner = _install_fake_selfsampling_runner(monkeypatch)
    top_k = TopK(
        2,
        decode_implementation=TopKImplementation.CUTE_DSL_GVR,
        compress_ratio=4,
    )

    _run_gvr_v2_decode(top_k)

    args, kwargs = runner.call_args
    assert len(args) == 3
    assert args[0].shape == (1, 8)
    assert args[1].tolist() == [32]
    assert args[2].shape == (1, 2)
    assert kwargs == {"next_n": 1, "compress_ratio": 4, "max_seq_len": 64}
    assert not top_k.needs_gvr_prior


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("padded_rows", [False, True])
def test_gvr_v2_decode_preserves_native_input(monkeypatch, dtype, padded_rows) -> None:
    """Aligned FP32, BF16 and FP16 decode scores reach the self-sampling runner as the caller's
    tensor, without a copy or a cast."""
    runner = _install_fake_selfsampling_runner(monkeypatch)
    decode = Mock()
    monkeypatch.setattr(torch.ops.trtllm, "indexer_topk_decode", decode)
    top_k = TopK(2, decode_implementation=TopKImplementation.CUTE_DSL_GVR)
    # Multirow views use the aligned arena stride, even for an odd logical
    # width. A single row must have an aligned logical width as well.
    width = 12 if dtype == torch.float32 else 16
    scores = (
        torch.randn(2, 16, dtype=dtype)[:, :13]
        if padded_rows
        else torch.randn(1, width, dtype=dtype)
    )
    lengths = torch.full((scores.shape[0],), scores.shape[1], dtype=torch.int32)
    output = torch.empty(scores.shape[0], 2, dtype=torch.int32)

    result = top_k(
        scores,
        output,
        is_prefill=False,
        sequence_lengths=lengths,
        scan_lengths=lengths,
        max_seq_len=scores.shape[1],
    )

    assert result is output
    runner.assert_called_once()
    assert runner.call_args.args[0] is scores
    assert runner.call_args.args[1] is lengths
    assert runner.call_args.args[2] is output
    assert runner.call_args.kwargs == {
        "next_n": 1,
        "compress_ratio": 1,
        "max_seq_len": scores.shape[1],
    }
    decode.assert_not_called()


def test_gvr_v2_decode_forwards_deterministic_kwargs(monkeypatch) -> None:
    runner = _install_fake_selfsampling_runner(monkeypatch)
    top_k = TopK(
        2,
        decode_implementation=TopKImplementation.CUTE_DSL_GVR,
        compress_ratio=4,
        gvr_deterministic=True,
        gvr_sorting="ascending",
    )

    _run_gvr_v2_decode(top_k)

    _, kwargs = runner.call_args
    assert kwargs == {
        "next_n": 1,
        "compress_ratio": 4,
        "max_seq_len": 64,
        "deterministic": True,
        "sorting": "ascending",
    }


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_gvr_v2_decode_deterministic_16bit_widens_to_fp32(monkeypatch, dtype) -> None:
    """Deterministic decode widens 16-bit scores to an aligned FP32 copy for the FP32-only
    deterministic engine and forwards the deterministic options."""
    runner = _install_fake_selfsampling_runner(monkeypatch)
    decode = Mock()
    monkeypatch.setattr(torch.ops.trtllm, "indexer_topk_decode", decode)
    top_k = TopK(
        2,
        decode_implementation=TopKImplementation.CUTE_DSL_GVR,
        gvr_deterministic=True,
        gvr_sorting="ascending",
    )
    # an aligned 16-bit arena view with an odd logical width (multirow stride 24, wider than the
    # float4-rounded width)
    scores = torch.randn(2, 24, dtype=dtype)[:, :13]
    lengths = torch.full((2,), 13, dtype=torch.int32)
    output = torch.empty(2, 2, dtype=torch.int32)

    result = top_k(
        scores,
        output,
        is_prefill=False,
        sequence_lengths=lengths,
        scan_lengths=lengths,
        max_seq_len=13,
    )

    assert result is output
    decode.assert_not_called()
    args, kwargs = runner.call_args
    widened = args[0]
    # the deterministic engine is fp32-only: an exact fp32 view with the source row stride,
    # which the launcher key includes
    assert widened.dtype == torch.float32
    assert widened.shape == scores.shape
    assert widened.stride(1) == 1 and widened.stride(0) == scores.stride(0)
    assert widened.data_ptr() % 16 == 0
    assert torch.equal(widened, scores.float())
    assert args[1] is lengths and args[2] is output
    assert kwargs == {
        "next_n": 1,
        "compress_ratio": 1,
        "max_seq_len": 13,
        "deterministic": True,
        "sorting": "ascending",
    }


def test_gvr_v2_decode_deterministic_16bit_capture_checks_fp32_engine(monkeypatch) -> None:
    """Under capture, the readiness check of a deterministic 16-bit decode looks up the FP32
    launcher that runs the widened scores, at the source row stride (the one warmup compiles)."""
    runner = _install_fake_selfsampling_runner(monkeypatch)
    fake = sys.modules["tensorrt_llm._torch.kernels.blackwell.top_k"]
    monkeypatch.setattr(TopK, "_decode_capturing", staticmethod(lambda scores: True))
    top_k = TopK(
        2,
        decode_implementation=TopKImplementation.CUTE_DSL_GVR,
        compress_ratio=4,
        gvr_deterministic=True,
    )
    scores = torch.randn(2, 264, dtype=torch.bfloat16)[:, :250]
    lengths = torch.full((2,), 1000, dtype=torch.int32)
    output = torch.empty(2, 2, dtype=torch.int32)

    top_k(
        scores,
        output,
        is_prefill=False,
        sequence_lengths=lengths,
        scan_lengths=lengths,
        max_seq_len=250,
    )

    (ready_scores, ready_output), ready_kwargs = fake.selfsampling_topk_varlen_ready.call_args
    assert ready_scores.dtype == torch.float32 and ready_scores.stride(0) == 264
    assert ready_output is output
    assert ready_kwargs == {
        "next_n": 1,
        "compress_ratio": 4,
        "max_seq_len": 1000,
        "deterministic": True,
    }
    assert runner.call_args.args[0] is ready_scores


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_gvr_v2_decode_capture_uncompiled_uses_radix(monkeypatch, dtype) -> None:
    """Under CUDA graph capture a decode launcher missed by warmup must not JIT; the exact
    radix decode is captured instead, 16-bit scores on its native 16-bit entry."""
    runner = _install_fake_selfsampling_runner(monkeypatch)
    fake = sys.modules["tensorrt_llm._torch.kernels.blackwell.top_k"]
    fake.selfsampling_topk_varlen_ready = Mock(return_value=False)
    decode = Mock()
    monkeypatch.setattr(torch.ops.trtllm, "indexer_topk_decode", decode)
    monkeypatch.setattr(TopK, "_decode_capturing", staticmethod(lambda scores: True))
    top_k = TopK(2, decode_implementation=TopKImplementation.CUTE_DSL_GVR)
    scores = torch.randn(2, 16, dtype=dtype)
    lengths = torch.full((2,), 16, dtype=torch.int32)
    output = torch.empty(2, 2, dtype=torch.int32)

    top_k(
        scores,
        output,
        is_prefill=False,
        sequence_lengths=lengths,
        scan_lengths=lengths,
        max_seq_len=16,
        radix_aux_indices=torch.empty(2, 10, 2, dtype=torch.int32),
        radix_aux_logits=torch.empty(2, 10, 2),
    )

    runner.assert_not_called()
    fake.selfsampling_topk_varlen_ready.assert_called_once_with(
        scores, output, next_n=1, compress_ratio=1, max_seq_len=16
    )
    args, kwargs = decode.call_args
    assert args[0] is scores and args[1] is lengths and args[2] is output
    assert args[3:] == (1, 2)
    # the split-work scratch serves the FP32 entry only
    assert (kwargs["radix_aux_indices"] is not None) == (dtype == torch.float32)


def test_gvr_v2_decode_capture_compiled_uses_engine(monkeypatch) -> None:
    runner = _install_fake_selfsampling_runner(monkeypatch)
    monkeypatch.setattr(TopK, "_decode_capturing", staticmethod(lambda scores: True))
    top_k = TopK(2, decode_implementation=TopKImplementation.CUTE_DSL_GVR, compress_ratio=4)

    _run_gvr_v2_decode(top_k)

    runner.assert_called_once()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("reason", ["capture_uncompiled", "base"])
def test_gvr_v2_decode_wide_16bit_radix_fallback_widens_to_fp32(monkeypatch, reason, dtype) -> None:
    """The 16-bit CUDA radix decode entry has no split-work tier, so 16-bit rows of 200,000 or
    more columns that take the radix fallback arrive as an exact FP32 copy with the caller's
    split-work scratch."""
    runner = _install_fake_selfsampling_runner(monkeypatch)
    decode = Mock()
    monkeypatch.setattr(torch.ops.trtllm, "indexer_topk_decode", decode)
    if reason == "capture_uncompiled":
        fake = sys.modules["tensorrt_llm._torch.kernels.blackwell.top_k"]
        fake.selfsampling_topk_varlen_ready = Mock(return_value=False)
        monkeypatch.setattr(TopK, "_decode_capturing", staticmethod(lambda scores: True))
        scores = torch.randn(1, 200_000, dtype=dtype)
    else:
        scores = torch.randn(1, 200_008, dtype=dtype)[:, 1:]  # unaligned base
    top_k = TopK(2, decode_implementation=TopKImplementation.CUTE_DSL_GVR)
    lengths = torch.full((1,), scores.shape[1], dtype=torch.int32)
    output = torch.empty(1, 2, dtype=torch.int32)

    top_k(
        scores,
        output,
        is_prefill=False,
        sequence_lengths=lengths,
        scan_lengths=lengths,
        max_seq_len=scores.shape[1],
        radix_aux_indices=torch.empty(1, 10, 2, dtype=torch.int32),
        radix_aux_logits=torch.empty(1, 10, 2),
    )

    runner.assert_not_called()
    args, kwargs = decode.call_args
    assert args[0].dtype == torch.float32 and torch.equal(args[0], scores.float())
    assert args[1] is lengths and args[2] is output
    assert kwargs["radix_aux_indices"] is not None and kwargs["radix_aux_logits"] is not None


@pytest.mark.skipif(not _gvr_v2_device(), reason="requires SM90, SM100 or SM103")
def test_gvr_v2_decode_deterministic_16bit_capture_replays_fp32_warmup() -> None:
    """A deterministic BF16 decode captured on a padded arena view runs the FP32 launcher that
    warmup compiled at the arena row stride, with the eager engine's indices and order."""
    from tensorrt_llm._torch.kernels.blackwell.top_k import (
        gvr_topk_decode_self_sampling_host as host,
    )

    rows, width, stride, k, cr = 4, 2000, 2048, 512, 4
    host.warmup_varlen(
        k,
        width * cr,
        compress_ratio=cr,
        num_rows_list=(rows,),
        row_stride=stride,
        deterministic=True,
    )
    arena = torch.randn(rows, stride, device="cuda").round().to(torch.bfloat16)
    scores = arena[:, :width]
    lengths = torch.full((rows,), width * cr, dtype=torch.int32, device="cuda")
    output = torch.full((rows, k), -7, dtype=torch.int32, device="cuda")
    top_k = TopK(
        k,
        decode_implementation=TopKImplementation.CUTE_DSL_GVR,
        compress_ratio=cr,
        gvr_deterministic=True,
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        top_k(
            scores,
            output,
            is_prefill=False,
            sequence_lengths=lengths,
            scan_lengths=lengths,
            max_seq_len=width,
        )
    graph.replay()
    expected = torch.full_like(output, -7)
    host.run_varlen(
        arena.float()[:, :width],
        lengths,
        expected,
        compress_ratio=cr,
        max_seq_len=width * cr,
        deterministic=True,
    )
    torch.cuda.synchronize()
    assert torch.equal(output, expected)


@pytest.mark.skipif(not _gvr_v2_device(), reason="requires SM90, SM100 or SM103")
def test_gvr_v2_decode_16bit_capture_without_warmup_uses_radix(monkeypatch) -> None:
    """A BF16 decode captured without a 16-bit warmup runs the CUDA radix decode in the graph
    instead of raising, and replays exact."""
    from tensorrt_llm._torch.kernels.blackwell.top_k import (
        gvr_topk_decode_self_sampling_host as host,
    )

    monkeypatch.setattr(host, "_VARLEN_CACHE_BF16", {})
    rows, width, stride, k = 3, 3000, 3008, 512
    scores = torch.randn(rows, stride, device="cuda").to(torch.bfloat16)[:, :width]
    lengths = torch.full((rows,), width, dtype=torch.int32, device="cuda")
    output = torch.full((rows, k), -7, dtype=torch.int32, device="cuda")
    top_k = TopK(k, decode_implementation=TopKImplementation.CUTE_DSL_GVR)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        top_k(
            scores,
            output,
            is_prefill=False,
            sequence_lengths=lengths,
            scan_lengths=lengths,
            max_seq_len=width,
        )
    assert host._VARLEN_CACHE_BF16 == {}
    graph.replay()
    torch.cuda.synchronize()
    # range check before the gather: a bad index must fail here, not as a device-side assert
    assert int(output.min()) >= 0 and int(output.max()) < width
    expected = torch.topk(scores.float(), k, dim=1).values.sort(dim=1).values
    actual = scores.float().gather(1, output.long()).sort(dim=1).values
    assert torch.equal(actual, expected)


def test_gvr_v2_hardware_gate_falls_back_without_prior(monkeypatch) -> None:
    runner = _install_fake_selfsampling_runner(monkeypatch)
    decode = Mock()
    monkeypatch.setattr(torch.ops.trtllm, "indexer_topk_decode", decode)
    top_k = TopK(
        2,
        decode_implementation=TopKImplementation.CUTE_DSL_GVR,
        compress_ratio=4,
    )
    scores = torch.randn(1, 8, dtype=torch.float64)  # dtype gate miss
    lengths = torch.tensor([32], dtype=torch.int32)
    output = torch.empty(1, 2, dtype=torch.int32)

    top_k(
        scores,
        output,
        is_prefill=False,
        sequence_lengths=lengths,
        scan_lengths=torch.tensor([8], dtype=torch.int32),
        max_seq_len=16,
    )

    runner.assert_not_called()
    decode.assert_called_once_with(
        scores,
        lengths,
        output,
        1,
        2,
        compress_ratio=4,
        radix_aux_indices=None,
        radix_aux_logits=None,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("layout", ["row_stride", "inner_stride", "base", "single_row_width"])
def test_gvr_v2_16bit_unaligned_layout_falls_back(monkeypatch, layout, dtype) -> None:
    """16-bit scores that break the 16-byte load layout (row stride or single-row width not a
    multiple of 8, strided columns, unaligned base) fall back to indexer_topk_decode."""
    runner = _install_fake_selfsampling_runner(monkeypatch)
    decode = Mock()
    monkeypatch.setattr(torch.ops.trtllm, "indexer_topk_decode", decode)
    top_k = TopK(2, decode_implementation=TopKImplementation.CUTE_DSL_GVR)
    if layout == "row_stride":
        scores = torch.randn(2, 12, dtype=dtype)
    elif layout == "inner_stride":
        scores = torch.randn(2, 16, dtype=dtype)[:, ::2]
    elif layout == "base":
        scores = torch.randn(2, 16, dtype=dtype)[:, 1:9]
    else:
        scores = torch.randn(1, 16, dtype=dtype)[:, :12]
    lengths = torch.full((scores.shape[0],), scores.shape[1], dtype=torch.int32)
    output = torch.empty(scores.shape[0], 2, dtype=torch.int32)

    top_k(
        scores,
        output,
        is_prefill=False,
        sequence_lengths=lengths,
        scan_lengths=lengths,
        max_seq_len=scores.shape[1],
    )

    runner.assert_not_called()
    decode.assert_called_once_with(
        scores,
        lengths,
        output,
        1,
        2,
        compress_ratio=1,
        radix_aux_indices=None,
        radix_aux_logits=None,
    )


def test_gvr_v2_decode_rejects_output_width_mismatch(monkeypatch) -> None:
    """Hint-free k derives from the output width; a scratch wider than
    top_k must be rejected before launch, not silently become the k."""
    runner = _install_fake_selfsampling_runner(monkeypatch)
    top_k = TopK(
        2,
        decode_implementation=TopKImplementation.CUTE_DSL_GVR,
        compress_ratio=4,
    )
    with pytest.raises(AssertionError):
        _run_gvr_v2_decode(top_k, out_width=3)

    runner.assert_not_called()


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
        ),
    ],
)
def test_update_gvr_prior_from_prefill_uses_last_request_rows(device) -> None:
    top_k = TopK(
        2,
        decode_implementation=TopKImplementation.CUTE_DSL_GVR,
        gvr_self_sampling=False,
    )
    prefill_indices = torch.tensor([[0, 1], [2, 3], [4, 5]], dtype=torch.int32, device=device)
    prior_indices = torch.zeros(3, 2, dtype=torch.int32, device=device)

    # Production passes the device seq_lens twin so the row gather stays async.
    top_k.update_gvr_prior_from_prefill(
        prefill_indices,
        torch.tensor([2, 1], dtype=torch.int32, device=device),
        prior_indices,
        request_offset=1,
    )

    assert prior_indices.tolist() == [[0, 0], [2, 3], [4, 5]]
    assert top_k.needs_gvr_prior


def test_gvr_v2_does_not_update_prior_from_prefill() -> None:
    top_k = TopK(2, decode_implementation=TopKImplementation.CUTE_DSL_GVR)
    prior_indices = torch.zeros(1, 2, dtype=torch.int32)

    top_k.update_gvr_prior_from_prefill(
        torch.tensor([[4, 5]], dtype=torch.int32),
        torch.tensor([1], dtype=torch.int32),
        prior_indices,
    )

    assert prior_indices.tolist() == [[0, 0]]
    assert not top_k.needs_gvr_prior


def test_needs_gvr_prior_follows_two_level_dispatch() -> None:
    assert not TopK(2, decode_implementation=TopKImplementation.CUTE_DSL_GVR).needs_gvr_prior
    assert TopK(
        2,
        decode_implementation=TopKImplementation.CUTE_DSL_GVR,
        gvr_self_sampling=False,
    ).needs_gvr_prior
    assert not TopK(2).needs_gvr_prior


def test_cuda_radix_defaults_dispatch_to_cpp(monkeypatch) -> None:
    decode = Mock()
    monkeypatch.setattr(torch.ops.trtllm, "indexer_topk_decode", decode)
    top_k = TopK(1)
    scores = torch.randn(1, 8)
    lengths = torch.tensor([8], dtype=torch.int32)
    output = torch.empty((1, 1), dtype=torch.int32)
    radix_indices = torch.empty(1, 10, 1, dtype=torch.int32)
    radix_values = torch.empty(1, 10, 1)
    result = top_k(
        scores,
        output,
        is_prefill=False,
        sequence_lengths=lengths,
        scan_lengths=lengths,
        radix_aux_indices=radix_indices,
        radix_aux_logits=radix_values,
    )

    assert top_k.prefill_implementation == TopKImplementation.CUDA_RADIX
    assert top_k.decode_implementation == TopKImplementation.CUDA_RADIX
    assert result is output
    decode.assert_called_once()
    runtime_call = decode.call_args
    assert runtime_call.args[0] is scores
    assert runtime_call.args[1] is lengths
    assert runtime_call.args[2] is output
    assert runtime_call.args[3:] == (1, 1)
    assert runtime_call.kwargs["compress_ratio"] == 1
    assert runtime_call.kwargs["radix_aux_indices"].data_ptr() == radix_indices.data_ptr()
    assert runtime_call.kwargs["radix_aux_logits"].data_ptr() == radix_values.data_ptr()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_graph_workspace_isolated_from_eager_growth(monkeypatch) -> None:
    """Caller-owned graph scratch must survive unrelated eager execution."""
    device = torch.device("cuda", torch.cuda.current_device())
    num_columns = 32_768
    top_k = 8
    top_k_module = TopK(top_k, decode_implementation=TopKImplementation.CUDA_RADIX)
    static_scores = torch.randn(1, num_columns, device=device)
    static_lengths = torch.full((1,), num_columns, dtype=torch.int32, device=device)
    static_output = torch.empty(1, top_k, dtype=torch.int32, device=device)

    graph_indices = torch.empty(1, 10, top_k, dtype=torch.int32, device=device)
    graph_values = torch.empty(1, 10, top_k, device=device)
    graph_pointer = graph_indices.data_ptr()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        top_k_module(
            static_scores,
            static_output,
            is_prefill=False,
            sequence_lengths=static_lengths,
            scan_lengths=static_lengths,
            radix_aux_indices=graph_indices,
            radix_aux_logits=graph_values,
        )

    eager_scores = torch.randn(2, num_columns, device=device)
    eager_lengths = torch.full((2,), num_columns, dtype=torch.int32, device=device)
    eager_output = torch.empty(2, top_k, dtype=torch.int32, device=device)
    top_k_module(
        eager_scores,
        eager_output,
        is_prefill=False,
        sequence_lengths=eager_lengths,
        scan_lengths=eager_lengths,
        radix_aux_indices=torch.empty(2, 10, top_k, dtype=torch.int32, device=device),
        radix_aux_logits=torch.empty(2, 10, top_k, device=device),
    )

    assert graph_indices.data_ptr() == graph_pointer
    graph.replay()
    torch.cuda.synchronize()
    expected = torch.topk(static_scores, top_k, dim=-1).values.sort(dim=-1).values
    actual = static_scores.gather(1, static_output.long()).sort(dim=-1).values
    torch.testing.assert_close(actual, expected)


def test_cute_dsl_prefill_dispatches_to_blackwell_kernel(monkeypatch) -> None:
    prefill = Mock()
    # The op is registered only when CUTLASS DSL is available, so patch
    # without requiring a pre-existing attribute.
    monkeypatch.setattr(
        torch.ops.trtllm,
        "cute_dsl_indexer_topk_prefill_blackwell",
        prefill,
        raising=False,
    )
    top_k = TopK(1, prefill_implementation=TopKImplementation.CUTE_DSL_RADIX)
    scores = torch.ones(1, 1)
    output = torch.empty(1, 1, dtype=torch.int32)
    row_starts = torch.zeros(1, dtype=torch.int32)
    row_ends = torch.ones(1, dtype=torch.int32)

    result = top_k(
        scores,
        output,
        is_prefill=True,
        row_starts=row_starts,
        row_ends=row_ends,
    )

    assert result is output
    prefill.assert_called_once_with(
        scores,
        row_starts,
        row_ends,
        output,
        1,
        _CUTE_DSL_PREFILL_COPY_BITS,
    )


def test_gvr_emission_reset_parks_reused_slots(monkeypatch) -> None:
    """Cold-started rows must carry non-finite lines.

    Slot turnover under continuous batching can hand a request another
    request's emission state. Exactness never rides on the lines - the
    consumer admits on the counts the emitter measures for the current
    query - but a reset row must park onto the stock path rather than
    inherit finite thresholds, so the closed loop restarts cleanly.
    """
    gvr = Mock(side_effect=lambda *args, **kwargs: args[3].zero_())
    monkeypatch.setattr(torch.ops.trtllm, "cute_dsl_gvr_topk_decode", gvr)
    top_k = TopK(2, decode_implementation=TopKImplementation.CUTE_DSL_GVR)
    prior_indices = torch.zeros(4, 2, dtype=torch.int32)

    top_k.prepare_gvr_emission(4, 1 << 17, 148, prior_indices)
    state = top_k._gvr_emission_state
    # emulate a warmed closed loop: every slot carries finite lines
    state.xstate[:, 0] = 1.0
    state.seed_row[:, :3] = torch.tensor([1.0, 2.0, 3.0])

    top_k.reset_gvr_emission_rows(slice(1, 3))
    top_k.prepare_gvr_emission(4, 1 << 17, 148, prior_indices)

    lines = state.seed_row[:, 0]
    assert torch.isinf(lines[1:3]).all(), "reset rows must park on non-finite lines"
    assert torch.isfinite(lines[0]) and torch.isfinite(lines[3]), (
        "untouched slots must keep their closed-loop state"
    )


def _install_fake_prefill_runner(monkeypatch) -> Mock:
    """Stub both self-sampling entries (a test may exercise decode and prefill
    through the same lazily imported module); return the prefill Mock."""
    prefill = Mock()
    monkeypatch.setitem(
        sys.modules,
        "tensorrt_llm._torch.kernels.blackwell.top_k",
        SimpleNamespace(
            selfsampling_topk_run_varlen=Mock(),
            selfsampling_topk_varlen_ready=Mock(return_value=True),
            selfsampling_topk_run_prefill=prefill,
            selfsampling_topk_prefill_ready=Mock(return_value=True),
        ),
    )
    return prefill


def _prefill_call(top_k: TopK, scores: torch.Tensor, out_width: int = 2):
    rows = scores.shape[0]
    row_starts = torch.zeros(rows, dtype=torch.int32)
    row_ends = torch.full((rows,), scores.shape[1], dtype=torch.int32)
    output = torch.full((rows, out_width), -1, dtype=torch.int32)
    top_k(
        scores,
        output,
        is_prefill=True,
        row_starts=row_starts,
        row_ends=row_ends,
    )
    return row_starts, row_ends, output


def test_gvr_v2_prefill_routes_to_selfsampling_runner(monkeypatch) -> None:
    runner = _install_fake_prefill_runner(monkeypatch)
    top_k = TopK(
        2,
        prefill_implementation=TopKImplementation.CUTE_DSL_GVR,
        compress_ratio=4,
    )
    scores = torch.randn(3, 8)  # fp32, stride(0)=8 %4==0, contiguous -> gate ok
    row_starts, row_ends, output = _prefill_call(top_k, scores)

    runner.assert_called_once()
    args, kwargs = runner.call_args
    assert args[0] is scores and args[1] is row_starts and args[2] is row_ends
    assert args[3] is output
    assert kwargs == {}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("padded_rows", [False, True])
def test_gvr_v2_prefill_preserves_native_input(monkeypatch, dtype, padded_rows) -> None:
    """Aligned FP32, BF16 and FP16 prefill scores reach the self-sampling runner as the caller's
    tensor, without a copy or a cast."""
    runner = _install_fake_prefill_runner(monkeypatch)
    radix = Mock()
    monkeypatch.setattr(torch.ops.trtllm, "indexer_topk_prefill", radix)
    top_k = TopK(8, prefill_implementation=TopKImplementation.CUTE_DSL_GVR)
    # the row stride must be a multiple of 16 bytes; the logical width may be odd
    scores = (
        torch.randn(3, 16, dtype=dtype)[:, :13] if padded_rows else torch.randn(3, 16, dtype=dtype)
    )

    row_starts, row_ends, output = _prefill_call(top_k, scores, out_width=8)

    runner.assert_called_once()
    args, kwargs = runner.call_args
    assert args[0] is scores and args[1] is row_starts and args[2] is row_ends
    assert args[3] is output
    assert kwargs == {}
    radix.assert_not_called()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("layout", ["aligned", "row_stride", "inner_stride", "base"])
def test_gvr_v2_prefill_deterministic_16bit_widens_to_fp32(monkeypatch, layout, dtype) -> None:
    """Deterministic prefill widens 16-bit scores, aligned or not, to an aligned FP32 copy for
    the FP32-only deterministic engine and forwards the deterministic options."""
    runner = _install_fake_prefill_runner(monkeypatch)
    radix = Mock()
    monkeypatch.setattr(torch.ops.trtllm, "indexer_topk_prefill", radix)
    top_k = TopK(
        2,
        prefill_implementation=TopKImplementation.CUTE_DSL_GVR,
        gvr_deterministic=True,
        gvr_sorting="ascending",
    )
    if layout == "aligned":
        scores = torch.randn(3, 16, dtype=dtype)[:, :13]
    elif layout == "row_stride":
        scores = torch.randn(3, 12, dtype=dtype)
    elif layout == "inner_stride":
        scores = torch.randn(3, 32, dtype=dtype)[:, ::2]
    else:
        scores = torch.randn(3, 16, dtype=dtype)[:, 1:13]

    row_starts, row_ends, output = _prefill_call(top_k, scores)

    radix.assert_not_called()
    args, kwargs = runner.call_args
    widened = args[0]
    assert widened.dtype == torch.float32
    assert widened.shape == scores.shape
    assert widened.stride(1) == 1 and widened.stride(0) % 4 == 0
    assert widened.data_ptr() % 16 == 0
    assert torch.equal(widened, scores.float())
    assert args[1] is row_starts and args[2] is row_ends and args[3] is output
    assert kwargs == {"deterministic": True, "sorting": "ascending"}


def test_gvr_v2_prefill_deterministic_16bit_capture_checks_fp32_engine(monkeypatch) -> None:
    """Under capture, the readiness check of a deterministic 16-bit prefill looks up the FP32
    engine that runs the widened scores (the one warmup compiles)."""
    runner = _install_fake_prefill_runner(monkeypatch)
    fake = sys.modules["tensorrt_llm._torch.kernels.blackwell.top_k"]
    monkeypatch.setattr(TopK, "_prefill_capturing", staticmethod(lambda scores: True))
    top_k = TopK(2, prefill_implementation=TopKImplementation.CUTE_DSL_GVR, gvr_deterministic=True)

    _, _, output = _prefill_call(top_k, torch.randn(3, 8, dtype=torch.bfloat16))

    (ready_scores, ready_output), ready_kwargs = fake.selfsampling_topk_prefill_ready.call_args
    assert ready_scores.dtype == torch.float32 and ready_output is output
    assert ready_kwargs == {"deterministic": True}
    assert runner.call_args.args[0] is ready_scores


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "reason",
    [
        "row_stride",
        "inner_stride",
        "base",
        "short_rows",
        "small_k",
        "temporal",
        "capture_uncompiled",
    ],
)
def test_gvr_v2_prefill_16bit_radix_fallbacks_widen_to_fp32(monkeypatch, reason, dtype) -> None:
    """16-bit prefill scores that do not run the engine (a layout that breaks the 16-byte loads,
    rows no wider than K, K < 8, temporal GVR, an engine not compiled under capture) take the
    CUDA radix prefill, which reads an exact FP32 copy."""
    runner = _install_fake_prefill_runner(monkeypatch)
    radix = Mock()
    monkeypatch.setattr(torch.ops.trtllm, "indexer_topk_prefill", radix)
    if reason == "capture_uncompiled":
        fake = sys.modules["tensorrt_llm._torch.kernels.blackwell.top_k"]
        fake.selfsampling_topk_prefill_ready = Mock(return_value=False)
        monkeypatch.setattr(TopK, "_prefill_capturing", staticmethod(lambda scores: True))
    k = 4 if reason == "small_k" else 8
    top_k = TopK(
        k,
        prefill_implementation=TopKImplementation.CUTE_DSL_GVR,
        gvr_self_sampling=reason != "temporal",
    )
    if reason == "row_stride":
        scores = torch.randn(2, 12, dtype=dtype)
    elif reason == "inner_stride":
        scores = torch.randn(2, 32, dtype=dtype)[:, ::2]
    elif reason == "base":
        scores = torch.randn(2, 32, dtype=dtype)[:, 1:17]
    elif reason == "short_rows":
        scores = torch.randn(2, 8, dtype=dtype)
    else:
        scores = torch.randn(2, 16, dtype=dtype)

    row_starts, row_ends, output = _prefill_call(top_k, scores, out_width=k)

    runner.assert_not_called()
    radix.assert_called_once()
    widened, *rest = radix.call_args.args
    assert widened.dtype == torch.float32 and torch.equal(widened, scores.float())
    assert rest[0] is row_starts and rest[1] is row_ends and rest[2] is output and rest[3] == k


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_cuda_radix_prefill_reads_fp32_scores(monkeypatch, dtype) -> None:
    """The CUDA radix prefill kernel reads FP32 only: FP32 scores pass through, 16-bit scores
    arrive as an exact FP32 copy."""
    radix = Mock()
    monkeypatch.setattr(torch.ops.trtllm, "indexer_topk_prefill", radix)
    scores = torch.randn(3, 8, dtype=dtype)

    _prefill_call(TopK(2), scores)

    passed = radix.call_args.args[0]
    if dtype == torch.float32:
        assert passed is scores
    else:
        assert passed.dtype == torch.float32 and torch.equal(passed, scores.float())


def test_gvr_v2_prefill_format_gate_falls_back_to_radix(monkeypatch) -> None:
    runner = _install_fake_prefill_runner(monkeypatch)
    radix = Mock()
    monkeypatch.setattr(torch.ops.trtllm, "indexer_topk_prefill", radix)
    top_k = TopK(
        2,
        prefill_implementation=TopKImplementation.CUTE_DSL_GVR,
        compress_ratio=4,
    )
    scores = torch.randn(3, 8, dtype=torch.float64)  # dtype gate miss
    row_starts, row_ends, output = _prefill_call(top_k, scores)

    runner.assert_not_called()
    radix.assert_called_once_with(scores, row_starts, row_ends, output, 2)


def test_gvr_v2_prefill_odd_stride_falls_back_to_radix(monkeypatch) -> None:
    runner = _install_fake_prefill_runner(monkeypatch)
    radix = Mock()
    monkeypatch.setattr(torch.ops.trtllm, "indexer_topk_prefill", radix)
    top_k = TopK(2, prefill_implementation=TopKImplementation.CUTE_DSL_GVR)
    scores = torch.randn(3, 6)  # stride(0)=6, 6 % 4 != 0 -> gate miss

    _prefill_call(top_k, scores)

    runner.assert_not_called()
    radix.assert_called_once()


def test_gvr_v2_prefill_all_short_uses_radix(monkeypatch) -> None:
    """scores.shape[1] <= top_k: every row is short, so the exact radix
    identity/-1 path runs (no logits read) with no fallthrough warning."""
    runner = _install_fake_prefill_runner(monkeypatch)
    radix = Mock()
    monkeypatch.setattr(torch.ops.trtllm, "indexer_topk_prefill", radix)
    top_k = TopK(4, prefill_implementation=TopKImplementation.CUTE_DSL_GVR)
    scores = torch.randn(3, 4)  # shape[1] == top_k

    _prefill_call(top_k, scores, out_width=4)

    runner.assert_not_called()
    radix.assert_called_once()


def test_gvr_v2_prefill_temporal_mode_uses_radix(monkeypatch) -> None:
    """CUTE_DSL_GVR + gvr_self_sampling=False has no prefill engine -> radix."""
    runner = _install_fake_prefill_runner(monkeypatch)
    radix = Mock()
    monkeypatch.setattr(torch.ops.trtllm, "indexer_topk_prefill", radix)
    top_k = TopK(
        2,
        prefill_implementation=TopKImplementation.CUTE_DSL_GVR,
        gvr_self_sampling=False,
    )
    scores = torch.randn(3, 8)

    _prefill_call(top_k, scores)

    runner.assert_not_called()
    radix.assert_called_once()


def test_gvr_v2_prefill_rejects_output_width_mismatch(monkeypatch) -> None:
    runner = _install_fake_prefill_runner(monkeypatch)
    top_k = TopK(2, prefill_implementation=TopKImplementation.CUTE_DSL_GVR)
    scores = torch.randn(3, 8)
    with pytest.raises(AssertionError):
        _prefill_call(top_k, scores, out_width=3)
    runner.assert_not_called()


def test_gvr_v2_prefill_capture_uncompiled_uses_radix(monkeypatch) -> None:
    """Under CUDA graph capture an engine missed by warmup must not JIT; the
    exact radix path is captured instead."""
    runner = _install_fake_prefill_runner(monkeypatch)
    fake = sys.modules["tensorrt_llm._torch.kernels.blackwell.top_k"]
    fake.selfsampling_topk_prefill_ready = Mock(return_value=False)
    radix = Mock()
    monkeypatch.setattr(torch.ops.trtllm, "indexer_topk_prefill", radix)
    monkeypatch.setattr(TopK, "_prefill_capturing", staticmethod(lambda scores: True))
    top_k = TopK(2, prefill_implementation=TopKImplementation.CUTE_DSL_GVR)
    scores = torch.randn(3, 8)

    row_starts, row_ends, output = _prefill_call(top_k, scores)

    runner.assert_not_called()
    fake.selfsampling_topk_prefill_ready.assert_called_once_with(scores, output)
    radix.assert_called_once_with(scores, row_starts, row_ends, output, 2)


def test_gvr_v2_prefill_capture_compiled_uses_engine(monkeypatch) -> None:
    runner = _install_fake_prefill_runner(monkeypatch)
    monkeypatch.setattr(TopK, "_prefill_capturing", staticmethod(lambda scores: True))
    top_k = TopK(2, prefill_implementation=TopKImplementation.CUTE_DSL_GVR)

    _prefill_call(top_k, torch.randn(3, 8))

    runner.assert_called_once()


def test_gvr_v2_decode_forwards_remap_and_capture_fallback(monkeypatch) -> None:
    """Forward gvr_remap to run_varlen and fall back cleanly to bare GVR or radix under capture."""
    runner = _install_fake_selfsampling_runner(monkeypatch)
    fake = sys.modules["tensorrt_llm._torch.kernels.blackwell.top_k"]
    decode = Mock()
    monkeypatch.setattr(torch.ops.trtllm, "indexer_topk_decode", decode)
    top_k = TopK(
        2,
        decode_implementation=TopKImplementation.CUTE_DSL_GVR,
        gvr_deterministic=True,
        gvr_sorting="ascending",
    )
    scores = torch.randn(2, 16)
    lengths = torch.full((2,), 16, dtype=torch.int32)
    output = torch.empty(2, 2, dtype=torch.int32)
    remap = {
        "req_id": torch.zeros(2, dtype=torch.int32),
        "block_table": torch.zeros(2, 1, dtype=torch.int32),
        "block_size": 64,
        "stride_factor": 128,
        "layer_id": 0,
        "fused_only": True,
        "done": False,
    }

    # Eager mode forwards remap directly and never probes varlen_ready.
    ready_spy = Mock(return_value=True)
    fake.selfsampling_topk_varlen_ready = ready_spy
    remap["done"] = True
    top_k(
        scores,
        output,
        is_prefill=False,
        sequence_lengths=lengths,
        scan_lengths=lengths,
        max_seq_len=16,
        gvr_ext_kwargs={"gvr_remap": remap},
    )
    assert runner.call_args.kwargs["remap"] is remap
    assert remap["done"] is False
    assert "adaptive_split" not in runner.call_args.kwargs
    ready_spy.assert_not_called()
    decode.assert_not_called()

    # Eager mode forwards private workspace + explicit adaptive_split only when both are provided.
    priv_ws = torch.zeros(16, dtype=torch.uint8)
    runner.reset_mock()
    top_k(
        scores,
        output,
        is_prefill=False,
        sequence_lengths=lengths,
        scan_lengths=lengths,
        max_seq_len=16,
        gvr_ext_kwargs={"gvr_workspace": priv_ws, "gvr_adaptive_split": True},
    )
    assert runner.call_args.kwargs["workspace"] is priv_ws
    assert runner.call_args.kwargs["adaptive_split"] is True
    runner.reset_mock()
    top_k(
        scores,
        output,
        is_prefill=False,
        sequence_lengths=lengths,
        scan_lengths=lengths,
        max_seq_len=16,
        gvr_ext_kwargs={"gvr_adaptive_split": True},
    )
    assert "workspace" not in runner.call_args.kwargs
    assert "adaptive_split" not in runner.call_args.kwargs

    # Capture with fused-remap launcher ready keeps remap attached and propagates adaptive_split.
    monkeypatch.setattr(TopK, "_decode_capturing", staticmethod(lambda s: True))
    ready_calls: list[dict] = []

    def _ready_fused(_scores: torch.Tensor, _out: torch.Tensor, **kw: int | bool) -> bool:
        ready_calls.append(kw)
        return kw.get("remap_block_size") == 64 and kw.get("remap_sort") is True

    fake.selfsampling_topk_varlen_ready = _ready_fused
    runner.reset_mock()
    top_k(
        scores,
        output,
        is_prefill=False,
        sequence_lengths=lengths,
        scan_lengths=lengths,
        max_seq_len=16,
        gvr_ext_kwargs={
            "gvr_remap": remap,
            "gvr_workspace": priv_ws,
            "gvr_adaptive_split": True,
        },
    )
    assert runner.call_args.kwargs["remap"] is remap
    assert runner.call_args.kwargs["workspace"] is priv_ws
    assert runner.call_args.kwargs["adaptive_split"] is True
    assert ready_calls == [
        {
            "next_n": 1,
            "compress_ratio": 1,
            "max_seq_len": 16,
            "deterministic": True,
            "remap_block_size": 64,
            "remap_sort": True,
            "adaptive_split": True,
        }
    ]

    # Capture with only bare launcher ready drops remap and resets a reused done=True flag.
    fake.selfsampling_topk_varlen_ready = lambda _s, _o, **kw: kw.get("remap_block_size", 0) == 0
    remap["done"] = True
    runner.reset_mock()
    top_k(
        scores,
        output,
        is_prefill=False,
        sequence_lengths=lengths,
        scan_lengths=lengths,
        max_seq_len=16,
        gvr_ext_kwargs={"gvr_remap": remap},
    )
    assert "remap" not in runner.call_args.kwargs
    assert remap["done"] is False
    decode.assert_not_called()

    # Capture with neither launcher ready falls back to CUDA radix and resets done=True.
    fake.selfsampling_topk_varlen_ready = lambda _s, _o, **kw: False
    remap["done"] = True
    runner.reset_mock()
    top_k(
        scores,
        output,
        is_prefill=False,
        sequence_lengths=lengths,
        scan_lengths=lengths,
        max_seq_len=16,
        gvr_ext_kwargs={"gvr_remap": remap},
        radix_aux_indices=torch.empty(2, 10, 2, dtype=torch.int32),
        radix_aux_logits=torch.empty(2, 10, 2, dtype=torch.float32),
    )
    assert remap["done"] is False
    runner.assert_not_called()
    decode.assert_called_once()
