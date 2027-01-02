# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Multi-GPU tests for Ulysses Attention.

Multi-GPU tests run their logic on the rank pool in _worker_pool.py.
Run with:
    pytest tests/visual_gen/multi_gpu/test_ulysses_attention.py -v
"""

import math
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Callable, NoReturn
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from ._worker_pool import run_distributed


@contextmanager
def _disable_mpi() -> Iterator[None]:
    """Import the torch.distributed code paths with MPI disabled, preserving the caller's setting."""
    with pytest.MonkeyPatch.context() as env:
        env.setenv("TLLM_DISABLE_MPI", "1")
        yield


with _disable_mpi():
    from tensorrt_llm._torch.attention.backends.interface import PredefinedAttentionMask
    from tensorrt_llm._torch.distributed import all_to_all_4d, all_to_all_5d
    from tensorrt_llm._torch.visual_gen.attention.attention import Attention, QKVMode
    from tensorrt_llm._torch.visual_gen.attention.backends import UlyssesAttention, VanillaAttention
    from tensorrt_llm._torch.visual_gen.attention.backends.cudnn import CuDNNAttention
    from tensorrt_llm._torch.visual_gen.attention.backends.interface import (
        AttentionBackend,
        AttentionTensorLayout,
    )
    from tensorrt_llm._torch.visual_gen.attention.backends.parallel import Attention2DAttention
    from tensorrt_llm._torch.visual_gen.attention.backends.trtllm import TrtllmAttention
    from tensorrt_llm._torch.visual_gen.config import (
        DiffusionModelConfig,
        create_attention_metadata_state,
    )
    from tensorrt_llm._torch.visual_gen.mapping import VisualGenMapping
    from tensorrt_llm._torch.visual_gen.parallel.ce_transport import _peer_atomics_error
    from tensorrt_llm._torch.visual_gen.ulysses_ce_context import HeadChunkedUlysses
    from tensorrt_llm._utils import get_sm_version
    from tensorrt_llm.logger import logger
    from tensorrt_llm.visual_gen.args import AttentionConfig, QuantAttentionConfig


def run_test_in_distributed(world_size: int, test_fn: Callable, use_cuda: bool = True):
    """Run a test function in a distributed environment with multiple processes.

    Args:
        world_size: Number of processes to spawn
        test_fn: Test function to run (must be module-level for pickling).
                 Should accept (rank, world_size) as arguments.
        use_cuda: Whether to use CUDA (requires sufficient GPUs)
    """
    if use_cuda and torch.cuda.device_count() < world_size:
        pytest.skip(f"Test requires {world_size} GPUs, only {torch.cuda.device_count()} available")
    run_distributed(
        world_size,
        test_fn,
        dist_backend="nccl" if use_cuda else "gloo",
        preload=("tensorrt_llm",),
    )


def _run_ce_test(test_fn: Callable, world_size: int = 2) -> None:
    ranks = range(world_size)
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"Copy-engine Ulysses requires {world_size} GPUs")
    devices = [torch.cuda.get_device_properties(rank) for rank in ranks]
    if (
        len({(device.major, device.minor, device.multi_processor_count) for device in devices}) != 1
        or (devices[0].major, devices[0].minor) not in ((10, 0), (10, 3))
        or any(
            not torch.cuda.can_device_access_peer(src, dst)
            for src in ranks
            for dst in ranks
            if src != dst
        )
    ):
        pytest.skip(
            f"Copy-engine Ulysses requires {world_size} matching SM100 or SM103 GPUs with peer access"
        )
    member_ids = [str(device.uuid) for device in devices]
    for rank in ranks:
        with torch.cuda.device(rank):
            error = _peer_atomics_error(member_ids)
        if error.startswith("native peer atomics unavailable"):
            pytest.skip(f"GPU {rank}: {error}")
        assert not error, error
    run_test_in_distributed(world_size=world_size, test_fn=test_fn)


class _PreparedCEContext:
    """Own exchanges for direct attention tests, as a VisualGen pipeline does."""

    def __init__(self) -> None:
        self._exchanges: dict[dist.ProcessGroup, HeadChunkedUlysses] = {}

    def get_exchange(self, group: dist.ProcessGroup, plan: str) -> HeadChunkedUlysses:
        exchange = self._exchanges.get(group)
        if exchange is None:
            exchange = HeadChunkedUlysses(group, torch.device("cuda"), plan)
            exchange.prepare()
            self._exchanges[group] = exchange
        elif exchange.plan != plan:
            raise ValueError("One Ulysses group cannot use different CE head plans in one pipeline")
        return exchange

    def before_graph_replay(self) -> None:
        for exchange in self._exchanges.values():
            exchange.before_graph_replay()

    def close(self) -> None:
        for exchange in self._exchanges.values():
            exchange.close()
        self._exchanges.clear()


def test_forward_async_redistributes_vsa_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    import tensorrt_llm._torch.visual_gen.attention.backends.parallel as parallel_backend

    class _CaptureBackend:
        preferred_layout = AttentionTensorLayout.NHD

        def forward(
            self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs: object
        ) -> torch.Tensor:
            self.kwargs = kwargs
            return q

    inner_backend = _CaptureBackend()
    attention = object.__new__(UlyssesAttention)
    attention.world_size = 1
    attention.process_group = None
    attention.inner_backend = inner_backend
    attention._issue_async = lambda tensor: tensor.unsqueeze(0)
    attention._join_async = lambda: None
    attention._output_a2a = lambda output, batch_size, seq_len: output
    redistributed = []

    def _fake_all_to_all(tensor: torch.Tensor, **kwargs: object) -> torch.Tensor:
        redistributed.append((tensor, kwargs))
        return tensor + 1

    monkeypatch.setattr(parallel_backend, "all_to_all_4d", _fake_all_to_all)
    q = torch.randn(1, 3, 2, 4)
    gate_compress = torch.randn_like(q)
    gate_fine = torch.randn_like(q)

    output = attention.forward_async(
        lambda: q,
        lambda: q,
        lambda: q,
        gate_compress=gate_compress,
        gate_fine=gate_fine,
    )

    assert output.shape == q.shape
    assert redistributed[0][0] is gate_compress
    assert redistributed[1][0] is gate_fine
    assert all(entry[1]["scatter_dim"] == 2 for entry in redistributed)
    assert all(entry[1]["gather_dim"] == 1 for entry in redistributed)
    assert inner_backend.kwargs["batch_size"] == q.shape[0]
    torch.testing.assert_close(inner_backend.kwargs["gate_compress"], gate_compress + 1)
    torch.testing.assert_close(inner_backend.kwargs["gate_fine"], gate_fine + 1)


# =============================================================================
# Test logic functions (module-level so the pool can pickle them by reference)
# =============================================================================


def _logic_a2a_seq_to_head(rank, world_size):
    """all_to_all_4d: sequence sharding to head sharding."""
    batch = 2
    seq_per_rank = 4
    heads = 8
    head_dim = 64

    if heads % world_size != 0:
        heads = world_size * 2

    device = torch.device(f"cuda:{rank}") if torch.cuda.is_available() else torch.device("cpu")

    input_tensor = (
        torch.randn(batch, seq_per_rank, heads, head_dim, device=device, dtype=torch.float32)
        + rank * 100
    )

    output = all_to_all_4d(
        input_tensor,
        scatter_dim=2,
        gather_dim=1,
        process_group=None,
    )

    expected_shape = (batch, seq_per_rank * world_size, heads // world_size, head_dim)
    assert output.shape == expected_shape, (
        f"Rank {rank}: Expected shape {expected_shape}, got {output.shape}"
    )
    assert output.device == device


def _logic_a2a_head_to_seq(rank, world_size):
    """all_to_all_4d: head sharding to sequence sharding."""
    batch = 2
    seq = 16
    heads_per_rank = 2
    head_dim = 64

    device = torch.device(f"cuda:{rank}") if torch.cuda.is_available() else torch.device("cpu")

    input_tensor = torch.randn(
        batch, seq, heads_per_rank, head_dim, device=device, dtype=torch.float32
    )

    output = all_to_all_4d(
        input_tensor,
        scatter_dim=1,
        gather_dim=2,
        process_group=None,
    )

    expected_shape = (batch, seq // world_size, heads_per_rank * world_size, head_dim)
    assert output.shape == expected_shape, (
        f"Rank {rank}: Expected shape {expected_shape}, got {output.shape}"
    )


def _logic_a2a_roundtrip(rank, world_size):
    """all_to_all_4d: forward and backward are inverses."""
    batch = 2
    seq_per_rank = 4
    heads = world_size * 4
    head_dim = 64

    device = torch.device(f"cuda:{rank}") if torch.cuda.is_available() else torch.device("cpu")

    original = torch.randn(batch, seq_per_rank, heads, head_dim, device=device, dtype=torch.float32)

    intermediate = all_to_all_4d(original, scatter_dim=2, gather_dim=1, process_group=None)
    reconstructed = all_to_all_4d(intermediate, scatter_dim=1, gather_dim=2, process_group=None)

    assert reconstructed.shape == original.shape
    torch.testing.assert_close(reconstructed, original, rtol=1e-5, atol=1e-5)


def _logic_a2a_single_process(rank, world_size):
    """all_to_all_4d: single process returns input unchanged."""
    batch, seq, heads, head_dim = 2, 8, 4, 64
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")

    input_tensor = torch.randn(batch, seq, heads, head_dim, device=device)

    output = all_to_all_4d(input_tensor, scatter_dim=2, gather_dim=1, process_group=None)

    torch.testing.assert_close(output, input_tensor)


def _logic_ulysses_init(rank, world_size):
    """UlyssesAttention initialization."""
    num_heads = world_size * 4
    head_dim = 64

    inner = VanillaAttention(num_heads=num_heads // world_size, head_dim=head_dim)
    attention = UlyssesAttention(
        inner_backend=inner,
        process_group=None,
    )

    assert attention.num_heads == num_heads
    assert attention.head_dim == head_dim
    assert attention.world_size == world_size
    assert rank >= 0 and rank < world_size


def _logic_ulysses_forward(rank, world_size):
    """UlyssesAttention forward pass."""
    batch = 2
    seq_per_rank = 8
    num_heads = world_size * 4
    head_dim = 64

    device = torch.device(f"cuda:{rank}") if torch.cuda.is_available() else torch.device("cpu")

    inner = VanillaAttention(num_heads=num_heads // world_size, head_dim=head_dim)
    attention = UlyssesAttention(
        inner_backend=inner,
        process_group=None,
    )

    q = torch.randn(batch, seq_per_rank, num_heads, head_dim, device=device)
    k = torch.randn(batch, seq_per_rank, num_heads, head_dim, device=device)
    v = torch.randn(batch, seq_per_rank, num_heads, head_dim, device=device)

    output = attention(q, k, v)

    assert output.shape == q.shape, f"Rank {rank}: Expected shape {q.shape}, got {output.shape}"
    assert output.device == device


def _logic_ulysses_with_mask(rank, world_size):
    """UlyssesAttention with attention mask."""
    batch = 2
    seq_per_rank = 8
    num_heads = world_size * 4
    head_dim = 64

    device = torch.device(f"cuda:{rank}") if torch.cuda.is_available() else torch.device("cpu")

    inner = VanillaAttention(num_heads=num_heads // world_size, head_dim=head_dim)
    attention = UlyssesAttention(
        inner_backend=inner,
        process_group=None,
    )

    q = torch.randn(batch, seq_per_rank, num_heads, head_dim, device=device)
    k = torch.randn(batch, seq_per_rank, num_heads, head_dim, device=device)
    v = torch.randn(batch, seq_per_rank, num_heads, head_dim, device=device)

    mask = PredefinedAttentionMask.CAUSAL

    output = attention(q, k, v, attention_mask=mask)

    assert output.shape == q.shape


def _logic_ulysses_vs_standard_multi_gpu(rank, world_size):
    """UlyssesAttention across multiple GPUs matches standard attention on the full sequence."""
    batch = 2
    seq_per_rank = 8
    seq_full = seq_per_rank * world_size
    num_heads = world_size * 4
    head_dim = 64

    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")

    # Every rank generates identical full tensors using the same seed.
    torch.manual_seed(42)
    q_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device)
    k_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device)
    v_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device)

    # Each rank takes its sequence shard.
    q_shard = q_full[:, rank * seq_per_rank : (rank + 1) * seq_per_rank].contiguous()
    k_shard = k_full[:, rank * seq_per_rank : (rank + 1) * seq_per_rank].contiguous()
    v_shard = v_full[:, rank * seq_per_rank : (rank + 1) * seq_per_rank].contiguous()

    # Ulysses attention on shards.
    inner = VanillaAttention(num_heads=num_heads // world_size, head_dim=head_dim)
    attention = UlyssesAttention(
        inner_backend=inner,
        process_group=None,
    )

    ulysses_output = attention(q_shard, k_shard, v_shard)

    # Standard attention on the full tensors.
    q_std = q_full.transpose(1, 2)  # [B, H, S, D]
    k_std = k_full.transpose(1, 2)
    v_std = v_full.transpose(1, 2)

    std_output = F.scaled_dot_product_attention(
        q_std, k_std, v_std, scale=1.0 / math.sqrt(head_dim), dropout_p=0.0
    )
    std_output = std_output.transpose(1, 2).contiguous()  # [B, S, H, D]

    # Compare the shard slice.
    expected_shard = std_output[:, rank * seq_per_rank : (rank + 1) * seq_per_rank]
    torch.testing.assert_close(
        ulysses_output,
        expected_shard,
        rtol=1e-4,
        atol=1e-4,
        msg=f"Rank {rank}: Ulysses multi-GPU output differs from standard attention",
    )


@torch.inference_mode()
def _logic_head_chunked_exchange(rank: int, world_size: int) -> None:
    from tensorrt_llm._torch.visual_gen.cuda_graph_runner import (
        CUDAGraphRunner,
        CUDAGraphRunnerConfig,
    )
    from tensorrt_llm._torch.visual_gen.parallel import _wait_many

    # At B=2 and 256 global tokens, two blocks per head fit this many heads in one wave.
    heads_per_wave = torch.cuda.get_device_properties(rank).multi_processor_count // 2
    groups = (4, heads_per_wave)
    local_heads = sum(groups)
    head_dim = 64
    inner = VanillaAttention(num_heads=local_heads, head_dim=head_dim)
    context = _PreparedCEContext()
    attention = UlyssesAttention(
        inner_backend=inner,
        process_group=dist.group.WORLD,
        ulysses_head_plan="auto",
        ulysses_ce_context=context,
    )
    torch.manual_seed(42 + rank)
    inputs = [
        torch.randn(
            2,
            256 // world_size,
            3,
            world_size * local_heads,
            head_dim,
            dtype=torch.bfloat16,
            device="cuda",
        ).unbind(dim=2)
        for _ in range(2)
    ]
    mask = torch.ones(2, 256, dtype=torch.bool, device="cuda")
    mask[:, -17:] = False
    kwargs = dict(key_padding_mask=mask, valid_seq_len=239, discard_padded_queries=True)
    expected = [attention._forward_unfused(*qkv, **kwargs) for qkv in inputs]
    runner = CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
    runner.set_ce_replay_hook(context.before_graph_replay)
    graph_call = runner.wrap(attention)
    unmanaged = None
    try:
        transport = context.get_exchange(dist.group.WORLD, "auto").transport
        assert transport is not None
        with patch.object(
            F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention
        ) as sdpa:
            # Keep the first output live while the second call reuses the exchange buffers.
            actual = [attention(*qkv, **kwargs) for qkv in inputs]
            with (
                patch.object(
                    _wait_many, "wait_signal_words", wraps=_wait_many.wait_signal_words
                ) as batches,
                patch.object(transport, "wait_ready", wraps=transport.wait_ready) as native_waits,
            ):
                captured_output = graph_call(*inputs[0], **kwargs)
        assert [call.args[0].shape[1] for call in sdpa.call_args_list] == list(groups) * (
            runner.WARMUP_STEPS + 3
        )
        # A single source still uses the native wait. All output groups share one final wait.
        peers = world_size - 1
        input_waits = [peers] * len(groups) if peers > 1 else []
        if transport.fused_waits:
            assert [int((call.args[1] >= 0).sum()) for call in batches.call_args_list] == [
                *input_waits,
                peers * len(groups),
            ] * (runner.WARMUP_STEPS + 1)
        else:
            batches.assert_not_called()
            assert native_waits.call_count == (2 * peers * len(groups) * (runner.WARMUP_STEPS + 1))
        actual.append(captured_output.clone())
        actual.append(graph_call(*inputs[1], **kwargs))
        for output, reference in zip(actual, expected * 2, strict=True):
            torch.testing.assert_close(output, reference)

        with (
            patch.object(transport, "_fused_waits", False),
            patch.object(transport, "push", wraps=transport.push) as pushes,
        ):
            native_output = attention(*inputs[0], **kwargs)
        torch.testing.assert_close(native_output, expected[0])
        # Native waits must also join outgoing publications before FMHA.
        assert [
            call.kwargs["record_publication"]
            for call in pushes.call_args_list
            if call.args[0] % 2 == 0
        ] == [True] * len(groups)

        # A capture outside the VisualGen runner may be replayed concurrently.
        unmanaged = torch.cuda.CUDAGraph()
        with patch.object(inner, "forward_head_group", wraps=inner.forward_head_group) as fmha:
            with torch.cuda.graph(unmanaged):
                independent_output = attention(*inputs[1], **kwargs)
        assert not fmha.called
        unmanaged.replay()
        torch.testing.assert_close(independent_output, expected[1])
        unmanaged = None
        # The next plan uses a new pipeline-owned pool; release captured graphs first.
        runner.clear()
        context.close()

        cudnn = CuDNNAttention(num_heads=local_heads, head_dim=head_dim, dtype=torch.bfloat16)
        context = _PreparedCEContext()
        attention = UlyssesAttention(
            inner_backend=cudnn,
            process_group=dist.group.WORLD,
            ulysses_head_plan="2,rest",
            ulysses_ce_context=context,
        )
        q, k, v = inputs[1]
        assert (
            attention._head_group_ineligibility_reason(q, k, v, {"attention_mask": None})
            == "attention mask None is not FULL"
        )
        reference = attention._forward_unfused(*inputs[1])
        with patch.object(cudnn, "forward_head_group", wraps=cudnn.forward_head_group) as fmha:
            output = attention(*inputs[1])
        assert [call.kwargs["q"].shape[2] for call in fmha.call_args_list] == [
            2,
            local_heads - 2,
        ]
        torch.testing.assert_close(output, reference)
    finally:
        runner.clear()
        unmanaged = None
        context.close()


@torch.inference_mode()
def _logic_stream_handoff_and_terminal_failure(rank: int, world_size: int) -> None:
    from tensorrt_llm._torch.visual_gen.cuda_graph_runner import (
        CUDAGraphRunner,
        CUDAGraphRunnerConfig,
    )
    from tensorrt_llm._torch.visual_gen.parallel.ce_transport import CeTransportUnrecoverableError

    torch.manual_seed(106 + rank)
    single_head_qkv = torch.randn(
        1, 128, 3, world_size, 64, device="cuda", dtype=torch.bfloat16
    ).unbind(2)
    single_head_inner = VanillaAttention(num_heads=1, head_dim=64)
    for plan in ("whole", "per_head", "auto"):
        single_head_context = _PreparedCEContext()
        single_head_attention = UlyssesAttention(
            single_head_inner,
            dist.group.WORLD,
            ulysses_head_plan=plan,
            ulysses_ce_context=single_head_context,
        )
        try:
            reference = single_head_attention._forward_unfused(
                *single_head_qkv, attention_mask=None
            )
            exchange = single_head_attention._ce_exchange
            if plan == "auto":
                assert exchange is None
                assert not single_head_context._exchanges
                actual = single_head_attention(*single_head_qkv, attention_mask=None)
            else:
                assert exchange is not None
                with patch.object(exchange, "acquire", wraps=exchange.acquire) as acquire:
                    actual = single_head_attention(*single_head_qkv, attention_mask=None)
                acquire.assert_called_once()
            torch.testing.assert_close(actual, reference)
        finally:
            single_head_context.close()

    inner = VanillaAttention(num_heads=8, head_dim=64)
    context = _PreparedCEContext()
    attention = UlyssesAttention(
        inner,
        dist.group.WORLD,
        ulysses_head_plan="4,4",
        ulysses_ce_context=context,
    )
    torch.manual_seed(105 + rank)
    inputs = [
        torch.randn(1, 128, 3, 8 * world_size, 64, device="cuda", dtype=torch.bfloat16).unbind(2)
        for _ in range(2)
    ]
    refs = [attention._forward_unfused(*qkv) for qkv in inputs]
    runner = CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
    runner.set_ce_replay_hook(context.before_graph_replay)
    graph_call = runner.wrap(attention)
    try:
        # Allocate and warm the pool before testing a stream switch without a host barrier.
        attention(*inputs[0])
        producer = torch.cuda.current_stream()
        streams = [torch.cuda.Stream() for _ in inputs]
        outputs = []
        for stream, qkv in zip(streams, inputs, strict=True):
            stream.wait_stream(producer)
            with torch.cuda.stream(stream):
                outputs.append(attention(*qkv))
        for stream in streams:
            producer.wait_stream(stream)
        for actual, ref in zip(outputs, refs, strict=True):
            torch.testing.assert_close(actual, ref)
        captured = graph_call(*inputs[0])
        torch.testing.assert_close(captured, refs[0])
        torch.testing.assert_close(graph_call(*inputs[1]), refs[1])
        runner.clear()
        torch.testing.assert_close(attention(*inputs[1]), refs[1])
        # Once CE has begun, even a local attention failure requires group retirement.
        with patch.object(inner, "forward_head_group", side_effect=RuntimeError("injected")):
            with pytest.raises(
                CeTransportUnrecoverableError, match="restart the process group"
            ) as error:
                attention(*inputs[0])
        assert isinstance(error.value.__cause__, RuntimeError)
        assert str(error.value.__cause__) == "injected"
    finally:
        runner.clear()
        context.close()


@torch.inference_mode()
def _logic_graph_replay_stream_handoff(rank: int, world_size: int) -> None:
    """Managed replay and eager CE can reuse one pool on alternating CUDA streams."""
    from tensorrt_llm._torch.visual_gen.cuda_graph_runner import (
        CUDAGraphRunner,
        CUDAGraphRunnerConfig,
    )
    from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline, _PipelineUlyssesCEContext

    context = _PipelineUlyssesCEContext(torch.device("cuda"))
    attention = UlyssesAttention(
        VanillaAttention(num_heads=8, head_dim=64),
        dist.group.WORLD,
        ulysses_head_plan="4,4",
        ulysses_ce_context=context,
    )
    context.prepare()
    exchange = context.get_exchange(dist.group.WORLD, "4,4")
    torch.manual_seed(207 + rank)
    inputs = [
        torch.randn(1, 128, 3, 8 * world_size, 64, device="cuda", dtype=torch.bfloat16).unbind(2)
        for _ in range(2)
    ]
    references = [attention._forward_unfused(*qkv) for qkv in inputs]
    runner = CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
    BasePipeline._install_ulysses_ce_replay_hook(
        SimpleNamespace(_ulysses_ce_context=context), (runner,)
    )
    wrapped = runner.wrap(attention.forward)
    stream_a, stream_b = torch.cuda.Stream(), torch.cuda.Stream()
    stream_a.wait_stream(torch.cuda.current_stream())
    stream_b.wait_stream(torch.cuda.current_stream())
    try:
        # The first call warms and captures the VisualGen graph.
        torch.testing.assert_close(wrapped(*inputs[0]), references[0])
        assert runner.graphs
        wait_stream = torch.cuda.Stream.wait_stream
        handoffs = []

        def track_wait_stream(current: torch.cuda.Stream, previous: torch.cuda.Stream) -> None:
            wait_stream(current, previous)
            if (current, previous) in ((stream_b, stream_a), (stream_a, stream_b)):
                handoffs.append((current, previous))

        with patch.object(torch.cuda.Stream, "wait_stream", track_wait_stream):
            with torch.cuda.stream(stream_a):
                replay_a = wrapped(*inputs[0]).clone()
            with torch.cuda.stream(stream_b):
                eager_b = attention(*inputs[1]).clone()
            with torch.cuda.stream(stream_a):
                replay_after_eager = wrapped(*inputs[0]).clone()
        # Each reuse of the shared scratch queues a device-side wait on its prior stream.
        assert handoffs == [(stream_b, stream_a), (stream_a, stream_b)]
        torch.cuda.synchronize()
        for actual, reference in (
            (replay_a, references[0]),
            (eager_b, references[1]),
            (replay_after_eager, references[0]),
        ):
            torch.testing.assert_close(actual, reference)

        transport = exchange.transport
        assert transport is not None
        for attribute, unavailable in (("_unfinished", True), ("_enabled", False)):
            original = getattr(transport, attribute)
            try:
                setattr(transport, attribute, unavailable)
                with pytest.raises(RuntimeError, match="restart the process group"):
                    context.before_graph_replay()
            finally:
                setattr(transport, attribute, original)

        exchange.transport = None
        try:
            with pytest.raises(RuntimeError, match="lost its transport"):
                context.before_graph_replay()
        finally:
            exchange.transport = transport

        native_context = _PipelineUlyssesCEContext(torch.device("cuda"))
        native_context.get_exchange(dist.group.WORLD, "auto")
        native_context.before_graph_replay()
    finally:
        torch.cuda.synchronize()
        runner.clear()
        context.close()


@torch.inference_mode()
def _logic_whole_group_dynamic_fp8(rank: int, world_size: int) -> None:
    from tensorrt_llm._torch.visual_gen.attention.backends.cute_dsl import CuTeDSLAttention

    inner = CuTeDSLAttention(
        num_heads=2,
        head_dim=128,
        dtype=torch.bfloat16,
        quant_attention_config=QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8"),
    )
    context = _PreparedCEContext()
    attention = UlyssesAttention(
        inner,
        dist.group.WORLD,
        ulysses_head_plan="whole",
        ulysses_ce_context=context,
    )
    torch.manual_seed(92 + rank)
    q, k, v = (
        torch.randn(1, 64, world_size * 2, 128, device="cuda", dtype=torch.bfloat16)
        for _ in range(3)
    )
    # Make the amax differ between the two heads on each destination and between senders.
    for x in (q, k, v):
        x[:, :, ::2].mul_(16 * (rank + 1))
    try:
        reference = attention._forward_unfused(q, k, v)
        with patch.object(inner, "forward_head_group", wraps=inner.forward_head_group) as fmha:
            actual = attention(q, k, v)
        assert fmha.call_count == 1
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        context.close()
        context = _PreparedCEContext()
        split = UlyssesAttention(
            inner,
            dist.group.WORLD,
            ulysses_head_plan="per_head",
            ulysses_ce_context=context,
        )
        assert split._fp8_head_group_ineligibility_reason(q, {}, (1, 1)) == (
            "CuTe FP8 head groups need FP32 scalar Q/K/V scales, except for one group"
        )
        with pytest.raises(RuntimeError, match="CuTe FP8 head groups need FP32 scalar"):
            split(q, k, v)
        scales = {
            "static_q_scale": torch.tensor(0.5, device="cuda", dtype=torch.float32),
            "static_k_scale": torch.tensor(1.0, device="cuda", dtype=torch.float32),
            "static_v_scale": torch.tensor(2.0, device="cuda", dtype=torch.float32),
        }
        scaled_reference = split._forward_unfused(q, k, v, **scales)
        with patch.object(inner, "forward_head_group", wraps=inner.forward_head_group) as grouped:
            scaled_output = split(q, k, v, **scales)
        assert [call.kwargs["q"].shape[2] for call in grouped.call_args_list] == [1, 1]
        assert all(
            call.kwargs[name] is scale
            for call in grouped.call_args_list
            for name, scale in scales.items()
        )
        torch.testing.assert_close(scaled_output, scaled_reference)

        context.close()
        context = _PreparedCEContext()
        single_head_inner = CuTeDSLAttention(
            num_heads=1,
            head_dim=128,
            dtype=torch.bfloat16,
            quant_attention_config=QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8"),
        )
        single_head = UlyssesAttention(
            single_head_inner,
            dist.group.WORLD,
            ulysses_head_plan="per_head",
            ulysses_ce_context=context,
        )
        single_qkv = tuple(x[:, :, :world_size].contiguous() for x in (q, k, v))
        assert single_head._fp8_head_group_ineligibility_reason(single_qkv[0], {}, (1,)) is None
        single_reference = single_head._forward_unfused(*single_qkv)
        with patch.object(
            single_head_inner, "forward_head_group", wraps=single_head_inner.forward_head_group
        ) as grouped:
            single_output = single_head(*single_qkv)
        assert grouped.call_count == 1
        torch.testing.assert_close(single_output, single_reference, rtol=0, atol=0)
    finally:
        context.close()


@torch.inference_mode()
def _logic_trtllm_bf16_head_groups(rank: int, world_size: int) -> None:
    """TRTLLM BF16 head groups agree with native Ulysses and replay a warmed graph."""
    from tensorrt_llm._torch.visual_gen.cuda_graph_runner import (
        ce_graph_runner_scope,
        resolved_extra_keys_scope,
    )

    inner = TrtllmAttention(
        num_heads=2,
        head_dim=128,
        dtype=torch.bfloat16,
        attention_metadata_state=create_attention_metadata_state(),
    )
    context = _PreparedCEContext()
    attention = UlyssesAttention(
        inner,
        dist.group.WORLD,
        ulysses_head_plan="per_head",
        ulysses_ce_context=context,
    )
    torch.manual_seed(91 + rank)
    q, k, v = torch.randn(
        1, 128, 3, 2 * world_size, 128, dtype=torch.bfloat16, device="cuda"
    ).unbind(2)
    graph = None
    try:
        with pytest.raises(RuntimeError, match="not warmed before graph capture"):
            inner.prepare_head_groups((1, 1), 1, 128 * world_size, capturing=True)
        reference = attention._forward_unfused(q, k, v)
        with patch.object(attention._ce_exchange, "acquire") as acquire:
            with pytest.raises(ValueError, match="static Q/K/V scales"):
                attention(q, k, v, static_v_scale=torch.ones((), device="cuda"))
            acquire.assert_not_called()
        actual = attention(q, k, v)
        assert set(inner._head_group_backends) == {1}
        torch.testing.assert_close(actual, reference, rtol=0.02, atol=0.02)

        prepared = dict(inner._head_group_backends)
        graph = torch.cuda.CUDAGraph()
        with (
            patch.object(
                attention._ce_exchange, "acquire", wraps=attention._ce_exchange.acquire
            ) as acquire,
            resolved_extra_keys_scope({}),
            ce_graph_runner_scope(True),
            torch.cuda.graph(graph),
        ):
            captured = attention(q, k, v)
        acquire.assert_called_once()
        next_qkv = tuple(torch.randn_like(tensor) for tensor in (q, k, v))
        next_reference = attention._forward_unfused(*next_qkv)
        for tensor, next_tensor in zip((q, k, v), next_qkv):
            tensor.copy_(next_tensor)
        context.before_graph_replay()
        graph.replay()
        assert inner._head_group_backends == prepared
        torch.testing.assert_close(captured, next_reference, rtol=0.02, atol=0.02)
    finally:
        graph = None
        context.close()


@torch.inference_mode()
def _logic_trtllm_fp8_whole_ce(rank: int, world_size: int) -> None:
    """PrimTS FP8 quantizes the full received Q/K/V after a whole-group CE exchange."""
    from tensorrt_llm._torch.visual_gen.cuda_graph_runner import (
        ce_graph_runner_scope,
        resolved_extra_keys_scope,
    )

    with pytest.MonkeyPatch.context() as env:
        env.setenv("TLLM_FMHA_LIBS", "+prims_ts")
        inner = TrtllmAttention(
            num_heads=2,
            head_dim=128,
            dtype=torch.bfloat16,
            quant_attention_config=QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8"),
            attention_metadata_state=create_attention_metadata_state(),
        )
    assert any(fmha.supports_per_tensor_fp8 for fmha in inner._fmha_manager.fmha_libs)
    context = _PreparedCEContext()
    attention = UlyssesAttention(
        inner, dist.group.WORLD, ulysses_head_plan="auto", ulysses_ce_context=context
    )
    torch.manual_seed(94 + rank)
    q, k, v = (
        torch.randn(1, 128, 2 * world_size, 128, dtype=torch.bfloat16, device="cuda")
        for _ in range(3)
    )
    for tensor in (q, k, v):
        tensor[:, :, ::2].mul_(16 * (rank + 1))
    graph = None
    try:
        reference = attention._forward_unfused(q, k, v)
        with (
            patch.object(inner, "forward_head_group", wraps=inner.forward_head_group) as fmha,
            patch.object(
                attention._ce_exchange, "acquire", wraps=attention._ce_exchange.acquire
            ) as acquire,
        ):
            actual = attention(q, k, v)
        assert fmha.call_count == acquire.call_count == 1
        assert fmha.call_args.kwargs["q"].shape[2] == 2
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)

        graph = torch.cuda.CUDAGraph()
        with (
            patch.object(
                attention._ce_exchange, "acquire", wraps=attention._ce_exchange.acquire
            ) as acquire,
            resolved_extra_keys_scope({}),
            ce_graph_runner_scope(True),
            torch.cuda.graph(graph),
        ):
            captured = attention(q, k, v)
        acquire.assert_called_once()
        next_qkv = tuple(torch.randn_like(tensor) for tensor in (q, k, v))
        next_reference = attention._forward_unfused(*next_qkv)
        for tensor, next_tensor in zip((q, k, v), next_qkv):
            tensor.copy_(next_tensor)
        context.before_graph_replay()
        graph.replay()
        torch.testing.assert_close(captured, next_reference, rtol=0, atol=0)
    finally:
        graph = None
        context.close()

    context = _PreparedCEContext()
    try:
        with pytest.raises(ValueError, match="needs ulysses_head_plan 'whole' or 'auto' for CE"):
            UlyssesAttention(
                inner, dist.group.WORLD, ulysses_head_plan="per_head", ulysses_ce_context=context
            )
    finally:
        context.close()

    # The default QK16PV8 recipe does not have a CE head-group adapter.
    with pytest.MonkeyPatch.context() as env:
        env.setenv("TLLM_FMHA_LIBS", "+prims_ts")
        qk16pv8 = TrtllmAttention(
            num_heads=2,
            head_dim=128,
            dtype=torch.bfloat16,
            quant_attention_config=QuantAttentionConfig(),
            attention_metadata_state=create_attention_metadata_state(),
        )
    context = _PreparedCEContext()
    try:
        excluded = UlyssesAttention(
            qk16pv8, dist.group.WORLD, ulysses_head_plan="auto", ulysses_ce_context=context
        )
        assert excluded._ce_exchange is None
        assert "qk_dtype=v_dtype='fp8'" in excluded._head_group_backend_reason
    finally:
        context.close()


@torch.inference_mode()
def _logic_cudnn_fp8_whole_ce(rank: int, world_size: int) -> None:
    """Dynamic FP8 uses one full-width CE group and rejects ignored scales or splits."""
    from tensorrt_llm._torch.visual_gen.cuda_graph_runner import (
        ce_graph_runner_scope,
        resolved_extra_keys_scope,
    )

    inner = CuDNNAttention(
        num_heads=2,
        head_dim=128,
        dtype=torch.bfloat16,
        quant_attention_config=QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8"),
    )
    context = _PreparedCEContext()
    attention = UlyssesAttention(
        inner, dist.group.WORLD, ulysses_head_plan="auto", ulysses_ce_context=context
    )
    torch.manual_seed(93 + rank)
    q, k, v = (
        torch.randn(1, 128, 2 * world_size, 128, dtype=torch.bfloat16, device="cuda")
        for _ in range(3)
    )
    for tensor in (q, k, v):
        tensor[:, :, ::2].mul_(16 * (rank + 1))
    graph = None
    try:
        # A single local head can still use a whole-group FP8 exchange.
        single = UlyssesAttention(
            CuDNNAttention(
                num_heads=1, head_dim=128, quant_attention_config=inner.quant_attention_config
            ),
            dist.group.WORLD,
            ulysses_head_plan="auto",
            ulysses_ce_context=context,
        )
        assert single._ce_exchange is not None
        assert single._ce_exchange is attention._ce_exchange
        reference = attention._forward_unfused(q, k, v)
        with (
            patch.object(inner, "forward_head_group", wraps=inner.forward_head_group) as fmha,
            patch.object(
                attention._ce_exchange, "acquire", wraps=attention._ce_exchange.acquire
            ) as acquire,
        ):
            actual = attention(q, k, v)
        assert fmha.call_count == acquire.call_count == 1
        assert fmha.call_args.kwargs["q"].shape[2] == 2
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        graph = torch.cuda.CUDAGraph()
        with (
            patch.object(
                attention._ce_exchange, "acquire", wraps=attention._ce_exchange.acquire
            ) as acquire,
            resolved_extra_keys_scope({}),
            ce_graph_runner_scope(True),
            torch.cuda.graph(graph),
        ):
            captured = attention(q, k, v)
        acquire.assert_called_once()
        next_qkv = tuple(torch.randn_like(tensor) for tensor in (q, k, v))
        next_reference = attention._forward_unfused(*next_qkv)
        for tensor, next_tensor in zip((q, k, v), next_qkv):
            tensor.copy_(next_tensor)
        context.before_graph_replay()
        graph.replay()
        torch.testing.assert_close(captured, next_reference, rtol=0, atol=0)
    finally:
        graph = None
        context.close()

    for plan, kwargs, message in (
        ("per_head", {}, "needs ulysses_head_plan 'whole' or 'auto' for CE"),
        ("whole", {"static_q_scale": torch.ones((), device="cuda")}, "static Q/K/V scales"),
    ):
        context = _PreparedCEContext()
        try:
            if plan == "per_head":
                with pytest.raises(ValueError, match=message):
                    UlyssesAttention(
                        inner, dist.group.WORLD, ulysses_head_plan=plan, ulysses_ce_context=context
                    )
                continue
            attention = UlyssesAttention(
                inner, dist.group.WORLD, ulysses_head_plan=plan, ulysses_ce_context=context
            )
            with patch.object(attention._ce_exchange, "acquire") as acquire:
                with pytest.raises(ValueError, match=message):
                    attention(q, k, v, **kwargs)
                acquire.assert_not_called()
        finally:
            context.close()


@torch.inference_mode()
def _logic_compiled_head_groups(rank: int, world_size: int) -> None:
    """Compiled blocks must still enter CE, including VisualGen-managed graph replay."""
    from torch._dynamo.testing import CompileCounterWithBackend

    from tensorrt_llm._torch.visual_gen.cuda_graph_runner import (
        CUDAGraphRunner,
        CUDAGraphRunnerConfig,
        resolved_extra_keys_scope,
    )

    context = _PreparedCEContext()
    inner = VanillaAttention(num_heads=8, head_dim=64)
    attention = UlyssesAttention(
        inner,
        dist.group.WORLD,
        ulysses_head_plan="4,4",
        ulysses_ce_context=context,
    )
    other = UlyssesAttention(
        inner,
        dist.group.WORLD,
        ulysses_head_plan="4,4",
        ulysses_ce_context=context,
    )
    assert other._ce_exchange is attention._ce_exchange
    torch.manual_seed(734 + rank)
    q, k, v = (
        torch.randn(1, 128, 8 * world_size, 64, dtype=torch.bfloat16, device="cuda")
        for _ in range(3)
    )
    reference = attention._forward_unfused(q, k, v)
    counter = CompileCounterWithBackend("eager")

    def block(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return attention(q * 1, k, v) + 0

    compiled = torch.compile(block, backend=counter, fullgraph=False)
    runner = CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
    runner.set_ce_replay_hook(context.before_graph_replay)
    try:
        actual = compiled(q, k, v)
        assert counter.frame_count >= 1
        assert attention._ce_warmed_shapes, "compiled call missed head-group CE"
        assert not other._ce_warmed_shapes
        torch.testing.assert_close(actual, reference)

        with (
            resolved_extra_keys_scope({}),
            patch("torch.cuda.is_current_stream_capturing", return_value=True),
            pytest.raises(RuntimeError, match="requires a warmed VisualGen runner"),
        ):
            attention._try_head_groups(q, k, v, {})
        graph_call = runner.wrap(compiled)
        torch.testing.assert_close(graph_call(q, k, v), reference)
        torch.testing.assert_close(graph_call(q, k, v), reference)
    finally:
        runner.clear()
        context.close()


def _logic_explicit_head_plan_subgroup_rejected(rank: int, world_size: int) -> None:
    """A subgroup cannot reserve symmetric memory until its rendezvous order is safe."""
    from tensorrt_llm._torch.visual_gen import ulysses_ce_context

    groups = (dist.new_group([0, 1]), dist.new_group([2, 3]))
    group = groups[rank // 2]
    with (
        patch.object(
            torch.cuda,
            "get_device_properties",
            side_effect=AssertionError("CUDA probe"),
        ),
        patch.object(
            ulysses_ce_context.CeTransport,
            "create",
            side_effect=AssertionError("CE transport setup"),
        ),
    ):
        explicit = HeadChunkedUlysses(group, torch.device("cuda", rank), "per_head")
        with pytest.raises(RuntimeError, match="subgroup"):
            explicit.prepare()
        assert "subgroup" in explicit.unavailable_reason
        assert explicit.sm_count == 0
        automatic = HeadChunkedUlysses(group, torch.device("cuda", rank), "auto")
        automatic.prepare()
        assert "subgroup" in automatic.unavailable_reason
        assert automatic.sm_count == 0
    props = SimpleNamespace(major=10, minor=0, multi_processor_count=148 + rank)
    with (
        patch.object(torch.cuda, "get_device_properties", return_value=props),
        patch.object(
            ulysses_ce_context.CeTransport,
            "create",
            side_effect=AssertionError("CE transport setup before rank agreement"),
        ),
    ):
        mismatched = HeadChunkedUlysses(dist.group.WORLD, torch.device("cuda", rank), "auto")
        mismatched.prepare()
    assert "matching GPUs" in mismatched.unavailable_reason
    assert mismatched.transport is None


def _logic_fullgraph_plan_validation(rank: int, world_size: int) -> None:
    """Unsupported backends use native Ulysses and log the reason once."""

    from tensorrt_llm._torch.visual_gen.attention.backends.flash_attn4 import FlashAttn4Attention

    class _NoCEContext:
        def get_exchange(self, group: dist.ProcessGroup, plan: str) -> NoReturn:
            raise AssertionError("attempted to create a CE exchange")

    inner = VanillaAttention(num_heads=8, head_dim=16)
    unsupported = FlashAttn4Attention(num_heads=2, head_dim=16)
    too_few_heads = UlyssesAttention(
        VanillaAttention(num_heads=5, head_dim=16),
        dist.group.WORLD,
        ulysses_head_plan="auto",
        ulysses_ce_context=_NoCEContext(),
    )
    assert too_few_heads._ce_exchange is None
    for plan, severity in (
        ("per_head", logger.WARNING),
        ("2,1", logger.WARNING),
        ("auto", logger.INFO),
    ):
        with (
            patch.object(logger, "_appeared_keys", set()),
            patch.object(logger, "log", wraps=logger.log) as emitted,
        ):
            for fullgraph in (False, True):
                attention = UlyssesAttention(
                    unsupported,
                    dist.group.WORLD,
                    ulysses_head_plan=plan,
                    ulysses_ce_context=_NoCEContext(),
                    head_group_fullgraph=fullgraph,
                )
                assert attention._ce_exchange is None
            logged = [call for call in emitted.call_args_list if "Ulysses CE" in str(call)]
            assert len(logged) == (1 if rank == 0 else 0)
            if rank == 0:
                assert logged[0].args[0] == severity
                assert ("head plan" if plan != "auto" else "auto") in str(logged[0])
                assert "FlashAttn4Attention" in str(logged[0])
    attention = UlyssesAttention(unsupported, dist.group.WORLD, ulysses_head_plan="per_head")
    assert attention._ce_exchange is None
    for plan in (None, "auto"):
        attention = UlyssesAttention(
            inner,
            dist.group.WORLD,
            ulysses_head_plan=plan,
            ulysses_ce_context=_NoCEContext(),
            head_group_fullgraph=True,
        )
        assert attention._ce_exchange is None
        torch.manual_seed(701 + rank)
        q, k, v = (torch.randn(1, 4, 8 * world_size, 16) for _ in range(3))
        torch.testing.assert_close(attention(q, k, v), attention._forward_unfused(q, k, v))
    with pytest.raises(RuntimeError, match="fullgraph"):
        UlyssesAttention(
            inner,
            dist.group.WORLD,
            ulysses_head_plan="4,4",
            ulysses_ce_context=_NoCEContext(),
            head_group_fullgraph=True,
        )
    with pytest.raises(RuntimeError, match="requires a pipeline CE context"):
        UlyssesAttention(inner, dist.group.WORLD, ulysses_head_plan="4,4")

    class _CPUContext:
        def get_exchange(self, group: dist.ProcessGroup, plan: str) -> HeadChunkedUlysses:
            return HeadChunkedUlysses(group, torch.device("cpu"), plan)

    valid = UlyssesAttention(
        VanillaAttention(num_heads=8, head_dim=16),
        dist.group.WORLD,
        ulysses_head_plan="4,4",
        ulysses_ce_context=_CPUContext(),
    )
    assert valid._ce_exchange is not None
    with pytest.raises(ValueError, match="at least 4"):
        UlyssesAttention(
            inner,
            dist.group.WORLD,
            ulysses_head_plan="per_head",
            ulysses_ce_context=_CPUContext(),
        )
    with pytest.raises(ValueError, match="sum to 8"):
        UlyssesAttention(
            inner,
            dist.group.WORLD,
            ulysses_head_plan="2,1",
            ulysses_ce_context=_NoCEContext(),
        )


def _logic_ce_call_eligibility(rank: int, world_size: int) -> None:
    """Explicit CE plans reject ineligible calls; auto falls back to native once."""

    class _CEContext:
        def get_exchange(self, group: dist.ProcessGroup, plan: str) -> HeadChunkedUlysses:
            exchange = HeadChunkedUlysses(group, torch.device("cpu"), plan)
            exchange.sm_count = 1
            return exchange

    inner = VanillaAttention(num_heads=8, head_dim=16)
    torch.manual_seed(704 + rank)
    q, k, v = (torch.randn(1, 4, 8 * world_size, 16) for _ in range(3))
    causal = dict(attention_mask=PredefinedAttentionMask.CAUSAL)
    for plan in ("whole", "4,4"):
        attention = UlyssesAttention(
            inner,
            dist.group.WORLD,
            ulysses_head_plan=plan,
            ulysses_ce_context=_CEContext(),
        )
        assert attention._ce_exchange is not None
        assert attention._head_group_ineligibility_reason(q, k, v, {"attention_mask": None}) is None
        assert (
            attention._head_group_ineligibility_reason(
                q, k, v, {"attention_mask": None, "grouped_tokens": (0, 2)}
            )
            is None
        )
        from tensorrt_llm._torch.visual_gen.utils import Modality

        assert (
            attention._head_group_ineligibility_reason(
                q, k, v, {"attention_mask": None, "token_tags": Modality.VISUAL}
            )
            is None
        )
        with (
            patch.object(
                attention._ce_exchange,
                "acquire",
                side_effect=AssertionError("CE exchange acquired for an ineligible call"),
            ) as acquire,
            patch.object(logger, "_appeared_keys", set()),
            patch.object(logger, "log", wraps=logger.log) as emitted,
        ):
            with pytest.raises(RuntimeError, match="Ulysses CE head plan.*attention mask"):
                attention(q, k, v, **causal)
            with pytest.raises(RuntimeError, match="Ulysses CE head plan.*Q/K/V"):
                attention(q, k, v)
            acquire.assert_not_called()
            logged = [call for call in emitted.call_args_list if "Ulysses CE" in str(call)]
            assert not logged

    attention = UlyssesAttention(
        inner,
        dist.group.WORLD,
        ulysses_head_plan="auto",
        ulysses_ce_context=_CEContext(),
    )
    assert attention._ce_exchange is not None
    with (
        patch.object(logger, "_appeared_keys", set()),
        patch.object(logger, "log", wraps=logger.log) as emitted,
    ):
        for _ in range(2):
            torch.testing.assert_close(
                attention(q, k, v, **causal),
                attention._forward_unfused(q, k, v, **causal),
            )
        logged = [call for call in emitted.call_args_list if "Ulysses CE" in str(call)]
        assert len(logged) == (1 if rank == 0 else 0)
        if rank == 0:
            assert logged[0].args[0] == logger.INFO
            assert "causal" in str(logged[0]).lower()


def _logic_ce_first_cause_log_once(rank: int, world_size: int) -> None:
    """Preparation and allocation failures keep their first fallback reason."""

    from tensorrt_llm._torch.visual_gen.parallel.symm_mem_pool import SymmMemAllocationError

    def check_first_reason(emitted: MagicMock, reason: str) -> None:
        logged = [call for call in emitted.call_args_list if "Ulysses" in str(call)]
        assert len(logged) == (1 if rank == 0 else 0)
        if rank == 0:
            assert logged[0].args[0] == logger.INFO
            assert reason in str(logged[0]).lower()

    class _CPUContext:
        def get_exchange(self, group: dist.ProcessGroup, plan: str) -> HeadChunkedUlysses:
            exchange = HeadChunkedUlysses(group, torch.device("cpu"), plan)
            exchange.prepare()
            return exchange

    inner = VanillaAttention(num_heads=8, head_dim=16)
    q, k, v = (torch.randn(1, 2, 8 * world_size, 16) for _ in range(3))
    with (
        patch.object(logger, "_appeared_keys", set()),
        patch.object(logger, "log", wraps=logger.log) as emitted,
    ):
        attention = UlyssesAttention(
            inner,
            dist.group.WORLD,
            ulysses_head_plan="auto",
            ulysses_ce_context=_CPUContext(),
        )
        assert attention._ce_exchange.sm_count == 0
        for _ in range(2):
            assert attention(q, k, v).shape == q.shape
    check_first_reason(emitted, "at least two cuda ranks")

    class _FailingPool:
        reserved = False
        slot_nbytes = 0

        def reserve(self, *args: object, **kwargs: object) -> NoReturn:
            raise SymmMemAllocationError("test allocation failure")

    from tensorrt_llm._torch.visual_gen.ulysses_ce_context import log_ulysses_ce_fallback

    exchange = HeadChunkedUlysses(dist.group.WORLD, torch.device("cpu"), "auto")
    exchange.transport = SimpleNamespace(pool=_FailingPool(), interrupted=False, close=lambda: None)
    exchange._prepared = True
    with (
        patch.object(torch.cuda, "current_stream", return_value=object()),
        patch.object(logger, "_appeared_keys", set()),
        patch.object(logger, "log", wraps=logger.log) as emitted,
    ):
        for _ in range(2):
            assert exchange.acquire(q, (1, 1), capturing=False) is None
            assert exchange.unavailable_reason is not None
            assert "symmetric-memory allocation failed" in exchange.unavailable_reason
            log_ulysses_ce_fallback("auto", dist.group.WORLD, exchange.unavailable_reason)
    check_first_reason(emitted, "symmetric-memory allocation failed")


def _logic_ulysses_with_key_padding_mask_parity(rank, world_size):
    """UlyssesAttention forwards ``key_padding_mask`` through a2a + sharded SDPA;
    valid Q rows match plain SDPA on the unpadded prefix.

    Mirrors LTX-2 audio_attn1 under Ulysses padding: audio is padded so the
    seq dim divides ulysses_size, each rank holds
    ``[B, S_padded/U, H, D]``, and ``key_padding_mask=[B, S_padded]`` zeroes
    the padded K/V columns inside the wrapped backend. Catches regressions
    where the wrapper would consume / shadow / misalign the mask across the
    a2a + reverse-a2a pipeline.
    """
    batch = 2
    s_real = 30  # deliberately not divisible by world_size
    pad = (world_size - s_real % world_size) % world_size
    s_padded = s_real + pad
    seq_per_rank = s_padded // world_size
    num_heads = world_size * 4
    head_dim = 64
    # CPU + gloo (use_cuda=False): the test validates wrapper math, not
    # kernel perf. Forcing CPU avoids ``cuda:rank`` ordinal errors when fewer
    # GPUs are visible than spawned ranks.
    device = torch.device("cpu")

    # Identical full tensors on every rank (same seed); the [s_real, s_padded)
    # tail is junk but mask must zero its contribution.
    torch.manual_seed(42)
    x_full = torch.randn(batch, s_padded, num_heads, head_dim, device=device)
    mask = torch.zeros(batch, s_padded, dtype=torch.bool, device=device)
    mask[:, :s_real] = True

    # Reference: plain SDPA on the unpadded prefix.
    ref = F.scaled_dot_product_attention(
        x_full[:, :s_real].transpose(1, 2),
        x_full[:, :s_real].transpose(1, 2),
        x_full[:, :s_real].transpose(1, 2),
        scale=1.0 / math.sqrt(head_dim),
        dropout_p=0.0,
    ).transpose(1, 2)  # [B, s_real, H, D]

    # Wrapped path: this rank holds the [rank*seq_per_rank, (rank+1)*seq_per_rank) shard.
    inner = VanillaAttention(num_heads=num_heads // world_size, head_dim=head_dim)
    attention = UlyssesAttention(inner_backend=inner, process_group=None)
    x_shard = x_full[:, rank * seq_per_rank : (rank + 1) * seq_per_rank].contiguous()
    out_shard = attention.forward(q=x_shard, k=x_shard, v=x_shard, key_padding_mask=mask)

    # Compare this rank's valid Q rows (those that fall within s_real) to ref.
    start, end = rank * seq_per_rank, (rank + 1) * seq_per_rank
    valid_in_shard = max(0, min(end, s_real) - start)
    if valid_in_shard > 0:
        torch.testing.assert_close(
            out_shard[:, :valid_in_shard],
            ref[:, start : start + valid_in_shard],
            rtol=1e-4,
            atol=1e-4,
            msg=(
                f"Rank {rank}: UlyssesAttention with key_padding_mask diverges "
                f"from unpadded SDPA on valid Q rows"
            ),
        )


def _logic_ulysses_replicated_kv_impl(
    rank, world_size, unequal_lengths, compile_backend: str | None = None
):
    """Match unpadded SDPA with text-first K/V under Ulysses (transparent)."""
    batch = 2
    generated_len = 5
    generated_padded_len = 6
    seq_per_rank = generated_padded_len // world_size
    context_len = 4
    context_lengths = [1, context_len] if unequal_lengths else [context_len] * batch
    num_heads = world_size * 2
    head_dim = 16
    device = torch.device("cpu")

    torch.manual_seed(42)
    q_full = torch.randn(batch, generated_padded_len, num_heads, head_dim, device=device)
    k_full = torch.randn(batch, generated_padded_len, num_heads, head_dim, device=device)
    v_full = torch.randn(batch, generated_padded_len, num_heads, head_dim, device=device)
    context_k = torch.randn(batch, context_len, num_heads, head_dim, device=device)
    context_v = torch.randn(batch, context_len, num_heads, head_dim, device=device)

    start = rank * seq_per_rank
    end = start + seq_per_rank
    q_shard = q_full[:, start:end].contiguous()
    k_shard = k_full[:, start:end].contiguous()
    v_shard = v_full[:, start:end].contiguous()

    class _RecordingVanillaAttention(VanillaAttention):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.kv_seq_lens = []
            self.kv_inputs = []
            self.timesteps = []

        def forward(self, q, k, v, *, key_padding_mask=None, **kwargs):
            assert key_padding_mask is None
            self.kv_seq_lens.append(k.shape[2])
            self.kv_inputs.append((k, v))
            self.timesteps.append(kwargs.get("timestep"))
            return super().forward(q, k, v, key_padding_mask=key_padding_mask, **kwargs)

    inner = _RecordingVanillaAttention(
        num_heads=num_heads // world_size,
        head_dim=head_dim,
    )
    attention = UlyssesAttention(inner_backend=inner, process_group=None)
    compile_counter = None
    if compile_backend is not None:
        from torch._dynamo.testing import CompileCounterWithBackend

        compile_counter = CompileCounterWithBackend(compile_backend)
        run_attention = torch.compile(attention, backend=compile_counter, fullgraph=True)
    else:
        run_attention = attention
    context_lengths_host = (
        torch.tensor(context_lengths, dtype=torch.int32) if unequal_lengths else None
    )
    call_kwargs = dict(
        attention_mask=PredefinedAttentionMask.FULL,
        timestep=torch.tensor([0.25, 0.75]),
        replicated_k=context_k,
        replicated_v=context_v,
        replicated_k_lengths=context_lengths_host,
        global_generated_seq_len=generated_len,
    )
    output = run_attention(
        q_shard,
        k_shard,
        v_shard,
        **call_kwargs,
    )
    expected_kv_seq_lens = (
        [generated_len + length for length in context_lengths]
        if unequal_lengths
        else [generated_len + context_len]
    )
    assert inner.kv_seq_lens == expected_kv_seq_lens
    for call_idx, actual_timestep in enumerate(inner.timesteps):
        batch_slice = slice(call_idx, call_idx + 1) if unequal_lengths else slice(None)
        torch.testing.assert_close(actual_timestep, call_kwargs["timestep"][batch_slice])

    head_start = rank * (num_heads // world_size)
    head_end = head_start + num_heads // world_size
    for call_idx, (k_input, v_input) in enumerate(inner.kv_inputs):
        batch_slice = slice(call_idx, call_idx + 1) if unequal_lengths else slice(None)
        text_len = context_lengths[call_idx]
        for actual, context in ((k_input, context_k), (v_input, context_v)):
            expected_text = context[batch_slice, :text_len, head_start:head_end].transpose(1, 2)
            torch.testing.assert_close(actual[:, :, :text_len], expected_text, rtol=0, atol=0)

    reference = []
    for batch_idx, text_len in enumerate(context_lengths):
        k_valid = torch.cat(
            [
                context_k[batch_idx : batch_idx + 1, :text_len],
                k_full[batch_idx : batch_idx + 1, :generated_len],
            ],
            dim=1,
        )
        v_valid = torch.cat(
            [
                context_v[batch_idx : batch_idx + 1, :text_len],
                v_full[batch_idx : batch_idx + 1, :generated_len],
            ],
            dim=1,
        )
        reference.append(
            F.scaled_dot_product_attention(
                q_full[batch_idx : batch_idx + 1, :generated_len].transpose(1, 2),
                k_valid.transpose(1, 2),
                v_valid.transpose(1, 2),
                scale=1.0 / math.sqrt(head_dim),
                dropout_p=0.0,
            ).transpose(1, 2)
        )
    reference = torch.cat(reference, dim=0)

    valid_in_shard = max(0, min(end, generated_len) - start)
    if valid_in_shard > 0:
        torch.testing.assert_close(
            output[:, :valid_in_shard],
            reference[:, start : start + valid_in_shard],
            rtol=1e-4,
            atol=1e-4,
            msg=f"Rank {rank}: replicated K/V padding changed Ulysses attention output",
        )

    if compile_counter is not None:
        assert compile_counter.frame_count == 1, "fullgraph must compile exactly one graph"
        has_replicated_kv_op = any(
            "visual_gen_replicated_kv_attention" in str(node.target)
            for node in compile_counter.graphs[0].graph.nodes
        )
        assert has_replicated_kv_op == unequal_lengths, "only unequal lengths need the opaque op"
        if unequal_lengths:
            # Same shapes, different lengths: empty prefix, then a uniform batch.
            for lengths in ([context_len, 0], [2, 2]):
                call_kwargs["replicated_k_lengths"] = torch.tensor(lengths, dtype=torch.int32)
                inner.kv_seq_lens.clear()
                next_output = run_attention(q_shard, k_shard, v_shard, **call_kwargs)
                expected_calls = lengths if lengths[0] != lengths[1] else lengths[:1]
                assert inner.kv_seq_lens == [generated_len + length for length in expected_calls]
                eager_output = attention(q_shard, k_shard, v_shard, **call_kwargs)
                torch.testing.assert_close(next_output, eager_output, rtol=1e-4, atol=1e-4)
                cosine = F.cosine_similarity(next_output.flatten(), eager_output.flatten(), dim=0)
                reference_norm = eager_output.norm()
                assert reference_norm > 0, "random-input attention reference must have nonzero norm"
                relative_l2 = (next_output - eager_output).norm() / reference_norm
                max_error = (next_output - eager_output).abs().max()
                evidence = (
                    f"Rank {rank}: fullgraph Ulysses {compile_backend}, "
                    f"dtype={next_output.dtype}, shape={tuple(next_output.shape)}, "
                    f"lengths={lengths}, relative L2={relative_l2}, cosine={cosine}, "
                    f"max error={max_error}"
                )
                print(evidence)
                assert cosine >= 0.9999, evidence
                assert relative_l2 <= 1e-2, evidence
                assert max_error <= 1e-3, evidence
                assert compile_counter.frame_count == 1, (
                    "text lengths must not specialize the graph"
                )


def _logic_ulysses_replicated_kv_unequal_lengths(rank, world_size):
    _logic_ulysses_replicated_kv_impl(rank, world_size, unequal_lengths=True)


def _logic_ulysses_replicated_kv_equal_lengths(rank, world_size):
    _logic_ulysses_replicated_kv_impl(rank, world_size, unequal_lengths=False)


def _logic_ulysses_invalid_heads(rank, world_size):
    """Invalid head count (not divisible by world_size) cannot be sharded."""
    assert rank >= 0 and rank < world_size

    num_heads = world_size * 4 + 1  # Not divisible
    head_dim = 64

    # With the decorator pattern, the caller is responsible for sharding heads.
    # num_heads // world_size truncates, so the wrapper's computed full head
    # count won't match the original.
    sharded_heads = num_heads // world_size
    inner = VanillaAttention(num_heads=sharded_heads, head_dim=head_dim)
    attention = UlyssesAttention(inner_backend=inner, process_group=None)
    assert attention.num_heads != num_heads  # Truncation means mismatch


def _logic_different_batch_sizes(rank, world_size):
    """Various batch sizes."""
    num_heads = world_size * 4
    head_dim = 64
    seq_per_rank = 8
    device = torch.device(f"cuda:{rank}") if torch.cuda.is_available() else torch.device("cpu")

    inner = VanillaAttention(num_heads=num_heads // world_size, head_dim=head_dim)
    attention = UlyssesAttention(
        inner_backend=inner,
        process_group=None,
    )

    for batch_size in [1, 2, 4, 8]:
        q = torch.randn(batch_size, seq_per_rank, num_heads, head_dim, device=device)
        k = torch.randn(batch_size, seq_per_rank, num_heads, head_dim, device=device)
        v = torch.randn(batch_size, seq_per_rank, num_heads, head_dim, device=device)

        output = attention(q, k, v)
        assert output.shape == q.shape


def _logic_different_head_dims(rank, world_size):
    """Various head dims."""
    batch = 2
    seq_per_rank = 8
    num_heads = world_size * 4
    device = torch.device(f"cuda:{rank}") if torch.cuda.is_available() else torch.device("cpu")

    for head_dim in [32, 64, 128]:
        inner = VanillaAttention(num_heads=num_heads // world_size, head_dim=head_dim)
        attention = UlyssesAttention(
            inner_backend=inner,
            process_group=None,
        )

        q = torch.randn(batch, seq_per_rank, num_heads, head_dim, device=device)
        k = torch.randn(batch, seq_per_rank, num_heads, head_dim, device=device)
        v = torch.randn(batch, seq_per_rank, num_heads, head_dim, device=device)

        output = attention(q, k, v)
        assert output.shape == q.shape


def _logic_world_size_4(rank, world_size):
    """4-GPU test."""
    batch = 2
    seq_per_rank = 16
    num_heads = world_size * 8  # 32 heads total
    head_dim = 64

    device = torch.device(f"cuda:{rank}") if torch.cuda.is_available() else torch.device("cpu")

    inner = VanillaAttention(num_heads=num_heads // world_size, head_dim=head_dim)
    attention = UlyssesAttention(
        inner_backend=inner,
        process_group=None,
    )

    q = torch.randn(batch, seq_per_rank, num_heads, head_dim, device=device)
    k = torch.randn(batch, seq_per_rank, num_heads, head_dim, device=device)
    v = torch.randn(batch, seq_per_rank, num_heads, head_dim, device=device)

    output = attention(q, k, v)
    assert output.shape == q.shape


def _logic_a2a_5d_seq_to_head(rank, world_size):
    """all_to_all_5d: scatter heads, gather sequence."""
    batch = 2
    seq_per_rank = 4
    qkv_count = 3
    heads = world_size * 4
    head_dim = 64

    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")

    input_tensor = torch.randn(batch, seq_per_rank, qkv_count, heads, head_dim, device=device)

    output = all_to_all_5d(input_tensor, scatter_dim=3, gather_dim=1, process_group=None)

    expected_shape = (
        batch,
        seq_per_rank * world_size,
        qkv_count,
        heads // world_size,
        head_dim,
    )
    assert output.shape == expected_shape, (
        f"Rank {rank}: Expected {expected_shape}, got {output.shape}"
    )


def _logic_a2a_5d_head_to_seq(rank, world_size):
    """all_to_all_5d: scatter sequence, gather heads."""
    batch = 2
    seq = 16
    qkv_count = 3
    heads_per_rank = 2
    head_dim = 64

    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")

    input_tensor = torch.randn(batch, seq, qkv_count, heads_per_rank, head_dim, device=device)

    output = all_to_all_5d(input_tensor, scatter_dim=1, gather_dim=3, process_group=None)

    expected_shape = (
        batch,
        seq // world_size,
        qkv_count,
        heads_per_rank * world_size,
        head_dim,
    )
    assert output.shape == expected_shape, (
        f"Rank {rank}: Expected {expected_shape}, got {output.shape}"
    )


def _logic_a2a_5d_roundtrip(rank, world_size):
    """all_to_all_5d: forward and backward are inverses."""
    batch = 2
    seq_per_rank = 4
    qkv_count = 3
    heads = world_size * 4
    head_dim = 64

    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")

    original = torch.randn(batch, seq_per_rank, qkv_count, heads, head_dim, device=device)

    intermediate = all_to_all_5d(original, scatter_dim=3, gather_dim=1, process_group=None)
    reconstructed = all_to_all_5d(intermediate, scatter_dim=1, gather_dim=3, process_group=None)

    assert reconstructed.shape == original.shape
    torch.testing.assert_close(reconstructed, original, rtol=1e-5, atol=1e-5)


class _FusedVanillaAttention(AttentionBackend):
    """Test-only backend that supports fused QKV to exercise the 5D A2A path."""

    def __init__(self, num_heads: int, head_dim: int):
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = 1.0 / math.sqrt(head_dim)
        self._preferred_layout = AttentionTensorLayout.NHD

    def forward(self, q, k=None, v=None, **kwargs):
        if k is None and v is None:
            q_t, k_t, v_t = q[:, :, 0], q[:, :, 1], q[:, :, 2]
        else:
            q_t, k_t, v_t = q, k, v
        q_t = q_t.transpose(1, 2)
        k_t = k_t.transpose(1, 2)
        v_t = v_t.transpose(1, 2)
        out = F.scaled_dot_product_attention(q_t, k_t, v_t, scale=self.scale)
        return out.transpose(1, 2).contiguous()

    @property
    def preferred_layout(self) -> AttentionTensorLayout:
        return self._preferred_layout

    @classmethod
    def support_fused_qkv(cls) -> bool:
        return True


def _logic_ulysses_fused_vs_unfused(rank, world_size):
    """Fused 5D A2A (auto-selected via support_fused_qkv) matches unfused 4D path."""
    batch = 2
    seq_per_rank = 8
    num_heads = world_size * 4
    head_dim = 64

    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(42 + rank)
    q = torch.randn(batch, seq_per_rank, num_heads, head_dim, device=device)
    k = torch.randn(batch, seq_per_rank, num_heads, head_dim, device=device)
    v = torch.randn(batch, seq_per_rank, num_heads, head_dim, device=device)

    inner_unfused = VanillaAttention(num_heads=num_heads // world_size, head_dim=head_dim)
    attn_unfused = UlyssesAttention(
        inner_backend=inner_unfused,
        process_group=None,
    )

    inner_fused = _FusedVanillaAttention(num_heads=num_heads // world_size, head_dim=head_dim)
    attn_fused = UlyssesAttention(
        inner_backend=inner_fused,
        process_group=None,
    )

    out_unfused = attn_unfused(q, k, v)
    out_fused = attn_fused(q, k, v)

    torch.testing.assert_close(
        out_fused,
        out_unfused,
        rtol=1e-4,
        atol=1e-4,
        msg=f"Rank {rank}: Fused 5D A2A output differs from unfused 4D path",
    )


def _logic_ulysses_fused_vs_standard(rank, world_size):
    """Fused 5D A2A matches standard full-sequence attention."""
    batch = 2
    seq_per_rank = 8
    seq_full = seq_per_rank * world_size
    num_heads = world_size * 4
    head_dim = 64

    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(42)
    q_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device)
    k_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device)
    v_full = torch.randn(batch, seq_full, num_heads, head_dim, device=device)

    q_shard = q_full[:, rank * seq_per_rank : (rank + 1) * seq_per_rank].contiguous()
    k_shard = k_full[:, rank * seq_per_rank : (rank + 1) * seq_per_rank].contiguous()
    v_shard = v_full[:, rank * seq_per_rank : (rank + 1) * seq_per_rank].contiguous()

    inner = _FusedVanillaAttention(num_heads=num_heads // world_size, head_dim=head_dim)
    attn_fused = UlyssesAttention(
        inner_backend=inner,
        process_group=None,
    )

    fused_output = attn_fused(q_shard, k_shard, v_shard)

    q_std = q_full.transpose(1, 2)
    k_std = k_full.transpose(1, 2)
    v_std = v_full.transpose(1, 2)
    std_output = F.scaled_dot_product_attention(
        q_std, k_std, v_std, scale=1.0 / math.sqrt(head_dim), dropout_p=0.0
    )
    std_output = std_output.transpose(1, 2).contiguous()

    expected_shard = std_output[:, rank * seq_per_rank : (rank + 1) * seq_per_rank]
    torch.testing.assert_close(
        fused_output,
        expected_shard,
        rtol=1e-4,
        atol=1e-4,
        msg=f"Rank {rank}: Fused 5D Ulysses output differs from standard attention",
    )


# =============================================================================
# Test classes
# =============================================================================


class TestAllToAll4D:
    """Tests for all_to_all_4d function."""

    def test_all_to_all_4d_sequence_to_head(self):
        """Test sequence sharding to head sharding transformation."""
        run_test_in_distributed(world_size=2, test_fn=_logic_a2a_seq_to_head, use_cuda=True)

    def test_all_to_all_4d_head_to_sequence(self):
        """Test head sharding to sequence sharding transformation."""
        run_test_in_distributed(world_size=2, test_fn=_logic_a2a_head_to_seq, use_cuda=True)

    def test_all_to_all_4d_roundtrip(self):
        """Test that forward and backward all-to-all are inverses."""
        run_test_in_distributed(world_size=2, test_fn=_logic_a2a_roundtrip, use_cuda=True)

    def test_all_to_all_4d_single_process(self):
        """Test that single process returns input unchanged."""
        run_test_in_distributed(world_size=1, test_fn=_logic_a2a_single_process, use_cuda=True)


class TestAllToAll5D:
    """Tests for all_to_all_5d function."""

    def test_all_to_all_5d_scatter_heads_gather_seq(self):
        """Test 5D all-to-all: scatter heads, gather sequence."""
        run_test_in_distributed(world_size=2, test_fn=_logic_a2a_5d_seq_to_head, use_cuda=True)

    def test_all_to_all_5d_scatter_seq_gather_heads(self):
        """Test 5D all-to-all: scatter sequence, gather heads."""
        run_test_in_distributed(world_size=2, test_fn=_logic_a2a_5d_head_to_seq, use_cuda=True)

    def test_all_to_all_5d_roundtrip(self):
        """Test that forward and backward 5D all-to-all are inverses."""
        run_test_in_distributed(world_size=2, test_fn=_logic_a2a_5d_roundtrip, use_cuda=True)


class TestUlyssesAttention:
    """Tests for UlyssesAttention module."""

    def test_ulysses_attention_initialization(self):
        """Test UlyssesAttention initialization."""
        run_test_in_distributed(world_size=2, test_fn=_logic_ulysses_init, use_cuda=True)

    def test_ulysses_attention_forward(self):
        """Test UlyssesAttention forward pass."""
        run_test_in_distributed(world_size=2, test_fn=_logic_ulysses_forward, use_cuda=True)

    def test_ulysses_attention_with_mask(self):
        """Test UlyssesAttention with attention mask."""
        run_test_in_distributed(world_size=2, test_fn=_logic_ulysses_with_mask, use_cuda=True)

    def test_ulysses_vs_standard_attention_multi_gpu(self):
        """Compare UlyssesAttention across GPUs with standard attention on full sequence."""
        run_test_in_distributed(
            world_size=2, test_fn=_logic_ulysses_vs_standard_multi_gpu, use_cuda=True
        )

    @pytest.mark.parametrize("world_size", [2, 4])
    def test_head_chunked_exchange(self, world_size: int) -> None:
        _run_ce_test(_logic_head_chunked_exchange, world_size=world_size)

    def test_stream_handoff_and_terminal_failure(self) -> None:
        _run_ce_test(_logic_stream_handoff_and_terminal_failure)

    def test_graph_replay_stream_handoff(self) -> None:
        _run_ce_test(_logic_graph_replay_stream_handoff)

    def test_whole_group_dynamic_fp8(self) -> None:
        _run_ce_test(_logic_whole_group_dynamic_fp8, world_size=4)

    def test_trtllm_bf16_head_groups(self) -> None:
        _run_ce_test(_logic_trtllm_bf16_head_groups)

    def test_trtllm_fp8_whole_ce(self) -> None:
        _run_ce_test(_logic_trtllm_fp8_whole_ce)

    def test_cudnn_fp8_whole_ce(self) -> None:
        _run_ce_test(_logic_cudnn_fp8_whole_ce)

    def test_compiled_head_groups_and_graph_replay(self) -> None:
        _run_ce_test(_logic_compiled_head_groups)

    @pytest.mark.cpu_only
    def test_explicit_head_plan_subgroup_rejected(self) -> None:
        run_test_in_distributed(
            world_size=4,
            test_fn=_logic_explicit_head_plan_subgroup_rejected,
            use_cuda=False,
        )

    @pytest.mark.cpu_only
    def test_fullgraph_plan_validation(self) -> None:
        run_test_in_distributed(
            world_size=2, test_fn=_logic_fullgraph_plan_validation, use_cuda=False
        )

    @pytest.mark.cpu_only
    def test_ce_call_eligibility(self) -> None:
        run_test_in_distributed(world_size=2, test_fn=_logic_ce_call_eligibility, use_cuda=False)

    @pytest.mark.cpu_only
    def test_ce_first_cause_log_once(self) -> None:
        run_test_in_distributed(
            world_size=2, test_fn=_logic_ce_first_cause_log_once, use_cuda=False
        )

    def test_ulysses_with_key_padding_mask_parity(self):
        """Padded Q=K=V + key_padding_mask: valid Q rows match unpadded SDPA.

        Verifies that ``UlyssesAttention`` correctly forwards
        ``key_padding_mask`` through its a2a + sharded SDPA + reverse-a2a
        pipeline (the audio_attn1 path under Ulysses with audio padding).
        ws=2 exercises a single sharding boundary; CPU + gloo so the test
        runs without GPUs.
        """
        run_test_in_distributed(
            world_size=2,
            test_fn=_logic_ulysses_with_key_padding_mask_parity,
            use_cuda=False,
        )

    def test_ulysses_attention_invalid_heads(self):
        """Test that invalid head count raises error."""
        run_test_in_distributed(world_size=2, test_fn=_logic_ulysses_invalid_heads, use_cuda=False)

    def test_ulysses_fused_vs_unfused(self):
        """Test fused 5D A2A (auto-selected) matches unfused 4D path."""
        run_test_in_distributed(
            world_size=2, test_fn=_logic_ulysses_fused_vs_unfused, use_cuda=True
        )

    def test_ulysses_fused_vs_standard_attention(self):
        """Test fused 5D A2A matches standard full-sequence attention."""
        run_test_in_distributed(
            world_size=2, test_fn=_logic_ulysses_fused_vs_standard, use_cuda=True
        )


class TestUlyssesAttentionEdgeCases:
    """Edge case tests for UlyssesAttention."""

    def test_different_batch_sizes(self):
        """Test with various batch sizes."""
        run_test_in_distributed(world_size=2, test_fn=_logic_different_batch_sizes, use_cuda=True)

    def test_different_head_dims(self):
        """Test with various head dims."""
        run_test_in_distributed(world_size=2, test_fn=_logic_different_head_dims, use_cuda=True)

    def test_world_size_4(self):
        """Test with 4 GPUs."""
        run_test_in_distributed(world_size=4, test_fn=_logic_world_size_4, use_cuda=True)


# =============================================================================
# TRTLLM per-tensor FP8 attention (SM107): FP8 Q/K/V through the Ulysses
# all-to-all, and Attention2D routed to cuDNN FP8.
# =============================================================================

FP8_HEAD_DIM = 128
FP8_HEADS = 40
FP8_RECIPE = QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8")


def _run_fp8(world_size, fn, **kwargs):
    """Run ``fn`` on ``world_size`` ranks; skips without SM107 or enough GPUs."""
    if not torch.cuda.is_available() or get_sm_version() != 107:
        pytest.skip("trtllm-gen dense FP8 attention serves the per-tensor FP8 recipe on SM107")
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"Test requires {world_size} GPUs, only {torch.cuda.device_count()} available")
    run_distributed(world_size, fn, dist_backend="nccl", preload=("tensorrt_llm",), **kwargs)


def _fp8_cosine(a, b):
    """Cosine similarity of two tensors in fp32."""
    return F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


def _fp8_config(backend, vgm=None, quant_attention_config=FP8_RECIPE):
    """Model config for a Wan-sized attention layer with the FP8 recipe."""
    config = DiffusionModelConfig(
        pretrained_config=SimpleNamespace(
            hidden_size=FP8_HEADS * FP8_HEAD_DIM,
            num_attention_heads=FP8_HEADS,
            attention_head_dim=FP8_HEAD_DIM,
            eps=1e-6,
        ),
        attention=AttentionConfig(backend=backend, quant_attention_config=quant_attention_config),
    )
    if vgm is not None:
        config.mapping = vgm.to_llm_mapping()
        config.visual_gen_mapping = vgm
    config.attention_metadata_state = create_attention_metadata_state()
    return config


def _fp8_wan_self_attention(config, enable_sequence_parallel, norm_gain=1.0):
    """Wan self-attention with fused QKV, QK norm and RoPE and seeded weights."""
    attn = Attention(
        hidden_size=FP8_HEADS * FP8_HEAD_DIM,
        num_attention_heads=FP8_HEADS,
        qkv_mode=QKVMode.FUSE_QKV,
        qk_norm=True,
        qk_norm_mode="full",
        fuse_qk_norm_rope=True,
        config=config,
        enable_sequence_parallel=enable_sequence_parallel,
    ).cuda()
    g = torch.Generator(device="cuda").manual_seed(7)
    with torch.no_grad():
        for name, p in attn.named_parameters():
            if "norm" in name:
                p.copy_(norm_gain * (1.0 + 0.1 * torch.randn(p.shape, device="cuda", generator=g)))
            else:
                p.copy_(0.02 * torch.randn(p.shape, device="cuda", generator=g))
    return attn


def _fp8_inputs(batch, seq):
    """Seeded hidden states and Wan RoPE tables for ``seq`` tokens."""
    g = torch.Generator(device="cuda").manual_seed(11)
    hidden = torch.randn(
        batch, seq, FP8_HEADS * FP8_HEAD_DIM, device="cuda", generator=g
    ).bfloat16()
    pos = torch.arange(seq, dtype=torch.float64)
    inv = 1.0 / (10000 ** (torch.arange(0, FP8_HEAD_DIM, 2, dtype=torch.float64) / FP8_HEAD_DIM))
    angles = torch.outer(pos, inv)
    cos = angles.cos().repeat_interleave(2, dim=-1).float().view(1, seq, 1, FP8_HEAD_DIM).cuda()
    sin = angles.sin().repeat_interleave(2, dim=-1).float().view(1, seq, 1, FP8_HEAD_DIM).cuda()
    return hidden, cos, sin


def _logic_ulysses_matches_single_gpu(rank, world_size, *, batch):
    """Ulysses FP8 output and V scale match the single-GPU layer."""
    seq = 1560 * world_size
    shard = seq // world_size
    rows = slice(rank * shard, (rank + 1) * shard)
    vgm = VisualGenMapping(world_size=world_size, rank=rank, ulysses_size=world_size)
    attn = _fp8_wan_self_attention(_fp8_config("TRTLLM", vgm), enable_sequence_parallel=True)
    assert isinstance(attn.attn, UlyssesAttention)
    assert attn._fp8_qkv_producer

    hidden, cos, sin = _fp8_inputs(batch, seq)
    local, local_cos, local_sin = hidden[:, rows], cos[:, rows], sin[:, rows]
    with torch.no_grad():
        out = attn(local.contiguous(), freqs=(local_cos, local_sin))

        # One V scale on every rank: the group maximum.
        qkv = attn.qkv_proj(local.contiguous()).view(batch * shard, -1)
        amax = attn.attn.fp8_v_amax(qkv, FP8_HEADS, FP8_HEAD_DIM)
        gathered = [torch.empty_like(amax) for _ in range(world_size)]
        dist.all_gather(gathered, amax)
        for other in gathered:
            assert torch.equal(other, amax)

        single = _fp8_wan_self_attention(_fp8_config("TRTLLM"), enable_sequence_parallel=False)
        assert single._fp8_qkv_producer
        single.load_state_dict(attn.state_dict())
        ref = single(hidden, freqs=(cos, sin))[:, rows]
        full_qkv = single.qkv_proj(hidden).view(batch * seq, -1)
        assert torch.equal(amax, torch.ops.trtllm.dit_v_amax(full_qkv, FP8_HEADS, FP8_HEAD_DIM))

    assert out.shape == ref.shape
    assert _fp8_cosine(out, ref) > 0.9999, f"rank {rank}: cosine {_fp8_cosine(out, ref)}"


def _logic_ulysses_cuda_graph(rank, world_size):
    """Ulysses FP8 graph replays equal eager."""
    batch, seq = 1, 1560 * world_size
    shard = seq // world_size
    rows = slice(rank * shard, (rank + 1) * shard)
    vgm = VisualGenMapping(world_size=world_size, rank=rank, ulysses_size=world_size)
    attn = _fp8_wan_self_attention(_fp8_config("TRTLLM", vgm), enable_sequence_parallel=True)
    hidden, cos, sin = _fp8_inputs(batch, seq)
    local = hidden[:, rows].contiguous()
    freqs = (cos[:, rows].contiguous(), sin[:, rows].contiguous())
    with torch.no_grad():
        eager = attn(local, freqs=freqs)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            attn(local, freqs=freqs)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = attn(local, freqs=freqs)
        for _ in range(10):
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(captured, eager), f"rank {rank}: replay differs from eager"


def _logic_attn2d_runs_on_cudnn_fp8(rank, world_size):
    """Attention2D keeps cuDNN FP8 and matches the BF16 single-GPU layer."""
    batch, seq = 1, 1560 * world_size
    shard = seq // world_size
    rows = slice(rank * shard, (rank + 1) * shard)
    vgm = VisualGenMapping(world_size=world_size, rank=rank, attn2d_row_size=2, attn2d_col_size=2)
    # Peaked attention (QK norm gain 2): each rank's partial output differs from the others, so
    # the result depends on merging the partials with the right LSE.
    attn = _fp8_wan_self_attention(
        _fp8_config("TRTLLM", vgm), enable_sequence_parallel=True, norm_gain=2.0
    )
    assert isinstance(attn.attn, Attention2DAttention)
    assert isinstance(attn.attn.inner_backend, CuDNNAttention)
    assert attn.attn.inner_backend.quant_dtype == "fp8"
    assert not attn._fp8_qkv_producer

    hidden, cos, sin = _fp8_inputs(batch, seq)
    with torch.no_grad():
        out = attn(hidden[:, rows].contiguous(), freqs=(cos[:, rows], sin[:, rows]))
        single = _fp8_wan_self_attention(
            _fp8_config("CUDNN", quant_attention_config=None),
            enable_sequence_parallel=False,
        )
        single.load_state_dict(attn.state_dict())
        ref = single(hidden, freqs=(cos, sin))[:, rows]
    # BF16 single-GPU reference: single-GPU cuDNN FP8 reaches ~0.995 here and a mis-merged LSE ~0.85.
    assert _fp8_cosine(out, ref) > 0.99, f"rank {rank}: cosine {_fp8_cosine(out, ref)}"


@pytest.mark.parametrize("world_size,batch", [(2, 1), (4, 2)])
def test_ulysses_fp8_matches_single_gpu(world_size, batch):
    """Ulysses FP8 attention matches one GPU."""
    _run_fp8(world_size, _logic_ulysses_matches_single_gpu, batch=batch)


def test_ulysses_fp8_cuda_graph_replay():
    """Ulysses FP8 attention under CUDA graph replay."""
    _run_fp8(2, _logic_ulysses_cuda_graph)


def test_attn2d_fp8_runs_on_cudnn():
    """Attention2D with the FP8 recipe on cuDNN FP8."""
    _run_fp8(4, _logic_attn2d_runs_on_cudnn_fp8)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
