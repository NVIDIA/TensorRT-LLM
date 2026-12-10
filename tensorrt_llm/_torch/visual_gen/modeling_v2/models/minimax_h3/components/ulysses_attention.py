# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
import torch.distributed as dist

from ..ops.ulysses_qkv import exchange_shards, ulysses_qkv_all_to_all, ulysses_unscatter_qkv


class H3UlyssesAttention:
    """Convert rank-local sequence rows to rank-local heads for one H3 attention call."""

    heads_first = False

    def __init__(self, inner, group, stream=None, *, runtime=None, async_ulysses=False):
        self.inner = inner
        self.group = group
        self.size = dist.get_world_size(group)
        self.inner_heads_first = inner.heads_first
        self._runtime = runtime
        self._stream = stream
        if async_ulysses or stream is not None:
            self._boxed_group = group.boxed()

    def _get_stream(self) -> torch.cuda.Stream:
        if self._stream is not None:
            return self._stream
        if self._runtime is None:
            raise RuntimeError("Async Ulysses attention requires a CUDA stream or runtime.")
        return self._runtime.get_ulysses_stream()

    def _output(self, out, batch, seq):
        if self.inner_heads_first:
            out = out.transpose(1, 2)
        out = out.reshape(batch, seq, self.inner.num_heads, self.inner.head_dim).contiguous()
        return exchange_shards(out, self.group, scatter_dim=1, gather_dim=2)

    def _run(self, q, k, v, batch, seq, kwargs):
        kwargs.update(batch_size=batch, seq_len=seq, seq_len_kv=seq)
        return self._output(self.inner.forward(q=q, k=k, v=v, **kwargs), batch, seq)

    def forward(self, q, k, v, **kwargs):
        batch, local_rows = q.shape[:2]
        seq = local_rows * self.size
        if self.inner.support_fused_qkv():
            qkv = exchange_shards(
                torch.stack((q, k, v), dim=2), self.group, scatter_dim=3, gather_dim=1
            )
            return self._run(qkv, None, None, batch, seq, kwargs)
        q, k, v = ulysses_qkv_all_to_all(q, k, v, self.group, self.inner_heads_first)
        return self._run(q, k, v, batch, seq, kwargs)

    @torch.compiler.disable(recursive=False)
    def _push(self, tensor: torch.Tensor) -> torch.Tensor:
        recv, ticket = torch.ops.trtllm.ulysses_a2a_async_prepare(tensor, self._boxed_group)
        ready = torch.cuda.Event()
        ready.record()
        with torch.cuda.stream(self._get_stream()):
            ready.wait()
            torch.ops.trtllm.ulysses_a2a_async_push(ticket, self._boxed_group)
        return recv

    @torch.compiler.disable(recursive=False)
    def _wait_for_qkv(self) -> None:
        with torch.cuda.stream(self._get_stream()):
            for _ in range(3):
                torch.ops.trtllm.ulysses_a2a_async_barrier(self._boxed_group, 60000)
            done = torch.cuda.Event()
            done.record()
        torch.cuda.current_stream().wait_event(done)

    def forward_async(self, compute_q, compute_k, compute_v, **kwargs):
        v = self._push(compute_v())
        q = self._push(compute_q())
        k = self._push(compute_k())
        self._wait_for_qkv()
        _, batch, rows, _, _ = q.shape
        # Async prepare returns each receive at the base of its symmetric-memory allocation.
        q, k, v = ulysses_unscatter_qkv(q, k, v, self.inner_heads_first, aligned_receives=True)
        return self._run(q, k, v, batch, self.size * rows, kwargs)


def wrap_parallel_attention(inner, *, visual_gen_mapping, async_ulysses, runtime=None):
    if visual_gen_mapping is None or visual_gen_mapping.ulysses_size == 1:
        return inner
    if async_ulysses:
        if runtime is not None:
            return H3UlyssesAttention(
                inner, visual_gen_mapping.ulysses_group, runtime=runtime, async_ulysses=True
            )
        stream = torch.cuda.Stream(device=torch.cuda.current_device())
        return H3UlyssesAttention(
            inner, visual_gen_mapping.ulysses_group, stream=stream, async_ulysses=True
        )
    return H3UlyssesAttention(inner, visual_gen_mapping.ulysses_group)
