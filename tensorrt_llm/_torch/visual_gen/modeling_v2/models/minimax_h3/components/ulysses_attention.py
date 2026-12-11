# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
import torch.distributed as dist
import torch.nn.functional as F

from ..ops.ulysses_qkv import (
    exchange_shards,
    h3_ulysses_p2p_out,
    h3_ulysses_p2p_qkv,
    register_ulysses_p2p_group,
    ulysses_qkv_all_to_all,
    ulysses_unscatter_qkv,
)


class H3UlyssesAttention:
    """Convert rank-local sequence rows to rank-local heads for one H3 attention call."""

    heads_first = False

    def __init__(self, inner, group, stream):
        self.inner = inner
        self.group = group
        self.size = dist.get_world_size(group)
        self.inner_heads_first = inner.heads_first
        self.group_name = getattr(group, "group_name", None)
        if self.size > 1 and isinstance(self.group_name, str) and self.group_name:
            register_ulysses_p2p_group(self.group_name, group)
        self.supports_return_unpadded = bool(getattr(inner, "supports_return_unpadded", False))
        if stream is not None:
            self._boxed_group = group.boxed()
            self._stream = stream

    def _output(self, out, batch, seq):
        if self.inner_heads_first:
            out = out.transpose(1, 2)
        out = out.reshape(batch, seq, self.inner.num_heads, self.inner.head_dim).contiguous()
        return exchange_shards(out, self.group, scatter_dim=1, gather_dim=2)

    def _run(self, q, k, v, batch, seq, kwargs):
        kwargs.update(batch_size=batch, seq_len=seq, seq_len_kv=seq)
        return self._output(self.inner.forward(q=q, k=k, v=v, **kwargs), batch, seq)

    def forward_from_qkv(self, q_r, k_r, v_r, *, batch, local_rows, **kwargs):
        seq = local_rows * self.size
        kwargs.update(batch_size=batch, seq_len=seq, seq_len_kv=seq)
        if self.supports_return_unpadded:
            kwargs["return_unpadded"] = True
        out = self.inner.forward(q=q_r, k=k_r, v=v_r, **kwargs)
        if h3_ulysses_p2p_out.can_use(out, group_name=self.group_name, world_size=self.size):
            assert self.group_name is not None
            return h3_ulysses_p2p_out(
                out, self.group_name, self.inner_heads_first, local_rows, self.size
            )
        s_dim = 2 if self.inner_heads_first else 1
        if out.shape[s_dim] < seq:
            pad = (
                (0, 0, 0, seq - out.shape[s_dim])
                if self.inner_heads_first
                else (0, 0, 0, 0, 0, seq - out.shape[s_dim])
            )
            out = F.pad(out, pad)
        return self._output(out, batch, seq)

    def forward(self, q, k, v, **kwargs):
        batch, local_rows = q.shape[:2]
        seq = local_rows * self.size
        if self.inner.support_fused_qkv():
            qkv = exchange_shards(
                torch.stack((q, k, v), dim=2), self.group, scatter_dim=3, gather_dim=1
            )
            return self._run(qkv, None, None, batch, seq, kwargs)
        if h3_ulysses_p2p_qkv.can_use(q, k, v, group_name=self.group_name, world_size=self.size):
            assert self.group_name is not None
            qkv = h3_ulysses_p2p_qkv(q, k, v, self.group_name, self.inner_heads_first, self.size)
            return self.forward_from_qkv(
                qkv[0], qkv[1], qkv[2], batch=batch, local_rows=local_rows, **kwargs
            )
        q, k, v = ulysses_qkv_all_to_all(q, k, v, self.group, self.inner_heads_first)
        return self._run(q, k, v, batch, seq, kwargs)

    @torch.compiler.disable(recursive=False)
    def _push(self, tensor: torch.Tensor) -> torch.Tensor:
        recv, ticket = torch.ops.trtllm.ulysses_a2a_async_prepare(tensor, self._boxed_group)
        ready = torch.cuda.Event()
        ready.record()
        with torch.cuda.stream(self._stream):
            ready.wait()
            torch.ops.trtllm.ulysses_a2a_async_push(ticket, self._boxed_group)
        return recv

    @torch.compiler.disable(recursive=False)
    def _wait_for_qkv(self) -> None:
        with torch.cuda.stream(self._stream):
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


def wrap_parallel_attention(inner, *, visual_gen_mapping, async_ulysses, config):
    if visual_gen_mapping is None or visual_gen_mapping.ulysses_size == 1:
        return inner
    stream = None
    if async_ulysses:
        if config.attention_metadata_state is None:
            config.attention_metadata_state = {}
        streams = config.attention_metadata_state.setdefault("h3_ulysses_streams", {})
        device = torch.cuda.current_device()
        if device not in streams:
            streams[device] = torch.cuda.Stream(device=device)
        stream = streams[device]
    return H3UlyssesAttention(inner, visual_gen_mapping.ulysses_group, stream)
