# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
import torch.distributed as dist

from ..ops.ulysses_qkv import exchange_shards, ulysses_qkv_all_to_all, ulysses_unscatter_qkv


class H3UlyssesAttention:
    """Convert rank-local sequence rows to rank-local heads for one H3 attention call."""

    heads_first = False

    def __init__(self, inner, group, stream=None):
        self.inner = inner
        self.group = group
        self.size = dist.get_world_size(group)
        self.inner_heads_first = inner.heads_first
        self._ulysses_rank_cache = None
        if stream is not None:
            self._boxed_group = group.boxed()
            self._stream = stream

    @property
    def world_size(self) -> int:
        return self.size

    @property
    def process_group(self):
        return self.group

    @property
    def inner_backend(self):
        return self.inner

    @property
    def sharded_num_heads(self) -> int:
        return self.inner.num_heads

    @property
    def head_dim(self) -> int:
        return self.inner.head_dim

    @property
    def _ulysses_rank(self) -> int:
        if self._ulysses_rank_cache is None:
            self._ulysses_rank_cache = dist.get_rank(self.group)
        return self._ulysses_rank_cache

    def _output(self, out, batch, seq):
        if self.inner_heads_first:
            out = out.transpose(1, 2)
        out = out.reshape(batch, seq, self.inner.num_heads, self.inner.head_dim).contiguous()
        return exchange_shards(out, self.group, scatter_dim=1, gather_dim=2)

    def _output_a2a(self, out, batch, seq):
        return self._output(out, batch, seq)

    def _run(self, q, k, v, batch, seq, kwargs):
        kwargs.update(batch_size=batch, seq_len=seq, seq_len_kv=seq)
        return self._output(self.inner.forward(q=q, k=k, v=v, **kwargs), batch, seq)

    @torch.compiler.disable
    def forward_packed_fp8(
        self,
        send: torch.Tensor,
        *,
        fp8_descales: torch.Tensor,
        return_pre_a2a: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        """Ulysses forward over a pre-packed FP8 send buffer ``[U, S_local, 3, H/U, D]`` (B=1)."""
        if send.dim() != 5 or send.shape[0] != self.size:
            raise ValueError(
                f"packed send buffer must be [U={self.size}, S_local, 3, H/U, D]; "
                f"got {tuple(send.shape)}"
            )
        _, s_local, three, h_local, d = send.shape
        if three != 3 or h_local != self.inner.num_heads or d != self.inner.head_dim:
            raise ValueError(
                f"packed send buffer shape {tuple(send.shape)} does not match the backend"
            )
        recv = torch.empty_like(send)
        dist.all_to_all_single(
            recv.view(torch.uint8).view(-1),
            send.view(torch.uint8).view(-1),
            group=self.group,
        )
        seq_len_full = self.size * s_local
        qkv = recv.view(seq_len_full, 3, h_local, d)
        q = qkv[:, 0].unsqueeze(0)
        k = qkv[:, 1].unsqueeze(0)
        v = qkv[:, 2].unsqueeze(0)
        kwargs.pop("batch_size", None)
        kwargs["seq_len"] = seq_len_full
        kwargs["seq_len_kv"] = seq_len_full
        output = self.inner.forward(
            q=q, k=k, v=v, batch_size=1, fp8_descales=fp8_descales, **kwargs
        )
        if return_pre_a2a:
            return output
        return self._output(output, 1, seq_len_full)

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
