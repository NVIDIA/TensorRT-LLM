# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

import torch
import torch.distributed as dist

from ..ops.ulysses_qkv import exchange_shards, ulysses_qkv_all_to_all, ulysses_unscatter_qkv

if TYPE_CHECKING:
    from .attention_adapters.runtime import H3AttentionRuntime


class _UlyssesMapping(Protocol):
    @property
    def ulysses_size(self) -> int: ...

    @property
    def ulysses_group(self) -> Any: ...


_TInner = TypeVar("_TInner")


class H3UlyssesStreamPool:
    """Shared per-device async-Ulysses CUDA stream pool registered on ``H3AttentionRuntime``."""

    def __init__(self) -> None:
        self.streams: dict[int, torch.cuda.Stream] = {}

    def get_stream(self, device: int | None = None) -> torch.cuda.Stream:
        """Return the shared async-Ulysses CUDA stream for ``device``.

        Args:
            device: CUDA device index, defaulting to ``torch.cuda.current_device()``.
        """
        dev_idx = torch.cuda.current_device() if device is None else device
        stream = self.streams.get(dev_idx)
        if stream is None:
            stream = torch.cuda.Stream(device=dev_idx)
            self.streams[dev_idx] = stream
        return stream

    def cleanup(self) -> None:
        """Release all cached async-Ulysses CUDA streams."""
        self.streams.clear()


class H3UlyssesAttention:
    """Convert rank-local sequence rows to rank-local heads for one H3 attention call."""

    heads_first = False

    def __init__(
        self,
        inner: Any,
        group: Any,
        stream: torch.cuda.Stream | None = None,
        *,
        runtime: H3AttentionRuntime | None = None,
        async_ulysses: bool = False,
    ) -> None:
        """Initialize Ulysses sequence-to-head wrapper around an H3 attention adapter.

        Args:
            inner: Underlying local-head attention adapter.
            group: Ulysses process group for sequence/head all-to-all collectives.
            stream: Optional dedicated CUDA stream for async Ulysses transfers.
            runtime: Optional shared ``H3AttentionRuntime`` providing reusable async-Ulysses
                streams released on ``cleanup()``.
            async_ulysses: Whether to overlap Q/K/V all-to-all transfers asynchronously.
        """
        self.inner = inner
        self.group = group
        self.size = dist.get_world_size(group)
        self.inner_heads_first: bool = inner.heads_first
        self._runtime = runtime
        self._stream = stream
        if async_ulysses or stream is not None:
            self._boxed_group = group.boxed()

    def _get_stream(self) -> torch.cuda.Stream:
        if self._stream is not None:
            return self._stream
        if self._runtime is None:
            raise RuntimeError("Async Ulysses attention requires a CUDA stream or runtime.")
        return self._runtime.get_resource(H3UlyssesStreamPool).get_stream()

    def _output(self, out: torch.Tensor, batch: int, seq: int) -> torch.Tensor:
        if self.inner_heads_first:
            out = out.transpose(1, 2)
        out = out.reshape(batch, seq, self.inner.num_heads, self.inner.head_dim).contiguous()
        return exchange_shards(out, self.group, scatter_dim=1, gather_dim=2)

    def _run(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        batch: int,
        seq: int,
        kwargs: dict[str, Any],
    ) -> torch.Tensor:
        kwargs.update(batch_size=batch, seq_len=seq, seq_len_kv=seq)
        return self._output(self.inner.forward(q=q, k=k, v=v, **kwargs), batch, seq)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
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

    def forward_async(
        self,
        compute_q: Callable[[], torch.Tensor],
        compute_k: Callable[[], torch.Tensor],
        compute_v: Callable[[], torch.Tensor],
        **kwargs: Any,
    ) -> torch.Tensor:
        v = self._push(compute_v())
        q = self._push(compute_q())
        k = self._push(compute_k())
        self._wait_for_qkv()
        _, batch, rows, _, _ = q.shape
        # Async prepare returns each receive at the base of its symmetric-memory allocation.
        q, k, v = ulysses_unscatter_qkv(q, k, v, self.inner_heads_first, aligned_receives=True)
        return self._run(q, k, v, batch, self.size * rows, kwargs)


def wrap_parallel_attention(
    inner: _TInner,
    *,
    visual_gen_mapping: _UlyssesMapping | None,
    async_ulysses: bool,
    runtime: H3AttentionRuntime | None = None,
    fused_qkv_epilogue: bool = False,
    peer_write: bool = True,
) -> _TInner | H3UlyssesAttention:
    """Wrap an H3 attention adapter with Ulysses parallelism when ``ulysses_size > 1``.

    Args:
        inner: Local-head H3 attention adapter to wrap.
        visual_gen_mapping: Optional parallel mapping providing ``ulysses_size`` and
            ``ulysses_group``.
        async_ulysses: Whether to enable overlapped async-Ulysses all-to-all transfers.
        runtime: Optional shared ``H3AttentionRuntime`` owning the async-Ulysses CUDA stream
            and the peer-write exchange of sync Ulysses.
        fused_qkv_epilogue: Whether the layer runs the fused QKV projection kernel.
        peer_write: Whether a sync-Ulysses layer may use the peer-write exchange
            (``pipeline_config["ulysses_peer_write"]``). False keeps the all-to-all exchange.
    """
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
    if runtime is not None and peer_write:
        # Imported here: the peer-write wrapper subclasses H3UlyssesAttention.
        from .ulysses_peer_write_attention import wrap_peer_write_attention

        wrapper = wrap_peer_write_attention(
            inner,
            visual_gen_mapping.ulysses_group,
            runtime,
            fused_qkv_epilogue=fused_qkv_epilogue,
        )
        if wrapper is not None:
            return wrapper
    return H3UlyssesAttention(inner, visual_gen_mapping.ulysses_group)
