# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

import torch
import torch.distributed as dist

from tensorrt_llm._torch.visual_gen.cuda_graph_runner import in_cuda_graph_runner_scope
from tensorrt_llm._torch.visual_gen.parallel.ulysses_head_plan import (
    plan_head_groups,
    resolve_ulysses_head_plan,
)
from tensorrt_llm._torch.visual_gen.ulysses_ce_context import (
    HeadChunkedUlysses,
    log_ulysses_ce_fallback,
)

from ....catalog.comm.ulysses_ce_exchange import ulysses_ce_exchange
from ..ops.ulysses_qkv import exchange_shards, ulysses_qkv_all_to_all, ulysses_unscatter_qkv
from .attention_adapters.fa4 import H3FA4Attention
from .attention_adapters.vanilla import H3VanillaAttention

if TYPE_CHECKING:
    from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig

    from .attention_adapters.runtime import H3AttentionRuntime


class _UlyssesMapping(Protocol):
    @property
    def ulysses_size(self) -> int: ...

    @property
    def ulysses_group(self) -> Any: ...


_TInner = TypeVar("_TInner")

# These describe the full sequence and apply unchanged to every group of heads.
_HEAD_GROUP_KWARGS = {
    "batch_size",
    "seq_len",
    "seq_len_kv",
    "key_padding_mask",
    "discard_padded_queries",
    "valid_seq_len",
    "timestep",
    "token_tags",
}
_CE_QUERY_TILE_ROWS = 256
# On measured B300 H3 Q/K/V, BF16 SDPA groups below four change reduction kernels
# and rounding. Apply the conservative floor to grouped Vanilla calls.
_SDPA_MIN_GROUP_HEADS = 4


def _min_group_heads(inner: Any) -> int:
    return _SDPA_MIN_GROUP_HEADS if type(inner) is H3VanillaAttention else 1


class H3UlyssesStreamPool:
    """Shared per-device async-Ulysses CUDA stream pool registered on ``H3AttentionRuntime``."""

    def __init__(self) -> None:
        self.streams: dict[int, torch.cuda.Stream] = {}
        self._boxed_groups: dict[int, Any] = {}

    def register_boxed_group(self, boxed_group: Any) -> None:
        """Track a boxed ProcessGroup whose C++ async-Ulysses slots should be released on cleanup."""
        if boxed_group is not None:
            self._boxed_groups[id(boxed_group)] = boxed_group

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
        """Release all cached async-Ulysses CUDA streams and C++ slot buffers."""
        from tensorrt_llm._torch.visual_gen.attention.backends.parallel import (
            release_async_ulysses_op,
        )

        for stream in self.streams.values():
            stream.synchronize()
        # Keep registered boxed groups so subsequent sleep/wake or cleanup
        # cycles still release any reallocated C++ slots.
        for boxed_group in self._boxed_groups.values():
            release_async_ulysses_op(boxed_group)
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
        ce_exchange: HeadChunkedUlysses | None = None,
        head_plan: str | None = None,
    ) -> None:
        """Initialize Ulysses sequence-to-head wrapper around an H3 attention adapter.

        Args:
            inner: Underlying local-head attention adapter.
            group: Ulysses process group for sequence/head all-to-all collectives.
            stream: Optional dedicated CUDA stream for async Ulysses transfers.
            runtime: Optional shared ``H3AttentionRuntime`` providing reusable async-Ulysses
                streams released on ``cleanup()``.
            async_ulysses: Whether to overlap Q/K/V all-to-all transfers asynchronously.
            ce_exchange: Optional prepared copy-engine exchange for grouped attention.
            head_plan: Requested group plan, or ``None`` for native Ulysses.
        """
        self.inner = inner
        self.group = group
        self.ce_exchange = ce_exchange
        self._ce_warmed_shapes: set[tuple[torch.Size, bool]] = set()
        self.head_plan = head_plan
        self._min_group_heads = _min_group_heads(inner)
        self.size = dist.get_world_size(group)
        self.inner_heads_first: bool = inner.heads_first
        self._runtime = runtime
        self._stream = stream
        if async_ulysses or stream is not None:
            self._boxed_group = group.boxed()
            if runtime is not None:
                runtime.get_resource(H3UlyssesStreamPool).register_boxed_group(self._boxed_group)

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

    @torch.compiler.disable
    def _try_head_groups(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        kwargs: dict[str, Any],
    ) -> torch.Tensor | None:
        exchange = self.ce_exchange
        assert exchange is not None
        if not exchange.sm_count:
            self._ce_unavailable(
                exchange.unavailable_reason or "the CE transport was not prepared or is unavailable"
            )
            return None
        if (
            not q.is_cuda
            or torch.is_grad_enabled()
            or q.ndim != 4
            or q.shape != k.shape
            or q.shape != v.shape
            or min(q.shape) < 1
            or q.shape[2] % exchange.size
            or any(t.dtype != torch.bfloat16 or t.device != q.device for t in (q, k, v))
        ):
            self._ce_unavailable("this Q/K/V shape, dtype, or execution mode is ineligible")
            return None
        mask = kwargs.get("key_padding_mask")
        if mask is not None and (
            mask.shape != (q.shape[0], q.shape[1] * exchange.size)
            or mask.device != q.device
            or mask.dtype != torch.bool
        ):
            self._ce_unavailable("the key-padding mask is ineligible")
            return None
        if q.shape[2:] != (
            self.size * self.inner.num_heads,
            self.inner.head_dim,
        ) or any(
            key not in _HEAD_GROUP_KWARGS and value is not None for key, value in kwargs.items()
        ):
            self._ce_unavailable("this H3 attention call is ineligible")
            return None
        if q.device != exchange.device:
            self._ce_unavailable("Q/K/V device differs from the prepared CE transport")
            return None
        groups = plan_head_groups(
            self.inner.num_heads,
            self.size * q.shape[1],
            q.shape[0],
            exchange.sm_count,
            self.head_plan,
            query_tile_rows=_CE_QUERY_TILE_ROWS,
            min_group_heads=self._min_group_heads,
        )
        if self.head_plan == "auto" and len(groups) == 1:
            self._ce_unavailable("the planner selected one head group")
            return None
        capturing = torch.cuda.is_current_stream_capturing()
        signature = (q.shape, mask is not None)
        # A captured graph may only replay through the runner that owns its scratch pool.
        if capturing and (
            signature not in self._ce_warmed_shapes or not in_cuda_graph_runner_scope()
        ):
            self._ce_unavailable("CUDA graph capture requires a warmed VisualGen runner")
            return None
        transport = exchange.acquire(q, groups, capturing=capturing)
        if transport is None:
            self._ce_unavailable(
                exchange.unavailable_reason or "the CE exchange declined before communication"
            )
            return None
        output = ulysses_ce_exchange(
            transport,
            q,
            k,
            v,
            groups,
            self.inner.forward,
            heads_first=self.inner_heads_first,
            **kwargs,
        )
        exchange.finish(capturing=capturing)
        if not capturing:
            self._ce_warmed_shapes.add(signature)
        return output

    def _ce_unavailable(self, reason: str) -> None:
        assert self.ce_exchange is not None
        if self.head_plan != "auto":
            raise RuntimeError(f"Ulysses CE head plan {self.head_plan!r} cannot run: {reason}")
        log_ulysses_ce_fallback(self.head_plan, self.group, reason)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        if self.ce_exchange is not None and (
            self.ce_exchange.sm_count or self.ce_exchange.plan != "auto"
        ):
            out = self._try_head_groups(q, k, v, kwargs)
            if out is not None:
                return out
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
    config: DiffusionModelConfig | None = None,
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
        config: Model configuration containing an optional copy-engine head plan. None keeps
            the existing automatic peer-write selection for callers without a model config.
    """
    if visual_gen_mapping is None or visual_gen_mapping.ulysses_size == 1:
        return inner
    plan = config.parallel.ulysses_head_plan if config is not None else None
    if async_ulysses and plan is not None:
        raise ValueError("ulysses_head_plan requires async_ulysses=false")
    group = visual_gen_mapping.ulysses_group
    if async_ulysses:
        if runtime is not None:
            return H3UlyssesAttention(inner, group, runtime=runtime, async_ulysses=True)
        stream = torch.cuda.Stream(device=torch.cuda.current_device())
        return H3UlyssesAttention(inner, group, stream=stream, async_ulysses=True)

    if plan is None and runtime is not None and peer_write:
        # Imported here: the peer-write wrapper subclasses H3UlyssesAttention.
        from .ulysses_peer_write_attention import wrap_peer_write_attention

        wrapper = wrap_peer_write_attention(
            inner,
            group,
            runtime,
            fused_qkv_epilogue=fused_qkv_epilogue,
        )
        if wrapper is not None:
            return wrapper

    ce_exchange = None
    if config is not None and plan is not None:
        if type(inner) not in (H3VanillaAttention, H3FA4Attention):
            reason = f"H3 {config.attention.backend} attention has no CE head-group adapter"
        elif config.attention.quant_attention_config is not None:
            reason = "the H3 attention quantization recipe has no CE head-group adapter"
        elif config.attention.sparse_attention_config is not None:
            reason = "sparse attention has no CE head-group adapter"
        else:
            reason = None
        if reason is None and plan != "auto":
            resolve_ulysses_head_plan(
                plan, inner.num_heads, min_group_heads=_min_group_heads(inner)
            )
        if reason is not None:
            log_ulysses_ce_fallback(plan, group, reason)
        elif plan == "auto" and inner.num_heads < 2 * _min_group_heads(inner):
            log_ulysses_ce_fallback(plan, group, "fewer than two legal head groups")
        elif config.torch_compile.enable and config.torch_compile.enable_fullgraph:
            if plan != "auto":
                raise RuntimeError(
                    f"Ulysses CE head plan {plan!r} cannot run with torch.compile fullgraph"
                )
            log_ulysses_ce_fallback(plan, group, "torch.compile fullgraph is enabled")
        else:
            context = runtime.ulysses_ce_context if runtime is not None else None
            if context is not None:
                ce_exchange = context.get_exchange(group, plan)
            elif plan != "auto":
                raise RuntimeError(
                    "An explicit Ulysses CE head plan requires a pipeline CE context"
                )
            else:
                log_ulysses_ce_fallback(plan, group, "the pipeline CE context is unavailable")
    return H3UlyssesAttention(
        inner, group, runtime=runtime, ce_exchange=ce_exchange, head_plan=plan
    )
