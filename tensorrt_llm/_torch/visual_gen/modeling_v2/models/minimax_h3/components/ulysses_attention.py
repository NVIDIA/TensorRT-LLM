# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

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
from .dense_attention import H3DenseAttention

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


class H3UlyssesAttention:
    """Convert rank-local sequence rows to rank-local heads for one H3 attention call."""

    heads_first = False

    def __init__(
        self,
        inner,
        group,
        stream,
        ce_exchange: HeadChunkedUlysses | None = None,
        head_plan=None,
    ):
        self.inner = inner
        self.group = group
        self.ce_exchange = ce_exchange
        self._ce_warmed_shapes: set[tuple[torch.Size, bool]] = set()
        self.head_plan = head_plan
        self.size = dist.get_world_size(group)
        self.inner_heads_first = inner.heads_first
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

    @torch.compiler.disable
    def _try_head_groups(self, q, k, v, kwargs):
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
            or q.shape[2] // exchange.size < 2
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
        if q.shape[2:] != (self.size * self.inner.num_heads, self.inner.head_dim) or any(
            key not in _HEAD_GROUP_KWARGS and value is not None for key, value in kwargs.items()
        ):
            self._ce_unavailable("this H3 attention call is ineligible")
            return None
        if torch.cuda.get_device_capability(q.device) not in ((10, 0), (10, 3)):
            self._ce_unavailable("SM100 or SM103 is required")
            return None
        groups = plan_head_groups(
            self.inner.num_heads,
            self.size * q.shape[1],
            q.shape[0],
            exchange.sm_count,
            self.head_plan,
            query_tile_rows=_CE_QUERY_TILE_ROWS,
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

    def forward(self, q, k, v, **kwargs):
        if self.ce_exchange is not None:
            out = self._try_head_groups(q, k, v, kwargs)
            if out is not None:
                return out
            if self.head_plan != "auto":
                self._ce_unavailable("this H3 attention call could not run the CE exchange")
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
    if async_ulysses and config.parallel.ulysses_head_plan is not None:
        raise ValueError("ulysses_head_plan requires async_ulysses=false")
    group = visual_gen_mapping.ulysses_group
    stream = None
    ce_exchange = None
    plan = config.parallel.ulysses_head_plan
    if async_ulysses:
        if config.attention_metadata_state is None:
            config.attention_metadata_state = {}
        streams = config.attention_metadata_state.setdefault("h3_ulysses_streams", {})
        device = torch.cuda.current_device()
        if device not in streams:
            streams[device] = torch.cuda.Stream(device=device)
        stream = streams[device]
    elif plan is not None:
        if type(inner) is not H3DenseAttention:
            reason = f"{type(inner).__name__} has no CE head-group adapter"
        elif inner.backend not in ("VANILLA", "FA4"):
            reason = f"H3 {inner.backend} attention has no CE head-group adapter"
        elif inner.recipe is not None:
            reason = "the H3 attention quantization recipe has no CE head-group adapter"
        elif config.attention.sparse_attention_config is not None:
            reason = "sparse attention has no CE head-group adapter"
        else:
            reason = None
        if reason is None and plan != "auto":
            resolve_ulysses_head_plan(plan, inner.num_heads)
        if reason is not None:
            log_ulysses_ce_fallback(plan, group, reason)
        elif config.torch_compile.enable and config.torch_compile.enable_fullgraph:
            if plan != "auto":
                raise RuntimeError(
                    f"Ulysses CE head plan {plan!r} cannot run with torch.compile fullgraph"
                )
            log_ulysses_ce_fallback(plan, group, "torch.compile fullgraph is enabled")
        else:
            metadata = config.attention_metadata_state
            context = metadata.get("_ulysses_ce_context") if metadata is not None else None
            if context is not None:
                ce_exchange = context.get_exchange(group, plan)
            elif plan != "auto":
                raise RuntimeError(
                    "An explicit Ulysses CE head plan requires a pipeline CE context"
                )
            else:
                log_ulysses_ce_fallback(plan, group, "the pipeline CE context is unavailable")
    return H3UlyssesAttention(
        inner, group, stream, ce_exchange, head_plan=config.parallel.ulysses_head_plan
    )
