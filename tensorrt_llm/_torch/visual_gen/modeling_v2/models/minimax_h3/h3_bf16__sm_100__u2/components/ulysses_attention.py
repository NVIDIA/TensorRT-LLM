# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
import torch.distributed as dist

from tensorrt_llm._utils import mpi_disabled

from ..ops.ulysses_qkv import (
    _exchange_u2_asym_qkv_single,
    exchange_shards,
    register_ulysses_group,
    ulysses_out_all_to_all,
    ulysses_qkv_all_to_all,
    ulysses_unscatter_qkv,
)


def _is_cuda_stream_capturing() -> bool:
    """Dynamo-safe stream-capture check (zero graph breaks under torch.compile)."""
    return (
        not torch.compiler.is_compiling()
        and torch.cuda.is_available()
        and torch.cuda.is_current_stream_capturing()
    )


class H3UlyssesAttention:
    """Wrap an H3 dense attention backend with synchronous or asynchronous Ulysses all-to-all.

    Inputs arrive as ``[batch, local_rows, heads, dim]`` and leave in the same layout after
    trading sequence rows for head shards around ``inner``.
    """

    heads_first = False

    def __init__(
        self,
        inner,
        group,
        stream,
        *,
        enable_u2_ce_fastpaths: bool = False,
    ):
        self.inner = inner
        self.group = group
        self.group_name = register_ulysses_group(group)
        self.size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.inner_heads_first = inner.heads_first
        self.enable_u2_ce_fastpaths = bool(enable_u2_ce_fastpaths and stream is None)
        self.u2_a2a_mode = (
            "ce_direct"
            if (self.enable_u2_ce_fastpaths and self.size == 2 and mpi_disabled())
            else "nccl"
        )
        self.total_heads = int(inner.num_heads) * int(self.size)
        self.local_heads = int(inner.num_heads)
        self.u2_h0 = int(inner.num_heads)
        if stream is not None:
            self._boxed_group = group.boxed()
            self._stream = stream

    def set_enable_u2_ce_fastpaths(self, enabled: bool) -> None:
        """Enable or disable opt-in 2-rank Copy-Engine fast paths."""
        has_async_stream = hasattr(self, "_stream")
        self.enable_u2_ce_fastpaths = bool(enabled and not has_async_stream)
        self.u2_a2a_mode = (
            "ce_direct"
            if (self.enable_u2_ce_fastpaths and self.size == 2 and mpi_disabled())
            else "nccl"
        )

    def set_u2_heads(
        self,
        *,
        h0: int,
        local_heads: int,
        total_heads: int | None = None,
    ) -> None:
        """Configure 2-rank Ulysses head split ``(h0, total_heads - h0)``."""
        self.u2_h0 = int(h0)
        self.local_heads = int(local_heads)
        if total_heads is not None:
            self.total_heads = int(total_heads)
        self.inner.num_heads = int(local_heads)

    def can_accept_preexchanged_qkv_u2(self) -> bool:
        """True when fused 2-rank QKV + Copy-Engine exchange bypasses pack/unscatter."""
        return (
            self.enable_u2_ce_fastpaths
            and self.size == 2
            and not self.inner_heads_first
            and not self.inner.support_fused_qkv()
            and self.u2_a2a_mode == "ce_direct"
        )

    def can_overlap_qkv_u2(self) -> bool:
        """True when pipelined QKV + concurrent Copy-Engine push is enabled."""
        return self.can_accept_preexchanged_qkv_u2()

    def can_overlap_out_linear_u2(self) -> bool:
        """True when split-K / full-K to_out + concurrent Copy-Engine Out A2A is enabled."""
        return self.can_accept_preexchanged_qkv_u2()

    def _output(
        self,
        out,
        batch,
        seq,
        *,
        m0: int = -1,
        m1: int = -1,
        h0: int | None = None,
        local_m: int = -1,
        total_heads: int | None = None,
    ):
        if self.inner_heads_first:
            out = out.transpose(1, 2)
        local_h = out.shape[2] if out.ndim == 4 else (out.shape[-1] // self.inner.head_dim)
        out = out.reshape(batch, seq, local_h, self.inner.head_dim).contiguous()
        eff_total_heads = self.total_heads if total_heads is None else int(total_heads)
        eff_h0 = self.u2_h0 if h0 is None else int(h0)
        is_symmetric_non_target = (
            not self.enable_u2_ce_fastpaths
            and m0 < 0
            and m1 < 0
            and (eff_h0 * 2 == eff_total_heads)
        )
        if is_symmetric_non_target:
            return exchange_shards(out, self.group, scatter_dim=1, gather_dim=2)
        eff_mode = "nccl" if _is_cuda_stream_capturing() else self.u2_a2a_mode
        return ulysses_out_all_to_all(
            out,
            self.group,
            self.group_name,
            size=self.size,
            mode=eff_mode,
            m0=m0,
            m1=m1,
            h0=eff_h0,
            local_m=local_m,
            total_heads=eff_total_heads,
        )

    def _run(
        self,
        q,
        k,
        v,
        batch,
        seq,
        kwargs,
        *,
        m0: int = -1,
        m1: int = -1,
        h0: int | None = None,
        local_m: int = -1,
        total_heads: int | None = None,
    ):
        kwargs.update(batch_size=batch, seq_len=seq, seq_len_kv=seq)
        return self._output(
            self.inner.forward(q=q, k=k, v=v, **kwargs),
            batch,
            seq,
            m0=m0,
            m1=m1,
            h0=h0,
            local_m=local_m,
            total_heads=total_heads,
        )

    def forward_preexchanged(
        self,
        q,
        k,
        v,
        *,
        m0: int = -1,
        m1: int = -1,
        h0: int | None = None,
        local_m: int = -1,
        total_heads: int | None = None,
        **kwargs,
    ):
        """Run inner attention and output A2A on preexchanged ``[B, S, local_h, D]`` NHD tensors."""
        batch, seq = q.shape[:2]
        return self._run(
            q,
            k,
            v,
            batch,
            seq,
            kwargs,
            m0=m0,
            m1=m1,
            h0=h0,
            local_m=local_m,
            total_heads=total_heads,
        )

    def exchange_output(
        self,
        out,
        *,
        m0: int = -1,
        m1: int = -1,
        h0: int | None = None,
        local_m: int = -1,
        total_heads: int | None = None,
    ):
        """Run output sequence-to-head exchange on ``[B, S, local_h, D]`` NHD attention output."""
        return self._output(
            out,
            out.shape[0],
            out.shape[1],
            m0=m0,
            m1=m1,
            h0=h0,
            local_m=local_m,
            total_heads=total_heads,
        )

    def forward_preexchanged_raw(self, q, k, v, **kwargs):
        """Run inner attention only on preexchanged NHD tensors, returning ``[B, S, local_h, D]``."""
        batch, seq = q.shape[:2]
        local_h = q.shape[2]
        kwargs.update(batch_size=batch, seq_len=seq, seq_len_kv=seq)
        out = self.inner.forward(q=q, k=k, v=v, **kwargs)
        if self.inner_heads_first:
            out = out.transpose(1, 2)
        return out.reshape(batch, seq, local_h, self.inner.head_dim).contiguous()

    def forward(self, q, k, v, **kwargs):
        u2_m0 = kwargs.pop("u2_m0", None)
        u2_m1 = kwargs.pop("u2_m1", None)
        batch, local_rows = q.shape[:2]
        group_total_heads = int(q.shape[2])
        if self.size == 2 and (
            (u2_m0 is not None and u2_m1 is not None) or self.u2_h0 != group_total_heads // 2
        ):
            r_m0 = local_rows if u2_m0 is None else u2_m0
            r_m1 = local_rows if u2_m1 is None else u2_m1
            seq = r_m0 + r_m1
            q_ex = _exchange_u2_asym_qkv_single(q, self.group, m0=r_m0, m1=r_m1, h0=self.u2_h0)
            k_ex = _exchange_u2_asym_qkv_single(k, self.group, m0=r_m0, m1=r_m1, h0=self.u2_h0)
            v_ex = _exchange_u2_asym_qkv_single(v, self.group, m0=r_m0, m1=r_m1, h0=self.u2_h0)
            if self.inner_heads_first:
                q_ex, k_ex, v_ex = q_ex.transpose(1, 2), k_ex.transpose(1, 2), v_ex.transpose(1, 2)
            return self._run(
                q_ex,
                k_ex,
                v_ex,
                batch,
                seq,
                kwargs,
                m0=r_m0,
                m1=r_m1,
                h0=self.u2_h0,
                local_m=local_rows,
                total_heads=group_total_heads,
            )
        seq = local_rows * self.size
        if self.inner.support_fused_qkv():
            qkv = exchange_shards(
                torch.stack((q, k, v), dim=2), self.group, scatter_dim=3, gather_dim=1
            )
            return self._run(qkv, None, None, batch, seq, kwargs, total_heads=group_total_heads)
        q, k, v = ulysses_qkv_all_to_all(q, k, v, self.group, self.inner_heads_first)
        return self._run(q, k, v, batch, seq, kwargs, total_heads=group_total_heads)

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


def wrap_parallel_attention(
    inner,
    *,
    visual_gen_mapping,
    async_ulysses,
    config,
    enable_u2_ce_fastpaths: bool = False,
):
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
    return H3UlyssesAttention(
        inner,
        visual_gen_mapping.ulysses_group,
        stream,
        enable_u2_ce_fastpaths=bool(enable_u2_ce_fastpaths and not async_ulysses),
    )
