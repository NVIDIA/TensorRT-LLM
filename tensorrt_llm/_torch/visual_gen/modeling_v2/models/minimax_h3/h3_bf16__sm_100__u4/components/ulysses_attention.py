# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
import torch.distributed as dist
import torch.nn.functional as F

from ..ops.dit_attn import OVERLAP_MIN_LOCAL_ROWS
from ..ops.ulysses_qkv import (
    H3UlyssesTokenShard,
    exchange_shards,
    exchange_uneven_out_nccl,
    exchange_uneven_qkv_nccl,
    get_active_ulysses_token_shard,
    h3_ulysses_p2p_out,
    h3_ulysses_p2p_out_overlap,
    h3_ulysses_p2p_qkv,
    mark_ulysses_group_token_balance_ineligible,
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
        self._out_overlap_enabled = False
        self._out_overlap_tail_heads = 0
        self._out_overlap_split_h0 = 0
        self._out_overlap_mode = "off"
        self.refresh_out_overlap_config()
        if stream is not None:
            self._boxed_group = group.boxed()
            self._stream = stream
            mark_ulysses_group_token_balance_ineligible(self.group_name, "async_ulysses")
        if inner.support_fused_qkv():
            mark_ulysses_group_token_balance_ineligible(self.group_name, "inner_fused_qkv")

    def refresh_out_overlap_config(
        self,
        *,
        local_heads: int | None = None,
        min_peer_heads: int | None = None,
    ) -> None:
        """Resolve static 2-chunk FMHA/P2P output-overlap config outside traced forward()."""
        inner = self.inner
        inner_backend = getattr(inner, "backend", None)
        inner_compatible = (
            self.size == 4
            and not self.inner_heads_first
            and bool(self.group_name)
            and inner_backend in ("FLASHINFER", "CUTEDSL", "FA4")
            and getattr(inner, "recipe", None) is None
            and not getattr(inner, "deco", False)
            and getattr(inner, "sol", None) is None
            and getattr(inner, "runner", None) is None
            and getattr(inner, "head_dim", None) == 128
        )
        if not inner_compatible:
            self._out_overlap_enabled = False
            self._out_overlap_tail_heads = 0
            self._out_overlap_split_h0 = 0
            self._out_overlap_mode = "off"
            return
        eff_local = (
            int(getattr(inner, "num_heads", 0))
            if (local_heads is None or local_heads <= 0)
            else int(local_heads)
        )
        eff_min = (
            eff_local if (min_peer_heads is None or min_peer_heads <= 0) else int(min_peer_heads)
        )
        enabled, tail_heads, mode = h3_ulysses_p2p_out_overlap.resolve_tail_config(
            world_size=self.size,
            min_peer_heads=eff_min,
            heads_first=self.inner_heads_first,
        )
        if not enabled or not (0 < tail_heads < eff_local):
            self._out_overlap_enabled = False
            self._out_overlap_tail_heads = 0
            self._out_overlap_split_h0 = 0
            self._out_overlap_mode = "off"
            return
        self._out_overlap_enabled = True
        self._out_overlap_tail_heads = tail_heads
        self._out_overlap_split_h0 = eff_local - tail_heads
        self._out_overlap_mode = mode

    def resolve_split_qkv_overlap_slot(
        self,
        *,
        batch: int,
        local_rows: int,
        key_padding_mask=None,
    ) -> tuple[bool, int, str]:
        """Return ``(use_slot_path, tail_heads, mode)`` without reading global shard dicts.

        Used on the compiled unquantized FLASHINFER Ulysses-4 overlap fast path so
        ``torch.compile`` never guards on ``S_padded``, ``rank_rows``, or ``row_offsets``.
        """
        inner = self.inner
        if (
            not self._out_overlap_enabled
            or batch != 1
            or self.size != 4
            or not self.group_name
            or key_padding_mask is not None
            or local_rows < OVERLAP_MIN_LOCAL_ROWS
            or getattr(inner, "backend", None) != "FLASHINFER"
            or getattr(inner, "recipe", None) is not None
        ):
            return False, 0, "off"
        return True, self._out_overlap_tail_heads, self._out_overlap_mode

    def forward_from_split_qkv_slot(
        self,
        qkv_token: torch.Tensor,
        hidden_states: torch.Tensor,
        *,
        mode: str,
        head_offset: int = -1,
        full_heads: int = 0,
        valid_seq_len: int | None = None,
        layer_idx: int = -1,
    ) -> torch.Tensor:
        """Run 0-guard slot-handoff 2-chunk or fractional-Q FMHA + overlapped CE DMA P2P scatter."""
        assert self.group_name is not None
        eff_valid_seq = -1 if valid_seq_len is None else valid_seq_len
        return h3_ulysses_p2p_out_overlap.forward_fmha_cute_from_slot(
            qkv_token,
            hidden_states,
            self.group_name,
            self.size,
            float(self.inner.scale),
            mode,
            head_offset,
            full_heads,
            eff_valid_seq,
            layer_idx,
        )

    def resolve_split_qkv_overlap(
        self,
        *,
        key_padding_mask=None,
        local_rows: int | None = None,
        token_shard: H3UlyssesTokenShard | None = None,
    ) -> tuple[bool, int, str]:
        """Return ``(enabled, tail_heads, mode)`` using only static / rank-invariant attributes."""
        eff_min_rows = min(token_shard.rank_rows) if token_shard is not None else local_rows
        if (
            not self._out_overlap_enabled
            or key_padding_mask is not None
            or (eff_min_rows is not None and eff_min_rows < OVERLAP_MIN_LOCAL_ROWS)
        ):
            return False, 0, "off"
        return True, self._out_overlap_tail_heads, self._out_overlap_mode

    def _token_shard(self, batch: int, local_rows: int) -> H3UlyssesTokenShard | None:
        return get_active_ulysses_token_shard(
            self.group_name, local_rows=local_rows, batch=batch, world_size=self.size
        )

    def _output(
        self,
        out,
        batch,
        seq,
        *,
        token_shard: H3UlyssesTokenShard | None = None,
        local_rows: int | None = None,
        head_offset: int = -1,
        full_heads: int = 0,
    ):
        local_heads = out.shape[1] if self.inner_heads_first else out.shape[2]
        uneven_heads = head_offset >= 0 or (
            full_heads > 0 and full_heads != local_heads * self.size
        )
        if token_shard is not None or uneven_heads:
            if token_shard is not None:
                eff_local_rows = token_shard.local_rows if local_rows is None else local_rows
                rank_offsets = token_shard.rank_offsets
            else:
                eff_local_rows = (seq // self.size) if local_rows is None else local_rows
                rank_offsets = tuple(p * eff_local_rows for p in range(self.size + 1))
            return exchange_uneven_out_nccl(
                out,
                self.group,
                rank_offsets=rank_offsets,
                local_rows=eff_local_rows,
                heads_first=self.inner_heads_first,
                head_offset=head_offset,
                full_heads=full_heads,
            )
        if self.inner_heads_first:
            out = out.transpose(1, 2)
        out = out.reshape(batch, seq, self.inner.num_heads, self.inner.head_dim).contiguous()
        return exchange_shards(out, self.group, scatter_dim=1, gather_dim=2)

    def _run(self, q, k, v, batch, seq, kwargs):
        kwargs.update(batch_size=batch, seq_len=seq, seq_len_kv=seq)
        return self._output(self.inner.forward(q=q, k=k, v=v, **kwargs), batch, seq)

    def forward_from_qkv(
        self,
        q_r,
        k_r,
        v_r,
        *,
        batch,
        local_rows,
        head_offset: int = -1,
        full_heads: int = 0,
        token_shard: H3UlyssesTokenShard | None = None,
        **kwargs,
    ):
        if token_shard is None:
            token_shard = self._token_shard(batch, local_rows)
        seq = token_shard.s_total if token_shard is not None else local_rows * self.size
        kwargs.update(batch_size=batch, seq_len=seq, seq_len_kv=seq)
        if self.supports_return_unpadded:
            kwargs["return_unpadded"] = True
        out = self.inner.forward(q=q_r, k=k_r, v=v_r, **kwargs)
        if h3_ulysses_p2p_out.can_use(out, group_name=self.group_name, world_size=self.size):
            assert self.group_name is not None
            if token_shard is not None:
                return h3_ulysses_p2p_out(
                    out,
                    self.group_name,
                    self.inner_heads_first,
                    local_rows,
                    self.size,
                    head_offset,
                    full_heads,
                    token_shard.rank_offsets_dev,
                    token_shard.max_rows,
                )
            return h3_ulysses_p2p_out(
                out,
                self.group_name,
                self.inner_heads_first,
                local_rows,
                self.size,
                head_offset,
                full_heads,
            )
        if token_shard is not None or head_offset >= 0 or full_heads > 0:
            return self._output(
                out,
                batch,
                seq,
                token_shard=token_shard,
                local_rows=local_rows,
                head_offset=head_offset,
                full_heads=full_heads,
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

    def forward_from_split_qkv(
        self,
        qkv0,
        qkv1,
        *,
        batch,
        local_rows,
        mode,
        head_offset: int = -1,
        full_heads: int = 0,
        token_shard: H3UlyssesTokenShard | None = None,
        **kwargs,
    ):
        """Run 2-chunk FMHA overlapped with async 4-peer Copy-Engine P2P output scatter."""
        if token_shard is None:
            token_shard = self._token_shard(batch, local_rows)
        seq = token_shard.s_total if token_shard is not None else local_rows * self.size
        min_rank_rows = min(token_shard.rank_rows) if token_shard is not None else local_rows
        if not h3_ulysses_p2p_out_overlap.can_use(
            qkv0,
            qkv1,
            group_name=self.group_name,
            world_size=self.size,
            local_rows=local_rows,
            min_rank_rows=min_rank_rows,
        ):
            qkv = torch.cat((qkv0, qkv1), dim=3)
            return self.forward_from_qkv(
                qkv[0],
                qkv[1],
                qkv[2],
                batch=batch,
                local_rows=local_rows,
                head_offset=head_offset,
                full_heads=full_heads,
                token_shard=token_shard,
                **kwargs,
            )

        assert self.group_name is not None
        inner = self.inner
        key_padding_mask = kwargs.get("key_padding_mask")
        if token_shard is not None and len(token_shard.rank_offsets) == 5:
            rank_offsets_dev = token_shard.rank_offsets_dev
            max_rows = token_shard.max_rows
            r0, r1, r2, r3, r4 = token_shard.rank_offsets
        else:
            rank_offsets_dev = None
            max_rows = 0
            r0 = r1 = r2 = r3 = r4 = 0

        valid_seq_len = kwargs.get("valid_seq_len")
        discard_padded = bool(kwargs.get("discard_padded_queries", False))
        if (
            getattr(inner, "backend", None) == "FLASHINFER"
            and getattr(inner, "recipe", None) is None
            and key_padding_mask is None
            and not (
                valid_seq_len is not None
                and not discard_padded
                and (
                    type(valid_seq_len) is not int
                    or not 0 <= valid_seq_len <= seq
                    or valid_seq_len < seq
                )
            )
        ):
            if valid_seq_len is not None and discard_padded:
                if type(valid_seq_len) is not int or not 0 <= valid_seq_len <= seq:
                    raise ValueError(
                        "valid_seq_len must be a host integer in [0, sequence length]."
                    )
                eff_valid_seq = valid_seq_len
            else:
                eff_valid_seq = -1
            return h3_ulysses_p2p_out_overlap.forward_fmha_cute(
                qkv0,
                qkv1,
                self.group_name,
                local_rows,
                self.size,
                eff_valid_seq,
                float(inner.scale),
                mode,
                head_offset,
                full_heads,
                rank_offsets_dev,
                max_rows,
                r0,
                r1,
                r2,
                r3,
                r4,
            )

        h0 = qkv0.shape[3]
        h_full = full_heads if full_heads > 0 else (h0 + qkv1.shape[3]) * self.size
        kwargs.update(batch_size=batch, seq_len=seq, seq_len_kv=seq)
        if self.supports_return_unpadded:
            kwargs["return_unpadded"] = True
        out0 = inner.forward(q=qkv0[0], k=qkv0[1], v=qkv0[2], **kwargs)
        token = h3_ulysses_p2p_out_overlap.begin_scatter(
            out0,
            self.group_name,
            local_rows,
            self.size,
            h_full,
            head_offset,
            rank_offsets_dev,
            max_rows,
            r0,
            r1,
            r2,
            r3,
            r4,
        )
        out1 = inner.forward(q=qkv1[0], k=qkv1[1], v=qkv1[2], **kwargs)
        return h3_ulysses_p2p_out_overlap.finish_scatter(
            out1, token, self.group_name, local_rows, self.size, h_full, h0, mode
        )

    def forward(self, q, k, v, **kwargs):
        batch, local_rows = q.shape[:2]
        token_shard = self._token_shard(batch, local_rows)
        seq = token_shard.s_total if token_shard is not None else local_rows * self.size
        if self.inner.support_fused_qkv():
            qkv = exchange_shards(
                torch.stack((q, k, v), dim=2), self.group, scatter_dim=3, gather_dim=1
            )
            return self._run(qkv, None, None, batch, seq, kwargs)
        if h3_ulysses_p2p_qkv.can_use(q, k, v, group_name=self.group_name, world_size=self.size):
            assert self.group_name is not None
            use_overlap, tail_heads, overlap_mode = self.resolve_split_qkv_overlap(
                key_padding_mask=kwargs.get("key_padding_mask"),
                local_rows=local_rows,
                token_shard=token_shard,
            )
            if use_overlap:
                if token_shard is not None:
                    qkv0, qkv1 = h3_ulysses_p2p_qkv.forward_split(
                        q,
                        k,
                        v,
                        self.group_name,
                        self.size,
                        tail_heads,
                        0,
                        0,
                        0,
                        0,
                        token_shard.s_total,
                        token_shard.row_offset,
                    )
                else:
                    qkv0, qkv1 = h3_ulysses_p2p_qkv.forward_split(
                        q, k, v, self.group_name, self.size, tail_heads
                    )
                return self.forward_from_split_qkv(
                    qkv0,
                    qkv1,
                    batch=batch,
                    local_rows=local_rows,
                    mode=overlap_mode,
                    token_shard=token_shard,
                    **kwargs,
                )
            if token_shard is not None:
                qkv = h3_ulysses_p2p_qkv(
                    q,
                    k,
                    v,
                    self.group_name,
                    self.inner_heads_first,
                    self.size,
                    0,
                    0,
                    0,
                    0,
                    token_shard.s_total,
                    token_shard.row_offset,
                )
            else:
                qkv = h3_ulysses_p2p_qkv(
                    q, k, v, self.group_name, self.inner_heads_first, self.size
                )
            return self.forward_from_qkv(
                qkv[0],
                qkv[1],
                qkv[2],
                batch=batch,
                local_rows=local_rows,
                token_shard=token_shard,
                **kwargs,
            )
        if token_shard is not None:
            q_r = exchange_uneven_qkv_nccl(
                q, self.group, rank_rows=token_shard.rank_rows, heads_first=self.inner_heads_first
            )
            k_r = exchange_uneven_qkv_nccl(
                k, self.group, rank_rows=token_shard.rank_rows, heads_first=self.inner_heads_first
            )
            v_r = exchange_uneven_qkv_nccl(
                v, self.group, rank_rows=token_shard.rank_rows, heads_first=self.inner_heads_first
            )
            return self.forward_from_qkv(
                q_r,
                k_r,
                v_r,
                batch=batch,
                local_rows=local_rows,
                token_shard=token_shard,
                **kwargs,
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
