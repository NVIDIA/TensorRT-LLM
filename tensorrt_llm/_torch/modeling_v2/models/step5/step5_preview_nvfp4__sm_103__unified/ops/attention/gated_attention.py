# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gated Step-5 attention over selected tokens or a causal sliding window."""

from __future__ import annotations

import torch
from torch import Tensor

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ...kernels.step5_decode_cute import step5_decode_sparse_gqa_cute
from ...kernels.step5_rowtile_cute import step5_prefill_rowtile_sparse_gqa
from ...kernels.step5_swa512_decode_cute import step5_swa512_decode_cute
from ...kernels.step5_swa512_prefill_cute import (
    step5_swa512_prefill_cute,
    step5_swa512_prepare_kv_cute,
)
from .qsa_paged_sparse_gqa import qsa_paged_sparse_gqa


def _gated_paged(
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    block_table: Tensor,
    request_indices: Tensor,
    tokens: Tensor,
    gate: Tensor,
    scale: float,
) -> Tensor:
    """Apply the paged GQA reference independently to each group's token list."""
    groups = k_cache.shape[1]
    heads = q.shape[1] // groups
    pooled = []
    for group in range(groups):
        sel = tokens[group]
        # Drop columns that are padding for every query before gathering K/V.
        sel = sel[:, (sel >= 0).any(dim=0)]
        pooled.append(
            qsa_paged_sparse_gqa.reference(
                q=q[:, group * heads : (group + 1) * heads, :192],
                k_cache=k_cache[:, group : group + 1, :, :192],
                v_cache=v_cache[:, group : group + 1, :, :192],
                block_table=block_table,
                selected_tokens=sel,
                request_indices=request_indices,
                tokens_per_block=k_cache.size(2),
                softmax_scale=scale,
            )
        )
    values = torch.cat(pooled, dim=1).float()
    return (values * torch.sigmoid(gate.float())[..., None]).to(q.dtype).flatten(1)


def _check_pages(
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    block_table: Tensor,
    request_indices: Tensor,
    gate: Tensor,
    out: Tensor | None,
) -> None:
    rows, heads, width = q.shape
    assert width >= 192 and k_cache.size(-1) >= 192
    assert k_cache.shape == v_cache.shape and k_cache.stride() == v_cache.stride()
    assert heads % k_cache.size(1) == 0
    assert gate.shape == (rows, heads) and gate.dtype == torch.bfloat16
    assert block_table.dtype == torch.int32 and block_table.stride(1) == 1
    assert request_indices.shape == (rows,) and request_indices.is_contiguous()
    assert request_indices.dtype in (torch.int32, torch.int64)
    for t in (q, k_cache, v_cache):
        assert t.stride(-1) == 1 and t.dtype == torch.bfloat16
    if out is not None:
        assert (
            out.is_contiguous() and out.dtype == torch.bfloat16 and out.shape == (rows, heads * 192)
        )


class SparseGqa(OpWrapper):
    """Gated BF16 attention for packed [T,H,256] queries and HND pages.

    A context segment uses one block table row. Short mixed batches and
    generation rows share the decode layout with a request index per token.
    The selection [G,T,K] contains either 520 compact or 4104 expanded entries."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(
            "Compact rowtile prefill over native-width pages.",
            dict(context=True, compact=True, rows=65, groups=1, width=192),
        ),
        Cell(
            "Short mixed contexts use expanded runs and independent KV groups.",
            dict(context=False, compact=False, rows=4, groups=2, width=256),
        ),
        Cell(
            "Uniform verification with region-aligned split loads.",
            dict(context=False, compact=False, rows=8, groups=1, width=192),
        ),
    )

    def __call__(
        self,
        *,
        q: Tensor,
        k_cache: Tensor,
        v_cache: Tensor,
        block_table: Tensor,
        selected_tokens: Tensor,
        request_indices: Tensor,
        gate: Tensor,
        tokens_per_block: int,
        softmax_scale: float,
        context: bool = False,
        region_ids: bool = False,
        gen_p: int = 1,
        wave: bool = False,
        out: Tensor | None = None,
    ) -> Tensor:
        if context:
            return step5_prefill_rowtile_sparse_gqa(
                q,
                k_cache,
                v_cache,
                block_table,
                selected_tokens,
                request_indices,
                gate=gate,
                tokens_per_block=tokens_per_block,
                softmax_scale=softmax_scale,
                region_ids=region_ids,
                tail_first=True,
                return_flat=True,
                out=out,
            )
        rows = q.shape[0]
        splits = None
        # A GB300 can run 304 split CTAs per wave with one KV head per row.
        if (
            wave
            and gen_p == 4
            and k_cache.shape[1] == 1
            and q.shape[1] in (8, 16)
            and 0 < rows <= 152
            and selected_tokens.shape[-1] == 4104
            and tokens_per_block == 32
            and k_cache.shape[-1] in (192, 256)
        ):
            splits = 304 // rows
        return step5_decode_sparse_gqa_cute(
            q,
            k_cache,
            v_cache,
            block_table,
            selected_tokens,
            request_indices,
            gate=gate,
            tokens_per_block=tokens_per_block,
            softmax_scale=softmax_scale,
            return_flat=True,
            out=out,
            splits_override=splits,
            region_runs=splits is not None,
        )

    def reference(
        self,
        *,
        q: Tensor,
        k_cache: Tensor,
        v_cache: Tensor,
        block_table: Tensor,
        selected_tokens: Tensor,
        request_indices: Tensor,
        gate: Tensor,
        tokens_per_block: int,
        softmax_scale: float,
        context: bool = False,
        region_ids: bool = False,
        gen_p: int = 1,
        wave: bool = False,
        out: Tensor | None = None,
    ) -> Tensor:
        tokens = selected_tokens
        if region_ids:
            ids = selected_tokens[..., 8:]
            runs = ids[..., None] * 8 + torch.arange(8, device=q.device)
            tokens = torch.cat((selected_tokens[..., :8], runs.flatten(2)), dim=2)
        return _gated_paged(
            q, k_cache, v_cache, block_table, request_indices, tokens, gate, softmax_scale
        )

    def is_valid(
        self,
        *,
        q: Tensor,
        k_cache: Tensor,
        v_cache: Tensor,
        block_table: Tensor,
        selected_tokens: Tensor,
        request_indices: Tensor,
        gate: Tensor,
        tokens_per_block: int,
        softmax_scale: float,
        context: bool = False,
        region_ids: bool = False,
        gen_p: int = 1,
        wave: bool = False,
        out: Tensor | None = None,
    ) -> None:
        _check_pages(q, k_cache, v_cache, block_table, request_indices, gate, out)
        assert tokens_per_block == k_cache.size(2)
        assert selected_tokens.dtype == torch.int32 and selected_tokens.stride(2) == 1
        assert selected_tokens.shape == (k_cache.size(1), q.size(0), 520 if region_ids else 4104)
        if region_ids:
            assert context
        elif context or wave:
            # Both planners infer the remaining seven positions from the first entry.
            runs = selected_tokens[..., 8:].unflatten(-1, (-1, 8))
            first = runs[..., :1]
            expected = torch.where(first >= 0, first + torch.arange(8, device=q.device), -1)
            assert ((first < 0) | (first % 8 == 0)).all() and (runs == expected).all()


sparse_gqa = SparseGqa()


class SwaPrepareKv(OpWrapper):
    """Snapshot a resident prefix and append BF16 [T,G,192] K/V.

    The int32 page table belongs to a single request. The two output buffers
    hold at most window_size - 1 old tokens followed by all current tokens."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (Cell("Truncate a prefix mid-page and append a short chunk.", dict(past=550, rows=8)),)

    def __call__(
        self,
        k_cache: Tensor,
        v_cache: Tensor,
        block_table: Tensor,
        k_cur: Tensor,
        v_cur: Tensor,
        *,
        past_len: int,
        window_size: int,
        k_out: Tensor,
        v_out: Tensor,
    ) -> tuple[Tensor, Tensor, int]:
        return step5_swa512_prepare_kv_cute(
            k_cache,
            v_cache,
            block_table,
            k_cur,
            v_cur,
            past_len=past_len,
            window_size=window_size,
            k_out=k_out,
            v_out=v_out,
        )

    def reference(
        self,
        k_cache: Tensor,
        v_cache: Tensor,
        block_table: Tensor,
        k_cur: Tensor,
        v_cur: Tensor,
        *,
        past_len: int,
        window_size: int,
        k_out: Tensor,
        v_out: Tensor,
    ) -> tuple[Tensor, Tensor, int]:
        prior = min(past_len, window_size - 1)
        pos = torch.arange(past_len - prior, past_len, device=k_cur.device)
        tpb = k_cache.size(2)
        page = block_table[pos // tpb].long()

        def append(cache: Tensor, current: Tensor) -> Tensor:
            old = cache[page.clamp_min(0), :, pos % tpb, :192]
            old[page < 0] = 0
            return torch.cat((old, current), dim=0)

        return append(k_cache, k_cur), append(v_cache, v_cur), prior

    def is_valid(
        self,
        k_cache: Tensor,
        v_cache: Tensor,
        block_table: Tensor,
        k_cur: Tensor,
        v_cur: Tensor,
        *,
        past_len: int,
        window_size: int,
        k_out: Tensor,
        v_out: Tensor,
    ) -> None:
        assert k_cache.shape == v_cache.shape and k_cache.size(-1) >= 192
        assert block_table.dtype == torch.int32 and block_table.is_contiguous()
        assert block_table.numel() * k_cache.size(2) >= past_len
        assert k_cur.shape == v_cur.shape and k_cur.shape[1:] == (k_cache.size(1), 192)
        rows = min(past_len, window_size - 1) + k_cur.size(0)
        assert k_out.shape == v_out.shape == (rows, k_cache.size(1), 192)
        assert k_out.is_contiguous() and v_out.is_contiguous()
        for t in (k_cache, v_cache, k_cur, v_cur, k_out, v_out):
            assert t.dtype == torch.bfloat16 and t.stride(-1) == 1


swa_prepare_kv = SwaPrepareKv()


class SwaPrefill(OpWrapper):
    """Causal window attention over one BF16 [T,H,192] context.

    Keys and values include the resident prefix. Gate logits are per head."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell("Strided current QKV views at the beginning of a request.", dict(past=0, rows=9)),
        Cell("A cached prefix forces left and right causal masking.", dict(past=511, rows=8)),
    )

    @staticmethod
    def supports(device: torch.device, head_dim: int, heads: int, kv_heads: int, rows: int) -> bool:
        """Check whether the prefill kernel can tile this context layout."""
        return (
            device.type == "cuda"
            and torch.cuda.get_device_capability(device)[0] == 10
            and head_dim == 192
            and 128 % (heads // kv_heads) == 0
            and rows >= 1
        )

    def __call__(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        *,
        past_len: int,
        window_size: int,
        gate: Tensor,
        sm_scale: float,
        out: Tensor,
    ) -> Tensor:
        return step5_swa512_prefill_cute(
            q,
            k,
            v,
            past_len=past_len,
            window_size=window_size,
            gate=gate,
            sm_scale=sm_scale,
            out=out,
        )

    def reference(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        *,
        past_len: int,
        window_size: int,
        gate: Tensor,
        sm_scale: float,
        out: Tensor,
    ) -> Tensor:
        group = q.shape[1] // k.shape[1]
        keys = k.float().repeat_interleave(group, dim=1).transpose(0, 1)
        values = v.float().repeat_interleave(group, dim=1).transpose(0, 1)
        query_pos = torch.arange(q.size(0), device=q.device)[:, None] + past_len
        key_pos = torch.arange(k.size(0), device=q.device)
        visible = (key_pos <= query_pos) & (key_pos > query_pos - window_size)
        with true_fp32_matmul():
            scores = q.float().transpose(0, 1) @ keys.transpose(1, 2) * sm_scale
            weights = scores.masked_fill(~visible, -torch.inf).softmax(-1)
            pooled = (weights @ values).transpose(0, 1)
        return (pooled * torch.sigmoid(gate.float())[..., None]).to(q.dtype).flatten(1)

    def is_valid(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        *,
        past_len: int,
        window_size: int,
        gate: Tensor,
        sm_scale: float,
        out: Tensor,
    ) -> None:
        assert q.size(-1) == k.size(-1) == 192
        assert past_len >= 0 and window_size > 0
        for t in (q, k, v, out):
            assert t.data_ptr() % 16 == 0 and t.stride(0) % 8 == 0


swa_prefill = SwaPrefill()


class SwaDecode(OpWrapper):
    """Attend each BF16 [T,H,D] query to its own causal window in HND pages.

    Only the first 192 channels are live. Each query has an independent
    position even when several speculative tokens share the same request."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(
            "Four consecutive verification rows per request, including a missing page.",
            dict(rows=8),
        ),
        Cell("A mixed-batch generation suffix has strided 192-channel queries.", dict(rows=65)),
    )

    @staticmethod
    def supports(device: torch.device, head_dim: int, kv_heads: int, rows: int) -> bool:
        """Check the native decode layout and the multi-group token limit."""
        return (
            device.type == "cuda"
            and torch.cuda.get_device_capability(device)[0] == 10
            and head_dim == 192
            and (kv_heads == 1 or rows <= 64)
        )

    def __call__(
        self,
        q: Tensor,
        k_cache: Tensor,
        v_cache: Tensor,
        block_table: Tensor,
        request_indices: Tensor,
        positions: Tensor,
        *,
        gate: Tensor,
        softmax_scale: float,
        window: int,
        out: Tensor | None = None,
    ) -> Tensor:
        return step5_swa512_decode_cute(
            q,
            k_cache,
            v_cache,
            block_table,
            request_indices,
            positions,
            gate=gate,
            softmax_scale=softmax_scale,
            window=window,
            out=out,
        )

    def reference(
        self,
        q: Tensor,
        k_cache: Tensor,
        v_cache: Tensor,
        block_table: Tensor,
        request_indices: Tensor,
        positions: Tensor,
        *,
        gate: Tensor,
        softmax_scale: float,
        window: int,
        out: Tensor | None = None,
    ) -> Tensor:
        tokens = positions.long()[:, None] - torch.arange(window, device=q.device)
        tokens = tokens[None, :, :].expand(k_cache.size(1), -1, -1)
        return _gated_paged(
            q, k_cache, v_cache, block_table, request_indices, tokens, gate, softmax_scale
        )

    def is_valid(
        self,
        q: Tensor,
        k_cache: Tensor,
        v_cache: Tensor,
        block_table: Tensor,
        request_indices: Tensor,
        positions: Tensor,
        *,
        gate: Tensor,
        softmax_scale: float,
        window: int,
        out: Tensor | None = None,
    ) -> None:
        _check_pages(q, k_cache, v_cache, block_table, request_indices, gate, out)
        assert positions.dtype in (torch.int32, torch.int64) and positions.is_contiguous()
        assert positions.shape == request_indices.shape and window > 0


swa_decode = SwaDecode()
