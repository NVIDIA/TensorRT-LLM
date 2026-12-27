# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sliding-window attention and BF16 KV append for nine-token verification blocks."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ...kernels.paged_verify_launch import HEAD_DIM, PAGE, QUERY_ROWS

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    from .ergo_fmha_sliding import FmhaSlidingAttention


def window_pools(
    manager: KVCacheManagerV2, tables: torch.Tensor, kv_heads: int, window: int
) -> dict[int, tuple[torch.Tensor, int]]:
    """The BF16 sliding-window pool view and the pool index of each target layer."""
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.bindings.internal import thop

    views = {}
    for layer in manager.target_layer_ids:
        spec = manager.get_layer_cache_spec(layer)
        if spec.dtype == DataType.FP8:
            continue
        if not (
            spec.dtype == DataType.BF16
            and spec.sliding_window_size in (None, window)
            and spec.num_kv_heads == kv_heads
            and spec.head_dim == HEAD_DIM
            and manager.tokens_per_block == PAGE
            and manager.get_layer_kv_factor(layer) == 2
        ):
            raise ValueError("Unexpected BF16 sliding KV geometry")
        local = manager.layer_offsets[layer]
        pool, _, _ = thop.build_trtllm_gen_kv_cache_metadata(
            manager.kv_cache_pool_pointers,
            manager.kv_cache_pool_mapping,
            tables,
            local,
            kv_heads,
            PAGE,
            HEAD_DIM,
            2,
            manager.get_attention_page_extent(local),
            0,
            0,
            1,
            torch.bfloat16,
        )
        views[layer] = pool, int(manager.kv_cache_pool_mapping[local, 0])
    return views


class SlidingAttention:
    """Prepare the launch at load and bind each manager's BF16 target pools on first use.

    With `fused` (TEP8 geometry), the kernel applies the local q/k norm and RoPE to the raw rows.
    """

    def __init__(
        self,
        device: torch.device,
        enable_pdl: bool,
        *,
        kv_heads: int = 1,
        splits: int = 7,
        heads_per_kv: int | None = None,
        fused: bool = False,
    ) -> None:
        import cutlass
        import cutlass.cute as cute
        from cuda.bindings import driver

        from ...kernels.sliding_attention import WINDOW, ErgoSlidingAttentionKernel

        kernel = ErgoSlidingAttentionKernel(enable_pdl, kv_heads, splits, heads_per_kv, fused=fused)
        self.heads = kernel.heads_per_kv * kv_heads
        self.kv_heads = kv_heads
        self.window = WINDOW
        self.device = device
        self.fused = fused
        self._bindings: WeakKeyDictionary = WeakKeyDictionary()
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing() or torch.cuda.get_device_capability(
                device
            ) != (10, 3):
                raise RuntimeError("Prepare sliding attention on SM103 before capture")
            ptr, size, scalar = cutlass.Int64(0), cutlass.Int32(1), cutlass.Float32(1.0)
            self.launch = cute.compile(
                kernel,
                ptr,
                size,
                ptr,
                size,
                ptr,
                size,
                ptr,
                size,
                size,
                ptr,
                size,
                ptr,
                ptr,
                scalar,
                scalar,
                driver.CUstream(torch.cuda.current_stream(device).cuda_stream),
            )

    def bind(
        self, manager: KVCacheManagerV2, tables: torch.Tensor, lengths: torch.Tensor
    ) -> Callable:
        """Keep only pool views across steps. Each graph has its own table and lengths."""
        if manager not in self._bindings:
            self._bindings[manager] = window_pools(manager, tables, self.kv_heads, self.window)
        pools = self._bindings[manager]

        def attend(
            *,
            q: torch.Tensor,
            output: torch.Tensor,
            local_layer_idx: int,
            qk_norm: tuple[torch.Tensor, float] | None = None,
            rope: tuple[torch.Tensor, float] | None = None,
            **_,
        ) -> torch.Tensor:
            pool, index = pools[local_layer_idx]
            result, _ = ergo_sliding_attention(
                self,
                q,
                pool,
                tables[index, : lengths.numel()],
                lengths,
                output,
                qk_norm=qk_norm,
                rope=rope,
            )
            return result

        return attend


class ErgoSlidingAttention(OpWrapper):
    """Attend with normalized and rotated Q/K and append the same K and V bytes to the pool."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(why="an empty padding row must not write the pool", spec=dict(length=0)),
        Cell(why="a block with only new keys", spec=dict(length=QUERY_ROWS)),
        Cell(why="the append crosses two CTA ranges on one page", spec=dict(length=83)),
        Cell(why="a full window with a split page append", spec=dict(length=548)),
        Cell(why="only the final window has live pages", spec=dict(length=327680)),
        Cell(why="six splits per KV head on an attention-DP rank", spec=dict(length=548, batch=5)),
        Cell(why="five splits per KV head with a padded request", spec=dict(length=519, batch=7)),
        Cell(
            why="two splits with multiple softmax blocks and a cross-page append",
            spec=dict(length=548, batch=8, splits=2),
        ),
        Cell(
            why="eight queries per KV head on a TP8 rank with a cross-page append",
            spec=dict(length=545, batch=10, kv_heads=1, splits=7),
        ),
        Cell(
            why="one TP8 request at the smallest verification batch",
            spec=dict(length=545, batch=1, kv_heads=1, splits=7),
        ),
        Cell(
            why="a TP8 request beside a padded lane at two requests",
            spec=dict(length=548, batch=2, kv_heads=1, splits=7),
        ),
        Cell(
            why="sixteen TP8 requests with a cross-page append",
            spec=dict(length=545, batch=16, kv_heads=1, splits=7),
        ),
        Cell(
            why="raw TP8 rows: q/k norm and RoPE in the kernel, one request",
            spec=dict(length=545, batch=1, kv_heads=1, splits=7, fused=True),
        ),
        Cell(
            why="raw TP8 rows beside a padded lane at two requests",
            spec=dict(length=548, batch=2, kv_heads=1, splits=7, fused=True),
        ),
        Cell(
            why="raw TP8 rows whose append crosses two CTA ranges on one page",
            spec=dict(length=83, batch=1, kv_heads=1, splits=7, fused=True),
        ),
        Cell(
            why="raw TP8 rows of a block with only new keys",
            spec=dict(length=QUERY_ROWS, batch=4, kv_heads=1, splits=7, fused=True),
        ),
        Cell(
            why="raw TP8 rows at ten requests",
            spec=dict(length=545, batch=10, kv_heads=1, splits=7, fused=True),
        ),
        Cell(
            why="raw TP8 rows at sixteen requests with a cross-page append",
            spec=dict(length=545, batch=16, kv_heads=1, splits=7, fused=True),
        ),
    )

    def bind_verify(
        self,
        plans: Mapping[int, SlidingAttention | FmhaSlidingAttention],
        md: TrtllmAttentionMetadata,
        fallback: Callable,
    ) -> Callable:
        """Only captured, uniform verification steps can use a precompiled sliding plan."""
        plan = plans.get(md.num_seqs)
        if (
            plan is None
            or not md.is_cuda_graph
            or md.num_contexts
            or md.is_spec_dec_tree
            or md.num_tokens != md.num_seqs * QUERY_ROWS
        ):
            return fallback
        return plan.bind(
            md.kv_cache_manager, md.kv_cache_block_offsets, md.kv_lens_cuda_runtime[: md.num_seqs]
        )

    def __call__(
        self,
        plan: SlidingAttention,
        qkv: torch.Tensor,
        pool: torch.Tensor,
        table: torch.Tensor,
        lengths: torch.Tensor,
        out: torch.Tensor,
        *,
        qk_norm: tuple[torch.Tensor, float] | None = None,
        rope: tuple[torch.Tensor, float] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """A fused plan takes the raw rows with `qk_norm` (the layer's FP32 `[2, head_dim]` q/k
        weights and eps) and `rope` (the rows' int32 positions and base). `qkv` stays unchanged."""
        from cuda.bindings import driver
        from cutlass import Float32, Int32, Int64

        if plan.fused != (qk_norm is not None) or plan.fused != (rope is not None):
            raise ValueError(
                "A fused sliding plan takes qk_norm and rope; a plain plan takes neither"
            )
        if rope is not None and rope[0].dtype != torch.int32:
            raise ValueError("The fused sliding kernel reads int32 positions")
        weight, eps = qk_norm if qk_norm is not None else (None, 0.0)
        positions, theta = rope if rope is not None else (None, 1.0)
        lengths = lengths.contiguous()
        plan.launch(
            Int64(qkv.data_ptr()),
            Int32(qkv.stride(0)),
            Int64(out.data_ptr()),
            Int32(out.stride(0)),
            Int64(pool.data_ptr()),
            Int32(pool.size(0) * plan.kv_heads * PAGE),
            Int64(table.data_ptr()),
            Int32(table.stride(0)),
            Int32(table.stride(1)),
            Int64(lengths.data_ptr()),
            Int32(lengths.numel() * plan.kv_heads),
            Int64(0 if weight is None else weight.data_ptr()),
            Int64(0 if positions is None else positions.data_ptr()),
            Float32(eps),
            Float32(theta),
            driver.CUstream(torch.cuda.current_stream(qkv.device).cuda_stream),
        )
        return out, pool

    def is_valid(
        self,
        plan: SlidingAttention,
        qkv: torch.Tensor,
        pool: torch.Tensor,
        table: torch.Tensor,
        lengths: torch.Tensor,
        out: torch.Tensor,
        *,
        qk_norm: tuple[torch.Tensor, float] | None = None,
        rope: tuple[torch.Tensor, float] | None = None,
    ) -> None:
        assert qkv.is_cuda and all(
            t.device == plan.device for t in (qkv, out, pool, table, lengths)
        )
        assert plan.fused == (qk_norm is not None) == (rope is not None)
        if plan.fused:
            weight, _ = qk_norm
            positions, theta = rope
            assert plan.heads == 8 and plan.kv_heads == 1
            assert weight.dtype == torch.float32 and weight.shape == (2, HEAD_DIM)
            assert weight.is_contiguous() and weight.device == plan.device
            assert weight.data_ptr() % 16 == 0
            assert positions.dtype == torch.int32 and positions.shape == (qkv.shape[0],)
            assert positions.is_contiguous() and positions.device == plan.device
            assert theta > 0
        assert qkv.dtype == out.dtype == pool.dtype == torch.bfloat16
        b = lengths.numel()
        if plan.heads == 4:
            assert b == 1
        elif plan.heads == 8:
            assert 1 <= b <= 16
        else:
            assert 2 <= b <= 9
        for tensor, heads in ((qkv, plan.heads + 2 * plan.kv_heads), (out, plan.heads)):
            assert tensor.shape == (b * QUERY_ROWS, heads * HEAD_DIM)
            assert tensor.stride(1) == 1 and tensor.stride(0) >= tensor.size(1)
            assert tensor.data_ptr() % 16 == 0 and tensor.stride(0) % 8 == 0
        assert pool.ndim == 4 and pool.shape[1:] == (plan.kv_heads, PAGE, HEAD_DIM)
        assert pool.is_contiguous() and pool.data_ptr() % 128 == 0
        assert lengths.dtype == table.dtype == torch.int32 and lengths.shape == (b,)
        assert table.ndim == 3 and table.shape[:2] == (b, 2) and table.stride(2) == 1
        assert (
            max(
                pool.size(0) * plan.kv_heads * PAGE,
                table.stride(0),
                table.stride(1),
                qkv.stride(0),
                out.stride(0),
            )
            < 2**31
        )
        for request, length in enumerate(lengths.tolist()):
            assert 0 <= length <= table.size(2) * PAGE
            start = max(0, length - plan.window - QUERY_ROWS + 1)
            live = table[request, :, start // PAGE : (length + PAGE - 1) // PAGE]
            assert ((live >= 0) & (live < pool.size(0))).all()
            assert live.unique().numel() == live.numel()

    def reference(
        self,
        plan: SlidingAttention,
        qkv: torch.Tensor,
        pool: torch.Tensor,
        table: torch.Tensor,
        lengths: torch.Tensor,
        out: torch.Tensor,
        *,
        qk_norm: tuple[torch.Tensor, float] | None = None,
        rope: tuple[torch.Tensor, float] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append to a copy and attend over the exact causal window in FP32, after the FP64 q/k
        norm and RoPE of `ergo_qk_norm.reference` for raw rows."""
        if qk_norm is not None:
            from .ergo_qk_norm import ergo_qk_norm

            weight, eps = qk_norm
            positions, theta = rope
            qkv = ergo_qk_norm.reference(
                qkv,
                weight,
                eps,
                plan.heads,
                plan.kv_heads,
                HEAD_DIM,
                position_ids=positions,
                base=theta,
            )
        cache = pool.clone()
        result = torch.zeros_like(out)
        groups = plan.heads // plan.kv_heads
        rows = qkv.view(-1, plan.heads + 2 * plan.kv_heads, HEAD_DIM)
        with true_fp32_matmul():
            for request, length in enumerate(lengths.tolist()):
                first = length - QUERY_ROWS
                for token in range(max(0, -first), QUERY_ROWS):
                    pos = first + token
                    row = request * QUERY_ROWS + token
                    pages = table[request, :, pos // PAGE].long()
                    cache[pages, :, pos % PAGE] = rows[row, plan.heads :].view(
                        2, plan.kv_heads, HEAD_DIM
                    )
                    keys = torch.arange(max(0, pos + 1 - plan.window), pos + 1, device=pool.device)
                    blocks = table[request, :, keys // PAGE].long()
                    k, v = cache[blocks, :, keys % PAGE].float().transpose(1, 2).unbind(0)
                    q = rows[row, : plan.heads].float().view(plan.kv_heads, groups, HEAD_DIM)
                    scores = (q @ k.transpose(1, 2)) / math.sqrt(HEAD_DIM)
                    result[row] = (scores.softmax(dim=-1) @ v).flatten()
        return result, cache


ergo_sliding_attention = ErgoSlidingAttention()
