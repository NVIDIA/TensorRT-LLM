# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sliding-window attention and BF16 KV append for one TP16 verification block."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ...kernels.paged_verify_launch import HEAD_DIM, PAGE, QUERY_ROWS

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2


class SlidingAttention:
    """Prepare the launch at load and bind each manager's BF16 target pools on first use."""

    def __init__(self, device: torch.device, enable_pdl: bool) -> None:
        import cutlass
        import cutlass.cute as cute
        from cuda.bindings import driver

        from ...kernels.sliding_attention import HEADS, WINDOW, ErgoSlidingAttentionKernel

        self.heads = HEADS
        self.window = WINDOW
        self.device = device
        self._bindings: WeakKeyDictionary = WeakKeyDictionary()
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing() or torch.cuda.get_device_capability(
                device
            ) != (10, 3):
                raise RuntimeError("Prepare sliding attention on SM103 before capture")
            ptr, size = cutlass.Int64(0), cutlass.Int32(1)
            self.launch = cute.compile(
                ErgoSlidingAttentionKernel(enable_pdl),
                ptr,
                size,
                ptr,
                size,
                ptr,
                size,
                ptr,
                size,
                ptr,
                driver.CUstream(torch.cuda.current_stream(device).cuda_stream),
            )

    def _views(
        self, manager: KVCacheManagerV2, tables: torch.Tensor
    ) -> dict[int, tuple[torch.Tensor, int]]:
        from tensorrt_llm.bindings import DataType
        from tensorrt_llm.bindings.internal import thop

        views = {}
        for layer in manager.target_layer_ids:
            spec = manager.get_layer_cache_spec(layer)
            if spec.dtype == DataType.FP8:
                continue
            if not (
                spec.dtype == DataType.BF16
                and spec.sliding_window_size in (None, self.window)
                and spec.num_kv_heads == 1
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
                1,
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

    def bind(
        self, manager: KVCacheManagerV2, tables: torch.Tensor, lengths: torch.Tensor
    ) -> Callable:
        """Keep only pool views across steps. Each graph has its own table and lengths."""
        if manager not in self._bindings:
            self._bindings[manager] = self._views(manager, tables)
        pools = self._bindings[manager]

        def attend(
            *, q: torch.Tensor, output: torch.Tensor, local_layer_idx: int, **_
        ) -> torch.Tensor:
            pool, index = pools[local_layer_idx]
            result, _ = ergo_sliding_attention(self, q, pool, tables[index, :1], lengths, output)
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
    )

    def __call__(
        self,
        plan: SlidingAttention,
        qkv: torch.Tensor,
        pool: torch.Tensor,
        table: torch.Tensor,
        lengths: torch.Tensor,
        out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from cuda.bindings import driver
        from cutlass import Int32, Int64

        plan.launch(
            Int64(qkv.data_ptr()),
            Int32(qkv.stride(0)),
            Int64(out.data_ptr()),
            Int32(out.stride(0)),
            Int64(pool.data_ptr()),
            Int32(pool.size(0) * PAGE),
            Int64(table.data_ptr()),
            Int32(table.stride(1)),
            Int64(lengths.data_ptr()),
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
    ) -> None:
        assert qkv.is_cuda and all(
            t.device == plan.device for t in (qkv, out, pool, table, lengths)
        )
        assert qkv.dtype == out.dtype == pool.dtype == torch.bfloat16
        for tensor, heads in ((qkv, plan.heads + 2), (out, plan.heads)):
            assert tensor.shape == (QUERY_ROWS, heads * HEAD_DIM)
            assert tensor.stride(1) == 1 and tensor.stride(0) >= tensor.size(1)
            assert tensor.data_ptr() % 16 == 0 and tensor.stride(0) % 8 == 0
        assert pool.ndim == 4 and pool.shape[1:] == (1, PAGE, HEAD_DIM)
        assert pool.is_contiguous() and pool.data_ptr() % 128 == 0
        assert lengths.dtype == table.dtype == torch.int32 and lengths.shape == (1,)
        assert table.ndim == 3 and table.shape[:2] == (1, 2) and table.stride(2) == 1
        assert max(pool.size(0) * PAGE, table.stride(1), qkv.stride(0), out.stride(0)) < 2**31
        length = int(lengths[0])
        assert 0 <= length <= table.size(2) * PAGE
        start = max(0, length - plan.window - QUERY_ROWS + 1)
        live = table[0, :, start // PAGE : (length + PAGE - 1) // PAGE]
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append to a copy and attend over the exact causal window in FP32."""
        length = int(lengths[0])
        first = length - QUERY_ROWS
        rows = qkv.view(QUERY_ROWS, plan.heads + 2, HEAD_DIM)
        cache = pool.clone()
        result = torch.zeros_like(out)
        with true_fp32_matmul():
            for row in range(max(0, -first), QUERY_ROWS):
                pos = first + row
                pages = table[0, :, pos // PAGE].long()
                cache[pages, 0, pos % PAGE] = rows[row, plan.heads :]
                keys = torch.arange(max(0, pos + 1 - plan.window), pos + 1, device=pool.device)
                blocks = table[0, :, keys // PAGE].long()
                k, v = cache[blocks, 0, keys % PAGE].float().unbind(0)
                scores = (rows[row, : plan.heads].float() @ k.T) / math.sqrt(HEAD_DIM)
                result[row] = (scores.softmax(dim=-1) @ v).flatten()
        return result, cache


ergo_sliding_attention = ErgoSlidingAttention()
