# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Paged FP8 MQA logits and per-request GVR sampling eligibility for native SM103 k5 decode."""

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.cute_dsl_fp8_paged_mqa_logits import (
    compile_native_logits,
    cute_dsl_fp8_paged_mqa_logits,
    logits_row_stride,
)


class Fp8PagedMqaScoreFlags(OpWrapper):
    """Write six FP32 score rows per request into the caller's full-pitch storage.

    The score at (request, query, key) has the same bits as the native FP8 MQA result. Each
    row's last two physical words, outside the logical score width, contain its request's
    int32 context length and int32 GVR flag. All six flags are one if any of the six scores
    on a key in the request is negative zero, subnormal, infinite or NaN. The original selector handles
    those requests. The returned tensor is a view of the logical score columns. When supplied,
    the first 512 int32 arrival counters for the selector are cleared in the same initialization.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(why="one full context reaching the last physical key tile", spec={"lengths": (8201,)}),
        Cell(
            why="ragged requests on both sides of K, with independent physical key and score rows",
            spec={"lengths": (63, 2047, 2048, 2049, 7999)},
        ),
        Cell(
            why="k5 field width and a changed query in a captured graph",
            spec={"lengths": (7451, 8171, 6127, 5123) * 5},
        ),
    )

    def __call__(
        self,
        q,
        kv_cache,
        weights,
        context_lens,
        block_table,
        schedule,
        max_context_len,
        storage,
        arrival_counters=None,
    ):
        from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.fp8_paged_mqa_score_flags import (
            Fp8PagedMqaWithScoreFlags,
            initialize_score_flags,
        )

        batch, next_n, heads, head_dim = q.shape
        if not 1 <= batch <= 32 or (next_n, heads, head_dim) != (6, 32, 128):
            raise ValueError(
                "flagged SM103 indexer requires 1..32 native six-query rows of 32 heads"
            )
        if not 0 < max_context_len <= storage.shape[1] - 2:
            raise ValueError(
                "the score storage must include two physical words after the logical width"
            )
        n_tile = next_n * heads
        q3 = q.view(-1).as_strided((n_tile, head_dim, batch), (head_dim, 1, n_tile * head_dim))
        w2 = weights.view(-1).as_strided((n_tile, batch), (1, n_tile))
        pages, page = kv_cache.shape[:2]
        num_sms = schedule.shape[0] - 1
        logits = storage[:, :max_context_len]
        kernel = compile_native_logits(
            page, heads, head_dim, next_n, num_sms, Fp8PagedMqaWithScoreFlags, pdl=False
        )
        initialize_score_flags(context_lens, storage, arrival_counters)
        kernel(
            kv_cache.reshape(pages, -1),
            q3.view(torch.uint8),
            w2,
            logits,
            block_table,
            context_lens,
            schedule,
            pages,
            batch,
        )
        return logits

    def reference(
        self,
        q,
        kv_cache,
        weights,
        context_lens,
        block_table,
        schedule,
        max_context_len,
        storage,
        arrival_counters=None,
    ):
        """Independent FP64 reference for the logical score rows."""
        return cute_dsl_fp8_paged_mqa_logits.reference(
            q,
            kv_cache,
            weights,
            context_lens,
            block_table,
            schedule,
            max_context_len,
            1,
            None,
            storage[:, :max_context_len],
        )

    def is_valid(
        self,
        q,
        kv_cache,
        weights,
        context_lens,
        block_table,
        schedule,
        max_context_len,
        storage,
        arrival_counters=None,
    ):
        batch = q.shape[0]
        assert 1 <= batch <= 32 and q.shape[1:] == (6, 32, 128)
        assert q.dtype == torch.float8_e4m3fn and q.is_contiguous()
        assert (
            weights.dtype == torch.float32
            and weights.shape == (6 * batch, 32)
            and weights.is_contiguous()
        )
        assert kv_cache.dtype == torch.uint8 and kv_cache.shape[1:] == (64, 1, 132)
        assert kv_cache.stride(1) == 132 and kv_cache.stride(-1) == 1
        assert (
            context_lens.shape == (batch,)
            and context_lens.dtype == torch.int32
            and context_lens.is_contiguous()
        )
        assert (
            block_table.shape[0] == batch
            and block_table.dtype == torch.int32
            and block_table.is_contiguous()
        )
        assert schedule.dtype == torch.int32 and schedule.is_contiguous()
        assert schedule.shape == (
            torch.cuda.get_device_properties(q.device).multi_processor_count + 1,
            2,
        )
        pitch = logits_row_stride(max_context_len)
        assert 0 < max_context_len <= pitch - 2
        assert (
            storage.shape == (batch * 6, pitch)
            and storage.is_contiguous()
            and storage.dtype == torch.float32
        )
        if arrival_counters is not None:
            assert arrival_counters.dtype == torch.int32 and arrival_counters.is_contiguous()
            assert arrival_counters.device == q.device and arrival_counters.numel() >= 512
        assert all(
            x.device == q.device
            for x in (kv_cache, weights, context_lens, block_table, schedule, storage)
        )


fp8_paged_mqa_score_flags = Fp8PagedMqaScoreFlags()
