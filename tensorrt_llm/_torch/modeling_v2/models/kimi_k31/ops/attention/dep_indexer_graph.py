# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host selection of the SM103 DEP k5 graph for heterogeneous long-KV generation."""

from typing import Optional

from tensorrt_llm._torch.attention.backends.interface import GraphVariant

DEP_INDEXER_VARIANT = "k31_dep_long_indexer"
MIN_LONG_TAIL = 512 * 1024
MIN_LONG_KEYS = 4 * 1024 * 1024
_DEP_TARGET_MODULE = ".kimi_k31_pro_nvfp4__sm_103__dep.modeling"


def is_nvfp4_dep_module(module) -> bool:
    return type(module).__module__.endswith(_DEP_TARGET_MODULE)


def long_indexer_shape(batch_size: int, draft_len: int) -> bool:
    return 20 <= batch_size <= 32 and draft_len == 5


def resolve_dep_indexer_graph_variant(
    manager, mapping, *, allow_capture_passes: bool
) -> Optional[GraphVariant]:
    if (
        manager is None
        or mapping is None
        or not getattr(mapping, "enable_attention_dp", False)
        or getattr(mapping, "tp_size", 1) not in (24, 28)
        or getattr(mapping, "pp_size", 1) != 1
        or getattr(mapping, "cp_size", 1) != 1
        or getattr(manager, "tokens_per_block", 0) != 64
        or getattr(manager, "use_fp4", False)
    ):
        return None
    limit = int(getattr(manager, "max_seq_len", 0) or 0)
    if not (1 << 20 <= limit <= 1 << 21) or (-limit % 256) < 2:
        return None

    def values(batch_size, draft_len):
        return (0, 1) if long_indexer_shape(batch_size, draft_len) else (0,)

    def of_step(batch_size, draft_len, kv_lens):
        return int(
            long_indexer_shape(batch_size, draft_len)
            and max(kv_lens, default=0) >= MIN_LONG_TAIL
            and sum(kv_lens) >= MIN_LONG_KEYS
        )

    def replayable(value, captured):
        return value if value in captured else min(captured, default=value)

    def passes(warmup_lengths, choices):
        # The existing <=K family skips the indexer. Only the longer capture needs both score kernels.
        long_capture = any(length > 2048 for length in warmup_lengths)
        return [
            (int(length), value)
            for length in warmup_lengths
            for value in choices
            if not (long_capture and length <= 2048 and value == 1)
        ]

    return GraphVariant(
        name=DEP_INDEXER_VARIANT,
        values=values,
        of_step=of_step,
        replayable=replayable,
        capture_passes=passes if allow_capture_passes else None,
    )
