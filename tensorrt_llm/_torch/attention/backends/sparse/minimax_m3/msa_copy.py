# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Metadata uploads shared by both MiniMax sparse attention backends."""

import torch

from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.device_copy import CopySiteEnum, Direction
from tensorrt_llm._utils import prefer_pinned


class MsaCopySite(CopySiteEnum):
    """Graph inputs first read in the MiniMax forward pass."""

    SHORT_TABLE = ("msa.short_table", Direction.H2D)
    VALID_BLOCKS = ("msa.valid_blocks", Direction.H2D)
    CACHE_SLOTS = ("msa.cache_slots", Direction.H2D)
    DEVICE_CACHE_SLOTS = ("msa.device_cache_slots", Direction.D2D)
    SLOT_TAIL = ("msa.slot_tail", Direction.FILL)
    KV_INDICES = ("msa.kv_indices", Direction.H2D)
    BLOCK_TABLE = ("msa.block_table", Direction.H2D)
    SEQ_LENS = ("msa.seq_lens", Direction.H2D)
    QO_LENS = ("msa.qo_lens", Direction.H2D)
    CU_Q_LENS = ("msa.cu_q_lens", Direction.H2D)
    CU_KV_LENS = ("msa.cu_kv_lens", Direction.H2D)
    BATCH_ROW = ("msa.batch_row", Direction.H2D)
    INTRA_ROW = ("msa.intra_row", Direction.H2D)
    STAGED_KV_LENS = ("msa.staged_kv_lens", Direction.H2D)
    FOLD_SLOTS = ("msa.fold_slots", Direction.H2D)
    FOLD_CONTROL = ("msa.fold_control", Direction.H2D)


def copy_msa_metadata(
    site: MsaCopySite,
    buffer: torch.Tensor,
    host: torch.Tensor,
    *,
    force: bool = False,
) -> bool:
    """Update a single-writer table or fold buffer shared by the engine's graph keys.

    Keep the record on the full buffer. Its live view can grow or shrink each step.
    Graph-written buffers always go through device_copy.copy directly.
    """
    dst = buffer
    if host.shape != buffer.shape:
        dst = buffer[: host.shape[0], : host.shape[1]] if host.ndim == 2 else buffer[: host.numel()]
    copier = device_copy.current()
    if copier is None or copier.metadata_copies is None:
        return device_copy.copy(site, dst, host)
    return copier.metadata_copies.update(
        buffer,
        site,
        host,
        view=dst,
        changed_span=site is MsaCopySite.BLOCK_TABLE,
        force=force,
        pin_memory=prefer_pinned(),
    )
