# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Metadata uploads shared by both MiniMax sparse attention backends."""

import torch

from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.device_copy import CopySiteEnum, Direction
from tensorrt_llm._utils import prefer_pinned


class MsaCopySite(CopySiteEnum):
    """Inputs read by the MiniMax forward unless preparation needs them earlier.

    An eager device prefix sum reads SEQ_LENS and eager subpage expansion reads BLOCK_TABLE.
    Both readers must issue any pending upload before reading the buffer.
    """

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


def copy_msa_metadata(
    site: CopySiteEnum,
    buffer: torch.Tensor,
    host: torch.Tensor,
    *,
    force: bool = False,
    snapshot: bool = True,
) -> bool:
    """Update a single-writer table or fold buffer shared by the engine's graph keys.

    A 2-D host table updates the leading rows and columns of a 2-D device buffer.
    A 1-D slot vector or control word updates the leading host.numel() elements of a
    1-D device buffer. Keep the record on the full buffer as the live view changes.
    Pass snapshot=False only for fresh sources that stay immutable through the upload.
    Graph-written buffers go through device_copy.copy directly.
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
        snapshot=snapshot,
    )
