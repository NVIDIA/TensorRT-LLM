# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Sparse attention state for linear MTP-Eagle draft steps."""

from __future__ import annotations

import torch

from ..dsa import DSAMlaMetadata
from ..qsa import QSAMetadata
from .base import DraftMetadata
from .linear_lengths import LinearDraftLengthsMetadata


class DSADraftMetadata(DraftMetadata):
    """Derive DSA slot mappings and schedules after the draft lengths change."""

    requires = (LinearDraftLengthsMetadata, DSAMlaMetadata)
    draft_requires = (DSAMlaMetadata,)

    def begin_draft_loop(self, num_accepted: torch.Tensor) -> None:
        dsa = self.draft_metadata.get_metadata(DSAMlaMetadata)
        dsa.in_mtp_draft_loop = True
        dsa.mtp_num_accepted = num_accepted

    def begin_draft_step(self, step: int) -> None:
        dsa = self.draft_metadata.get_metadata(DSAMlaMetadata)
        dsa.indexer_skip_topk = step > 0 and dsa.sparse_metadata_params.mtp_index_share
        if step == 1:
            # All requests now decode together, including the initial context rows.
            dsa.max_gen_seq_len = 1
            dsa.num_ctx_kv_tokens = 0
            dsa.num_ctx_mla_kv_tokens = 0
            dsa.max_ctx_kv_len = 0
            dsa.num_ctx_cached_tokens = 0
            # Keep the step-zero decode decision. Enabling dense selection here
            # would replace the shared top-k with rows that include new draft tokens.
            if self.num_contexts and not dsa.skip_indexer_for_ctx_reqs:
                dsa.skip_indexer_for_gen_reqs = False
            dsa.skip_indexer_for_ctx_reqs = False
        dsa.derive_from_lengths(reuse_topk=dsa.indexer_skip_topk)

    def end_draft_loop(self) -> None:
        dsa = self.draft_metadata.get_metadata(DSAMlaMetadata)
        dsa.indexer_skip_topk = False
        dsa.in_mtp_draft_loop = False
        dsa.mtp_num_accepted = None


class QSADraftMetadata(DraftMetadata):
    """Map draft tokens to QSA pages and track each layer's captured selection."""

    requires = (LinearDraftLengthsMetadata, QSAMetadata)
    draft_requires = (QSAMetadata,)

    def begin_draft_loop(self, num_accepted: torch.Tensor) -> None:
        qsa = self.draft_metadata.get_metadata(QSAMetadata)
        qsa.qsa_in_mtp_draft_loop = True
        qsa.qsa_mtp_num_accepted = num_accepted
        qsa.qsa_shared_topk_captured_slots.clear()

    def begin_draft_step(self, step: int) -> None:
        qsa = self.draft_metadata.get_metadata(QSAMetadata)
        qsa.qsa_indexer_skip_topk = step > 0
        # The draft steps share pages. Only the packed rows and lengths change.
        qsa.refresh_qsa_mappings(refresh_pages=step == 0)

    def end_draft_loop(self) -> None:
        qsa = self.draft_metadata.get_metadata(QSAMetadata)
        qsa.qsa_indexer_skip_topk = False
        qsa.qsa_in_mtp_draft_loop = False
        qsa.qsa_mtp_num_accepted = None
        qsa.qsa_shared_topk_captured_slots.clear()
