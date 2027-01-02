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
"""QSA state for linear MTP-Eagle draft steps."""

from __future__ import annotations

import torch

from ..qsa import QSAMetadata
from .base import DraftMetadata
from .linear_lengths import LinearDraftLengthsMetadata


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
