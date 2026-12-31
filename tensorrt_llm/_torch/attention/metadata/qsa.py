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
"""QSA page and token mappings for the current batch."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..backends.sparse.qsa.metadata import QSAMetadataMixin
from .base import _Registry
from .sparse import SparseMetadata

if TYPE_CHECKING:
    from .batch_inputs import BatchInputs, MetadataConfig


class QSAMetadata(QSAMetadataMixin, SparseMetadata):
    """Map each token to its request, logical position and visible compressed blocks."""

    def __init__(self, registry: _Registry, config: MetadataConfig) -> None:
        super().__init__(registry, config)
        self._init_qsa_buffers(separate_draft_table=False, prefix=config.buffer_name_prefix)

    def prepare(self, inputs: BatchInputs) -> None:
        if not self.qsa_has_local_layers:
            return
        if inputs.stage_host:
            self._refresh_qsa_speculative_snapshot_state()
        else:
            self._refresh_qsa_block_table()
            self._refresh_qsa_token_mapping()
