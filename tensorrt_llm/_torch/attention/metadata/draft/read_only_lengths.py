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
"""Draft lengths for an external assistant that only reads the target KV cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ..base import _Registry
from ..core import TrtllmCoreMetadata
from .base import DraftMetadata

if TYPE_CHECKING:
    from ...backends.trtllm import TrtllmAttentionMetadata
    from ..batch_inputs import MetadataConfig


def set_shared_kv_draft_lengths(
    target: TrtllmAttentionMetadata | TrtllmCoreMetadata,
    draft: TrtllmAttentionMetadata | TrtllmCoreMetadata,
    num_accepted_tokens: torch.Tensor,
) -> None:
    """Keep all context tokens and only the accepted generation tokens."""
    draft.num_chunked_ctx_requests = 0
    # The target lengths already include the overlap scheduler's correction.
    gen = slice(target.num_contexts, target.num_seqs)
    lengths = draft.kv_lens_cuda_runtime
    lengths[: target.num_contexts].zero_()
    torch.sub(num_accepted_tokens[gen], target.seq_lens_cuda[gen], out=lengths[gen])
    lengths.add_(target.kv_lens_cuda_runtime)


class ReadOnlyDraftLengthsMetadata(DraftMetadata):
    """Use one query per request over the same accepted prefix for all draft steps."""

    requires = (TrtllmCoreMetadata,)
    draft_requires = (TrtllmCoreMetadata,)

    def __init__(self, registry: _Registry, config: MetadataConfig) -> None:
        super().__init__(registry, config)
        self._one_token_per_seq = torch.ones((config.max_num_sequences,), dtype=torch.int)

    def begin_draft_loop(self, num_accepted: torch.Tensor) -> None:
        target = self.get_metadata(TrtllmCoreMetadata)
        assert target is not None
        draft = self.draft_metadata
        draft._set_rows(self._one_token_per_seq[: target.num_seqs], num_contexts=0)
        draft.seq_lens_cuda.fill_(1)
        draft.host_request_types_runtime.fill_(1)
        if target.num_contexts:
            draft.host_total_kv_lens[0] = 0
            torch.add(
                target.host_total_kv_lens[0],
                target.host_total_kv_lens[1],
                out=draft.host_total_kv_lens[1],
            )
        set_shared_kv_draft_lengths(target, draft, num_accepted)

    def begin_draft_step(self, step: int) -> None:
        self.draft_metadata.invalidate_step_caches()
