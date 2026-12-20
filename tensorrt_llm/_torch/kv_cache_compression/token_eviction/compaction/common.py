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

"""Commit a completed set of KV moves before releasing target and draft pages."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..manager import EvictionRequest


def update_cache_lengths(
    batch: Sequence[EvictionRequest],
    destinations: Sequence[range],
) -> None:
    """Account for every successful move before a resize can fail."""
    if len(destinations) != len(batch):
        raise ValueError("Each compacted request needs one retained length")
    targets, target_sizes = [], []
    drafts, draft_sizes = [], []
    for item, destination in zip(batch, destinations, strict=True):
        kept = destination.stop
        request = item.request
        request.py_num_compressed_tokens += item.source_length - kept
        targets.append(item.target_cache)
        target_sizes.append(kept + item.target_tail_length)
        if item.draft_cache is not None:
            drafts.append(item.draft_cache)
            draft_sizes.append(kept + item.draft_tail_length)

    # One native call per manager. Never replay a partially failed resize.
    for name, caches, sizes in (
        ("target", targets, target_sizes),
        ("draft", drafts, draft_sizes),
    ):
        if not caches:
            continue
        if len(caches) == 1:
            if not caches[0].resize(sizes[0], None):
                raise RuntimeError(
                    f"Failed to resize {name} KV for request {batch[0].request.py_request_id} to {sizes[0]} tokens"
                )
            continue
        owner = getattr(caches[0], "manager", None)
        resize_many = getattr(owner, "resize_many", None)
        if resize_many is not None:
            results = resize_many(caches, sizes, [None] * len(caches))
        else:
            results = [cache.resize(size, None) for cache, size in zip(caches, sizes)]
        if not all(results):
            row = results.index(False)
            rid = batch[row].request.py_request_id
            raise RuntimeError(
                f"Failed to resize {name} KV for request {rid} to {sizes[row]} tokens"
            )
