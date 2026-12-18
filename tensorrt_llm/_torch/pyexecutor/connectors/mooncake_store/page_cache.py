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
"""The checkpoint's page cache dropped before host memory is pinned: one helper, no imports beyond the standard
library, so that the Mooncake store's ctx worker (through validation.py) and the kv_pool mover, which runs by path
without importing tensorrt_llm, call the same code."""

import os
import time
from typing import Optional, Tuple


def drop_checkpoint_page_cache(model_dir: str) -> Optional[Tuple[int, int, float]]:
    """Evict the checkpoint's file pages from the page cache (posix_fadvise DONTNEED) before the segment is mounted.

    `validate_node_budget` measures against `MemAvailable`, which counts the page cache the weight load just filled
    (~500 GiB of checkpoint on a GB300 node). Four ranks then mount and pin their segments at once (~436 GiB), so the
    kernel must reclaim ~200 GiB of file pages within the seconds of the mount; when it cannot keep up, the step is
    OOM-killed (oom_kill events seconds after the mount). Dropping the pages
    first turns the claim into free memory. Pages still mapped by a process stay; the call is idempotent across the
    node's ranks. Returns (files, bytes, seconds), or None when `model_dir` is not a local directory.
    """
    if not model_dir or not os.path.isdir(model_dir):
        return None
    began = time.monotonic()
    files = total = 0
    for root, _, names in os.walk(model_dir):
        for name in names:
            path = os.path.join(root, name)
            try:
                fd = os.open(path, os.O_RDONLY)
            except OSError:
                continue
            try:
                total += os.fstat(fd).st_size
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                files += 1
            except OSError:
                pass
            finally:
                os.close(fd)
    return files, total, time.monotonic() - began
