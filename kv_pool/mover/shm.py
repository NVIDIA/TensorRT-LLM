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
"""A mover for arenas that are files mapped by every process: the reference mover, used by the tests.

Every arena is one file of `nslots * block_bytes` bytes. On one machine all ranks map the same files, so a transfer
is a memory copy. It stands in for the real movers (CUDA copies inside a node, network transfers across nodes), which
have the same `execute(task)` entry.
"""

import os

import numpy as np


class MappedArena:
    def __init__(self, path, nslots, block_bytes, create=False):
        self.path, self.nslots, self.block_bytes = path, nslots, block_bytes
        if create:
            with open(path, "wb") as fh:
                fh.truncate(nslots * block_bytes)
        self.view = np.memmap(path, dtype=np.uint8, mode="r+", shape=(nslots, block_bytes))

    def unlink(self):
        del self.view
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass


class MappedMover:
    def __init__(self, block_bytes, arenas=None):
        self.block_bytes = block_bytes
        self.arenas = dict(arenas or {})  # arena id -> MappedArena
        self.info = {}
        self.pool = None

    def bind(self, pool):
        self.pool = pool

    def _arena(self, aid):
        a = self.arenas.get(aid)
        if a is None:
            if aid not in self.info:
                self.info = self.pool.arenas()
            i = self.info[aid]
            a = self.arenas[aid] = MappedArena(i["where"], i["nslots"], self.block_bytes)
        return a

    def execute(self, task):
        src = self._arena(task.src_arena).view
        dst = self._arena(task.dst_arena).view
        dst[task.dst_slots] = src[task.src_slots]
