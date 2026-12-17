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
# FORKED_FROM: tensorrt_llm/_torch/cute_dsl_kernels/megamoe_fenceless_combine.py@0d95ec46cc
"""Fenceless combine: a deferred generation-phase MegaMoE launch's FC2 rows as words its reduce polls.

Without it, a launch that leaves its top-k reduce to the caller sends each FC2 row slice to its source rank's
pre-reduced plane with a bulk copy, and the reduce may read the plane only once the launch is complete: after its tail
has waited for every CTA's NVLink writes, fenced the system and seen every peer arrive. With it (off:
``_FENCELESS_COMBINE_MIN_WORLD`` is None, so no launch takes it):

* the FC2 epilogue sends each 64-bit word of a slice XOR ``COMBINE_WORD_XOR`` with relaxed system-scope vector
  stores (each element its own single-copy-atomic location), and every main-kernel CTA releases the dependent reduce
  once its epilogue is done, so the reduce is resident while the tail runs;
* the reduce (``megamoe_topk_reduce_tail``, both forms) polls its rows' words before it waits for the launch, reloads a
  word until it is non-zero, decodes the rows into registers, then waits for the launch as before and clears the words
  once they are final. A word still zero after a bound is reloaded after that wait (only the data word equal to the
  mask encodes to zero, and a dropped route's row is never written), so the launch still bounds the wait. A route
  whose weight is zero is read only after the wait. The reduce's arithmetic is unchanged, so the results are bit for
  bit the same.

The zero word decodes to the largest finite BF16 four times, so a never-written row multiplies its zero weight into
exactly zero, as the stock reduce does with finite stale data. The words are cleared by the reduce; a launch whose
plane no reduce took (a caller that read the plane itself, which then saw the encoded words) leaves them, so the MegaMoE
local backend clears that plane on the stream before the next launch on it. Only the two reduce forms decode the
words, so it is off: a caller that reads the plane itself must keep it off. Every rank and step of a process sees the
same setting.
"""

from typing import Optional

#: World size from which the fenceless combine runs once enabled.
FENCELESS_COMBINE_DEFAULT_MIN_WORLD = 32
#: XOR applied to every 64-bit combine word: four BF16 0x7F7F (the largest finite value), so zero data travels as a
#: non-zero word and the zero word decodes finite.
COMBINE_WORD_XOR = 0x7F7F7F7F7F7F7F7F
#: How long a reduce thread polls a word before it waits for the launch and reads it then, in nanoseconds.
COMBINE_POLL_BOUND_NS = 64_000
#: Sleep between two polls of the same words, in nanoseconds.
COMBINE_POLL_SLEEP_NS = 64


#: World size from which deferred generation-phase launches send fenceless combine words, or None (off).
_FENCELESS_COMBINE_MIN_WORLD: Optional[int] = None


def fenceless_combine_runs_at(world_size: int) -> bool:
    """Whether a deferred generation-phase launch of this process at ``world_size`` sends fenceless combine words."""
    return _FENCELESS_COMBINE_MIN_WORLD is not None and world_size >= _FENCELESS_COMBINE_MIN_WORLD


__all__ = [
    "COMBINE_POLL_BOUND_NS",
    "COMBINE_POLL_SLEEP_NS",
    "COMBINE_WORD_XOR",
    "FENCELESS_COMBINE_DEFAULT_MIN_WORLD",
    "fenceless_combine_runs_at",
]
