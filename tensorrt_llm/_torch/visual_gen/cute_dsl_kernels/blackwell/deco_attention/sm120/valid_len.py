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
"""Per-sample valid prefix lengths: the kernels of the family read the caller's int32 lengths [B] in place."""

import cutlass
from cutlass import Int32, Int64

from ..common.mem import load_invariant


def valid_len(lens_p, b, s):
    """Return the valid length of batch element b: the int32 word b at lens_p clamped to [0, s]; s without lens_p."""
    if lens_p is None:
        return s
    n = load_invariant(Int32, Int64(lens_p) + Int64(b) * Int64(4))
    return cutlass.max(cutlass.min(n, Int32(s)), Int32(0))


def query_len(lens, b, s, n_k):
    """Return the valid queries of batch element b of n_k valid keys: n_k with seq lengths, else lens.q clamped to
    [0, s] (s without it)."""
    if lens.seq is not None:
        return n_k
    return valid_len(lens.q, b, s)


def live_rows(lens, n_q, n_k):
    """Return n_q, or 0 for a batch element without a valid key when lens.kv bounds the keys."""
    if lens.kv is not None:
        return Int32(cutlass.select_(n_k > 0, n_q, Int32(0)))
    return n_q
