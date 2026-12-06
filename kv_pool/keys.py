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
"""Block keys.

The key of a block is a chained hash: it covers the block's tokens, every token before them, and the tokens after
the block that a one-model draft reads (the look-ahead). Two requests with the same token prefix get the same keys.
The definition is the one the store connector uses, with its own seed, so that pool keys and store keys never mix.

A prompt of N tokens has `max(0, N - lookahead) // tokens_per_block` keys. Its last tokens never get a key.
"""

import hashlib

import numpy as np

DIGEST_BYTES = 16


def _digest(*parts):
    h = hashlib.blake2b(digest_size=DIGEST_BYTES)
    for p in parts:
        h.update(p)
    return h.digest()


def seed(cache_salt=None, lookahead=0, layout=b""):
    """Start of a chain. `layout` names what makes the bytes of a block mean something else (model, block size)."""
    s = _digest(
        b"kv-pool-v1",
        b"salt",
        b"" if cache_salt is None else str(cache_salt).encode(),
        b"layout",
        layout,
    )
    if lookahead:
        s = _digest(s, b"prompt-lookahead", int(lookahead).to_bytes(8, "little"))
    return s


def chain(tokens, tokens_per_block=64, lookahead=0, start=None, parent=None, first=0):
    """Keys of the full blocks of `tokens`, from block `first` on.

    `start` is the seed of the chain. To extend a chain, pass the key of block `first - 1` as `parent`.
    """
    n = max(0, len(tokens) - lookahead) // tokens_per_block
    if n <= first:
        return []
    buf = np.asarray(
        tokens[first * tokens_per_block : n * tokens_per_block + lookahead], dtype="<i8"
    ).tobytes()
    step = 8 * tokens_per_block
    span = step + 8 * lookahead
    prev = parent if first else (start if start is not None else seed(lookahead=lookahead))
    out = []
    blake = hashlib.blake2b
    for i in range(n - first):
        h = blake(prev, digest_size=DIGEST_BYTES)
        h.update(buf[i * step : i * step + span])
        prev = h.digest()
        out.append(prev)
    return out
