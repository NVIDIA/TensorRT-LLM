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
"""The wire form of a lockstep payload (lockstep.py): the leader's messages for one point, packed for the engine's
broadcast, and unpacked on every member before the point applies them.

- **Slot lists as runs.** Slot lists are most of a payload's bytes: a landing verdict carries its plan, whose loads
  name every block it reads (``P.pack``: little-endian int64, eight bytes a block; a 140k-token resume names 4,471),
  and drops and marks name slots too. Pools hand out slots in runs, so a list goes as its runs when that is shorter:
  msgpack ext type ``RUNS`` whose data is the msgpack array [gap, length, gap, length, ...], a run's first slot less
  the end of the run before it (the first run's: less 0), and its length; msgpack writes each in 1 to 9 bytes. Every
  member turns it back into the same bytes while it unpacks the payload (``unpack``'s ext hook), before anything reads
  the message: what a point applies is, byte for byte, what the leader queued. Any byte string whose length is a
  multiple of eight round-trips exactly (int64 arithmetic is modulo 2^64), so the encoding needs to know nothing of
  what a value means; a value whose runs would not be shorter stays as it is.
- **One message at a time.** Each message is packed alone (``packed``) and the payload is the msgpack array of them
  (``join``): the same bytes as packing the list at once, and the leader can stop at a byte budget (``take``).

The directory never sees this form (the leader's messages to it, and every message it sends, keep theirs), and no
digest reads it (lockdigest.py digests what a point decided, from the decoded messages).
"""

from typing import List, Optional, Tuple

import msgpack
import numpy as np

__all__ = ["RUNS", "join", "packed", "runs", "take", "unpack", "unruns"]

#: the msgpack ext type of a slot list sent as its runs
RUNS = 1
#: the shortest value worth looking at: two slots
_MIN = 16
_I8 = np.dtype("<i8")


def runs(raw: bytes) -> Optional[bytes]:
    """The runs of ``raw`` read as little-endian int64 (see the module doc), packed; None when they would not be
    shorter than ``raw`` or ``raw`` is no such list."""
    if len(raw) < _MIN or len(raw) % 8:
        return None
    a = np.frombuffer(raw, _I8).astype(np.int64)
    first = np.concatenate(([0], np.flatnonzero(np.diff(a) != 1) + 1))
    starts = a[first]
    lens = np.diff(np.append(first, a.size))
    flat = np.empty(2 * first.size, np.int64)
    flat[0] = starts[0]
    flat[2::2] = starts[1:] - (starts[:-1] + lens[:-1])
    flat[1::2] = lens
    data = msgpack.packb(flat.tolist())
    return data if len(data) < len(raw) else None


def unruns(data: bytes) -> bytes:
    """The bytes ``runs`` encoded."""
    flat = np.asarray(msgpack.unpackb(data), np.int64)
    gaps, lens = flat[0::2], flat[1::2]
    starts = np.cumsum(gaps + np.concatenate(([0], lens[:-1])))  # (each run's first slot: modulo 2^64, as encoded)
    first = np.cumsum(lens) - lens  # (its index in the list)
    out = np.repeat(starts - first, lens) + np.arange(int(lens.sum()), dtype=np.int64)
    return out.astype(_I8, copy=False).tobytes()


def _encode(x):
    """``x`` with every slot list that is shorter as runs (a new container where one changed; the message itself,
    which the leader may still hold, is never changed)."""
    if isinstance(x, bytes):
        data = runs(x)
        return x if data is None else msgpack.ExtType(RUNS, data)
    if isinstance(x, dict):
        out = None
        for k, v in x.items():
            y = _encode(v)
            if y is not v:
                out = dict(x) if out is None else out
                out[k] = y
        return x if out is None else out
    if isinstance(x, (list, tuple)):
        ys = [_encode(v) for v in x]
        return x if all(y is v for y, v in zip(ys, x)) else ys
    return x


def packed(msg) -> bytes:
    """One message of a payload, packed in its wire form."""
    return msgpack.packb(_encode(msg), use_bin_type=True)


def take(msgs: list, budget: int) -> Tuple[List[bytes], int]:
    """(the packed messages, how many): the longest prefix of ``msgs`` whose packed bytes fit ``budget``, the first
    one always (0: every message)."""
    items, size = [], 0
    for i, m in enumerate(msgs):
        b = packed(m)
        if budget > 0 and items and size + len(b) > budget:
            return items, i
        items.append(b)
        size += len(b)
    return items, len(msgs)


def join(items: List[bytes]) -> bytes:
    """The payload: the msgpack array of packed messages."""
    pk = msgpack.Packer(use_bin_type=True)
    return pk.pack_array_header(len(items)) + b"".join(items)


def _ext(code: int, data: bytes):
    return unruns(data) if code == RUNS else msgpack.ExtType(code, data)


def unpack(payload: Optional[bytes]) -> list:
    """A payload's messages, every slot list as the leader queued it."""
    if not payload:
        return []
    return msgpack.unpackb(payload, raw=False, strict_map_key=False, ext_hook=_ext)
