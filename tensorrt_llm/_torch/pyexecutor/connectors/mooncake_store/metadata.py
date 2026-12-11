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
"""The per-iteration work list the scheduler hands the workers.

Instances are broadcast from rank 0 to every worker, so these carry only plain
data: a page's identity (its block hash), its layer group, its block ordinal
in the request, and the page slot index rank 0 allocated for it. Deliberately
no store keys: each worker prefixes its own rank namespace, so one broadcast
serves all shards.

The slot index is rank 0's. Tensor-parallel ranks make the same allocation
decisions, but not always on the same slots: KV cache manager V2 hands out a
recycled slot whose last GPU use has finished before a never-used one, and
whether that use has finished depends on each rank's GPU progress. So every
worker maps the ordinal back to its own slot before it touches a page (see
`MooncakeStoreConnectorWorker._localize`); the broadcast index is only a
fallback for a transfer built without an ordinal.
"""

import os
from array import array
from dataclasses import dataclass, field
from operator import attrgetter
from typing import List

__all__ = [
    "MooncakeStoreMetadata",
    "PageTransfer",
    "PrefixLoadTransfers",
    "RequestTransfers",
    "WindowRetire",
]


@dataclass
class PageTransfer:
    """One page of one layer group, to move in either direction."""

    #: Content identity from `BlockHashChain`; names the key, not the location.
    block_hash: bytes
    layer_group_id: int
    #: Page slot index within `layer_group_id` on the rank that built the
    #: metadata (rank 0), as reported by `RequestData.new_block_ids_by_layer_group`.
    #: A worker replaces it with its own rank's slot for `block_ordinal`.
    page_index: int
    #: The block's ordinal in its request (its position in the request's page
    #: list for the group). -1 when unknown, in which case `page_index` is used as is.
    block_ordinal: int = -1


@dataclass
class RequestTransfers:
    """Pages belonging to one request, kept together for save bookkeeping.

    The worker owes `get_finished` an answer per request, so a save's owner has
    to survive the trip from scheduler to worker.
    """

    request_id: int
    pages: List[PageTransfer] = field(default_factory=list)


@dataclass
class PrefixLoadTransfers:
    """The pages of one confirmed prefix reservation.

    Reported back through `get_finished_prefix_loads` once they are on the
    device. An asynchronous one is moved off the executor thread while its
    request waits outside the batch.
    """

    reservation_id: int
    is_async: bool
    transfers: RequestTransfers


@dataclass
class WindowRetire:
    """A prompt end whose window was just handed to the save thread, and the prompt end it resumed from.

    The worker records the link (end -> resume) in the pool and removes the window that is `keep` links back
    (`TRTLLM_MOONCAKE_STORE_WINDOW_KEEP`).
    """

    request_id: int
    #: Block ordinal of the new prompt end, and the chain hash of its last block (names the link).
    end_block: int
    end_hash: bytes
    #: Block ordinal the request resumed from (a stored prompt end), and the chain hashes of blocks [0, resume_block).
    resume_block: int
    hashes: List[bytes] = field(default_factory=list)


@dataclass
class MooncakeStoreMetadata:
    """Loads to perform before the next forward pass, saves to start after it."""

    loads: List[RequestTransfers] = field(default_factory=list)
    saves: List[RequestTransfers] = field(default_factory=list)
    prefix_loads: List[PrefixLoadTransfers] = field(default_factory=list)
    #: Prompt ends saved this pass whose older windows may be retired (TRTLLM_MOONCAKE_STORE_WINDOW_KEEP; empty
    #: when it is off).
    retires: List[WindowRetire] = field(default_factory=list)

    def __bool__(self) -> bool:
        """Whether there is any work at all this iteration."""
        return bool(self.loads or self.saves or self.prefix_loads or self.retires)

    def saving_request_ids(self) -> List[int]:
        """The requests this metadata hands pages to save (TRTLLM_KV_CONNECTOR_LOCAL_SAVE_FLAG): exactly those whose
        scheduler state the build marked ``emitted_saves``."""
        return [entry.request_id for entry in self.saves if entry.pages]

    # ---- columnar wire format (TRTLLM_KV_CONNECTOR_META_WIRE; the connector manager calls these) ----

    def to_wire(self) -> tuple:
        """This metadata as a few flat arrays and byte blobs, to broadcast instead of the objects (exact).

        `from_wire` rebuilds an equal `MooncakeStoreMetadata`: the same lists in the same order, every field the same
        value and type, pages that shared a block hash sharing one bytes object. Pickling it costs a handful of array
        copies instead of one object per page.
        """
        prefix = [(load.reservation_id, load.is_async) for load in self.prefix_loads]
        return (
            _WIRE_VERSION,
            _encode_transfers(self.loads),
            _encode_transfers(self.saves),
            prefix,
            _encode_transfers([load.transfers for load in self.prefix_loads]),
            self.retires,
        )

    @classmethod
    def from_wire(cls, wire: tuple) -> "MooncakeStoreMetadata":
        version, loads, saves, prefix, prefix_transfers, retires = wire
        if version != _WIRE_VERSION:
            raise ValueError(f"metadata wire version {version}, expected {_WIRE_VERSION}")
        transfers = _decode_transfers(prefix_transfers)
        if len(transfers) != len(prefix):
            raise ValueError("metadata wire: prefix loads and their transfers differ in count")
        return cls(
            loads=_decode_transfers(loads),
            saves=_decode_transfers(saves),
            prefix_loads=[
                PrefixLoadTransfers(reservation_id, is_async, transfer)
                for (reservation_id, is_async), transfer in zip(prefix, transfers)
            ],
            retires=retires,
        )


_WIRE_VERSION = 1
#: ``1`` (off by default), exact: a metadata decoded from the columnar wire (TRTLLM_KV_CONNECTOR_META_WIRE) keeps each
#: entry's page columns -- block ordinals, layer groups and rank-0 slots, int64 views of the wire arrays -- as
#: ``entry._wire_cols`` (with ``entry._wire_pages``, the page list they describe), which the worker's localize reads
#: instead of re-reading those three fields from every page object (MooncakeStoreConnectorWorker._localize_fast). The
#: values are the ones the page objects were built from.
LOCALIZE_COLUMNS_ENV = "TRTLLM_MOONCAKE_STORE_LOCALIZE_COLUMNS"
_LOCALIZE_COLUMNS = os.environ.get(LOCALIZE_COLUMNS_ENV, "0") == "1"
_BLOCK_HASH = attrgetter("block_hash")
_LAYER_GROUP = attrgetter("layer_group_id")
_PAGE_INDEX = attrgetter("page_index")
_BLOCK_ORDINAL = attrgetter("block_ordinal")


def _encode_transfers(transfers: List[RequestTransfers]) -> tuple:
    """Columns of a `RequestTransfers` list: request ids, page counts, the distinct block hashes (one blob, one
    length) and per page its hash's index, layer group, page index and block ordinal. Falls back to the objects
    themselves when the hashes differ in length or a field is not a plain int (the wire then carries them as is)."""
    pages = [page for entry in transfers for page in entry.pages]
    distinct = {}
    hash_index = [
        distinct.setdefault(block_hash, len(distinct)) for block_hash in map(_BLOCK_HASH, pages)
    ]
    lengths = {len(block_hash) for block_hash in distinct}
    plain = (
        len(lengths) <= 1
        and 0 not in lengths
        and all(type(block_hash) is bytes for block_hash in distinct)
        and all(type(entry.request_id) is int for entry in transfers)
        and all(
            type(value) is int
            for getter in (_LAYER_GROUP, _PAGE_INDEX, _BLOCK_ORDINAL)
            for value in map(getter, pages)
        )
    )
    if not plain:
        return ("objects", transfers)
    try:
        return (
            "columns",
            array("q", [entry.request_id for entry in transfers]),
            array("q", [len(entry.pages) for entry in transfers]),
            lengths.pop() if lengths else 0,
            b"".join(distinct),
            array("q", hash_index),
            array("q", map(_LAYER_GROUP, pages)),
            array("q", map(_PAGE_INDEX, pages)),
            array("q", map(_BLOCK_ORDINAL, pages)),
        )
    except OverflowError:  # a value past int64
        return ("objects", transfers)


def _decode_transfers(wire: tuple) -> List[RequestTransfers]:
    if wire[0] == "objects":
        return wire[1]
    _, request_ids, counts, hash_length, blob, hash_index, groups, slots, ordinals = wire
    distinct = (
        [blob[start : start + hash_length] for start in range(0, len(blob), hash_length)]
        if hash_length
        else []
    )
    pages = list(map(PageTransfer, map(distinct.__getitem__, hash_index), groups, slots, ordinals))
    columns = None
    if _LOCALIZE_COLUMNS:
        import numpy as np

        columns = tuple(
            np.frombuffer(column, dtype=np.int64) for column in (ordinals, groups, slots)
        )
    out: List[RequestTransfers] = []
    start = 0
    for request_id, count in zip(request_ids, counts):
        entry = RequestTransfers(request_id, pages[start : start + count])
        if columns is not None:
            entry._wire_cols = tuple(column[start : start + count] for column in columns)
            entry._wire_pages = entry.pages
        out.append(entry)
        start += count
    if start != len(pages):
        raise ValueError("metadata wire: page counts do not add up")
    return out
