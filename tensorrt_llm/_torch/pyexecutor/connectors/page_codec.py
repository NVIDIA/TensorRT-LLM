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
"""The KV cache manager's cold-page codec, for pages a connector stores outside it.

`KVCacheManagerV2` encodes a page when it leaves the GPU for a host, disk or
remote level, through the codec a `kv_cache_compression_config` method provides
(NVFP4 or TurboQuant for `quantization_for_cold_page`). A connector whose store
takes the place of those levels, such as `mooncake-store`, can hold its pages in
the same representation through :class:`KvCachePageCodec`. The codec is the
manager's own instance, so a compression method plugged into the manager applies
to the connector's store as well, with nothing connector-specific to add.

One encoded page holds every buffer of one layer group's page slot and is
:meth:`KvCachePageCodec.page_bytes` long. Encoding reads hot pages by their page
slot, the index a connector gets from the cache's page-index lists, and writes
them at ``base + slot * page_bytes`` of caller-owned GPU-accessible memory, such
as a registered pinned buffer. Decoding is the reverse.
"""

import threading
from typing import TYPE_CHECKING, Any, Dict, Iterable, Optional, Sequence

import numpy as np
import torch

from tensorrt_llm._utils import maybe_pin_memory

if TYPE_CHECKING:
    from ..kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

__all__ = ["KvCachePageCodec"]

#: `cold_page_index_location` answers, as the bindings spell PageIndexLocation.
_INDEX_IN_HOST_MEMORY = 0
_INDEX_IN_DEVICE_MEMORY = 1


def _manager_kv_layout(manager: Any) -> Optional[str]:
    """Effective physical row order (``"HND"`` or ``"NHD"``) of `manager`'s K/V cache, or None."""
    try:
        from ..kv_cache.kv_cache_manager_v2 import Role

        # The order the K buffers declared through their ``mapping=``: the
        # built-in ``by_head`` order, else the order the attention backend
        # declares for its pages.
        for (_layer_id, role), mapping in (
            getattr(manager, "_buffer_mappings", None) or {}
        ).items():
            if str(role) == str(Role.KEY):
                kind = getattr(mapping, "declared_kind", None)
                if kind == "nhd":
                    return "NHD"
                if kind == "indexed":
                    return "HND"
        arrangement_fn = getattr(manager, "paged_kv_arrangement", None)
        if callable(arrangement_fn):
            arrangement = arrangement_fn(str(Role.KEY))
            order = getattr(arrangement, "value", None) or arrangement
            if str(order).upper() in ("HND", "NHD"):
                return str(order).upper()
    except Exception:  # noqa: BLE001 - mock managers may omit full storage state
        pass
    layout_name = getattr(manager, "_main_kv_layout_name", None)
    if callable(layout_name):
        return str(layout_name()).upper()
    return None


class KvCachePageCodec:
    """Encodes and decodes one cache manager's pages with its cold-page codec.

    Calls are serialized here: a codec is not required to be reentrant, and a
    connector typically saves on a background thread while it loads on the
    executor's. Each call only enqueues work on the stream it is given.
    """

    def __init__(
        self,
        cache: Any,
        *,
        identity: str,
        layer_group_ids: Iterable[int],
        raw_bytes_per_page: Optional[Dict[int, int]] = None,
        kv_dtype: Optional[str] = None,
        num_slots: Optional[Dict[int, int]] = None,
        kv_layout: Optional[str] = None,
    ):
        """Bind to a cache manager's native handle.

        Args:
            cache: The native `KVCacheManager` (`KVCacheManagerV2.impl`), or any
                object with its `cold_page_bytes`, `cold_page_index_location`,
                `encode_cold_pages` and `decode_cold_pages` methods.
            identity: Names the encoded representation; see :attr:`identity`.
            layer_group_ids: The layer groups a caller will encode.
            raw_bytes_per_page: Unencoded page size per layer group, folded into
                :meth:`encoding` so a geometry change is never read as a match.
            kv_dtype: Name of the hot cache's element type, folded into
                :meth:`encoding`: pages of the same size can hold FP16 or BF16.
            num_slots: GPU page slots per layer group. A hot page index at or
                past it is refused, since the codec writes through it unchecked.
            kv_layout: Physical K/V row order (``"HND"`` or ``"NHD"``), folded
                into :meth:`encoding` so codecs that encode rows in physical
                order never share keys across incompatible row orders.
        """
        missing = [
            name
            for name in (
                "cold_page_bytes",
                "cold_page_index_location",
                "encode_cold_pages",
                "decode_cold_pages",
            )
            if not hasattr(cache, name)
        ]
        if missing:
            raise RuntimeError(
                "The KV cache manager's bindings lack "
                f"{', '.join(missing)}, so a connector cannot run its cold-page "
                "codec. The Python package and the compiled bindings come from "
                "different builds; rebuild or reinstall TensorRT-LLM."
            )
        self._cache = cache
        self._identity = str(identity)
        self._lock = threading.Lock()
        self._page_bytes: Dict[int, int] = {}
        self._index_on_device: Dict[int, bool] = {}
        self._raw_bytes = dict(raw_bytes_per_page or {})
        self._kv_dtype = kv_dtype
        self._kv_layout = str(kv_layout).upper() if kv_layout is not None else None
        self._num_slots = {int(key): int(value) for key, value in (num_slots or {}).items()}
        self._closed = False
        for layer_group_id in layer_group_ids:
            layer_group_id = int(layer_group_id)
            page_bytes = int(cache.cold_page_bytes(layer_group_id))
            if page_bytes <= 0:
                raise ValueError(
                    f"the cold-page codec reports no page size for layer group "
                    f"{layer_group_id}; it does not cover the layout it was asked to encode"
                )
            location = int(cache.cold_page_index_location(layer_group_id))
            if location not in (_INDEX_IN_HOST_MEMORY, _INDEX_IN_DEVICE_MEMORY):
                raise ValueError(
                    f"the cold-page codec reports page-index location {location} for "
                    f"layer group {layer_group_id}; expected host (0) or device (1)"
                )
            self._page_bytes[layer_group_id] = page_bytes
            self._index_on_device[layer_group_id] = location == _INDEX_IN_DEVICE_MEMORY

    @classmethod
    def from_manager(
        cls,
        manager: "KVCacheManagerV2",
        raw_bytes_per_page: Dict[int, int],
        num_slots: Optional[Dict[int, int]] = None,
    ) -> Optional["KvCachePageCodec"]:
        """The manager's codec, or None when it keeps the lossless default.

        Args:
            manager: The cache manager whose pages will be encoded.
            raw_bytes_per_page: Unencoded page size of each layer group to cover.
            num_slots: GPU page slots of each layer group, bounding the hot
                page indices a call may pass.
        """
        identity = getattr(manager, "cold_page_encoding_fingerprint", None)
        if identity is None:
            return None
        return cls(
            manager.impl,
            identity=identity,
            layer_group_ids=raw_bytes_per_page.keys(),
            raw_bytes_per_page=raw_bytes_per_page,
            kv_dtype=getattr(getattr(manager, "dtype", None), "name", None),
            num_slots=num_slots,
            kv_layout=_manager_kv_layout(manager),
        )

    @property
    def identity(self) -> str:
        """Names the encoded representation: the method and its settings.

        Two caches whose codecs would decode a page differently report
        different identities, so a store shared between them keys their pages
        apart.
        """
        return self._identity

    @property
    def layer_group_ids(self) -> Sequence[int]:
        """Layer groups this codec was bound to."""
        return tuple(self._page_bytes)

    def page_bytes(self, layer_group_id: int) -> int:
        """Bytes of one encoded page of `layer_group_id`."""
        return self._page_bytes[layer_group_id]

    def encoding(self, layer_group_id: int, *, kv_layout: Optional[str] = None) -> str:
        """What a stored page of `layer_group_id` holds, for a store key.

        The codec identity plus the hot cache's element type, unencoded page
        size, and physical K/V row order: cold pages of the same size can come
        from different hot dtypes or row orders (for example HND vs NHD), and
        decoding one into the other would restore rows into the wrong positions.
        """
        encoding = self._identity
        if self._kv_dtype is not None:
            encoding += f".{self._kv_dtype}"
        raw = self._raw_bytes.get(layer_group_id)
        if raw is not None:
            encoding += f".r{raw}"
        effective_layout = str(kv_layout).upper() if kv_layout is not None else self._kv_layout
        if effective_layout is not None:
            encoding += f".{effective_layout}"
        return encoding

    def close(self) -> None:
        """Refuse further calls, for a caller whose cache manager is shutting down.

        The manager frees its GPU pools at shutdown while keeping the codec, so
        a call after it would read or write freed memory. Work already enqueued
        is not affected; the caller drains its streams before the pools go.
        """
        with self._lock:
            self._closed = True

    def describe(self) -> str:
        """A one-line summary for startup logs."""
        sizes = ", ".join(
            f"lg{layer_group_id}: {self._raw_bytes.get(layer_group_id, '?')} -> {size} B"
            for layer_group_id, size in self._page_bytes.items()
        )
        return f"{self._identity} ({sizes})"

    def encode(
        self,
        layer_group_id: int,
        dst_base: int,
        dst_slots: Sequence[int],
        hot_pages: Sequence[int],
        stream: int,
    ) -> None:
        """Enqueue encoding of hot pages into slots at `dst_base`.

        Args:
            layer_group_id: The layer group the pages belong to.
            dst_base: GPU-accessible address of slot 0, `page_bytes` per slot.
            dst_slots: Destination slot of each page.
            hot_pages: GPU page slot of each page, as the cache's page-index
                lists name it.
            stream: Raw handle of a created CUDA stream (not the legacy
                default stream) the work is enqueued on. The pages must be
                complete on it, and the slots are written by the time it
                reaches the end of the enqueued work.
        """
        self._run(True, layer_group_id, dst_base, dst_slots, hot_pages, stream)

    def decode(
        self,
        layer_group_id: int,
        src_base: int,
        hot_pages: Sequence[int],
        src_slots: Sequence[int],
        stream: int,
    ) -> None:
        """Enqueue decoding of slots at `src_base` into hot pages.

        Args:
            layer_group_id: The layer group the pages belong to.
            src_base: GPU-accessible address of slot 0, `page_bytes` per slot.
            hot_pages: GPU page slot each decoded page is written to.
            src_slots: Source slot of each page.
            stream: Raw handle of a created CUDA stream the work is enqueued on.
        """
        self._run(False, layer_group_id, src_base, hot_pages, src_slots, stream)

    def _run(
        self,
        encode: bool,
        layer_group_id: int,
        base: int,
        dst: Sequence[int],
        src: Sequence[int],
        stream: int,
    ) -> None:
        if len(dst) != len(src):
            raise ValueError(f"{len(dst)} destination slots for {len(src)} source pages")
        if len(dst) == 0:
            return
        if not stream:
            # The default codec copies with cuMemcpyBatchAsync, which refuses the
            # legacy default stream, so a codec may reject it.
            raise ValueError("pass a created CUDA stream, not the legacy default stream (0)")
        # Validate indices before narrowing to int32 so an int64 value >= 2**31
        # cannot wrap silently past the range checks.
        dst_arr = np.asarray(dst)
        src_arr = np.asarray(src)
        if int(dst_arr.min()) < 0 or int(src_arr.min()) < 0:
            # The codec addresses memory with these unchecked, so a negative
            # index (BAD_PAGE_INDEX) would be a wild write, not an error.
            raise ValueError("page and slot indices must be non-negative")
        int32_max = np.iinfo(np.int32).max
        if int(dst_arr.max()) > int32_max or int(src_arr.max()) > int32_max:
            raise ValueError(f"page and slot indices must fit in int32 (<= {int32_max})")
        hot_limit = self._num_slots.get(layer_group_id)
        hot_arr = src_arr if encode else dst_arr
        if hot_limit is not None and int(hot_arr.max()) >= hot_limit:
            raise ValueError(
                f"hot page index {int(hot_arr.max())} is past the {hot_limit} GPU page slots "
                f"of layer group {layer_group_id}"
            )
        # (dst, src) int32 pairs: the PageIndexPair layout the codec reads.
        pairs = np.empty((len(dst), 2), dtype=np.int32)
        pairs[:, 0] = dst_arr
        pairs[:, 1] = src_arr
        index_on_device = self._index_on_device.get(layer_group_id)
        if index_on_device is None:
            raise ValueError(
                f"layer group {layer_group_id} is not one this codec was bound to "
                f"({sorted(self._index_on_device)})"
            )
        keepalive = None
        if index_on_device:
            # The codec reads a device array on the stream, after this returns,
            # so the copy and the array's lifetime are both tied to the stream.
            target = torch.cuda.ExternalStream(stream)
            with torch.cuda.stream(target):
                keepalive = maybe_pin_memory(torch.from_numpy(pairs)).cuda(non_blocking=True)
            keepalive.record_stream(target)
            pointer = keepalive.data_ptr()
        else:
            # A host array only has to outlive the call.
            pointer = pairs.ctypes.data
        call = self._cache.encode_cold_pages if encode else self._cache.decode_cold_pages
        with self._lock:
            if self._closed:
                raise RuntimeError(
                    "the cold-page codec was closed because its cache manager is shutting down"
                )
            ok = call(int(layer_group_id), int(base), int(pointer), len(dst), int(stream))
        del keepalive
        if not ok:
            raise RuntimeError(
                f"the cold-page codec failed while {'encoding' if encode else 'decoding'} "
                f"{len(dst)} pages of layer group {layer_group_id}"
            )
