# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Common multimodal data contracts and layout operations.

`MultimodalItemMetadata` describes request items. `MultimodalParams`
references processed payloads and the `MultimodalRuntimeData` view for the
current forward. `MultimodalInput` carries the executor boundary representation.
`MultimodalItemPartition` describes item axes and packed ranges within payloads.
Processor registration and encoder execution live outside this module.
"""

import sys
import typing as _typing
from collections.abc import Mapping as _Mapping
from dataclasses import dataclass, field
from enum import Enum, auto
from functools import partial
from itertools import accumulate
from operator import itemgetter
from typing import (Any, Container, Dict, Hashable, List, NamedTuple, Optional,
                    Sequence, Tuple, Union, cast)

import numpy as np
import torch
from blake3 import blake3
from transformers import BatchFeature as _BatchFeature

from tensorrt_llm._utils import maybe_pin_memory
from tensorrt_llm.inputs.multimodal_data import (MEDIA_MODALITIES,
                                                 BaseModalityData, VideoData,
                                                 _hash_serialized_item,
                                                 has_multimodal_input)
from tensorrt_llm.logger import logger

# Default hasher
default_hasher = blake3
# Attached embeddings are MiB-sized, so each one is hashed on its own pool of a
# few threads. A fixed thread count builds the pool per hasher; BLAKE3's AUTO
# mode would share one global pool, which hangs a child forked after it started.
# The digest does not depend on the thread count.
_ATTACHED_EMBEDDING_HASH_THREADS = 4
attached_embedding_hasher = partial(
    blake3, max_threads=_ATTACHED_EMBEDDING_HASH_THREADS)
_INT32_MAX = 2**31 - 1
MULTIMODAL_ENCODER_ITEM_METADATA_KEY = "multimodal_encoder_item_metadata"

# Versioned tag prefixed to every content hash so the canonical, self-describing
# serialization scheme can evolve without silently reusing stale cache keys.
_HASH_SCHEME_TAG = b"trtllm.mm.hash.v1"


class MultimodalItemPartition(NamedTuple):
    """How one processed field maps to multimodal items.

    Batched fields have one item per index along the item axis. Packed fields
    concatenate items along that axis, with host-side lengths for each span.
    Shared fields pass through unsliced and must match across payloads to batch.
    """

    item_axis: int | None = 0
    item_lengths: tuple[int, ...] | None = None

    @classmethod
    def batched(cls, axis: int = 0) -> "MultimodalItemPartition":
        return cls(axis)

    @classmethod
    def packed(cls,
               item_lengths: Sequence[int],
               axis: int = 0) -> "MultimodalItemPartition":
        return cls(axis, tuple(item_lengths))

    @classmethod
    def shared(cls) -> "MultimodalItemPartition":
        return cls(None)

    @property
    def is_shared(self) -> bool:
        return self.item_axis is None

    @property
    def is_packed(self) -> bool:
        return self.item_lengths is not None

    def select(self, value: Any, item_indices: Sequence[int]) -> Any:
        """Select items in the requested order, preserving tensor dtype/device.

        ``item_indices`` contains modality-local payload indices, for example
        ``[2, 0]`` selects the third item followed by the first. For a packed
        field, each index selects its whole span from ``item_lengths``.
        Contiguous tensor selections return views that callers must treat as
        read-only. Other selections copy only the selected items; shared values
        retain identity.
        """
        axis, lengths = self
        if self.is_shared or value is None:
            return value
        if isinstance(value, torch.Tensor):
            offsets = None
            if self.is_packed:
                offsets = list(accumulate(lengths, initial=0))
                if offsets[-1] != value.shape[axis]:
                    raise ValueError(
                        "Packed field size does not match its item lengths")
                item_range = range(len(lengths))
            else:
                item_range = range(value.shape[axis])
            # Python range indexing normalizes negatives and rejects out-of-range
            # items before any view can silently truncate the requested rows.
            indices = [item_range[i] for i in item_indices]
            if not indices:
                return value.narrow(axis, 0, 0)
            if indices == list(range(indices[0], indices[0] + len(indices))):
                start, end = indices[0], indices[-1] + 1
                # Packed items map to row spans; batched items already use row indices.
                if offsets is not None:
                    start, end = offsets[start], offsets[end]
                if axis == 0:
                    return value[start:end]
                return value.narrow(axis, start, end - start)
            if offsets is not None:
                # Reordered packed items need concatenation; each may occupy several rows.
                if axis == 0:
                    pieces = [value[offsets[i]:offsets[i + 1]] for i in indices]
                else:
                    pieces = [
                        value.narrow(axis, offsets[i], lengths[i])
                        for i in indices
                    ]
                return torch.cat(pieces, dim=axis)
            if value.is_cuda:
                # Python-list indexing copies an index tensor to CUDA and
                # synchronizes the host. These host-known spans need no indices.
                return torch.cat([value.narrow(axis, i, 1) for i in indices],
                                 dim=axis)
            # With no packed lengths, tensor indexing selects one row per item.
            if axis == 0:
                return value[indices]
            index: list[slice | list[int]] = [slice(None)] * value.ndim
            index[axis] = indices
            return value[tuple(index)]

        if isinstance(value, (list, tuple)) and axis == 0:
            if not self.is_packed:
                return type(value)(value[i] for i in item_indices)
            offsets = list(accumulate(lengths, initial=0))
            if offsets[-1] != len(value):
                raise ValueError(
                    "Packed field size does not match its item lengths")
            item_range = range(len(lengths))
            indices = [item_range[i] for i in item_indices]
            return type(value)(element for i in indices
                               for element in value[offsets[i]:offsets[i + 1]])
        raise TypeError(
            "Item fields must be tensors or lists/tuples on item axis zero")


def select_multimodal_fields(
    modality_data: dict[str, Any],
    item_partitions: dict[str, MultimodalItemPartition],
    item_indices: Sequence[int],
) -> dict[str, Any]:
    """Select declared fields; unlisted and shared fields pass through.

    Optional fields absent from the payload are ignored. A model declares
    every per-item field explicitly, so matching a tensor dimension to the
    item count never changes a shared field's meaning.
    """
    selected = dict(modality_data)
    for name, partition in item_partitions.items():
        if name in modality_data:
            selected[name] = partition.select(modality_data[name], item_indices)
    return selected


@dataclass(frozen=True, slots=True, init=False)
class MultimodalItemMetadata:
    """Prompt-ordered items and their partitions in processed model inputs.

    Encoder costs and output rows are optional: their presence does not enable
    item scheduling. Models keep their existing scheduling capabilities.

    Request state shares this record, so refs and lengths cannot be reassigned.
    Input partitions are completed by producers before admission. This is a
    runtime data record, not a user-facing configuration model.
    """

    item_refs: Sequence[tuple[str, int]]
    encoder_token_lengths: Sequence[int] | None = None
    output_embedding_lengths: Sequence[int] | None = None
    input_partitions: dict[str, dict[str, MultimodalItemPartition]] = field(
        default_factory=dict)

    def __init__(
        self,
        item_refs: Sequence[tuple[str, int]],
        encoder_token_lengths: Sequence[int] | None = None,
        output_embedding_lengths: Sequence[int] | None = None,
        input_partitions: dict[str, dict[str, MultimodalItemPartition]]
        | None = None,
    ) -> None:
        """Normalize lists while initializing each frozen field once."""
        # Frozen dataclasses require object.__setattr__ during construction.
        object.__setattr__(self, "item_refs", tuple(item_refs))
        object.__setattr__(
            self, "encoder_token_lengths", None
            if encoder_token_lengths is None else tuple(encoder_token_lengths))
        object.__setattr__(
            self, "output_embedding_lengths", None if output_embedding_lengths
            is None else tuple(output_embedding_lengths))
        object.__setattr__(self, "input_partitions",
                           {} if input_partitions is None else input_partitions)

    def validate(self) -> None:
        """Validate producer data once before dispatch or executor admission."""
        if not isinstance(self.item_refs, tuple):
            raise TypeError("Multimodal item references must be a sequence")
        indices_by_modality: dict[str, list[int]] = {}
        for ref in self.item_refs:
            if (not isinstance(ref, tuple) or len(ref) != 2
                    or not isinstance(ref[0], str)
                    or not isinstance(ref[1], int)):
                raise TypeError(
                    "Multimodal item references must be (str, int) pairs")
            indices_by_modality.setdefault(ref[0], []).append(ref[1])
        for indices in indices_by_modality.values():
            if sorted(indices) != list(range(len(indices))):
                raise ValueError(
                    "Multimodal item references must cover each local item once"
                )
        for name in ("encoder_token_lengths", "output_embedding_lengths"):
            lengths = getattr(self, name)
            if lengths is None:
                continue
            if not isinstance(lengths, tuple) or not all(
                    isinstance(length, int) for length in lengths):
                raise TypeError(f"{name} must be a sequence of integers")
            if len(lengths) != len(self.item_refs):
                raise ValueError(
                    "Multimodal item references and lengths must align")
            minimum = 1 if name == "encoder_token_lengths" else 0
            if any(length < minimum for length in lengths):
                raise ValueError(f"{name} values must be at least {minimum}")
        if not isinstance(self.input_partitions, _Mapping):
            raise TypeError("Input partitions must map modalities to fields")
        for modality, partitions in self.input_partitions.items():
            if modality not in indices_by_modality:
                raise ValueError(
                    "Input partitions must refer to a present modality")
            if not isinstance(partitions, _Mapping):
                raise TypeError("Field partitions must be a mapping")
            for partition in partitions.values():
                if not isinstance(partition, MultimodalItemPartition):
                    raise TypeError(
                        "Input partitions must be MultimodalItemPartition records"
                    )
                if partition.is_packed:
                    if (partition.is_shared or len(partition.item_lengths)
                            != len(indices_by_modality[modality])
                            or any(not isinstance(n, int) or n < 0
                                   for n in partition.item_lengths)):
                        raise ValueError(
                            "Packed input lengths must align with modality items"
                        )

    def select(self, item_indices: Sequence[int]) -> "MultimodalItemMetadata":
        """Select prompt-order positions in ``item_refs`` and rebase the view.

        These indices span all modalities; payload partitions instead take
        modality-local indices.
        """
        if len(item_indices) == 0:
            return MultimodalItemMetadata(
                (), None if self.encoder_token_lengths is None else (),
                None if self.output_embedding_lengths is None else ())
        if len(item_indices) == 1:
            index = item_indices[0]
            modality, local_index = self.item_refs[index]
            partitions = self.input_partitions.get(modality)
            return MultimodalItemMetadata(
                ((modality, 0), ),
                None if self.encoder_token_lengths is None else
                (self.encoder_token_lengths[index], ),
                None if self.output_embedding_lengths is None else
                (self.output_embedding_lengths[index], ),
                {} if partitions is None else {
                    modality: {
                        name:
                        partition if not partition.is_packed else
                        MultimodalItemPartition.packed(
                            (partition.item_lengths[local_index], ),
                            partition.item_axis)
                        for name, partition in partitions.items()
                    }
                },
            )
        local_indices: dict[str, list[int]] = {}
        refs = []
        for index in item_indices:
            modality, local_index = self.item_refs[index]
            selected = local_indices.setdefault(modality, [])
            refs.append((modality, len(selected)))
            selected.append(local_index)
        partitions = {}
        for modality, indices in local_indices.items():
            if modality in self.input_partitions:
                partitions[modality] = {
                    name: (partition if not partition.is_packed else
                           MultimodalItemPartition.packed(
                               tuple(partition.item_lengths[i]
                                     for i in indices), partition.item_axis))
                    for name, partition in
                    self.input_partitions[modality].items()
                }
        select = itemgetter(*item_indices)
        return MultimodalItemMetadata(
            refs,
            (select(self.encoder_token_lengths)
             if self.encoder_token_lengths is not None else None),
            (select(self.output_embedding_lengths)
             if self.output_embedding_lengths is not None else None),
            partitions,
        )


def get_multimodal_item_metadata(
    multimodal_data: dict[str, Any] | None, ) -> MultimodalItemMetadata | None:
    """Read item metadata; producer/admission boundaries validate its values."""
    if multimodal_data is None:
        return None
    if not isinstance(multimodal_data, dict):
        raise TypeError("multimodal_data must be a dict")
    metadata = multimodal_data.get(MULTIMODAL_ENCODER_ITEM_METADATA_KEY)
    if metadata is not None and not isinstance(metadata,
                                               MultimodalItemMetadata):
        raise TypeError(
            f"{MULTIMODAL_ENCODER_ITEM_METADATA_KEY} must be a MultimodalItemMetadata"
        )
    return metadata


def validate_multimodal_output_lengths(multimodal_data: dict) -> None:
    """Require one exact output length per item before splitting encoder embeddings."""
    metadata = get_multimodal_item_metadata(multimodal_data)
    if metadata is None or not metadata.output_embedding_lengths:
        raise ValueError("The input processor did not return an item record "
                         "with per-item output lengths")
    metadata.validate()


def split_multimodal_embedding_items(
        items: Any) -> Tuple[List[torch.Tensor], List[Dict[str, Any]]]:
    """Split one modality's external embedding items into tensors and metadata.

    An item is an embedding tensor, or a dict that holds the tensor under
    ``"mm_embeddings"`` and per-item metadata by field name, for example
    ``{"mm_embeddings": tensor, "image_grid_thw": [1, 34, 46]}``. A bare
    tensor has no metadata. A single item may be passed without a list.
    """
    if isinstance(items, (torch.Tensor, dict)):
        items = [items]
    tensors, metadata = [], []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            item = {"mm_embeddings": item}
        elif "mm_embeddings" not in item:
            raise ValueError(f"Embedding item {index} must hold its tensor "
                             "under 'mm_embeddings'")
        item = dict(item)
        tensors.append(item.pop("mm_embeddings"))
        metadata.append(item)
    return tensors, metadata


class MultimodalEncoderProgress(Enum):
    """Python-only progress derived from request-local MM item outputs.

    It summarizes the ready flags of all items. Scheduling is gated by the
    items the remaining prefill uses instead (`get_mm_pending_items`), because
    items behind confirmed prefill progress or a reusable KV prefix are
    released or never encoded.
    """

    PENDING = auto()
    """No MM item of the request has an encoder output yet."""

    PARTIAL = auto()
    """Some but not all items are encoded; the request must continue on the
    item-scheduling path until every item has an output."""

    READY = auto()
    """No further encoder work is needed: every item is encoded, a
    precomputed embedding was supplied, or the request has no MM payload."""


class _Unset:
    """Sentinel for a memo that has not been computed yet.

    Distinct from `None`, which is a real result: the request cannot build
    stable cache keys and its items always encode.
    """


_UNSET = _Unset()


@dataclass
class MultimodalEncoderRequestState:
    """Tracks the encoder-cache key for each MM item in a request.

    The state is created when an item-scheduled request enters the executor.
    Other requests leave `py_mm_encoder_state` as `None`.

    Encoder outputs live only in the model-owned `TensorLRUCache`. This object
    stores one cache key and one ready flag per item, in prompt order. On the
    item-scheduled executor, each non-empty slot holds one reference. Two
    identical items may point to the same cache entry, but each item still
    holds and releases its own reference. The request does not store another
    output tensor or combined output buffer.

    Cleanup clears the slots before releasing their references, so repeated
    request cleanup is safe.
    """

    item_metadata: MultimodalItemMetadata
    """The admitted request record, shared with Params rather than copied."""

    item_ready: List[bool]
    """Whether each item's bound cache entry is ready, in prompt order."""

    item_cache_keys: List[Optional[Hashable]] = field(default_factory=list)
    """Cache keys held by this request, in prompt order.

    A non-empty slot holds one reference. `item_ready` tells whether the entry
    already contains its encoder output.
    """

    stable_item_cache_keys: "list[Hashable] | _Unset | None" = _UNSET
    """Cached per-item reuse keys.

    `_UNSET` means the keys have not been computed. `None` means stable keys
    cannot be built, so this request uses request-local cache keys instead.
    """

    @property
    def embedding_lengths(self) -> Sequence[int]:
        return cast(Sequence[int], self.item_metadata.output_embedding_lengths)

    @property
    def encoder_token_lengths(self) -> Sequence[int]:
        return cast(Sequence[int], self.item_metadata.encoder_token_lengths)

    def __post_init__(self) -> None:
        if not self.item_cache_keys:
            self.item_cache_keys = [None] * len(self.item_ready)
        if not (len(self.item_metadata.item_refs) == len(self.item_ready) ==
                len(self.item_cache_keys)):
            raise ValueError(
                "MM encoder state must have exactly one cache key per item slot"
            )

    @property
    def num_items(self) -> int:
        return len(self.item_ready)

    @property
    def progress(self) -> MultimodalEncoderProgress:
        if all(self.item_ready):
            return MultimodalEncoderProgress.READY
        if any(self.item_ready):
            return MultimodalEncoderProgress.PARTIAL
        return MultimodalEncoderProgress.PENDING

    def pending_item_indices(self) -> List[int]:
        """Indices of items that still need an encoder output, prompt order."""
        return [
            item_idx for item_idx, ready in enumerate(self.item_ready)
            if not ready
        ]

    def set_item_cache_key(self, item_idx: int, cache_key: Hashable, *,
                           ready: bool) -> None:
        """Assign a cache key to one item."""
        if self.item_cache_keys[item_idx] is not None:
            raise RuntimeError(f"MM item {item_idx} already has a cache key")
        self.item_cache_keys[item_idx] = cache_key
        self.item_ready[item_idx] = ready

    def clear_item_cache_key(self, item_idx: int) -> Hashable:
        """Clear and return one item's cache key."""
        cache_key = self.item_cache_keys[item_idx]
        if cache_key is None:
            raise RuntimeError(f"MM item {item_idx} has no cache key")
        self.item_cache_keys[item_idx] = None
        self.item_ready[item_idx] = False
        return cache_key

    def mark_cache_key_ready(self, cache_key: Hashable) -> None:
        """Mark every item using `cache_key` as ready."""
        self.mark_cache_keys_ready((cache_key, ))

    def mark_cache_keys_ready(self, cache_keys: Container[Hashable]) -> None:
        """Mark every item using one of `cache_keys` as ready."""
        for item_idx, bound_cache_key in enumerate(self.item_cache_keys):
            if bound_cache_key is not None and bound_cache_key in cache_keys:
                self.item_ready[item_idx] = True

    def pop_all_cache_keys(self) -> List[Hashable]:
        """Return and clear all cache keys, keeping prompt order and duplicates."""
        cache_keys = [
            cache_key for cache_key in self.item_cache_keys
            if cache_key is not None
        ]
        self.item_cache_keys = [None] * len(self.item_cache_keys)
        self.item_ready = [False] * len(self.item_ready)
        return cache_keys


def _validate_int_list(values: Any, field_name: str) -> None:
    """Boundary metadata must be owned Python list[int]. No tensor/tuple."""
    if not isinstance(values, list):
        raise TypeError(f"{field_name} must be a list")
    if not all(isinstance(value, int) for value in values):
        raise TypeError(f"{field_name} must contain only integers")


def _validate_multimodal_positions_and_lengths(
    multimodal_positions: List[int],
    multimodal_lengths: List[int],
    expected_num_items: int,
    expected_num_items_name: str,
) -> None:
    """Validate one prompt span per MM item.

    expected_num_items is owner count: hashes for MultimodalInput,
    embedding lengths for E/P handoff. Positions are prompt offsets. Lengths
    are prompt token counts.
    """
    _validate_int_list(multimodal_positions, "multimodal_positions")
    _validate_int_list(multimodal_lengths, "multimodal_lengths")

    if len(multimodal_positions) != len(multimodal_lengths):
        raise ValueError(f"Position and length arrays must match in size: "
                         f"positions={len(multimodal_positions)}, "
                         f"lengths={len(multimodal_lengths)}")
    if len(multimodal_positions) != expected_num_items:
        raise ValueError(
            f"{expected_num_items_name}, multimodal_positions, and "
            "multimodal_lengths must all have the same length")

    if any(position < 0 for position in multimodal_positions):
        raise ValueError("multimodal_positions must be non-negative")
    if any(length <= 0 for length in multimodal_lengths):
        raise ValueError("multimodal_lengths must be positive")


def _validate_multimodal_runs(
    num_items: int,
    multimodal_lengths: List[int],
    multimodal_item_run_cu_offsets: Optional[List[int]],
    multimodal_run_positions: Optional[List[int]],
    multimodal_run_lengths: Optional[List[int]],
    item_count_name: str,
) -> None:
    """Validate exact runs when they are present.

    Either no run fields, or all three. Offsets length is num_items + 1.
    Runs for each item must sum to multimodal_lengths[i]. Values must fit
    int32 for executor/KV-cache code.
    """
    run_fields = (
        multimodal_item_run_cu_offsets,
        multimodal_run_positions,
        multimodal_run_lengths,
    )
    if all(field is None for field in run_fields):
        return
    if any(field is None for field in run_fields):
        raise ValueError(
            "multimodal_item_run_cu_offsets, multimodal_run_positions, "
            "and multimodal_run_lengths must be provided together")

    assert multimodal_item_run_cu_offsets is not None
    assert multimodal_run_positions is not None
    assert multimodal_run_lengths is not None

    for field_name, values in (
        ("multimodal_item_run_cu_offsets", multimodal_item_run_cu_offsets),
        ("multimodal_run_positions", multimodal_run_positions),
        ("multimodal_run_lengths", multimodal_run_lengths),
    ):
        _validate_int_list(values, field_name)
        if any(value > _INT32_MAX for value in values):
            raise ValueError(f"{field_name} values must fit in int32")

    if len(multimodal_item_run_cu_offsets) != num_items + 1:
        raise ValueError("multimodal_item_run_cu_offsets length must be "
                         f"len({item_count_name}) + 1")
    if multimodal_item_run_cu_offsets[0] != 0:
        raise ValueError("multimodal_item_run_cu_offsets must start at 0")
    if len(multimodal_run_positions) != len(multimodal_run_lengths):
        raise ValueError(
            "multimodal_run_positions and multimodal_run_lengths must "
            "have the same length")
    if multimodal_item_run_cu_offsets[-1] != len(multimodal_run_positions):
        raise ValueError(
            "multimodal_item_run_cu_offsets[-1] must equal the number of "
            "flat multimodal runs")
    if not all(multimodal_item_run_cu_offsets[i] <=
               multimodal_item_run_cu_offsets[i + 1]
               for i in range(len(multimodal_item_run_cu_offsets) - 1)):
        raise ValueError(
            "multimodal_item_run_cu_offsets must be non-decreasing")
    if any(pos < 0 for pos in multimodal_run_positions):
        raise ValueError("multimodal_run_positions must be non-negative")
    if any(length <= 0 for length in multimodal_run_lengths):
        raise ValueError("multimodal_run_lengths must be positive")
    for run_idx, (position, length) in enumerate(
            zip(multimodal_run_positions, multimodal_run_lengths)):
        if position + length > _INT32_MAX:
            raise ValueError(
                f"multimodal run {run_idx} end position exceeds int32 "
                f"range: position={position}, length={length}, "
                f"max={_INT32_MAX}")

    for item_idx, expected_length in enumerate(multimodal_lengths):
        run_begin = multimodal_item_run_cu_offsets[item_idx]
        run_end = multimodal_item_run_cu_offsets[item_idx + 1]
        actual_length = sum(multimodal_run_lengths[run_begin:run_end])
        if actual_length != expected_length:
            raise ValueError(
                f"multimodal run lengths for item {item_idx} sum to "
                f"{actual_length}, expected {expected_length}")
        item_positions = multimodal_run_positions[run_begin:run_end]
        item_lengths = multimodal_run_lengths[run_begin:run_end]
        for prev_pos, prev_len, pos in zip(item_positions, item_lengths,
                                           item_positions[1:]):
            if pos < prev_pos + prev_len:
                raise ValueError(
                    "multimodal runs must be ordered and non-overlapping "
                    "within each item")


def strip_mm_data_for_generation(mm_data: Dict[str, Any]) -> None:
    """Clear `mm_data` in place, retaining only `mrope_config.mrope_position_deltas`.

    Shared primitive behind `MultimodalParams.strip_for_generation` (which applies
    it to a detached copy, preserving its caller's dict) and the post-prefill
    release path in `py_executor` (which applies it directly to the shared
    `request.py_multimodal_data` to actually free pinned encoder outputs).
    """
    if not mm_data:
        return
    mrope_config = mm_data.get('mrope_config')
    mrope_deltas = None
    if isinstance(mrope_config, dict):
        mrope_deltas = mrope_config.get('mrope_position_deltas')
    mm_data.clear()
    if mrope_deltas is not None:
        mm_data['mrope_config'] = {'mrope_position_deltas': mrope_deltas}


def strip_mm_encoder_inputs(mm_data: Dict[str, Any]) -> None:
    """Drop raw encoder payloads while preserving cached MM embeddings.

    Item-level encoder scheduling keeps the original request payload on CPU
    and transfers only selected items to GPU. Once every item is encoded, the
    raw modality dictionaries are no longer needed and must not be moved to
    GPU by the subsequent LLM input-preparation path.
    """
    for modality in MEDIA_MODALITIES:
        mm_data.pop(modality, None)


@dataclass
class MultimodalInput:
    """Per-logical-unit multimodal metadata for KV-cache hashing (C++ layer).

    Indexed per logical unit (one image, video, or audio clip).
    """

    multimodal_hashes: List[List[int]]
    """Hash digest per logical unit (list of 8 int32 each)."""

    multimodal_positions: List[int]
    """Prompt position of each logical unit's first MM token."""

    multimodal_lengths: List[int]
    """Per logical unit count of prompt-side MM tokens.

    Counts every prompt position belonging to this MM unit — both the
    encoder-bound placeholder slots and any model-specific framing tokens
    (e.g. Mistral's image_break/image_end inside an image). Ordinary
    interleaved text is excluded, so the value is not a bounding-box span
    for sparse layouts and is not always the number of encoder-output
    embedding vectors produced for this item.

    Current consumers overload this value: encoder-only split paths use it
    as an encoder-output embedding count, and the C++ KV hasher treats
    `start + length` as a contiguous prompt span.
    """
    # TODO(TRTLLM-12175): split this into explicit layout fields — per-item
    # MM-token offsets/lengths, per-item encoder-output embedding counts, and
    # prompt-position segments or masks for sparse layouts — then retire the
    # ambiguous `multimodal_lengths` contract.

    multimodal_uuids: Optional[List[Optional[str]]] = None
    """Optional user-provided UUIDs for multimodal data items.

    When provided, these UUIDs are preserved in KV cache events. V1 reports the UUID
    through the legacy ``hash`` field; V2 keeps the derived digest in ``hash`` and
    reports the UUID through the optional ``uuid`` field.

    Each element can be:
    - A string UUID: Used as the cache identifier (returned in events)
    - None: Falls back to content-based hashing for that item

    If the UUID string is longer than 32 bytes, it will be hashed internally
    for cache key computation, but the original UUID string is preserved and
    returned in KV cache events.
    """

    multimodal_item_run_cu_offsets: Optional[List[int]] = None
    """Optional offsets into the flat multimodal run arrays.

    "Cu" means cumulative: length is `len(multimodal_hashes) + 1`.
    Runs for item `i` live in
    `multimodal_run_positions[offsets[i]:offsets[i + 1]]` and the matching
    slice of `multimodal_run_lengths`.
    """

    multimodal_run_positions: Optional[List[int]] = None
    """Optional prompt start position for each exact multimodal token run."""

    multimodal_run_lengths: Optional[List[int]] = None
    """Optional length for each exact multimodal token run."""

    def __post_init__(self):
        """Validate input data structure and consistency."""
        # Validate multimodal_hashes
        if not isinstance(self.multimodal_hashes, list):
            raise TypeError("multimodal_hashes must be a list")

        # Check that hashes are lists of consistent length containing integers
        if not all(isinstance(h, list) for h in self.multimodal_hashes):
            raise TypeError("Each element in multimodal_hashes must be a list")

        # Check consistent length of hash arrays
        hash_lengths = [len(h) for h in self.multimodal_hashes]
        if min(hash_lengths) != max(hash_lengths):
            raise ValueError(
                f"All hash arrays must have the same length, got lengths: {hash_lengths}"
            )

        _validate_multimodal_positions_and_lengths(
            self.multimodal_positions,
            self.multimodal_lengths,
            len(self.multimodal_hashes),
            "multimodal_hashes",
        )

        # Validate multimodal_uuids if provided
        if self.multimodal_uuids is not None:
            if not isinstance(self.multimodal_uuids, list):
                raise TypeError("multimodal_uuids must be a list")
            if len(self.multimodal_uuids) != len(self.multimodal_hashes):
                raise ValueError(
                    f"multimodal_uuids length ({len(self.multimodal_uuids)}) must match "
                    f"multimodal_hashes length ({len(self.multimodal_hashes)})")
            for i, uuid in enumerate(self.multimodal_uuids):
                if uuid is not None and not isinstance(uuid, str):
                    raise TypeError(
                        f"multimodal_uuids[{i}] must be a string or None, got {type(uuid)}"
                    )

        _validate_multimodal_runs(
            len(self.multimodal_hashes),
            self.multimodal_lengths,
            self.multimodal_item_run_cu_offsets,
            self.multimodal_run_positions,
            self.multimodal_run_lengths,
            "multimodal_hashes",
        )

    @classmethod
    def from_components(
        cls,
        mm_hashes: List[List[int]],
        mm_positions: List[int],
        mm_lengths: List[int],
        mm_uuids: Optional[List[Optional[str]]] = None,
        mm_item_run_cu_offsets: Optional[List[int]] = None,
        mm_run_positions: Optional[List[int]] = None,
        mm_run_lengths: Optional[List[int]] = None,
    ) -> 'MultimodalInput':
        return cls(multimodal_hashes=mm_hashes,
                   multimodal_positions=mm_positions,
                   multimodal_lengths=mm_lengths,
                   multimodal_uuids=mm_uuids,
                   multimodal_item_run_cu_offsets=mm_item_run_cu_offsets,
                   multimodal_run_positions=mm_run_positions,
                   multimodal_run_lengths=mm_run_lengths)

    def to_tensor(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Convert data to tensors"""
        return (
            # int32 to match the type in TRTLLM SizeType32
            torch.tensor(self.multimodal_hashes, dtype=torch.int32),
            torch.tensor(self.multimodal_positions, dtype=torch.int32),
            torch.tensor(self.multimodal_lengths, dtype=torch.int32))

    def run_metadata(self) -> Dict[str, List[int]]:
        metadata = {}
        if self.multimodal_item_run_cu_offsets is not None:
            metadata[
                "multimodal_item_run_cu_offsets"] = self.multimodal_item_run_cu_offsets
        if self.multimodal_run_positions is not None:
            metadata["multimodal_run_positions"] = self.multimodal_run_positions
        if self.multimodal_run_lengths is not None:
            metadata["multimodal_run_lengths"] = self.multimodal_run_lengths
        return metadata

    def to_binding(self, executor_module: Any) -> Any:
        kwargs = dict(multimodal_hashes=self.multimodal_hashes,
                      multimodal_positions=self.multimodal_positions,
                      multimodal_lengths=self.multimodal_lengths,
                      multimodal_uuids=self.multimodal_uuids)
        kwargs.update(self.run_metadata())
        return executor_module.MultimodalInput(**kwargs)


@dataclass
class MultimodalInputLayout:
    """Tensor-free encoder prompt snapshot carried across E/P transport.

    Prefill consumes this snapshot into ``(prompt_token_ids, MultimodalParams)``.
    It is not an execution view and owns no encoder cache references.
    """

    prompt_token_ids: List[int]
    multimodal_lengths: List[int]
    multimodal_positions: List[int]
    multimodal_embedding_lengths: List[int]
    multimodal_item_run_cu_offsets: Optional[List[int]] = None
    multimodal_run_positions: Optional[List[int]] = None
    multimodal_run_lengths: Optional[List[int]] = None
    special_token_offsets: Optional[List[int]] = None
    item_types: Optional[List[int]] = None

    def __post_init__(self) -> None:
        """Validate the prompt snapshot before it crosses the E/P boundary."""
        _validate_int_list(self.prompt_token_ids, "prompt_token_ids")
        _validate_int_list(self.multimodal_embedding_lengths,
                           "multimodal_embedding_lengths")
        _validate_multimodal_positions_and_lengths(
            self.multimodal_positions,
            self.multimodal_lengths,
            len(self.multimodal_embedding_lengths),
            "multimodal_embedding_lengths",
        )

        if any(length <= 0 for length in self.multimodal_embedding_lengths):
            raise ValueError("multimodal_embedding_lengths must be positive")

        _validate_multimodal_runs(
            len(self.multimodal_lengths),
            self.multimodal_lengths,
            self.multimodal_item_run_cu_offsets,
            self.multimodal_run_positions,
            self.multimodal_run_lengths,
            "multimodal_lengths",
        )
        self._validate_optional_metadata()

    def _validate_optional_metadata(self) -> None:
        """Validate optional framing offsets and model-specific item tags."""
        if self.special_token_offsets is not None:
            _validate_int_list(self.special_token_offsets,
                               "special_token_offsets")
            if any(offset < 0 for offset in self.special_token_offsets):
                raise ValueError("special_token_offsets must be non-negative")
        if self.item_types is not None:
            _validate_int_list(self.item_types, "item_types")
            if len(self.item_types) != len(self.multimodal_lengths):
                raise ValueError("item_types length must match "
                                 "multimodal_lengths")


@dataclass
class MultimodalRuntimeData:
    """Runtime data for tracking multimodal embedding caching and reuse per request sequence.

    Constructed from `py_multimodal_data["multimodal_embed_mask_cumsum"]`
    (int64 CPU cumsum populated by the producer); counts are derived via
    three O(1) cumsum lookups. Handles non-contiguous embedding positions
    (inline specials, interleaved text) natively.

    Attributes:
        past_seen_token_num: Total tokens already processed in previous iterations (cached)
        chunk_end_pos: End position of the current chunk for chunked prefill
        embed_mask_cumsum: int64 prefix sum of the flat embedding-slot mask

        num_cached_mm_tokens: Number of embeddings already cached (computed)
        num_mm_tokens_in_chunk: Number of embeddings in the current chunk (computed)
        total_embeds_in_request: Total embeddings in the request (computed)
    """
    past_seen_token_num: int
    chunk_end_pos: int
    embed_mask_cumsum: torch.Tensor

    num_cached_mm_tokens: Optional[int] = None
    num_mm_tokens_in_chunk: Optional[int] = None
    total_embeds_in_request: Optional[int] = None

    def __post_init__(self):
        if self.past_seen_token_num < 0:
            raise ValueError(
                f"past_seen_token_num must be non-negative, got {self.past_seen_token_num}"
            )
        if self.embed_mask_cumsum is None:
            raise ValueError(
                "MultimodalRuntimeData requires embed_mask_cumsum.")

        cs = self.embed_mask_cumsum
        # int(cs[idx]) below would D2H-sync if cs lived on CUDA.
        assert cs.device.type == "cpu", f"embed_mask_cumsum must be CPU, got {cs.device}"
        assert cs.numel() > 0, "embed_mask_cumsum must be non-empty"
        assert self.chunk_end_pos >= self.past_seen_token_num, (
            f"chunk_end_pos ({self.chunk_end_pos}) < past_seen_token_num "
            f"({self.past_seen_token_num})")
        assert 0 <= self.past_seen_token_num <= cs.numel(), (
            f"past_seen_token_num {self.past_seen_token_num} out of range "
            f"[0, {cs.numel()}]")
        assert self.chunk_end_pos <= cs.numel(), (
            f"chunk_end_pos {self.chunk_end_pos} > cumsum length {cs.numel()}")

        self.num_cached_mm_tokens = (int(cs[self.past_seen_token_num - 1])
                                     if self.past_seen_token_num > 0 else 0)
        self.num_mm_tokens_in_chunk = (int(cs[self.chunk_end_pos - 1]) -
                                       self.num_cached_mm_tokens
                                       if self.chunk_end_pos > 0 else 0)
        self.total_embeds_in_request = int(cs[-1])


# Keys under `MultimodalParams.multimodal_data` that are CPU-resident metadata
# and must never be moved to GPU by `MultimodalParams.to_device`.
# Extend only after auditing each key's consumers.
_CPU_ONLY_MULTIMODAL_DATA_KEYS = frozenset({
    "multimodal_embed_mask_cumsum",
    "audio_num_clips",
    "audio_output_lengths",
    MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
})


@dataclass
class MultimodalParams:
    """Processed multimodal inputs and views used by model execution.

    `item_metadata` reads the request's shared item record from processed data;
    `get_item_layout` reads prompt order and output rows from that record.
    Runtime data describes the current forward or chunk rather than encoder
    readiness and cache ownership, which belong to the request Params.

    Attributes:
        multimodal_input: Multimodal input data with hashing information.
        multimodal_data: Processed multimodal data containing embeddings, configurations,
                        and modality-specific data organized by type.
        multimodal_runtime: Runtime data for tracking multimodal token caching and reuse
                           during KV cache scenarios. Contains information about cached
                           tokens, multimodal token positions, and lengths for efficient
                           processing during inference.
        input_ids_start_offset: Start index of this request's (current-chunk) tokens
                           within the flattened `input_ids` of the current forward pass
                           (0 by default). Populated for context requests by the model
                           engine and consumed by models that rewrite token IDs in place
                           (e.g. Nemotron Nano EVS) so each request writes into its own
                           span instead of assuming a contiguous multimodal prefix.

    Structure of multimodal_data:
        {
            "mrope_config": {
                "mrope_rotary_cos_sin": torch.Tensor,    # Rotary embeddings (Qwen2/2.5-VL)
                "mrope_position_deltas": torch.Tensor,   # Position deltas (Qwen2/2.5-VL)
            },
            "multimodal_embedding": torch.Tensor | List[SharedTensor handle dict],
                # Pre-computed embeddings. In E/P handoff this may temporarily hold
                # SharedTensorContainer dicts; BaseWorker restores them to tensors with
                # to_tensor("multimodal_data") before PyTorch forward.
            "image": {
                "pixel_values": torch.Tensor,
                "image_height": torch.Tensor | List[int],
                "image_width": torch.Tensor | List[int],
            },
            "video": {
                "pixel_values": torch.Tensor,
                "video_height": torch.Tensor | List[int],
                "video_width": torch.Tensor | List[int],
            },
            "special_token_offsets": List[int],          # List of starting positions of special tokens in the union of all multimodal token chunks, if available
            # ... other modalities
        }
    """

    multimodal_input: Optional[MultimodalInput] = None
    multimodal_data: Optional[Dict[str, Any]] = field(default_factory=dict)
    multimodal_runtime: Optional[MultimodalRuntimeData] = None
    input_ids_start_offset: int = 0
    # CUDA event recorded on a side stream by the MM encoder prefetch path.
    # Input preparation waits on it and records the request's CUDA tensors on
    # its stream when the chunk reads them; the consume site in
    # `get_multimodal_embeddings` waits on it again before reading them.
    # Always `None` unless side-stream prefetch is enabled and a prefetch ran.
    encoder_event: Optional[torch.cuda.Event] = field(default=None,
                                                      repr=False,
                                                      compare=False)

    _require_verified_handles: bool = field(default=False,
                                            init=False,
                                            repr=False,
                                            compare=False)

    encoder_state: MultimodalEncoderRequestState | None = field(default=None,
                                                                init=False,
                                                                repr=False,
                                                                compare=False)
    """Executor-owned cache references. Forward and chunk views leave this unset."""

    def __post_init__(self):
        if self.multimodal_data is None:
            self.multimodal_data = {}

    @classmethod
    def from_embeddings(
        cls,
        embeddings: list[torch.Tensor] | list[dict[str, Any]],
        item_metadata: MultimodalItemMetadata,
        *,
        multimodal_positions: list[int],
        multimodal_lengths: list[int],
        multimodal_hashes: list[list[int]] | None = None,
        multimodal_item_run_cu_offsets: list[int] | None = None,
        multimodal_run_positions: list[int] | None = None,
        multimodal_run_lengths: list[int] | None = None,
        special_token_offsets: list[int] | None = None,
    ) -> "MultimodalParams":
        """Attach prompt-ordered embeddings without copying their payloads.

        Each entry is a tensor of shape ``[output_rows, feature_size]`` or its
        shared-tensor handle. Item output lengths describe those rows; prompt
        lengths also count model-specific MM framing tokens. Hashes enable
        the C++ KV-cache representation; without them only the processed
        data is retained.
        """
        item_metadata.validate()
        embedding_lengths = item_metadata.output_embedding_lengths
        if embedding_lengths is None or len(embeddings) != len(
                embedding_lengths):
            raise ValueError("Embeddings and item output lengths must align")
        if any(length <= 0 for length in embedding_lengths):
            raise ValueError("Attached embedding lengths must be positive")
        multimodal_input = None
        if multimodal_hashes is not None:
            if len(multimodal_hashes) != len(embedding_lengths):
                raise ValueError(
                    "Multimodal hashes and item output lengths must align")
            multimodal_input = MultimodalInput.from_components(
                multimodal_hashes,
                multimodal_positions,
                multimodal_lengths,
                mm_item_run_cu_offsets=multimodal_item_run_cu_offsets,
                mm_run_positions=multimodal_run_positions,
                mm_run_lengths=multimodal_run_lengths,
            )
        else:
            _validate_multimodal_positions_and_lengths(
                multimodal_positions, multimodal_lengths,
                len(embedding_lengths), "output_embedding_lengths")
            _validate_multimodal_runs(len(embedding_lengths),
                                      multimodal_lengths,
                                      multimodal_item_run_cu_offsets,
                                      multimodal_run_positions,
                                      multimodal_run_lengths,
                                      "output_embedding_lengths")
        data = {
            "multimodal_embedding": embeddings,
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: item_metadata,
        }
        if special_token_offsets is not None:
            _validate_int_list(special_token_offsets, "special_token_offsets")
            if any(offset < 0 for offset in special_token_offsets):
                raise ValueError("special_token_offsets must be non-negative")
            data["special_token_offsets"] = special_token_offsets
        return cls(multimodal_input=multimodal_input, multimodal_data=data)

    @property
    def embeddings(self) -> Any:
        """Read the precomputed payload from its canonical request data slot."""
        return (self.multimodal_data or {}).get("multimodal_embedding")

    @property
    def item_metadata(self) -> MultimodalItemMetadata | None:
        """The single item record stored in this request's processed data."""
        return get_multimodal_item_metadata(self.multimodal_data)

    def get_item_layout(
            self) -> tuple[Sequence[tuple[str, int]], Sequence[int]]:
        """Read prompt-order refs and output rows from the common item record."""
        metadata = self.item_metadata
        if metadata is None:
            return (), ()
        if metadata.output_embedding_lengths is None:
            raise ValueError(
                "Encoder output assembly requires item output embedding lengths"
            )
        return metadata.item_refs, metadata.output_embedding_lengths

    def _is_shared_tensor_dict(self, obj: Any) -> bool:
        """Check if an object is a shared tensor dictionary.

        Args:
            obj: Object to check

        Returns:
            True if the object is a shared tensor dictionary, False otherwise
        """
        if not isinstance(obj, dict):
            return False

        if self._require_verified_handles:
            from tensorrt_llm.executor.zmq_wire.tensor_handles import \
                VerifiedTensorHandle

            return isinstance(obj, VerifiedTensorHandle) and "method_key" in obj

        # Check for required keys that uniquely identify a shared tensor dict
        required_keys = {'method_key'}
        if not required_keys.issubset(obj.keys()):
            return False

        # Additional validation based on method_key
        method_key = obj.get('method_key')

        # Import here to avoid circular imports
        from tensorrt_llm._torch.shared_tensor import \
            _SharedTensorRebuildMethodRegistry

        if method_key == _SharedTensorRebuildMethodRegistry.REBUILD_CUDA:
            cuda_keys = {'tensor_size', 'storage_handle', 'storage_device'}
            return cuda_keys.issubset(obj.keys())
        elif method_key == _SharedTensorRebuildMethodRegistry.REBUILD_CPU:
            cpu_keys = {'tensor_size', 'storage_handle', 'manager_handle'}
            return cpu_keys.issubset(obj.keys())

        elif method_key == _SharedTensorRebuildMethodRegistry.REBUILD_LOCAL:
            return {"local_token", "producer_pid"}.issubset(obj)

        return False

    def _apply_tensor_operation(self, input_data: Any, operation: str,
                                **kwargs) -> Any:
        """Apply tensor operations recursively to nested data structures.

        This method handles three types of operations:
        - "to_handle": Convert tensors to shared tensor dictionaries
        - "to_tensor": Convert shared tensor dictionaries back to tensors
        - "to_device": Move tensors to specified device

        Args:
            input_data: Input data structure (tensor, list, dict, or None)
            operation: Operation to apply
            **kwargs: Additional arguments for the operation

        Returns:
            Transformed data structure
        """
        # Handle None case
        if input_data is None:
            return None

        if isinstance(input_data, list) or type(input_data) is tuple:
            values = [
                self._apply_tensor_operation(item, operation, **kwargs)
                for item in input_data
            ]
            return tuple(values) if type(input_data) is tuple else values

        if isinstance(input_data, dict):
            if operation in ("to_tensor", "detach_handles", "release_handles"
                             ) and self._is_shared_tensor_dict(input_data):
                key = id(input_data)
                if operation == "detach_handles":
                    seen = kwargs["seen"]
                    if key not in seen:
                        seen.add(key)
                        kwargs["detached"].append(input_data)
                    return None
                from tensorrt_llm._torch.shared_tensor import \
                    SharedTensorContainer
                from tensorrt_llm._torch.shared_tensor.shared_tensor import \
                    _SharedTensorRebuildMethodRegistry

                # References to one embedding index alias a single one-shot export.
                resolved = kwargs["resolved"]
                if key not in resolved:
                    try:
                        if operation == "release_handles":
                            resolved[key] = None
                            SharedTensorContainer.release_dict(input_data)
                        else:
                            container = SharedTensorContainer.from_dict(
                                input_data)
                            if (container.method_key ==
                                    _SharedTensorRebuildMethodRegistry.
                                    REBUILD_CPU):
                                resolved[key] = None
                            resolved[key] = container.get_local_view()
                    except (KeyError, OSError, RuntimeError, TypeError,
                            ValueError) as exc:
                        if operation == "release_handles" and kwargs.get(
                                "best_effort"):
                            logger.warning(
                                "Could not release shared tensor handle: %s",
                                exc)
                        else:
                            raise RuntimeError(
                                f"Failed to restore tensor from shared tensor dict: {exc}"
                            ) from exc
                return resolved[key]

            return {
                key: (value if operation == "to_device"
                      and key in _CPU_ONLY_MULTIMODAL_DATA_KEYS else
                      self._apply_tensor_operation(value, operation, **kwargs))
                for key, value in input_data.items()
            }

        # Handle tensor case
        if isinstance(input_data, torch.Tensor):
            if operation == "to_handle":
                try:
                    # Import here to avoid circular imports
                    from tensorrt_llm._torch.shared_tensor import \
                        SharedTensorContainer
                    handle_dict = SharedTensorContainer.from_tensor(
                        input_data).dump_to_dict()
                    created_handles = kwargs.get("created_handles")
                    if created_handles is not None:
                        created_handles.append(handle_dict)
                    if self._require_verified_handles:
                        from tensorrt_llm.executor.zmq_wire.tensor_handles import \
                            VerifiedTensorHandle
                        return VerifiedTensorHandle(handle_dict)
                    return handle_dict
                except Exception as e:
                    raise RuntimeError(
                        f"Failed to convert tensor to shared tensor: {e}")
            elif operation == "to_device":
                device = kwargs.get('device')
                if device is None:
                    raise ValueError(
                        "Device must be specified for 'to_device' operation")

                pin_memory = kwargs.get('pin_memory', False)
                try:
                    if pin_memory and input_data.device.type == 'cpu':
                        return maybe_pin_memory(input_data).to(
                            device, non_blocking=True)
                    else:
                        return input_data.to(device, non_blocking=True)
                except Exception as e:
                    raise RuntimeError(
                        f"Failed to move tensor to device {device}: {e}")

        # For any other type, return as-is
        return input_data

    def _detach_handles(self) -> list[dict[str, Any]]:
        """Detach and return all shared-tensor handle dicts from ``multimodal_data``."""
        detached: list[dict[str, Any]] = []
        self.multimodal_data = self._apply_tensor_operation(
            self.multimodal_data,
            "detach_handles",
            detached=detached,
            seen=set())
        return detached

    def release_handles(self) -> None:
        """Reclaim exports when preprocessed inputs will not be submitted."""
        from tensorrt_llm._torch.shared_tensor import SharedTensorContainer

        for handle in self._detach_handles():
            try:
                SharedTensorContainer.release_dict(handle)
            except Exception as error:
                logger.error(f"Failed to release multimodal handle: {error}")

    def to_handle(self, element: str) -> None:
        """Move specified multimodal data element to shared tensor.

        Args:
            element: Element to move (only "multimodal_data" is supported)

        Raises:
            ValueError: If element is not "multimodal_data"
            RuntimeError: If tensor conversion fails
        """
        if element != "multimodal_data":
            raise ValueError(
                f"Unsupported element '{element}'. Only 'multimodal_data' is supported."
            )

        data = getattr(self, element)
        if data is None:
            return  # Nothing to convert

        created_handles: list[dict[str, Any]] = []
        try:
            transformed_data = self._apply_tensor_operation(
                data, "to_handle", created_handles=created_handles)
        except BaseException:
            if created_handles:
                from tensorrt_llm._torch.shared_tensor import \
                    SharedTensorContainer
                for handle in created_handles:
                    try:
                        SharedTensorContainer.release_dict(handle)
                    except Exception as error:
                        logger.error(
                            f"Failed to release multimodal handle: {error}")
            raise
        setattr(self, element, transformed_data)

    def to_tensor(self, element: str) -> None:
        """Move specified multimodal data element from shared tensor.

        Args:
            element: Element to restore (only "multimodal_data" is supported)

        Raises:
            ValueError: If element is not "multimodal_data"
            RuntimeError: If tensor restoration fails
        """
        if element != "multimodal_data":
            raise ValueError(
                f"Unsupported element '{element}'. Only 'multimodal_data' is supported."
            )

        data = getattr(self, element)
        if data is None:
            return  # Nothing to restore

        resolved: dict[int, torch.Tensor | None] = {}
        try:
            restored_data = self._apply_tensor_operation(data,
                                                         "to_tensor",
                                                         resolved=resolved)
        except RuntimeError:
            setattr(
                self, element,
                self._apply_tensor_operation(data,
                                             "release_handles",
                                             resolved=resolved,
                                             best_effort=True))
            raise
        setattr(self, element, restored_data)

    def to_device(self,
                  element: str,
                  device: str,
                  pin_memory: bool = False,
                  target_keywords: Optional[List[str]] = None) -> None:
        """Move specified multimodal data element to target device.

        Args:
            element: Element to move (only "multimodal_data" is supported)
            device: Target device (e.g., "cuda", "cpu")
            pin_memory: Whether to pin memory for asynchronous transfers
            target_keywords: Optional list of keyword paths to filter which data to move.
                    Each string can be a simple key or dot-separated path
                    (e.g., ["image.pixel_values", "mrope_config"])
                    If provided, only data matching these paths will be moved to device.

        Raises:
            ValueError: If element is not "multimodal_data" or device is invalid
            RuntimeError: If device transfer fails
        """
        if element != "multimodal_data":
            raise ValueError(
                f"Unsupported element '{element}'. Only 'multimodal_data' is supported."
            )

        data = getattr(self, element)
        if data is None:
            return  # Nothing to move

        # If keyword is specified, only move data for those keyword paths
        if target_keywords is not None:
            if not isinstance(data, dict):
                raise ValueError(
                    f"multimodal_data must be a dictionary when keyword is specified, "
                    f"got {type(data)}")

            # Process multiple keyword paths
            transformed_data = self._move_multiple_paths_to_device(
                data, target_keywords, device, pin_memory)
        else:
            # Move all data as before
            transformed_data = self._apply_tensor_operation(
                data, "to_device", device=device, pin_memory=pin_memory)

        setattr(self, element, transformed_data)

    def _move_multiple_paths_to_device(self, data: Dict[str, Any],
                                       target_keywords: List[str], device: str,
                                       pin_memory: bool) -> Dict[str, Any]:
        """Move multiple nested data paths to device.

        Args:
            data: The multimodal data dictionary
            target_keywords: List of keyword paths (can be dot-separated)
            device: Target device
            pin_memory: Whether to pin memory

        Returns:
            Updated data dictionary with specified paths moved to device
        """
        result = data
        for keyword_path in target_keywords:
            # Parse each keyword path
            if '.' in keyword_path:
                key_path = keyword_path.split('.')
            else:
                key_path = [keyword_path]

            # Navigate to the target location and move data
            current = result
            parent_path = key_path[:-1]
            target_key = key_path[-1]

            # Navigate to the parent dictionary
            for key in parent_path:
                if not isinstance(current, dict) or key not in current:
                    # Path doesn't exist, skip this keyword path
                    break
                current = current[key]
            else:
                # Check if the target key exists and move it to device
                if isinstance(current, dict) and target_key in current:
                    if target_key in _CPU_ONLY_MULTIMODAL_DATA_KEYS:
                        logger.warning_once(
                            "to_device('%s') skipped: key is CPU-only "
                            "multimodal metadata.",
                            keyword_path,
                            key="mm_cpu_only_skip",
                        )
                        continue
                    current[target_key] = self._apply_tensor_operation(
                        current[target_key],
                        "to_device",
                        device=device,
                        pin_memory=pin_memory)

        return result

    def strip_for_generation(self) -> None:
        """Strip multimodal data for generation processing.

        Keeps only mrope_position_deltas and removes all other multimodal data
        (embeddings, images, etc.) as they're not needed during generation.
        """
        if not self.multimodal_data:
            return
        # Detach from the caller's dict, then apply the in-place primitive.
        self.multimodal_data = dict(self.multimodal_data)
        strip_mm_data_for_generation(self.multimodal_data)

    def has_content(self) -> bool:
        """Check if this object contains any multimodal data."""
        return bool(self.multimodal_input or self.multimodal_data)


def select_multimodal_inputs(
        params: Sequence[MultimodalParams]) -> list[MultimodalParams]:
    """Select forward inputs carrying media or embeddings, skipping position metadata alone."""
    return [
        param for param in params if has_multimodal_input(param.multimodal_data)
    ]


def _validate_media_io_kwargs(media_io_kwargs: Optional[_Mapping],
                              *,
                              from_server: bool = False) -> None:
    """Check every modality before loading media or merging overrides.

    Only the server's own configuration (`from_server`) can set
    `video.enable_fast_seek`: the operator decides whether the inputs are
    trusted enough to seek, not a request or a model's input processor.
    """
    if not isinstance(media_io_kwargs, _Mapping):
        return
    for modality, options in media_io_kwargs.items():
        if isinstance(options, _Mapping):
            for key in ("format", "device", "select_video_frames",
                        "decoded_memory_reserver"):
                if key in options:
                    raise ValueError(
                        f"media_io_kwargs.{modality}.{key} is unsupported. "
                        "Remove this key.")
            if modality == "video" and "enable_fast_seek" in options:
                if not from_server:
                    raise ValueError(
                        "media_io_kwargs.video.enable_fast_seek can only be set "
                        "by the server's --media_io_kwargs, not by a request or "
                        "a model's input processor. Remove this key.")
                if not isinstance(options["enable_fast_seek"], bool):
                    raise ValueError(
                        "media_io_kwargs.video.enable_fast_seek must be a boolean."
                    )


@dataclass
class MultimodalServerConfig():
    media_io_kwargs: Optional[dict] = None
    embeds_max_bytes: int = 256 * 1024 * 1024
    """The limit on the decoded image/video embedding bytes of one request.

    At startup, OpenAIServer replaces it on its own copy with
    TRTLLM_MM_EMBEDS_MAX_BYTES if that variable is set.
    """

    def __post_init__(self) -> None:
        _validate_media_io_kwargs(self.media_io_kwargs, from_server=True)
        limit = self.embeds_max_bytes
        if type(limit) is not int or not 0 < limit <= sys.maxsize:
            raise ValueError(
                "MultimodalServerConfig.embeds_max_bytes must be a positive "
                f"integer byte count of at most {sys.maxsize}, got {limit!r}.")


def _update_hash(hasher, item: object) -> None:
    """Hash the content of a multimodal item into the provided hasher."""
    hasher.update(_HASH_SCHEME_TAG)
    if isinstance(item, BaseModalityData):
        item.update_hash(hasher)
        return
    _hash_serialized_item(hasher, item)


class MMHashResult(NamedTuple):
    """Parallel per-modality dicts of content hashes and their UUIDs.

    Both dicts are indexed first by modality name (`"image"`, `"video"`,
    ...) then by within-modality item position, so `hashes[m][i]` and
    `uuids[m][i]` describe the same item.
    """

    hashes: Dict[str, List[str]]
    """Modality -> list of BLAKE3 hex digests (64 chars each)."""

    uuids: Optional[Dict[str, List[Optional[str]]]]
    """Modality -> list of original UUID strings. `None` entries mark
    items that fell back to content-only hashing. The whole dict is
    `None` when the caller supplied no UUIDs at all."""


def apply_mm_hashes(mm_data: Dict[str, Any],
                    mm_uuids: Optional[Dict[str, List[Optional[str]]]] = None,
                    hash_lib=default_hasher) -> "MMHashResult":
    """Apply hashing to multimodal data, one hash per multimodal item.

    When a UUID is provided for an item, the hash is computed from both the UUID
    and the content together: BLAKE3(UUID || Content). This ensures:
    - Cache correctness: Different content always produces different hashes
    - User isolation: Same content with different UUIDs produces different hashes
    - The original UUID string is preserved and returned in KV cache events

    Args:
        mm_data: Dictionary of modality -> data items
        mm_uuids: Optional dictionary of modality -> list of UUID strings.
                  Use None for items that should use content-based hashing only.
        hash_lib: Hash function to use (default: blake3)

    Returns:
        `MMHashResult` with per-modality `hashes` and `uuids` dicts. See
        the type's own docstring for the field-level contract.
    """

    def _hash_item(item):
        """Hash only the content of a multimodal item (no UUID)."""
        hasher = hash_lib()
        _update_hash(hasher, item)
        return hasher.hexdigest()

    def _hash_item_with_uuid(item, uuid: str):
        """Hash UUID and content together: BLAKE3(UUID || Content).

        This creates a unique hash that incorporates both the user-provided
        identifier and the actual content, ensuring cache correctness while
        supporting user-defined cache isolation.
        """
        hasher = hash_lib()
        # Hash UUID first with delimiters to prevent length-extension ambiguity
        hasher.update(b"<uuid>")
        hasher.update(uuid.encode('utf-8'))
        hasher.update(b"</uuid>")
        # Then hash the content
        hasher.update(b"<content>")
        _update_hash(hasher, item)
        hasher.update(b"</content>")
        return hasher.hexdigest()

    mm_items = {
        modality: items if isinstance(items, list) else [items]
        for modality, items in mm_data.items()
    }

    mm_hashes: Dict[str, List[str]] = {}
    mm_uuids_by_key: Dict[str, List[Optional[str]]] = {}

    for modality, items in mm_items.items():
        modality_uuids = None
        if mm_uuids is not None and modality in mm_uuids:
            modality_uuids = mm_uuids[modality]
            if not isinstance(modality_uuids, list):
                modality_uuids = [modality_uuids]
            if len(modality_uuids) != len(items):
                raise ValueError(
                    f"UUID list length ({len(modality_uuids)}) doesn't match "
                    f"data items length ({len(items)}) for modality '{modality}'"
                )

        hashes: List[str] = []
        uuids: List[Optional[str]] = []
        for i, item in enumerate(items):
            uuid = modality_uuids[i] if modality_uuids else None
            if uuid is not None:
                # Hash UUID + content together for cache correctness
                hashes.append(_hash_item_with_uuid(item, uuid))
            else:
                # Fall back to content-only hashing
                hashes.append(_hash_item(item))
            uuids.append(uuid)  # `None` when the caller didn't supply one

        mm_hashes[modality] = hashes
        mm_uuids_by_key[modality] = uuids

    return MMHashResult(
        hashes=mm_hashes,
        uuids=mm_uuids_by_key if mm_uuids is not None else None,
    )


def hexdigest_to_int32(hex_digest: str) -> List[int]:
    """Convert a 256-bit hexadecimal digest to 8 int32 values."""
    if len(hex_digest) != 64:
        raise ValueError(
            f"Expected 64 character hexadecimal string, got {len(hex_digest)}")

    result = []
    for i in range(0, 64, 8):
        hex_chunk = hex_digest[i:i + 8]
        value = int(hex_chunk, 16)
        if value > 0x7FFFFFFF:  # Check if the highest bit is set (value > 2^31-1)
            value = value - 0x100000000  # Convert to signed by subtracting 2^32
        result.append(value)
    return result


def int32_to_hexdigest(int32_values: List[int]) -> str:
    """Convert 8 int32 values back to a 64-character hexadecimal digest.

    This is the inverse of hexdigest_to_int32.

    Args:
        int32_values: List of 8 signed int32 values

    Returns:
        64-character hexadecimal string representing the 32-byte hash
    """
    if len(int32_values) != 8:
        raise ValueError(f"Expected 8 int32 values, got {len(int32_values)}")

    result = []
    for value in int32_values:
        # Convert signed int32 back to unsigned
        if value < 0:
            value = value + 0x100000000
        # Format as 8 hex characters (zero-padded)
        result.append(f'{value:08x}')
    return ''.join(result)


def find_mm_token_lengths(
    mm_data: Dict[str, Any],
    input_processor: Any,
    *,
    multimodal_data: Optional[Dict[str, Any]] = None,
) -> Dict[str, List[int]]:
    """Get the token lengths of each multimodal item.

    Returns the total token count for each multimodal item, including any special tokens
    (e.g., image_begin, image_end, image_break) that may be mixed with the actual
    multimodal content tokens. This mm_token_lengths represents the full chunk from beginning
    to end, not just pure image/video/audio tokens.

    """
    mm_items = {
        modality: items if isinstance(items, list) else [items]
        for modality, items in mm_data.items()
    }
    num_mm_tokens = {}

    mm_video_dict = (multimodal_data or {}).get("video") or {}
    video_grid_thw = mm_video_dict.get("video_grid_thw")
    video_frame_counts = mm_video_dict.get("num_frames")
    if video_grid_thw is not None:
        video_grid_thw = torch.as_tensor(video_grid_thw)
        assert video_grid_thw.device.type == "cpu", (
            "video_grid_thw must be CPU-resident when computing "
            f"multimodal metadata, got {video_grid_thw.device}.")
        if video_grid_thw.ndim != 2 or video_grid_thw.shape[-1] != 3:
            raise ValueError("video_grid_thw must have shape [num_segments, 3]")

    for modality, items in mm_items.items():
        if not hasattr(input_processor, f"get_num_tokens_per_{modality}"):
            raise AttributeError(
                f"Input processor {type(input_processor).__name__} does not have 'get_num_tokens_per_{modality}' method required for multimodal hashing."
            )

        video_grid_thw_for_items = None
        if modality == "video" and video_grid_thw is not None:
            if len(items) == 1:
                video_grid_thw_for_items = video_grid_thw
            elif video_grid_thw.shape[0] == len(items):
                video_grid_thw_for_items = video_grid_thw
            else:
                logger.warning(
                    "find_mm_token_lengths: video_grid_thw row count "
                    f"({video_grid_thw.shape[0]}) does not match number of "
                    f"videos in mm_data ({len(items)}); falling back to "
                    "per-item recompute without video_grid_thw.")

        modality_token_lengths = []
        for idx, item in enumerate(items):
            if modality == "image":
                num_tokens = input_processor.get_num_tokens_per_image(
                    image=item, )
                modality_token_lengths.append(num_tokens)
            elif modality == "video":
                video_metadata = None
                video_audio = None
                if isinstance(item, VideoData):
                    video_metadata = item.metadata
                    video_audio = item.audio
                    item = item.frames
                if isinstance(item, np.ndarray):
                    item = list(item)
                if not isinstance(item, list):
                    raise ValueError(
                        "Video must be decoded frames represented as a list "
                        f"or stacked numpy array, got {type(item).__name__}")
                call_kwargs = {"video": item}
                if video_metadata is not None:
                    # Used by per-model overrides that need to account for
                    # per-video metadata such as sampled frame positions.
                    call_kwargs["video_metadata"] = video_metadata
                if video_audio is not None:
                    call_kwargs["video_audio"] = video_audio
                if video_grid_thw_for_items is not None:
                    # TODO(TRTLLM-11951): Replace this Qwen-VL-specific
                    # metadata wiring with a generic per-item processed
                    # metadata route. Keep this for now: Qwen3-VL needs the
                    # processor-produced video_grid_thw for correct video token
                    # counts.
                    call_kwargs["video_grid_thw"] = (
                        video_grid_thw_for_items if len(items) == 1 else
                        video_grid_thw_for_items[idx:idx + 1])
                elif isinstance(
                        video_frame_counts,
                    (list, tuple)) and len(video_frame_counts) == len(items):
                    call_kwargs["num_frames"] = video_frame_counts[idx]
                num_tokens = input_processor.get_num_tokens_per_video(
                    **call_kwargs)
                modality_token_lengths.append(num_tokens)
            elif modality == "audio":
                num_tokens = input_processor.get_num_tokens_per_audio(
                    audio=item)
                modality_token_lengths.append(num_tokens)
            else:
                raise ValueError(f"Unsupported modality: {modality}")

        num_mm_tokens[modality] = modality_token_lengths

    return num_mm_tokens  # flatten all mm instances to a single list


# Keys in py_multimodal_data that carry metadata (not vision/audio content).
# If py_multimodal_data has ONLY these keys, the request has no real MM
# payload (e.g. mrope-only warmup on an mrope-enabled model) and the
# check_mm_embed_cumsum_if_needed gate short-circuits.
_MM_METADATA_ONLY_KEYS = frozenset({
    "mrope_config",
    "multimodal_embed_mask_cumsum",
    "multimodal_embedding_metadata",
    MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
    "special_token_offsets",
    "layout_metadata",
})


def _has_mm_payload_keys(py_multimodal_data: Optional[dict]) -> bool:
    """True iff py_multimodal_data contains vision/video/audio content keys.

    Metadata-only payloads (`mrope_config` on mrope warmup,
    `multimodal_embed_mask_cumsum` alone, `special_token_offsets` alone,
    `layout_metadata`) return False — those don't carry real MM content
    that the model needs to fuse embeddings for.
    """
    if not py_multimodal_data:
        return False
    return bool(set(py_multimodal_data.keys()) - _MM_METADATA_ONLY_KEYS)


# TODO(TRTLLM-11951): fold this gate into MultimodalRuntimeData.__post_init__
# so new call sites cannot forget to invoke it.
def check_mm_embed_cumsum_if_needed(
    py_multimodal_data: Optional[dict],
    *,
    begin_compute: int,
    end_compute: int,
    prompt_len: int,
) -> None:
    """Raise iff chunked prefill or KV-cache reuse is in effect AND MM data is present without embed cumsum.

    Triggers on the two cases where the scheduler advances less than the
    whole prompt in one step:
      * `begin_compute > 0` — KV-cache reuse: a prefix was served from cache, OR
      * `end_compute < prompt_len` — chunked prefill: the scheduler split the
        remaining tokens across iterations.

    Both cases require `multimodal_embed_mask_cumsum` to derive per-chunk
    embedding counts in `MultimodalRuntimeData`. Full-prefill, no-reuse
    iterations don't: `MultimodalRuntimeData` stays `None` and
    `find_input_mm_embeds` handles the full payload.

    When the cumsum is missing outside the chunked-prefill / KV-reuse cases,
    log a one-shot warning via `logger.warning_once` and proceed.
    """
    assert 0 <= begin_compute <= end_compute <= prompt_len, (
        f"invalid window: {begin_compute}..{end_compute}/{prompt_len}")
    if not _has_mm_payload_keys(py_multimodal_data):
        return
    if py_multimodal_data.get("multimodal_embed_mask_cumsum") is not None:
        return

    is_chunked_or_reused = (begin_compute > 0) or (end_compute < prompt_len)
    mm_keys = set(py_multimodal_data.keys()) - _MM_METADATA_ONLY_KEYS

    if is_chunked_or_reused:
        raise ValueError(
            f"Request requires multimodal_embed_mask_cumsum for chunked prefill "
            f"or KV-cache reuse (begin_compute={begin_compute}, "
            f"end_compute={end_compute}, prompt_len={prompt_len}) but "
            f"py_multimodal_data has keys {mm_keys} with no cumsum. The input "
            f"processor may be missing a discriminator (override "
            f"get_mm_token_ids or ensure get_vocab_size "
            f"resolves).")

    logger.warning_once(
        "multimodal_embed_mask_cumsum missing on multimodal request (keys=%s); "
        "running without mask-aware accounting. This is fine for full-prefill "
        "iterations but will fail if this request is later chunked or reuses "
        "KV cache.",
        mm_keys,
        key="mm_embed_cumsum_missing_non_partial",
    )


def _token_id_array(
    ids: list | np.ndarray | torch.Tensor,
    dtype: type[np.int32] | type[np.int64] = np.int64,
) -> list | np.ndarray | torch.Tensor:
    """Pack a flat ID list or one tokenizer row. Keep other inputs for Torch."""
    if type(ids) is not list or not ids:
        return ids
    row = ids[0] if len(ids) == 1 and type(ids[0]) is list else ids
    if row and all(type(token) is int for token in row):
        try:
            return np.asarray(ids, dtype=dtype)
        except OverflowError:
            # Let the original converter report integers outside the target range.
            pass
    return ids


def _method_module(obj: object, name: str) -> str:
    """Return the defining module only for methods the instance inherits."""
    if name in getattr(obj, "__dict__", {}):
        return ""
    method = getattr(type(obj), name, None)
    # A decorator can copy __module__ from the original method.
    module = getattr(method, "__globals__", {}).get("__name__", "")
    return module if module == getattr(method, "__module__", None) else ""


def _can_defer_tokenization(tokenizer: object) -> bool:
    """Check the methods that receive the tensor option on each backend."""
    if getattr(tokenizer, "is_fast", False) is True:
        return hasattr(tokenizer, "backend_tokenizer") and all(
            _method_module(tokenizer, name).startswith("transformers.")
            for name in ("__call__", "encode", "_encode_plus"))
    return (_method_module(tokenizer, "__call__")
            == "transformers.tokenization_utils_base" and all(
                _method_module(tokenizer, name) ==
                "transformers.tokenization_python"
                for name in ("_encode_plus", "prepare_for_model")))


def _call_hf_processor(processor: _typing.Callable[..., _BatchFeature],
                       inputs: dict,
                       options: dict | None = None) -> _BatchFeature:
    """Defer text conversion only when the processor declares separate text options."""
    options = options or {}
    keys = inputs.keys() | options.keys()
    supported = {
        "text", "images", "videos", "audio", "padding", "return_tensors",
        "do_rescale", "do_normalize", "video_metadata", "do_sample_frames"
    }
    # Flat padding also applies to audio. Keep it on the original path.
    if ("text" not in inputs or inputs.keys() & options.keys()
            or not keys <= supported or keys >= {"audio", "padding"}
            or torch.get_default_device().type != "cpu"):
        return processor(**inputs, **options)

    # The processor declares its per-modality options in **kwargs. The
    # merger updates any common defaults in place, so leave those alone.
    annotations = getattr(type(processor).__call__, "__annotations__", {})
    schema = _typing.get_args(annotations.get("kwargs"))
    convert = getattr(annotations.get("return"), "convert_to_tensors", None)
    if (convert is not _BatchFeature.convert_to_tensors or len(schema) != 1
            or "text_kwargs" not in getattr(schema[0], "__annotations__", {})
            or not all(
                _method_module(processor, name).startswith("transformers.")
                for name in ("__call__", "_merge_kwargs")) or
            not _can_defer_tokenization(getattr(processor, "tokenizer", None))):
        return processor(**inputs, **options)

    # The common setting keeps all media on their original tensor path.
    # Nested text options replace flat text options, including padding.
    kwargs = {**inputs, **options}
    common = getattr(schema[0], "_defaults", {}).get("common_kwargs")
    if "return_tensors" in keys:
        if inputs.get("return_tensors") != "pt" or common is not None:
            return processor(**inputs, **options)
        kwargs["common_kwargs"] = {
            "return_tensors": kwargs.pop("return_tensors")
        }
    elif not common or common.get("return_tensors") != "pt":
        return processor(**inputs, **options)
    text_kwargs: dict = {"return_tensors": None}
    if "padding" in kwargs:
        text_kwargs["padding"] = kwargs.pop("padding")
    features = processor(**kwargs, text_kwargs=text_kwargs)
    skip = getattr(features, "skip_tensor_conversion", None) or ()
    for key in ("input_ids", "attention_mask", "token_type_ids",
                "mm_token_type_ids"):
        if key in features and key not in skip:
            features[key] = _token_id_array(features[key])
    return features.convert_to_tensors("pt")


def _tokenize_text(tokenize: _typing.Callable, text: str | list[str],
                   **kwargs: Any) -> Any:
    """Pack one prompt and preserve the tokenizer's encoding metadata."""
    owner = getattr(tokenize, "__self__", tokenize)
    tokenizer = getattr(owner, "tokenizer", owner)
    prompt = text[0] if type(text) is list and len(text) == 1 else text
    supported = {
        "return_tensors", "add_special_tokens", "padding", "truncation",
        "max_length"
    }
    if (type(prompt) is not str or not prompt
            or kwargs.get("return_tensors") != "pt"
            or not kwargs.keys() <= supported
            or torch.get_default_device().type != "cpu"):
        return tokenize(text, **kwargs)

    # The library wrapper forwards both calls without changing options.
    if owner is not tokenizer and not all(
            _method_module(owner, name) == "tensorrt_llm.tokenizer.tokenizer"
            for name in ("__call__", "encode")):
        return tokenize(text, **kwargs)
    if not _can_defer_tokenization(tokenizer):
        return tokenize(text, **kwargs)
    fast = getattr(tokenizer, "is_fast", False) is True
    if tokenize is not owner:
        encode = getattr(type(owner), "encode", None)
        if not fast or getattr(tokenize, "__func__", None) is not encode:
            return tokenize(text, **kwargs)

    encoded = tokenize(text, **{**kwargs, "return_tensors": None})
    # Without a tensor request, the tokenizer drops the batch axis for a string.
    if isinstance(encoded, list):
        batch = [encoded] if type(text) is str else encoded
        if not batch or not batch[0]:
            return tokenize(text, **kwargs)
        return torch.tensor(np.asarray(batch, dtype=np.int64))
    for key, values in encoded.items():
        batch = [values] if type(text) is str else values
        if not batch or not batch[0]:
            return tokenize(text, **kwargs)
        # The fast backend supplies integer IDs. Python vocabularies can
        # contain other values that need the original converter.
        array = np.asarray(batch,
                           dtype=np.int64) if fast else _token_id_array(batch)
        if not isinstance(array, np.ndarray):
            return tokenize(text, **kwargs)
        encoded[key] = torch.tensor(array)
    return encoded


def _as_cpu_tensor(
        input_ids: Union[torch.Tensor, List[int], np.ndarray]) -> torch.Tensor:
    """Coerce input_ids to a CPU torch.Tensor without copying when possible."""
    input_ids_tensor = torch.as_tensor(_token_id_array(input_ids))
    if input_ids_tensor.device.type != "cpu":
        raise ValueError("prompt_token_ids must be CPU-resident when computing "
                         f"multimodal metadata, got {input_ids_tensor.device}.")
    return input_ids_tensor


def _compute_mm_masks(
    input_ids: torch.Tensor,
    vocab_size: Optional[int],
    mm_token_ids: Optional[torch.Tensor],
    mm_special_token_ids: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Compute MM masks in a single pass.

    Returns `(mm_mask, embed_mask, special_mask)` where:
      - `mm_mask[i]` is True iff position i is any MM token (embed slot OR special)
      - `embed_mask[i]` is True iff position i is an embed slot (specials excluded)
      - `special_mask[i]` is True iff position i is a special (None when
        `mm_special_token_ids` is not provided)

    At least one of `vocab_size` or `mm_token_ids` must be provided; if
    both, `mm_token_ids` takes precedence (matching legacy behavior).

    Example: `input_ids=[1, 5, 5, 6, 5, 7, 2]`,
    `mm_token_ids=[5]`, `mm_special_token_ids=[6, 7]` gives
    `embed_mask=[F, T, T, F, T, F, F]` and
    `mm_mask=[F, T, T, T, T, T, F]`.

    Each call performs at most two full-sequence `isin` scans — one for
    regular MM tokens and one for specials — and reuses them to derive all
    three masks. Callers that need multiple masks should share one invocation
    rather than recomputing predicates.
    """
    if mm_token_ids is None and vocab_size is None:
        raise ValueError(
            "Provide either mm_token_ids or vocab_size to compute multimodal masks"
        )
    if mm_token_ids is not None and vocab_size is not None:
        logger.debug(
            "Both mm_token_ids and vocab_size are provided, using mm_token_ids and ignoring vocab_size"
        )

    if mm_special_token_ids is not None:
        mm_special_token_ids = mm_special_token_ids.to(device=input_ids.device,
                                                       dtype=input_ids.dtype)
        special_mask = torch.isin(input_ids, mm_special_token_ids)
    else:
        special_mask = None

    if mm_token_ids is not None:
        mm_token_ids = mm_token_ids.to(device=input_ids.device,
                                       dtype=input_ids.dtype)
        if mm_token_ids.ndim != 1:
            raise ValueError("mm_token_ids must be a 1D tensor")
        embed_mask = torch.isin(input_ids, mm_token_ids)
    else:
        embed_mask = input_ids >= vocab_size

    if special_mask is not None:
        embed_mask &= ~special_mask

    mm_mask = embed_mask if special_mask is None else embed_mask | special_mask
    return mm_mask, embed_mask, special_mask


def _find_mm_token_start_pos_from_masks(
    mm_mask: torch.Tensor,
    special_mask: Optional[torch.Tensor],
    num_mm_tokens: List[int],
) -> Tuple[List[int], List[int]]:
    """Compute indices where each logical multimodal unit starts from precomputed masks.

    Args:
        mm_mask: Boolean tensor; True for multimodal tokens.
        special_mask: Optional boolean tensor for special MM tokens.
        num_mm_tokens: List of multimodal tokens per logical unit.

    Returns:
        start_positions: Indices where each logical MM unit starts.
        start_special_token_positions: Indices (within MM tokens) of special tokens.

    Example: if MM prompt positions are `[1, 2, 3, 4, 5]` and prompt
    positions `[3, 5]` are special, returns `start_positions=[1]` and
    `start_special_token_positions=[2, 4]`.
    """
    if not torch.any(mm_mask):
        return [], []

    mm_positions = torch.where(mm_mask)[0]

    if special_mask is not None:
        start_special_token_positions = torch.where(
            special_mask[mm_positions])[0].tolist()
    else:
        start_special_token_positions = []

    lengths_t = torch.tensor(num_mm_tokens)
    assert mm_positions.numel() == lengths_t.sum().item(), (
        f"Number of multimodal tokens ({mm_positions.numel()}) does not match "
        f"sum of per-unit lengths ({lengths_t.sum().item()}): "
        f"num_mm_tokens={num_mm_tokens}")

    offsets = torch.zeros(len(num_mm_tokens), dtype=torch.long)
    if len(num_mm_tokens) > 1:
        torch.cumsum(lengths_t[:-1], dim=0, out=offsets[1:])
    start_positions = mm_positions[offsets].tolist()

    return start_positions, start_special_token_positions


def _find_mm_token_runs_from_mask(
    mm_mask: torch.Tensor,
    num_mm_tokens: List[int],
) -> Tuple[List[int], List[int], List[int]]:
    """Compute flat exact prompt token runs for each logical multimodal item."""
    # CSR offsets: item i owns flat runs [offsets[i], offsets[i + 1]).
    item_run_cu_offsets = [0]
    if not torch.any(mm_mask):
        return item_run_cu_offsets, [], []

    mm_positions = torch.where(mm_mask)[0]
    lengths_t = torch.tensor(num_mm_tokens)
    assert mm_positions.numel() == lengths_t.sum().item(), (
        f"Number of multimodal tokens ({mm_positions.numel()}) does not match "
        f"sum of per-unit lengths ({lengths_t.sum().item()}): "
        f"num_mm_tokens={num_mm_tokens}")

    # Full-prompt start index for each emitted flat multimodal run.
    run_positions: List[int] = []
    # Token count for each emitted flat multimodal run.
    run_lengths: List[int] = []
    offset = 0
    for item_length in num_mm_tokens:
        item_positions = mm_positions[offset:offset + item_length].tolist()
        offset += item_length
        if len(item_positions) == 0:
            item_run_cu_offsets.append(len(run_positions))
            continue

        run_start = item_positions[0]
        previous_position = item_positions[0]
        run_length = 1
        for position in item_positions[1:]:
            if position == previous_position + 1:
                run_length += 1
            else:
                run_positions.append(run_start)
                run_lengths.append(run_length)
                run_start = position
                run_length = 1
            previous_position = position

        run_positions.append(run_start)
        run_lengths.append(run_length)
        item_run_cu_offsets.append(len(run_positions))

    return item_run_cu_offsets, run_positions, run_lengths


def _find_mm_embedding_lengths_from_masks(
    mm_mask: torch.Tensor,
    embed_mask: torch.Tensor,
    num_mm_tokens: List[int],
) -> List[int]:
    """Compute embedding-slot counts per logical multimodal item."""
    if not torch.any(mm_mask):
        return []

    mm_positions = torch.where(mm_mask)[0]
    lengths_t = torch.tensor(num_mm_tokens)
    assert mm_positions.numel() == lengths_t.sum().item(), (
        f"Number of multimodal tokens ({mm_positions.numel()}) does not match "
        f"sum of per-unit lengths ({lengths_t.sum().item()}): "
        f"num_mm_tokens={num_mm_tokens}")

    embedding_lengths: List[int] = []
    offset = 0
    for item_length in num_mm_tokens:
        item_positions = mm_positions[offset:offset + item_length]
        offset += item_length
        embedding_lengths.append(int(embed_mask[item_positions].sum().item()))

    return embedding_lengths


def validate_mm_inputs(prompt_token_ids: Union[torch.Tensor, List[int],
                                               np.ndarray],
                       mm_hashes: List[List[int]], start_positions: List[int],
                       num_mm_tokens: List[int]) -> None:
    """Validates multimodal inputs for consistency and correctness."""
    # Validate number of hashes matches number of chunks
    if len(mm_hashes) != len(num_mm_tokens):
        raise AssertionError(
            f"Number of hashes ({len(mm_hashes)}) does not match "
            f"number of multimodal chunks ({len(num_mm_tokens)})")

    # Validate number of start positions matches number of chunks
    if len(start_positions) != len(num_mm_tokens):
        raise AssertionError(
            f"Number of start positions ({len(start_positions)}) does not match "
            f"number of multimodal chunks ({len(num_mm_tokens)})")
    # Validate each chunk's position and length
    prompt_len = len(prompt_token_ids)
    # Verify start_positions are sorted
    if not all(start_positions[i] < start_positions[i + 1]
               for i in range(len(start_positions) - 1)):
        raise AssertionError(
            "start_positions must be sorted in ascending order")
    for chunk_idx, (start_pos,
                    chunk_len) in enumerate(zip(start_positions,
                                                num_mm_tokens)):
        if start_pos < 0:
            raise AssertionError(
                f"Invalid negative start position {start_pos} for chunk {chunk_idx}"
            )

        if start_pos + chunk_len > prompt_len:
            raise AssertionError(
                f"Multimodal chunk {chunk_idx} at position {start_pos} with length {chunk_len} "
                f"exceeds input sequence length {prompt_len}")

        # Check for overlap with next chunk
        if chunk_idx < len(start_positions) - 1:
            next_start = start_positions[chunk_idx + 1]
            if start_pos + chunk_len > next_start:
                raise AssertionError(
                    f"Multimodal chunk {chunk_idx} at position {start_pos} with length {chunk_len} "
                    f"overlaps with chunk {chunk_idx + 1} at position {next_start}"
                )
