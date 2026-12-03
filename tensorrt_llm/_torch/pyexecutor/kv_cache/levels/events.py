# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cache levels: the hardware and the precision of a cache level, beside the level index, in buffered KV events.

A KV event of the native manager names a cache level by its INDEX. With one precision per hardware the index
says what a consumer needs ("0 is the GPU, a higher index is below it"). With a low-precision GPU level the
index 1 is GPU memory too, and the host levels are 2 and 3: a consumer that reads "the block went 0 -> 1" as
"the block left the GPU" is wrong.

``annotate_events`` gives the buffered events of such a manager (``KVCacheManagerV2.get_latest_events``) the
names beside the index, without touching the native objects:

- a stored block:  ``cache_tier`` ("gpu", "host", "disk") and ``cache_precision`` ("high", "low") of its
  ``cache_level``;
- an update whose ``cache_level`` changed:  ``cache_tier`` and ``cache_precision`` as (old value, new value);
- the created event:  ``cache_tiers`` and ``cache_precisions``, one entry per cache level, beside
  ``num_blocks_per_cache_level``.

The result of ``annotate_events`` is a list of objects that answer every attribute of the native event (and of
its data) and the added ones, and whose classes carry the native class names (``KVCacheEvent``,
``KVCacheStoredData``, ...), so the event serializer and a consumer that dispatches on the type name work on
them unchanged. A manager without two precisions on one hardware never calls this: its events are the native
objects, as before.

The streaming publisher needs nothing: it never reports a level change (``StreamingEventSink``).
"""

from dataclasses import dataclass
from typing import List, Sequence


@dataclass(frozen=True)
class LevelNameDiff:
    """The name of the old and of the new cache level of an update (the shape of ``KVCacheEventDiff``)."""

    old_value: str
    new_value: str


class _Annotated:
    """A native object with more attributes: the added ones first, then everything the native object has."""

    __slots__ = ("_native", "_more")

    def __init__(self, native: object, **more: object) -> None:
        object.__setattr__(self, "_native", native)
        object.__setattr__(self, "_more", more)

    def __getattr__(self, name: str) -> object:
        more = object.__getattribute__(self, "_more")
        if name in more:
            return more[name]
        return getattr(object.__getattribute__(self, "_native"), name)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("a KV event is read-only")

    def __repr__(self) -> str:
        more = ", ".join(f"{name}={value!r}" for name, value in self._more.items())
        return f"{self._native!r} + ({more})"


_CLASSES: dict = {}


def _annotated(native: object, **more: object) -> object:
    """``native`` with ``more`` attributes, as an object whose class has the native class's name."""
    name = type(native).__name__
    cls = _CLASSES.get(name)
    if cls is None:
        cls = _CLASSES[name] = type(name, (_Annotated,), {"__slots__": ()})
    return cls(native, **more)


def _name(level: int, names: Sequence[str]) -> str:
    return names[level] if 0 <= level < len(names) else ""


def annotate_events(
    events: Sequence[object], tiers: Sequence[str], precisions: Sequence[str]
) -> List[object]:
    """The buffered events with the hardware and the precision beside every cache-level index.

    Args:
        events: What the event manager handed out (``KVCacheEvent`` objects).
        tiers: The hardware name of each cache level, in level order ("gpu", "gpu", "host", "host").
        precisions: The precision of each cache level, in level order ("high", "low", "high", "low").

    Returns:
        One object per event, in the same order. An event that names no level (removed blocks, an update of
        the priority only) is the native object itself.
    """
    annotated = []
    for event in events:
        data = event.data
        kind = type(data).__name__
        if kind == "KVCacheStoredData":
            blocks = [
                _annotated(
                    block,
                    cache_tier=_name(int(block.cache_level), tiers),
                    cache_precision=_name(int(block.cache_level), precisions),
                )
                for block in data.blocks
            ]
            data = _annotated(data, blocks=blocks)
        elif kind == "KVCacheUpdatedData" and data.cache_level is not None:
            old, new = int(data.cache_level.old_value), int(data.cache_level.new_value)
            data = _annotated(
                data,
                cache_tier=LevelNameDiff(_name(old, tiers), _name(new, tiers)),
                cache_precision=LevelNameDiff(_name(old, precisions), _name(new, precisions)),
            )
        elif kind == "KVCacheCreatedData":
            data = _annotated(data, cache_tiers=list(tiers), cache_precisions=list(precisions))
        else:
            annotated.append(event)
            continue
        annotated.append(_annotated(event, data=data))
    return annotated
