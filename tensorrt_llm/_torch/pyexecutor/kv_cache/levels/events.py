# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cache levels: the hardware and the precision of a cache level, beside the level index, in buffered KV events."""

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
    """The buffered events with the hardware and the precision beside every cache-level index."""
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
