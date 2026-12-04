# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The transition matrix of the cache levels: the native manager generates and validates it; Python reads it and
states the cells a method defines on top of the base default."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

from tensorrt_llm._torch.pyexecutor.kv_cache.levels.table import Conversion, HotPressure

_ARROW = "->"


class TransitionKind(str, Enum):
    """Who may move a page from one level to another."""

    FORBIDDEN = "forbidden"
    PRESSURE = "pressure"
    ALGORITHM = "algorithm"
    BOTH = "both"
    RETURN = "return"
    # Memory pressure, only for a page that carries the destination as its own pressure target.
    PAGE_PRESSURE = "page_pressure"

    @property
    def by_pressure(self) -> bool:
        return self in (TransitionKind.PRESSURE, TransitionKind.BOTH)

    @property
    def by_algorithm(self) -> bool:
        return self in (TransitionKind.ALGORITHM, TransitionKind.BOTH)


_KIND_LETTER = {
    TransitionKind.FORBIDDEN: "-",
    TransitionKind.PRESSURE: "P",
    TransitionKind.ALGORITHM: "A",
    TransitionKind.BOTH: "B",
    TransitionKind.RETURN: "R",
    TransitionKind.PAGE_PRESSURE: "T",
}
_OP_SHORT = {
    Conversion.COPY: "copy",
    Conversion.PACK: "pack",
    Conversion.UNPACK: "unpack",
    Conversion.ENCODE: "enc",
    Conversion.DECODE: "dec",
}
#: The native ``MigrationOp`` names as conversions (UNSUPPORTED: None).
_OP_OF_NATIVE = {
    "RAW_COPY": Conversion.COPY,
    "ENCODE_HIGH": Conversion.PACK,
    "DECODE_HIGH": Conversion.UNPACK,
    "ENCODE_LOW": Conversion.ENCODE,
    "DECODE_LOW": Conversion.DECODE,
}
_SHARED = (TransitionKind.PRESSURE, TransitionKind.ALGORITHM, TransitionKind.BOTH)


@dataclass(frozen=True)
class MatrixLevel:
    """One built cache level, as far as the matrix depends on it."""

    name: str  # "gpu.hi", "gpu.lo", "host.hi", ...
    hardware: str  # "gpu", "host", "disk", "remote"
    precision: str  # "hi" or "lo"
    read_in_place: bool = (
        False  # a GPU level below level 0 whose committed pages attention reads where they are
    )

    @property
    def is_device(self) -> bool:
        return self.hardware == "gpu"

    @property
    def is_high(self) -> bool:
        return self.precision == "hi"


@dataclass(frozen=True)
class Transition:
    """One entry of the matrix: who takes the hop and what it does to the bytes (None: no conversion)."""

    kind: TransitionKind
    op: Optional[Conversion]

    @property
    def short(self) -> str:
        """The cell of the printed table: ``P pack``, ``A enc``, ``R dec``, ``-``."""
        if self.kind is TransitionKind.FORBIDDEN:
            return "-"
        return f"{_KIND_LETTER[self.kind]} {_OP_SHORT[self.op]}"


@dataclass(frozen=True)
class TransitionMatrix:
    """Kind and conversion of every ordered pair of levels, as the native manager has it."""

    levels: Tuple[MatrixLevel, ...]
    entries: Tuple[Tuple[Transition, ...], ...]  # [from][to]
    precision_list: bool = True  # whether the native manager was given a precision list

    @property
    def names(self) -> Tuple[str, ...]:
        return tuple(level.name for level in self.levels)

    def __len__(self) -> int:
        return len(self.levels)

    def index(self, level: Union[int, str]) -> int:
        if isinstance(level, str):
            for position, spec in enumerate(self.levels):
                if spec.name == level:
                    return position
            raise KeyError(f"cache level {level!r} is not built; built levels: {list(self.names)}")
        return int(level)

    def has(self, name: str) -> bool:
        return any(spec.name == name for spec in self.levels)

    def at(self, src: Union[int, str], dst: Union[int, str]) -> Transition:
        return self.entries[self.index(src)][self.index(dst)]

    def kind(self, src: Union[int, str], dst: Union[int, str]) -> TransitionKind:
        return self.at(src, dst).kind

    def algorithm_may(self, src: Union[int, str], dst: Union[int, str]) -> bool:
        return self.kind(src, dst).by_algorithm

    def pressure_successor(self, src: Union[int, str]) -> Optional[int]:
        """The level the pages of ``src`` fall into under memory pressure; None: the level ends its chain."""
        for dst, entry in enumerate(self.entries[self.index(src)]):
            if entry.kind.by_pressure:
                return dst
        return None

    def pressure_chain(self, src: Union[int, str]) -> Tuple[int, ...]:
        """The levels below ``src`` that its pages fall through, in order."""
        chain: List[int] = []
        level = self.pressure_successor(src)
        while level is not None:
            chain.append(level)
            level = self.pressure_successor(level)
        return tuple(chain)

    def return_targets(self, src: Union[int, str]) -> Tuple[int, ...]:
        """Where a page of ``src`` returns: the plain-copy destination first, level 0 last."""
        source = self.index(src)
        row = self.entries[source]
        targets = [dst for dst, entry in enumerate(row) if entry.kind is TransitionKind.RETURN]
        return tuple(sorted(targets, key=lambda dst: (row[dst].op is not Conversion.COPY, -dst)))

    def successors(self) -> Tuple[Optional[int], ...]:
        return tuple(self.pressure_successor(level) for level in range(len(self.levels)))

    def rows(self) -> List[List[str]]:
        """One row per source level, ``.`` on the diagonal."""
        return [
            ["." if src == dst else entry.short for dst, entry in enumerate(row)]
            for src, row in enumerate(self.entries)
        ]

    def table(self) -> str:
        names = self.names
        width = max([len("from \\ to")] + [len(name) for name in names] + [8])
        lines = [" | ".join(text.ljust(width) for text in ["from \\ to", *names])]
        for name, row in zip(names, self.rows()):
            lines.append(" | ".join(text.ljust(width) for text in [name, *row]))
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """Plain data for the start-up record (``<trace>.rules.json``)."""
        names = self.names
        return {
            "levels": [
                {
                    "name": spec.name,
                    "hardware": spec.hardware,
                    "precision": spec.precision,
                    "read_in_place": spec.read_in_place,
                }
                for spec in self.levels
            ],
            "precision_list": self.precision_list,
            "table": self.rows(),
            "entries": {
                f"{names[src]}{_ARROW}{names[dst]}": {
                    "kind": entry.kind.value,
                    "op": None if entry.op is None else entry.op.value,
                }
                for src, row in enumerate(self.entries)
                for dst, entry in enumerate(row)
                if src != dst
            },
            "pressure_chains": [
                [names[src], *[names[level] for level in self.pressure_chain(src)], "drop"]
                for src in range(len(names))
            ],
            "returns": {
                names[src]: [names[dst] for dst in self.return_targets(src)]
                for src in range(1, len(names))
            },
            "rule": "defined_cells",
        }


# ---- the native manager's matrix ----

_TIER_HARDWARE = {"GPU_MEM": "gpu", "HOST_MEM": "host", "DISK": "disk", "REMOTE": "remote"}


def native_levels(native: object, names: Optional[Sequence[str]] = None) -> Tuple[MatrixLevel, ...]:
    """The levels of a built native manager: hardware from its tiers, precision from its precision list."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel, CachePrecision

    tiers = list(native.cache_tier_list)
    in_place = native.read_in_place_level
    in_place = None if in_place is None else int(in_place)
    levels, used = [], set()
    for position, tier in enumerate(tiers):
        hardware = _TIER_HARDWARE.get(
            getattr(tier, "name", str(tier)), str(getattr(tier, "name", tier)).lower()
        )
        low = position > 0 and native.cache_precision(CacheLevel(position)) == CachePrecision.LOW
        precision = "lo" if low else "hi"
        if names is not None and len(names) == len(tiers):
            name = str(names[position])
        else:
            name = f"{hardware}.{precision}"
            while name in used:  # two tiers of one hardware and precision (main's cold GPU tier)
                name = f"{hardware}{position}.{precision}"
        used.add(name)
        levels.append(MatrixLevel(name, hardware, precision, read_in_place=position == in_place))
    return tuple(levels)


def native_matrix(native: object, names: Optional[Sequence[str]] = None) -> TransitionMatrix:
    """The matrix of a built native manager (``transition_matrix()``), with the level names of its plan."""
    entries = tuple(
        tuple(
            Transition(TransitionKind(kind.name.lower()), _OP_OF_NATIVE.get(op.name))
            for kind, op in row
        )
        for row in native.transition_matrix()
    )
    return TransitionMatrix(
        levels=native_levels(native, names),
        entries=entries,
        precision_list=bool(getattr(native, "has_level_table", False)),
    )


# ---- the cells a method defines (handed to the native manager) ----


def level_specs(levels: Sequence[object]) -> Tuple[MatrixLevel, ...]:
    """The plan's ``LevelSpec`` list as matrix levels: a GPU level below level 0 is read in place."""
    return tuple(
        MatrixLevel(
            spec.name,
            spec.hardware.value,
            spec.precision.value,
            read_in_place=position > 0 and spec.hardware.value == "gpu",
        )
        for position, spec in enumerate(levels)
    )


def _conversion(levels: Sequence[MatrixLevel], src: int, dst: int) -> Optional[Conversion]:
    if src == dst:
        return Conversion.COPY
    if src == 0:
        return Conversion.PACK if levels[dst].is_high else Conversion.ENCODE
    if dst == 0:
        return Conversion.UNPACK if levels[src].is_high else Conversion.DECODE
    return Conversion.COPY if levels[src].precision == levels[dst].precision else None


def base_default_cells(
    levels: Sequence[MatrixLevel], precision_list: bool = True
) -> Dict[Tuple[int, int], TransitionKind]:
    """The cells of the native base default (B1 to B3 of ``levelTable.h``): pressure to the next deeper level of the
    same precision, a return to the shallowest level of the same precision a request reads, main's prefetch."""
    count = len(levels)
    cells: Dict[Tuple[int, int], TransitionKind] = {}
    in_place = next((level for level, spec in enumerate(levels) if spec.read_in_place), None)
    for src in range(count):
        if precision_list:
            deeper = next(
                (d for d in range(src + 1, count) if levels[d].precision == levels[src].precision),
                None,
            )
        else:
            deeper = src + 1 if src + 1 < count else None
        if deeper is not None:
            cells[(src, deeper)] = TransitionKind.PRESSURE
        if src == 0:
            continue
        if not precision_list or levels[src].is_high:
            cells[(src, 0)] = TransitionKind.RETURN
        elif in_place is not None and src != in_place:
            cells[(src, in_place)] = TransitionKind.RETURN
        for dst in range(1, src):
            if (
                not levels[src].is_device
                and not levels[dst].is_device
                and _conversion(levels, src, dst) is Conversion.COPY
            ):
                cells[(src, dst)] = TransitionKind.ALGORITHM
    return cells


def plan_kinds(
    levels: Sequence[MatrixLevel], cells: Sequence[Tuple[Tuple[str, str], str]]
) -> Dict[Tuple[int, int], TransitionKind]:
    """The kinds the native manager builds from the base default and ``cells`` (in order): a cell that adds memory
    pressure to an algorithm cell (or the other way round) makes it BOTH, a pressure cell moves its row's
    successor. Cells that name a level that is not built are left out; the native manager validates the rest."""
    index = {spec.name: position for position, spec in enumerate(levels)}
    defined = base_default_cells(levels)
    for (src_name, dst_name), kind in cells:
        kind = TransitionKind(str(getattr(kind, "value", kind)).strip().lower())
        if src_name not in index or dst_name not in index:
            continue
        key = (index[src_name], index[dst_name])
        before = defined.get(key)
        if before in _SHARED and kind in _SHARED and before is not kind:
            kind = TransitionKind.BOTH
        if kind.by_pressure:
            for other in [p for p, k in defined.items() if p[0] == key[0] and k.by_pressure]:
                if other != key:
                    if defined[other] is TransitionKind.BOTH:
                        defined[other] = TransitionKind.ALGORITHM
                    else:
                        del defined[other]
        defined[key] = kind
    return defined


def native_cells(
    levels: Sequence[MatrixLevel], cells: Sequence[Tuple[Tuple[str, str], str]]
) -> list:
    """``KVCacheManagerConfig.transition_cells``: every cell of ``plan_kinds`` that is not the base default's."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import TransitionKind as NativeKind

    base, kinds = base_default_cells(levels), plan_kinds(levels, cells)
    count = len(levels)
    forbidden = TransitionKind.FORBIDDEN
    return [
        (src, dst, getattr(NativeKind, kinds.get((src, dst), forbidden).name))
        for src in range(count)
        for dst in range(count)
        if src != dst and kinds.get((src, dst), forbidden) is not base.get((src, dst), forbidden)
    ]


def pressure_successor_of(
    kinds: Mapping[Tuple[int, int], TransitionKind], src: int
) -> Optional[int]:
    found = [dst for (row, dst), kind in kinds.items() if row == src and kind.by_pressure]
    return min(found) if found else None


def unread_return_cells(
    levels: Sequence[MatrixLevel], cells: Sequence[Tuple[Tuple[str, str], str]]
) -> list:
    """The return cells a manager with a layer group that is not read in the low GPU level needs when memory pressure
    sends level-0 pages into that level: such a page falls past it and comes back from the low levels below the GPU
    to level 0. Empty when level 0 does not fall into the low GPU level or the cells are there."""
    in_place = next((level for level, spec in enumerate(levels) if spec.read_in_place), None)
    kinds = plan_kinds(levels, cells)
    if in_place is None or pressure_successor_of(kinds, 0) != in_place:
        return []
    if any(
        kind is TransitionKind.PAGE_PRESSURE and src == 0 and levels[dst].is_high
        for (src, dst), kind in kinds.items()
    ):
        # They leave the GPU unquantized along that cell instead (StorageManager::pressureTarget).
        return []
    return [
        ((spec.name, levels[0].name), TransitionKind.RETURN.value)
        for level, spec in enumerate(levels)
        if level
        and not spec.is_high
        and not spec.is_device
        and kinds.get((level, 0), TransitionKind.FORBIDDEN) is TransitionKind.FORBIDDEN
    ]


#: The cell of the built-in algorithm, for a plan built without its class (``FirstLastNPolicy.requires_transfers``).
BUILT_IN_POLICY_CELLS = {
    "first_last_n": {("gpu.hi", "gpu.lo"): "algorithm"},
}


def _pair(pair: Union[str, Tuple[str, str]]) -> Tuple[str, str]:
    if isinstance(pair, str):
        src, arrow, dst = pair.partition(_ARROW)
        if not arrow:
            raise ValueError(
                f"a transition cell {pair!r} is not written as '<from level>->{'<to level>'}'."
            )
        return src.strip(), dst.strip()
    return str(pair[0]), str(pair[1])


def method_cells(
    levels: Sequence[MatrixLevel],
    hot_pressure: Union[HotPressure, str],
    policy: Optional[str] = None,
    policy_cells: Optional[Mapping[Union[str, Tuple[str, str]], str]] = None,
) -> List[Tuple[Tuple[str, str], str]]:
    """The cells a configured method writes on top of the base default."""
    preference = HotPressure(getattr(hot_pressure, "value", hot_pressure))
    names = [spec.name for spec in levels]
    low = [level for level, spec in enumerate(levels) if level and not spec.is_high]
    high_below = any(spec.is_high for spec in levels[1:])
    in_place = next((level for level, spec in enumerate(levels) if spec.read_in_place), None)
    cells: List[Tuple[Tuple[str, str], str]] = []
    quantize_into = None
    low_below_gpu = [level for level in low if not levels[level].is_device]
    if preference is HotPressure.DEMOTE_FIRST and low:
        quantize_into = low[0]
    elif low_below_gpu and not high_below:
        # What leaves level 0 can only be stored in low precision.
        quantize_into = low_below_gpu[0] if in_place is None else in_place
    if quantize_into is not None:
        cells.append(((names[0], names[quantize_into]), TransitionKind.PRESSURE.value))
    if low and in_place is None:
        for level in low:
            cells.append(((names[level], names[0]), TransitionKind.RETURN.value))
    declared = list(BUILT_IN_POLICY_CELLS.get(policy or "", {}).items()) + [
        (_pair(pair), kind) for pair, kind in (policy_cells or {}).items()
    ]
    for pair, kind in declared:
        if pair[0] in names and pair[1] in names:
            cells.append((pair, str(getattr(kind, "value", kind))))
    return cells
