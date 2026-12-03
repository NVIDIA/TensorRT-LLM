# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The transition matrix of the cache levels of KV cache manager v2.

One matrix per manager. For every ordered pair of cache levels it says who may take that hop and what the
hop does to the bytes of a page:

- ``PRESSURE``: memory pressure takes it (the level's one pressure successor);
- ``ALGORITHM``: only an algorithm takes it, on purpose, through ``LevelApi.transfer`` (or main's prefetch);
- ``BOTH``: memory pressure takes it, and an algorithm may take it too;
- ``RETURN``: a request that needs a page back takes it;
- ``FORBIDDEN``: nobody takes it.

Every entry is a DIRECT transfer: one conversion, one copy, never through a third level (host.lo -> gpu.lo
is a plain copy of its own, host.hi -> gpu.hi a lossless unpack of its own).

The matrix is generated from the level list and the user's rules (``generate_transition_matrix``: rules G1
to G5 and V1 to V5 of the design note), is the same for every life cycle, and names no model and no mode: a
mode is a level list plus a pressure preference. What differs between life cycles is derived from it
(``life_cycle_holds``, ``pressure_target``, ``return_level``): which levels a life cycle holds slots in,
where its pages fall, where they come back to.

This module imports the standard library and ``level_mix`` (also standard library only), so a matrix can be
generated and tested without a GPU. Until the native manager owns the same object, the matrix drives what
the native manager is given (the pressure successor of every level, the layer groups that hold no slots at
a level) and is compared with the built manager (``native_differences``).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Collection, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from .level_mix import Conversion, HotPressure

#: ``successor`` entry: the base default decides this level.
GENERATED = "generated"

#: The ONE rule of a manager's matrix (the native manager has the same one and no other).
#:
#: ``"defined_cells"`` (the owner's model of 2026-12-02): a cell can be taken exactly when a behaviour DEFINES
#: it. The base default (the base policy class = today's engine) defines, for whatever levels are built: memory
#: pressure to the next deeper level of the page's OWN precision, the return to the shallowest level of its own
#: precision where a request can read it (level 0 for high precision, the read-in-place GPU level for low
#: precision), and main's prefetch between two levels below the GPU of one precision. It never changes a
#: precision. Every other cell is written by the configured method (the mode and its policy class); a cell
#: nobody defines is FORBIDDEN, which here means "not defined". A low-precision GPU level that no behaviour
#: fills is a start-up error. Between the two GPU levels the base default defines no cell: a page moves there
#: only through a cell a method defines, and that cell may have any kind the method declares (pressure, a
#: page's own pressure target, both, return, algorithm): a method that follows the pressure machinery to choose
#: its pages (cold page without re-quantization: gpu.hi -> gpu.lo under pressure, and no cell from a
#: low-precision level back into gpu.hi) is an algorithm like any other.
#:
#: The first design's rule (``"generated"``: every convertible pair got a kind from the level list alone) is
#: gone, here and natively.
MATRIX_RULE = "defined_cells"
RULES = ("defined_cells",)

_ARROW = "->"
_RULES = "kv_cache_config.level_mix.rules.transitions"


class TransitionKind(str, Enum):
    """Who may move a page from one level to another."""

    FORBIDDEN = "forbidden"
    PRESSURE = "pressure"
    ALGORITHM = "algorithm"
    BOTH = "both"
    RETURN = "return"
    # Memory pressure takes it, but only for a page that carries the destination as its own pressure target (a
    # method writes it on the page between two steps: LevelApi.set_pressure_target). Every other page of the
    # row takes the row's PRESSURE / BOTH cell, which the row must also have. Not ``by_pressure``: it is never
    # the pressure successor of its row.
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
_OP_WORDS = {
    Conversion.COPY: "plain copy",
    Conversion.PACK: "lossless pack",
    Conversion.UNPACK: "lossless unpack",
    Conversion.ENCODE: "encode to low precision",
    Conversion.DECODE: "decode from low precision",
}
#: Native ``MigrationOp`` member name of each conversion.
NATIVE_OP_NAME = {
    Conversion.COPY: "RAW_COPY",
    Conversion.PACK: "ENCODE_HIGH",
    Conversion.UNPACK: "DECODE_HIGH",
    Conversion.ENCODE: "ENCODE_LOW",
    Conversion.DECODE: "DECODE_LOW",
}


@dataclass(frozen=True)
class MatrixLevel:
    """One built cache level, as far as the matrix depends on it."""

    name: str  # "gpu.hi", "gpu.lo", "host.hi", ...
    hardware: str  # "gpu", "host", "disk", "remote"
    precision: str  # "hi" or "lo"
    # A GPU level below level 0 whose committed pages attention reads where they are.
    read_in_place: bool = False

    @property
    def is_device(self) -> bool:
        """Whether the level is GPU memory (level 0 and the GPU levels below it: the device group)."""
        return self.hardware == "gpu"

    @property
    def is_high(self) -> bool:
        return self.precision == "hi"


def matrix_level(name: str, read_in_place: Optional[bool] = None) -> MatrixLevel:
    """A level from its name; a GPU level below ``gpu.hi`` is read in place unless told otherwise (the level
    plan builds such a level only with a reader)."""
    hardware, _, precision = str(name).partition(".")
    if not hardware or precision not in ("hi", "lo"):
        raise ValueError(f"cache level name {name!r} is not <hardware>.hi or <hardware>.lo.")
    if read_in_place is None:
        read_in_place = hardware == "gpu" and precision == "lo"
    return MatrixLevel(str(name), hardware, precision, bool(read_in_place))


@dataclass(frozen=True)
class Transition:
    """One entry of the matrix."""

    kind: TransitionKind
    # What the hop does to the bytes; None where the two levels cannot be converted into each other. A
    # FORBIDDEN entry keeps the conversion its pair would have (the user or a policy forbade the pair).
    op: Optional[Conversion]

    @property
    def short(self) -> str:
        """The cell of the printed table: ``P pack``, ``A enc``, ``R dec``, ``-``."""
        if self.kind is TransitionKind.FORBIDDEN:
            return "-"
        return f"{_KIND_LETTER[self.kind]} {_OP_SHORT[self.op]}"


@dataclass(frozen=True)
class TransitionMatrix:
    """Kind and conversion of every ordered pair of levels. Read-only and hashable."""

    levels: Tuple[MatrixLevel, ...]
    entries: Tuple[Tuple[Transition, ...], ...]  # [from][to]
    # Whether the levels carry a precision each (a precision list is given to the native manager). Without
    # one (main's tier lists) every level below level 0 has one label and pressure takes the next level.
    precision_list: bool = True
    hot_pressure: str = HotPressure.KEEP_PRECISION.value
    # The entries the user's rules or a policy class set, as (from, to, kind) names; the rest is the base default
    # and the method's cells.
    overrides: Tuple[Tuple[str, str, str], ...] = ()
    # The pressure successors the user's ``pressure_order`` set, as (level, successor or None).
    successor_overrides: Tuple[Tuple[int, Optional[int]], ...] = ()
    # The rule the matrix was built by: always MATRIX_RULE (kept in the start-up record).
    rule: str = MATRIX_RULE

    # ---- lookup ----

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
        """The entry of a pair; a level to itself is ``(FORBIDDEN, copy)``."""
        return self.entries[self.index(src)][self.index(dst)]

    def kind(self, src: Union[int, str], dst: Union[int, str]) -> TransitionKind:
        return self.at(src, dst).kind

    def op(self, src: Union[int, str], dst: Union[int, str]) -> Optional[Conversion]:
        return self.at(src, dst).op

    def algorithm_may(self, src: Union[int, str], dst: Union[int, str]) -> bool:
        """Whether an algorithm may move a page along this pair (``ALGORITHM`` or ``BOTH``)."""
        return self.kind(src, dst).by_algorithm

    def pressure_successor(self, src: Union[int, str]) -> Optional[int]:
        """The level the pages of ``src`` fall into under memory pressure; None = they are dropped when
        nobody holds them (the level ends its chain)."""
        row = self.entries[self.index(src)]
        for dst, entry in enumerate(row):
            if entry.kind.by_pressure:
                return dst
        return None

    def pressure_chain(self, src: Union[int, str]) -> Tuple[int, ...]:
        """The levels below ``src`` that its pages fall through, in order (without ``src``)."""
        chain: List[int] = []
        level = self.pressure_successor(src)
        while level is not None:
            chain.append(level)
            level = self.pressure_successor(level)
        return tuple(chain)

    def return_targets(self, src: Union[int, str]) -> Tuple[int, ...]:
        """Where a page of ``src`` goes when a request needs it: the plain-copy destination first (the
        read-in-place level for a low-precision page), level 0 last."""
        source = self.index(src)
        targets = [dst for dst, entry in enumerate(self.entries[source]) if entry.kind is TransitionKind.RETURN]
        return tuple(sorted(targets, key=lambda dst: (self.entries[source][dst].op is not Conversion.COPY, -dst)))

    def algorithm_targets(self, src: Union[int, str]) -> Tuple[int, ...]:
        source = self.index(src)
        return tuple(dst for dst, entry in enumerate(self.entries[source]) if entry.kind.by_algorithm)

    def successors(self) -> Tuple[Optional[int], ...]:
        """The pressure successor of every level (what the native manager's route list is built from)."""
        return tuple(self.pressure_successor(level) for level in range(len(self.levels)))

    # ---- output ----

    def rows(self) -> List[List[str]]:
        """The table as printed in the design note: one row per source level, ``.`` on the diagonal."""
        return [
            ["." if src == dst else entry.short for dst, entry in enumerate(row)]
            for src, row in enumerate(self.entries)
        ]

    def table(self) -> str:
        """The matrix as a text table (rows = from, columns = to)."""
        names = self.names
        width = max([len("from \\ to")] + [len(name) for name in names] + [8])
        lines = [" | ".join(text.ljust(width) for text in ["from \\ to", *names])]
        for name, row in zip(names, self.rows()):
            lines.append(" | ".join(text.ljust(width) for text in [name, *row]))
        return "\n".join(lines)

    def pairs(self) -> Dict[str, str]:
        """``{"gpu.hi->gpu.lo": "A enc", ...}`` for every pair that is not forbidden."""
        names = self.names
        return {
            f"{names[src]}{_ARROW}{names[dst]}": entry.short
            for src, row in enumerate(self.entries)
            for dst, entry in enumerate(row)
            if src != dst and entry.kind is not TransitionKind.FORBIDDEN
        }

    def describe(self) -> List[str]:
        """One sentence of plain words per level, for the start-up log."""
        names = self.names
        lines = []
        for src, spec in enumerate(self.levels):
            row = self.entries[src]

            def hop(dst: int) -> str:
                return f"{names[dst]} ({_OP_WORDS[row[dst].op]})"

            what = f"{'GPU' if spec.is_device else spec.hardware}, {'high' if spec.is_high else 'low'} precision"
            if src == 0:
                what += "; new tokens are written here"
            elif spec.read_in_place:
                what += "; attention reads its pages where they are"
            successor = self.pressure_successor(src)
            if successor is None:
                pressure = "under memory pressure a page nobody holds is dropped and a held page stays"
            else:
                also = " (an algorithm may also ask for this move)" if row[successor].kind is TransitionKind.BOTH else ""
                pressure = f"under memory pressure its pages go to {hop(successor)}{also}"
            parts = [pressure]
            returns = self.return_targets(src)
            if returns:
                parts.append(
                    "a page a request needs returns to " + ", else ".join(hop(dst) for dst in returns)
                )
            marked = [dst for dst, entry in enumerate(row) if entry.kind is TransitionKind.PAGE_PRESSURE]
            if marked:
                parts.append(
                    "a page that carries one of these levels as its own pressure target goes there instead: "
                    + ", ".join(hop(dst) for dst in marked)
                )
            algorithm = [dst for dst in self.algorithm_targets(src) if row[dst].kind is TransitionKind.ALGORITHM]
            if algorithm:
                parts.append("an algorithm may move pages to " + ", ".join(hop(dst) for dst in algorithm))
            forbidden = [
                names[dst] for dst, entry in enumerate(row) if dst != src and entry.kind is TransitionKind.FORBIDDEN
            ]
            if forbidden:
                # A layer group that holds no slots at a level passes that level by on its way down, so its
                # pages can still reach a level this row has no cell to (the rules per layer group say where).
                parts.append("no cell is defined from here to " + ", ".join(forbidden))
            lines.append(f"{spec.name} ({what}): " + "; ".join(parts) + ".")
        return lines

    def to_dict(self) -> dict:
        """Plain data for the level-mix start-up record (``<trace>.rules.json``) and the tests."""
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
            "hot_pressure": self.hot_pressure,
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
            "returns": {names[src]: [names[dst] for dst in self.return_targets(src)] for src in range(1, len(names))},
            "overrides": [list(entry) for entry in self.overrides],
            "pressure_order_overrides": [
                [names[level], None if successor is None else names[successor]]
                for level, successor in self.successor_overrides
            ],
            "rule": self.rule,
        }


# ---- generation (G1 to G5) -------------------------------------------------------------------------------------


def _conversion(levels: Sequence[MatrixLevel], src: int, dst: int) -> Optional[Conversion]:
    """G1: what one direct hop does to the bytes. Level 0 holds the pools attention writes; every other
    level holds one blob per page, of its precision."""
    if src == dst:
        return Conversion.COPY
    if src == 0:
        return Conversion.PACK if levels[dst].is_high else Conversion.ENCODE
    if dst == 0:
        return Conversion.UNPACK if levels[src].is_high else Conversion.DECODE
    return Conversion.COPY if levels[src].precision == levels[dst].precision else None


def parse_pair(pair: Union[str, Tuple[str, str]]) -> Tuple[str, str]:
    """``"gpu.hi->host.lo"`` (or a pair of names) as ``(from, to)``."""
    if isinstance(pair, str):
        src, arrow, dst = pair.partition(_ARROW)
        if not arrow:
            raise ValueError(f"{_RULES} has the key {pair!r}; write it as '<from level>->{'<to level>'}'.")
        src, dst = src.strip(), dst.strip()
    else:
        src, dst = pair
    for name in (src, dst):
        matrix_level(name)  # raises for a name that is not a level name
    if src == dst:
        raise ValueError(f"{_RULES} has {src}->{dst}: from and to must differ.")
    return str(src), str(dst)


def _parse_kind(pair: str, kind: Union[str, TransitionKind]) -> TransitionKind:
    try:
        return TransitionKind(kind.value if isinstance(kind, TransitionKind) else str(kind).strip().lower())
    except ValueError:
        raise ValueError(
            # A page-pressure cell is a method's declaration, not a user rule: the kinds a rule may name.
            f"{_RULES}[{pair!r}] = {kind!r} is not one of "
            f"{[member.value for member in TransitionKind if member is not TransitionKind.PAGE_PRESSURE]}."
        ) from None


def check_level_list(levels: Sequence[MatrixLevel], precision_list: bool) -> None:
    """V1: the level list is one the manager can build."""
    if not levels:
        raise ValueError("a transition matrix needs at least cache level 0.")
    if not (levels[0].is_device and levels[0].is_high):
        raise ValueError(
            f"cache level 0 is {levels[0].name}, but it must be the high-precision GPU level: new tokens are "
            "written there."
        )
    names = [level.name for level in levels]
    if len(set(names)) != len(names):
        raise ValueError(f"the cache level list {names} names a level twice.")
    for position, level in enumerate(levels):
        if level.read_in_place and (position == 0 or not level.is_device):
            raise ValueError(f"only a GPU level below level 0 can be read in place, not {level.name}.")
    if not precision_list:
        return
    seen: List[str] = []
    for position, level in enumerate(levels):
        if seen and seen[-1] == level.hardware:
            previous = levels[position - 1]
            if not (previous.is_high and not level.is_high):
                raise ValueError(
                    f"the cache levels {previous.name}, {level.name} are not one high-precision level followed "
                    "by one low-precision level: a hardware tier holds at most one level of each precision, "
                    "the high one first."
                )
            if position >= 2 and levels[position - 2].hardware == level.hardware:
                raise ValueError(f"the hardware tier of {level.name} has more than two cache levels.")
        elif level.hardware in seen:
            raise ValueError(f"the cache levels of {level.hardware} are not next to each other in {names}.")
        else:
            seen.append(level.hardware)


def generate_transition_matrix(
    levels: Sequence[Union[MatrixLevel, str]],
    *,
    precision_list: bool = True,
    hot_pressure: Union[HotPressure, str] = HotPressure.KEEP_PRECISION,
    successor: Optional[Sequence[Union[int, str, None]]] = None,
    transitions: Optional[Mapping[Union[str, Tuple[str, str]], Union[str, TransitionKind]]] = None,
    rule: str = MATRIX_RULE,
    cells: Optional[Iterable[Tuple[Union[str, Tuple[str, str]], Union[str, TransitionKind]]]] = None,
) -> TransitionMatrix:
    """Generate and validate the matrix of a level list.

    The matrix is the base default (``base_default_cells``) plus ``cells``, the cells the configured method
    defines (``method_cells``), plus the user's rules. ``hot_pressure`` is recorded and generates nothing (a
    method that lets pressure lower a precision says so with a cell). ``rule`` is accepted for callers written
    when there were two rules; its one value is ``"defined_cells"``.

    Args:
        levels: The built levels in cache-level order (level 0 first), as :class:`MatrixLevel` or as names.
        precision_list: Whether every level has its own precision (a precision list is handed to the native
            manager). False for main's tier lists: pressure then takes the next level and every level
            returns to level 0.
        hot_pressure: Where level 0 sends pages when both precisions exist below it.
        successor: Per level, the user's pressure route (``rules.pressure_order``): :data:`GENERATED`, None
            (pages are dropped), or the deeper level (index or name). Omitted = all generated.
        transitions: The user's ``rules.transitions`` and the entries a policy class asks for: pair ->
            kind. A pair that names a level that is not built is dropped.

    Raises:
        ValueError: The level list, a route or an override breaks a rule (V1 to V5); the message names the
            level or the pair.
    """
    specs = tuple(level if isinstance(level, MatrixLevel) else matrix_level(level) for level in levels)
    check_level_list(specs, precision_list)
    count = len(specs)
    names = [spec.name for spec in specs]
    index = {name: position for position, name in enumerate(names)}
    try:
        preference = HotPressure(hot_pressure.value if isinstance(hot_pressure, HotPressure) else hot_pressure)
    except ValueError:
        raise ValueError(
            f"kv_cache_config.level_mix.rules.hot_pressure={hot_pressure!r} is not one of "
            f"{[member.value for member in HotPressure]}."
        ) from None
    ops = [[_conversion(specs, src, dst) for dst in range(count)] for src in range(count)]
    if rule not in RULES:
        raise ValueError(
            f"the transition matrix rule {rule!r} is gone: a cell exists only when a behaviour defines it "
            f"(the one rule is {MATRIX_RULE!r})."
        )
    # The base default, then the cells of the method.
    defined: Dict[Tuple[int, int], TransitionKind] = base_default_cells(specs, precision_list)
    for pair, kind in _cell_list(cells):
        src_name, dst_name = parse_pair(pair)
        kind = _parse_kind(f"{src_name}{_ARROW}{dst_name}", kind)
        if src_name not in index or dst_name not in index:
            continue
        key = (index[src_name], index[dst_name])
        if ops[key[0]][key[1]] is None:
            raise ValueError(
                f"{src_name}{_ARROW}{dst_name} cannot be defined: the conversion between a "
                f"{specs[key[0]].precision}-precision level and a {specs[key[1]].precision}-precision level "
                "below cache level 0 does not exist yet."
            )
        before = defined.get(key)
        # An algorithm that declares a cell memory pressure uses may take it too (and the other way round).
        shared = (TransitionKind.PRESSURE, TransitionKind.ALGORITHM, TransitionKind.BOTH)
        if before in shared and kind in shared and before is not kind:
            kind = TransitionKind.BOTH
        if kind.by_pressure:  # a method's pressure cell replaces the base default's of that row
            for other in [pair for pair, value in defined.items() if pair[0] == key[0] and value.by_pressure]:
                if other != key:
                    if defined[other] is TransitionKind.BOTH:
                        defined[other] = TransitionKind.ALGORITHM
                    else:
                        del defined[other]
        defined[key] = kind

    # The pressure cells that were defined, then the user's pressure_order.
    successors: List[Optional[int]] = [
        next((dst for dst in range(count) if defined.get((src, dst), TransitionKind.FORBIDDEN).by_pressure), None)
        for src in range(count)
    ]
    successor_overrides: List[Tuple[int, Optional[int]]] = []
    if successor is not None:
        if len(successor) != count:
            raise ValueError(f"the pressure route list has {len(successor)} entries for {count} cache levels.")
        for src, wanted in enumerate(successor):
            if isinstance(wanted, str) and wanted == GENERATED:
                continue
            if wanted is not None:
                wanted = index[wanted] if isinstance(wanted, str) else int(wanted)
                if not src < wanted < count or ops[src][wanted] is None:
                    raise ValueError(
                        f"the pressure route of {names[src]} names {names[wanted] if 0 <= wanted < count else wanted}: "
                        "pages under pressure move only to a colder level they can be converted into."
                    )
            successors[src] = wanted
            successor_overrides.append((src, wanted))

    # G4: the overrides. One that makes a pair PRESSURE / BOTH makes it the successor of its row.
    wanted_kinds: Dict[Tuple[int, int], TransitionKind] = {}
    applied: List[Tuple[str, str, str]] = []
    for pair, kind in (transitions or {}).items():
        src_name, dst_name = parse_pair(pair)
        label = f"{src_name}{_ARROW}{dst_name}"
        kind = _parse_kind(label, kind)
        if src_name not in index or dst_name not in index:
            continue  # a level that is not built
        src, dst = index[src_name], index[dst_name]
        if (src, dst) in wanted_kinds and wanted_kinds[(src, dst)] is not kind:
            raise ValueError(f"{_RULES} sets {label} twice, to {wanted_kinds[(src, dst)].value} and to {kind.value}.")
        wanted_kinds[(src, dst)] = kind
        applied.append((src_name, dst_name, kind.value))
    for src in range(count):
        pressure = [dst for (row, dst), kind in wanted_kinds.items() if row == src and kind.by_pressure]
        if len(pressure) > 1:
            raise ValueError(
                f"{_RULES} gives {names[src]} more than one pressure entry "
                f"({', '.join(names[dst] for dst in pressure)}): a level has one pressure successor."
            )
        user_route = dict(successor_overrides).get(src, GENERATED)
        if pressure:
            dst = pressure[0]
            if dst <= src:
                raise ValueError(
                    f"{_RULES}[{names[src] + _ARROW + names[dst]!r}] cannot be a pressure entry: pages under "
                    "pressure only fall to a colder level."
                )
            if user_route is not GENERATED and user_route != dst:
                route = "drop" if user_route is None else names[user_route]
                raise ValueError(
                    f"{_RULES} makes {names[src]}{_ARROW}{names[dst]} the pressure entry of {names[src]}, but "
                    f"rules.pressure_order[{names[src]!r}] names {route}; write one of the two."
                )
            successors[src] = dst
        else:
            generated = successors[src]
            removed = wanted_kinds.get((src, generated)) if generated is not None else None
            if removed is not None and not removed.by_pressure:
                raise ValueError(
                    f"{_RULES} makes {names[src]}{_ARROW}{names[generated]} {removed.value}, but it is where the "
                    f"pages of {names[src]} go under memory pressure; give {names[src]} another pressure entry, "
                    f"or write rules.pressure_order[{names[src]!r}] = ['drop'] if its pages are meant to be dropped."
                )

    # The defined cells, then the overrides that are not pressure entries (those were taken by the successor
    # above).
    entries: List[List[Transition]] = []
    for src in range(count):
        row = []
        for dst in range(count):
            op = ops[src][dst]
            if src == dst:
                row.append(Transition(TransitionKind.FORBIDDEN, op))
                continue
            kind = defined.get((src, dst), TransitionKind.FORBIDDEN)
            if kind.by_pressure and dst != successors[src]:  # the user's pressure_order took the row
                kind = TransitionKind.ALGORITHM if kind is TransitionKind.BOTH else TransitionKind.FORBIDDEN
            elif dst == successors[src] and not kind.by_pressure:
                kind = TransitionKind.BOTH if kind is TransitionKind.ALGORITHM else TransitionKind.PRESSURE
            wanted = wanted_kinds.get((src, dst))
            if wanted is not None:
                kind = wanted
            row.append(Transition(kind, op))
        entries.append(row)
    matrix = TransitionMatrix(
        levels=specs,
        entries=tuple(tuple(row) for row in entries),
        precision_list=bool(precision_list),
        hot_pressure=preference.value,
        overrides=tuple(applied),
        successor_overrides=tuple(successor_overrides),
        rule=rule,
    )
    validate_transition_matrix(matrix)
    return matrix


def _cell_list(cells: object) -> List[Tuple[object, object]]:
    """Cells as an ordered list of (pair, kind): a mapping or a sequence of pairs."""
    if cells is None:
        return []
    return list(cells.items()) if isinstance(cells, Mapping) else list(cells)


def base_default_cells(levels: Sequence[MatrixLevel], precision_list: bool) -> Dict[Tuple[int, int], TransitionKind]:
    """The cells the base default (today's engine, the base policy class) defines for a level list. It never
    changes a precision.

    - Memory pressure: to the next deeper level of the level's own precision (without a precision list, main's
      tier lists: to the next level).
    - Return: a high-precision level to level 0; a low-precision level to the low-precision GPU level that
      is read in place, when one is built (without a precision list: every level to level 0, as on main).
    - Main's prefetch: a level below the GPU into a warmer level below the GPU of the same precision.
    """
    count = len(levels)
    cells: Dict[Tuple[int, int], TransitionKind] = {}
    in_place = next((level for level, spec in enumerate(levels) if spec.read_in_place), None)
    for src in range(count):
        if precision_list:
            deeper = next(
                (dst for dst in range(src + 1, count) if levels[dst].precision == levels[src].precision), None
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
            if not levels[src].is_device and not levels[dst].is_device and _conversion(levels, src, dst) is Conversion.COPY:
                cells[(src, dst)] = TransitionKind.ALGORITHM
    return cells


#: The cell the two built-in algorithms define, for a plan that is built without their classes at hand
#: (``FirstLastNPolicy.requires_transfers``, ``LeastRecentlySelectedPolicy.requires_transfers``).
BUILT_IN_POLICY_CELLS = {
    "first_last_n": {("gpu.hi", "gpu.lo"): "algorithm"},
    "least_recently_selected": {("gpu.hi", "gpu.lo"): "algorithm"},
}


def method_cells(
    levels: Sequence[MatrixLevel],
    hot_pressure: Union[HotPressure, str],
    policy: Optional[str] = None,
    policy_cells: Optional[Mapping[Union[str, Tuple[str, str]], str]] = None,
    unread_life_cycles: bool = False,
) -> List[Tuple[Tuple[str, str], str]]:
    """The cells a configured method writes on top of the base default.

    - Cold page offloading (no low GPU level, and no high-precision level below the GPU: what leaves the GPU
      is quantized): memory pressure quantizes a level-0 page into the first low-precision level below the
      GPU, and a low page returns to level 0 decoded.
    - A method that moves blocks by transfer (a low GPU level, no "demote first") adds NO pressure cell of
      its own where a high-precision level is built below the GPU (the pages it keeps high fall there as
      they are), or where nothing is built below the GPU (gpu.hi ends its chain). Where the levels below
      the GPU hold LOW precision only (gpu.hi, gpu.lo, host.lo [, disk.lo]; SCOPE item 26), the pages the
      method keeps high are quantized when memory pressure takes them: the pressure cell gpu.hi -> gpu.lo
      of cold page without re-quantization, with the same rule (quantized once, read in the low GPU level,
      plain copies below it and back, no cell from a low level into level 0). Next to the algorithm's own
      cell on that pair it is BOTH. A low page returns into the low GPU level by the base default.
    - Cold page without re-quantization ("demote first" with a low GPU level): memory pressure quantizes a
      level-0 page into the low GPU level, once. What was quantized NEVER returns to level 0: it is read in the
      low GPU level, falls to the low levels below by plain copies and comes back to the low GPU level by
      plain copies (the base default). The method defines NO cell from a low level into level 0. The one
      exception is not a quantized page: with ``unread_life_cycles`` (the model has a layer group that is not
      read in the low GPU level, such as a sliding-window cache; its pages pass that level by, keep their
      bytes below the GPU and are locked at level 0) the low levels BELOW the GPU return to level 0, a cell
      only such a page takes.
    - Mixed precision (first N / last N) and the hot / cold method: what their policy class declares
      (``policy_cells``: its ``requires_transfers`` as algorithm cells and its ``transition_overrides``), and
      by the policy's name for the two built-in ones (gpu.hi -> gpu.lo, algorithm, quantize).

    Returns the cells in the order they are written: a later cell on the same pair joins an earlier one
    (pressure + algorithm = both).
    """
    preference = HotPressure(hot_pressure.value if isinstance(hot_pressure, HotPressure) else hot_pressure)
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
        # What leaves level 0 can only be stored in low precision: cold page offloading (no low GPU level), or
        # a transfer method on a layout whose host and disk hold low precision only (into the low GPU level).
        quantize_into = low_below_gpu[0] if in_place is None else in_place
    if quantize_into is not None:
        cells.append(((names[0], names[quantize_into]), TransitionKind.PRESSURE.value))
    if low and in_place is None:
        for level in low:
            cells.append(((names[level], names[0]), TransitionKind.RETURN.value))
    elif quantize_into is not None and unread_life_cycles:
        for level in low_below_gpu:
            cells.append(((names[level], names[0]), TransitionKind.RETURN.value))
    declared = list(BUILT_IN_POLICY_CELLS.get(policy or "", {}).items()) + [
        (parse_pair(pair), kind) for pair, kind in (policy_cells or {}).items()
    ]
    for pair, kind in declared:
        if pair[0] in names and pair[1] in names:
            cells.append((pair, kind.value if isinstance(kind, TransitionKind) else str(kind)))
    return cells


def validate_transition_matrix(matrix: TransitionMatrix) -> None:
    """V2 to V5 on a matrix (V1 is checked on the level list, V6 needs the life cycles).

    Raises:
        ValueError: One sentence that names the pair.
    """
    names = matrix.names
    for level, spec in enumerate(matrix.levels):
        # V7. A low-precision GPU level is filled by a pressure or an algorithm cell INTO it, as the native
        # manager checks it. A return cell alone does not count: a request brings back only what some
        # behaviour put into a low-precision level before.
        if spec.read_in_place and not any(
            src != level and (matrix.entries[src][level].kind.by_pressure or matrix.entries[src][level].kind.by_algorithm)
            for src in range(len(matrix.levels))
        ):
            raise ValueError(
                f"the low-precision GPU level {spec.name} is built, but no behaviour defines a move into it "
                f"(no pressure or algorithm cell {names[0]}{_ARROW}{spec.name}): configure a policy that "
                "moves blocks there, or a mode without a low-precision GPU level."
            )
        if level and not spec.read_in_place and not any(
            entry.kind is TransitionKind.RETURN for entry in matrix.entries[level]
        ):
            raise ValueError(
                f"no return cell is defined for {spec.name}: a page there could never be used again."
            )
    for src, row in enumerate(matrix.entries):
        pressure = [dst for dst, entry in enumerate(row) if entry.kind.by_pressure]
        if len(pressure) > 1:  # V3
            raise ValueError(
                f"cache level {names[src]} has more than one pressure entry "
                f"({', '.join(names[dst] for dst in pressure)}): a level has one pressure successor."
            )
        for dst, entry in enumerate(row):
            if src == dst:
                continue
            pair = f"{names[src]}{_ARROW}{names[dst]}"
            if entry.kind is TransitionKind.FORBIDDEN:
                continue
            if entry.op is None:  # V2
                raise ValueError(
                    f"{pair} cannot be {entry.kind.value}: a page of {names[src]} cannot be converted into what "
                    f"{names[dst]} stores (a {matrix.levels[src].precision}-precision page and a "
                    f"{matrix.levels[dst].precision}-precision level below cache level 0)."
                )
            if entry.kind.by_pressure and dst <= src:  # V3
                raise ValueError(f"{pair} cannot be a pressure entry: pages under pressure only fall to a colder level.")
            if entry.kind is TransitionKind.PAGE_PRESSURE and (dst <= src or not pressure):
                raise ValueError(
                    f"{pair} cannot be a page-pressure entry: a page that carries its own pressure target only "
                    f"falls to a colder level, and {names[src]} must also have its ordinary pressure entry, which "
                    "every other page takes."
                )
            if entry.kind is TransitionKind.RETURN and not (
                dst == 0 or (matrix.levels[dst].read_in_place and entry.op is Conversion.COPY)
            ):  # V4
                raise ValueError(
                    f"{pair} cannot be a return entry: a request reads a page only in cache level 0, or in a "
                    "level that is read in place when a plain copy brings the page there."
                )
            # An algorithm may define any cell that has a conversion, also one that decodes (V5 is gone).


# ---- what is derived per life cycle ------------------------------------------------------------------------------


def life_cycle_holds(
    matrix: TransitionMatrix,
    read_in_place: Sequence[Collection[int]],
    pool_groups: Optional[Sequence[Sequence[int]]] = None,
) -> Tuple[Tuple[bool, ...], ...]:
    """Which levels each life cycle (layer group) holds slots in: ``[life cycle][level]``.

    - Level 0: always.
    - A GPU level below level 0: the life cycle is read in place there.
    - Any other level: it is on the pressure chain of a level the life cycle holds. A falling page passes a
      GPU level where its life cycle holds nothing in the same move.
    - A chain never ends in a level where the life cycle has no slots: when no level on the chain of a held
      level holds it, it holds the last level of that chain (its pages would have nowhere to go).
    - A life cycle that shares a pool group of a level with one that holds slots there holds them too (a
      pool group is skipped whole or not at all).

    Args:
        read_in_place: Per life cycle, the cache levels where attention reads its pages in place.
        pool_groups: ``[level][life cycle]`` -> pool group id at that level; None = no two life cycles
            share a pool group.
    """
    count = len(matrix.levels)
    successors = matrix.successors()
    held = [{0} | {int(level) for level in levels if 0 < int(level) < count} for levels in read_in_place]

    def close_chains(levels: set) -> bool:
        changed = False
        for start in sorted(levels):
            level, found, last = successors[start], False, None
            while level is not None:
                last = level
                if level in levels:
                    found = True
                elif not matrix.levels[level].is_device:
                    levels.add(level)
                    found = changed = True
                level = successors[level]
            if not found and last is not None:
                levels.add(last)
                changed = True
        return changed

    while True:
        changed = False
        for levels in held:
            while close_chains(levels):
                changed = True
        if pool_groups is not None:
            for level in range(1, count):
                holders = {int(pool_groups[level][cycle]) for cycle, levels in enumerate(held) if level in levels}
                for cycle, levels in enumerate(held):
                    if level not in levels and int(pool_groups[level][cycle]) in holders:
                        levels.add(level)
                        changed = True
        if not changed:
            break
    return tuple(tuple(level in levels for level in range(count)) for levels in held)


def validate_life_cycles(matrix: TransitionMatrix, holds: Sequence[Sequence[bool]]) -> None:
    """V6: no pressure chain ends in a level where the life cycle has no slots.

    Raises:
        ValueError: Names the life cycle and the level whose pages would have nowhere to go.
    """
    names = matrix.names
    for cycle, row in enumerate(holds):
        if not row[0]:
            raise ValueError(f"layer group {cycle} holds no slots in cache level 0 ({names[0]}).")
        for level, has in enumerate(row):
            if not has:
                continue
            chain = matrix.pressure_chain(level)
            if chain and not any(row[below] for below in chain):
                raise ValueError(
                    f"layer group {cycle} holds slots in {names[level]}, whose pages fall to "
                    f"{' -> '.join(names[below] for below in chain)} under memory pressure, but it holds slots in "
                    "none of them: its pages would have nowhere to go."
                )


def pressure_target(matrix: TransitionMatrix, holds: Sequence[bool], level: int) -> Optional[int]:
    """Where a page of a life cycle goes when ``level`` is under pressure: the first level on the chain
    that holds the life cycle; None = dropped (or it stays, when a request holds it)."""
    for below in matrix.pressure_chain(level):
        if holds[below]:
            return below
    return None


def return_level(matrix: TransitionMatrix, holds: Sequence[bool], read_in_place: Collection[int], level: int) -> int:
    """The level a page of a life cycle is brought to when a request needs it: the first return entry of the
    row that is level 0, or a level the life cycle is read in place in. (A page a request still writes
    returns to level 0 whatever this says.)"""
    if level == 0 or (level in read_in_place and holds[level]):
        return level
    for target in matrix.return_targets(level):
        if target == 0 or (target in read_in_place and holds[target]):
            return target
    return 0


def skipped_layer_groups(holds: Sequence[Sequence[bool]]) -> Optional[List[List[int]]]:
    """``cache_tier_skipped_layer_groups`` of the native manager: per level, the layer groups without slots
    there. None when every layer group holds slots in every level."""
    if not holds:
        return None
    skipped = [
        [cycle for cycle, row in enumerate(holds) if not row[level]] for level in range(len(holds[0]))
    ]
    return skipped if any(skipped) else None


# ---- the matrix of a level plan ----------------------------------------------------------------------------------


def plan_matrix(
    levels: Sequence[object],
    *,
    hot_pressure: Union[HotPressure, str],
    pressure_overrides: Iterable[Tuple[int, Sequence[int]]] = (),
    transitions: Optional[Mapping[Union[str, Tuple[str, str]], Union[str, TransitionKind]]] = None,
    policy: Optional[str] = None,
    policy_cells: Optional[Mapping[Union[str, Tuple[str, str]], str]] = None,
    unread_life_cycles: bool = False,
) -> TransitionMatrix:
    """The matrix of a level plan (``level_mix.build_level_plan`` calls this). The plan's GPU level below
    level 0 is read in place (R4: the plan builds one only when the model family has a reader for it).

    Args:
        levels: The plan's ``LevelSpec`` list.
        pressure_overrides: The plan's ``pressure_overrides``: (level, the user's destinations).
        transitions: ``rules.transitions`` (with what the policy class asks for).
        unread_life_cycles: Whether the model has a layer group that is not read in the low GPU level
            (``method_cells``).
    """
    specs = tuple(
        MatrixLevel(
            spec.name,
            spec.hardware.value,
            spec.precision.value,
            read_in_place=position > 0 and spec.hardware.value == "gpu",
        )
        for position, spec in enumerate(levels)
    )
    precision_list = any(not spec.is_high for spec in specs)
    successor: List[Union[int, str, None]] = [GENERATED] * len(specs)
    for level, order in pressure_overrides:
        successor[level] = int(order[0]) if order else None
    return generate_transition_matrix(
        specs,
        precision_list=precision_list,
        hot_pressure=hot_pressure,
        successor=successor,
        transitions=transitions,
        cells=method_cells(specs, hot_pressure, policy, policy_cells, unread_life_cycles),
    )


def with_unread_returns(matrix: TransitionMatrix) -> TransitionMatrix:
    """The matrix of a manager that has a layer group which is NOT read in the low GPU level (a sliding-window
    cache, recurrent state: known only once a native manager is built; its pages hold no slots in that level,
    pass it by, keep their bytes below the GPU and are locked at level 0).

    Where memory pressure sends level-0 pages into the low GPU level (cold page without re-quantization; a
    transfer method on a layout whose host and disk hold low precision only), the pages of such a layer group
    fall from level 0 straight to the low levels below the GPU, and must come back to level 0 from there: one
    return cell per low level below the GPU, which only such a page takes (``method_cells`` with
    ``unread_life_cycles``). The low GPU level itself gets no cell into level 0. A matrix whose level 0 does
    not fall into the low GPU level, or that has the cells already, is returned as it is."""
    in_place = next((level for level, spec in enumerate(matrix.levels) if spec.read_in_place), None)
    if in_place is None or matrix.pressure_successor(0) != in_place:
        return matrix
    rows = [list(row) for row in matrix.entries]
    changed = False
    for level, spec in enumerate(matrix.levels):
        entry = rows[level][0]
        if level and not spec.is_high and not spec.is_device and entry.kind is TransitionKind.FORBIDDEN and entry.op is not None:
            rows[level][0] = Transition(TransitionKind.RETURN, entry.op)
            changed = True
    if not changed:
        return matrix
    from dataclasses import replace

    with_returns = replace(matrix, entries=tuple(tuple(row) for row in rows))
    validate_transition_matrix(with_returns)
    return with_returns


def with_algorithm_cell(matrix: TransitionMatrix, src: Union[int, str], dst: Union[int, str]) -> Optional[TransitionMatrix]:
    """The matrix with the cell ``src -> dst`` also given to an algorithm (a policy that is bound to a built
    manager declares the cells it moves pages along): a PRESSURE cell becomes BOTH, a cell nobody defined
    becomes ALGORITHM. None when it cannot be defined: the pair has no conversion, the user's rules set it,
    or the matrix was not generated from defined cells."""
    source, target = matrix.index(src), matrix.index(dst)
    entry = matrix.entries[source][target]
    if entry.kind.by_algorithm:
        return matrix
    names = matrix.names
    by_user = any((names[source], names[target]) == (a, b) for a, b, _ in matrix.overrides)
    if entry.op is None or by_user or source == target:
        return None
    if entry.kind not in (TransitionKind.PRESSURE, TransitionKind.FORBIDDEN):
        return None
    kind = TransitionKind.BOTH if entry.kind is TransitionKind.PRESSURE else TransitionKind.ALGORITHM
    rows = [list(row) for row in matrix.entries]
    rows[source][target] = Transition(kind, entry.op)
    from dataclasses import replace

    changed = replace(matrix, entries=tuple(tuple(row) for row in rows))
    validate_transition_matrix(changed)
    return changed


def merge_transitions(
    user: Optional[Mapping[str, str]], policy: Optional[Mapping[Union[str, Tuple[str, str]], str]]
) -> Dict[str, str]:
    """``rules.transitions`` with the entries a policy class asks for; the user's rules win."""
    merged: Dict[str, str] = {}
    for pair, kind in (policy or {}).items():
        src, dst = parse_pair(pair)
        merged[f"{src}{_ARROW}{dst}"] = kind.value if isinstance(kind, TransitionKind) else str(kind)
    for pair, kind in (user or {}).items():
        src, dst = parse_pair(pair)
        merged[f"{src}{_ARROW}{dst}"] = kind.value if isinstance(kind, TransitionKind) else str(kind)
    return merged


def check_transition_rules(transitions: Optional[Mapping[str, str]]) -> None:
    """The checks of ``rules.transitions`` that do not depend on which levels are built: the spelling of
    every pair and kind.

    Raises:
        ValueError
    """
    for pair, kind in (transitions or {}).items():
        src, dst = parse_pair(pair)
        _parse_kind(f"{src}{_ARROW}{dst}", kind)


# ---- the native manager --------------------------------------------------------------------------------------------

_TIER_HARDWARE = {"GPU_MEM": "gpu", "HOST_MEM": "host", "DISK": "disk", "REMOTE": "remote"}


def native_levels(native: object, names: Optional[Sequence[str]] = None) -> Tuple[MatrixLevel, ...]:
    """The levels of a built native manager: hardware from its tier list, precision from its precision
    list (or, without one, the label it gives the level), and its read-in-place level."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel, CachePrecision

    tiers = list(native.cache_tier_list)
    in_place = native.read_in_place_level
    in_place = None if in_place is None else int(in_place)
    levels, used = [], set()
    for position, tier in enumerate(tiers):
        hardware = _TIER_HARDWARE.get(getattr(tier, "name", str(tier)), str(getattr(tier, "name", tier)).lower())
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
    """The matrix of a built native manager that was given no plan (main's tiers: the traditional manager, a
    cold-page codec without a precision list): its own pressure successors, every return to level 0."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    levels = native_levels(native, names)
    precision_list = bool(getattr(native, "has_level_table", False))
    if not precision_list:
        # Main's tier list: the base default (the next level under pressure, every level returns to level 0).
        return generate_transition_matrix(levels, precision_list=False)
    # A manager built by hand from a precision list: its matrix is read off the native one, cell by cell (the
    # base default it generated and whatever cells its routes passed).
    count = len(levels)
    entries = tuple(
        tuple(
            Transition(
                TransitionKind.FORBIDDEN
                if src == dst
                else TransitionKind(native.transition(CacheLevel(src), CacheLevel(dst))[0].name.lower()),
                _conversion(levels, src, dst),
            )
            for dst in range(count)
        )
        for src in range(count)
    )
    matrix = TransitionMatrix(levels=levels, entries=entries, precision_list=True)
    validate_transition_matrix(matrix)
    return matrix


def non_default_cells(matrix: TransitionMatrix) -> List[Tuple[int, int, TransitionKind]]:
    """The cells of a matrix that are not the base default's, as ``(from, to, kind)`` in row order: what the
    configured method and the user's rules define, and ``FORBIDDEN`` for a base-default cell they took away.
    With the pressure successor of every level this is what the native manager is handed
    (``level_mix_api.matrix_routes``): the base default it generates itself."""
    base = base_default_cells(matrix.levels, matrix.precision_list)
    count = len(matrix.levels)
    return [
        (src, dst, matrix.entries[src][dst].kind)
        for src in range(count)
        for dst in range(count)
        if src != dst and matrix.entries[src][dst].kind is not base.get((src, dst), TransitionKind.FORBIDDEN)
    ]


def native_differences(matrix: TransitionMatrix, native: object, kinds: bool = False) -> List[str]:
    """What a built native manager does differently from the matrix: level count and precision, the
    conversion of every pair, the pressure successor of every level, the read-in-place level; with
    ``kinds`` also the KIND of every cell (a manager that was handed the matrix: ``matrix_routes``)."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel, CachePrecision

    names = matrix.names
    count = len(native.cache_tier_list)
    if count != len(names):
        return [f"the native manager has {count} cache levels, the matrix {len(names)} ({list(names)})"]
    problems = []
    in_place = native.read_in_place_level
    in_place = None if in_place is None else int(in_place)
    planned = [level for level, spec in enumerate(matrix.levels) if spec.read_in_place]
    if planned != ([] if in_place is None else [in_place]):
        problems.append(
            f"the native manager reads level {in_place} in place, the matrix "
            f"{[names[level] for level in planned] or 'none'}"
        )
    for level, spec in enumerate(matrix.levels):
        if matrix.precision_list:
            low = native.cache_precision(CacheLevel(level)) == CachePrecision.LOW
            if low == spec.is_high:
                problems.append(f"level {level} ({spec.name}) is {'LOW' if low else 'HIGH'} in the native manager")
        following = native.eviction_successor(CacheLevel(level))
        following = None if following is None else int(following)
        wanted = matrix.pressure_successor(level)
        if following != wanted:
            problems.append(
                f"pages of level {level} ({spec.name}) fall to "
                f"{'nothing (dropped)' if following is None else names[following]} in the native manager, the "
                f"matrix says {'nothing (dropped)' if wanted is None else names[wanted]}"
            )
        for other in range(len(names)):
            if other == level:
                continue
            op = matrix.op(level, other)
            native_op = native.migration_op(CacheLevel(other), CacheLevel(level)).name
            wanted_op = "UNSUPPORTED" if op is None else NATIVE_OP_NAME[op]
            if native_op != wanted_op:
                problems.append(
                    f"{spec.name}->{names[other]} is {native_op} in the native manager, the matrix says {wanted_op}"
                )
            if kinds:
                native_kind = native.transition(CacheLevel(level), CacheLevel(other))[0].name.lower()
                wanted_kind = matrix.kind(level, other).value
                if native_kind != wanted_kind:
                    problems.append(
                        f"{spec.name}->{names[other]} is {native_kind} in the native manager, the matrix says "
                        f"{wanted_kind}"
                    )
    return problems
