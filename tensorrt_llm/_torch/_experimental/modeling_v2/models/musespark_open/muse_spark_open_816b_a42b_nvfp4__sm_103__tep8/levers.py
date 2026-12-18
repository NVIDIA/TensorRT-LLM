# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The lever table: which installable pieces of this target a model is built with, and why.

A lever is any installable piece of the target: every entry of ``dispatch.FAST_PATHS``,
the fast paths themselves and the refinements and installs registered beside them. Once
per process ``dispatch.compose`` resolves one ``LeverTable`` from the composition's served
set, the ``Deployment`` (the GPU, the tensor-parallel size, the engine's
``max_batch_size`` and ``max_num_tokens``, the server's role and the drafter's context
arena), the structural rules ``dispatch`` derives from it, and the environment snapshot
(``environment``). The installers then ask the ``dispatch.Plan`` built from the table.

Knobs. These are the only variables the target reads for levers::

    MUSESPARK_OPEN_LEVER_<LEVER>=auto|on|off          one per lever; unset, empty or auto: its default
    MUSESPARK_OPEN_LEVER_<LEVER>__<PARAM>=<value>      a parameter the lever declares (Lever.params)
    MUSESPARK_OPEN_LEVER__DEFAULT=on|off               off: every lever off but the upstream ones' stock rule
    MUSESPARK_OPEN_LEVER__ROLE=auto|agg|ctx|gen        the server's role; unset or auto: derived

``<LEVER>`` is the lever's name upper-cased; ``__`` introduces a parameter or a resolver
setting and never occurs inside a lever name. Values are case-insensitive and
whitespace-stripped. Two shared-path variables are read as facts and never set or retired
here: ``TRTLLM_KV_DEFER_CLOSE`` (on iff exactly ``1``, the KV cache manager's own test) and
``UCX_RNDV_THRESH`` (set or not).

The table. ``LEVERS`` is the one list of this target's levers: each row is a ``Lever`` with its
``kind`` (what it changes, ``Kind``) and ``on_by_default``, the condition under which it is on
when no knob speaks for it. Every other deployment runs it only when its knob says ``on``
(opt-in). The conditions are written from a few combinators: ``ALWAYS`` (wherever it can run),
``NEVER`` (opt-in only), ``unless_on(...)``, ``gated(...)`` (a lossless-numeric lever's own
accuracy gates, ``Lever.gates``, must hold), ``_off_at_hc(...)`` (off on the high-concurrency
selection), and the target's deployment rules (``_at_most``, ``_sm107_at_most``, ...).

Semantics, in the order a lever is resolved:

* structural: a fact the lever's code needs (an arena kind, an architecture, a fact
  variable; ``dispatch.structural_rules``, ``Lever.excluded``) excludes it; nothing
  overrides that;
* dependency: a lever it builds on (``dispatch.FastPath.depends_on``) or requires
  (``Lever.requires``) is off;
* knob: ``off`` removes it, and with it every lever built on it or requiring it; ``on``
  keeps it whatever its default says, and turns on the levers it builds on or requires;
* ``__DEFAULT=off``: a lever with a ``stock`` rule (the upstream target's own levers) runs
  that rule; every other lever is off;
* default: its row's ``on_by_default``.

``on`` for a lever the composition does not serve, that a structural rule excludes, whose
dependency or requirement is off, or that conflicts with another lever that is on, raises.
So does every grammar error and every retired switch (``RETIRED``); ``UCX_RNDV_THRESH`` on
a server with a cache transceiver (a ``ctx`` or ``gen`` role, or an unhinted one); and
``context_fp8_dense`` on where a decode step can reach its ``MIN_ROWS``. The resolver
reads no device and no module of this target: everything it needs is an argument, so it
runs on any host.
"""

from __future__ import annotations

import dataclasses
import difflib
import enum
import json
import os
import types
from typing import Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

from .sm107_defaults import sm103_tep8_f11 as _sm103_tep8_f11
from .sm107_defaults import sm103_tep16 as _sm103_tep16

#: The draft tokens per step of the one speculative-decoding mode the compositions serve.
DRAFT_LEN = 7
#: Decode rows one request brings to a step: its last accepted token and its drafts.
ROWS_PER_REQUEST = DRAFT_LEN + 1
#: The fewest decode rows of a step of two requests, where the wide TP4 paths start.
WIDE_MIN_ROWS = 2 * ROWS_PER_REQUEST
#: Aggregated sm107 TEP4 servers of at least this max_batch_size run the high-concurrency
#: selection: no wide decode paths or cooperative head fold, the graph-start QKV prefetch,
#: and the parallel windowed context commit from one request.
HC_MIN_BATCH = 48

#: The prefix of every lever knob.
PREFIX = "MUSESPARK_OPEN_LEVER_"
#: Separates a lever name from a parameter key.
SEP = "__"
#: What an unset lever knob means: ``on`` (each row's default, the default) or ``off``
#: (only the upstream levers' stock rules).
DEFAULT_KNOB = PREFIX + "_DEFAULT"
#: The server's role: ``auto`` (derived, the default), ``agg``, ``ctx`` or ``gen``.
ROLE_KNOB = PREFIX + "_ROLE"
#: The shared-path facts the resolver reads.
KV_DEFER_CLOSE_ENV = "TRTLLM_KV_DEFER_CLOSE"
UCX_RNDV_THRESH_ENV = "UCX_RNDV_THRESH"

AUTO = "auto"
ON = "on"
OFF = "off"
LEVER_VALUES = (AUTO, ON, OFF)
DEFAULT_VALUES = (ON, OFF)

#: The decision sources, in the order a lever is resolved.
SOURCES = ("structural", "dependency", "knob", "stock", "default")

#: Retired switches and what replaced them. Setting one, to any value, raises.
RETIRED: Mapping[str, str] = types.MappingProxyType(
    {
        "MUSESPARK_OPEN_PREP_PACKED_ROWS": PREFIX + "PACKED_PREP_APPEND",
        "MUSESPARK_OPEN_CTX_COMMIT_TUNED": PREFIX + "WINDOWED_COMMIT_PARALLEL",
        "MUSESPARK_OPEN_CONTEXT_FP8_DENSE": PREFIX + "CONTEXT_FP8_DENSE",
        "MUSESPARK_OPEN_CONTEXT_FP8_DENSE_MIN_ROWS": PREFIX + "CONTEXT_FP8_DENSE__MIN_ROWS",
        "MUSESPARK_OPEN_CONTEXT_FP8_DENSE_PROJECTIONS": PREFIX + "CONTEXT_FP8_DENSE__PROJECTIONS",
        "MUSESPARK_OPEN_CONTEXT_FP8_DENSE_GATHER": PREFIX + "CONTEXT_FP8_ATTN_GATHER",
        "TRTLLM_MUSESPARK_TEP_WIDE_DIRECT": PREFIX + "WIDE_DIRECT_TRANSPORTS",
        "TRTLLM_MUSESPARK_TEP_WIDE_ROUTER_ROWS": PREFIX + "WIDE_ROUTER_PER_ROW",
        "TRTLLM_MUSESPARK_TEP_WIDE_OPROJ_PUBLISH": PREFIX + "WIDE_OPROJ_PUBLISH",
        "MUSESPARK_OPEN_STEP_LOOP_ONE_STREAM": PREFIX + "STEP_LOOP_ON_EXECUTION_STREAM",
        "MUSESPARK_OPEN_INCREMENTAL_BLOCK_OFFSETS": PREFIX + "INCREMENTAL_BLOCK_OFFSETS",
        "MUSESPARK_OPEN_PS_SIDE_CHAIN": PREFIX + "DRAFTER_KV_SIDE_CHAIN",
        "MUSESPARK_OPEN_PS_EARLY_FC": PREFIX + "DRAFTER_FC_EARLY_FORK",
        "MUSESPARK_OPEN_PS_DRAFTER_PREAMBLE": PREFIX + "DRAFTER_PREAMBLE_FROM_COMMIT",
        "MUSESPARK_OPEN_PS_COOP_FOLD": PREFIX + "HEAD_SAMPLER_COOP_FOLD",
        "MUSESPARK_OPEN_PS_SYMM_GATHER": PREFIX + "HEAD_MULTIMEM_GATHER",
        "MUSESPARK_OPEN_PS_NO_START_PREFETCH": PREFIX + "GRAPH_START_QKV_PREFETCH=off",
        "MUSESPARK_OPEN_PS_NO_LM_HEAD_INBOX": PREFIX + "LM_HEAD_INBOX=off",
        "MUSESPARK_OPEN_PS_LAYER0_INPUT": "nothing: model_boundary builds layer 0's attention input",
        "MUSESPARK_OPEN_PS_STEP_COMMIT_PDL": "nothing: the step commit launch has no PDL variant",
        "MUSESPARK_OPEN_HEAD_INBOX_POLL_SCOPE": "nothing: the inbox polls are system-scope",
        "MUSESPARK_OPEN_HEAD_INBOX_RESET_SCOPE": "nothing: the inbox resets are system-scope",
        "TRTLLM_MUSESPARK_SWA_BLOCKS_PER_PROGRAM": "nothing: this build has no such switch",
        "TRTLLM_MUSESPARK_TEP_WIDE_FULL_FOLD": "nothing: this build has no such switch",
        "TRTLLM_MUSESPARK_TEP_WIDE_QKV_PREFETCH": "nothing: this build has no such switch",
        "TRTLLM_MUSESPARK_TEP_WIDE_CAPTURE_FOLD": "nothing: this build has no such switch",
    }
)
#: Name prefixes only retired switches carry; any other name under them raises too.
RETIRED_PREFIXES: Mapping[str, str] = types.MappingProxyType(
    {
        "MUSESPARK_OPEN_PS_": "the " + PREFIX + "* knobs",
        "TRTLLM_MUSESPARK_TEP_WIDE_": "the " + PREFIX + "WIDE_* knobs",
        "MUSESPARK_OPEN_HEAD_INBOX_": "nothing: the inbox scopes are system-scope",
    }
)


def retired_replacement(name: str) -> Optional[str]:
    """What replaced the retired switch ``name``, or None for a name that is not retired."""
    if name in RETIRED:
        return RETIRED[name]
    for prefix, replacement in RETIRED_PREFIXES.items():
        if name.startswith(prefix):
            return replacement
    return None


class Kind(str, enum.Enum):
    """What a lever changes, which fixes what evidence its default needs (module docstring)."""

    #: A fast path validated with its composition: on by default where its row says.
    COMPOSITION = "composition"
    #: Writes the bytes of the path it replaces.
    BITWISE = "lossless-bitwise"
    #: Same precision, another rounding or summation order: its default also needs a gate
    #: (``gated``).
    NUMERIC = "lossless-numeric"
    #: Lower precision: never on by default.
    LOSSY = "lossy"
    #: Lossless, with an open safety check: never on by default.
    FLAGGED = "flagged"


class Role(str, enum.Enum):
    """The server's role: aggregated, disaggregated context or generation, or not known."""

    AGG = "agg"
    CTX = "ctx"
    GEN = "gen"
    UNKNOWN = "unknown"


class Arena(str, enum.Enum):
    """Where the DFlash worker keeps the drafter's context K/V."""

    #: A worker-owned arena of every context column.
    DENSE = "dense"
    #: A worker-owned arena of each slot's last window (``TRTLLM_DFLASH_WINDOWED_CTX_ARENA``).
    WINDOWED = "windowed"
    #: Pages of a KV cache manager.
    PAGED = "paged"


@dataclasses.dataclass(frozen=True)
class Facts:
    """The shared-path variables the resolver reads; it never sets or retires them."""

    #: ``TRTLLM_KV_DEFER_CLOSE`` is exactly ``1``.
    kv_defer_close: bool = False
    #: ``UCX_RNDV_THRESH`` is set to a non-empty value.
    ucx_rndv_thresh_set: bool = False

    def describe(self) -> str:
        return (
            f"deferred close {'on' if self.kv_defer_close else 'off'}, "
            f"{UCX_RNDV_THRESH_ENV} {'set' if self.ucx_rndv_thresh_set else 'unset'}"
        )


@dataclasses.dataclass(frozen=True)
class Deployment:
    """The facts a lever's deployment rule reads, fixed when the model is built."""

    sm: int
    tp: int
    max_batch_size: Optional[int]
    max_num_tokens: Optional[int]
    role: Role
    #: Where the role came from: ``hint``, ``no cache transceiver``, ``no hint on a
    #: disaggregated server`` or ``no engine facts``.
    role_source: str
    arena: Arena
    facts: Facts = Facts()
    rows_per_request: int = ROWS_PER_REQUEST

    def decodes(self) -> bool:
        """Whether this server runs decode steps (an unknown role counts as one that does)."""
        return self.role is not Role.CTX

    def reaches(self, rows: int) -> bool:
        """Whether some decode step can have at least ``rows`` rows (true for an unknown
        ``max_batch_size``)."""
        return self.max_batch_size is None or self.max_batch_size * self.rows_per_request >= rows

    def describe(self) -> str:
        return (
            f"sm{self.sm} tep{self.tp}, {self.role.value} ({self.role_source}), max_batch_size "
            f"{_count(self.max_batch_size)}, max_num_tokens {_count(self.max_num_tokens)}, "
            f"{self.arena.value} arena"
        )

    def as_dict(self) -> dict:
        return {
            "sm": self.sm,
            "tp": self.tp,
            "max_batch_size": self.max_batch_size,
            "max_num_tokens": self.max_num_tokens,
            "role": self.role.value,
            "role_source": self.role_source,
            "arena": self.arena.value,
        }


def _count(value: Optional[int]) -> str:
    return "unknown" if value is None else str(value)


@dataclasses.dataclass(frozen=True)
class Param:
    """A heuristic threshold a lever declares, overridable by ``<LEVER>__<KEY>``.

    An integer in ``low..high``, or, with ``choices``, a non-empty subset of ``choices``
    (comma-separated, kept in ``choices`` order). A lossy lever's range is a subset of
    the values its accuracy gate covered. ``default_for``, when set, gives the default
    per deployment; the knob still wins over it.
    """

    key: str
    default: object
    low: int = 1
    high: int = 1 << 30
    choices: Tuple[str, ...] = ()
    default_for: Optional[Callable[["Deployment"], object]] = None

    def default_of(self, deployment: "Deployment") -> object:
        return self.default if self.default_for is None else self.default_for(deployment)

    def parse(self, raw: str) -> object:
        """The value ``raw`` gives this parameter.

        Raises:
            ValueError: for a value outside the parameter's range or choices.
        """
        text = raw.strip().lower()
        if self.choices:
            names = [name.strip() for name in text.split(",") if name.strip()]
            unknown = sorted(set(names) - set(self.choices))
            if not names or unknown:
                raise ValueError(
                    f"expected a non-empty comma-separated subset of {list(self.choices)}, got "
                    f"{raw!r}"
                )
            return tuple(choice for choice in self.choices if choice in names)
        try:
            value = int(text, 10)
        except ValueError:
            raise ValueError(
                f"expected an integer in {self.low}..{self.high}, got {raw!r}"
            ) from None
        if not self.low <= value <= self.high:
            raise ValueError(f"expected an integer in {self.low}..{self.high}, got {value}")
        return value


@dataclasses.dataclass(frozen=True)
class Gate:
    """A deployment class where a lossless-numeric lever passed, or must pass, an accuracy gate.

    ``scope`` says the class in words; the evidence lives with the measurements, not here.
    """

    holds: Callable[["Deployment"], bool]
    scope: str


#: ``(on, the rule in words)`` from a deployment, the decisions so far and the lever's parameters.
RuleFn = Callable[["Deployment", "Resolving", Mapping[str, object]], Tuple[bool, str]]


@dataclasses.dataclass(frozen=True)
class Lever:
    """One row of the lever table: what the lever is and when it is on by default.

    ``on_by_default`` decides it for a deployment no knob speaks for; anywhere else it runs only
    when its knob says ``on`` (opt-in). ``stock`` is the upstream target's own rule for a lever
    the upstream compositions also serve: what ``__DEFAULT=off`` keeps (None: off there).
    ``gates`` are the accuracy gates a lossless-numeric lever's ``gated(...)`` default needs, and
    the scope a knob ``on`` outside them is warned about. ``after`` names the decisions its
    conditions read; ``requires`` levers that must be on; ``conflicts`` levers that may not be on
    with it; ``excluded`` a structural reason it cannot be on, from the decisions so far.
    """

    kind: Kind
    on_by_default: RuleFn
    stock: Optional[RuleFn] = None
    params: Tuple[Param, ...] = ()
    gates: Tuple[Gate, ...] = ()
    after: Tuple[str, ...] = ()
    requires: Tuple[str, ...] = ()
    conflicts: Tuple[str, ...] = ()
    excluded: Optional[Callable[["Deployment", "Resolving"], Optional[str]]] = None

    def param(self, key: str) -> Param:
        for param in self.params:
            if param.key == key:
                return param
        raise KeyError(key)


@dataclasses.dataclass(frozen=True)
class Decision:
    """One lever's resolution: on or off, by which step, the rule in words, its parameters."""

    name: str
    on: bool
    source: str
    why: str
    params: Mapping[str, object] = dataclasses.field(default_factory=dict)


class Resolving:
    """The decisions made so far, as a lever's conditions read them (``Lever.after``)."""

    def __init__(self, served: FrozenSet[str], decisions: Mapping[str, Decision]) -> None:
        self._served = served
        self._decisions = decisions
        #: The lever being decided and its parameters (``resolve`` sets it): ``gated`` reads
        #: its row, its own ``Lever.excluded`` its parameters through ``param``.
        self.pending: Optional[Tuple[str, Mapping[str, object]]] = None

    def on(self, name: str) -> bool:
        """Whether ``name`` resolved on; False for a lever the composition does not serve.

        Raises:
            RuntimeError: for a served lever not decided yet (a rule that reads it must
                name it in ``Lever.after``).
        """
        if name not in self._served:
            return False
        decision = self._decisions.get(name)
        if decision is None:
            raise RuntimeError(f"lever rule reads {name}, which is not decided yet")
        return decision.on

    def param(self, name: str, key: str) -> object:
        """``name``'s parameter ``key`` as resolved (for the lever being decided, as its knob
        sets it), or its default when ``name`` is not served."""
        decision = self._decisions.get(name)
        if decision is not None and key in decision.params:
            return decision.params[key]
        if self.pending is not None and self.pending[0] == name and key in self.pending[1]:
            return self.pending[1][key]
        return LEVERS[name].param(key).default


# --------------------------------------------------------------------------
# The deployment rules
# --------------------------------------------------------------------------
_NO_DECODE = "the server runs no decode step"
_HC = f"aggregated sm107 tep4 servers of max_batch_size {HC_MIN_BATCH} or more"


def _hc_selection(d: Deployment) -> bool:
    """Whether ``d`` runs the high-concurrency selection (``HC_MIN_BATCH``)."""
    return (
        d.sm == 107
        and d.tp == 4
        and d.role is Role.AGG
        and d.max_batch_size is not None
        and d.max_batch_size >= HC_MIN_BATCH
    )


def _off_at_hc(rule: "RuleFn") -> "RuleFn":
    """``rule``, except off on the high-concurrency selection."""

    def wrapped(d: Deployment, t: "Resolving", p: Mapping[str, object]) -> Tuple[bool, str]:
        if _hc_selection(d):
            return False, f"{_HC} run without it"
        return rule(d, t, p)

    return wrapped


def _reaching(rows: int, what: str) -> RuleFn:
    """A rule on while the server decodes and some decode step reaches ``rows`` rows."""

    def rule(d: Deployment, t: Resolving, p: Mapping[str, object]) -> Tuple[bool, str]:
        if not d.decodes():
            return False, _NO_DECODE
        if d.reaches(rows):
            return True, f"{what} are reachable at max_batch_size {_count(d.max_batch_size)}"
        return False, f"max_batch_size {_count(d.max_batch_size)} never reaches {rows} decode rows"

    return rule


def _packed_prep_append(d: Deployment, t: Resolving, p: Mapping[str, object]) -> Tuple[bool, str]:
    rows = int(p["MIN_ROWS"])
    return _reaching(rows, f"prep-append calls of {rows} or more rows")(d, t, p)


def _windowed_commit_parallel(
    d: Deployment, t: Resolving, p: Mapping[str, object]
) -> Tuple[bool, str]:
    requests = int(p["MIN_REQUESTS"])
    return _reaching(
        d.rows_per_request * requests, f"context commits of {requests} or more requests"
    )(d, t, p)


def _wide_steps(d: Deployment, t: Resolving, p: Mapping[str, object]) -> Tuple[bool, str]:
    return _reaching(
        WIDE_MIN_ROWS, f"decode steps of {WIDE_MIN_ROWS}..{4 * ROWS_PER_REQUEST} rows"
    )(d, t, p)


def _at_most(key: str, requires_decode: bool = True) -> RuleFn:
    """A rule on while ``max_batch_size`` is known and at most the parameter ``key``."""

    def rule(d: Deployment, t: Resolving, p: Mapping[str, object]) -> Tuple[bool, str]:
        most = int(p[key])
        if requires_decode and not d.decodes():
            return False, _NO_DECODE
        if d.max_batch_size is None:
            return False, "max_batch_size is unknown"
        if d.max_batch_size <= most:
            return True, f"max_batch_size {d.max_batch_size} is at most {most}"
        return False, f"max_batch_size {d.max_batch_size} is above {most}"

    return rule


def _lossy(d: Deployment, t: Resolving, p: Mapping[str, object]) -> Tuple[bool, str]:
    return False, "lossy: on only by its knob"


def _flagged(d: Deployment, t: Resolving, p: Mapping[str, object]) -> Tuple[bool, str]:
    return False, "flagged: on only by its knob, once its open safety check has passed"


def _always(why: str) -> RuleFn:
    def rule(d: Deployment, t: Resolving, p: Mapping[str, object]) -> Tuple[bool, str]:
        return True, why

    return rule


def _never(why: str) -> RuleFn:
    def rule(d: Deployment, t: Resolving, p: Mapping[str, object]) -> Tuple[bool, str]:
        return False, why

    return rule


#: On wherever the lever can run (no structural, dependency or conflict rule excludes it).
ALWAYS = _always("on by default wherever it can run")
#: Opt-in: on only by its knob.
NEVER = _never("opt-in: on only by its knob")


def unless_on(others: Tuple[str, ...], rule: Optional[RuleFn] = None) -> RuleFn:
    """``rule`` (``ALWAYS`` when not given), off while one of ``others`` is on (they serve the
    same steps, or one may not be on with it); ``others`` go in the row's ``after``."""
    rule = rule if rule is not None else ALWAYS

    def wrapped(d: Deployment, t: "Resolving", p: Mapping[str, object]) -> Tuple[bool, str]:
        for other in others:
            if t.on(other):
                return False, f"yields to {other}, which serves these steps where it is on"
        return rule(d, t, p)

    return wrapped


def gated(rule: RuleFn) -> RuleFn:
    """``rule``, and one of the lever's own accuracy gates (``Lever.gates``) holds."""

    def wrapped(d: Deployment, t: "Resolving", p: Mapping[str, object]) -> Tuple[bool, str]:
        on, why = rule(d, t, p)
        if not on:
            return on, why
        gates = LEVERS[t.pending[0]].gates
        held = [gate for gate in gates if gate.holds(d)]
        if not held:
            scopes = "; ".join(gate.scope for gate in gates)
            return False, f"{why}, but no accuracy gate holds ({scopes})"
        return True, f"{why}; gate: {held[0].scope}"

    return wrapped


def f11_tep8(d: "Deployment") -> bool:
    """Whether ``d`` takes the sm107 rules of the F11 compositions: sm107, or sm103 TEP8 under
    ``MUSESPARK_OPEN_SM103_TEP8_F11=1`` (``modeling._SM103_TEP8_F11_TARGET``). Off by default on sm103."""
    return d.sm == 107 or (
        d.sm == 103 and ((d.tp == 8 and _sm103_tep8_f11()) or (d.tp == 16 and _sm103_tep16()))
    )


def _not_on_sm107(why_off: str, why_on: str) -> RuleFn:
    def rule(d: Deployment, t: Resolving, p: Mapping[str, object]) -> Tuple[bool, str]:
        if f11_tep8(d):
            return False, why_off
        return True, why_on

    return rule


def _graph_start_prefetch(d: Deployment, t: Resolving, p: Mapping[str, object]) -> Tuple[bool, str]:
    if not f11_tep8(d):
        return True, "graph starts of split-K row counts"
    if _hc_selection(d):
        return True, f"graph starts of split-K row counts on {_HC}"
    return False, (
        "on sm107 a captured decode graph starts without a fork, and layer 0's QKV weight is "
        "not prefetched"
    )


def _coop_fold(d: Deployment, t: Resolving, p: Mapping[str, object]) -> Tuple[bool, str]:
    if not d.decodes():
        return False, _NO_DECODE
    return True, f"head calls of at most {p['MAX_ROWS']} rows"


def _decoding(why: str) -> RuleFn:
    """On while the server runs decode steps."""

    def rule(d: Deployment, t: Resolving, p: Mapping[str, object]) -> Tuple[bool, str]:
        if not d.decodes():
            return False, _NO_DECODE
        return True, why

    return rule


def _sm107_at_most(key: str, requires_decode: bool = True) -> RuleFn:
    """``_at_most(key)`` on sm107 (and sm103 TEP8 under F11, ``f11_tep8``); elsewhere always on."""
    at_most = _at_most(key, requires_decode)

    def rule(d: Deployment, t: Resolving, p: Mapping[str, object]) -> Tuple[bool, str]:
        if not f11_tep8(d):
            return True, f"sm{d.sm} serves it at any max_batch_size"
        return at_most(d, t, p)

    return rule


def _attn_gather_excluded(d: Deployment, t: Resolving) -> Optional[str]:
    if "qkv" not in t.param("context_fp8_dense", "PROJECTIONS"):
        return "its gathered rows feed the QKV projection, which context_fp8_dense__PROJECTIONS leaves out"
    return None


def _router_gate(role: Role, scope: str) -> Gate:
    def holds(d: Deployment) -> bool:
        return (
            d.role is role
            and d.tp == 4
            and d.max_batch_size is not None
            and 2 <= d.max_batch_size <= 4
        )

    return Gate(holds, scope)


#: Every lever of this target (``dispatch.DEPENDS_ON``), its kind, and when it is on by default.
#: A row with a ``stock`` rule is an upstream lever: ``__DEFAULT=off`` keeps that rule.
LEVERS: Mapping[str, Lever] = types.MappingProxyType(
    {
        "packed_prep_append": Lever(
            Kind.BITWISE,
            _packed_prep_append,
            params=(Param("MIN_ROWS", 33, 8, 1024),),
        ),
        "windowed_commit_parallel": Lever(
            Kind.BITWISE,
            _windowed_commit_parallel,
            params=(
                Param("MIN_REQUESTS", 5, 1, 64, default_for=lambda d: 1 if _hc_selection(d) else 5),
            ),
        ),
        "context_fp8_dense": Lever(
            Kind.LOSSY,
            _lossy,
            params=(
                Param("MIN_ROWS", 1024, 1024, 32768),
                Param(
                    "PROJECTIONS",
                    ("qkv", "o_proj", "pool", "unpool"),
                    choices=("qkv", "o_proj", "pool", "unpool"),
                ),
            ),
        ),
        "context_fp8_attn_gather": Lever(
            Kind.LOSSY, _lossy, after=("context_fp8_dense",), excluded=_attn_gather_excluded
        ),
        "wide_direct_transports": Lever(Kind.BITWISE, _off_at_hc(_wide_steps)),
        "wide_router_per_row": Lever(
            Kind.NUMERIC,
            gated(_wide_steps),
            gates=(_router_gate(Role.GEN, "generation servers at tep4 with max_batch_size 2..4"),),
        ),
        "wide_oproj_publish": Lever(Kind.BITWISE, _off_at_hc(_wide_steps)),
        "wide_finalize_transport": Lever(
            Kind.BITWISE,
            _off_at_hc(_always("17..32-token finalize calls on a 32-token transport")),
        ),
        "lm_head_inbox": Lever(
            Kind.COMPOSITION,
            _not_on_sm107(
                "the sm107 compositions gather the 8-row head without the inbox", "8-row heads"
            ),
            stock=_always("8-row heads"),
        ),
        "graph_start_qkv_prefetch": Lever(
            Kind.COMPOSITION,
            _graph_start_prefetch,
            stock=_always("graph starts of split-K row counts"),
        ),
        "step_loop_on_execution_stream": Lever(
            Kind.BITWISE,
            _at_most("MAX_BATCH"),
            params=(Param("MAX_BATCH", 4, 1, 64),),
        ),
        "incremental_block_offsets": Lever(
            Kind.BITWISE,
            _at_most("MAX_BATCH"),
            params=(Param("MAX_BATCH", 8, 1, 64),),
        ),
        "drafter_kv_side_chain": Lever(
            Kind.BITWISE, _always("decode steps of 1..64 requests over a dense arena")
        ),
        "drafter_fc_early_fork": Lever(Kind.BITWISE, _always("forked side-chain steps")),
        "drafter_preamble_from_commit": Lever(
            Kind.BITWISE, _always("folded steps over a dense arena")
        ),
        "head_sampler_coop_fold": Lever(
            Kind.BITWISE,
            _off_at_hc(_coop_fold),
            params=(Param("MAX_ROWS", 16, 1, 128),),
        ),
        "head_multimem_gather": Lever(
            Kind.FLAGGED,
            _flagged,
            requires=("step_loop_on_execution_stream",),
            conflicts=("lm_head_inbox",),
        ),
        # Served on sm103 TEP8 under F11 only (``modeling._SM103_TEP8_F11_OPT_IN``). Sampled
        # drafts (rejection sampling) on the draft head's lattice in one launch, the sm_103__tep
        # target's walk; against the built-in sharded sampled path they differ only where
        # exactly tied logits order differently (the built-in tops each shard first), so the
        # draws come from the same distributions. On only by its knob.
        "draft_head_sampled": Lever(Kind.FLAGGED, _flagged),
        "half_window_experts": Lever(
            Kind.COMPOSITION,
            _at_most("MAX_BATCH"),
            stock=_at_most("MAX_BATCH", requires_decode=False),
            params=(Param("MAX_BATCH", 8, 1, 64),),
        ),
        # sm107: measured on decode steps of 1..8 requests; its exchange and staging buffers
        # take 151 MiB of fabric memory per TP4 rank, which an engine admitting more requests
        # (a context worker among them) would hold without sampling a step on it. sm103 serves
        # the head at any capacity.
        "vocab_parallel_head": Lever(
            Kind.COMPOSITION,
            _sm107_at_most("MAX_BATCH"),
            stock=_sm107_at_most("MAX_BATCH", requires_decode=False),
            params=(Param("MAX_BATCH", 8, 1, 64),),
        ),
        # Yields to half_window_experts, which places each step's experts.
        "hot_replicas": Lever(
            Kind.COMPOSITION,
            unless_on(("half_window_experts",), _decoding("33..512-row decode steps")),
            stock=unless_on(("half_window_experts",), _always("33..512-row decode steps")),
            after=("half_window_experts",),
            conflicts=("half_window_experts",),
        ),
        "prefill_cutedsl_experts": Lever(
            Kind.COMPOSITION,
            _always("expert calls of 4096..8192 rows"),
            stock=_always("expert calls of 4096..8192 rows"),
        ),
        # The compositions' own paths: on wherever a composition serves them, under either
        # ``__DEFAULT``.
        "preattn_prep": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "swa_paged_decode": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "swa_block": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "wide_swa_block": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "full_attention_prep_append": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "full_attention_split_kv": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "full_attention_prep_fold": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "wide_full_attention": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "multi_request_split_kv": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "multi_request_prep_append": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "decode_kv_splits": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "mixed_step_gen_rows": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "dense_gemms": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "wide_dense_gemms": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "dense_gemm_prefetch": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "next_qkv_prefetch": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "batch_dense_gemms": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "post_attention_hop": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "wide_post_attention_hop": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "attention_output_into_hop": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "multi_request_post_attention_hop": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "projection_gathers": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "boundary_early_release": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "unpool_into_boundary": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "capture_fold": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "wide_projection_gathers": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "projection_publish": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "moe_prologue": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "pool_into_route": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "wide_prologue": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "finalize_transport": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "router_gemm": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "wide_moe_allreduce": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "finalize_two_shot": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "context_sequence_parallel": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "context_prep": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "replicated_experts": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "persistent_experts": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "wide_persistent_experts": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "three_window_placement": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "bf16_routed_experts": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "early_expert_ids": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "replicated_embedding": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "model_boundary": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "drafter_block_conv": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "drafter_block_decode": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "wide_drafter_window_attention": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "draft_head": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "wide_draft_topk": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "drafter_fc_shard": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "drafter_fc_inbox": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "fused_accept": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "drafter_fixed_gemms": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "context_kv_fork": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "drafter_window_compact": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "verify_fold": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "path_walk_tail": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "drafter_hops": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "wide_drafter_hops": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "drafter_pdl_chain": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "split_sampler": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "wide_split_sampler": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "deferred_input_prep": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
        "sampler_store": Lever(Kind.COMPOSITION, ALWAYS, stock=ALWAYS),
    }
)


def default_param(name: str, key: str) -> object:
    """Lever ``name``'s declared default for parameter ``key``.

    Raises:
        KeyError: when ``name`` declares no parameter ``key``.
    """
    rule = LEVERS.get(name)
    if rule is None:
        raise KeyError(f"lever {name} declares no parameter {key}")
    return rule.param(key).default


def knob_name(name: str, key: Optional[str] = None) -> str:
    """The environment variable of lever ``name`` (or of its parameter ``key``)."""
    return PREFIX + name.upper() + ("" if key is None else SEP + key)


# --------------------------------------------------------------------------
# The environment
# --------------------------------------------------------------------------
def snapshot_of(environ: Mapping[str, str]) -> Dict[str, str]:
    """The variables of ``environ`` the resolver reads: lever knobs, retired names, facts.

    A lever knob set to an empty value is left out (unset); a retired name is kept
    whatever its value.
    """
    snapshot: Dict[str, str] = {}
    for name, value in environ.items():
        if name.startswith(PREFIX):
            if value.strip():
                snapshot[name] = value
        elif retired_replacement(name) is not None:
            snapshot[name] = value
        elif name in (KV_DEFER_CLOSE_ENV, UCX_RNDV_THRESH_ENV):
            snapshot[name] = value
    return snapshot


_SNAPSHOT: Optional[Mapping[str, str]] = None


def environment() -> Mapping[str, str]:
    """The snapshot of this process's environment, read on the first call and never again."""
    global _SNAPSHOT
    if _SNAPSHOT is None:
        _SNAPSHOT = types.MappingProxyType(snapshot_of(os.environ))
    return _SNAPSHOT


def facts_of(snapshot: Mapping[str, str]) -> Facts:
    """The two shared-path facts of ``snapshot``."""
    return Facts(
        kv_defer_close=snapshot.get(KV_DEFER_CLOSE_ENV) == "1",
        ucx_rndv_thresh_set=bool(snapshot.get(UCX_RNDV_THRESH_ENV, "").strip()),
    )


#: The prefix of every item ``tagged`` lists for the TP agreement.
AGREEMENT_TAG = "lever environment: "


def tagged(snapshot: Mapping[str, str]) -> List[str]:
    """``snapshot`` as items for ``dispatch.agreed_union``: every rank must list the same.

    The knobs and the retired names with their raw values, the facts as resolved.
    """
    facts = facts_of(snapshot)
    items = [
        f"{AGREEMENT_TAG}{name}={value}"
        for name, value in sorted(snapshot.items())
        if name not in (KV_DEFER_CLOSE_ENV, UCX_RNDV_THRESH_ENV)
    ]
    items.append(f"{AGREEMENT_TAG}{facts.describe()}")
    return items


@dataclasses.dataclass(frozen=True)
class Knobs:
    """The lever knobs of a snapshot, parsed and validated."""

    #: Lever name -> ``auto`` | ``on`` | ``off``.
    modes: Mapping[str, str]
    #: (lever name, parameter key) -> parsed value.
    params: Mapping[Tuple[str, str], object]
    default: str
    role: str
    #: The knobs as set (names under ``PREFIX``).
    raw: Mapping[str, str]


def parse_knobs(snapshot: Mapping[str, str], names: Iterable[str]) -> Knobs:
    """The lever knobs of ``snapshot`` for a registry of lever ``names``.

    Raises:
        ValueError: naming every retired switch that is set, every unknown name under
            ``PREFIX``, every value outside its set and every parameter outside its range
            or on a lever that declares no such parameter.
    """
    names = frozenset(names)
    errors: List[str] = []
    for name in sorted(snapshot):
        replacement = retired_replacement(name)
        if replacement is not None:
            errors.append(f"{name} is retired (use {replacement})")
    modes: Dict[str, str] = {}
    params: Dict[Tuple[str, str], object] = {}
    default, role = ON, AUTO
    raw: Dict[str, str] = {}
    for name in sorted(snapshot):
        if not name.startswith(PREFIX):
            continue
        value = snapshot[name].strip().lower()
        raw[name] = snapshot[name].strip()
        rest = name[len(PREFIX) :]
        if rest == "_DEFAULT":
            if value not in DEFAULT_VALUES:
                errors.append(f"{name}={value!r}: expected one of {list(DEFAULT_VALUES)}")
            default = value
            continue
        if rest == "_ROLE":
            allowed = [AUTO] + [r.value for r in Role if r is not Role.UNKNOWN]
            if value not in allowed:
                errors.append(f"{name}={value!r}: expected one of {allowed}")
            role = value
            continue
        lever_part, sep, key = rest.partition(SEP)
        lever = lever_part.lower()
        if rest.startswith("_") or lever not in names or lever.upper() != lever_part:
            close = difflib.get_close_matches(lever, sorted(names), n=1)
            hint = f" (did you mean {knob_name(close[0])}?)" if close else ""
            errors.append(f"{name}: no lever of this target is named {lever!r}{hint}")
            continue
        if not sep:
            if value not in LEVER_VALUES:
                errors.append(f"{name}={value!r}: expected one of {list(LEVER_VALUES)}")
            else:
                modes[lever] = value
            continue
        rule = LEVERS.get(lever)
        declared = [param.key for param in rule.params] if rule is not None else []
        if key not in declared:
            errors.append(
                f"{name}: lever {lever} declares "
                + (f"the parameters {declared}" if declared else "no parameter")
            )
            continue
        try:
            params[(lever, key)] = rule.param(key).parse(snapshot[name])
        except ValueError as error:
            errors.append(f"{name}: {error}")
    if errors:
        raise ValueError("; ".join(errors))
    return Knobs(modes, params, default, role, raw)


def no_composition_notes(snapshot: Mapping[str, str], names: Iterable[str]) -> List[str]:
    """For a deployment without a composition: validate ``snapshot``, then say what it sets.

    Raises:
        ValueError: as ``parse_knobs``.
    """
    knobs = parse_knobs(snapshot, names)
    return [
        f"{name}={value} has no effect without a composition" for name, value in knobs.raw.items()
    ]


# --------------------------------------------------------------------------
# The deployment
# --------------------------------------------------------------------------
def arena_of(spec_worker, draft_model, paged_backends: Sequence[str]) -> Arena:
    """The drafter context arena the DFlash worker will keep, by its own predicate.

    ``paged`` when the drafter attention backend is one of ``paged_backends``
    (``speculative.dflash._PAGED_ATTENTION_BACKENDS``) or the drafter asks for pages
    (``_paged_ctx_cache``); else ``windowed`` when the worker windows its arena; else
    ``dense``. An ``AUTO`` worker backend is the drafter's, as the worker resolves it at
    the drafter's first forward.
    """
    backend = getattr(spec_worker, "_dflash_attention_backend", None)
    if backend == "AUTO":
        backend = getattr(draft_model, "dflash_attention_backend", backend)
    if backend in tuple(paged_backends) or getattr(draft_model, "_paged_ctx_cache", False):
        return Arena.PAGED
    if getattr(spec_worker, "windowed_ctx_arena", False):
        return Arena.WINDOWED
    return Arena.DENSE


def worker_arena(spec_worker) -> Optional[Arena]:
    """The arena the DFlash worker built, once it has (None before its first drafter step)."""
    if not getattr(spec_worker, "_ctx_buf_inited", False):
        return None
    if getattr(spec_worker, "_ctx_paged", False):
        return Arena.PAGED
    if getattr(spec_worker, "_ctx_base", None) is not None:
        return Arena.WINDOWED
    return Arena.DENSE


#: The role source of a server with a cache transceiver and no role hint.
DISAGGREGATED_UNHINTED = "no hint on a disaggregated server"


def role_of(snapshot: Mapping[str, str], disaggregated: Optional[bool]) -> Tuple[Role, str]:
    """The server's role and where it came from.

    The hint ``ROLE_KNOB`` wins when set. Otherwise ``agg`` without a cache transceiver,
    and ``unknown`` with one or without engine facts.

    Raises:
        ValueError: for a hint the server contradicts: ``agg`` with a cache transceiver,
            ``ctx`` or ``gen`` without one.
    """
    hint = snapshot.get(ROLE_KNOB, AUTO).strip().lower() or AUTO
    if hint != AUTO:
        role = Role(hint)
        if role is Role.AGG and disaggregated is True:
            raise ValueError(f"{ROLE_KNOB}=agg on a server with a cache transceiver")
        if role in (Role.CTX, Role.GEN) and disaggregated is False:
            raise ValueError(f"{ROLE_KNOB}={hint} on a server without a cache transceiver")
        return role, "hint"
    if disaggregated is None:
        return Role.UNKNOWN, "no engine facts"
    if disaggregated:
        return Role.UNKNOWN, DISAGGREGATED_UNHINTED
    return Role.AGG, "no cache transceiver"


def deployment_of(
    model_config, compute_capability, arena: Arena, engine_facts, snapshot: Mapping[str, str]
) -> Deployment:
    """The ``Deployment`` of a model: its config's mapping, the device, the arena and the engine.

    ``engine_facts`` carries ``max_batch_size``, ``max_num_tokens`` and ``disaggregated``
    (``_router_index.DeploymentFacts``), or is None when the target class was built without
    them.

    Raises:
        ValueError: as ``role_of``.
    """
    major, minor = compute_capability
    role, source = role_of(snapshot, getattr(engine_facts, "disaggregated", None))
    return Deployment(
        sm=10 * int(major) + int(minor),
        tp=int(model_config.mapping.tp_size),
        max_batch_size=getattr(engine_facts, "max_batch_size", None),
        max_num_tokens=getattr(engine_facts, "max_num_tokens", None),
        role=role,
        role_source=source,
        arena=arena,
        facts=facts_of(snapshot),
    )


# --------------------------------------------------------------------------
# The table
# --------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class LeverTable:
    """Every served lever's decision, the deployment it was resolved for, and the knobs set."""

    deployment: Deployment
    #: Served lever name -> its decision, in registry order.
    decisions: Mapping[str, Decision]
    #: The rule-table levers the composition does not serve.
    unserved: FrozenSet[str]
    #: The knobs as set (names under ``PREFIX``).
    knobs: Mapping[str, str]
    #: ``__DEFAULT``: ``on`` or ``off``.
    default: str = ON
    #: Things the log should say as warnings (an unknown role, ``on`` outside a gate, ...).
    warnings: Tuple[str, ...] = ()

    def on(self, name: str) -> bool:
        decision = self.decisions.get(name)
        return decision is not None and decision.on

    def param(self, name: str, key: str) -> object:
        """``name``'s resolved parameter ``key``, or its default when ``name`` is not served.

        Raises:
            KeyError: when ``name`` declares no parameter ``key``.
        """
        decision = self.decisions.get(name)
        if decision is not None and key in decision.params:
            return decision.params[key]
        return default_param(name, key)

    def paths(self) -> FrozenSet[str]:
        """The levers on: closed under ``depends_on`` and ``Lever.requires`` by construction."""
        return frozenset(name for name, decision in self.decisions.items() if decision.on)

    def describe(self) -> Tuple[str, ...]:
        """The log lines of the table (without the log tag)."""
        knobs = ", ".join(f"{name}={value}" for name, value in self.knobs.items()) or "none"
        lines = [
            f"levers: {self.deployment.describe()}; default {self.default}; facts: "
            f"{self.deployment.facts.describe()}; knobs set: {knobs}"
        ]
        for name, decision in self.decisions.items():
            lever = LEVERS.get(name)
            kind = lever.kind.value if lever is not None else "composition"
            lines.append(
                f"lever {name} {ON if decision.on else OFF} ({decision.source}: {decision.why})"
                + (f" {dict(decision.params)}" if decision.params else "")
                + f" [{kind}]"
            )
        if self.unserved:
            lines.append(
                f"levers not served at sm{self.deployment.sm} tep{self.deployment.tp}: "
                + ", ".join(name for name in LEVERS if name in self.unserved)
            )
        lines.append(f"lever table json (resolved): {self.as_json()}")
        return tuple(lines)

    def as_json(self, installed: Optional[Mapping[str, bool]] = None) -> str:
        """The table as one JSON line; with ``installed``, each lever's install outcome too.

        A lever without a reported outcome counts as installed when it resolved on.
        """
        levers = {}
        params = {}
        for name, decision in self.decisions.items():
            entry = {"resolved": ON if decision.on else OFF, "source": decision.source}
            if installed is not None:
                entry["installed"] = bool(installed.get(name, decision.on))
            levers[name] = entry
            if decision.params:
                params[name] = {
                    key: list(value) if isinstance(value, tuple) else value
                    for key, value in decision.params.items()
                }
        table = {
            "deployment": self.deployment.as_dict(),
            "facts": dataclasses.asdict(self.deployment.facts),
            "default": self.default,
            "knobs": dict(self.knobs),
            "params": params,
            "levers": levers,
        }
        return json.dumps(table, sort_keys=True, separators=(",", ":"))


def _order(
    served: FrozenSet[str],
    depends_on: Mapping[str, Sequence[str]],
    requires: Mapping[str, Sequence[str]],
) -> List[str]:
    """``served`` in an order where every lever follows what it builds on, requires or reads.

    Ties keep the registry order of ``depends_on``.
    """
    registry = [name for name in depends_on if name in served]
    edges = {
        name: {
            other
            for other in (
                *depends_on[name],
                *requires.get(name, ()),
                *(LEVERS[name].requires if name in LEVERS else ()),
                *(LEVERS[name].after if name in LEVERS else ()),
            )
            if other in served and other != name
        }
        for name in registry
    }
    ordered: List[str] = []
    done: set = set()
    while len(ordered) < len(registry):
        ready = [name for name in registry if name not in done and edges[name] <= done]
        if not ready:
            raise RuntimeError(
                f"lever dependencies form a cycle among {sorted(set(registry) - done)}"
            )
        ordered.append(ready[0])
        done.add(ready[0])
    return ordered


def resolve(
    deployment: Deployment,
    served: Iterable[str],
    structural: Mapping[str, str],
    snapshot: Mapping[str, str],
    depends_on: Mapping[str, Sequence[str]],
    requires: Optional[Mapping[str, Sequence[str]]] = None,
) -> LeverTable:
    """The lever table of ``deployment`` for the composition's ``served`` levers.

    ``structural`` maps each lever a structural rule excludes to the reason;
    ``depends_on`` is the registry (``dispatch.DEPENDS_ON``: every lever and what it
    builds on); ``requires`` adds the deployment's own requirements
    (``dispatch.structural_rules``). See the module docstring for the order.

    Raises:
        ValueError: on every error of the module docstring, all named in one message.
    """
    knobs = parse_knobs(snapshot, depends_on)
    served = frozenset(served)
    decisions, errors, warnings = _resolve_pass(
        deployment, served, structural, knobs, depends_on, dict(requires or {})
    )
    if errors:
        raise ValueError("; ".join(errors))
    ordered = {name: decisions[name] for name in depends_on if name in decisions}
    return LeverTable(
        deployment=deployment,
        decisions=types.MappingProxyType(ordered),
        unserved=frozenset(LEVERS) - served,
        knobs=types.MappingProxyType(dict(knobs.raw)),
        default=knobs.default,
        warnings=tuple(warnings),
    )


def _resolve_pass(
    deployment: Deployment,
    served: FrozenSet[str],
    structural: Mapping[str, str],
    knobs: Knobs,
    depends_on: Mapping[str, Sequence[str]],
    requires: Mapping[str, Sequence[str]],
) -> Tuple[Dict[str, Decision], List[str], List[str]]:
    """Every served lever's decision, the errors and the warnings."""
    requires = dict(requires or {})
    served = frozenset(served)
    needed = _built_on(
        {name for name, mode in knobs.modes.items() if mode == ON}, depends_on, requires
    )
    d = deployment
    errors: List[str] = []
    warnings: List[str] = []
    transfers_kv = d.role in (Role.GEN, Role.CTX) or (
        d.role is Role.UNKNOWN and d.role_source == DISAGGREGATED_UNHINTED
    )
    if d.facts.ucx_rndv_thresh_set and transfers_kv:
        errors.append(
            f"{UCX_RNDV_THRESH_ENV} is set on a {d.role.value} server with a cache transceiver: "
            "it would move this process's KV-transfer rendezvous too"
        )
    if d.role is Role.UNKNOWN:
        warnings.append(
            f"role unknown ({d.role_source}): counted as a decoding server; set {ROLE_KNOB}"
        )
    decisions: Dict[str, Decision] = {}
    t = Resolving(served, decisions)
    for name in _order(served, depends_on, requires):
        lever = LEVERS.get(name)
        mode = knobs.modes.get(name)
        params = {
            param.key: knobs.params.get((name, param.key), param.default_of(d))
            for param in (lever.params if lever is not None else ())
        }
        t.pending = (name, params)
        decision = _decide(
            name,
            lever,
            mode,
            knobs.default,
            params,
            d,
            t,
            structural,
            depends_on,
            requires,
            needed,
        )
        if mode == ON and not decision.on:
            errors.append(f"{knob_name(name)}=on, but {decision.why}")
        if (
            mode == ON
            and decision.on
            and lever is not None
            and lever.kind is Kind.NUMERIC
            and not any(gate.holds(d) for gate in lever.gates)
        ):
            warnings.append(
                f"{knob_name(name)}=on outside its accuracy gates ("
                + "; ".join(gate.scope for gate in lever.gates)
                + ")"
            )
        decisions[name] = decision
    for name, decision in decisions.items():
        rule = LEVERS.get(name)
        if not decision.on or rule is None:
            continue
        for other in rule.conflicts:
            if other in decisions and decisions[other].on:
                errors.append(
                    f"{name} ({decision.source}) and {other} ({decisions[other].source}) cannot "
                    f"both be on; set {knob_name(other)}=off or {knob_name(name)}=off"
                )
    # The MXFP8 copy takes any call of MIN_ROWS rows or more, context rows or not.
    fp8 = decisions.get("context_fp8_dense")
    if fp8 is not None and fp8.on and d.decodes() and d.reaches(int(fp8.params["MIN_ROWS"])):
        errors.append(
            f"{knob_name('context_fp8_dense')}=on, but decode steps of {fp8.params['MIN_ROWS']} "
            f"rows or more are reachable at max_batch_size {_count(d.max_batch_size)}, and the "
            f"MXFP8 copy would take them too; set {knob_name('context_fp8_dense', 'MIN_ROWS')} "
            f"above max_batch_size * {d.rows_per_request}"
        )
    for name, mode in knobs.modes.items():
        if name in served:
            continue
        if mode == ON:
            errors.append(
                f"{knob_name(name)}=on, but the composition at sm{d.sm} tep{d.tp} does not "
                f"serve {name}"
            )
        else:
            warnings.append(f"{knob_name(name)}={mode} has no effect: {name} is not served here")
    for name, key in knobs.params:
        if name not in served:
            warnings.append(f"{knob_name(name, key)} has no effect: {name} is not served here")
    return decisions, errors, warnings


def _built_on(
    names: Iterable[str],
    depends_on: Mapping[str, Sequence[str]],
    requires: Mapping[str, Sequence[str]],
) -> FrozenSet[str]:
    """Every lever ``names`` build on or require, transitively (``names`` themselves excluded)."""
    found: set = set()
    stack = list(names)
    while stack:
        name = stack.pop()
        for other in (
            *depends_on.get(name, ()),
            *requires.get(name, ()),
            *(LEVERS[name].requires if name in LEVERS else ()),
        ):
            if other not in found:
                found.add(other)
                stack.append(other)
    return frozenset(found)


def _decide(
    name: str,
    lever: Optional[Lever],
    mode: Optional[str],
    default: str,
    params: Mapping[str, object],
    d: Deployment,
    t: Resolving,
    structural: Mapping[str, str],
    depends_on: Mapping[str, Sequence[str]],
    requires: Mapping[str, Sequence[str]],
    needed: FrozenSet[str] = frozenset(),
) -> Decision:
    """One lever's decision, from the decisions already made (``resolve``'s order).

    ``needed`` are the levers a lever turned on by its knob builds on or requires: they come on
    with it (where they can run).
    """
    if name in structural:
        return Decision(name, False, "structural", structural[name], params)
    for other in depends_on[name]:
        if not t.on(other):
            return Decision(
                name, False, "dependency", f"it builds on {other}, which is off", params
            )
    for other in (*requires.get(name, ()), *(lever.requires if lever is not None else ())):
        if not t.on(other):
            return Decision(name, False, "dependency", f"it requires {other}, which is off", params)
    if lever is not None and lever.excluded is not None:
        reason = lever.excluded(d, t)
        if reason is not None:
            return Decision(name, False, "structural", reason, params)
    if mode == OFF:
        return Decision(name, False, "knob", f"{knob_name(name)}=off", params)
    if mode == ON:
        return Decision(name, True, "knob", f"{knob_name(name)}=on", params)
    if name in needed:
        return Decision(name, True, "knob", "a lever turned on by its knob needs it", params)
    if lever is None:
        raise RuntimeError(f"{name} is served but has no row in LEVERS")
    if default == OFF:
        if lever.stock is None:
            return Decision(name, False, "stock", f"{DEFAULT_KNOB}=off", params)
        on, why = lever.stock(d, t, params)
        return Decision(name, on, "stock", f"{DEFAULT_KNOB}=off, its upstream rule: {why}", params)
    on, why = lever.on_by_default(d, t, params)
    return Decision(name, on, "default", why, params)
