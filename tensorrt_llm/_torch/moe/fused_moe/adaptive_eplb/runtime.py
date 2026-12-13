# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Runtime of adaptive EPLB: statistics windows, the decision process and installs.

The main thread advances the runtime once per executor step and never waits; a worker thread runs
the blocking work (the all-gathers, the decision process's messages, the expert copies). The
requests' progress at a close is read on the main thread, at the call it is given for. A window
below the most rows per forward the run counted counts on past checkpoints, closing at the first
that has a decision's rows. Every rank decides alike in its
own decision process. An install copies new replicas into free slots, and its route tables take
effect from the call after every rank's copies finished; ranks whose decisions differ stop the run
before that. The decision process imports this module with only torch, numpy and this package
available, so import other ``tensorrt_llm`` modules inside functions.
"""

from __future__ import annotations

import atexit
import contextlib
import dataclasses
import functools
import hashlib
import itertools
import math
import mmap
import os
import queue
import socket
import struct
import subprocess  # nosec B404 - starts decision_main.py under sys.executable: fixed argv, no shell
import sys
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from multiprocessing.connection import Connection
from multiprocessing.reduction import ForkingPickler
from statistics import NormalDist
from typing import TYPE_CHECKING

import numpy as np
import torch

from .policy import (
    BucketEntry,
    EvaluationScheduler,
    ExpertGeometry,
    InstallFit,
    TimeModel,
    ValueCounts,
    active_slots,
    agreed_timings,
    build_route_tables,
    choose_layers_to_install,
    evaluate_window_gains,
    plan_layout,
    price_window_launches,
    slot_rows,
    solve_shares,
)

if TYPE_CHECKING:
    from .balancer import AdaptiveMoeLayerLoadBalancer
    from .transport import PeerSlotTransport

    Gather = Callable[[torch.Tensor, list[torch.Tensor], threading.Event], None]
    GenerationProgress = Callable[[int, int], tuple[int, int, int]]

_DECISION_MAIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "decision_main.py")
CLOSE_WAIT_S = 30.0
"""float: Seconds a close waits for the worker thread and decision process to end."""
GATHER_SLICE_S = 1.0
"""float: Seconds of one poll slice in an all-gather or decision pipe wait."""
DECISION_TIMEOUT_S = 60.0
"""float: Seconds ``DecisionProcess.ask`` waits for an answer before closing and raising."""


class GatherStopped(RuntimeError):
    """Raised when a statistics all-gather is cooperatively cancelled during shutdown."""


LAUNCH_SLOTS = 64
"""int: Distinct launch-row sizes a rank's window statistics carry exact forward counts for."""

_SCALAR_FIELDS = (
    "remaining",
    "requests",
    "accepted",
    "stats_copy_ms",
    "applied",
    "applied_layers",
    "applied_ms",
    # This rank's StepTimes.summary: its steps' wall times since the tables last applied, and before.
    *(f"step_{name}" for name in ("epoch", "base_ms", "post_ms", "compared", "base", "post")),
    "step_spread_ms",
    "launch_open",
    "launch_calls",
    "launch_eligible",
    "launch_rows_min",
    "launch_rows_max",
)

FIELDS = (
    *_SCALAR_FIELDS,
    *(f"launch_{kind}_{i}" for i in range(LAUNCH_SLOTS) for kind in ("rows", "count")),
)
"""tuple: The values at the end of a rank's window statistics, the float32 array the ranks
all-gather, which holds ``rows [L, E] | forwards [L] | applied window [L] | FIELDS``. The applied
windows, ``applied`` and ``step_epoch`` are window numbers, sent as their :func:`window_code`.

``remaining``, ``requests`` and ``accepted`` sum the tokens the generation requests still have to
produce, the requests, and the tokens they accept per step. ``stats_copy_ms`` is the GPU time of
copying the statistics; ``applied``, ``applied_layers`` and ``applied_ms`` are the window, layer
count and GPU time of the last route tables applied. ``launch_rows_min`` and ``launch_rows_max``
are the fewest and most rows a GPU's MoE launch took in the forwards the rank counted in the window
(the busiest rank's tokens of each forward times top-k, which size its CUDA graph bucket), both 0
when it recorded none (:meth:`AdaptiveRuntime.observe_launch`), followed by up to
:data:`LAUNCH_SLOTS` ``(rows, count)`` pairs of the distinct launch sizes counted.
"""
ROW = ("copied_call", "moved", "copy_ms", "digest")
"""tuple: The float64 values a rank all-gathers after its copies of an update ran: the call they
finished in (-1: the copies failed, -2: the rank's decision failed), the layers it moved, their copy
time and the update's digest."""
REASONS = (
    "no_rows",
    "sizing",
    "untrusted_calibration",
    "no_payback",
    "shares_only",
    "install",
    "rollback",
    "beyond_calibration",
    "mixed_buckets",
    "no_kernel_calibration",
)
"""tuple: Why a window installs or not: a rank counted no forward of some layer, the window only
sized the next one, a bucket's calibrated time model failed its hold-out check, no layer repays its
copy, new shares on the installed layouts (no copy), new layouts, a rollback after slower steps
(``_Decider.verdict``), a counted forward's launch beyond the largest calibrated bucket or kernel,
counted forwards whose launches span buckets without forward counts, or a launch on a kernel that
no bucket was calibrated on."""
CHECK = ("window_rows", "window_forwards", "recent_rows", "recent_forwards")
"""tuple: The float64 values a rank all-gathers at a checkpoint of its open window, as many as a
:data:`ROW`: the mean over the layers of the rows it counted since the window opened and its fewest
forwards of a layer since then, and the same since the window's previous checkpoint."""


WINDOW_CODES = 1 << 24
"""int: Window numbers travel in the float32 window statistics modulo this, the integers a float32
holds exactly; a window number itself passes 2**24 within weeks of short windows."""


def window_code(windows: float | np.ndarray) -> float | np.ndarray:
    """What the window statistics carry of window numbers: each modulo :data:`WINDOW_CODES`, and
    ``-1`` (no window) as it is."""
    codes = np.where(np.asarray(windows) < 0, -1.0, np.mod(windows, WINDOW_CODES))
    return codes if codes.ndim else float(codes)


def window_of(codes: np.ndarray, window: int) -> np.ndarray:
    """The window numbers ``codes`` (:func:`window_code`) stand for in the statistics of
    ``window``: the latest window up to it with each code (exact for one fewer than
    :data:`WINDOW_CODES` windows back), and ``-1`` as it is."""
    codes = np.asarray(codes).astype(np.int64)
    return np.where(codes < 0, -1, window - np.mod(window - codes, WINDOW_CODES))


def window_forwards(rows_per_forward: float, experts: int, rows_per_expert: int) -> int:
    """Forwards a window needs to collect ``rows_per_expert`` rows per expert."""
    return max(1, math.ceil(rows_per_expert * experts / rows_per_forward))


def window_stats_size(layers: int, experts: int) -> int:
    return layers * (experts + 2) + len(FIELDS)


def checkpoint_verdict(rows: np.ndarray, target: float) -> str | None:
    """What a checkpoint of a window decides from every rank's :data:`CHECK` row (``[ep_size, 4]``):
    ``"recent"`` once the rows since the previous checkpoint reach ``target`` rows of a layer (a
    batch that filled again: the decision takes those alone), ``"window"`` once the window's do,
    else ``None``: the window counts on. A span in which a rank counted no forward of some layer
    decides nothing."""
    col = {name: rows[:, i] for i, name in enumerate(CHECK)}
    for span in ("recent", "window"):
        if col[f"{span}_forwards"].min() >= 1 and col[f"{span}_rows"].sum() >= target:
            return span
    return None


@dataclass(frozen=True)
class DecisionConfig:
    """Inputs of the decision process; ``home_layouts`` is ``[L, num_slots]`` int64 and
    ``copy_ms`` the copy time per replica measured at start-up, which stays among the install
    timings the copies are priced by."""

    geometry: ExpertGeometry
    model: TimeModel
    home_layouts: np.ndarray
    ep_rank: int
    ranks_per_node: int
    rows_per_expert: int  # MoeAdaptiveLoadBalancerConfig.rows_per_expert
    stats_fd: int = -1
    copy_ms: float | None = None
    # Standard errors by which the steps after an apply must be slower, or gain less than predicted,
    # to roll it back; 0: never.
    step_z: float = 0.0
    unhinted_launches: bool = False


@dataclass
class LayoutUpdate:
    """The decision of one window.

    It holds the new route tables of the chosen layers, the layers whose layout changes
    (``moved``, copied as one timed batch) and the expert copies this rank makes for them
    (``copy_items``). ``digest`` lets the ranks check that they all decided the same.

    What the decision log and the iteration statistics report of it: ``reason`` (one of
    :data:`REASONS`), the predicted gain of the chosen layers in ms per decode step, the replicas
    every rank together copies per moved layer, the window's imbalance (the mean over the layers
    of the busiest GPU's rows over the mean GPU's, at the layouts in use; ``None`` without rows),
    and the ``state`` the decision leaves: ``enabled`` while a layer holds replicas, else ``home``
    (every layer back on its original layout, which ``reason`` explains); and the entries the run's
    timings take in the decision process (``_Decider.timing_values``).
    """

    window: int
    copy_items: dict[int, list[tuple[int, int, int]]] = field(default_factory=dict)
    tables: dict[int, np.ndarray] = field(default_factory=dict)
    moved: list[int] = field(default_factory=list)
    digest: int = 0
    reason: str = "no_rows"
    gain_ms: float = 0.0
    replicas: dict[int, int] = field(default_factory=dict)
    imbalance: float | None = None
    state: str = "home"
    timing_values: int = 0
    # Whether the steps after its tables apply still compare with the steps of the check in progress
    # (_Decider.watch), and the check this window looked at: (verdict, ms slower, its SE).
    keep_baseline: bool = False
    step_check: tuple[str, float, float] | None = None
    # Set on the rank whose decision process failed to give this window's decision: its install
    # sends the failure in the ROW all-gather its peers wait in, and every rank stops on it.
    failure: str | None = None

    @property
    def empty(self) -> bool:
        """Whether the update publishes no route tables and moves no layer: it changes nothing."""
        return not self.tables and not self.moved

    def fingerprint(self) -> int:
        """48-bit digest (exact in a float64) of the tables and moved layers every rank shares."""
        digest = hashlib.blake2b(digest_size=6)
        for layer in sorted(self.tables):
            digest.update(np.int64(layer).tobytes() + self.tables[layer].tobytes())
        digest.update(np.asarray(self.moved, dtype=np.int64).tobytes())
        return int.from_bytes(digest.digest(), "little")


def copy_items(
    old: np.ndarray, new: np.ndarray, geometry: ExpertGeometry, rank: int, ranks_per_node: int
) -> list[tuple[int, int, int]]:
    """``(dst_local_slot, src_rank, src_local_slot)`` of every expert ``rank`` copies from ``old``
    to ``new``, from its own node first. Raises ``ValueError`` when a destination is not free."""
    local = geometry.local_slots
    node = rank // ranks_per_node
    items = []
    for slot in range(rank * local, (rank + 1) * local):
        expert = int(new[slot])
        if expert < 0 or old[slot] == expert:
            continue
        if old[slot] >= 0:
            raise ValueError(f"slot {slot} holds expert {old[slot]}, not free for expert {expert}")
        holders = np.flatnonzero(old == expert)
        src = int(min(holders, key=lambda s: (s // local // ranks_per_node != node, s)))
        items.append((slot - rank * local, src // local, src % local))
    return items


STEP_SAMPLES = 1024
"""int: Step times a :class:`StepTimes` keeps per batch, before and after an apply (memory only)."""
STEP_MIN = 3
"""int: The fewest step times a check compares on either side: the fewest whose median ignores one
slow step."""
STEP_QUANTILE = 0.25
"""float: The quantile of the step times a check compares. A host stall or the end of a batch makes
some steps slower, all above it while they are fewer than three in four; a layout moves them all."""
_NORMAL = NormalDist()
STEP_QUANTILE_SE = math.sqrt(STEP_QUANTILE * (1 - STEP_QUANTILE)) / _NORMAL.pdf(
    _NORMAL.inv_cdf(STEP_QUANTILE)
)
"""float: The standard error of that quantile of n normal step times, in their standard deviations
times sqrt(n) (1.36)."""
STEP_SPREAD = 1.0 / (_NORMAL.inv_cdf(0.5) - _NORMAL.inv_cdf(STEP_QUANTILE))
"""float: A standard deviation of normal step times in medians less that quantile (1.48)."""


class StepTimes:
    """The wall time of this rank's steady generation steps, as the time between two calls of
    :meth:`AdaptiveRuntime.boundary` whose steps served the same number of generation requests (the
    key), kept per key with the call they ended at: ``post`` since the route tables last applied,
    ``base`` before. The steps while an install's copies run time nothing (``paused``), and a step
    of another number of requests ends the steady batch: the steps of the one before compare with
    none after it.

    Within a batch the steps drift (its requests' KV caches grow) and wander, which a comparison of
    the steps after an apply with those before it would take for the layout's doing. So each run of
    steps between two applies (a segment, whose layouts do not change) leaves its own trend: the
    slope between the :data:`STEP_QUANTILE` of its two halves, weighted by its precision
    (``trends`` sums them per key). The comparison carries the base along their mean slope
    and widens by their dispersion beyond the steps' own (:meth:`summary`)."""

    def __init__(self, keep: int = STEP_SAMPLES) -> None:
        self.keep = keep
        self.base: dict[int, deque] = {}
        self.post: dict[int, deque] = {}
        self.trends: dict[int, list[float]] = {}  # key: segments, sums of w, w*slope, w*slope**2
        self.base_trend: dict[int, tuple[float, float] | None] = {}  # key: the base segment's own
        self.epoch = -1.0  # the window whose route tables the post steps ran under
        self.last: tuple[float, int | None] | None = None
        self.key: int | None = None  # of the steady batch
        self.paused = False
        self.calls = 0  # calls so far: a step's position in the batch

    def call(self, now: float, key: int | None) -> None:
        """A call at ``now`` (seconds) whose step serves ``key`` requests (None: no steady step)."""
        last, self.last = self.last, (now, key)
        self.calls += 1
        if key is not None and key != self.key:  # another steady batch: start afresh
            self.base, self.post, self.trends, self.base_trend = {}, {}, {}, {}
            self.key = key
        if last is not None and key is not None and last[1] == key and not self.paused:
            post = self.post.setdefault(key, deque(maxlen=self.keep))
            post.append((self.calls, 1e3 * (now - last[0])))

    def applied(self, window: int, keep_baseline: bool) -> None:
        """Route tables of ``window`` apply at this call: the steps since the last apply are the
        baseline of the next ones, unless the baseline of a check in progress stays; their segment
        ends, and its trend counts on."""
        fits = {key: segment_trend(step_array(steps)) for key, steps in self.post.items()}
        for key, fit in fits.items():
            if fit is not None:
                sums = self.trends.setdefault(key, [0.0, 0.0, 0.0, 0.0])
                for i, value in enumerate((1.0, fit[1], fit[1] * fit[0], fit[1] * fit[0] ** 2)):
                    sums[i] += value
        if not keep_baseline:
            self.base, self.base_trend = self.post, fits
        self.post, self.epoch, self.paused, self.last = {}, float(window), False, None

    def summary(self) -> tuple[float, ...]:
        """``(epoch, base ms, post ms, compared, base steps, post steps, spread ms)`` of the key
        with the most steps on both sides: the :data:`STEP_QUANTILE` of the base and of the post
        steps, both less the batch's trend, and the spread of a step (:data:`STEP_SPREAD` times
        their median less that quantile, pooled), which estimates its standard deviation.

        The trend is the mean slope of the batch's segments (the post steps' too), taken to hold
        from the base steps to the post ones; ``compared`` is the base steps' count whose quantile
        has the error of their level carried to the post steps' centre, the slope's error included.
        The spread widens by the segments' slopes' dispersion beyond what it alone would give them
        (a batch whose steps wander), and by as much as the base's or the post steps' own slope is
        off the mean (a step change within them: one the apply made would be between them).
        Without a segment long enough for a trend, the latest as many base steps as post ones
        compare as they are."""
        keys = set(self.base) | set(self.post)
        sizes = {k: (len(self.base.get(k, ())), len(self.post.get(k, ()))) for k in keys}
        key = max(keys, key=lambda k: (min(sizes[k]), sizes[k][0], k), default=None)
        if key is None:
            return (self.epoch, 0.0, 0.0, 0, 0, 0, 0.0)
        n_base, n_post = sizes[key]
        m = min(n_base, n_post)
        if not m:
            return (self.epoch, 0.0, 0.0, 0, n_base, n_post, 0.0)
        base, post = step_array(self.base[key]), step_array(self.post[key])
        count, weight, moment, square = self.trends.get(key, (0.0, 0.0, 0.0, 0.0))
        fit = segment_trend(post)
        if fit is not None:
            count, weight, moment = count + 1, weight + fit[1], moment + fit[1] * fit[0]
            square += fit[1] * fit[0] ** 2
        slope = centre = 0.0
        if weight > 0.0:
            slope, centre = moment / weight, base[:, 0].mean()
            reach = post[:, 0].mean() - centre
            compared = 1.0 / (1.0 / n_base + reach**2 / weight)
        else:  # no trend to carry the base by
            base, compared = base[-m:], float(m)
        level, spread = [], 0.0
        for steps in (base, post):
            times = steps[:, 1] - slope * (steps[:, 0] - centre)
            low, mid = np.quantile(times, [STEP_QUANTILE, 0.5])
            level.append(float(low))
            spread += len(times) * (STEP_SPREAD * (mid - low)) ** 2
        spread = math.sqrt(spread / (len(base) + n_post))
        if weight > 0.0 and spread > 0.0:
            # The slopes' dispersion, and the base's and the post steps' own slopes off the mean, in
            # their SEs at that spread: a step change within either, not at the apply, widens it.
            unit = STEP_QUANTILE_SE * spread
            scatter = (square - moment**2 / weight) / (count - 1.0) if count > 1.0 else 0.0
            widen = [1.0, math.sqrt(max(scatter, 0.0)) / unit]
            for own in (self.base_trend.get(key), fit):
                if own is not None:
                    widen.append(abs(own[0] - slope) * math.sqrt(own[1]) / unit)
            spread *= max(widen)
        return (self.epoch, *level, compared, n_base, n_post, spread)


def step_array(steps: Sequence[tuple[int, float]]) -> np.ndarray:
    """``[n, 2]`` float64 of ``(call, ms)`` steps."""
    flat = np.fromiter(itertools.chain.from_iterable(steps), np.float64, 2 * len(steps))
    return flat.reshape(-1, 2)


def segment_trend(steps: np.ndarray) -> tuple[float, float] | None:
    """``(slope, weight)`` of one segment's ``[n, 2]`` ``(call, ms)`` steps: ms per call between
    the :data:`STEP_QUANTILE` of its first and second half, and its precision in the units of that
    quantile's variance (the run between the halves' centres squared over their 1/count sum), or
    None with fewer than ``STEP_MIN`` steps a half."""
    half = len(steps) // 2
    if half < STEP_MIN:
        return None
    first, second = steps[:half], steps[half:]
    run = second[:, 0].mean() - first[:, 0].mean()
    early, late = (np.quantile(part[:, 1], STEP_QUANTILE) for part in (first, second))
    return (late - early) / run, run**2 / (1.0 / half + 1.0 / len(second))


@dataclass
class _Check:
    """The decisions whose step times are checked against the steps before the first of them."""

    windows: list[int]
    gain_ms: float  # predicted, ms per step
    restore: dict[int, tuple[np.ndarray, np.ndarray]]  # layer: (layout, shares) before the first
    written: np.ndarray  # [L, slots]: the slots an install copied into since
    kinds: set[tuple[int, str]]  # (bucket, "install" | "retire") of the decisions
    seen: int = -1  # post steps at the last look
    missed: bool = False  # slower or short of the gain at the last look: a second rolls back
    counted: int = 0  # post steps of its earlier changes, at their last looks


def _extract_window_launches(
    stats: np.ndarray, tail: dict, forwards: np.ndarray, at: int
) -> tuple[list[tuple[float, float]], tuple[float, float] | None]:
    """Certified ``((launch_rows, forwards), ...)`` of the window's interval, and ``(fewest, most)``
    bounds across every rank that recorded launches."""
    launched = tail["launch_rows_max"] > 0.0
    if not launched.any():
        return [], None
    bounds = (
        float(tail["launch_rows_min"][launched].min()),
        float(tail["launch_rows_max"][launched].max()),
    )
    if not math.isfinite(bounds[1]):
        return [], bounds
    pairs = stats[:, at : at + 2 * LAUNCH_SLOTS].astype(np.float64).reshape(len(stats), -1, 2)
    if (pairs[launched, 0, 1] <= 0.0).any():
        return [], bounds
    opens, spans, eligibles = (
        tail["launch_open"].astype(np.float64),
        tail["launch_calls"].astype(np.float64),
        tail["launch_eligible"].astype(np.float64),
    )
    if (spans > 0.0).any():
        if (
            (opens != opens[0]).any()
            or (spans != spans[0]).any()
            or (eligibles != eligibles[0]).any()
            or eligibles[0] <= 0.0
        ):
            return [], bounds
        eligible = float(eligibles[0])
    elif (forwards == forwards[0, 0]).all():
        eligible = float(forwards[0, 0])
    else:
        return [], bounds
    certified: list[tuple[float, float]] | None = None
    for rank in np.flatnonzero(launched).tolist():
        if not (forwards[rank] == eligible).all():
            continue
        hist = [(float(r), float(c)) for r, c in pairs[rank] if r > 0.0 and c > 0.0]
        if sum(c for _, c in hist) != eligible:
            continue
        if certified is None:
            certified = hist
        elif hist != certified:
            return [], bounds
    return ([] if certified is None else certified), bounds


class _Decider:
    """State of the decision process: the committed layouts and every timing of the run, kept as
    each distinct value and its count (the install timings per layer count), not one entry each."""

    def __init__(self, config: DecisionConfig, stats: np.ndarray) -> None:
        self.config = config
        self.stats = stats
        self.layout = np.array(config.home_layouts, dtype=np.int64)
        self.shares = (self.layout >= 0).astype(np.float64)
        self.committed = np.full(len(self.layout), -1)
        self.install_timings, self.install_group = InstallFit(), -1  # the last group counted
        self.stats_copies = ValueCounts()
        self.evaluations = EvaluationScheduler(config.model, config.geometry)
        self.active = active_slots(config.geometry)
        # The check of the step times after the latest layout changes (watch), the window of the
        # latest update with route tables, and the ms per step a layer's change must gain beyond
        # its prediction per (bucket, kind) of a change rolled back (penalty).
        self.check: _Check | None = None
        self.tables_window = -1
        self.penalties: dict[tuple[int, str], float] = {}
        # ms per replica of the timed copies; the start-up one always counts.
        self.copy_samples = ValueCounts([] if config.copy_ms is None else [config.copy_ms])
        # Calls from a window's close to the call its update applied, of every update, and of
        # those that copied fresh replicas (which shrink the payback horizon of fresh-slot copies).
        self.apply_lags = ValueCounts()
        self.copy_lags = ValueCounts()
        self.forwards = 1
        self.next_forwards: int | None = None
        self.open_call = 0
        self.awaiting_copy: dict[int, tuple] = {}
        # (window, rows per forward [L, E], the requests they stand for) of the last two windows.
        self.kept: deque[tuple[int, np.ndarray, float]] = deque(maxlen=2)
        self.close_requests = self.largest_change = 0.0
        # The most rows per forward a window counted, and the next window's checkpoints: every
        # so many forwards and the rows a checkpoint closes it at (decide), or None.
        self.most_rows = 0.0
        self.checkpoint: tuple[int, float] | None = None
        # Whether a window had a decision's rows, and until one did, the most rows a forward can
        # route (every rank at the largest calibrated bucket): no window counted the service's batch.
        self.sampled = False
        sizes = [size for size, *_ in config.model.scales]
        self.largest_rows = float(config.geometry.ep_size * max(sizes, default=0.0))
        # The latest window with a decision's rows (its rows per forward and priced buckets) and its
        # close: what a window short of them is priced against.
        self.full: tuple[np.ndarray, tuple[BucketEntry, ...]] | None = None
        self.full_close = 0

    def timing_values(self) -> int:
        """Entries the run's timings take: their distinct values and layer counts."""
        timings = (self.stats_copies.values, self.copy_samples.values, self.install_timings.sums)
        return sum(len(entries) for entries in timings)

    def handle(self, message: tuple) -> tuple:
        if message[0] == "window":
            update = self.decide(*message[1:])
            update.state = "enabled" if (self.layout != self.config.home_layouts).any() else "home"
            return ("update", update)
        return self.schedule(*message[1:])

    def schedule(self, window: int, rows: np.ndarray) -> tuple:
        """The next window's open call once every rank's copies of ``window`` ran."""
        col = {name: rows[:, i] for i, name in enumerate(ROW)}
        apply_call = int(col["copied_call"].max()) + 1
        per_rank = [[(window, int(n), float(ms))] for n, ms in zip(col["moved"], col["copy_ms"])]
        # got: the replicas the update's busiest receiving GPU copied
        close, growth, steps_left, got = self.awaiting_copy.pop(window)
        self.apply_lags.add(apply_call - close)
        if got:
            self.copy_lags.add(apply_call - close)
        for _, n, ms in agreed_timings(per_rank):
            if n:
                self.copy_samples.add(ms / got)
        self.forwards = self.next_forwards or self.forwards
        plan = self.evaluations.plan(
            apply_call,
            close,
            self.forwards,
            self.stats_copies,
            self.install_timings,
            growth,
            steps_left,
        )
        self.open_call = apply_call + plan.open_after
        # The next window's checkpoints follow its forwards when it has any.
        check = () if self.checkpoint is None else (self.checkpoint,)
        return ("schedule", window + 1, self.open_call, apply_call, plan, self.forwards, *check)

    def _record_timings(self, tail: dict, window: int) -> None:
        for name in ("applied", "step_epoch"):
            tail[name] = window_of(tail[name], window)
        applied = [
            [(int(g), int(n), float(ms))] if g >= 0 else []
            for g, n, ms in zip(tail["applied"], tail["applied_layers"], tail["applied_ms"])
        ]
        # A group's timing comes again in every window until the next install: it counts once.
        for g, n, ms in agreed_timings(applied):
            if g > self.install_group:
                self.install_timings.add(n, ms)
                self.install_group = g
        if (tail["stats_copy_ms"] > 0).all():
            self.stats_copies.add(float(tail["stats_copy_ms"].max()))

    def _size_next_window(self, per_forward: float, counted: float) -> None:
        if per_forward <= 0.0:
            return
        cfg = self.config
        experts = cfg.geometry.num_experts
        self.next_forwards = window_forwards(per_forward, experts, cfg.rows_per_expert)
        # A window longer than the most rows per forward of any window need counts on past
        # checkpoints that many forwards apart, and closes at the first whose rows make a decision
        # (checkpoint_verdict). Before any window had a decision's rows, the most a forward can
        # route stands in for the most counted.
        self.most_rows = max(self.most_rows, per_forward)
        self.checkpoint = None
        self.sampled |= counted + per_forward >= cfg.rows_per_expert * experts
        most = self.most_rows if self.sampled else max(self.most_rows, self.largest_rows)
        if per_forward < most:
            every = window_forwards(most, experts, cfg.rows_per_expert)
            if self.next_forwards > every:
                self.checkpoint = (every, float(cfg.rows_per_expert * experts))

    def decide(self, window: int, calls: int | None = None) -> LayoutUpdate:
        """The decision of ``window``, which lasted ``calls`` (a checkpoint closed it), else the
        forwards it was scheduled for."""
        cfg = self.config
        stats = self.stats
        geometry = cfg.geometry
        layers, slots = self.layout.shape
        experts = geometry.num_experts
        close = self.open_call + (self.forwards if calls is None else calls)
        tail_at = layers * (experts + 2)
        tail = {name: stats[:, tail_at + i] for i, name in enumerate(_SCALAR_FIELDS)}
        self._record_timings(tail, window)
        update = LayoutUpdate(window, timing_values=self.timing_values())
        self.awaiting_copy[window] = (close, None, None, 0)  # until the window gives a decision
        checked = self.check
        if self.verdict(tail, update) == "rollback":  # timed from this close, a checkpoint's too
            return update
        forwards = stats[:, layers * experts : layers * (experts + 1)].astype(np.float64)
        if forwards.min() < 1:  # a rank counted no forward of some layer: this window gives no rows
            return update
        # Rows per forward of every expert: every rank's rows over its own forwards, summed.
        routed = stats[:, : layers * experts].astype(np.float64).reshape(len(stats), layers, -1)
        rows = (routed / forwards[:, :, None]).sum(0)
        per_forward = float(rows.sum(1).mean())
        counted = float(routed.sum((0, 2)).mean())
        sizing = self.next_forwards is None and counted < cfg.rows_per_expert * experts
        self._size_next_window(per_forward, counted)
        gpu_rows = slot_rows(rows, self.layout, self.shares).reshape(layers, geometry.ep_size, -1)
        gpu_rows = gpu_rows.sum(2)
        busy = gpu_rows.mean(1) > 0.0
        if busy.any():
            update.imbalance = float((gpu_rows.max(1)[busy] / gpu_rows.mean(1)[busy]).mean())
        if sizing:
            update.reason = "sizing"
            return update
        total = {
            name: float(tail[name].astype(np.float64).sum())
            for name in ("remaining", "requests", "accepted")
        }
        steps_left = None
        if min(total["accepted"], total["requests"]) > 0:
            per_step = total["accepted"] / total["requests"]  # tokens a request accepts per step
            steps_left = total["remaining"] / per_step / total["requests"]
        # A batch that changed between two closes more than it ever did (a steady batch never does, a
        # draining one keeps doing so) is priced where the new layouts serve it, over its mean across the
        # window: a draining batch at the requests at this close carried a window ahead at that rate, a
        # growing one at the requests at this close, as what bounds its growth is outside the server.
        requests, before = total["requests"], self.close_requests
        change = abs(requests / before - 1.0) if min(requests, before) > 0.0 else 0.0
        self.close_requests, ahead = requests, None
        if change > self.largest_change:
            ahead = requests * min(requests / before, 1.0)
            rows = rows * (ahead / ((before + requests) / 2.0))
        self.largest_change = max(self.largest_change, change)
        requests = ahead or ((before + requests) / 2.0 if before > 0.0 else requests)
        codes = stats[:, layers * (experts + 1) : layers * (experts + 2)]
        applied_window = window_of(codes, window).min(0)
        planned = np.flatnonzero(self.committed <= applied_window)
        fallback_rows = float((routed.sum(2) / forwards).mean(1).max())
        launches, launch_bounds = _extract_window_launches(
            stats, tail, forwards, tail_at + len(_SCALAR_FIELDS)
        )
        pricing = price_window_launches(
            launches, launch_bounds, fallback_rows, cfg.model, unhinted=cfg.unhinted_launches
        )
        if pricing.reason is not None:
            update.reason = pricing.reason
            return update
        model, buckets, primary_scale = pricing.model, pricing.buckets, pricing.primary_scale
        self.evaluations.model = model
        # A decision takes rows_per_expert rows of every expert, to the forward the window was sized in. A
        # window short of them is no sample: it installs and refreshes nothing and is not kept, and it only
        # retires a layer, on its own rows, while its batch does not grow and once holding the replicas has
        # cost more since the last sample than getting them back would.
        short = counted + per_forward < float(cfg.rows_per_expert * experts)
        if not short:
            self.full, self.full_close = (rows, buckets), close
        back_to = self.full if short else None
        new_layout = np.empty((len(planned), slots), dtype=np.int64)
        new_shares, resolved = np.empty((2, len(planned), slots))
        home, installed = cfg.home_layouts[planned], self.layout[planned]
        # This window's rows, replaced below by an earlier window's rows where one is kept.
        previous_load = rows[planned]
        for i, layer in enumerate(planned.tolist()):
            plan = plan_layout(rows[layer], geometry, home[i], installed[i], self.active)
            new_layout[i] = plan.layout
            share_load = rows[layer] if primary_scale == 1.0 else rows[layer] * primary_scale
            new_shares[i] = solve_shares(share_load, new_layout[i], geometry, model)
            resolved[i] = solve_shares(share_load, installed[i], geometry, model)
            # The latest kept window that neither the installed layout (planned on the window the
            # layer was committed in) nor the new one (planned on this window) was planned on, at
            # this window's batch; a layer without one keeps only this window's gains.
            seen = next((x for x in reversed(self.kept) if x[0] != self.committed[layer]), None)
            if seen is not None:
                previous_load[i] = seen[1][layer] * (ahead / seen[2] if ahead and seen[2] else 1.0)
        # Shares solved again on the installed layouts replace the old ones where they gain on both
        # windows: the layers that do not install get them without a copy, the candidates gain on them.
        refresh = np.full(len(planned), True)
        for load in (rows[planned], previous_load):
            old = (load, installed, self.shares[planned])
            refresh &= evaluate_window_gains(*old, installed, resolved, buckets, geometry) > 0.0
        if back_to is not None:  # nor where they lose on the full batch, which comes back on them
            full = (back_to[0][planned], installed, self.shares[planned])
            refresh &= (
                evaluate_window_gains(*full, installed, resolved, back_to[1], geometry) >= 0.0
            )
        current = (rows[planned], installed, np.where(refresh[:, None], resolved, old[2]))
        gains = evaluate_window_gains(*current, new_layout, new_shares, buckets, geometry)
        # A layer's copy: its busiest receiving GPU's replicas times the lower median copy time per
        # replica over every timed copy, the start-up one included (one slow copy prices nothing out).
        fresh = (new_layout >= 0) & (new_layout != installed)
        copied = fresh.reshape(-1, geometry.ep_size, geometry.local_slots).sum(2)
        per_replica = self.copy_samples.lower_median()
        # The home layout is a candidate too: retiring the replicas copies nothing, while a fresh-slot
        # copy waits the copy apply lag before taking effect.
        home_shares = (home >= 0).astype(np.float64)
        home_gains = evaluate_window_gains(*current, home, home_shares, buckets, geometry)
        left, copy = steps_left or 0.0, (per_replica or 0.0) * copied.max(1, initial=0)
        copy_lag = self.copy_lags.lower_median() or 0.0
        copy_left = max(0.0, left - copy_lag)
        plan_left = np.where(copied.max(1, initial=0) > 0, copy_left, left)
        to_home = (home_gains > 0.0) & (home_gains * left >= gains * plan_left - copy)
        # Both candidates must also gain on that window, and the plan beat the home layout there.
        earlier = (previous_load, *current[1:])
        plan_gains = evaluate_window_gains(*earlier, new_layout, new_shares, buckets, geometry)
        back_gains = evaluate_window_gains(*earlier, home, home_shares, buckets, geometry)
        to_home |= (home_gains > 0.0) & (back_gains * left >= plan_gains * plan_left - copy)
        home_now = home_gains  # read only when short, which sets it to a copy below
        if short:  # its own rows only: the last sample is of another batch
            to_home, home_now = home_gains > 0.0, home_gains.copy()
        gains, home_gains = np.minimum(gains, plan_gains), np.minimum(home_gains, back_gains)
        if short:
            home_gains = home_now
        new_layout[to_home], new_shares[to_home] = home[to_home], home_shares[to_home]
        gains[to_home] = home_gains[to_home]
        # A change of a kind rolled back at this bucket must gain more than that one missed by.
        bucket = pricing.primary_bucket
        raw_gains = gains.copy()
        gains -= self.penalty(bucket, new_layout, installed)
        gain = dict(zip(planned.tolist(), gains.tolist()))
        # Retiring a layer that the full batch gains on must repay getting it back: the copy of its
        # replicas (its busiest GPU's, priced as an install's) plus that gain until an update applies.
        # The retirement is credited over the steps left, capped at how long the batch has drained so
        # far, since when the full batch returns is unknown (rent-to-buy).
        lag = self.apply_lags.lower_median()
        back, span = np.zeros(len(planned)), left
        if back_to is not None:
            full = (back_to[0][planned], home, home_shares)
            kept = evaluate_window_gains(*full, *current[1:], back_to[1], geometry)
            held = (installed >= 0) & (installed != home)
            held = held.reshape(-1, geometry.ep_size, geometry.local_slots).sum(2)
            rebuild_lag = copy_lag or (lag or 0.0)
            back = (per_replica or 0.0) * held.max(1, initial=0) + kept * rebuild_lag
            back, span = np.where(kept > 0.0, back, 0.0), min(left, close - self.full_close)
        back = dict(zip(planned.tolist(), back.tolist()))
        retire = [
            layer for layer in planned[to_home].tolist() if gain.pop(layer) * span > back[layer]
        ]
        copy_steps = None if steps_left is None else copy_left
        chosen = choose_layers_to_install(gain, copy_steps, dict(zip(planned.tolist(), copy)))
        if per_replica is None:
            # No copy has been timed yet: install the best layer alone to time one.
            chosen = chosen[:1]
        chosen += retire  # a retirement copies nothing: it pays as soon as it gains
        if short:  # a batch that grows is no low load to hold the replicas through
            chosen, refresh = retire if total["requests"] <= before else [], np.zeros_like(refresh)
        # A shrinking batch whose requests have no more steps left than an update takes to apply
        # ends before this one would: no change gains on the steps it was priced on.
        if total["requests"] < before and lag is not None and (steps_left or 0.0) <= lag:
            chosen, refresh = [], np.zeros_like(refresh)
        growth = self.evaluations.read_cost(
            range(layers), rows, self.layout, self.shares, self.open_call
        )
        if not short:
            self.kept.append((window, rows, requests))
            self.decay_penalties(checked, update.step_check)
        before = self.layout.copy(), self.shares.copy()
        moved, received, raw_gain_ms = [], np.zeros(geometry.ep_size), 0.0
        for i, layer in enumerate(planned.tolist()):
            if layer not in chosen:
                if not refresh[i]:
                    continue
                new_layout[i], new_shares[i] = installed[i], current[2][i]
            else:
                update.gain_ms += float(gains[i])
                raw_gain_ms += float(raw_gains[i])
            tables = build_route_tables(new_layout[i], new_shares[i], experts, slots).packed()
            update.tables[layer] = np.array(tables, dtype=np.int32)
            fresh = (new_layout[i] >= 0) & (new_layout[i] != self.layout[layer])
            if fresh.any():
                moved.append(layer)
                received += copied[i]
                update.replicas[layer] = int(copied[i].sum())
                update.copy_items[layer] = copy_items(
                    self.layout[layer], new_layout[i], geometry, cfg.ep_rank, cfg.ranks_per_node
                )
            self.layout[layer] = new_layout[i]
            self.shares[layer] = new_shares[i]
            self.committed[layer] = window
        update.moved = sorted(moved)
        update.reason = "install" if moved else "shares_only" if update.tables else "no_payback"
        self.watch(update, before, bucket, raw_gain_ms)
        self.awaiting_copy[window] = (close, growth, steps_left, int(received.max()))
        update.digest = update.fingerprint()
        return update

    def penalty(self, bucket: int, layouts: np.ndarray, installed: np.ndarray) -> np.ndarray:
        """``[layers]`` ms per step that changing each layer from ``installed`` to ``layouts`` must
        gain beyond its prediction: a change of a kind rolled back at ``bucket`` missed by that."""
        if not self.penalties:
            return np.zeros(len(layouts))
        changes = (layouts != installed).any(1)
        copies = ((layouts >= 0) & (layouts != installed)).any(1)
        install = self.penalties.get((bucket, "install"), 0.0)
        return np.where(copies, install, self.penalties.get((bucket, "retire"), 0.0) * changes)

    def decay_penalties(
        self, checked: _Check | None = None, step_check: tuple[str, float, float] | None = None
    ) -> None:
        """Halve penalties per full sample window without a new miss, dropping negligible ones."""
        if not self.penalties:
            return
        keep = (
            checked.kinds
            if checked is not None and step_check is not None and step_check[0] == "kept_short"
            else ()
        )
        for kind in list(self.penalties):
            if kind not in keep:
                value = 0.5 * self.penalties[kind]
                if value < 1e-4:
                    self.penalties.pop(kind)
                else:
                    self.penalties[kind] = value

    def watch(
        self,
        update: LayoutUpdate,
        before: tuple,
        bucket: int,
        raw_gain_ms: float | None = None,
    ) -> None:
        """Check the steps after ``update`` applies against those before it, or before the first
        change of the check in progress, which it joins (its baseline stays)."""
        if update.tables:
            update.keep_baseline = self.check is not None
            self.tables_window = update.window
            if self.check is not None:
                # Any new tables, a share-only publish too, restart the steps the check compares
                # (its baseline stays): the steps seen so far count, and the next look is fresh.
                self.check.counted += max(self.check.seen, 0)
                self.check.seen = -1
        changed = np.flatnonzero((self.layout != before[0]).any(1))
        if not self.config.step_z or not len(changed):
            return
        if self.check is None:
            self.check = _Check([], 0.0, {}, np.zeros(self.layout.shape, bool), set())
        check = self.check
        check.windows.append(update.window)
        check.counted += max(check.seen, 0)
        check.seen = -1  # its tables start the steps it compares afresh
        check.gain_ms += update.gain_ms if raw_gain_ms is None else raw_gain_ms
        for layer in changed.tolist():
            check.restore.setdefault(layer, (before[0][layer], before[1][layer]))
        check.written |= (self.layout >= 0) & (self.layout != before[0])
        # Each changed layer adds its own kind: one that copies installs, one that only drops
        # replicas retires (the penalty's test), also when one update does both.
        moved = set(update.moved)
        check.kinds.update(
            (bucket, "install" if i in moved else "retire") for i in changed.tolist()
        )

    def verdict(self, tail: dict, update: LayoutUpdate) -> str | None:
        """Read the check in progress on this window's step times (``tail``) against its predicted
        gain ``G``: the steps after its changes must gain at least ``G`` less ``step_z`` standard
        errors on the steps before the first of them (carried along their trend, StepTimes.summary).

        At two looks in a row, more steps at the second, its layers go back (``update`` is then
        that rollback) when they are slower than the steps before by more than ``step_z`` SEs
        (``rollback``), or short of that target and not faster by as much (``short``). Faster by as
        much but short, they stay and later changes of their kinds are priced by the shortfall
        (``kept_short``). Gaining at least that target once resolved to ``G``, or with as many
        steps since its first change as its baseline (beyond which the trend that carries the
        baseline, not its steps, would decide), or with no more steps to compare, it ends
        (``kept``)."""
        check, z = self.check, self.config.step_z
        steps = {
            name: tail[name].astype(np.float64)
            for name in _SCALAR_FIELDS
            if name.startswith("step_")
        }
        if check is None or not (steps["step_epoch"] == self.tables_window).all():
            return None  # no check, or the latest tables did not apply on every rank yet
        compared, n_base, n_post = (
            float(steps[f"step_{k}"].min()) for k in ("compared", "base", "post")
        )
        if n_base < STEP_MIN:  # no baseline to compare with
            self.check = None
            return None
        stalled, check.seen = n_post <= check.seen, n_post
        if n_post < STEP_MIN or compared <= 0.0:  # too few steps after the change yet
            if stalled:
                self.check = None
            return None
        base, post, spread = (
            float(np.median(steps[k])) for k in ("step_base_ms", "step_post_ms", "step_spread_ms")
        )
        slower = post - base
        se = STEP_QUANTILE_SE * spread * math.sqrt(1.0 / compared + 1.0 / n_post)  # of quantiles
        bound = z * se
        # Measured gain -slower: slower than the baseline, short of the predicted gain, faster.
        worse, faster = slower > bound, -slower > bound
        short = check.gain_ms + slower > bound
        missed = worse or (short and not faster)
        if missed and check.missed and not stalled:  # at two looks: roll back
            self.rollback(update, slower)
            update.step_check = ("rollback" if worse else "short", slower, se)
            return "rollback"
        check.missed = missed
        if missed and not stalled:
            update.step_check = ("slower" if worse else "below", slower, se)
            return None
        if faster and short:  # it gains, less than predicted: it stays, and its kinds pay what
            self.price(check, check.gain_ms + slower - bound)  # it surely missed by
            update.step_check = ("kept_short", slower, se)
            self.check = None
            return None
        if faster:
            for kind in check.kinds:  # that kind pays at that bucket after all
                self.penalties.pop(kind, None)
        if faster or bound <= check.gain_ms or check.counted + n_post >= n_base or stalled:
            update.step_check = ("kept", slower, se)
            self.check = None
        return None

    def price(self, check: _Check, miss: float) -> None:
        """Later changes of ``check``'s kinds must gain ``miss`` ms per step, over its layers,
        beyond their prediction, capped at twice their mean predicted gain per layer so a host
        stall cannot lock later windows out."""
        miss /= len(check.restore)
        if check.gain_ms > 0.0:
            miss = min(miss, 2.0 * check.gain_ms / len(check.restore))
        for kind in check.kinds:
            self.penalties[kind] = max(self.penalties.get(kind, 0.0), miss)

    def rollback(self, update: LayoutUpdate, slower: float) -> None:
        """Put the checked layers back as they were before its first change, copying nothing:
        where an install since copied into a slot of that layout, on the home layout instead.
        Its kinds' penalty is what the changes gained less than predicted, slower or only short."""
        check, self.check = self.check, None
        cfg = self.config
        experts, slots = cfg.geometry.num_experts, self.layout.shape[1]
        for layer, (layout, shares) in sorted(check.restore.items()):
            kept = (layout < 0) | (self.layout[layer] == layout) | ~check.written[layer]
            if not kept.all():
                layout = cfg.home_layouts[layer]
                shares = (layout >= 0).astype(np.float64)
            tables = build_route_tables(layout, shares, experts, slots).packed()
            update.tables[layer] = np.array(tables, dtype=np.int32)
            self.layout[layer], self.shares[layer] = layout, shares
            self.committed[layer] = update.window
        # The changes' error per layer: what they gained less than predicted, ms per step.
        self.price(check, check.gain_ms + slower)
        update.reason, update.gain_ms = "rollback", slower
        self.tables_window = update.window
        update.digest = update.fingerprint()


def serve(conn: Connection) -> None:
    """Answer every message on ``conn`` until it closes; a failure is sent back and ends it."""
    config = conn.recv()
    stats = np.frombuffer(mmap.mmap(config.stats_fd, 0), np.float32)
    decider = _Decider(config, stats.reshape(config.geometry.ep_size, -1))
    while True:
        try:
            message = conn.recv()
        except EOFError:
            return
        try:
            conn.send(decider.handle(message))
        except Exception:  # the main thread raises it
            conn.send(("error", traceback.format_exc()))
            return


class _DecisionSocket:
    """Thin wrapper over ``socket.socket`` shutting down both directions on ``close``."""

    def __init__(self, sock: socket.socket) -> None:
        self._sock = sock

    def settimeout(self, value: float | None) -> None:
        self._sock.settimeout(value)

    def send(self, data: memoryview) -> int:
        return self._sock.send(data)

    def recv_into(self, buffer: memoryview) -> int:
        return self._sock.recv_into(buffer)

    def close(self) -> None:
        with contextlib.suppress(OSError):
            self._sock.shutdown(socket.SHUT_RDWR)
        self._sock.close()


class DecisionProcess:
    """The decision process of one rank: a fresh interpreter without MPI or a GPU.

    It shares ``stats`` (``[ep_size, window_stats_size]`` float32, which the all-gather fills) with
    this process and runs ``decision_main.py``, which imports numpy, torch and this module but not
    ``tensorrt_llm``, and loads the torch op libraries this process loaded.
    """

    def __init__(self, config: DecisionConfig, ask_timeout_s: float = DECISION_TIMEOUT_S) -> None:
        self._close_lock = threading.Lock()
        self.ask_timeout_s = float(ask_timeout_s)
        size = window_stats_size(len(config.home_layouts), config.geometry.num_experts)
        nbytes = config.geometry.ep_size * size * 4
        fd = os.memfd_create("adaptive-eplb-windows")
        # A construction that fails releases what it took: the descriptors, and the process it
        # started (no caller holds a DecisionProcess to close).
        sockets, self.process, self._conn, self._map = (), None, None, None
        try:
            os.ftruncate(fd, nbytes)
            self._map = mmap.mmap(fd, nbytes)
            self.stats = torch.frombuffer(self._map, dtype=torch.float32).view(-1, size)
            sockets = parent, child = socket.socketpair()
            env = {
                k: v for k, v in os.environ.items() if not k.startswith(("PMIX", "PMI_", "OMPI_"))
            }
            env.update(TLLM_DISABLE_MPI="1", TRT_LLM_NO_LIB_INIT="1", CUDA_VISIBLE_DEVICES="")
            libraries = sorted(torch.ops.loaded_libraries)
            argv = [sys.executable, _DECISION_MAIN, str(child.fileno()), *libraries]
            self.process = subprocess.Popen(argv, pass_fds=(child.fileno(), fd), env=env)
            child.close()
            self._conn = _DecisionSocket(parent)
            sockets = ()
            self._send_frame(self._conn, dataclasses.replace(config, stats_fd=fd), None)
        except BaseException:
            for owner in (self._conn, *sockets):
                if owner is not None:
                    owner.close()
            if self.process is not None:
                self.process.kill()
                self.process.wait()
            self.stats = None  # the map's only export: it closes, and its descriptor with it
            if self._map is not None:
                with contextlib.suppress(BufferError):
                    self._map.close()
            raise
        finally:
            os.close(fd)

    @staticmethod
    def _send_frame(sock: _DecisionSocket, message: object, deadline: float | None) -> None:
        payload = ForkingPickler.dumps(message)
        n = len(payload)
        header = struct.pack("!iQ", -1, n) if n > 0x7FFFFFFF else struct.pack("!i", n)
        for chunk in (header, payload):
            view = memoryview(chunk)
            sent = 0
            while sent < len(view):
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        raise TimeoutError
                    sock.settimeout(min(GATHER_SLICE_S, remaining))
                try:
                    sent += sock.send(view[sent:])
                except TimeoutError:
                    if deadline is None:
                        raise

    @staticmethod
    def _recv_exact(sock: _DecisionSocket, size: int, deadline: float) -> bytearray:
        buf = bytearray(size)
        view = memoryview(buf)
        got = 0
        while got < size:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise TimeoutError
            sock.settimeout(min(GATHER_SLICE_S, remaining))
            try:
                n = sock.recv_into(view[got:])
            except TimeoutError:
                continue
            if n == 0:
                raise EOFError
            got += n
        return buf

    def ask(self, message: tuple) -> tuple:
        """Send ``message`` and wait up to ``ask_timeout_s`` for the complete framed answer."""
        conn = self._conn
        if conn is None:
            raise RuntimeError(f"adaptive EPLB decision process exited ({self.process.poll()})")
        deadline = time.monotonic() + self.ask_timeout_s
        try:
            self._send_frame(conn, message, deadline)
            (size,) = struct.unpack("!i", self._recv_exact(conn, 4, deadline))
            if size == -1:
                (size,) = struct.unpack("!Q", self._recv_exact(conn, 8, deadline))
            if size < 0:
                raise EOFError("negative decision frame length")
            reply = ForkingPickler.loads(self._recv_exact(conn, size, deadline))
        except TimeoutError:
            self.close(kill=True)
            raise RuntimeError(
                f"adaptive EPLB decision process timed out after {self.ask_timeout_s:g}s"
            ) from None
        except (EOFError, OSError):
            raise RuntimeError(
                f"adaptive EPLB decision process exited ({self.process.poll()})"
            ) from None
        if reply[0] == "error":
            raise RuntimeError(f"adaptive EPLB decision process failed:\n{reply[1]}")
        return reply

    def close(self, *, timeout: float = CLOSE_WAIT_S, kill: bool = False) -> bool:
        """Close the socket and end the process, killing it if ``kill`` or past ``timeout``."""
        with self._close_lock:
            conn, self._conn = self._conn, None
        if conn is not None:
            conn.close()
        if self.process is not None and self.process.poll() is None:
            if kill:
                self.process.kill()
                self.process.wait()
            else:
                self.process.terminate()
                try:
                    self.process.wait(timeout=max(0.0, timeout))
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        return self.process is None or self.process.poll() is not None


def _caused_by(error: BaseException) -> str:
    """`` (from <cause>)`` for each exception ``error`` was raised from, innermost last."""
    causes, cause = [], error.__cause__
    while cause is not None and len(causes) < 4:
        causes.append(f" (from {cause!r})")
        cause = cause.__cause__
    return "".join(causes)


class _WorkerThread(threading.Thread):
    """Runs blocking jobs in order; results go to ``inbox``, a failure is raised by the main thread.

    ``jobs.join()`` waits until every posted job ran.
    """

    def __init__(self) -> None:
        super().__init__(name="adaptive-eplb-worker", daemon=True)
        self.jobs: queue.Queue = queue.Queue()
        self.inbox: deque[tuple] = deque()
        self.failure: BaseException | None = None
        self._held: list | None = None
        self.start()

    def post(self, job: Callable[[], tuple | None]) -> None:
        """Queue ``job``; inside :meth:`holding`, at the end of it."""
        if self._held is not None:
            self._held.append(job)
        else:
            self.jobs.put(job)

    @contextlib.contextmanager
    def holding(self):
        """Hold the jobs posted inside, and queue them in order when it ends: a woken worker thread
        competes with the poster for the interpreter, so the poster finishes its own work first."""
        self._held = []
        try:
            yield
        finally:
            held, self._held = self._held, None
            for job in held:
                self.jobs.put(job)

    def run(self) -> None:
        for job in iter(self.jobs.get, None):
            try:
                result = job()
            except GatherStopped:
                job = None
                self.jobs.task_done()
                return
            except BaseException as exc:  # raised on the main thread
                job = None  # its traceback keeps no job, nor the requests a job reads
                self.failure = exc
                return
            job = None  # nor does the wait for the next one
            if result is not None:
                self.inbox.append(result)
            self.jobs.task_done()


DECISION_RECORDS = 4096
"""int: Decision records a runtime keeps (:meth:`AdaptiveRuntime.decision_records`): about 1 MB."""


class AdaptiveRuntime:
    """Statistics windows, decisions and installs of all balanced layers of one rank.

    ``gather(send, rows, leave)`` all-gathers ``send`` (the window statistics of this rank, or a
    float64 :data:`ROW`) into ``rows``, one per EP rank, until ``leave`` is set; ``tables`` are the
    layers' ``[L, 2 * (experts + slots)]`` route tables and ``statistics`` their
    :func:`~.policy.statistics_buffers`. ``gather`` may be bound after construction (None until
    then), before the first :meth:`boundary`.

    One update is in flight at a time: its route tables apply before the next window opens, and the
    worker waits for the statistics copy of that window's close before it gathers it. The pinned
    host tables, the applied windows and the copies into free slots rely on that order.

    A failure (the worker thread's, the decision process's, or ranks that decided a window
    differently) stops the runtime instead of the server: it is logged once, no further window
    opens and no further update applies, and the route tables in use stay. They stay valid, as an
    update copies experts only into slots those tables do not route to. A rank whose window
    statistics or copies fail says so in the all-gather its peers wait in, and they all stop.
    """

    def __init__(
        self,
        layers: Sequence[AdaptiveMoeLayerLoadBalancer],
        transport: PeerSlotTransport,
        copy_stream: torch.cuda.Stream,
        decision: DecisionProcess,
        gather: Gather | None,
        device: torch.device,
        tables: torch.Tensor,
        statistics: dict[str, torch.Tensor],
        on_window: Callable[[bool], None] | None = None,
        log_decisions: bool = False,
    ) -> None:
        # Imported here: the decision process imports this module without the rest of the package.
        from tensorrt_llm._utils import prefer_pinned

        # Whether this rank logs every decision (one EP rank does: they all decide the same).
        self.log_decisions = log_decisions

        self.layers = layers
        # Told when a window opens (True) and closes (False): the statistics count only inside one.
        self.on_window = on_window
        self.transport = transport
        self.copy_stream = copy_stream
        self.decision = decision
        self.gather = gather
        self.leave = threading.Event()
        self._closed = False
        self.call = -1
        self.window = 0
        self.open_at: int | None = 0
        self.close_at: int | None = None
        self.window_opened_call = -1
        self.window_forwards = 1
        # The open window's checkpoints (_Decider.decide): every so many forwards and the rows of a
        # layer they close it at, the next one's call, how many ran, whether one's verdict is on its
        # way, and (worker thread) the statistics as of the previous one.
        self.checkpoint_every: int | None = None
        self.checkpoint_target = 0.0
        self.next_checkpoint: int | None = None
        self.checkpoint_index = 0
        self.checking = False
        self.checkpoints = 0
        self._previous: tuple[np.ndarray, np.ndarray] | None = None
        self.applied_window = np.full(len(layers), -1.0)
        self.wants_request_progress = False
        self._progress: tuple[int, GenerationProgress] | None = None
        self.last_applied = (-1.0, 0.0, 0.0)
        self.pending_updates: deque[tuple[int, LayoutUpdate]] = deque()
        self._apply_events: deque = deque()
        self.closed_windows = 0
        self.installs = 0
        self.installed_layers = 0
        # Written by the worker thread, read with the counters: the bytes every rank together copied
        # for the installs, and the imbalance of the latest window with rows (0.0 before one).
        self.copied_bytes = 0
        self.imbalance = 0.0
        # Written by the worker thread as well: every decision's record (decision_records), the
        # latest DECISION_RECORDS of them, and the decisions made.
        self.decisions: deque[dict] = deque(maxlen=DECISION_RECORDS)
        self.decided = 0
        self.failure: BaseException | None = None
        # Timing event pairs of the publishes: one comes back here once the worker read its time
        # (creating two CUDA events costs the main thread more than the rest of a publish).
        self._apply_event_pairs: deque = deque()
        self._storage = statistics["storage"]
        pin = torch.device(device).type == "cuda" and prefer_pinned()
        self._own_stats = torch.zeros(decision.stats.shape[1], pin_memory=pin)
        # The window's statistics as copied, read on the worker thread through the same views.
        self._own_raw = torch.zeros_like(self._storage, device="cpu", pin_memory=pin)
        rows, forwards = statistics["rows"], statistics["forwards"]
        rows_bytes = rows.numel() * rows.element_size()
        self._raw_rows = self._own_raw[:rows_bytes].view(rows.dtype).numpy()
        at = forwards.storage_offset() * forwards.element_size() - self._storage.storage_offset()
        self._raw_forwards = self._own_raw[at:].view(forwards.dtype).numpy()
        self._gathered = list(decision.stats.unbind(0))
        self.tables = tables
        self._host_tables = torch.empty_like(tables, device="cpu", pin_memory=pin)
        self._host_tables.copy_(tables)
        self._host_tables_np = self._host_tables.numpy()  # the host mirror, written row by row
        self._stats_copy_begin = torch.cuda.Event(enable_timing=True)
        self._stats_copy_end = torch.cuda.Event(enable_timing=True)
        self._copy_begin = torch.cuda.Event(enable_timing=True, blocking=True)
        self._copy_end = torch.cuda.Event(enable_timing=True, blocking=True)
        # The steps' wall times, which check the layouts' changes, and the requests of this step.
        self.steps = StepTimes()
        self._step_key: int | None = None
        # This call's launch rows (observe_launch), collective skip flag, and the launch-row
        # forward counts and eligible call counts since the window opened and since its latest
        # checkpoint.
        self._launch: float | None = None
        self._skip_launch = False
        self._last_launch_call = -1
        self._last_launch_rows: float | None = None
        self._recent_opened_call = -1
        self._window_eligible = 0
        self._recent_eligible = 0
        self._window_launch: dict[float, int] = {}
        self._recent_launch: dict[float, int] = {}
        # Last, so a construction that fails leaves no thread or exit hook behind. Closed before
        # the interpreter finalizes even without a shutdown: a daemon worker that returns from a
        # collective while the interpreter finalizes ends inside the C++ call, and that aborts the
        # process.
        self.worker = _WorkerThread()
        atexit.register(self.close)

    def _close_decision(self, timeout: float) -> None:
        try:
            self.decision.close(timeout=max(0.0, timeout))
        except TypeError:
            self.decision.close()

    def close(self) -> bool:
        """Stop the worker thread and the decision process, cooperatively cancelling any waiting
        statistics gather. Returns ``False`` while the worker thread or an interrupted gloo
        all-gather is still running, keeping the runtime and its process group alive for a retry."""
        from tensorrt_llm.logger import logger

        if self._closed:
            return True
        deadline = time.monotonic() + CLOSE_WAIT_S
        try:
            self.leave.set()
            self.worker.jobs.put(None)
            self._close_decision(deadline - time.monotonic())
            cancel = getattr(self.gather, "cancel", None)
            if cancel is not None:
                cancel()
            self.worker.join(timeout=max(0.0, deadline - time.monotonic()))
        finally:
            self._close_decision(deadline - time.monotonic())
        if self.worker.is_alive():
            logger.warning("adaptive EPLB: the worker thread did not end at its close")
            return False
        pending = getattr(self.gather, "pending_work", None)
        if pending is not None and pending():
            logger.warning(
                "adaptive EPLB: an all-gather of its statistics group is still pending at its "
                "close; the group must stay until it ends"
            )
            return False
        self._closed = True
        atexit.unregister(self.close)
        return True

    def _gather(self, send: torch.Tensor, rows: list[torch.Tensor]) -> None:
        self.gather(send, rows, self.leave)

    def _ask_decision(self, message: tuple) -> tuple:
        try:
            return self.decision.ask(message)
        except RuntimeError as exc:
            if self.leave.is_set():
                raise GatherStopped("decision cancelled") from exc
            raise

    def counters(self) -> dict[str, int | float]:
        """The windows closed, the installs applied (updates with new route tables), the layers they
        installed and the bytes every rank together copied for them, since the runtime started; the
        imbalance of the latest window with rows (:class:`LayoutUpdate`, 0.0 before one); and
        whether the runtime still runs (1) or stopped after a failure or its close (0). Then the
        decisions made, and of the latest (:meth:`decision_records`; -1 and 0 before one): its
        window, its reason as an index of :data:`REASONS`, its predicted gain in ms per decode step,
        the layers it moved and the replicas every rank together copied for them."""
        last = self.decisions[-1] if self.decisions else None
        known = last is not None and last["reason"] in REASONS
        return dict(
            windows=self.closed_windows,
            installs=self.installs,
            installedLayers=self.installed_layers,
            copiedBytes=self.copied_bytes,
            imbalance=self.imbalance,
            enabled=int(self.failure is None and not self._closed),
            decisions=self.decided,
            decisionWindow=-1 if last is None else last["window"],
            decisionReason=REASONS.index(last["reason"]) if known else -1,
            predictedGainMs=0.0 if last is None else last["gain_ms"],
            movedLayers=0 if last is None else len(last["moved"]),
            replicas=0 if last is None else sum(last["replicas"].values()),
        )

    def decision_records(self, since: int = 0) -> list[dict]:
        """The records of the decisions numbered ``since`` (from 0) on that the runtime still keeps
        (the latest :data:`DECISION_RECORDS`), at any log level: per decision its number ``seq``,
        ``window``, ``reason``, ``gain_ms`` (predicted, ms per decode step), ``moved`` layers,
        ``replicas`` copied per moved layer, ``imbalance``, ``state``, ``layers`` with new route
        tables and the scalar fields the decision adds (:class:`LayoutUpdate`)."""
        return [record for record in list(self.decisions) if record["seq"] >= since]

    def add_request_progress(self, num_requests: int, progress: GenerationProgress) -> None:
        """Give the progress of the next call's ``num_requests`` generation requests, asked for by
        :attr:`wants_request_progress` when that call may close a window or reach a checkpoint.
        ``progress(start, stop)`` gives the tokens the requests ``[start, stop)`` still have to
        produce, how many of them are requests and the tokens they accept per step. A close or
        checkpoint at that call reads it then, before the sampler moves the requests on, and hands
        the totals to the worker thread; the runtime keeps no request past that call."""
        self._progress = (num_requests, progress)
        self.wants_request_progress = False

    def boundary(self) -> None:
        """Advance windows, decisions, copies and route tables by one call; never waits. After a
        failure it only drops the worker's messages (:attr:`failure`)."""
        if self.failure is not None:
            self.worker.inbox.clear()
            return
        try:
            with self.worker.holding():  # the jobs this call posts go out after its own work
                self._boundary()
        except Exception as error:  # noqa: BLE001 - an optional optimization never stops serving
            self._stop(error)

    def _stop(self, error: BaseException) -> None:
        """Stop after a failure: keep the route tables in use, apply nothing further, log once."""
        from tensorrt_llm.logger import logger

        self.failure = error
        if self.on_window is not None:
            self.on_window(False)
        self.pending_updates.clear()
        self.worker.inbox.clear()
        self.open_at = self.close_at = self.next_checkpoint = None
        self.checking = False
        self.wants_request_progress = False
        self._progress = None
        # The kept failure and the exceptions it chains hold no traceback: its frames, and through
        # their f_back the callers of boundary() (the decoder's forward, whose locals hold the step's
        # requests and inputs), would otherwise outlive the call.
        pending, seen = [error], set()
        while pending:
            cause = pending.pop()
            if cause is None or id(cause) in seen:
                continue
            seen.add(id(cause))
            cause.__traceback__ = None
            pending += [cause.__cause__, cause.__context__]
        logger.error(
            f"adaptive EPLB stopped after {error!r}{_caused_by(error)}; the expert layouts in use "
            "stay as they are"
        )

    def observe_launch(self, rows: float) -> None:
        """The rows a GPU's MoE launch takes in the forward about to run, which the balancer gives
        for a forward that counts: the busiest rank's tokens times top-k, alike on every rank."""
        self._launch = float(rows)

    def observe_skip(self) -> None:
        """Mark the forward about to run as collectively skipped across all EP ranks."""
        self._skip_launch = True

    def note_split_forward(self) -> None:
        """Mark the current call's counted forward as split into multiple MoE launches."""
        if self.close_at is None or self._last_launch_call != self.call:
            return
        prev, self._last_launch_rows = self._last_launch_rows, math.inf
        for seen in (self._window_launch, self._recent_launch):
            if prev is not None and seen.get(prev, 0) > 0:
                if seen[prev] == 1:
                    seen.pop(prev, None)
                else:
                    seen[prev] -= 1
            seen[math.inf] = seen.get(math.inf, 0) + 1

    def observe_step(self, requests: int | None) -> None:
        """The generation requests of the step about to run, ``None`` for a step that is not a
        steady generation step (warmup, context requests, or none counted): the steps of the same
        requests time the route tables in use (:class:`StepTimes`)."""
        self._step_key = requests

    def _boundary(self) -> None:
        key, self._step_key = self._step_key, None
        launch, self._launch = self._launch, None
        skip, self._skip_launch = self._skip_launch, False
        # The requests' progress given for this call: a close or checkpoint at it takes it.
        progress, self._progress = self._progress, None
        self.steps.call(time.perf_counter(), key)
        self.call += 1
        call = self.call
        worker = self.worker
        if worker.failure is not None:
            raise RuntimeError("adaptive EPLB worker thread failed") from worker.failure
        # The messages first: a window scheduled to open at this call opens at it.
        while worker.inbox:
            message = worker.inbox.popleft()
            if message[0] == "schedule":
                _, self.window, self.open_at, apply_call, plan, self.window_forwards, *check = (
                    message
                )
                self.checkpoint_every, self.checkpoint_target = check[0] if check else (None, 0.0)
                self._event(
                    "scheduled",
                    window=self.window,
                    apply_call=apply_call,
                    next_open=self.open_at,
                    plan=plan,
                    forwards=self.window_forwards,
                    checkpoint_every=self.checkpoint_every,
                )
            elif message[0] == "copied":
                self._copies_done(*message[1:])
            elif message[0] == "carry":  # the window counts on to its next checkpoint, or close
                self.checking = False
                due = self.window_opened_call + (self.checkpoint_index + 1) * self.checkpoint_every
                self.next_checkpoint = due if due < self.close_at else None
            else:
                update = message[1]
                if self.checking:  # a checkpoint's decision: the window closed at it
                    self._end_window()
                self._event(
                    "decision",
                    window=update.window,
                    call=call,
                    moved=update.moved,
                    tables=update.tables,
                    copy_items=update.copy_items,
                )
                worker.post(lambda update=update: self._install(update))
                self.steps.paused |= bool(update.moved)  # the copies' steps time nothing
        if self.pending_updates and self.pending_updates[0][0] <= call:
            self._apply_tables(call, self.pending_updates.popleft()[1])
        if self.close_at is None and self.open_at is not None and call >= self.open_at:
            if self.pending_updates:
                raise RuntimeError("an update must apply before the next window opens")
            self._open_window()
            self.open_at = None
            self.close_at = call + self.window_forwards
            self.window_opened_call = call
            self._recent_opened_call = call
            self.checkpoint_index = 0
            every = self.checkpoint_every
            self.next_checkpoint = call + every if every and every < self.window_forwards else None
        elif self.checking:  # a checkpoint's verdict is on its way: nothing closes or checks
            pass
        elif self.next_checkpoint is not None and call >= self.next_checkpoint:
            # Before the close: a checkpoint is due past it only when its predecessor's carry came
            # late, and every rank runs that checkpoint, so the ranks' all-gathers stay alike.
            self._check_window(progress)
        elif self.close_at is not None and call >= self.close_at:
            self._close_window(progress)
        # The progress of the next call's requests when it may close or check: a carry that comes
        # while a verdict is on its way can make a checkpoint, or the close, due at once.
        if self.checking or call + 1 in (self.close_at, self.next_checkpoint):
            self.wants_request_progress = True
        if self.close_at is not None:  # this call's forward runs inside the open window
            self._last_launch_call = call
            self._last_launch_rows = None
            if not skip:
                self._window_eligible += 1
                self._recent_eligible += 1
                if launch is not None:
                    self._last_launch_rows = launch
                    for seen in (self._window_launch, self._recent_launch):
                        seen[launch] = seen.get(launch, 0) + 1

    def _event(self, event: str, **data: object) -> None:
        """Log an event of the windows, decisions and installs at debug level: its scalars and
        layer lists (tables, copies and statistics are not printed)."""
        from tensorrt_llm.logger import logger

        shown = {k: v for k, v in data.items() if not isinstance(v, (dict, np.ndarray))}
        logger.debug(f"adaptive EPLB {event}: {', '.join(f'{k}={v}' for k, v in shown.items())}")

    @staticmethod
    def _launch_range(seen: dict[float, int]) -> tuple[float, ...]:
        """``(fewest, most, rows_0, count_0, ...)`` of ``seen``, ``(0, 0)`` without any."""
        positive = [(r, c) for r, c in sorted(seen.items()) if r > 0.0 and c > 0]
        if not positive:
            return (0.0, 0.0)
        bounds = (positive[0][0], positive[-1][0])
        if not math.isfinite(bounds[1]) or len(positive) > LAUNCH_SLOTS:
            return bounds
        return (*bounds, *(float(x) for item in positive for x in item))

    def _open_window(self) -> None:
        """Zero the statistics and start counting."""
        self._storage.zero_()
        self._window_launch.clear()
        self._recent_launch.clear()
        self._window_eligible = 0
        self._recent_eligible = 0
        self._last_launch_call = -1
        self._last_launch_rows = None
        if self.on_window is not None:
            self.on_window(True)

    @staticmethod
    def _progress_totals(progress: tuple | None) -> tuple | BaseException:
        """The requests' ``progress`` summed at this call (zeros without it), read on the calling
        thread while the requests are as this call left them; a failure to read it is returned, for
        the worker thread to send as its failed statistics row, so the peers' all-gather completes."""
        if progress is None:
            return (0, 0, 0)
        try:
            return tuple(progress[1](0, progress[0]))
        except Exception as error:  # noqa: BLE001 - voted in the window's all-gather
            # A new error, not the provider's: its traceback and attributes (an AttributeError's
            # ``obj``) can hold the requests, which the runtime keeps once it stops on it.
            return RuntimeError(f"the progress read failed: {error!r}")

    def _close_window(self, progress: tuple | None) -> None:
        """Copy the statistics into this rank's window statistics, timing the copies, and have the
        worker thread gather them at once, with the requests' ``progress`` at this call."""
        if self.pending_updates:
            raise RuntimeError("an update must apply before its next window closes")
        self.closed_windows += 1
        self._stats_copy_begin.record()
        self._own_raw.copy_(self._storage, non_blocking=True)
        self._stats_copy_end.record()
        if self.on_window is not None:
            self.on_window(False)  # until the next window opens, nothing reads the counts
        self.close_at = self.next_checkpoint = None
        window, steps = self.window, self.steps.summary()
        # A partial, not a closure: a failed job's traceback keeps a closure's cells, and so the
        # requests, alive through its frame's function; dropping the traceback drops a partial's.
        totals = self._progress_totals(progress)
        span = (
            window_code(self.window_opened_call),
            float(self.call - self.window_opened_call),
            float(self._window_eligible),
        )
        launch = (*span, *self._launch_range(self._window_launch))
        job = functools.partial(self._gather_window, totals, window, steps=steps, launch=launch)
        self.worker.post(job)

    def _check_window(self, progress: tuple | None) -> None:
        """A checkpoint: copy the statistics as a close does but count on, and have the worker
        thread all-gather every rank's CHECK row of them; the window closes here only if they make
        a decision (checkpoint_verdict), else it counts on to its next checkpoint or its close.

        The decision takes the forwards the checkpoint was scheduled at, which every rank shares:
        a rank whose previous verdict came late runs the checkpoint at a later call."""
        self.checkpoint_index += 1
        self.checkpoints += 1
        self.checking = True
        self.next_checkpoint = None
        self._stats_copy_begin.record()
        self._own_raw.copy_(self._storage, non_blocking=True)
        self._stats_copy_end.record()
        window, first = self.window, self.checkpoint_index == 1
        calls = self.checkpoint_index * self.checkpoint_every
        target = self.checkpoint_target
        # The step times as of this checkpoint: a decision here closes the window with them.
        steps = self.steps.summary()
        totals = self._progress_totals(progress)
        win_span = (
            window_code(self.window_opened_call),
            float(self.call - self.window_opened_call),
            float(self._window_eligible),
        )
        rec_span = (
            window_code(self._recent_opened_call),
            float(self.call - self._recent_opened_call),
            float(self._recent_eligible),
        )
        launch = (
            (*win_span, *self._launch_range(self._window_launch)),
            (*rec_span, *self._launch_range(self._recent_launch)),
        )
        self._recent_launch.clear()
        self._recent_opened_call = self.call
        self._recent_eligible = 0
        job = functools.partial(
            self._checkpoint, totals, window, calls, first, target, steps, launch
        )
        self.worker.post(job)  # a partial, as a close's

    def _end_window(self) -> None:
        """Close the open window at the checkpoint whose decision came in."""
        self.closed_windows += 1
        if self.on_window is not None:
            self.on_window(False)
        self.close_at = self.next_checkpoint = None
        self.checking = False

    def _checkpoint(
        self,
        totals: tuple | BaseException,
        window: int,
        calls: int,
        first: bool,
        target: float,
        steps: tuple = (),
        launch: tuple = ((-1.0, 0.0, 0.0, 0.0, 0.0), (-1.0, 0.0, 0.0, 0.0, 0.0)),
    ) -> tuple:
        """Worker thread: all-gather this rank's CHECK row of the statistics a checkpoint copied;
        go on counting, or get the decision of the rows since the previous checkpoint or since the
        window opened (checkpoint_verdict) as a close does."""
        self._stats_copy_end.synchronize()
        n = len(self.layers)
        rows = self._raw_rows.reshape(n, -1).astype(np.float64)
        forwards = self._raw_forwards.astype(np.float64)
        before = self._previous if not first and self._previous is not None else (0.0, 0.0)
        recent = (rows - before[0], forwards - before[1])
        own = (rows.sum(1).mean(), forwards.min(), recent[0].sum(1).mean(), recent[1].min())
        gathered = torch.zeros(len(self._gathered), len(CHECK), dtype=torch.float64)
        self._gather(torch.tensor(own, dtype=torch.float64), list(gathered))
        verdict = checkpoint_verdict(gathered.numpy(), target)
        if self.log_decisions:
            from tensorrt_llm.logger import logger

            logger.info(
                f"adaptive EPLB checkpoint: window={window}, calls={calls}, "
                f"verdict={verdict or 'count_on'}"
            )
        if verdict is None:
            self._previous = (rows, forwards)
            return ("carry", window)
        self._previous = None
        if verdict == "recent":  # the decision takes the rows since the previous checkpoint
            self._raw_rows[:] = recent[0].reshape(-1)
            self._raw_forwards[:] = recent[1]
        return self._gather_window(
            totals, window, calls, steps, launch[1] if verdict == "recent" else launch[0]
        )

    def _gather_window(
        self,
        totals: tuple | BaseException | None,
        window: int,
        calls: int | None = None,
        steps: tuple = (),
        launch: tuple = (-1.0, 0.0, 0.0, 0.0, 0.0),
    ) -> tuple:
        """Worker thread: complete this rank's window statistics with the requests' progress
        ``totals`` (read at the call that posted this job), all-gather them and get the decision. A
        rank that fails to complete them sends a negative ``stats_copy_ms`` instead, and every rank
        stops on it."""
        n = len(self.layers)
        experts = self.layers[0].expert_count
        own = self._own_stats.numpy()
        failed_at = n * (experts + 2) + FIELDS.index("stats_copy_ms")
        error = None
        try:
            if isinstance(totals, BaseException):  # the progress read at the call failed
                raise totals
            totals = (0, 0, 0) if totals is None else totals  # a job given no progress
            self._stats_copy_end.synchronize()
            while self._apply_events and self._apply_events[0][3].query():
                applied, layers, begin, end = self._apply_events.popleft()
                self.last_applied = (float(applied), float(layers), begin.elapsed_time(end))
                self._apply_event_pairs.append((begin, end))
            own[: n * experts] = self._raw_rows
            own[n * experts : n * (experts + 1)] = self._raw_forwards
            own[n * (experts + 1) : n * (experts + 2)] = window_code(self.applied_window)
            stats_copy_ms = self._stats_copy_begin.elapsed_time(self._stats_copy_end)
            applied, *timing = self.last_applied
            epoch, *step_values = steps or (-1.0, 0.0, 0.0, 0, 0, 0, 0.0)
            tail_at = n * (experts + 2)
            own[tail_at:] = 0.0
            values = (
                *totals,
                stats_copy_ms,
                window_code(applied),
                *timing,
                window_code(epoch),
                *step_values,
                *launch,
            )
            own[tail_at : tail_at + len(values)] = values
        except Exception as exc:  # the peers wait in the all-gather: they learn of it there
            error = exc
            own[:] = 0.0
            own[failed_at] = -1.0
        self._gather(self._own_stats, self._gathered)
        failed = np.flatnonzero(self.decision.stats.numpy()[:, failed_at] < 0.0)
        if len(failed):
            raise RuntimeError(
                f"adaptive EPLB: the statistics of window {window} failed on EP ranks "
                f"{failed.tolist()}"
            ) from error
        self._event(
            "window",
            window=window,
            open_call=self.window_opened_call,
            stats=self.decision.stats.numpy(),
        )
        try:
            message = self._ask_decision(
                ("window", window) if calls is None else ("window", window, calls)
            )
        except GatherStopped:
            raise
        except Exception as exc:  # noqa: BLE001 - the peers learn of it in the install's ROW
            return ("update", LayoutUpdate(window, failure=f"{type(exc).__name__}: {exc}"))
        self._decided(message[1])
        return message

    def _decided(self, update: LayoutUpdate) -> None:
        """Worker thread: keep the window's imbalance and log the decision at info level."""
        from tensorrt_llm.logger import logger

        if update.imbalance is not None:
            self.imbalance = update.imbalance
        record = {
            f.name: getattr(update, f.name)
            for f in dataclasses.fields(update)
            if f.name not in ("copy_items", "tables", "digest")
        }
        record.update(seq=self.decided, layers=sorted(update.tables), moved=list(update.moved))
        record["replicas"] = dict(update.replicas)
        self.decisions.append(record)
        self.decided += 1
        if not self.log_decisions:
            return
        copy_bytes = sum(
            n * self.transport.expert_bytes(layer) for layer, n in update.replicas.items()
        )
        imbalance = "unknown" if update.imbalance is None else f"{update.imbalance:.3f}"
        logger.info(
            f"adaptive EPLB decision: install={'yes' if update.tables else 'no'}, "
            f"window={update.window}, predicted_gain_ms_per_step={update.gain_ms:.4f}, "
            f"always_on_overhead_ms_per_step=unknown, layers={len(update.tables)}, "
            f"moved_layers={len(update.moved)}, copy_bytes={copy_bytes}, imbalance={imbalance}, "
            f"state={update.state}, reason={update.reason}, timing_values={update.timing_values}"
        )

    def _copies_done(self, update: LayoutUpdate, rows: np.ndarray) -> None:
        """Every rank's copies of ``update`` ran: check that all ranks decided alike."""
        digests = rows[:, ROW.index("digest")]
        if (digests != update.digest).any():
            raise RuntimeError(
                f"adaptive EPLB ranks decided window {update.window} differently: layout digests "
                f"{[hex(int(d)) for d in digests]}"
            )
        apply_call = int(rows[:, ROW.index("copied_call")].max()) + 1
        if self.pending_updates:
            raise RuntimeError("one update is in flight at a time")
        self.pending_updates.append((apply_call, update))
        self._event("copied", window=update.window, apply_call=apply_call, rows=rows)
        self.worker.post(lambda: self._ask_decision(("copied", update.window, rows)))

    def _install(self, update: LayoutUpdate) -> tuple:
        """Worker thread: copy the update's experts as one batch, then all-gather the completion.
        A rank whose copies failed sends ``copied_call`` -1 instead, one whose decision failed -2,
        and every rank stops on it before anything reads the rows: the route tables in use stay,
        which route to no slot the copies wrote."""
        ms, error = 0.0, None
        if update.failure is not None:
            error = RuntimeError(f"the decision process failed: {update.failure}")
        elif update.moved:
            try:
                experts = [
                    (layer, *item) for layer in update.moved for item in update.copy_items[layer]
                ]
                self.transport.copy(experts, self.copy_stream, self._copy_begin, self._copy_end)
                self._copy_end.synchronize()
                ms = self._copy_begin.elapsed_time(self._copy_end)
                self.copied_bytes += sum(
                    n * self.transport.expert_bytes(layer) for layer, n in update.replicas.items()
                )
            except Exception as exc:  # the peers wait in the all-gather: they learn of it there
                error = exc
                with contextlib.suppress(Exception):  # what the copies enqueued ends first
                    self.copy_stream.synchronize()
        code = -2 if update.failure is not None else -1
        row = (self.call if error is None else code, len(update.moved), ms, update.digest)
        rows = torch.zeros(len(self._gathered), len(ROW), dtype=torch.float64)
        self._gather(torch.tensor(row, dtype=torch.float64), list(rows))
        rows = rows.numpy()
        undecided = np.flatnonzero(rows[:, ROW.index("copied_call")] == -2)
        if len(undecided):
            raise RuntimeError(
                f"adaptive EPLB: the decision of window {update.window} failed on EP ranks "
                f"{undecided.tolist()}"
            ) from error
        failed = np.flatnonzero(rows[:, ROW.index("copied_call")] < 0)
        if len(failed):
            raise RuntimeError(
                f"adaptive EPLB: the copies of window {update.window} failed on EP ranks "
                f"{failed.tolist()}"
            ) from error
        if update.empty and self._agreed(update, rows):
            return self._settle_empty(update, rows)
        return ("copied", update, rows)

    @staticmethod
    def _agreed(update: LayoutUpdate, rows: np.ndarray) -> bool:
        """Whether every rank's row is its completion of ``update``: the same digest, from a call
        (the zero row a stopped rank sends at its close is none, and goes to the main thread)."""
        return bool(
            (rows[:, ROW.index("digest")] == update.digest).all()
            and (rows[:, ROW.index("copied_call")] > 0).all()
        )

    def _settle_empty(self, update: LayoutUpdate, rows: np.ndarray) -> tuple:
        """Worker thread: every rank decided an update that changes nothing, so it gets the
        decision process's schedule here and never goes through the main thread's copies-done and
        publish. Ranks that decided differently go to the main thread's check, which stops them."""
        apply_call = int(rows[:, ROW.index("copied_call")].max()) + 1
        self._event("copied", window=update.window, apply_call=apply_call, rows=rows)
        # No timing either: the install timings price the publishes that run, which change tables.
        return self._ask_decision(("copied", update.window, rows))

    def _apply_tables(self, call: int, update: LayoutUpdate) -> None:
        """Install the update's route tables with one timed copy of the span of layers it changes
        (the other layers in it hold the same tables already; none for an update without tables);
        later forwards route by them."""
        # The previous copy from the pinned host tables finished before the window after it closed.
        if self._apply_events:
            raise RuntimeError("the previous route tables' copy is still in flight")
        host_tables = self._host_tables_np
        for layer, tables in update.tables.items():
            host_tables[layer] = tables
            self.applied_window[layer] = update.window
        if update.tables:
            self.steps.applied(update.window, update.keep_baseline)
        if self._apply_event_pairs:
            begin, end = self._apply_event_pairs.popleft()
        else:
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        if update.tables:
            first, stop = min(update.tables), max(update.tables) + 1
            self.tables[first:stop].copy_(self._host_tables[first:stop], non_blocking=True)
            self.installs += 1
            self.installed_layers += len(update.tables)
        end.record()
        self._apply_events.append((update.window, len(update.tables), begin, end))
        self._event("applied", window=update.window, call=call, layers=sorted(update.tables))
