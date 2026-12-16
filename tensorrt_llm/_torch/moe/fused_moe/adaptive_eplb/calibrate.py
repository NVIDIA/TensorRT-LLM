# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Calibration of the backend's decode time model on the GPUs it prices."""

from __future__ import annotations

import contextlib
import errno
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
import re
import tempfile
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pynvml
import torch

import tensorrt_llm
from tensorrt_llm._torch.autotuner import AutoTuner

from . import policy

CALIBRATION = ("tensorrt_llm.adaptive_eplb.decode_time_model", 1)
"""Schema and version of a calibration file of the decode time model."""
KEYS = ("per_active_slot_us", "per_extra_tile_us", "per_row_us", "hot_slot_extra_tile_us")
# What the fixed costs time per home-only design: the layer alone, then with the route op on the
# home table and on a table with replicas.
FIXED_PARTS = ("layer", "route_home", "route_replicas")
DIGEST_WORDS = 1 << 22
"""int: 32-bit words of a tensor :func:`snapshot` digests at a time: one chunk at a time is widened
to int64 (32 MiB, squared in place); a tensor of at most 16 MiB is copied whole instead."""
CACHE_LOCK = ".adaptive_eplb.lock"
"""Lock file in the calibration cache directory serializing rank-0 publication and eviction."""


@dataclass(frozen=True)
class Settings:
    """Internal calibration parameters (:data:`SETTINGS`), included in the cache key."""

    designs: int = 128
    fixed_designs: int = 8
    reps: int = 3
    iters: int = 10
    warmup: int = 2
    holdout_z: float = 3.0


SETTINGS = Settings()
CACHE_MAX_ENTRIES = 32


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def cache_path(config: object, identity: dict) -> Path | str:
    """The cache file of a run of ``identity``: ``calibration_cache_dir``, else ``adaptive_eplb``
    under ``TRTLLM_CACHE_DIR``; or why the run has none: neither is set, or NVML cannot tell the
    driver, without which the key could name another driver's calibration."""
    root = config.calibration_cache_dir or os.environ.get("TRTLLM_CACHE_DIR")
    if not root:
        return "no cache directory (calibration_cache_dir or TRTLLM_CACHE_DIR)"
    try:
        versions = platform_versions()
    except Exception as error:  # noqa: BLE001 - uncached, the run still calibrates
        return f"the GPU driver version is unreadable ({type(error).__name__}: {error})"
    key = dict(identity, settings=asdict(SETTINGS), schema=CALIBRATION)
    wheels = importlib.metadata.distributions(name="tensorrt_llm")  # the build: its source commit
    build = sorted(
        {u for w in wheels for u in w.metadata.get_all("Project-URL") or [] if "/commit/" in u}
    )
    lib = Path(tensorrt_llm.__file__).parent / "libs" / "libth_common.so"  # and its kernels' bytes,
    build.append(file_sha256(lib) if lib.is_file() else None)  # also when replaced under one wheel
    fit = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()  # this measurement and its fit
    key.update(trtllm_version=tensorrt_llm.__version__, build=build, fit=fit, **versions)
    folder = Path(os.path.expanduser(root))
    folder = folder if config.calibration_cache_dir else folder / "adaptive_eplb"
    return folder / f"{digest(key)}.json"


def file_sha256(path: Path) -> str:
    """The sha256 of the file at ``path``, read 1 MiB at a time (0.2 s for a 234 MB library)."""
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def platform_versions() -> dict:
    """What changes the kernels' times or the designs outside the run's identity: the GPU driver and
    its CUDA version (NVML), the CUDA runtime, numpy (its generator draws the designs and keeps no
    stream across versions)."""
    pynvml.nvmlInit()
    try:
        driver, cuda = pynvml.nvmlSystemGetDriverVersion(), pynvml.nvmlSystemGetCudaDriverVersion()
    finally:
        pynvml.nvmlShutdown()
    driver = driver.decode() if isinstance(driver, bytes) else driver
    return dict(driver=driver, cuda=cuda, cuda_runtime=torch.version.cuda, numpy=np.__version__)


def read_cache(path: Path | str) -> str | None:
    try:
        return path.read_text() if isinstance(path, Path) else None
    except (OSError, UnicodeDecodeError):
        return None


@contextlib.contextmanager
def cache_lock(path: Path | str, timeout_s: float = 5.0) -> Iterator[str | None]:
    """Serialize rank-0 cache publication and eviction on :data:`CACHE_LOCK` beside ``path``; yields
    why the cache cannot be locked (keeping the fit in memory only) instead of raising."""
    if isinstance(path, str):
        yield path
        return
    fd: int | None = None
    failure: str | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path.parent / CACHE_LOCK, os.O_CREAT | os.O_RDWR, 0o666)
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as error:
                if not isinstance(error, BlockingIOError) and error.errno not in (
                    errno.EACCES,
                    errno.EAGAIN,
                    errno.EWOULDBLOCK,
                ):
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    closing, fd = fd, None
                    with contextlib.suppress(OSError):
                        os.close(closing)
                    failure = f"{path} lock timed out after {timeout_s:g}s"
                    break
                time.sleep(min(0.02, remaining))
    except OSError as error:
        if fd is not None:
            closing, fd = fd, None
            with contextlib.suppress(OSError):
                os.close(closing)
        failure = f"{path} is not writable ({type(error).__name__}: {error})"
    except BaseException:
        if fd is not None:
            closing, fd = fd, None
            with contextlib.suppress(OSError):
                os.close(closing)
        raise
    if failure is not None:
        yield failure
        return
    assert fd is not None
    try:
        yield None
    finally:
        try:
            os.close(fd)
        except OSError as error:
            from tensorrt_llm.logger import logger

            logger.warning(
                f"adaptive EPLB could not close cache lock for {path} "
                f"({type(error).__name__}: {error})"
            )


def write_cache(path: Path | str, text: str) -> str | None:
    """Write ``text`` at ``path``; why it stays in memory only, if it does."""
    if isinstance(path, str):  # why the run has no cache file
        return path
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as staging:
            part = Path(staging, path.name)
            part.write_text(text)
            os.replace(part, path)
        if not path.is_file():
            return f"{path} was not published"
    except OSError as error:
        return f"{path} is not writable ({type(error).__name__}: {error})"
    return None


def _fit_state(
    path: Path, expected: tuple[dict, list[int]] | None = None
) -> tuple[str, str | None]:
    """``("absent" | "valid" | "corrupt" | "unreadable", reason)`` of a calibration file path."""
    from .balancer import _calibration_buckets

    try:
        if path.is_symlink():
            return "unreadable", f"{path} is a symlink"
        if not path.exists():
            return "absent", None
        if not path.is_file():
            return "unreadable", f"{path} is not a regular file"
        text = path.read_text()
        if expected is None:  # Eviction and replay-only writes have no replacement fit.
            doc = json.loads(text)
            keys = {"schema", "version", "identity", "measurement", "rates", "buckets"}
            if not isinstance(doc, dict) or set(doc) != keys or type(doc["version"]) is not int:
                return "corrupt", None
            expected = doc["identity"], [b["tokens"] for b in doc["buckets"]]
        _calibration_buckets(text, path, *expected)
    except FileNotFoundError:
        return "absent", None
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return "corrupt", None
    except OSError as error:
        return "unreadable", f"{path} is not readable ({type(error).__name__}: {error})"
    return "valid", None


def publish_cache(
    path: Path | str,
    text: str | None,
    times: dict,
    keep: int = CACHE_MAX_ENTRIES,
    *,
    expected: tuple[dict, list[int]] | None = None,
) -> tuple[str | None, list[str]]:
    """Publish the replay before the optional fit under :func:`cache_lock`. Preserve an
    unreadable fit or one matching the expected identity and decode buckets for this run.
    Return ``(warning_reason, eviction_failures)``."""
    if isinstance(path, str):
        return (path if text is not None else None), []
    replay = path.with_suffix(".times.json")
    replay_text = None
    if times:
        try:
            replay_text = json.dumps(times)
        except (TypeError, ValueError, OverflowError) as error:
            why = f"{replay} is not serializable ({type(error).__name__}: {error})"
            return (why if text is not None else None), []
    if text is None and replay_text is None:
        return None, []
    with cache_lock(path) as locked:
        if locked is not None:
            return (locked if text is not None else None), []
        state, why = _fit_state(path, expected if text is not None else None)
        if state == "valid":
            return None, []
        if state == "unreadable":
            return (why if text is not None else None), []
        if text is None:
            if replay_text is None:
                return None, []
            err = write_cache(replay, replay_text)
            return (None, evict(replay, keep)) if err is None else (None, [])
        if replay_text is not None:
            err = write_cache(replay, replay_text)
            if err is not None:
                return err, []
        err = write_cache(path, text)
        if err is not None:
            return err, []
        return None, evict(path, keep)


def _is_replay(path: Path) -> bool:
    """Recognize a replay before counting or unlinking it."""
    try:
        if path.is_symlink() or not path.is_file():
            return False
        doc = json.loads(path.read_text())
        if not isinstance(doc, dict) or not doc:
            return False
        for token, row in doc.items():
            if not re.fullmatch(r"[1-9][0-9]*", token) or set(row) != {"model_us", "us"}:
                return False
            model, reps = row["model_us"], row["us"]
            if not isinstance(model, list) or not model or not isinstance(reps, list) or not reps:
                return False
            for values in (model, *reps):
                if not isinstance(values, list) or len(values) != len(model):
                    return False
                if not all(type(v) in (int, float) and 0 <= v < float("inf") for v in values):
                    return False
        return True
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return False


def _file_stamp(path: Path) -> tuple[int, int]:
    stat = path.stat(follow_symlinks=False)
    return stat.st_ino, stat.st_mtime_ns


def evict(written: Path, keep: int) -> list[str]:
    """Delete all but the ``keep`` newest calibrations beside ``written`` (by write time; never
    ``written`` or its pair), removing a replay only after its fit was removed or confirmed absent;
    0 keeps all. A ``.times.json`` without its calibration (no bucket held, or a corrupt file
    there) is an entry of its own. Only ``<sha256>.json`` files of this schema and times of its
    layout count, so a shared directory keeps everything else; a file another process deleted or
    atomically refreshed first is skipped."""
    if keep <= 0:
        return []
    own = re.fullmatch(r"([0-9a-f]{64})(\.times)?\.json", written.name)
    own_stem = own[1] if own else None
    entries, failed = [], []
    try:
        for path in written.parent.glob("*.json"):
            name = re.fullmatch(r"([0-9a-f]{64})(\.times)?\.json", path.name)
            times = bool(name and name[2])  # alone: one beside its calibration goes with it
            if not name or path == written or name[1] == own_stem:
                continue
            if times:
                state, _ = _fit_state(path.with_name(f"{name[1]}.json"))
                if state in ("valid", "unreadable") or not _is_replay(path):
                    continue
            elif _fit_state(path)[0] != "valid":
                continue
            try:
                stamp = _file_stamp(path)
                replay_stamp = None
                if not times:
                    replay = path.with_suffix(".times.json")
                    if _is_replay(replay):
                        replay_stamp = _file_stamp(replay)
                entries.append((stamp[1], path.name, path, stamp, replay_stamp))
            except (OSError, ValueError):  # gone, or not ours
                continue
    except OSError as error:
        return [f"{written.parent} ({type(error).__name__}: {error})"]
    for *_, path, stamp, replay_stamp in sorted(entries, reverse=True)[keep - 1 :]:
        try:
            if _file_stamp(path) != stamp:  # refreshed via os.replace after scan
                continue
            path.unlink()
        except FileNotFoundError:
            pass
        except OSError as error:
            failed.append(f"{path} ({type(error).__name__}: {error})")
            continue
        if replay_stamp is not None:
            replay = path.with_suffix(".times.json")
            try:
                if _file_stamp(replay) == replay_stamp:
                    replay.unlink()
            except FileNotFoundError:
                pass
            except OSError as error:
                failed.append(f"{replay} ({type(error).__name__}: {error})")
    return failed


def make_designs(g: SimpleNamespace, n: int, rng: np.random.Generator) -> np.ndarray:
    """``n`` designs ``[ep, slots]``: random active slots, rows per GPU, concentration, hot slots."""
    total, cap, out = g.ep * g.T * g.K, g.ep * g.T, []  # a slot takes a token at most once
    while len(out) < n:
        hot = np.zeros((g.ep, g.M))
        for r in rng.choice(g.ep, rng.integers(0, g.ep // 4 + 2), replace=False):
            hot[r, 0] = min(cap, g.tile * rng.integers(1, cap // g.tile + 2)) - rng.integers(64)
        hot = np.maximum(hot, 0)  # a bucket of fewer rows per GPU than the jitter
        w = rng.lognormal(0, rng.uniform(0, 1.5), hot.shape) * (hot == 0)
        w *= (np.arange(g.M) < rng.integers(1, g.M + 1, (g.ep, 1))) * rng.lognormal(0, 0.7)
        rest = int(total - hot.sum())
        x = hot + rng.multinomial(max(rest, 0), (w / w.sum()).ravel()).reshape(w.shape)
        if rest >= 0 and x.max() <= cap:
            out.append(x.astype(np.int64))
    return np.stack(out)


def natural_designs(
    g: SimpleNamespace, pairs: int, rng: np.random.Generator, experts: int
) -> tuple[np.ndarray, np.ndarray]:
    """``2 * pairs`` paired home vs replica designs ``[ep, slots]`` and their replica counts."""
    geometry = policy.ExpertGeometry(experts, g.ep * g.M, g.ep)
    home, most = geometry.home_layout(), policy.active_slots(geometry)
    if most <= experts or pairs <= 0:
        return np.zeros((0, g.ep, g.M), np.int64), np.zeros(0, np.int64)
    total, cap = g.ep * g.T * g.K, g.ep * g.T  # an expert takes a token at most once
    first = -(-total // (experts * g.tile))  # the tiles of an expert at the mean rows
    spans = max(1, min(4, cap // g.tile - first + 1))
    out, replicas = [], []
    while len(out) < 2 * pairs:
        tiles = first + len(replicas) // 2 % spans  # the hot expert's tiles in this pair
        limit = min(cap, tiles * g.tile)  # no expert beyond them
        w = rng.lognormal(0, rng.uniform(0, 1.5), experts)
        load = rng.multinomial(total, w / w.sum())
        if tiles > 1:  # the hottest expert's rows in its last tile, the others' in proportion
            top, want = int(np.argmax(load)), int(rng.integers(limit - g.tile + 1, limit + 1))
            others, gap = np.delete(load, top), want - int(load[top])
            if gap > others.sum():
                continue
            if gap > 0:
                others -= rng.multivariate_hypergeometric(others, gap)
            elif gap < 0:
                others += rng.multinomial(-gap, np.delete(w, top) / np.delete(w, top).sum())
            load = np.insert(others, top, want)
        while (load > limit).any():  # the rows beyond the limit, to the experts with room
            excess, load = int(np.maximum(load - limit, 0).sum()), np.minimum(load, limit)
            room = w * (load < limit)
            load += rng.multinomial(excess, room / room.sum())
        n = int(rng.integers(experts + 1, most + 1))
        layout = policy.plan_layout(load, geometry, home, home, n).layout
        pair = [np.zeros(g.ep * g.M, np.int64) for _ in range(2)]
        pair[0][home >= 0] = load[home[home >= 0]]
        for expert in range(experts):
            slots = np.flatnonzero(layout == expert)
            pair[1][slots] = rng.multinomial(load[expert], np.full(len(slots), 1.0 / len(slots)))
        out += [x.reshape(g.ep, g.M) for x in pair]
        replicas += [0, n - experts]
    return np.stack(out), np.array(replicas, np.int64)


def forced_routes(x: np.ndarray, rank: int, top_k: int) -> np.ndarray:
    """Rank ``rank``'s ``[tokens, top_k]`` global slot ids routing design ``x`` ``[ep, slots]``."""
    rows = np.repeat(np.arange(x.size), x.ravel())[rank :: len(x)]
    return np.ascontiguousarray(rows.reshape(top_k, -1).T)


def model_terms(xs: np.ndarray, tile_rows: int) -> np.ndarray:
    """``[N, ep, 4]`` unit-cost terms of designs ``xs`` ``[N, ep, slots]``, in :data:`KEYS` order."""
    units = [policy.TimeModel(*w, scale=1.0, tile_rows=tile_rows) for w in np.eye(4)]
    flat = xs.reshape(-1, xs.shape[-1]).astype(float)
    return np.stack([m.layer_time_us(flat, 1) for m in units], -1).reshape(*xs.shape[:2], 4)


def fit_read(terms: np.ndarray, costs: np.ndarray, y: np.ndarray) -> float:
    """The read cost ``theta >= 0`` of a slot with rows that fits the designs best."""
    slots, rest = terms[..., 0], terms[..., 1:] @ costs[1:]
    theta, seen, rows = costs[0], set(), np.arange(len(y))
    while True:
        busiest = np.argmax(theta * slots + rest, 1)
        if busiest.tobytes() in seen:
            return theta
        seen.add(busiest.tobytes())
        a = np.stack([np.ones(len(y)), slots[rows, busiest], rest[rows, busiest]], 1)
        _, k_theta, k = np.linalg.lstsq(a, y, rcond=None)[0]
        if not k > 0.0:
            return costs[0] or float(rest.max())
        theta = max(k_theta, 0.0) / k


def read_cost(terms: np.ndarray, costs: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """``(theta, held-out RMSE at theta, at the prior read cost)`` of a bucket's designs."""
    held = np.arange(len(y)) % 4 == 3

    def held_rmse(theta):
        p = (terms @ np.r_[theta, costs[1:]]).max(1)
        k, a = np.polyfit(p[~held], y[~held], 1)
        return float(np.sqrt(np.mean((y[held] - a - k * p[held]) ** 2)))

    fitted, own = held_rmse(fit_read(terms[~held], costs, y[~held])), held_rmse(costs[0])
    return (fit_read(terms, costs, y) if fitted < own else costs[0]), fitted, own


def fit_bucket(p: np.ndarray, y: np.ndarray, rng: np.random.Generator, draws: int = 1000) -> tuple:
    """``(scale, its SE, z)`` of a bucket's designs."""
    idx = np.arange(len(p))
    out, fit = idx[idx % 4 == 3], idx[idx % 4 != 3]

    def slope(i):
        return np.polyfit(p[i], y[i], 1)[0]

    def draw(i):
        return slope(rng.choice(i, len(i)))

    boot = np.array([(draw(idx), draw(out) - draw(fit)) for _ in range(draws)])
    return slope(idx), boot[:, 0].std(ddof=1), (slope(out) - slope(fit)) / boot[:, 1].std(ddof=1)


def replica_cost(
    p: np.ndarray,
    y: np.ndarray,
    replicas: np.ndarray,
    k: float,
    rng: np.random.Generator,
    draws: int = 1000,
) -> tuple[float, float]:
    """``(us, its SE)`` per replica that pairs of :func:`natural_designs` take beyond the model."""
    extra = (y[1::2] - y[::2]) - k * (p[1::2] - p[::2])
    n = (replicas[1::2] - replicas[::2]).astype(float)

    def slope(i: np.ndarray) -> float:
        return float(extra[i] @ n[i] / max(n[i] @ n[i], 1e-30))

    idx = np.arange(len(n))
    boot = [slope(rng.choice(idx, len(idx))) for _ in range(draws)]
    return slope(idx), float(np.std(boot, ddof=1)) if len(idx) > 1 else float("inf")


def route_tables(x: np.ndarray, homes: int) -> list[np.ndarray]:
    """``[home layout, packed home table, packed table with replicas]`` of home-only design ``x``
    ``[ep, slots]``; the replicas are those a plan on ``x``'s rows places."""
    ep, slots = x.shape
    geometry = policy.ExpertGeometry(ep * homes, ep * slots, ep)
    home = geometry.home_layout()
    load = x[:, :homes].reshape(-1).astype(float)
    plan = policy.plan_layout(load, geometry, home, home, policy.active_slots(geometry))
    tables = [
        policy.build_route_tables(t, None, ep * homes, ep * slots).packed()
        for t in (home, plan.layout)
    ]
    return [home, *(np.array(t, dtype=np.int32) for t in tables)]


def fixed_costs(t: np.ndarray) -> dict[str, tuple[float, float]]:
    """Per-layer costs ``(mean, SE)`` in us of the fixed parts' times ``t`` ``[reps, D, parts]``."""
    c = {name: t[..., i] for i, name in enumerate(FIXED_PARTS)}
    parts = dict(route_us=c["route_replicas"] - c["route_home"])
    parts.update(route_home_us=c["route_home"] - c["layer"])
    n = t[..., 0].size
    return {k: (float(v.mean()), float(v.std(ddof=1) / np.sqrt(n))) for k, v in parts.items()}


class AgreedFailure(RuntimeError):
    """A failure every EP rank raised at the same vote, so none is left in a collective."""


# What a rank gathers while timing: the vote on its prepared launches (an error text, or None), then per pass its
# (microseconds per step, host microseconds per launch), or the error text of a pass that failed.
GatherPayload = str | tuple[list[float], float] | None


class LiveTimer:
    """Time forced routes on the live layer, taking the slowest rank for each launch."""

    def __init__(
        self,
        backend: object,
        rank: int,
        num_experts: int,
        settings: Settings,
        gather: Callable[[GatherPayload], list],
    ) -> None:
        self.backend, self.rank, self.num_experts = backend, rank, num_experts
        self.settings, self.gather, self.host_us = settings, gather, 0.0
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.sm_clock_mhz = backend.max_sm_clock_mhz()

    def refusal(self) -> str | None:
        """Why the layer cannot launch on forced routes now, if it cannot."""
        if AutoTuner.get().is_tuning_mode or torch.cuda.is_current_stream_capturing():
            return "the autotuner is tuning or a CUDA graph is being captured"
        return None

    def _ids(self, x: np.ndarray, top_k: int) -> torch.Tensor:
        ids = torch.from_numpy(forced_routes(x, self.rank, top_k))
        return ids.to(self.device, self.backend.slot_id_dtype)

    def _failure(self, error: BaseException, tokens: int) -> str:
        return f"{type(error).__name__}: {error} (EP rank {self.rank}, bucket {tokens})"

    def _agree(self, why: str | None) -> None:
        """Vote this rank's failure ``why`` (None: ready) and raise the first on every rank."""
        failure = next((w for w in self.gather(why) if w), None)
        if failure:
            raise AgreedFailure(failure)

    def _passes(self, tokens: int, top_k: int, xs: np.ndarray, *, fixed: bool) -> np.ndarray:
        s, why = self.settings, None

        def agree(error: BaseException | None) -> None:
            self._agree(None if error is None else self._failure(error, tokens))

        y, passes, time_steps, kinds = np.empty((0, 0)), [], None, []
        try:
            steps = self._steps(tokens, top_k, xs, fixed)
            y = np.empty((s.reps, len(steps)))
            passes = []
            for rep in range(s.reps):
                order = np.random.default_rng([rep, tokens]).permutation(len(steps))
                passes.append((order, [steps[i] for i in order]))
            kinds = steps[: 2 if fixed else 1]
            time_steps = self.backend.prepare_time_decode_steps(tokens, self.sm_clock_mhz)
        except Exception as error:  # noqa: BLE001 - all EP ranks must vote
            why = self._failure(error, tokens)
        if why is not None:
            self._agree(why)  # the vote of the peers' first probe
        for rep, (order, ordered_steps) in enumerate(passes):
            # Only pass 0's probes vote via megamoe_before_enqueue (followed by one sync vote once
            # the probe stream drains); host_us calibration and timed passes run with agree=None,
            # and any post-launch error is voted at self.gather(mine) below.
            kwargs = (
                dict(agree=agree, probes=[ordered_steps[0], *kinds])
                if rep == 0
                else dict(agree=None)
            )
            try:
                mine = time_steps(ordered_steps, warmup=s.warmup, iters=s.iters, **kwargs)
            except AgreedFailure:
                raise  # every rank raised it at the same probe
            except Exception as error:  # noqa: BLE001 - all EP ranks must see it
                mine = self._failure(error, tokens)
            got = self.gather(mine)
            failure = next((g for g in got if isinstance(g, str)), None)
            if failure is not None:
                raise RuntimeError(failure)
            times, hosts = zip(*got)
            y[rep, order] = np.max(times, axis=0)
            self.host_us = max(self.host_us, *hosts)
        return y

    def designs(self, tokens: int, top_k: int, xs: np.ndarray) -> np.ndarray:
        """``[reps, N]`` us of designs ``xs``."""
        return self._passes(tokens, top_k, xs, fixed=False)

    def fixed(self, tokens: int, top_k: int, xs: np.ndarray) -> np.ndarray:
        """``[reps, D, FIXED_PARTS]`` us of home-only designs ``xs``, the route op writing the
        layer's route staging as the balancer's route does, into statistics of its own."""
        y = self._passes(tokens, top_k, xs, fixed=True)
        return y.reshape(len(y), len(xs), len(FIXED_PARTS))

    def _steps(self, tokens: int, top_k: int, xs: np.ndarray, fixed: bool) -> list[Callable]:
        if not fixed:
            return [lambda ids=self._ids(x, top_k): ids for x in xs]
        homes, steps = self.num_experts // len(xs[0]), []
        rows = policy.statistics_buffers(1, self.num_experts, self.device)
        on = torch.ones(1, dtype=torch.int32, device=self.device)
        stats = (rows["rows"][0], rows["forwards"][0], on)
        weights = torch.full((tokens, top_k), 1.0 / top_k, device=self.device)
        fallback = torch.empty(
            (tokens, top_k), dtype=self.backend.slot_id_dtype, device=self.device
        )
        for x in xs:
            ids = self._ids(x, top_k)
            home, *tables = (torch.from_numpy(t).to(self.device) for t in route_tables(x, homes))
            experts = home[ids.long()].int()
            steps.append(lambda ids=ids: ids)
            for table in tables:
                split = table.split([self.num_experts] * 2 + [home.numel()] * 2)
                steps.append(lambda t=split, e=experts: self._route(e, t, weights, stats, fallback))
        return steps

    def _route(self, experts, table, weights, stats, fallback: torch.Tensor) -> torch.Tensor:
        staging = self.backend.route_staging(*experts.shape, experts.device)
        if staging is None:
            out, pair, word = fallback, (None, None), None
        else:
            out, pair = staging.topk_idx, (weights, staging.topk_weights)
            word = staging.live_row_word
        route = torch.ops.trtllm.adaptive_eplb_route_into
        route(experts, *table, self.rank, out, *pair, *stats, True, word)
        return out[: experts.shape[0]]


def calibrate(
    backend: object,
    tokens: list[int],
    *,
    identity: dict,
    expert_bytes: int,
    num_experts: int,
    num_slots: int,
    rank: int,
    gather: Callable[[object], list],
    settings: Settings,
    timer: object = None,
    rates: tuple[float, float] | None = None,
) -> tuple[str | None, str | None, dict]:
    """Collectively return the calibration text, refusal reason and per-bucket design timings."""
    start = time.perf_counter()
    # Set in the try below. A failure there is voted and every rank returns before they are read.
    ep = top_k = 0
    tiles: dict = {}
    plans: dict = {}
    units: dict = {}
    try:
        ep, top_k = int(identity["ep_size"]), int(identity["top_k"])
        tokens = sorted({int(t) for t in tokens})
        tiles = {t: identity["tile_rows"].get(str(t)) for t in tokens}  # each bucket's tactic's
        unknown = [t for t, tile in tiles.items() if not tile]
        why = f"no launch resolved the tactic of buckets {unknown}" if unknown else None
        timer = timer or LiveTimer(backend, rank, num_experts, settings, gather)
        why = getattr(timer, "refusal", lambda: None)() or why
        prior = np.r_[float(rates is not None), 1, 1, 1]
        if rates is None:  # one microsecond per slot read and per row: the fit's units
            probe = backend.decode_time_model(expert_bytes, (1e6, 1e6), tile_rows=1)
            rates = (1e6 * probe["per_active_slot_us"], 1e6 * probe["per_row_us"])
        for t in tokens if why is None else ():  # every rank draws the same designs
            fields = backend.decode_time_model(expert_bytes, rates, tile_rows=tiles[t])
            units[t] = np.array([fields[k] for k in KEYS]) * prior
            g = SimpleNamespace(ep=ep, M=num_slots // ep, T=t, K=top_k, tile=tiles[t])
            rng = np.random.default_rng([ep, t])
            xs = make_designs(g, settings.designs, rng)
            homes = SimpleNamespace(**dict(vars(g), M=num_experts // ep))
            own = make_designs(homes, settings.fixed_designs, rng)
            own = np.concatenate([own, np.zeros((*own.shape[:2], g.M - homes.M), int)], 2)
            # A quarter more designs, in pairs, of the load decode steps put on the layer.
            pairs = math.ceil(settings.designs / 8)
            near = natural_designs(g, pairs, np.random.default_rng([ep, t, 2]), num_experts)
            plans[t] = np.concatenate([xs, near[0]]), own, len(xs), near[1]
        vote = why, digest(identity), digest({t: x.tolist() for t, (x, *_) in plans.items()})
    except Exception as error:  # noqa: BLE001 - every rank must reach the design vote
        vote = f"{type(error).__name__}: {error} (EP rank {rank})", None, None
    votes = gather(vote)
    why = next((w for w, *_ in votes if w), None)
    if why is None and len({v[1:] for v in votes}) > 1:
        why = "the EP ranks resolve different decode kernels or designs"
    if why is not None:
        return None, why, {}
    buckets, times, failure = [], {}, None

    def fit(t, designs, n, replicas, y_all, fixed):
        route = fixed_costs(fixed)["route_us"]
        terms_all = model_terms(designs, tiles[t])
        unit = units[t]
        # The random designs fit the model; the pairs of natural designs only price their replicas.
        xs, y, terms, y_near = designs[:n], y_all[:, :n], terms_all[:n], np.median(y_all[:, n:], 0)
        theta, held_fit, held_own = read_cost(terms, unit, ym := np.median(y, 0))
        p = (terms @ np.r_[theta, unit[1:]]).max(1)
        k, se, z = fit_bucket(p, ym, np.random.default_rng([ep, t, 1]))
        rmse = np.std(ym - k * p)
        p_near = (terms_all[n:] @ np.r_[theta, unit[1:]]).max(1)
        replica, replica_se = 0.0, float("inf")
        if len(replicas) > 1:
            replica, replica_se = replica_cost(
                p_near, y_near, replicas, k, np.random.default_rng([ep, t, 3])
            )
        buckets.append(dict(tokens=t, scale=float(k), se=float(se), holdout_z=round(float(z), 2)))
        fine = abs(z) <= settings.holdout_z and k > 0 and np.isfinite([k, theta]).all()
        buckets[-1].update(held=bool(fine))  # else no trusted model there
        buckets[-1].update(designs=len(xs), rmse_us=round(float(rmse), 2), tile_rows=tiles[t])
        buckets[-1].update(median_us=round(float(np.median(y)), 2))
        buckets[-1].update(per_active_slot_us=float(theta), route_us=max(route[0], 0.0))
        buckets[-1].update(read_holdout_rmse_us=[round(held_fit, 2), round(held_own, 2)])
        # Only a cost the pairs resolve beyond holdout_z SE prices the replicas of a held bucket.
        if fine and replica > settings.holdout_z * replica_se and np.isfinite(replica):
            buckets[-1].update(replica_us=float(replica))
        fitted = [round(float(v), 4) if np.isfinite(v) else None for v in (replica, replica_se)]
        buckets[-1].update(natural_designs=len(replicas), replica_fit_us=fitted)
        model_us = np.r_[p, p_near]
        times[str(t)] = dict(model_us=model_us.round(3).tolist(), us=y_all.round(3).tolist())

    # Every rank times every bucket, then fits on its own (only rank 0's fit is kept). A failure in
    # a fit or in the serialization (every rank fits the same times, yet memory can run out on one)
    # is voted at the next collective, so every rank ends the calibration there together.
    timed = {}
    for t, (designs, own, *_) in plans.items():
        timed[t] = timer.designs(t, top_k, designs), timer.fixed(t, top_k, own)
    try:
        for t, (designs, _, n, replicas) in plans.items():
            fit(t, designs, n, replicas, *timed[t])
    except Exception as error:  # noqa: BLE001 - voted with the clock
        failure = f"{type(error).__name__}: {error} (EP rank {rank})"
    clocks = gather((failure, time.time(), time.perf_counter() - start))
    failure = next((f for f, *_ in clocks if f), None)
    if failure is not None:
        return None, failure, {}
    try:
        measured = dict(asdict(settings), trtllm_version=tensorrt_llm.__version__, slots=num_slots)
        measured.update(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(clocks[0][1])))
        measured.update(seconds=round(max(c[2] for c in clocks), 1))
        measured.update(host_us_per_launch=round(float(getattr(timer, "host_us", 0.0)), 1))
        doc = dict(zip(("schema", "version"), CALIBRATION), identity=identity, buckets=buckets)
        doc.update(rates=dict(hbm_bytes_per_s=rates[0], fp4_dense_flops_per_s=rates[1]))
        text = json.dumps(dict(doc, measurement=measured), indent=1, sort_keys=True)
    except Exception as error:  # noqa: BLE001 - voted with the text
        text, failure = None, f"{type(error).__name__}: {error} (EP rank {rank})"
    texts = gather((failure, text))
    failure = next((f for f, _ in texts if f), None)
    if failure is not None:
        return None, failure, {}
    text = texts[0][1]  # rank 0's fit: every rank holds the same times, not always the same fit
    held = any(b["held"] for b in json.loads(text)["buckets"])
    why = None if held else f"no bucket's held-out designs agree within {settings.holdout_z} SE"
    return text, why, times


def snapshot(tensors: list[torch.Tensor]) -> list[torch.Tensor]:
    """Per tensor, a copy, or for a large one the sums and sums of squares of its 32-bit words by
    :data:`DIGEST_WORDS`: what :func:`unchanged` compares."""
    out = []
    for tensor in tensors:
        flat = tensor.detach().reshape(-1)
        if flat.numel() * flat.element_size() <= 4 * DIGEST_WORDS:
            out.append(flat.clone())
            continue
        sums = []
        for view in flat.view(torch.int32).split(DIGEST_WORDS):  # one chunk widened at a time
            chunk = view.long()
            total = chunk.sum()
            sums.append(torch.stack((total, chunk.mul_(chunk).sum())))
        out.append(torch.stack(sums))
    return out


def unchanged(before: list[torch.Tensor], after: list[torch.Tensor]) -> bool:
    return len(before) == len(after) and all(map(torch.equal, before, after))
