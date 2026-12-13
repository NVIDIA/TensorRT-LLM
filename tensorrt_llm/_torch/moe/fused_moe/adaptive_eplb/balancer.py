# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The adaptive EPLB load balancer and its per-layer handle.

Statistics and slot routing run inside the forward, so CUDA graphs capture them and no host work
is needed per step.
"""

from __future__ import annotations

import contextlib
import ctypes
import ipaddress
import json
import math
import os
import socket
import struct
import threading
import time
from collections.abc import Callable, Sequence
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

import numpy as np
import pynvml
import torch
import torch.distributed as dist

import tensorrt_llm
from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
from tensorrt_llm._torch.utils import get_device_uuid
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

from ..moe_load_balancer import BaseMoeLoadBalancer
from . import calibrate
from .calibrate import CALIBRATION
from .policy import (
    ExpertGeometry,
    ExpertStatistics,
    TimeModel,
    active_slots,
    build_route_tables,
    statistics_buffers,
)
from .runtime import (
    GATHER_SLICE_S,
    AdaptiveRuntime,
    DecisionConfig,
    DecisionProcess,
    GatherStopped,
)
from .transport import (
    PeerSlotTransport,
    _plan_layer,
    find_backends,
    migrate_model_weights,
    peer_copy_gap,
    prepare_layers,
)

if TYPE_CHECKING:
    from tensorrt_llm.llmapi.llm_args import MoeAdaptiveLoadBalancerConfig
    from tensorrt_llm.mapping import Mapping

    from .transport import AdaptiveEplbBackend


def time_layer_copy(
    transport: PeerSlotTransport,
    layer: int,
    geometry: ExpertGeometry,
    stream: torch.cuda.Stream,
) -> float:
    """Milliseconds per replica of the copies of one layer's install, at the slowest rank;
    collective over EP.

    Every rank copies into its free slots of ``layer`` as many experts as an install places on a
    GPU, each from the home slots of a rank half the EP group away. The ranks copy at the same
    time, once every rank's blocks hold their weights (:func:`~.transport.migrate_model_weights`
    returns once they do on every rank), and the same copies run once untimed first. No route
    table points at a free slot, so the copies change no result.
    """
    rank, size, homes = transport.ep_rank, geometry.ep_size, geometry.local_experts
    replicas = active_slots(geometry) // size - homes

    def agreed(local: Callable) -> list:
        try:
            value = local()
        except Exception as error:  # noqa: BLE001 - every EP rank must reach the vote
            value = f"{type(error).__name__}: {error}"
        votes = transport.allgather(value)
        for rank, vote in enumerate(votes):
            if isinstance(vote, str):
                raise RuntimeError(
                    f"adaptive EPLB startup copy failed on EP rank {rank}: {vote}"
                )
        return votes

    def measure() -> float:
        experts = [
            (layer, homes + j, (rank + size // 2 + j) % size, j % homes)
            for j in range(replicas)
        ]
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        for _ in range(2):
            try:
                transport.copy(experts, stream, start, end)
                end.synchronize()
            except Exception:
                stream.synchronize()  # a partial submission may have no recorded end event
                raise
        return start.elapsed_time(end)

    return max(agreed(measure)) / max(1, replicas)


TERMS = (
    "per_active_slot_us",
    "route_us",
    "replica_us",
)  # a calibration's optional costs (us)


def nvlink_domain_error(comm: object) -> tuple[str | None, int]:
    """Why the EP group of ``comm`` is not one NVLink domain (``None`` when it is), and its hosts.

    Every GPU needs its NVLink up (``MnnvlMemory.supports_mnnvl``); a group over several hosts
    needs one NVLink fabric (MNNVL): the same NVML fabric cluster and clique on every GPU.
    Collective over ``comm``.
    """
    up, fabric = False, None
    try:  # every rank reaches the vote below: a failure here only marks this GPU
        up = MnnvlMemory.supports_mnnvl()
        pynvml.nvmlInit()
        try:
            info = (
                pynvml.c_nvmlGpuFabricInfoV_t()
            )  # pynvml structures take no keyword arguments
            info.version = pynvml.nvmlGpuFabricInfo_v2
            handle = pynvml.nvmlDeviceGetHandleByUUID(
                get_device_uuid(torch.cuda.current_device())
            )
            pynvml.nvmlDeviceGetGpuFabricInfoV(handle, ctypes.byref(info))
        finally:
            pynvml.nvmlShutdown()
        if info.state == pynvml.NVML_GPU_FABRIC_STATE_COMPLETED:
            fabric = (bytes(info.clusterUuid).hex(), int(info.cliqueId))
    except Exception:  # noqa: BLE001 - whatever fails, this rank still votes
        pass
    views = comm.allgather((up, socket.gethostname(), fabric))
    hosts = len({host for _, host, _ in views})
    if not all(up for up, _, _ in views):
        return "a GPU of the EP group has no NVLink with all links up", hosts
    if hosts > 1 and (views[0][2] is None or len({f for _, _, f in views}) > 1):
        return "the EP group spans hosts that share no NVLink fabric (MNNVL)", hosts
    return None, hosts


def calibration_identity(
    backend: object, ep_size: int, hosts: int, tokens: Sequence[int], num_slots: int
) -> dict:
    """What a calibration holds for: the GPU, the EP group, its slots and the decode kernels."""
    return dict(
        device=torch.cuda.get_device_name(),
        nvml_device_lookup="cuda_uuid",
        sm=get_sm_version(),
        sm_count=torch.cuda.get_device_properties().multi_processor_count,
        ep_size=int(ep_size),
        hosts=int(hosts),
        num_slots=int(num_slots),
        **backend.decode_calibration_identity(list(tokens)),
    )


def _calibration_buckets(
    text: str, path: str | Path, identity: dict, tokens: Sequence[int]
) -> tuple[dict, dict[int, dict], dict[int, int]]:
    """Validate the cached data against the serving kernels before asking the backend to price it."""
    doc = json.loads(text)
    if (
        not isinstance(doc, dict)
        or (doc.get("schema"), doc.get("version")) != CALIBRATION
    ):
        raise ValueError(
            f"{path} is not a calibration file of version {CALIBRATION[1]}"
        )
    parts = [doc.get(key) for key in ("identity", "rates", "measurement")]
    buckets = doc.get("buckets")
    if not (
        all(isinstance(part, dict) for part in parts)
        and isinstance(parts[0].get("tactics"), dict)
        and isinstance(buckets, list)
        and buckets
        and all(isinstance(bucket, dict) for bucket in buckets)
    ):
        raise ValueError(f"{path} does not have the layout of a calibration file")

    def real(x, low=0.0):  # a finite number, above 0 or at least low
        return type(x) in (int, float) and (x > 0 or x >= low) and x < math.inf

    for key in ("hbm_bytes_per_s", "fp4_dense_flops_per_s"):
        if not real(parts[1].get(key), math.inf):
            raise ValueError(f"{path}: rates.{key} out of range")
    for b in buckets:
        if type(b.get("tokens")) is not int or b["tokens"] <= 0:
            raise ValueError(f"{path}: invalid bucket tokens")
        if type(b.get("held", True)) is not bool:
            raise ValueError(f"{path}: invalid bucket held flag")
        if not (
            real(b.get("scale"), math.inf) and all(real(b[k]) for k in TERMS if k in b)
        ):
            b.update(held=False, scale=1.0, **{k: 0.0 for k in TERMS if k in b})
    theirs, per_bucket = doc["identity"], ("tactics", "launch_buckets", "tile_rows")
    wrong = [
        key
        for key in identity
        if key not in per_bucket and theirs.get(key) != identity[key]
    ]
    bucket_of = {b["tokens"]: b for b in buckets}
    if len(bucket_of) != len(buckets):
        raise ValueError(f"{path} has duplicate decode buckets")
    wrong += [f"bucket {t}" for t in tokens if t not in bucket_of]
    wrong += [
        f"{key} of bucket {t}"
        for key in per_bucket
        for t in tokens
        if t in bucket_of
        and (theirs.get(key) or {}).get(str(t)) != identity.get(key, {}).get(str(t))
    ]
    if wrong:
        raise ValueError(f"{path}: missing or mismatched {', '.join(wrong)}")
    bucket_of = {t: bucket_of[t] for t in tokens}
    if not any(b.get("held", True) for b in bucket_of.values()):
        raise ValueError(f"{path} has no trusted decode bucket for this run")
    known = identity.get("tile_rows", {})
    tiles = {t: b.get("tile_rows", known.get(str(t))) for t, b in bucket_of.items()}
    for t, tile in tiles.items():
        if type(tile) is not int or tile <= 0 or tile != known.get(str(t)):
            raise ValueError(f"{path}: invalid tile rows for bucket {t}")
    return doc, bucket_of, tiles


def load_time_model(
    backend: object,
    path: str,
    expert_bytes: int,
    identity: dict,
    tokens: Sequence[int],
    text: str,
) -> tuple[TimeModel | None, str | None]:
    """Price validated serving buckets. An invalid cache can be refitted; a backend failure propagates."""
    try:
        doc, bucket_of, tiles = _calibration_buckets(text, path, identity, tokens)
    except (ValueError, TypeError, AttributeError) as error:
        return None, str(error)
    rates = (doc["rates"]["hbm_bytes_per_s"], doc["rates"]["fp4_dense_flops_per_s"])
    fields = backend.decode_time_model(expert_bytes, rates, tile_rows=tiles[max(tiles)])
    own = dict(
        zip(TERMS, (fields["per_active_slot_us"], 0.0))
    )  # a bucket without them keeps these
    by_rows = tuple(  # a bucket with its measured read cost solves the shares by time
        (
            t * identity["top_k"],
            float(b["scale"]),
            *(float(b.get(k, x)) for k, x in own.items()),
        )
        + (TERMS[0] in b, tiles[t], b.get("held", True))
        + (
            (float(b[TERMS[2]]),) if TERMS[2] in b else ()
        )  # a measured cost of its replicas
        for t, b in sorted(bucket_of.items())
    )
    if doc["measurement"].get("trtllm_version") != tensorrt_llm.__version__:
        logger.warning(
            f"{path} was measured with TensorRT LLM {doc['measurement'].get('trtllm_version')}"
        )
    _, scale, read, route, timed, *_ = by_rows[-1]
    replica = float(bucket_of[max(bucket_of)].get(TERMS[2], 0.0))
    fields.update(scale=scale, per_active_slot_us=read, replica_us=replica)
    launches = launch_kernel_rows(identity, sorted(bucket_of))
    model = TimeModel(
        **fields,
        scales=by_rows,
        route_us=route,
        time_shares=timed,
        launch_rows=launches,
    )
    return model, None


def launch_kernel_rows(
    identity: dict, tokens: Sequence[int]
) -> tuple[tuple[float, float], ...]:
    """Per decode bucket of ``tokens``, the ``(fewest, most]`` rows per GPU of the MoE launches that run its
    kernel: those of more tokens than the backend's next smaller launch bucket (``launch_ladder``) up to the
    bucket's own (``launch_buckets``), times top-k. Empty when the backend names no launch ladder."""
    ladder = sorted(int(rung) for rung in identity.get("launch_ladder") or ())
    if not ladder:
        return ()
    top_k, buckets = int(identity["top_k"]), identity["launch_buckets"]
    rows = []
    for t in tokens:
        launch = int(buckets[str(int(t))])
        below = max((rung for rung in ladder if rung < launch), default=0)
        rows.append((float(below * top_k), float(launch * top_k)))
    return tuple(rows)


def note_decode_launches(backend: object, on: bool) -> None:
    """Have ``backend``'s kernel launches note the tactic each runs (``on``), or stop: its
    ``decode_calibration_identity`` reads them. Only while a calibration waits for them, so a model
    whose balancer calibrates nothing pays nothing per launch. A backend may lack the hook."""
    note = getattr(backend, "record_decode_launches", None)
    if note is not None:
        note(bool(on))


STATS_GROUP_TIMEOUT = timedelta(minutes=5)
"""timedelta: Timeout for statistics gloo group creation and collectives once EP ranks join."""
STATS_STORE_TIMEOUT = timedelta(seconds=2)
"""timedelta: Per-RPC socket timeout on the cooperative statistics ``TCPStore``."""
STATS_WARN_AFTER_S = 1800.0
"""float: Seconds a statistics all-gather waits for peer EP ranks before logging a warning."""


def statistics_group(ranks: list[int]) -> dist.ProcessGroup:
    """Create the gloo group of ``ranks`` that the runtime's statistics all-gathers run on."""
    return dist.new_group(
        ranks,
        backend="gloo",
        use_local_synchronization=True,
        timeout=STATS_GROUP_TIMEOUT,
    )


def _bind_store_timeout(store: dist.Store, timeout: timedelta) -> None:
    """Apply ``SO_RCVTIMEO``/``SO_SNDTIMEO`` to ``TCPStore``'s client socket on Linux so C++
    ``check``/``compare_set`` RPCs cannot block indefinitely when the store master stops
    responding."""
    target: object = store
    while hasattr(target, "_inner"):
        target = getattr(target, "_inner")
    port = getattr(target, "port", None)
    if not isinstance(target, dist.TCPStore) or not isinstance(port, int) or port <= 0:
        return
    sec = max(0.05, timeout.total_seconds())
    whole = int(sec)
    tv = struct.pack("ll", whole, int(round((sec - whole) * 1_000_000)))
    with contextlib.suppress(OSError):
        entries = os.listdir("/proc/self/fd")
        for name in entries:
            try:
                dup_fd = os.dup(int(name))
            except (OSError, ValueError):
                continue
            sock = None
            try:
                sock = socket.socket(fileno=dup_fd)
                if (
                    sock.type == socket.SOCK_STREAM
                    and sock.getpeername()[1] == port
                    and sock.getsockname()[1] != port
                ):
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVTIMEO, tv)
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO, tv)
            except OSError:
                pass
            finally:
                if sock is not None:
                    sock.close()
                else:
                    os.close(dup_fd)


def ep_gather(
    group: dist.ProcessGroup,
    store: dist.Store,
    ep_size: int,
    warn_after_s: float = STATS_WARN_AFTER_S,
) -> Callable:
    """``gather(send, rows, leave)`` on ``group`` coordinated through ``store`` before gloo."""
    _bind_store_timeout(store, min(STATS_STORE_TIMEOUT, STATS_GROUP_TIMEOUT))
    seq = 0
    notified = False
    left_work: list = []

    def _stopped(
        leave: threading.Event, s: int, cause: BaseException | None = None
    ) -> NoReturn:
        if not leave.is_set():
            leave.wait(timeout=0.2)
        if leave.is_set():
            raise GatherStopped("statistics gather stopped") from cause
        if cause is not None:
            raise cause
        raise RuntimeError(f"adaptive EPLB statistics all-gather {s} stopped by a peer")

    def cancel() -> bool:
        nonlocal notified
        if notified:
            return True
        s = seq
        try:
            store.set("closed", "1")
            for k in (s - 1, s, s + 1):
                if k >= 0:
                    store.compare_set(f"d/{k}", "", "stop")
            notified = True
            return True
        except Exception:  # noqa: BLE001 - best-effort cancellation RPC
            return False

    def pending_work() -> bool:
        left_work[:] = [w for w in left_work if not w.is_completed()]
        return bool(left_work)

    def gather(
        send: torch.Tensor, rows: list[torch.Tensor], leave: threading.Event
    ) -> None:
        nonlocal seq
        s, seq = seq, seq + 1
        key, kind = f"d/{s}", f"{send.dtype}:{send.numel()}"
        cleanup = False
        try:
            if leave.is_set() or store.check(["closed"]):
                store.compare_set(key, "", "stop")
                _stopped(leave, s)
            agreed = store.compare_set(f"k/{s}", "", kind).decode()
            if agreed != kind:
                store.compare_set(key, "", f"mismatch:{agreed}")
            elif store.add(f"a/{s}", 1) == ep_size:
                store.compare_set(key, "", f"go:{kind}")
                cleanup = True
            t0, warned = time.monotonic(), False
            while not store.check([key]):
                if leave.is_set() or store.check(["closed"]):
                    store.compare_set(key, "", "stop")
                    break
                waited = time.monotonic() - t0
                if not warned and waited >= warn_after_s:
                    warned = True
                    logger.warning(
                        f"adaptive EPLB: statistics all-gather {s} has waited {waited:.0f}s "
                        "for peer EP ranks"
                    )
                poll_s = 0.01 if waited < 0.5 else GATHER_SLICE_S
                wait_s = max(0.005, warn_after_s - waited) if not warned else poll_s
                leave.wait(timeout=min(poll_s, wait_s))
            verdict = store.get(key).decode()
        except GatherStopped:
            raise
        except Exception as error:  # noqa: BLE001 - store errors during close stop cleanly
            _stopped(leave, s, error)
        if verdict == "stop":
            _stopped(leave, s)
        if verdict != f"go:{kind}":
            raise RuntimeError(
                f"adaptive EPLB statistics all-gather {s} shape mismatch ({verdict!r} vs {kind!r})"
            )
        work = dist.all_gather(rows, send, group=group, async_op=True)
        t_gloo = time.monotonic()
        while not work.is_completed():
            gloo_waited = time.monotonic() - t_gloo
            if leave.is_set() and gloo_waited >= 0.2:
                if not work.is_completed():
                    left_work.append(work)
                raise GatherStopped("statistics gather stopped")
            leave.wait(
                timeout=0.005 if gloo_waited < 0.2 else min(0.05, GATHER_SLICE_S)
            )
        try:
            work.wait()
        except RuntimeError as error:
            if leave.is_set():
                raise GatherStopped("statistics gather stopped") from error
            raise
        if cleanup and s >= 2:
            delete = getattr(store, "delete_key", None)
            if delete is not None:
                with contextlib.suppress(Exception):
                    for p in ("k", "a", "d"):
                        delete(f"{p}/{s - 2}")

    gather.store, gather.group = store, group
    gather.cancel, gather.pending_work = cancel, pending_work
    return gather


NO_LAYER = (
    "no MoE layer runs on an implementation that supports adaptive EPLB (NVFP4 experts on the "
    "MegaMoE CuTe DSL backend do; MXFP8 and MXFP4 experts have none)"
)
"""Why adaptive EPLB cannot start on a model whose MoE layers all run outside the balancer."""
CONTEXT_SERVER = (
    "moe_config.load_balancer mode 'adaptive': adaptive EPLB applies to generation servers only "
    "(it replicates hot experts for the decode steps), and this is a disaggregated context server "
    "(TRTLLM_DISAGG_ROLE=context). Drop moe_config.load_balancer, or use mode 'standard' for a "
    "static expert placement"
)
"""Why adaptive EPLB refuses a disaggregated context server."""
HELIX_CP = (
    "moe_config.load_balancer mode 'adaptive' does not support Helix context parallelism: the "
    "balancer and its MNNVL memory take their EP ranks from the mapping with Helix CP, whose EP "
    "rank is not the MoE layers' EP rank once they fold the CP ranks into TP. Drop "
    "moe_config.load_balancer, or run without Helix CP"
)
"""Why adaptive EPLB refuses a mapping with Helix context parallelism."""


class AdaptiveMoeLayerLoadBalancer:
    """Graph-safe layer routes and statistics, without standard host migration hooks.

    Args:
        manager: The model-level balancer that owns this layer.
        layer_idx: The MoE layer's index in the model.
        expert_count: The layer's routed experts.
        slot_count_per_rank: Weight slots per EP rank, home copies included.
        repeated_count: Calls of the layer per forward (MTP repeats).
    """

    produces_replica_plan = False
    stages_routes = True
    # The dispatch router can map a batch with context requests too: router_route(records_rows=True)
    # maps every row without counting it, and record_routed_rows counts the generation rows apart.
    records_routed_rows = True

    def __init__(
        self,
        manager: AdaptiveMoeLoadBalancer,
        *,
        layer_idx: int,
        expert_count: int,
        slot_count_per_rank: int,
        repeated_count: int = 1,
    ) -> None:
        self.manager = manager
        self.layer_idx = int(layer_idx)
        self.expert_count = int(expert_count)
        self.num_slots = int(slot_count_per_rank) * manager.ep_size
        self.repeated_count = int(repeated_count)
        self.statistics: ExpertStatistics | None = None
        self._tables: list[torch.Tensor] = []
        self._slot_dtype = torch.int32
        self._route_staging: (
            Callable[[int, int, torch.device], object | None] | None
        ) = None
        self._route_live_row_word: (
            Callable[[int, torch.device], torch.Tensor | None] | None
        ) = None
        self._pending: tuple[torch.Tensor, bool] | None = None
        self._route_into = None
        # Local token rows of the forward the calls so far covered (a chunked forward's offset).
        self._rows_seen = 0
        self._seen_iter = 0
        self._calls_in_iter = 0
        # (first, counted) of a router_route that left the counting of a batch with context
        # requests to record_routed_rows; None otherwise.
        self._routed_rows: tuple[bool, bool] | None = None
        # How many of those records no record_routed_rows consumed (see _drop_routed_rows).
        self.dropped_routed_rows = 0

    def _note_iter_call(self) -> None:
        manager = self.manager
        if manager.in_iter and not manager._iter_split:
            it = manager._iter_id
            self._calls_in_iter = (
                1 if self._seen_iter != it else self._calls_in_iter + 1
            )
            self._seen_iter = it
            if self._calls_in_iter > self.repeated_count:
                manager._iter_split = True

    def get_repeat_count(self) -> int:
        return self.repeated_count

    def is_static_routing(self) -> bool:
        return False

    def is_dynamic_routing(self) -> bool:
        """False: no host statistics, host weight migration or stage hooks."""
        return False

    def records_statistics(self) -> bool:
        """True: the MoE modules pass every forward's routed experts to the statistics hooks."""
        return True

    def need_load_shared_weights(self) -> bool:
        return False

    @property
    def home_slots_only(self) -> bool:
        """Whether the layer serves its home slots alone (``balance`` off): no launch uses the
        replica slots, and the backend sizes its kernel workspaces for the home slots'
        (:meth:`AdaptiveMoeLoadBalancer.prepare_runtime` detaches the layer before any launch)."""
        return self.manager.config.balance == "off"

    def get_load_expert_ids(self) -> list[int]:
        local = self.expert_count // self.manager.ep_size
        start = self.manager.ep_rank * local
        return list(range(start, start + local))

    def home_layout(self) -> list[int]:
        """Every expert on its home slot (:meth:`~.policy.ExpertGeometry.home_layout`)."""
        geometry = ExpertGeometry(
            self.expert_count, self.num_slots, self.manager.ep_size
        )
        return geometry.home_layout().tolist()

    def set_initial_weight_assignments(
        self, initial_weight_assignments: Sequence[int]
    ) -> None:
        """Nothing to set: every layer starts at its home layout."""

    def prepare_device_state(
        self,
        slot_dtype: torch.dtype,
        device: torch.device | str,
        route_staging: Callable[[int, int, torch.device], object | None] | None = None,
        route_live_row_word: Callable[[int, torch.device], torch.Tensor | None]
        | None = None,
    ) -> None:
        """Bind the layer's statistics and route tables on ``device`` before the first forward.

        ``slot_dtype`` is the dtype the backend reads slot ids in, and ``route_staging`` and
        ``route_live_row_word`` its methods of those names, if it has them.
        """
        manager = self.manager
        flag = manager.recording_flag(device)
        self.statistics = ExpertStatistics.of(
            manager.statistics(device), self.layer_idx, flag
        )
        tables = manager.route_tables(device)[self.layer_idx]
        self._tables = tables.split([self.expert_count] * 2 + [self.num_slots] * 2)
        self._table_row = tables
        self._off = torch.zeros(1, dtype=torch.int32, device=tables.device)
        self._slot_dtype = slot_dtype
        self._route_staging = route_staging
        self._route_live_row_word = route_live_row_word
        self._route_into = torch.ops.trtllm.adaptive_eplb_route_into

    def update_local_statistic(
        self,
        local_raw_expert_ids: torch.Tensor,
        is_first_stage: bool,
        is_last_stage: bool,
        allreduce: object = None,
    ) -> None:
        """Keep the routes of a chunk or repeat; the next :meth:`route` of the same ids adds them to
        the statistics.

        Forwards that are not recorded (context steps, warmup) record nothing, except under CUDA
        graph capture, where the device flag gates every replay.
        """
        statistics = self.statistics
        self._note_iter_call()
        self._drop_routed_rows()
        pending, self._pending = self._pending, None
        if pending is not None:
            statistics.record(*pending)
        if self.manager.recording or (
            statistics.rows.is_cuda and torch.cuda.is_current_stream_capturing()
        ):
            self._pending = (
                self._counted(local_raw_expert_ids, is_first_stage),
                is_first_stage,
            )

    def _counted(self, ids: torch.Tensor, first: bool) -> torch.Tensor:
        """The rows of ``ids`` (a call's ``[tokens, top_k]``) that count: all of them, or in a batch
        with context requests those of the generation tokens (``manager.counted_rows``), placed
        after the rows of the forward's earlier chunks. A slice, which :meth:`route` records apart.
        """
        rows = self.manager.counted_rows
        if first:
            self._rows_seen = 0
        start, n = self._rows_seen, ids.shape[0]
        self._rows_seen += n
        if rows is None:
            return ids
        return ids[min(max(rows[0] - start, 0), n) : min(max(rows[1] - start, 0), n)]

    update_statistic_with_local_ids = update_local_statistic

    def router_route(self, first: bool, records_rows: bool = False) -> tuple | None:
        """The adaptive route for a backend whose dispatch router maps and counts this layer's routes.

        Args:
            first: Whether this is the layer's first call in the forward, which counts the forward.
            records_rows: Whether the caller will pass the call's expert ids to
                :meth:`record_routed_rows` after the launch. In a batch with context requests the
                router then maps every row without counting, and :meth:`record_routed_rows` counts
                the generation rows.

        Returns:
            None in a batch with context requests unless ``records_rows`` (only its generation rows
            count, which the separate launches record), else
            ``(table, rows, forwards, enabled, first)``: the layer's packed route table row, its
            statistics rows and forward count, the recording flag where :meth:`update_local_statistic`
            would keep the routes (recording, or under CUDA graph capture, where the flag gates every
            replay; else, and in a batch with context requests, a flag that is never set), and
            ``first``.
        """
        mixed = self.manager.counted_rows is not None
        if mixed and not records_rows:
            return None  # a batch with context requests counts part of its rows: separate launches
        self._note_iter_call()
        pending, self._pending = self._pending, None
        if pending is not None:
            self.statistics.record(*pending)
        statistics = self.statistics
        counted = self.manager.recording or (
            statistics.rows.is_cuda and torch.cuda.is_current_stream_capturing()
        )
        self._drop_routed_rows()
        self._routed_rows = (bool(first), bool(counted)) if mixed else None
        enabled = statistics.enabled if counted and not mixed else self._off
        return (
            self._table_row,
            statistics.rows,
            statistics.forwards,
            enabled,
            bool(first),
        )

    def _drop_routed_rows(self) -> None:
        """Forget a router record that no :meth:`record_routed_rows` consumed. Its call was mapped
        without counting its generation rows, so the statistics miss them unless a separate launch
        of the same call counted them. The drops are counted in ``dropped_routed_rows`` and
        warned about once per layer, so a caller that skips ``record_routed_rows`` shows up in the
        log."""
        if self._routed_rows is None:
            return
        self._routed_rows = None
        self.dropped_routed_rows += 1
        if self.dropped_routed_rows == 1:
            logger.warning(
                f"adaptive EPLB layer {self.layer_idx}: router_route(records_rows=True) was not "
                "followed by record_routed_rows, so the router did not count the generation rows "
                "of its mixed step; further drops of this layer are counted in "
                "dropped_routed_rows, not logged"
            )

    def record_routed_rows(self, token_selected_experts: torch.Tensor) -> None:
        """Count the generation rows of a call the router mapped without counting
        (:meth:`router_route` with ``records_rows`` in a batch with context requests), as
        :meth:`update_local_statistic` and :meth:`route` would have: the rows of
        ``manager.counted_rows`` after the forward's earlier chunks, the forward on its first call
        (an empty slice counts the forward too). Nothing to do after any other call.

        Args:
            token_selected_experts: The call's ``[tokens, top_k]`` expert ids, as the router read
                them.
        """
        routed, self._routed_rows = self._routed_rows, None
        if routed is None:
            return
        first, counted = routed
        if counted:
            self.statistics.record(self._counted(token_selected_experts, first), first)

    def route(
        self,
        token_selected_experts: torch.Tensor,
        offset_by_ep_rank: bool = False,
        *,
        overlap_fn: Callable[[], None] | None = None,
        token_final_scales: torch.Tensor | None = None,
        quantize: tuple | None = None,
    ) -> torch.Tensor:
        """Map every routed expert to a slot, in one launch that also adds the kept routes to the
        statistics.

        Ids outside the experts map to ``num_slots``. With ``token_final_scales`` (``[tokens,
        top_k]`` float32) and a backend that stages routes, the launch writes the slots and weights
        into the backend's staging and returns a view of it, which the backend does not stage again.
        Under the staging's live-row word the rows of padding requests are staged as -1 and 0 and
        not counted, as the backend's kernel drops them. Without a staging, the backend's
        ``route_live_row_word`` gives the word where its next launch drops them too, so the
        statistics count the same rows either way; other launches count every row. With
        ``quantize`` (``x, global_scale, x_fp4, x_sf``), the launch also quantizes ``x``.
        ``offset_by_ep_rank`` is unused (kept for the balancer interface).

        Returns:
            The slot ids, ``[tokens, top_k]``, or a view of the backend's staging.
        """
        ids = token_selected_experts
        self._drop_routed_rows()
        pending, self._pending = self._pending, None
        if pending is not None and pending[0] is not ids:
            self.statistics.record(*pending)
            pending = None
        staging = None
        if (
            self._route_staging is not None
            and token_final_scales is not None
            and token_final_scales.dtype == torch.float32
            and token_final_scales.is_contiguous()
            and token_final_scales.shape == ids.shape
        ):
            rows, top_k = ids.shape
            staging = self._route_staging(rows, top_k, ids.device)
        if staging is None:
            out = torch.empty_like(ids, dtype=self._slot_dtype)
            weights = (None, None)
            word = (
                None
                if self._route_live_row_word is None
                else self._route_live_row_word(ids.shape[0], ids.device)
            )
        else:
            out = staging.topk_idx
            weights = (token_final_scales, staging.topk_weights)
            word = staging.live_row_word
        stats = (
            (None, None, None, True)
            if pending is None
            else (*self.statistics, pending[1])
        )
        self._route_into(
            ids,
            *self._tables,
            self.manager.ep_rank,
            out,
            *weights,
            *stats,
            word,
            *(quantize or ()),
        )
        if overlap_fn is not None:
            overlap_fn()
        return out[: ids.shape[0]]


class AdaptiveMoeLoadBalancer(BaseMoeLoadBalancer):
    """Model-level adaptive EPLB balancer of rank ``ep_rank`` of ``ep_size``.

    Statistics and routes live on the device, so a forward outside ``MoeLoadBalancerIterContext``
    (the first replay after a graph capture) is recorded like any other.

    Args:
        ep_rank: This rank's index in the expert-parallel group.
        ep_size: The expert-parallel group size.
        config: The ``moe_load_balancer`` configuration of mode ``adaptive``.
        mapping: The model's parallel mapping.
        server_role: The disaggregated serving role (``normalize_disagg_role`` of
            ``TRTLLM_DISAGG_ROLE``): ``"generation"`` balances every step; None, an aggregated
            server, counts only the steps without context tokens; ``"context"`` is refused.
    """

    def __init__(
        self,
        *,
        ep_rank: int,
        ep_size: int,
        config: MoeAdaptiveLoadBalancerConfig,
        mapping: Mapping,
        server_role: str | None = None,
    ) -> None:
        if server_role == "context":
            raise ValueError(CONTEXT_SERVER)
        helix = getattr(mapping, "has_cp_helix", None)
        if callable(helix) and helix() is True:
            raise ValueError(HELIX_CP)
        self.ep_rank = int(ep_rank)
        self.ep_size = int(ep_size)
        self.config = config
        self.mapping = mapping
        self.num_slots = int(config.num_slots)
        self.num_local_slots = self.num_slots // self.ep_size
        self.layers: list[AdaptiveMoeLayerLoadBalancer] = []
        self.top_k: int | None = (
            None  # the first balanced layer's: a launch's rows per token
        )
        self.next_layer_repeated_count: int | None = None
        self.in_iter = False
        self._iter_id = 0
        self._iter_split = False
        self.is_shutdown = False
        self._previous_balancer: BaseMoeLoadBalancer | None = None
        self.enable_statistic = False
        self.enable_update_weights = False
        self.transport: PeerSlotTransport | None = None
        self.copy_stream: torch.cuda.Stream | None = None
        self.runtime: AdaptiveRuntime | None = None
        # Why adaptive EPLB stays off on this platform (:meth:`prepare_runtime`), if it does.
        self.off_reason: str | None = None
        # Whether the forwards now running record their routes.
        self.recording = False
        self._skipped = False
        # The local token rows ``[start, stop)`` that count in a batch that also runs context
        # requests (its generation tokens); None when every row counts.
        self.counted_rows: tuple[int, int] | None = None
        # Whether only the steps without context tokens count: on an aggregated server a step in
        # which any rank runs context tokens counts and times nothing (it still routes by the
        # installed layouts); a disaggregated generation server counts every step.
        self.generation_steps_only = server_role != "generation"
        # The batch observe_scheduled_batch saw last, which observe_step_contexts classifies again
        # (before the first: a warmup batch without requests, for the engine's own warmup forwards).
        self._step: tuple[int, bool, bool, tuple[int, int] | None] = (
            0,
            True,
            True,
            None,
        )
        # Whether a window is open: the device flag counts only while this and ``recording`` hold.
        # Without a runtime no window is scheduled and every recorded forward counts; the runtime
        # closes and opens windows on its own schedule (``on_window``).
        self.window_open = True
        self._recording_flag: torch.Tensor | None = None
        self._flag_value = 0
        self._route_tables: torch.Tensor | None = None
        self._statistics: dict[str, torch.Tensor] | None = None
        # What before_capture calibrates and starts the runtime with, if prepare_runtime found none.
        self._pending: tuple | None = None

    def is_static_routing(self) -> bool:
        return False

    def set_repeated_for_next_layer(self, repeated_count: int) -> None:
        if repeated_count <= 0:
            raise ValueError("repeat count must be positive")
        self.next_layer_repeated_count = int(repeated_count)

    def add_layer(
        self,
        expert_count: int,
        top_k: int,
        slot_count_per_rank: int,
        aux_stream: torch.cuda.Stream | None = None,
    ) -> AdaptiveMoeLayerLoadBalancer:
        """Register one MoE layer and return its handle; ``ValueError`` if it does not fit the config."""
        self.config.validate_expert_capacity(expert_count)
        first = self.layers[0].expert_count if self.layers else int(expert_count)
        if int(expert_count) != first and self.config.balance != "off":
            # Every table, statistics row and decision of the balancer has one expert count.
            raise ValueError(
                f"adaptive EPLB balances MoE layers of one expert count: MoE layer "
                f"{len(self.layers)} has {expert_count} experts, the first balanced layer {first} "
                "(e.g. a draft model's MoE layers beside its target's). Run such a model without "
                "moe_config.load_balancer, or with balance: off"
            )
        if int(slot_count_per_rank) != self.num_local_slots:
            raise ValueError(
                f"layer slot count {slot_count_per_rank} differs from the configured "
                f"{self.num_local_slots} local slots"
            )
        layer = AdaptiveMoeLayerLoadBalancer(
            self,
            layer_idx=len(self.layers),
            expert_count=expert_count,
            slot_count_per_rank=slot_count_per_rank,
            repeated_count=self.next_layer_repeated_count or 1,
        )
        self.next_layer_repeated_count = None
        self.layers.append(layer)
        if self.top_k is None:
            self.top_k = int(top_k)
        return layer

    def _nothing_before_runtime(self, *args: object, **kwargs: object) -> None:
        """Nothing to do: the slot weights move in :meth:`prepare_runtime`."""

    register_weight_slots_after_to_cuda = _nothing_before_runtime
    finalize_model = _nothing_before_runtime
    set_warm_up_iter_count = _nothing_before_runtime

    def prepare_runtime(
        self, model: torch.nn.Module, decode_tokens: Sequence[int] = ()
    ) -> None:
        """Check the deployment, move the slot weights into MNNVL memory and time one layer's install
        copy (:func:`time_layer_copy`). Collective over EP; runs before the KV cache is sized. The
        time model and the runtime come in the CUDA graph warmup (:meth:`before_capture`).

        ``decode_tokens`` are the tokens per GPU per forward of every decode bucket the deployment
        runs. A model that balances no layer, because no backend of its layers supports adaptive
        EPLB (MXFP8 or MXFP4 experts), is refused with a ``ValueError``. Every rank checks that the
        EP group is one NVLink domain (:func:`nvlink_domain_error`) and that it can copy experts
        from every EP rank (:meth:`platform_gap`); the ranks vote, and where any check fails on any
        rank, or the ranks balance different layers, every rank logs why and keeps adaptive EPLB
        off: the layers serve their home layouts (:meth:`_serve_home_slots`) and record no
        statistics. Under ``balance`` off the MoE modules drop their handles and serve their home
        slots. A failure on any rank, from finding the layers' backends to the weights' migration,
        raises on every rank before any rank enters a later collective.
        """
        if self.config.balance == "off":  # one config on every rank: no collective
            backends = find_backends(model, self.layers)
            self._detach(model, self.layers)
            for backend in backends.values():
                backend.serve_home_slots()
            self.off_reason = "balance is off"
            logger.info(
                "adaptive EPLB balance=off: the MoE layers serve their home slots"
            )
            return
        if not self.layers:  # decided by the model, so every rank raises
            raise ValueError(
                f"adaptive EPLB cannot start: {NO_LAYER}. Use NVFP4 experts or remove "
                "moe_config.load_balancer."
            )
        backends = {}
        first = self.layers[0].layer_idx
        device = torch.device("cuda", torch.cuda.current_device())
        unprepared = (
            None  # a local failure, voted below: a peer must not wait in a collective
        )
        invalid_slots = False
        try:
            backends = find_backends(model, self.layers)
            validate_slots = getattr(
                backends[first], "validate_adaptive_num_slots", None
            )
            if validate_slots is not None:
                try:
                    validate_slots(self.num_slots)
                except ValueError:
                    invalid_slots = True
                    raise
            prepare_layers(backends, self.layers, device)
        except Exception as error:  # noqa: BLE001 - the vote carries any error to every rank
            prefix = "invalid_slots: " if invalid_slots else ""
            unprepared = (
                f"{prefix}{type(error).__name__}: {error} (EP rank {self.ep_rank})"
            )
        backend = backends.get(first)
        transport = PeerSlotTransport(self.mapping)
        why, hosts = nvlink_domain_error(transport)
        tokens = list(decode_tokens)
        # Read only once every rank's checks passed: a failed one votes a gap and every rank returns.
        expert_bytes = 0
        try:  # this rank's checks; whatever they raise becomes its vote, so every rank votes
            why = why or self.platform_gap(backend)
            if why is None and self.config.time_model == "off":
                why = "time_model is off, so no time model prices the installs"
            if why is None:
                expert_bytes = _plan_layer(first, backend).expert_bytes
        except Exception as error:  # noqa: BLE001 - the vote carries any error to every rank
            why = f"{type(error).__name__}: {error}"
            logger.warning(
                f"adaptive EPLB start-up check failed on EP rank {self.ep_rank}: {why}"
            )
        votes = transport.allgather((why, len(self.layers), unprepared))
        failed = [error for *_, error in votes if error]
        if (
            failed
        ):  # a layer without device state cannot serve, so every rank stops start-up
            slot_errors = [
                e.removeprefix("invalid_slots: ")
                for e in failed
                if e.startswith("invalid_slots: ")
            ]
            if slot_errors:
                raise ValueError(slot_errors[0])
            raise RuntimeError(
                f"adaptive EPLB could not prepare its layers: {'; '.join(failed)}"
            )
        stopped = [
            f"{gap} (EP rank {rank})" for rank, (gap, *_) in enumerate(votes) if gap
        ]
        if not stopped and len({layers for _, layers, _ in votes}) > 1:
            stopped = ["the EP ranks balance different MoE layers"]
        if stopped:
            self.off_reason = stopped[0]
            logger.warning(
                f"adaptive EPLB is off: {self.off_reason}; the MoE layers keep their home layouts"
            )
            if len({layers for _, layers, _ in votes}) == 1:
                self._serve_home_slots(model, backends, transport)
            return
        try:
            copy_stream = migrate_model_weights(backends, transport, device)
            geometry = ExpertGeometry(
                self.layers[0].expert_count, self.num_slots, self.ep_size
            )
            copy_ms = time_layer_copy(transport, first, geometry, copy_stream)
        except BaseException:
            if hasattr(transport, "rollback_reservation"):
                transport.rollback_reservation()
            raise
        self.transport, self.copy_stream = transport, copy_stream
        logger.info(
            f"adaptive EPLB balances {len(self.layers)} MoE layers; one layer's install copy "
            f"takes {copy_ms:.3f} ms per replica at start-up"
        )
        # cached or calibrated in the CUDA graph warmup, whose launches name the tactics
        self._pending = (backend, hosts, expert_bytes, tokens, copy_ms)
        note_decode_launches(backend, True)
        self.off_reason = "its time model comes in the CUDA graph warmup, not run yet"
        logger.info(f"adaptive EPLB stays off until {self.off_reason}")

    def _detach(
        self, model: torch.nn.Module, layers: Sequence[AdaptiveMoeLayerLoadBalancer]
    ) -> None:
        """Drop the handles of ``layers`` from the MoE modules, which then run as without a balancer."""
        for module in model.modules():
            if getattr(module, "layer_load_balancer", None) in layers:
                module.layer_load_balancer = None

    def _serve_home_slots(
        self,
        model: torch.nn.Module,
        backends: dict[int, AdaptiveEplbBackend],
        transport: object,
    ) -> None:
        """After a veto every EP rank shares, serve the home slots of every layer whose backend can
        (``serve_home_slots``), as under ``balance`` off: the kernel of the home experts, without
        the route table. A layer whose backend has no such kernel, or cannot launch it in the
        workspaces sized for every slot, keeps the kernel of every slot. Collective over EP when a
        backend has ``serve_home_slots`` (one model on every rank: on all or on none): the ranks
        must launch the same kernel of each layer."""
        if not any(
            hasattr(backend, "serve_home_slots") for backend in backends.values()
        ):
            return
        served = []
        for index, backend in sorted(backends.items()):
            serve = getattr(backend, "serve_home_slots", None)
            if serve is None:
                continue
            try:
                serve()
            except Exception as error:  # noqa: BLE001 - this layer keeps the kernel of every slot
                logger.warning(
                    f"adaptive EPLB layer {index} keeps the kernel of every slot: {error}"
                )
                continue
            served.append(index)
        if len({tuple(theirs) for theirs in transport.allgather(served)}) > 1:
            raise RuntimeError(
                "adaptive EPLB is off, and the EP ranks could not serve the home slots of the same "
                f"MoE layers (this rank serves layers {served})"
            )
        self._detach(
            model, [layer for layer in self.layers if layer.layer_idx in served]
        )
        if served:
            logger.info(
                f"adaptive EPLB is off: {len(served)} MoE layers serve their home slots"
            )

    def _identity(
        self, backend: object, hosts: int, tokens: list[int]
    ) -> tuple[dict, list[int]]:
        """The calibration identity of this run and its decode buckets that one launch takes."""
        identity = calibration_identity(
            backend, self.ep_size, hosts, tokens, self.num_slots
        )
        return identity, [t for t in tokens if str(t) in identity["tactics"]]

    @property
    def calibrates_before_capture(self) -> bool:
        """Whether :meth:`before_capture` has a time model to calibrate between the warmup's passes."""
        return self._pending is not None

    def before_capture(self) -> None:
        """Under ``time_model`` ``auto``, take rank 0's cached calibration of this run, else calibrate
        the decode time model (:func:`~.calibrate.calibrate`) and cache it, and start the runtime on
        it; or log why adaptive EPLB stays off. Once, between the CUDA graph warmup's first pass,
        which launched every decode bucket (autotuned or not, their tactics are known now), and its
        capture. Collective over EP; nothing to do otherwise."""
        pending, self._pending = self._pending, None
        if pending is None:
            return
        backend, hosts, expert_bytes, tokens, copy_ms = pending
        identity, path, cached, model, why = {}, None, None, None, None
        try:
            identity, tokens = self._identity(backend, hosts, tokens)
            path = calibrate.cache_path(self.config, identity)
            cached = calibrate.read_cache(path) if self.ep_rank == 0 else None
        except Exception as error:  # noqa: BLE001 - voted below
            why = f"{type(error).__name__}: {error}"
        finally:  # the identity has read the launches' tactics
            note_decode_launches(backend, False)
        votes = self.transport.allgather((why, calibrate.digest(identity), cached))
        why = next(
            (f"{gap} (EP rank {rank})" for rank, (gap, *_) in enumerate(votes) if gap),
            None,
        )
        if why is None and len({digest for _, digest, _ in votes}) > 1:
            why = "the EP ranks resolve different decode kernels"
        if why is None and votes[0][2] is not None:
            try:
                model, stale = load_time_model(
                    backend, str(path), expert_bytes, identity, tokens, votes[0][2]
                )
            except Exception as error:  # noqa: BLE001 - valid cache, local backend failure
                why = f"{type(error).__name__}: {error} (EP rank {self.ep_rank})"
            else:
                logger.info(
                    f"adaptive EPLB time model cached at {path}: {stale or 'valid'}"
                )
            outcomes = self.transport.allgather((why, model is not None))
            why = next((gap for gap, _ in outcomes if gap), None)
            if not all(valid for _, valid in outcomes):
                model = None
        if why is None and model is None:
            model, why = self._calibrate(backend, identity, expert_bytes, tokens, path)
            # The calibration's transient tensors (the snapshots' scratch, the timer's inputs and
            # routes) go back to the device: the capture's private pool cannot reuse cached blocks.
            torch.cuda.empty_cache()
        if why is not None:
            self.off_reason = f"no decode time model: {why}"
            logger.warning(f"adaptive EPLB is off: {self.off_reason}")
            return
        self.off_reason = None
        self.start_runtime(model, self.mapping.gpus_per_node, copy_ms)

    def _calibrate(self, backend, identity, expert_bytes, tokens, path) -> tuple:
        """``(time model, None)`` calibrated and cached, or ``(None, why)``. Collective over EP."""
        model, why, times = None, None, {}
        # Set in the try below. A rank where that raises votes the error and every rank returns,
        # so none is read.
        text = None
        state: list[torch.Tensor] = []
        before: list[torch.Tensor] = []
        try:
            planes = [
                backend.get_parameter(name) for name, _ in backend.slot_weight_planes()
            ]
            state = [
                self._route_tables,
                *(self._statistics or {}).values(),
                self._recording_flag,
            ]
            state = [t for t in state + planes if t is not None]
            before = calibrate.snapshot(state)
        except Exception as error:  # noqa: BLE001 - vote before entering calibration
            why = f"{type(error).__name__}: {error} (EP rank {self.ep_rank})"
        why = next((gap for gap in self.transport.allgather(why) if gap), None)
        if why:
            return None, why
        try:
            text, why, times = calibrate.calibrate(
                backend,
                tokens,
                identity=identity,
                expert_bytes=expert_bytes,
                num_experts=self.layers[0].expert_count,
                num_slots=self.num_slots,
                rank=self.ep_rank,
                gather=self.transport.allgather,
                settings=calibrate.SETTINGS,
            )
            for b in json.loads(text)["buckets"] if text and self.ep_rank == 0 else ():
                keys = (
                    "scale",
                    "se",
                    "holdout_z",
                    "rmse_us",
                    "median_us",
                    "designs",
                    "held",
                )
                line = ", ".join(f"{k} {b[k]}" for k in keys + ("per_active_slot_us",))
                (logger.info if b["held"] else logger.warning)(
                    f"adaptive EPLB bucket {b['tokens']}: {line}"
                )
            if why is None:
                model, why = load_time_model(
                    backend, str(path), expert_bytes, identity, tokens, text
                )
        except Exception as error:  # noqa: BLE001 - voted below
            why = f"{type(error).__name__}: {error} (EP rank {self.ep_rank})"
        try:
            changed = not calibrate.unchanged(before, calibrate.snapshot(state))
        except Exception as error:  # noqa: BLE001 - retain the group invariant check
            changed, why = (
                True,
                f"state verification failed on EP rank {self.ep_rank}: {error}",
            )
        votes = self.transport.allgather((changed, why))
        if any(c for c, _ in votes):  # every rank raises, none waits in a collective
            changed = [rank for rank, (c, _) in enumerate(votes) if c]
            reason = next((gap for c, gap in votes if c and gap), None)
            raise RuntimeError(
                reason
                or f"the calibration changed the weights or balancer state: {changed}"
            )
        why = next((gap for _, gap in votes if gap), None)
        keep = calibrate.CACHE_MAX_ENTRIES
        if self.ep_rank == 0:
            failed, evicted = calibrate.publish_cache(
                path, None if why is not None else text, times, keep
            )
            if why is None and failed:
                logger.warning(
                    f"adaptive EPLB keeps its calibration in memory only: {failed}"
                )
            for kept in evicted:
                logger.warning(
                    f"adaptive EPLB could not evict the old calibration {kept}"
                )
        if why is not None:
            return None, f"the calibration failed: {why}"
        return model, None

    def platform_gap(self, backend: AdaptiveEplbBackend) -> str | None:
        """Why the installs cannot run on this rank, or ``None``: they copy experts from every EP
        rank (:func:`~.transport.peer_copy_gap`). Whether a time model prices ``backend`` on this
        GPU is :func:`load_time_model`'s check."""
        return peer_copy_gap(self.mapping)

    @staticmethod
    def _resolve_non_loopback(candidate: str) -> str | None:
        if not candidate:
            return None
        with contextlib.suppress(ValueError):
            parsed = ipaddress.ip_address(candidate)
            return None if parsed.is_loopback else str(parsed)
        with contextlib.suppress(OSError, ValueError):
            resolved = socket.gethostbyname(candidate)
            if resolved and not ipaddress.ip_address(resolved).is_loopback:
                return resolved
        return None

    @classmethod
    def _store_listen_address(cls, global_rank: int, host: str) -> str:
        comm = getattr(tensorrt_llm._utils, "_torch_comm", None)
        info = getattr(comm, "cluster_info", None)
        if (
            isinstance(info, Sequence)
            and 0 <= global_rank < len(info)
            and info[global_rank]
        ):
            node_addr = cls._resolve_non_loopback(str(info[global_rank][0]))
            if node_addr is not None:
                return node_addr
        addr = ""
        with contextlib.suppress(OSError):
            addr = socket.gethostbyname(host)
        if not addr or ipaddress.ip_address(addr).is_loopback:
            if global_rank == 0:
                master_addr = cls._resolve_non_loopback(
                    os.environ.get("MASTER_ADDR", "")
                )
                if master_addr is not None:
                    return master_addr
        return addr or "127.0.0.1"

    def start_runtime(
        self, model: TimeModel, ranks_per_node: int, copy_ms: float | None = None
    ) -> None:
        """Start the windows, the decision process and the installs, the decisions taking
        ``copy_ms`` per replica copied among the copies they time. Collective over EP."""
        if not dist.is_initialized():
            raise RuntimeError(
                "adaptive EPLB needs torch.distributed: its statistics gathers run on a gloo group "
                "of the EP ranks, and a MoE backend that supports it initializes the default group"
            )
        geometry = ExpertGeometry(
            self.layers[0].expert_count, self.num_slots, self.ep_size
        )
        homes = np.array([layer.home_layout() for layer in self.layers], dtype=np.int64)
        rows = self.config.rows_per_expert
        device = torch.device("cuda", torch.cuda.current_device())
        unhinted = not getattr(self.mapping, "enable_attention_dp", True)
        decision, runtime, group, failure = None, None, None, None
        try:
            try:
                decision = DecisionProcess(
                    DecisionConfig(
                        geometry,
                        model,
                        homes,
                        self.ep_rank,
                        ranks_per_node,
                        rows,
                        copy_ms=copy_ms,
                        # The steps after an apply roll it back when slower by as many standard
                        # errors as a calibration's held-out designs may differ by.
                        step_z=calibrate.SETTINGS.holdout_z,
                        unhinted_launches=unhinted,
                    )
                )
                # Built before the vote, so its buffers, events and worker are voted on too; its
                # gather comes with the group the vote names.
                runtime = AdaptiveRuntime(
                    self.layers,
                    self.transport,
                    self.copy_stream,
                    decision,
                    None,
                    device,
                    self.route_tables(device),
                    self.statistics(device),
                    on_window=self._set_window_open,
                    log_decisions=self.ep_rank == 0,
                )
            except Exception as error:  # noqa: BLE001 - voted below, so no peer waits in gloo
                failure = f"{type(error).__name__}: {error} (EP rank {self.ep_rank})"
            # The runtime's worker thread gathers on a group of its own: a group the main thread
            # also uses would interleave their collectives differently on different ranks.
            global_rank = dist.get_rank()
            host, addr, port, loopback, store = socket.gethostname(), "", 0, False, None
            store_timeout = min(STATS_STORE_TIMEOUT, STATS_GROUP_TIMEOUT)
            if failure is None and self.ep_rank == 0:
                try:
                    addr = self._store_listen_address(global_rank, host)
                    loopback = ipaddress.ip_address(addr).is_loopback
                    store = dist.TCPStore(
                        addr,
                        0,
                        self.ep_size,
                        is_master=True,
                        timeout=store_timeout,
                        wait_for_workers=False,
                    )
                    port = store.port
                except Exception as error:  # noqa: BLE001 - voted below with runtime start-up
                    failure = (
                        f"{type(error).__name__}: {error} (EP rank {self.ep_rank})"
                    )
            votes = self.transport.allgather(
                (global_rank, addr, port, loopback, host, failure)
            )
            failed = [error for *_, error in votes if error]
            if failed:  # what started here ends here, on every rank; start-up stops
                raise RuntimeError(
                    f"adaptive EPLB could not start its runtime: {'; '.join(failed)}"
                )
            ranks = sorted(rank for rank, *_ in votes)
            _, m_addr, m_port, m_loopback, _, _ = next(
                (v for v in votes if v[2] > 0), votes[0]
            )
            hosts = {v[4] for v in votes}
            if m_loopback and len(hosts) > 1:
                raise RuntimeError(
                    f"adaptive EPLB could not create its statistics group: loopback {m_addr!r} "
                    f"across hosts {sorted(hosts)}"
                )
            failure = None
            if store is None:
                try:
                    store = dist.TCPStore(
                        m_addr,
                        m_port,
                        len(ranks),
                        is_master=False,
                        timeout=store_timeout,
                    )
                except Exception as error:  # noqa: BLE001 - voted before statistics_group
                    failure = (
                        f"{type(error).__name__}: {error} (EP rank {self.ep_rank})"
                    )
            failed = [error for error in self.transport.allgather(failure) if error]
            if failed:
                raise RuntimeError(
                    f"adaptive EPLB could not create its statistics group: {'; '.join(failed)}"
                )
            failure = None
            try:
                group = statistics_group(ranks)
            except Exception as error:  # noqa: BLE001 - voted below, as the construction is
                failure = f"{type(error).__name__}: {error} (EP rank {self.ep_rank})"
            # A separate vote on the group: a rank whose group failed would otherwise leave its
            # peers serving with a runtime whose gathers it never joins.
            failed = [error for error in self.transport.allgather(failure) if error]
            if failed:
                raise RuntimeError(
                    f"adaptive EPLB could not create its statistics group: {'; '.join(failed)}"
                )
            runtime.gather = ep_gather(group, store, len(ranks))
            self.runtime = runtime
        except BaseException:
            if group is not None:
                with contextlib.suppress(Exception):
                    dist.destroy_process_group(group)
            if runtime is not None:
                runtime.close()
            elif decision is not None:
                decision.close()
            raise

    def statistics(self, device: torch.device | str) -> dict[str, torch.Tensor]:
        """Every layer's statistics in contiguous buffers (:func:`~.policy.statistics_buffers`)."""
        if self._statistics is None:
            self._statistics = statistics_buffers(
                len(self.layers), self.layers[0].expert_count, device
            )
        return self._statistics

    def route_tables(self, device: torch.device | str) -> torch.Tensor:
        """The route tables of all layers, one int32 row of ``2 * (experts + slots)`` per layer.

        Every layer starts with the table of its home layout.
        """
        if self._route_tables is None:
            layer = self.layers[0]
            home = build_route_tables(
                layer.home_layout(), None, layer.expert_count, self.num_slots
            )
            self._route_tables = torch.tensor(
                [home.packed()] * len(self.layers), dtype=torch.int32, device=device
            )
        return self._route_tables

    def recording_flag(self, device: torch.device | str) -> torch.Tensor:
        """The ``[1]`` int32 flag the statistics read: set for generation steps outside warmup
        while the runtime's window is open (:meth:`_sync_recording_flag`)."""
        if self._recording_flag is None:
            self._recording_flag = torch.full(
                (1,), self._flag_value, dtype=torch.int32, device=device
            )
        return self._recording_flag

    def observe_scheduled_batch(
        self,
        num_generation_requests: int,
        generation_only: bool,
        is_warmup: bool,
        generation_progress: Callable[[int, int], tuple[int, int, int]],
        generation_rows: tuple[int, int] | None = None,
    ) -> None:
        """Record the statistics of generation steps outside warmup only, and pass the generation
        requests' progress to the runtime when it asks for it.

        On a disaggregated generation server a batch that also runs context requests records the
        rows of its generation tokens only, ``generation_rows`` (``[start, stop)`` of the forward's
        local tokens); without them it records nothing, so a rank that admits a request at every
        call still counts forwards in a window. On an aggregated server a step with context tokens
        records and times nothing, and routes by the installed layouts as every step does: this
        batch decides until :meth:`observe_step_contexts` gives the context requests of every rank.
        """
        if (
            self._pending is not None and not is_warmup
        ):  # serving began, no warmup calibrated it
            note_decode_launches(self._pending[0], False)
            self._pending, self.off_reason = (
                None,
                "no CUDA graph warmup calibrated its time model",
            )
            logger.warning(f"adaptive EPLB is off: {self.off_reason}")
        generations = int(num_generation_requests)
        self._step = (
            generations,
            bool(generation_only),
            bool(is_warmup),
            generation_rows,
        )
        self._classify_step(not generation_only)
        if self.runtime is not None and self.runtime.wants_request_progress:
            self.runtime.add_request_progress(
                num_generation_requests, generation_progress
            )

    def observe_step_contexts(
        self,
        contexts: Sequence[int] | None,
        promoted: int = 0,
        tokens: Sequence[int] | None = None,
    ) -> None:
        """Every rank's context requests in the forward about to run, which the decoder runner
        exchanges with the token counts of an attention-DP forward (under attention TP the ranks
        run one batch, so this rank's count is every rank's), or None without them; ``promoted``
        of this rank's run as rows of a captured decode graph (final one-token contexts), and they
        count among ``contexts`` too.

        On an aggregated server a context request on any rank leaves the step uncounted on every
        rank alike, and so does one in this rank's batch whatever ``contexts`` says. A generation
        server ignores ``contexts``; a decode graph counts every row it replays, so there a batch
        with promoted contexts records nothing on this rank rather than count them.

        ``tokens`` are every rank's tokens in the forward's MoE launch (the decoder's
        ``all_rank_num_tokens``, padded as the launch takes them): a forward that counts gives the
        runtime its busiest rank's tokens times top-k, the rows that size its launch bucket; under
        attention TP (no token exchange), an un-hinted MegaMoE decode launch runs the backend's
        largest launch bucket, so that full bucket is recorded instead."""
        generations, generation_only, is_warmup, rows = self._step
        if self.generation_steps_only:
            if contexts is not None:
                self._classify_step(
                    not generation_only or any(int(count) > 0 for count in contexts)
                )
        elif promoted and self.counted_rows is not None:
            self._step = (generations, generation_only, is_warmup, None)
            self._classify_step(True)
        observe = getattr(self.runtime, "observe_launch", None)
        if self.recording and observe is not None and self.top_k is not None:
            launch = None
            if tokens:
                launch = max(int(count) for count in tokens)
            elif (
                not getattr(self.mapping, "enable_attention_dp", False)
                and self.counted_rows is None
            ):
                launch = self._full_launch_tokens()
            if launch:
                observe(launch * self.top_k)
        elif not self.recording and self._skipped:
            observe_skip = getattr(self.runtime, "observe_skip", None)
            if observe_skip is not None:
                observe_skip()

    def _full_launch_tokens(self) -> int | None:
        """The largest launch bucket of the backend's ladder, which an un-hinted MegaMoE launch
        runs under attention TP, or ``None`` when the backend names no ladder."""
        cached = getattr(self, "_cached_full_launch_tokens", False)
        if cached is not False:
            return cached
        full = None
        layer = self.layers[0] if self.layers else None
        for hook in (
            getattr(layer, "_route_staging", None),
            getattr(layer, "_route_live_row_word", None),
        ):
            backend = getattr(hook, "__self__", None)
            if backend is not None:
                ladder = getattr(backend, "_maxt_buckets", None)
                if not ladder and hasattr(backend, "decode_calibration_identity"):
                    ladder = backend.decode_calibration_identity([]).get(
                        "launch_ladder"
                    )
                if ladder:
                    full = max(int(rung) for rung in ladder)
                break
        self._cached_full_launch_tokens = full
        return full

    def _classify_step(self, context: bool) -> None:
        """Set the recording, counted rows and step timing of the observed batch, whose step runs
        context tokens when ``context``. The routes do not depend on them: every step routes by the
        installed layouts, whose replicas are exact copies."""
        generations, generation_only, is_warmup, rows = self._step
        # On an aggregated server a step with context tokens on any rank counts and times nothing.
        skip = self.generation_steps_only and context
        # A generation server counts the generation rows of a batch with context requests; on an
        # aggregated server a step that counts runs generation rows only.
        mixed = not generation_only and not self.generation_steps_only
        counted = rows is not None and rows[1] > rows[0]
        recording = (
            generations > 0 and not is_warmup and not skip and (counted or not mixed)
        )
        off = (
            self.off_reason is not None
            or getattr(self.runtime, "failure", None) is not None
        )
        if off:
            recording = (
                False  # nothing reads the statistics of adaptive EPLB that is off
            )
        self.recording = recording
        self._skipped = bool((is_warmup or skip) and not off)
        self.counted_rows = (
            (int(rows[0]), int(rows[1])) if recording and mixed else None
        )
        self._sync_recording_flag()
        observe = getattr(self.runtime, "observe_step", None)
        if (
            observe is not None
        ):  # the steps that time the layouts: steady generation steps
            observe(generations if recording and not mixed else None)

    def _set_window_open(self, open_: bool) -> None:
        self.window_open = bool(open_)
        self._sync_recording_flag()

    def _sync_recording_flag(self) -> None:
        """Set the device flag the statistics ops and the router read to whether the forwards now
        running count: generation steps outside warmup, while the runtime's window is open. A
        stream-ordered write at a fixed address, so captured graphs read it at every replay."""
        value = int(self.recording and self.window_open)
        if value != self._flag_value:
            self._flag_value = value
            if self._recording_flag is not None:
                self._recording_flag.fill_(value)

    @property
    def counts_generation_rows(self) -> bool:
        """Whether a batch with context requests counts the rows of its generation tokens, so
        that :meth:`observe_scheduled_batch` needs its ``generation_rows``: on a generation server
        only (an aggregated server counts no such batch), while it can record (not off)."""
        return not self.generation_steps_only and self.off_reason is None

    def iteration_stats(self) -> dict[str, int | float] | None:
        """The runtime's counters (:meth:`~.runtime.AdaptiveRuntime.counters`) once it runs."""
        return None if self.runtime is None else self.runtime.counters()

    def start_iter(self) -> None:
        if self.in_iter:
            raise RuntimeError("already in a MoE load-balancer iteration")
        self.in_iter = True
        self._iter_id += 1
        self._iter_split = False
        if self.runtime is not None and self.enable_update_weights:
            if not torch.cuda.is_current_stream_capturing():
                self.runtime.boundary()

    def end_iter(self) -> None:
        if not self.in_iter:
            raise RuntimeError("not in a MoE load-balancer iteration")
        self.in_iter = False
        if (
            self._iter_split
            and self.runtime is not None
            and self.enable_update_weights
            and not torch.cuda.is_current_stream_capturing()
        ):
            self._iter_split = False
            note_split = getattr(self.runtime, "note_split_forward", None)
            if note_split is not None:
                note_split()

    def shutdown(self, local_safe: bool = True) -> bool:
        """Stop the runtime once every EP rank is safe, else return ``False``. Collective over EP."""
        if self.is_shutdown:
            return True
        leave = getattr(self.runtime, "leave", None)
        if leave is not None and leave.is_set():  # a runtime close left incomplete
            return (
                self.runtime.close() and self._shut_down()
            )  # retried without the peers' vote
        local_safe = bool(local_safe and not self.in_iter)
        if self.transport is not None:
            local_safe = all(self.transport.allgather(local_safe))
        if not local_safe:
            return False
        if self.runtime is not None and self.runtime.close() is False:
            return False  # keeps the runtime, the transport and the copy stream for a retry
        return self._shut_down()

    def _shut_down(self) -> bool:
        if self.transport is not None:
            self.copy_stream.synchronize()
        self.is_shutdown = True
        return True
