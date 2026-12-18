# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""DwdpManager facade for VA-based DWDP.

This module owns three concerns and delegates the rest:
  * Lifecycle / global singleton (``__enter__`` / ``__exit__`` +
    ``set_global_dwdp_manager`` / ``get_global_dwdp_manager``)
  * DWDP group communicator creation (``_create_dwdp_comm``): an MPI
    sub-communicator of MPI_COMM_WORLD, or, when a launcher gives each
    single-GPU worker its rank in ``TRTLLM_DWDP_RANK`` (srt-slurm's DWDP
    launch: every worker its own MPI world), a TCPStore-backed ``StoreComm``
  * Layer index registration (SSOT: ``add_layer`` → ``_registered_layers``)
    plus runtime entry points that forward to ``DWDPWeightManager``
    (``prefetch_first_layers``, ``wait_and_bind``,
    ``record_compute_and_prefetch_next``)

The heavy lifting — MNNVL handle allocation, composite VA layout,
double-buffer scheduling — lives in ``tensorrt_llm._torch.modules.dwdp``
and is wired up by ``setup_dwdp()`` during ``setup(model)``.
"""

from __future__ import annotations

import os
import pickle  # nosec B403
import sys
import time
import weakref
from datetime import timedelta
from typing import Any, List, Optional

import torch
import torch.nn as nn
from mpi4py.MPI import COMM_WORLD

from tensorrt_llm._torch.distributed import MPIDist
from tensorrt_llm._torch.modules.dwdp import DWDPWeightManager, setup_dwdp, teardown_dwdp
from tensorrt_llm._utils import global_mpi_rank
from tensorrt_llm.llmapi.llm_args import DwdpConfig
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

_global_dwdp_manager: Optional["DwdpManager"] = None

# A launcher that starts every DWDP worker as its own single-GPU server (its own MPI world), as srt-slurm does, gives
# each its rank among all DWDP workers and the address of rank 0's TCPStore; the ranks then form their groups (rank //
# dwdp_size) over that store instead of MPI_COMM_WORLD. Unset: the ranks are MPI_COMM_WORLD's, as before.
DWDP_RANK_ENV = "TRTLLM_DWDP_RANK"
DWDP_MASTER_ADDR_ENV = "TRTLLM_DWDP_MASTER_ADDR"
DWDP_MASTER_PORT_ENV = "TRTLLM_DWDP_MASTER_PORT"
DWDP_RENDEZVOUS_TIMEOUT_ENV = "TRTLLM_DWDP_RENDEZVOUS_TIMEOUT_S"
DWDP_MASTER_PORT_DEFAULT = 29600
DWDP_RENDEZVOUS_TIMEOUT_S_DEFAULT = 3600.0
# After the first exchange (which absorbs the ranks' load skew), a peer that does not answer within this fails setup
# instead of holding the group's GPUs for the whole rendezvous timeout.
DWDP_SETUP_TIMEOUT_S = 300.0
# In TLLM_AUTOTUNER_CACHE_PATH: this worker's DWDP rank within its group (one cache file per GPU of the group).
AUTOTUNER_PATH_DWDP_RANK = "{dwdp_rank}"


def dwdp_env_rank() -> Optional[int]:
    """The rank a launcher gave this worker in TRTLLM_DWDP_RANK; None when unset. Only a worker that is its own MPI
    world may have one: in a larger world every rank would take the same DWDP rank."""
    raw = os.environ.get(DWDP_RANK_ENV, "").strip()
    if not raw:
        return None
    if not raw.isdigit():
        raise ValueError(f"{DWDP_RANK_ENV}={raw!r}: a DWDP rank is an integer >= 0")
    if COMM_WORLD.Get_size() != 1:
        raise RuntimeError(
            f"{DWDP_RANK_ENV}={raw} in an MPI world of {COMM_WORLD.Get_size()} ranks: it is for a launcher that "
            f"starts every DWDP worker as its own single-rank server; unset it to use MPI_COMM_WORLD's ranks"
        )
    return int(raw)


def dwdp_global_rank() -> int:
    """This worker's rank among all DWDP workers: TRTLLM_DWDP_RANK when set, else its MPI_COMM_WORLD rank."""
    rank = dwdp_env_rank()
    return global_mpi_rank() if rank is None else rank


class StoreComm:
    """What DWDP setup uses of an mpi4py communicator (Get_size, Get_rank, allgather, Barrier, Free) over a TCPStore
    the group's ranks share. Objects travel pickled, as with mpi4py's lowercase calls; every rank makes the same calls
    in the same order: the call index is part of the key, and each value carries its call (operation and call site),
    so ranks whose sequences differ fail at the first different call instead of pairing unrelated payloads.
    Setup-time only: nothing calls it per step. The first exchange waits as long as the store's timeout, later ones
    ``setup_timeout_s``; a rank whose key is in the store already (restarted while the store lives) fails instead of
    reading its earlier run's exchange."""

    def __init__(
        self, store: Any, prefix: str, rank: int, size: int, setup_timeout_s: Optional[float] = None
    ) -> None:
        self._store = store
        self._prefix = prefix
        self._rank = rank
        self._size = size
        self._setup_timeout_s = setup_timeout_s
        self._calls = 0

    def Get_size(self) -> int:
        return self._size

    def Get_rank(self) -> int:
        return self._rank

    def allgather(self, obj: Any) -> List[Any]:
        return self._exchange("allgather", obj)

    def Barrier(self) -> None:
        self._exchange("Barrier", None)

    def _exchange(self, op: str, obj: Any) -> List[Any]:
        site = sys._getframe(2)  # the caller of allgather / Barrier
        call = f"{op} in {site.f_code.co_name} ({os.path.basename(site.f_code.co_filename)}:{site.f_lineno})"
        index = self._calls
        key = f"{self._prefix}/{index}"
        mine = f"{key}/{self._rank}"
        if self._store.check([mine]):
            raise RuntimeError(
                f"DWDP group {self._prefix}: rank {self._rank} joined twice (restarted while DWDP rank 0's store "
                f"lives, or two workers with one {DWDP_RANK_ENV}); restart every DWDP worker"
            )
        self._calls += 1
        self._store.set(mine, pickle.dumps((call, obj), pickle.HIGHEST_PROTOCOL))
        out = []
        for r in range(self._size):
            peer_call, value = pickle.loads(self._store.get(f"{key}/{r}"))  # nosec B301
            if peer_call != call:
                raise RuntimeError(
                    f"DWDP group {self._prefix}: call {index} is {call} on rank {self._rank} but {peer_call} on "
                    f"rank {r}: the ranks' setup sequences differ"
                )
            out.append(value)
        if self._calls == 1 and self._setup_timeout_s is not None:
            self._store.set_timeout(timedelta(seconds=self._setup_timeout_s))
        return out

    def Free(self) -> None:
        self._store = None


def _rendezvous_timeout_s() -> float:
    raw = os.environ.get(DWDP_RENDEZVOUS_TIMEOUT_ENV, "").strip()
    return float(raw or DWDP_RENDEZVOUS_TIMEOUT_S_DEFAULT)


def _dwdp_store(rank: int) -> Any:
    """The TCPStore at TRTLLM_DWDP_MASTER_ADDR:TRTLLM_DWDP_MASTER_PORT; DWDP rank 0 hosts it."""
    from torch.distributed import TCPStore

    addr = os.environ.get(DWDP_MASTER_ADDR_ENV, "").strip()
    if not addr:
        raise RuntimeError(f"{DWDP_RANK_ENV} is set but {DWDP_MASTER_ADDR_ENV} is not")
    port = int(os.environ.get(DWDP_MASTER_PORT_ENV, "").strip() or DWDP_MASTER_PORT_DEFAULT)
    timeout = _rendezvous_timeout_s()
    logger.info(
        f"[DwdpManager] DWDP rank {rank}: TCPStore rendezvous at {addr}:{port}"
        f"{' (host)' if rank == 0 else ''}, timeout {timeout:g} s, "
        f"{min(timeout, DWDP_SETUP_TIMEOUT_S):g} s after the first exchange"
    )
    return TCPStore(
        host_name=addr,
        port=port,
        is_master=(rank == 0),
        timeout=timedelta(seconds=timeout),
        wait_for_workers=False,
    )


def set_global_dwdp_manager(manager: Optional["DwdpManager"]) -> None:
    global _global_dwdp_manager
    _global_dwdp_manager = manager


def get_global_dwdp_manager() -> Optional["DwdpManager"]:
    return _global_dwdp_manager


class DwdpManager:
    """Lifecycle facade that plumbs the VA-based DWDP pipeline.

    Construction creates the DWDP MPI sub-communicator. ``add_layer`` is the
    Single Source of Truth for MoE layer indices — ``configurable_moe``
    registers each MoE layer during model construction, and ``setup(model)``
    passes that list to ``setup_dwdp()`` so ``collect_moe_params`` never has
    to re-discover layers by walking the model tree.

    After ``setup()`` returns, the runtime methods (``prefetch_first_layers``,
    ``wait_and_bind``, ``record_compute_and_prefetch_next``) forward to the
    ``DWDPWeightManager`` instance produced by ``setup_dwdp``.
    """

    def __init__(
        self,
        config: DwdpConfig,
        dist: object,
        mapping: Mapping,
    ) -> None:
        if get_global_dwdp_manager() is not None:
            raise RuntimeError("DwdpManager already registered globally")
        if not isinstance(dist, MPIDist):
            raise RuntimeError("DWDP requires MPI backend (MPIDist)")
        if not mapping.dwdp_enabled:
            raise RuntimeError(
                f"DwdpManager requires mapping.dwdp_enabled (dwdp_size > 1); "
                f"got dwdp_size={mapping.dwdp_size}"
            )

        # Validate DwdpConfig topology against the actual MPI launch.
        # `num_groups` declares the user's intended topology — that the launch
        # contains `num_groups × dwdp_size` CTX worker ranks, partitioned into
        # `num_groups` independent DWDP groups of `dwdp_size` ranks each.
        # Without this validation `num_groups` is a dead schema field, which
        # is how it was treated up through commit `1fbc0d49`.
        if config.num_groups <= 0:
            raise ValueError(f"DwdpConfig.num_groups must be positive, got {config.num_groups}")
        self._env_rank = dwdp_env_rank()
        self.rank = global_mpi_rank() if self._env_rank is None else self._env_rank
        group_id = self.rank // mapping.dwdp_size
        if group_id >= config.num_groups:
            raise ValueError(
                f"DwdpManager rank {self.rank} computes group_id={group_id} "
                f"(rank // dwdp_size={mapping.dwdp_size}) which is >= "
                f"DwdpConfig.num_groups ({config.num_groups}). The launch "
                f"started more CTX workers than fit in {config.num_groups} × "
                f"{mapping.dwdp_size} = {config.num_groups * mapping.dwdp_size} "
                f"ranks, or num_groups in the YAML is set too small."
            )
        expected_min_world = config.num_groups * mapping.dwdp_size
        # With TRTLLM_DWDP_RANK every worker is its own MPI world; the group_id check above bounds the ranks.
        actual_world = COMM_WORLD.Get_size()
        if self._env_rank is None and actual_world < expected_min_world:
            raise ValueError(
                f"DwdpConfig declares {config.num_groups} groups × dwdp_size "
                f"{mapping.dwdp_size} = {expected_min_world} CTX workers, but "
                f"MPI world size is only {actual_world}. Either the launch's "
                f"--ntasks is too small, or num_groups is set too high."
            )

        self.config = config
        self.dist = dist
        self._mapping = mapping
        self.dwdp_size = mapping.dwdp_size
        self.dwdp_rank = mapping.dwdp_rank
        self.num_experts_per_worker = config.num_experts_per_worker
        self.num_groups = config.num_groups
        self.num_prefetch_experts = config.num_prefetch_experts

        # Per-rank expert range. ``num_prefetch_experts`` is the rank-to-rank
        # stride and ``num_experts_per_worker`` is the (uniform across ranks)
        # storage chunk size. When the user requests redundancy
        # (``num_prefetch_experts < num_experts_per_worker``) consecutive
        # ranks' ranges overlap; when the partition is non-uniform (e.g.
        # dwdp_size = 3 over 256 experts) the tail rank's
        # ``[start, end)`` runs past ``num_experts`` and is later capped at
        # weight-load time. ``_init_dwdp_expert_layout`` reads
        # ``start_expert_id`` to install the correct ``slot_start`` /
        # ``slot_end`` on every fused MoE backend before ``create_weights``.
        self.start_expert_id = self.dwdp_rank * self.num_prefetch_experts
        self.end_expert_id = self.start_expert_id + self.num_experts_per_worker

        self.dwdp_group = self._create_dwdp_comm()

        # SSOT for MoE layer indices; populated by configurable_moe.add_layer()
        self._registered_layers: List[int] = []

        # Set by setup(model); None until then
        self._weight_manager: Optional[DWDPWeightManager] = None
        self._model_ref: Optional[weakref.ReferenceType[nn.Module]] = None
        self._layer_hook = None
        # TRTLLM_DWDP_JIT_FORM_LAYERS=k (default 0 = off): the overlap executor schedules the next batch only once the
        # forward in flight has passed its k-th-to-last MoE layer, so requests arriving during that forward join the
        # next pass instead of the one after it, while the host still prepares the batch before the GPU goes idle.
        # Read in setup(): this constructor runs before the model is built, i.e. before the deployment defaults are set.
        self._jit_layers = 0
        self._jit_layer = None
        self._near_end_event = None

    # ------------------------------------------------------------------
    # DWDP MPI group
    # ------------------------------------------------------------------

    def _create_dwdp_comm(self):
        """Create a communicator scoped to this rank's DWDP group.

        With num_groups=2, dwdp_size=4:
            Group 0: ranks [0, 1, 2, 3]
            Group 1: ranks [4, 5, 6, 7]

        An MPI sub-communicator of MPI_COMM_WORLD; a ``StoreComm`` on rank 0's
        TCPStore when the ranks come from TRTLLM_DWDP_RANK.
        """
        group_id = self.rank // self.dwdp_size
        if self._env_rank is not None:
            return StoreComm(
                _dwdp_store(self.rank),
                f"dwdp/g{group_id}",
                self.rank % self.dwdp_size,
                self.dwdp_size,
                setup_timeout_s=min(_rendezvous_timeout_s(), DWDP_SETUP_TIMEOUT_S),
            )
        group_start = group_id * self.dwdp_size
        ranks = list(range(group_start, group_start + self.dwdp_size))
        return COMM_WORLD.Create_group(COMM_WORLD.group.Incl(ranks))

    # ------------------------------------------------------------------
    # Global singleton lifecycle
    # ------------------------------------------------------------------

    def __enter__(self) -> "DwdpManager":
        if get_global_dwdp_manager() is not None:
            raise RuntimeError("DwdpManager already registered globally")
        set_global_dwdp_manager(self)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        try:
            self.cleanup()
        finally:
            set_global_dwdp_manager(None)
        return False

    def is_enabled(self) -> bool:
        return self.dwdp_size > 1

    def cleanup(self) -> None:
        """Release MPI sub-communicator and reset weight manager. Idempotent."""
        cleanup_error = None
        cleanup_traceback = None
        try:
            model = self._model_ref() if self._model_ref is not None else None
            if model is not None and self._weight_manager is not None:
                teardown_dwdp(model, expected_manager=self._weight_manager)
            elif self._weight_manager is not None:
                self._weight_manager.release()
        except BaseException as exc:
            cleanup_error = exc
            cleanup_traceback = exc.__traceback__
        finally:
            self._weight_manager = None
            self._model_ref = None
            if self.dwdp_group is not None:
                try:
                    self.dwdp_group.Free()
                except BaseException:
                    if cleanup_error is None:
                        raise
                    logger.exception(
                        "Failed to free DWDP MPI communicator after runtime cleanup error"
                    )
                finally:
                    self.dwdp_group = None

        if cleanup_error is not None:
            raise cleanup_error.with_traceback(cleanup_traceback)

    # ------------------------------------------------------------------
    # Layer registration (SSOT) + setup
    # ------------------------------------------------------------------

    def add_layer(self, layer_idx: int) -> None:
        """Register an MoE layer index. Called from configurable_moe.__init__."""
        if layer_idx in self._registered_layers:
            logger.warning(f"[DwdpManager] Layer {layer_idx} already registered; ignoring")
            return
        self._registered_layers.append(layer_idx)

    def setup(self, model: nn.Module) -> Optional[DWDPWeightManager]:
        """Run the VA initialization pipeline on ``model``.

        Delegates to ``setup_dwdp`` (transport + weight buffer + weight
        manager + MoE backend fixup). Stores the returned ``DWDPWeightManager``
        for subsequent runtime calls.

        Called once from ``py_executor_creator`` after weight loading.
        """
        # Here, not in __init__ (before the deployment defaults are set); the autotuner reads the path at warmup.
        cache_path = os.environ.get("TLLM_AUTOTUNER_CACHE_PATH", "")
        if AUTOTUNER_PATH_DWDP_RANK in cache_path:
            os.environ["TLLM_AUTOTUNER_CACHE_PATH"] = cache_path.replace(
                AUTOTUNER_PATH_DWDP_RANK, str(self.dwdp_rank)
            )
        layer_indices = sorted(self._registered_layers)
        device_id = torch.cuda.current_device()
        self._weight_manager = setup_dwdp(
            model=model,
            mapping=self._mapping,
            device_id=device_id,
            comm=self.dwdp_group,
            layer_indices=layer_indices,
            num_experts_per_worker=self.num_experts_per_worker,
            num_prefetch_experts=self.num_prefetch_experts,
            contention_opt=self.config.contention_opt,
            num_prefetch_slots=self.config.num_prefetch_slots,
            num_copy_streams=self.config.num_copy_streams,
            num_dense_slots=self.config.num_dense_slots,
        )
        self._model_ref = weakref.ref(model)
        self._jit_layers = int(os.environ.get("TRTLLM_DWDP_JIT_FORM_LAYERS", "0") or 0)
        logger.info(
            f"[DwdpManager] JIT batch formation: last {self._jit_layers} MoE layer(s) "
            f"(TRTLLM_DWDP_JIT_FORM_LAYERS, 0 = off)"
        )
        return self._weight_manager

    # ------------------------------------------------------------------
    # Runtime entry points (forwarded to DWDPWeightManager)
    # ------------------------------------------------------------------

    def prefetch_first_layers(self) -> None:
        """Prefetch the first MoE layers unless the previous forward pass already did."""
        if self._weight_manager is None:
            raise RuntimeError("DwdpManager.setup() has not been called yet")
        self._weight_manager.start_forward()

    def wait_and_bind(self, backend_module: nn.Module, layer_idx: int) -> None:
        """Wait for prefetch and bind full-tensor views onto backend weights."""
        if self._weight_manager is None:
            raise RuntimeError("DwdpManager.setup() has not been called yet")
        self._weight_manager.wait_and_bind(backend_module, layer_idx)

    def record_compute_and_prefetch_next(self, layer_idx: int) -> None:
        """Release the layer's buffer slot and prefetch the layers it unblocks.

        Called after the layer's kernel has been enqueued, so the slot is not reused before the
        kernel has finished reading it. The last layers prefetch the next pass's first layers.
        """
        if self._weight_manager is None:
            raise RuntimeError("DwdpManager.setup() has not been called yet")
        if self._layer_hook is not None:
            self._layer_hook()
        self._weight_manager.record_compute(layer_idx)
        if self._jit_layers > 0:
            if self._jit_layer is None:
                layers = self._weight_manager._moe_layer_indices
                self._jit_layer = layers[max(0, len(layers) - self._jit_layers)]
            if layer_idx == self._jit_layer:
                event = torch.cuda.Event()
                event.record()
                self._near_end_event = event

    @property
    def jit_form_enabled(self) -> bool:
        return self._jit_layers > 0

    def wait_near_end(self, timeout_s: float = 5.0, poll_s: float = 0.001) -> float:
        """Block until the forward in flight has passed its JIT layer (or `timeout_s`); returns the seconds waited."""
        event = self._near_end_event
        if event is None:
            return 0.0
        self._near_end_event = None
        start = time.monotonic()
        while not event.query():
            if time.monotonic() - start >= timeout_s:
                break
            time.sleep(poll_s)
        return time.monotonic() - start

    def set_layer_hook(self, hook) -> None:
        """Host callback run at each MoE layer boundary before its prefetch is issued (None clears it).

        The executor uses it to finish the previous batch while this forward is still being queued.
        """
        self._layer_hook = hook
