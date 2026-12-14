# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The rehearsal: warmup forwards on dummy weights, whose builds go on while the checkpoint
loads.

Where the checkpoint can load later (``ModelLoader.load``), the model engine is built on dummy
weights (``ModelEngine(defer_checkpoint=True)``). Inside :class:`Rehearsal`, which holds the
rank's BuildPool pass open (``BuildPool.pass_scope``) and lets its builds wait for GPU memory
until the load has ended (``BuildPool.overlap_scope``), :meth:`Rehearsal.rehearse` runs the
autotuner warmup's forwards on throwaway KV cache managers in KernelBuilder's rehearsal mode and
the autotuner's build state: the ops queue their builds on the pool's worker processes and
threads, and go on. The checkpoint loads, and :meth:`Rehearsal.join` waits for the builds, stops
the workers and threads, and frees the memory they held, all before the KV cache estimation
measures free memory.
"""

from __future__ import annotations

import contextlib
import copy
import gc
import sys
import threading
import time
from typing import TYPE_CHECKING, Iterator

import torch

from tensorrt_llm.logger import logger

from ..autotuner import AutoTuner
from ..build_pool import BuildPool
from ..kernel_builder import KernelBuilder
from ..speculative import get_spec_resource_manager
from .resource_manager import ResourceManager, ResourceManagerType

if TYPE_CHECKING:
    from ._util import KvCacheCreator
    from .model_engine import ModelEngine

# While Rehearsal.join waits for the builds, it logs those that have not ended this often.
_PENDING_LOG_INTERVAL_S = 60.0


@contextlib.contextmanager
def _logging_pending_builds(t0: float) -> Iterator[None]:
    """While open, log every ``_PENDING_LOG_INTERVAL_S`` seconds how long the rehearsal's builds
    have been waited for since ``t0`` and which have not ended (``BuildPool.progress``)."""
    done = threading.Event()

    def log_pending() -> None:
        while not done.wait(_PENDING_LOG_INTERVAL_S):
            logger.info(
                f"[KernelBuilder] waited {time.perf_counter() - t0:.0f}s so far for the "
                f"rehearsal's builds: {BuildPool.get().progress()}"
            )

    thread = threading.Thread(target=log_pending, name="tllm-rehearsal-pending", daemon=True)
    try:
        thread.start()
        started = True
    except RuntimeError as e:
        # The process is out of threads: the wait goes on without the log.
        logger.debug(f"[KernelBuilder] no thread logs the rehearsal's pending builds: {e}")
        started = False
    try:
        yield
    finally:
        done.set()
        if started:
            thread.join()


class Rehearsal:
    """The rehearsal of a model engine built on dummy weights (see the module). Every rank runs
    it: its forwards are collective. Leaving it, on an error too, stops the workers and threads,
    and the builds still queued are left to the warmup."""

    def __init__(self):
        self._scope = contextlib.ExitStack()
        self._overlap = contextlib.ExitStack()

    def __enter__(self) -> "Rehearsal":
        pool = BuildPool.get()
        self._scope.enter_context(pool.pass_scope())
        self._overlap.enter_context(pool.overlap_scope())
        return self

    def __exit__(self, exc_type, *_) -> None:
        self._overlap.close()
        self._scope.close()
        if exc_type is not None:
            # The pass's end refused the builds still queued: forget them.
            KernelBuilder.get().join(wait=False)
            AutoTuner.get().join_builds(wait=False)

    def rehearse(self, model_engine: ModelEngine, kv_cache_creator: KvCacheCreator) -> None:
        """Run the rehearsal's forwards on KV cache managers of its own, sized for them
        (``KvCacheCreator.prepare_rehearsal``), whether or not the capacity estimation runs.

        The managers are shut down and their memory freed before it returns, so that the
        checkpoint loads with the memory it would have had. ``kv_cache_creator`` is left as it
        was.

        First it queues the FlashInfer JIT modules the model lists
        (``flashinfer_modules_to_prebuild``), which need no forward.
        """
        modules = getattr(model_engine.model, "flashinfer_modules_to_prebuild", ())
        if modules:
            from ..flashinfer_utils import queue_flashinfer_module_builds

            with KernelBuilder.get().rehearsal():
                queue_flashinfer_module_builds(modules)
        # The sizing changes the creator's KV cache config and rebinds the other fields it
        # changes: a copy with a config of its own leaves the original as it was. That config has
        # no remote cache, so the copy starts no donation: the rank's donation is the original's.
        creator = copy.copy(kv_cache_creator)
        creator._kv_cache_config = kv_cache_creator._kv_cache_config.model_copy(
            deep=True, update={"remote_cache_config": None}
        )
        creator.prepare_rehearsal()
        resources: dict = {}
        spec_resource_manager = None
        try:
            creator.build_managers(resources, estimating_kv_cache=True)
            spec_resource_manager = get_spec_resource_manager(model_engine)
            if spec_resource_manager is not None:
                resources[ResourceManagerType.SPEC_RESOURCE_MANAGER] = spec_resource_manager
            with KernelBuilder.get().rehearsal():
                model_engine.rehearse(ResourceManager(resources))
        finally:
            try:
                if ResourceManagerType.KV_CACHE_MANAGER in resources:
                    creator.teardown_managers(resources)
            finally:
                if spec_resource_manager is not None:
                    spec_resource_manager.shutdown()
                resources.clear()
                gc.collect()
                torch.cuda.empty_cache()

    def join(self) -> None:
        """Wait for the rehearsal's builds, stop the workers and threads, and free the GPU memory
        they held, with its peak forgotten. While it waits, it logs the builds that have not ended
        every minute. If waiting raises, the rehearsal ends as on an error (``__exit__``)."""
        t0 = time.perf_counter()
        try:
            with _logging_pending_builds(t0):
                # The checkpoint load has ended: end overlapped patience so builds that still do
                # not fit are refused rather than waiting for memory that will not appear.
                self._overlap.close()
                KernelBuilder.get().join()
                AutoTuner.get().join_builds()
                BuildPool.get().join_threads()
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise
        self._scope.close()
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        waited = time.perf_counter() - t0
        if waited >= 0.1:
            logger.info(f"[KernelBuilder] waited {waited:.1f}s for the rehearsal's builds")
