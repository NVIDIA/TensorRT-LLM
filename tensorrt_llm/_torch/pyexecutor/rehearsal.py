# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The rehearsal: the warmup's forwards on dummy weights. The kernel builds that they queue run
on the build pool's workers while the checkpoint loads."""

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
    """The rehearsal of a model engine on dummy weights. All ranks run it (its forwards are
    collective). On an error, the workers stop and the warmup makes the builds still queued."""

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

    def rehearse(self, model_engine: ModelEngine, kv_cache_creator: KvCacheCreator) -> None:
        """Queue the builds of the model's FlashInfer modules. Then run the forwards on KV cache
        managers of their own (``KvCacheCreator.prepare_rehearsal``), and free them at the end."""
        modules = getattr(model_engine.model, "flashinfer_modules_to_prebuild", ())
        if modules:
            from ..flashinfer_utils import queue_flashinfer_module_builds

            with KernelBuilder.get().rehearsal():
                queue_flashinfer_module_builds(modules)
        # A copy with a config of its own keeps the creator as it was. That config has no remote
        # cache, so the copy starts no donation (the original creator does).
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
        """Wait for the rehearsal's builds, and log the pending ones each minute. Then stop the
        workers and free their GPU memory. If the wait raises, end as ``__exit__`` does."""
        t0 = time.perf_counter()
        try:
            with _logging_pending_builds(t0):
                # The checkpoint load has ended. Close the overlap, so that the pool refuses the
                # builds that still do not fit instead of letting them wait for memory.
                self._overlap.close()
                KernelBuilder.get().join()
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
