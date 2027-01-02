# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Compose the steady staging launch with its decode graph on SM103."""

from collections.abc import Callable
from typing import NamedTuple

import torch
from cuda.bindings import driver as cu

from tensorrt_llm._utils import current_cuda_stream
from tensorrt_llm.logger import logger

from ..cute_dsl_utils import _cuda_driver_check
from ..nccl_window_graph import defer_capture_gc
from .error_classification import classify_error

# The executor recognizes the fatal diagnostic, but not CUresult enum names.
_FATAL_STATUSES = frozenset(
    {
        cu.CUresult.CUDA_ERROR_ILLEGAL_ADDRESS,
        cu.CUresult.CUDA_ERROR_LAUNCH_FAILED,
        cu.CUresult.CUDA_ERROR_ASSERT,
        cu.CUresult.CUDA_ERROR_ILLEGAL_INSTRUCTION,
        cu.CUresult.CUDA_ERROR_MISALIGNED_ADDRESS,
        cu.CUresult.CUDA_ERROR_INVALID_PC,
        cu.CUresult.CUDA_ERROR_INVALID_ADDRESS_SPACE,
        cu.CUresult.CUDA_ERROR_HARDWARE_STACK_ERROR,
        cu.CUresult.CUDA_ERROR_LAUNCH_TIMEOUT,
        cu.CUresult.CUDA_ERROR_TENSOR_MEMORY_LEAK,
        cu.CUresult.CUDA_ERROR_CONTAINED,
        cu.CUresult.CUDA_ERROR_EXTERNAL_DEVICE,
        cu.CUresult.CUDA_ERROR_MPS_CLIENT_TERMINATED,
        cu.CUresult.CUDA_ERROR_CONTEXT_IS_DESTROYED,
        cu.CUresult.CUDA_ERROR_NO_DEVICE,
    }
)


class _FatalCudaError(RuntimeError):
    """Do not run eager staging on a failed device."""


def _check(result: tuple, operation: str):
    status = result[0]
    if status in _FATAL_STATUSES:
        raise _FatalCudaError(
            f"{operation} failed with CUDA error {status.name}. CUDA context is unrecoverable"
        )
    return _cuda_driver_check(result, operation)


def _fatal_setup_error(error: BaseException) -> BaseException | None:
    # Capture teardown can mask the first CUDA fault. Preserve the diagnostic
    # that makes the executor stop before it tries to use the device again.
    seen: set[int] = set()
    fatal: BaseException | None = None
    pending: list[BaseException | None] = [error]
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        pending.extend((current.__cause__, current.__context__))

        # PyTorch appends these DSA diagnostics even when no assertion failed.
        # Keep actual assertion reports and other faults in the same message.
        message = str(current).lower()
        for diagnostic in (
            "device-side assertion tracking",
            "device-side assertions disabled",
            "device-side assertions were explicitly omitted",
            "enable device-side assertions",
            "looking for device-side assertion failure information",
        ):
            message = message.replace(diagnostic, "")
        if isinstance(current, _FatalCudaError) or classify_error(message) == "immediate_fatal":
            fatal = current
        else:
            # AcceleratorError exposes the CUDA status even with stripped messages.
            code = getattr(current, "error_code", None)
            if isinstance(code, int) and code in _FATAL_STATUSES:
                fatal = _FatalCudaError(
                    f"CUDA error {code} during steady graph setup. CUDA context is unrecoverable"
                )
                fatal.__cause__ = current
    return fatal


class SteadyStage(NamedTuple):
    """A deferred launch whose caller has already fenced the sampler stores."""

    signature: tuple
    launch: Callable[[], None]
    slab_ready: torch.cuda.Event
    history_binding: tuple[int, int]

    def eager(self) -> None:
        self.launch()
        self.slab_ready.record(current_cuda_stream())


class SteadyGraphs:
    """The runner retires each executable before it releases the corresponding decode graph."""

    _CAPACITY = 24

    def __init__(self) -> None:
        self._parent: cu.CUgraph | None = None
        self.captures: dict[int, torch.cuda.CUDAGraph] = {}
        self._cache: dict[tuple, cu.CUgraphExec] = {}
        self._stream: torch.cuda.Stream | None = None
        self._logged = False
        self._history_binding: tuple[int, int] | None = None

    def _destroy_parent(self) -> None:
        if self._parent is not None:
            _check(cu.cuGraphDestroy(self._parent), "cuGraphDestroy")
            self._parent = None

    def clear(self, graph: torch.cuda.CUDAGraph | None = None) -> None:
        for ident, capture in tuple(self.captures.items()):
            if graph is None or capture is graph:
                del self.captures[ident]
        self._release_executables(graph)
        # A pending parent can belong to another capture. Selective retirement
        # must only depend on the executables it is about to invalidate.
        if graph is None:
            self._destroy_parent()

    def _release_executables(self, graph: torch.cuda.CUDAGraph | None) -> None:
        for key in tuple(self._cache):
            if graph is None or key[0] is graph:
                _check(cu.cuGraphExecDestroy(self._cache[key]), "cuGraphExecDestroy")
                del self._cache[key]

    def _compose(self, graph: torch.cuda.CUDAGraph, stage: SteadyStage) -> cu.CUgraphExec:
        if self._stream is None:
            self._stream = torch.cuda.Stream()
        captured = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.stream(self._stream), defer_capture_gc():
            captured.capture_begin(capture_error_mode="thread_local")
            try:
                stage.launch()
            finally:
                captured.capture_end()
        if not stage.slab_ready.cuda_event:
            stage.slab_ready.record()
        self._parent = parent = _check(cu.cuGraphCreate(0), "cuGraphCreate")
        node = _check(
            cu.cuGraphAddChildGraphNode(parent, None, 0, cu.CUgraph(captured.raw_cuda_graph())),
            "cuGraphAddChildGraphNode",
        )
        _check(
            cu.cuGraphAddEventRecordNode(
                parent, [node], 1, cu.CUevent(stage.slab_ready.cuda_event)
            ),
            "cuGraphAddEventRecordNode",
        )
        _check(
            cu.cuGraphAddChildGraphNode(parent, [node], 1, cu.CUgraph(graph.raw_cuda_graph())),
            "cuGraphAddChildGraphNode",
        )
        flags = cu.CUgraphInstantiate_flags.CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY
        return _check(cu.cuGraphInstantiate(parent, flags), "cuGraphInstantiate")

    def _build(self, key: tuple, graph: torch.cuda.CUDAGraph, stage: SteadyStage) -> cu.CUgraphExec:
        # Only a new build needs the pending parent slot. Cache hits can still run.
        self._destroy_parent()
        try:
            executable = self._compose(graph, stage)
        except (RuntimeError, ValueError, TypeError) as error:
            if _fatal_setup_error(error) is not None:
                raise
            # Disable this capture even if releasing its handles fails.
            try:
                self.clear(graph)
            finally:
                self._destroy_parent()
            raise
        # Retain both handles across a failed destroy for a later cleanup attempt.
        self._cache[key] = executable
        self._destroy_parent()
        return executable

    def replay(self, graph: torch.cuda.CUDAGraph, stage: SteadyStage) -> None:
        try:
            # All graphs share one Engram provider. Growth invalidates every
            # binding, including those for shapes that no longer run.
            if self._history_binding != stage.history_binding:
                self._release_executables(None)
                self._history_binding = stage.history_binding
            key = (graph, stage.slab_ready, stage.signature)
            executable = self._cache.get(key)
            # Do not evict live bindings when a cyclic workload exceeds capacity.
            if executable is None and len(self._cache) < self._CAPACITY:
                executable = self._build(key, graph, stage)
        except (RuntimeError, ValueError, TypeError) as error:
            if (fatal := _fatal_setup_error(error)) is not None:
                raise fatal
            logger.warning("[gb3_ll_eg] Steady graph setup failed, using eager staging (%s)", error)
            executable = None
        if executable is None:
            stage.eager()
            graph.replay()
            return
        stream = current_cuda_stream()
        # Never retry a submitted launch. The model could execute twice.
        _check(cu.cuGraphLaunch(executable, cu.CUstream(stream.cuda_stream)), "cuGraphLaunch")
        if not self._logged:
            self._logged = True
            logger.info("[gb3_ll_eg] In-graph steady stage engaged")
