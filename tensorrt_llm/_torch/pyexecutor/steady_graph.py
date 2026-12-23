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

from collections import OrderedDict
from collections.abc import Callable
from typing import NamedTuple

import torch
from cuda.bindings import driver as cu

from tensorrt_llm.logger import logger

from ..cute_dsl_utils import _cuda_driver_check as _check


class SteadyStage(NamedTuple):
    """A deferred launch whose caller has already fenced the sampler stores."""

    signature: tuple
    launch: Callable[[], None]
    slab_ready: torch.cuda.Event

    def eager(self) -> None:
        self.launch()
        self.slab_ready.record(torch.cuda.current_stream())


class SteadyGraphs:
    """The runner retires each executable before it releases the corresponding decode graph."""

    _CAPACITY = 24

    def __init__(self) -> None:
        self._parent: cu.CUgraph | None = None
        self.captures: dict[int, torch.cuda.CUDAGraph] = {}
        self._cache: OrderedDict[tuple, cu.CUgraphExec] = OrderedDict()
        self._stream: torch.cuda.Stream | None = None
        self._logged = False

    def _destroy_parent(self) -> None:
        if self._parent is not None:
            _check(cu.cuGraphDestroy(self._parent), "cuGraphDestroy")
            self._parent = None

    def clear(self, graph: torch.cuda.CUDAGraph | None = None) -> None:
        for key in tuple(self._cache):
            if graph is None or key[0] is graph:
                _check(cu.cuGraphExecDestroy(self._cache[key]), "cuGraphExecDestroy")
                del self._cache[key]
        self._destroy_parent()
        for ident, capture in tuple(self.captures.items()):
            if graph is None or capture is graph:
                del self.captures[ident]

    def _compose(self, graph: torch.cuda.CUDAGraph, stage: SteadyStage) -> cu.CUgraphExec:
        if self._stream is None:
            self._stream = torch.cuda.Stream()
        captured = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.stream(self._stream):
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
        return _check(cu.cuGraphInstantiate(parent, 0), "cuGraphInstantiate")

    def replay(self, graph: torch.cuda.CUDAGraph, stage: SteadyStage) -> None:
        if self._parent is not None:
            # A previous parent destroy failed. Retry before using its executable.
            self._destroy_parent()
        key = (graph, stage.slab_ready, stage.signature)
        executable = self._cache.get(key)
        if executable is None:
            if len(self._cache) == self._CAPACITY:
                oldest = next(iter(self._cache))
                _check(cu.cuGraphExecDestroy(self._cache[oldest]), "cuGraphExecDestroy")
                del self._cache[oldest]
            try:
                executable = self._compose(graph, stage)
            except (RuntimeError, ValueError, TypeError) as error:
                self.clear(graph)
                logger.warning("[gb3_ll_eg] Steady capture failed, using eager staging (%s)", error)
                stage.eager()
                graph.replay()
                return
            # Own both handles before cleanup. A destroy error must propagate, and
            # clear() must still be able to release the executable and retry the parent.
            self._cache[key] = executable
            self._destroy_parent()
        else:
            self._cache.move_to_end(key)
        stream = torch.cuda.current_stream()
        # Never retry a submitted launch. The model could execute twice.
        _check(cu.cuGraphLaunch(executable, cu.CUstream(stream.cuda_stream)), "cuGraphLaunch")
        if len(self._cache) == 1 and not self._logged:
            self._logged = True
            logger.info("[gb3_ll_eg] In-graph steady stage engaged")
