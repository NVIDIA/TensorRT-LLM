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
"""CUDA-graph runner of the Cosmos3 multiview transformer."""

import dataclasses
import functools
from collections import OrderedDict
from typing import Any, Callable, Dict, FrozenSet, Hashable, Optional, Tuple

import torch

from tensorrt_llm._torch.visual_gen.cuda_graph_runner import (
    CUDAGraphRunner,
    CUDAGraphRunnerConfig,
    KeyType,
    SharedGraphPool,
)

from .transformer_cosmos3 import Cosmos3VFMTransformer, TransformerOutput


def _output_fields(fn: Callable[..., TransformerOutput]) -> Callable[..., Tuple[Any, ...]]:
    """``fn`` returning its ``TransformerOutput`` as a ``(video, image, audio, action)`` tuple."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Tuple[Any, ...]:
        output = fn(*args, **kwargs)
        return (output.video, output.image, output.audio, output.action)

    return wrapper


class Cosmos3MultiviewCUDAGraphRunner(CUDAGraphRunner):
    """``CUDAGraphRunner`` of a multiview ``Cosmos3VFMTransformer.forward``.

    * The forward returns a ``TransformerOutput``. A graph is captured on its fields as a
      tuple and every call returns a ``TransformerOutput`` over the graph's output tensors.
    * Every call of the wrapped forward (capture, replay or eager fallback) starts from a
      reset transformer text cache, so it never reads the caption K/V, rotary tables or
      attention plan that an earlier call (a capture, for instance) left behind.
    * Multiview graphs are keyed by the tensor shapes (camera count, resolution, frame
      count), the camera ids, each camera's caption length, the conditioning frames (set by
      the mode), whether a control is given and whether it shares the target's temporal
      positions, the fps, the checkpoint's multiview attention policy and, when configured,
      the step precision, attention quantization and sparse-attention phase. Each new key
      costs two eager forwards plus a capture on its first step, and a replay saves about
      0.3-1.2% of a step, so graphs pay off only for workloads that repeat the same key. At
      most ``MAX_GRAPHS`` graphs are kept: a successful capture of another evicts the least
      recently used one; a failed capture evicts none. The transformer's CUDA-graph
      constants (rotary tables, attention plans) are released with the last graph that reads
      them, and all of them by ``clear()``, which also resets the transformer text cache.

    * A causal rollout forward (``rolling`` kwarg) is keyed on the rollout layout and memory
      buffers (``Cosmos3VFMTransformer.register_cuda_graph_extra_key_fns``); its graph reads
      the memory buffers in place and its own copy of the chunk's rotary table, which every
      replay refreshes from the call's ``rolling.freqs_gen``. The capture of a memory-writing
      forward restores the memory rows it writes, which its eager warmup forwards changed.

    As with the base runner, a returned output is valid until the next call of the runner:
    a replay overwrites it, and a capture may evict its graph.
    """

    # At most four graphs per transformer runner, least recently used evicted first: the
    # conditional and unconditional graphs of two requests, or with guidance 1 (one branch)
    # the graphs of up to four requests. With Linear quant_config.ignore_steps the pipeline
    # has separate BF16 and quantized runners, so one rank can keep eight graphs.
    MAX_GRAPHS = 4

    def __init__(
        self,
        config: CUDAGraphRunnerConfig,
        shared_pool: Optional[SharedGraphPool] = None,
        *,
        transformer: Cosmos3VFMTransformer,
        max_graphs: Optional[int] = None,
    ) -> None:
        """Create the runner of ``transformer``.

        Args:
            config: the base runner's configuration.
            shared_pool: graph memory pool shared with other runners, or ``None``.
            transformer: the multiview transformer whose ``forward`` this runner wraps; its
                text cache is reset before every call and its CUDA-graph constants are
                released with the graphs that read them.
            max_graphs: graphs kept at most; ``MAX_GRAPHS`` when ``None``.

        Raises:
            NotImplementedError: if ``transformer`` is not a multiview checkpoint.
        """
        if not transformer.recipe.multiview:
            raise NotImplementedError(
                "CUDA graphs are supported for Cosmos3 multiview checkpoints only."
            )
        super().__init__(config, shared_pool)
        if max_graphs is not None:
            if max_graphs < 1:
                raise ValueError(f"max_graphs must be positive, got {max_graphs}.")
            self.MAX_GRAPHS = max_graphs
        self._transformer = transformer
        self._graph_constant_keys: Dict[KeyType, FrozenSet[Hashable]] = {}
        # Graph keys, least recently used first.
        self._recent_keys: OrderedDict[KeyType, None] = OrderedDict()

    def wrap(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        run = super().wrap(fn)

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            # A capture leaves graph-pool caption K/V in the transformer; an eager fallback
            # with another key would otherwise reuse it instead of running the text tower.
            self._transformer.reset_cache()
            return run(*args, **kwargs)

        return wrapper

    def capture(
        self, key: KeyType, fn: Callable, args: Tuple[Any, ...], kwargs: Dict[str, Any]
    ) -> None:
        rolling = kwargs.get("rolling")
        memory_rows = None
        if rolling is not None:
            # The graph's own rotary table, refreshed at every replay.
            freqs_gen = tuple(table.clone() for table in rolling.freqs_gen)
            kwargs = {**kwargs, "rolling": dataclasses.replace(rolling, freqs_gen=freqs_gen)}
            if rolling.kv_destinations is not None:
                # A memory-writing forward may overwrite rows it reads (the rolling slot), so
                # each warmup forward changes the memory the next one reads: restore it after
                # the capture, before the first replay.
                memory_rows = [(k.clone(), v.clone()) for k, v in rolling.kv_destinations]
        try:
            with self._transformer.record_cuda_graph_constants() as used:
                super().capture(key, _output_fields(fn), args, kwargs)
            self._graph_constant_keys[key] = frozenset(used)
            self._recent_keys[key] = None
            # Evict only after a successful capture, so a failed one keeps every graph.
            while len(self.graphs) > self.MAX_GRAPHS:
                self._evict(next(iter(self._recent_keys)))
        finally:
            if memory_rows is not None:
                for (k, v), (k_saved, v_saved) in zip(rolling.kv_destinations, memory_rows):
                    k.copy_(k_saved)
                    v.copy_(v_saved)
            # Also drops what a failed capture built.
            self._release_unused_constants()

    def replay(self, key: KeyType, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        self._recent_keys.move_to_end(key)
        rolling = kwargs.get("rolling")
        if rolling is not None:
            static = self.static_inputs[key][1]["rolling"]
            for table, value in zip(static.freqs_gen, rolling.freqs_gen, strict=True):
                table.copy_(value)
            kwargs = {**kwargs, "rolling": static}
        video, image, audio, action = super().replay(key, args, kwargs)
        return TransformerOutput(video=video, image=image, audio=audio, action=action)

    def clear(self) -> None:
        super().clear()
        self._graph_constant_keys.clear()
        self._recent_keys.clear()
        self._release_unused_constants()
        # The text cache may hold graph-pool caption K/V from a capture.
        self._transformer.reset_cache()

    def _evict(self, key: KeyType) -> None:
        # The graph may still run on the device; its pool memory is reused by the next capture.
        torch.cuda.synchronize()
        self.graphs.pop(key).reset()
        for per_key in (
            self.graph_outputs,
            self._graph_output_refs,
            self.static_inputs,
            self._graph_constant_keys,
            self._recent_keys,
        ):
            per_key.pop(key, None)

    def _release_unused_constants(self) -> None:
        live = frozenset().union(*self._graph_constant_keys.values())
        self._transformer.release_cuda_graph_constants(keep=live)


__all__ = ["Cosmos3MultiviewCUDAGraphRunner"]
