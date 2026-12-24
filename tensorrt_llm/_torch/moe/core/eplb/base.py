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

"""Model lifecycle and the common operations on layer handles."""

from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import Callable, Dict, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

import torch

from .context import _current_moe_load_balancer, get_moe_load_balancer

GenerationProgress = Callable[[int, int], Tuple[int, int, int]]
"""``(start, stop)`` -> the tokens the generation requests ``[start, stop)`` still
have to produce, how many of them are requests and the tokens they accept per
step, each summed (``BaseMoeLoadBalancer.observe_scheduled_batch``)."""


@runtime_checkable
class MoeLayerLoadBalancer(Protocol):
    """What every MoE module calls on its layer's load-balancer handle.

    The host statistics, weight-migration and stage hooks of standard EPLB are called only while
    ``is_dynamic_routing()``; the statistics hooks ``update_local_statistic`` and
    ``update_statistic_with_local_ids`` only while ``records_statistics()``.
    """

    # The routes come with a per-forward replica plan (per-layer dynamic EPLB).
    produces_replica_plan: bool
    # route() takes token_final_scales and may write the routes into the backend's staging.
    stages_routes: bool

    def get_repeat_count(self) -> int: ...

    def is_static_routing(self) -> bool: ...

    def is_dynamic_routing(self) -> bool: ...

    def records_statistics(self) -> bool: ...

    def need_load_shared_weights(self) -> bool: ...

    def get_load_expert_ids(self) -> List[int]: ...

    def set_initial_weight_assignments(
        self, initial_weight_assignments: Optional[Sequence[int]]
    ) -> None: ...

    def route(
        self, token_selected_experts: torch.Tensor, offset_by_ep_rank: bool = False, **kwargs
    ) -> torch.Tensor: ...


class BaseMoeLoadBalancer(ABC):
    """Model-level lifecycle shared by every MoE load-balancer mode.

    Model construction enters the balancer as a context manager so that MoE
    layers register through ``get_moe_load_balancer``. The engine drives each
    forward through ``MoeLoadBalancerIterContext`` (``set_iter_info``,
    ``start_iter``, and ``end_iter`` or, when the forward raises,
    ``abort_iter``), and workers release resources with a collective
    ``shutdown``. Subclasses initialize ``_previous_balancer``,
    ``enable_statistic``, ``enable_update_weights`` and
    ``next_layer_repeated_count``.
    """

    @abstractmethod
    def is_static_routing(self) -> bool:
        """Whether the placement stays fixed, so no iteration hooks run."""

    def is_dynamic_routing(self) -> bool:
        return not self.is_static_routing()

    @abstractmethod
    def set_repeated_for_next_layer(self, repeated_count: int) -> None:
        """Set how many times the next added layer is invoked per forward."""

    @contextmanager
    def unbalanced_layer(self):
        """Build the next MoE layer as plain EP, outside this balancer.

        For a layer no implementation supporting this balancer's mode can
        serve (``moe_resolution.resolve_moe_impl``). While the context is open
        this balancer is not the current one, so the layer registers nothing:
        no slots, statistics or decisions cover it. The repeat count set for
        the next layer was meant for that layer and is dropped with it. The
        balancer is current again afterwards, also on error.
        """
        if get_moe_load_balancer() is not self:
            raise RuntimeError("only the current load balancer can build a layer outside it")
        del _current_moe_load_balancer.instance
        try:
            yield
        finally:
            _current_moe_load_balancer.instance = self
            self.next_layer_repeated_count = None

    @abstractmethod
    def add_layer(
        self,
        expert_count: int,
        top_k: int,
        slot_count_per_rank: int,
        aux_stream: Optional[torch.cuda.Stream] = None,
    ):
        """Register one MoE layer and return its layer load balancer."""

    @abstractmethod
    def register_weight_slots_after_to_cuda(self) -> None:
        """Register weight slots after the model has been moved to CUDA."""

    @abstractmethod
    def finalize_model(self) -> None:
        """Finish model-level setup after every layer has been added."""

    @abstractmethod
    def set_warm_up_iter_count(self, iter_count: int) -> None:
        """Set the number of warm-up iterations."""

    @abstractmethod
    def start_iter(self) -> None:
        """Start one forward iteration."""

    @abstractmethod
    def end_iter(self) -> None:
        """End the current forward iteration."""

    def abort_iter(self, error: BaseException) -> None:
        """End an iteration whose forward raised ``error``; defaults to ``end_iter``."""
        self.end_iter()

    @abstractmethod
    def shutdown(self, local_safe: bool = True) -> bool:
        """Collectively release resources; return False if any rank is unsafe."""

    def prepare_runtime(self, model: torch.nn.Module, decode_tokens: Sequence[int] = ()) -> None:
        """Finish the setup that needs the loaded model, before the KV cache is sized.

        ``decode_tokens`` are the tokens per GPU per forward of every CUDA graph
        bucket the deployment decodes in. Every rank must call it. Nothing by
        default.
        """

    def observe_scheduled_batch(
        self,
        num_generation_requests: int,
        generation_only: bool,
        is_warmup: bool,
        generation_progress: GenerationProgress,
        generation_rows: Optional[Tuple[int, int]] = None,
    ) -> None:
        """See the batch the executor is about to run. Nothing by default.

        Args:
            num_generation_requests: The generation requests of the batch.
            generation_only: Whether the batch runs no context request.
            is_warmup: Whether the executor is warming up.
            generation_progress: ``generation_progress(start, stop)`` sums, over
                the generation requests ``[start, stop)``, the tokens they
                still have to produce, how many of them are requests and the
                tokens they accept per step.
            generation_rows: ``[start, stop)`` of the forward's local tokens
                that the generation requests' tokens fill (after the context
                tokens).
        """

    def iteration_stats(self) -> Optional[Dict[str, int | float]]:
        """Counters the executor reports with its iteration statistics, under
        ``moeLoadBalancerStats``. None by default."""
        return None

    def set_iter_info(
        self, enable_statistic: Optional[bool], enable_update_weights: Optional[bool]
    ):
        if enable_statistic is not None:
            self.enable_statistic = enable_statistic
        if enable_update_weights is not None:
            self.enable_update_weights = enable_update_weights

    def __enter__(self):
        self._previous_balancer = get_moe_load_balancer()
        _current_moe_load_balancer.instance = self
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._previous_balancer is None:
            del _current_moe_load_balancer.instance
        else:
            _current_moe_load_balancer.instance = self._previous_balancer
        return False
