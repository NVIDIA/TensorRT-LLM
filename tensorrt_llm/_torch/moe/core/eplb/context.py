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

"""The active manager during model construction and the executor's iteration boundary."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Optional

import torch

if TYPE_CHECKING:
    from .base import BaseMoeLoadBalancer, MoeLayerLoadBalancer


_current_moe_load_balancer = threading.local()


def get_moe_load_balancer() -> Optional[BaseMoeLoadBalancer]:
    """Return the manager building the current model on this thread, if any."""
    return getattr(_current_moe_load_balancer, "instance", None)


class MoeLoadBalancerIterContext:
    def __init__(
        self,
        moe_load_balancer: Optional[BaseMoeLoadBalancer],
        enable_statistic: Optional[bool] = None,
        enable_updates: Optional[bool] = None,
    ):
        self.moe_load_balancer = moe_load_balancer
        self.enable_statistic = enable_statistic
        self.enable_updates = enable_updates

    def __enter__(self):
        """
        Enter the context manager.

        Returns:
            The MoeLoadBalancerIterContext instance
        """
        if self.moe_load_balancer is not None and not self.moe_load_balancer.is_static_routing():
            self.moe_load_balancer.set_iter_info(self.enable_statistic, self.enable_updates)
            self.moe_load_balancer.start_iter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """
        Exit the context manager.

        Args:
            exc_type: The exception type
            exc_val: The exception value
            exc_tb: The exception traceback

        Returns:
            False to not suppress exceptions
        """
        if self.moe_load_balancer is not None and not self.moe_load_balancer.is_static_routing():
            if exc_type is None:
                self.moe_load_balancer.end_iter()
            else:
                self.moe_load_balancer.abort_iter(exc_val)
        return False


def moe_load_balancer_set_repeated_for_next_layer(repeat_count: int):
    """
    Set repeated count for next Single Layer created.

    Args:
        repeat_count: repeated count
    """
    load_balancer = get_moe_load_balancer()
    if load_balancer is not None:
        load_balancer.set_repeated_for_next_layer(repeat_count)


def moe_load_balancer_add_single_layer(
    expert_count: int,
    top_k: int,
    slot_count_per_rank: int,
    aux_stream: Optional[torch.cuda.Stream] = None,
) -> Optional[MoeLayerLoadBalancer]:
    """
    Add a new layer to the current active MoeLoadBalancer.

    Args:
        expert_count: The number of experts in the layer
        top_k: The number of experts each token selects
        slot_count_per_rank: The number of slots per rank
        aux_stream: The auxiliary stream for overlapping

    Returns:
        The new layer handle, or None outside a load-balancer context.
    """
    load_balancer = get_moe_load_balancer()
    if load_balancer is not None:
        return load_balancer.add_layer(expert_count, top_k, slot_count_per_rank, aux_stream)
    return None
