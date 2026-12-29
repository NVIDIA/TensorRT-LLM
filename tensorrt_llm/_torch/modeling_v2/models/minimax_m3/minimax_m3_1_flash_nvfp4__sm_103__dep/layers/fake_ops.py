# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fake (meta) implementations of the native ops in csrc/layer*, imported by the ModelCore's `fake_ops`. The stage
ops write only into their output arguments. The cluster query answers a host-side question at load."""

import torch

from .._native_namespace import NATIVE_NAMESPACE as _NS


def _returns_none(*args, **kwargs):
    return None


def _host_query(name: str) -> None:
    """Ops that answer a host-side question at setup (launch shapes); tracing never runs them."""

    def fake(*args, **kwargs):
        raise NotImplementedError(f"{_NS}::{name} is a setup-time query; call it outside tracing")

    torch.library.register_fake(f"{_NS}::{name}")(fake)


torch.library.register_fake(f"{_NS}::minimax_m31_dep_route_stage")(_returns_none)
torch.library.register_fake(f"{_NS}::minimax_m31_dep_router_chain_stage")(_returns_none)
_host_query("minimax_m31_dep_router_chain_max_active_clusters")
