# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fake (meta) implementations of the family's shared native ops, built from `csrc/`.

The loader imports this module right after it opens the family library, so a fake for an op the
library does not define fails the load.
"""

import torch

from tensorrt_llm._torch.modeling_v2._native import namespace_of

_NS = namespace_of(__name__)


def _host_query(qualname: str):
    """Ops without tensor arguments answer a host-side question at setup; tracing never runs them."""

    def fake(*args, **kwargs):
        raise NotImplementedError(f"{qualname} is a setup-time query; call it outside tracing")

    return torch.library.register_fake(qualname)(fake)


_host_query(f"{_NS}::fp8_block_moe_tpb_workspace_bytes")
_host_query(f"{_NS}::fast_sample_warmup")
_host_query(f"{_NS}::sharded_fast_sample_ipc_bytes")
_host_query(f"{_NS}::register_sharded_fast_sample")


@torch.library.register_fake(f"{_NS}::fast_sample_from_logits")
def _(
    logits,
    temperatures,
    top_ks,
    top_ps,
    min_ps,
    seed=None,
    offset=None,
    greedy_threshold=0.0,
):
    return logits.new_empty((logits.shape[0],), dtype=torch.int32)


@torch.library.register_fake(f"{_NS}::fp8_block_moe_tpb")
def _(
    logits,
    xq,
    xsf,
    w1,
    s1,
    w2,
    s2,
    rank,
    workspace,
    enable_pdl=False,
    sh_x=None,
    sh_gu=None,
    sh_gl=None,
    sh_dn=None,
    top_k=10,
    lamport_counters=None,
    lamport_p0=0,
    lamport_p1=0,
    lamport_p2=0,
    lamport_p3=0,
):
    return logits.new_empty((logits.shape[0], xq.shape[1]))
