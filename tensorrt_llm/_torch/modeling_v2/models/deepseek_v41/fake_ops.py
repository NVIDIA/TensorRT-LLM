# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fake (meta) implementations of the family's shared native ops, built from `csrc/` for 100f and 107a only; the loader
imports this module right after opening the family library, and an SM120-only library, defining none, skips them."""

import torch

from tensorrt_llm._torch.modeling_v2._native import namespace_of

_NS = namespace_of(__name__)


def _host_query(qualname: str):
    """Ops without tensor arguments answer a host-side question at setup; tracing never runs them."""

    def fake(*args, **kwargs):
        raise NotImplementedError(f"{qualname} is a setup-time query; call it outside tracing")

    return torch.library.register_fake(qualname)(fake)


def _register_shared_ops() -> None:
    _host_query(f"{_NS}::csa2_sparse_decode_sc_workspace_size")
    _host_query(f"{_NS}::csa2_sparse_decode_sc_supported")

    @torch.library.register_fake(f"{_NS}::csa2_sparse_decode_sc")
    def _(
        q,
        swa_pool,
        swa_indices,
        main_pool,
        main_indices,
        main_page_table,
        token_requests,
        token_visible,
        main_page_size,
        main_max_positions,
        attn_sinks,
        softmax_scale,
        output,
        workspace,
        output_scale,
        positions,
        rope_cos_sin,
        dq_bij_min_rows,
        combine_early,
        nosplit_min_rows,
        nosplit_max_rows,
        idxpf_min_rows,
        fastfree_min_rows,
    ):
        """Writes `output` (and `output_scale`) in place; returns nothing."""


# The dep16 and dep2 targets build only with the shared code, so every library that carries them defines these ops.
if hasattr(getattr(torch.ops, _NS), "csa2_sparse_decode_sc"):
    _register_shared_ops()
