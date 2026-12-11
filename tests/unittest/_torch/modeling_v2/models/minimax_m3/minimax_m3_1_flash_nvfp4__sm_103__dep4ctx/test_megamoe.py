# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep4ctx target's MegaMoE adaptation (megamoe.py), on CPU.

The combine format and class switch `configure` applies to a backend, its refusal once the symmetric buffers
exist, and the NVFP4 norm offer's matching rule (same activation or a row prefix of it; anything else quantizes as
stock). The kernels themselves run under the multi-GPU model tests.
"""

import importlib.util
from pathlib import Path

import pytest
import torch

from tensorrt_llm._torch.moe.fused_moe.mega_moe.mega_moe_cute_dsl import (
    TrtllmCutedslMegaMoeNvfp4Impl,
)

_REPO = Path(__file__).resolve().parents[7]
_TARGET = (
    _REPO
    / "tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep4ctx"
)


def _load():
    """megamoe.py by path, so the CPU tests do not load the target's native library."""
    spec = importlib.util.spec_from_file_location("_dep4ctx_megamoe", _TARGET / "megamoe.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


megamoe = _load()

HIDDEN = 6144


def _bare_backend(combine_format="bf16", providers=None):
    """A backend object without its constructor (no device, no rendezvous), with the fields configure reads."""
    backend = object.__new__(TrtllmCutedslMegaMoeNvfp4Impl)
    backend.__dict__.update(
        combine_format=combine_format, _symm_providers=dict(providers or {}), _shared_expert=None
    )
    return backend


class _Wrapper:
    def __init__(self, backend):
        self.backend = backend


@pytest.mark.cpu_only
def test_configure_sets_combine_format_and_class():
    backend = _bare_backend()
    assert megamoe.configure(_Wrapper(backend)) is backend
    assert backend.combine_format == megamoe.COMBINE_FORMAT
    assert type(backend) is megamoe.Dep4ctxMegaMoe
    # Idempotent.
    assert megamoe.configure(backend) is backend


@pytest.mark.cpu_only
def test_configure_refuses_after_create_weights():
    backend = _bare_backend(providers={16384: object()})
    with pytest.raises(RuntimeError, match="before create_weights"):
        megamoe.configure(backend)


@pytest.mark.cpu_only
def test_configure_ignores_other_backends():
    assert megamoe.configure(_Wrapper(object())) is None


def _offer(rows=8):
    x = torch.zeros(rows, HIDDEN, dtype=torch.bfloat16)
    x_fp4 = torch.zeros(rows, HIDDEN // 2, dtype=torch.uint8)
    x_sf = torch.zeros(rows, HIDDEN // 16, dtype=torch.uint8)
    return x, x_fp4, x_sf


@pytest.mark.cpu_only
def test_offer_matches_activation_and_row_prefix():
    x, x_fp4, x_sf = _offer()
    offered = (x, x._version, x_fp4, x_sf)
    rows = megamoe._offered_rows(offered, x)
    assert rows is not None and rows[0].shape[0] == 8
    prefix = megamoe._offered_rows(offered, x[:3])
    assert prefix is not None and prefix[0].shape[0] == 3 and prefix[1].shape[0] == 3


@pytest.mark.cpu_only
def test_offer_declines_other_tensors():
    x, x_fp4, x_sf = _offer()
    offered = (x, x._version, x_fp4, x_sf)
    assert megamoe._offered_rows(offered, x.clone()) is None
    assert megamoe._offered_rows(offered, x[1:]) is None
    x.add_(1)  # an in-place write after the offer
    assert megamoe._offered_rows(offered, x) is None


@pytest.mark.cpu_only
def test_offer_is_single_use():
    backend = megamoe.configure(_bare_backend())
    x, x_fp4, x_sf = _offer()
    backend.solopt_offer_nvfp4_input(x, x_fp4, x_sf)
    assert backend._take_offer(x) is not None
    assert backend._take_offer(x) is None
