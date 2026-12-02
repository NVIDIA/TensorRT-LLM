# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A dense layer's MLP runs its SwiGLU-OAI activation through the dense activation op (``m3_dense_swiglu_oai``: the
dense swigluoai C++ launch on the rows it certifies), in the decode layer and in both targets' generic layers; the
shared expert keeps the plain ``m3_silu_and_mul``. Either activation in the other's place computes a wrong result
(the C++ launch hard-codes the dense layers' parameters).

CPU only: the GEMMs and the activations are stubbed; the test reads which activation each MLP calls."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2 import modeling


@pytest.fixture
def seams(monkeypatch):
    """Records which activation each MLP call takes; the GEMMs pass their input through."""
    calls = []
    monkeypatch.setattr(
        modeling,
        "_linear",
        lambda core, x, w, s, push=None: x,
    )
    monkeypatch.setattr(
        modeling,
        "m3_dense_swiglu_oai",
        lambda gu, *args: calls.append(("dense", gu.shape[0])) or gu + 1,
    )
    monkeypatch.setattr(
        modeling,
        "m3_silu_and_mul",
        lambda gu, *args: calls.append(("plain", gu.shape[0])) or gu + 2,
    )
    return calls


def _target(cls):
    target = object.__new__(cls)
    target.core = SimpleNamespace(swiglu_limit=7.0, swiglu_alpha=1.702, swiglu_beta=1.0, w={})
    return target


ROUTES = [
    (cls, "_dense_mlp", push, rows, "dense", 1)
    for cls in (modeling.DecodeTarget,)
    for push in (None, ("exchange",))
    for rows in (1, 4, 8)
] + [
    (modeling.DecodeTarget, "_dense_mlp", None, 33, "dense", 1),
    (modeling.PrefillTarget, "_dense_mlp", (), 1, "dense", 1),
    (modeling.PrefillTarget, "_dense_mlp", (), 64, "dense", 1),
    (modeling.DecodeTarget, "_shared_expert", (), 4, "plain", 2),
    (modeling.PrefillTarget, "_shared_expert", (), 4, "plain", 2),
]


@pytest.mark.parametrize(
    "cls, method, push, rows, seam, added",
    ROUTES,
    ids=[
        f"{r[0].__name__}-{r[1][1:]}-{r[3]}-push{r[2] is not None and r[2] != ()}" for r in ROUTES
    ],
)
def test_each_mlp_takes_its_activation(seams, cls, method, push, rows, seam, added):
    x = torch.zeros(rows, 16)
    args = (3, x) if push == () else (3, x, push)
    out = getattr(_target(cls), method)(*args)
    assert seams == [(seam, rows)]
    assert torch.equal(out, x + added)
