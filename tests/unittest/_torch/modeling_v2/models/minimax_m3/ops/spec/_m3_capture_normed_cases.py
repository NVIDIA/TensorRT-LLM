# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The body of the CPU tests of the capture-norm bookkeeping of a ModelCore's ``M3Eagle3Worker`` (each test file passes
its own class in): a first-draft-inputs reader that skips the drafter's fc_norm (the capture norm is armed) gets the
captured rows unchanged when every captured layer was written with the step's norm, and otherwise a copy with only the
raw layers normalized by their own fc_norm (``_m3_renorm_raw_captures``); the per-forward reset clears the record and
the unconsumed fc fork result.

The test file stubs its modeling's ``flashinfer_rmsnorm`` as ``x * w`` (CPU, no FlashInfer).
"""

from types import SimpleNamespace

import torch

H = 4
LAYERS = (1, 29, 56)


def _worker(worker_cls, normed):
    w = object.__new__(worker_cls)
    w._m3_capture_normed = set(normed)
    return w


def _drafter():
    # fc_norm i scales by (i + 2): enough to tell which blocks were normalized here.
    return SimpleNamespace(w={f"fc_norm{i}": i + 2 for i in range(len(LAYERS))}, rms_eps=1e-6)


def check_raw_layers_get_their_own_fc_norm(worker_cls, normed) -> None:
    """Only the raw layers (not in ``normed``) are normalized, each by its own fc_norm; with every layer normed the
    rows come back as they lie."""
    hs = torch.randn(4, H * len(LAYERS))
    ref = hs.clone()
    out = _worker(worker_cls, normed)._m3_renorm_raw_captures(
        hs, SimpleNamespace(layers_to_capture=LAYERS, hidden_size=H), _drafter()
    )
    # Tolerance: exact; the capture copies rows (no arithmetic), and the expected rows below are the same stand-in
    # norm's products the worker applies, formed the same way.
    assert torch.equal(hs, ref)  # the capture buffer itself is not modified
    for i, layer_id in enumerate(LAYERS):
        block, src = out[:, i * H : (i + 1) * H], ref[:, i * H : (i + 1) * H]
        assert torch.equal(block, src if layer_id in normed else src * (i + 2)), layer_id


def check_arm_resets_the_record_and_the_fork_result(worker_cls) -> None:
    w = _worker(worker_cls, set(LAYERS))
    w._m3_fc_hidden = object()
    w._m3_join_pending = lambda: None  # (tp8) nothing else pending
    w.arm_capture_norm(
        None, None, None, None
    )  # no drafter: resets the per-forward state and returns
    assert w._m3_capture_normed == set()
    assert w._m3_fc_hidden is None
