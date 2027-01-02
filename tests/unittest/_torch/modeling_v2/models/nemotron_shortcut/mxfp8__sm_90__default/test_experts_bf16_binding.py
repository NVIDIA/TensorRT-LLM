# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of how the SM90 MXFP8 decoder binds the fused BF16 experts of its MTP block."""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import decoder as dec_mod
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.moe import _ACT_ROWS, grouped_experts
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default import (
    experts_bf16,
    modeling,
    relu2,
)

pytestmark = pytest.mark.cpu_only

_CLS = modeling.Mxfp8Sm90Decoder


def _built(
    monkeypatch: pytest.MonkeyPatch,
    *,
    device: str = "cuda",
    mtp: bool = True,
    bf16_experts: bool = True,
    batch_invariant: bool = False,
) -> SimpleNamespace:
    """Run the ModelCore's build_layer_views over family views that hold a stand-in expert op."""
    family_mtp_op = partial(grouped_experts, act_rows=_ACT_ROWS)
    layer_op = object()
    table = torch.zeros(relu2.CODES, dtype=torch.bfloat16)

    def family_views(self) -> None:
        self._layers = [{"layer_idx": 0, "expert_op": layer_op}]
        if self.mtp_enabled and self.is_last_pp:
            bank = torch.zeros((2, 4, 4)) if bf16_experts else SimpleNamespace()
            self.mtp = {"experts_up": bank, "expert_op": family_mtp_op}

    monkeypatch.setattr(dec_mod.Sm90ShortcutDecoder, "build_layer_views", family_views)
    # A table without a GPU; its values do not matter for the binding.
    monkeypatch.setattr(modeling, "relu2_table", lambda device, clamp: table)
    core = object.__new__(_CLS)
    # The weights' device is all build_layer_views reads of them.
    core.w = {"embed": SimpleNamespace(device=torch.device(device))}
    core.clamp = 16.0
    core.mtp_enabled, core.is_last_pp, core.batch_invariant = mtp, True, batch_invariant
    _CLS.build_layer_views(core)
    return SimpleNamespace(core=core, family=family_mtp_op, layer=layer_op, table=table)


def test_gpu_decoder_binds_the_fused_op_to_the_mtp_bf16_experts(monkeypatch) -> None:
    built = _built(monkeypatch)
    op = built.core.mtp["expert_op"]
    assert isinstance(op, partial) and op.func is experts_bf16.grouped_bf16_experts_sm90
    assert not op.args
    assert op.keywords == {"table": built.table, "act_rows": _ACT_ROWS}
    assert built.core.relu2 is built.table
    assert built.core._layers[0]["expert_op"] is built.layer, "the target's blocks keep theirs"


@pytest.mark.parametrize(
    "kw",
    [dict(device="cpu"), dict(bf16_experts=False), dict(batch_invariant=True)],
    ids=["host-side decoder", "quantized MTP experts", "FORCE_DETERMINISTIC"],
)
def test_other_decoders_keep_the_family_mtp_experts(monkeypatch, kw) -> None:
    built = _built(monkeypatch, **kw)
    assert built.core.mtp["expert_op"] is built.family
    assert built.core._layers[0]["expert_op"] is built.layer
    # A host-side decoder holds no table, so its MLPs keep the family ops.
    assert (built.core.relu2 is None) == (kw.get("device") == "cpu")


def test_decoder_without_an_mtp_block_binds_nothing(monkeypatch) -> None:
    built = _built(monkeypatch, mtp=False)
    assert "mtp" not in vars(built.core)
    assert built.core._layers[0]["expert_op"] is built.layer
