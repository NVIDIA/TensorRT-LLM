# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rank agreement before load and calibration failures before the first forward."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.distributed.communicator import Distributed
from tensorrt_llm._torch.modeling_v2 import _router_index
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.nemotron3_ultra_nvfp4__sm_100__dep4 import (
    exchange,
    weights,
)
from tensorrt_llm._torch.speculative.interface import DISABLE_DRAFT_ROW_PICK_ENV_VAR

pytestmark = pytest.mark.cpu_only
_COMPACT = "TRTLLM_ULTRA_ADP4_COMPACT_MOE"
_PICK = "TRTLLM_ULTRA_MTP_ROW_PICK"


def _config():
    return SimpleNamespace(
        mapping=SimpleNamespace(rank=0, world_size=4),
        moe_backend_requested="CUTEDSL",
        moe_tactic=None,
        spec_config=object(),
        extra_attrs={},
    )


@pytest.mark.parametrize("key,value", [(_COMPACT, "0"), (_COMPACT, "1"), (_PICK, "1")])
def test_one_mismatched_worker_rejected_during_resolution(monkeypatch, key, value):
    class Target:
        collective_policy = staticmethod(exchange.freeze_exchange_policy)

    monkeypatch.setattr(_router_index, "modeling_v2_resolve", lambda *_: Target)
    for name in (_COMPACT, _PICK, DISABLE_DRAFT_ROW_PICK_ENV_VAR):
        monkeypatch.delenv(name, raising=False)
    peer = []
    args = SimpleNamespace(modeling_v2="require")

    def gather(outcome):
        if not peer:
            peer.append(outcome)
            return [outcome] * 4
        return [outcome] * 3 + peer

    monkeypatch.setattr(Distributed, "get", lambda _: SimpleNamespace(allgather=gather))
    with monkeypatch.context() as other:
        other.setenv(key, value)
        assert _router_index.modeling_v2_resolve_on_all_ranks(_config(), args) is Target
    with pytest.raises(RuntimeError, match="ranks disagree"):
        _router_index.modeling_v2_resolve_on_all_ranks(_config(), args)


@pytest.mark.parametrize("disabled", [False, True])
def test_policy_uses_effective_worker_flags_and_is_frozen(monkeypatch, disabled):
    config = _config()
    monkeypatch.setenv(_COMPACT, "1")
    monkeypatch.setenv(_PICK, "1")
    monkeypatch.setenv(DISABLE_DRAFT_ROW_PICK_ENV_VAR, str(int(disabled)))
    policy = exchange.freeze_exchange_policy(config)
    assert (policy.compact, policy.required, policy.pick_rows) == (True, True, not disabled)
    monkeypatch.setenv(_COMPACT, "0")
    monkeypatch.setenv(_PICK, "0")
    assert exchange.exchange_policy(config) == policy
    config = _config()
    config.spec_config = None
    monkeypatch.setenv(_PICK, "1")
    assert not exchange.freeze_exchange_policy(config).pick_rows


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("compact", [False, True])
def test_every_worker_reports_calibration_error(monkeypatch, local, compact):
    core = SimpleNamespace(
        dims=SimpleNamespace(attn_layers=[], moe_layers=[1]),
        w={
            "l1_ex_fc1_is": torch.tensor([1.0, 0.5 if local else 1.0]),
            "l1_ex_fc2_is": torch.ones(2),
        },
        model_config=_config(),
        compact_moe=compact,
    )
    reports = []

    def gather(status):
        reports.append(status)
        failure, scales = status
        if local:
            assert "differs across experts" in failure
            assert scales is None
            return [status] * 4
        assert failure is None and scales == ([1.0] if compact else None)
        return [status] * 3 + [("RuntimeError: packing failed", None)]

    monkeypatch.setattr(Distributed, "get", lambda _: SimpleNamespace(allgather=gather))
    with pytest.raises(ValueError, match=f"Rank {0 if local else 3} failed Ultra calibration"):
        weights.MODEL_WEIGHTS.can_exchange_quantized_inputs(core)
    assert len(reports) == 1


@pytest.mark.parametrize("peer_scale", [1.0, 2.0])
def test_transport_is_finalized_for_target_and_draft(monkeypatch, peer_scale):
    from tensorrt_llm._torch.modeling_v2.models.nemotron_h.nemotron3_ultra_nvfp4__sm_100__dep4.modeling import (  # noqa: E501
        ModelingV2Nemotron3UltraNvfp4Sm100Dep4,
    )

    core = SimpleNamespace(
        dims=SimpleNamespace(attn_layers=[], moe_layers=[1]),
        w={"l1_ex_fc1_is": torch.ones(2), "l1_ex_fc2_is": torch.ones(2)},
        model_config=_config(),
        compact_moe=True,
        compact_required=False,
    )
    draft = SimpleNamespace(compact_moe=True)
    shell = SimpleNamespace(model=core, draft_model=SimpleNamespace(mtp_layers=[draft]))

    def gather(status):
        assert status == (None, [1.0])
        return [status] * 3 + [(None, [peer_scale])]

    monkeypatch.setattr(Distributed, "get", lambda _: SimpleNamespace(allgather=gather))
    ModelingV2Nemotron3UltraNvfp4Sm100Dep4.finalize_collective_load(shell)
    assert core.compact_moe == draft.compact_moe == (peer_scale == 1.0)


def test_adp_padding_matches_router_row_order():
    from tensorrt_llm._torch.modeling_v2.models.nemotron_h.nemotron3_ultra_nvfp4__sm_100__dep4.layers import (  # noqa: E501
        _dp_padding,
    )

    md = SimpleNamespace(all_rank_num_tokens=[2, 4, 1, 0])
    device = torch.device("cpu")
    pad, local = _dp_padding(md, 0, 3, True, device)
    assert pad == 4 and local.tolist() == [True] * 4
    assert _dp_padding(md, 4, 1, True, device) == (0, None)
    pad, gathered = _dp_padding(md, 4, 1, False, device)
    assert pad == 0
    assert gathered.view(4, 4).tolist() == [
        [False, False, True, True],
        [False] * 4,
        [False, True, True, True],
        [True] * 4,
    ]
    with pytest.raises(ValueError, match="ADP rank 2"):
        _dp_padding(md, 2, 2, False, device)
    md.all_rank_num_tokens = [2, 4, 1]
    with pytest.raises(ValueError, match="ADP rank 3"):
        _dp_padding(md, 0, 3, True, device)
