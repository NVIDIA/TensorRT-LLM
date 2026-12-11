# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-M3.1 sm_103 DEP target's construction checks and the sizes it derives from the engine limits, CPU
only.

The four deployments this worker was tuned on (8, 12, 14 and 22 requests per rank with 7 draft tokens) must get the
MegaMoE ladders and LM-head buffer they ran with: [16..64], [16..96], [16..112] and [16..160, 176], and 128 rows except
at 22 requests (176).
"""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep import (  # noqa: E501
        deployment,
        limits,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only


def _limits(batch, draft=7):
    rows = batch * (1 + draft)
    return limits.DepLimits(
        max_batch_size=batch, max_draft_len=draft, max_num_tokens=rows, moe_max_num_tokens=rows
    )


@pytest.mark.parametrize(
    "batch, ladder, lmhead_rows",
    [
        (8, [16, 32, 48, 64], 128),
        (12, [16, 32, 48, 64, 80, 96], 128),
        (14, [16, 32, 48, 64, 80, 96, 112], 128),
        (22, [16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176], 176),
    ],
)
def test_tuned_deployments_get_their_ladder_and_lm_head_rows(batch, ladder, lmhead_rows):
    derived = _limits(batch)
    assert list(derived.megamoe_rungs) == ladder
    assert derived.lmhead_tp_max_rows == lmhead_rows


def test_ladder_keeps_stock_rungs_below_a_large_cap():
    assert limits.megamoe_rungs(2048) == (
        16,
        32,
        48,
        64,
        80,
        96,
        112,
        128,
        144,
        160,
        256,
        1024,
        2048,
    )


def test_per_rank_cap_is_the_smaller_token_limit():
    derived = limits.DepLimits(
        max_batch_size=8, max_draft_len=7, max_num_tokens=48, moe_max_num_tokens=64
    )
    assert derived.megamoe_per_rank_cap == 48
    assert derived.megamoe_rungs == (16, 32, 48)


def test_limits_from_model_config():
    config = SimpleNamespace(
        max_batch_size=22,
        max_num_tokens=176,
        moe_max_num_tokens=176,
        spec_config=SimpleNamespace(max_draft_len=7),
    )
    derived = limits.DepLimits.from_model_config(config)
    assert derived.rows_per_step == 176
    assert derived.megamoe_rungs[-1] == 176


class _Mode:
    def __init__(self, dspark=True, name="DSPARK"):
        self._dspark = dspark
        self.name = name

    def use_one_engine(self):
        return True

    def is_dspark(self):
        return self._dspark


def _spec(draft=7, dspark=True):
    return SimpleNamespace(spec_dec_mode=_Mode(dspark), max_draft_len=draft)


def _dep16(**overrides):
    kwargs = dict(
        world_size=16, tp_size=16, moe_tp_size=1, moe_ep_size=16, enable_attention_dp=True
    )
    kwargs.update(overrides)
    return Mapping(**kwargs)


def _mismatch(**overrides):
    args = dict(
        capability=(10, 3),
        mapping=_dep16(),
        moe_backend="MEGAMOE_CUTEDSL",
        spec_config=_spec(),
        kv_cache_quant_algo="NVFP4",
        indexer_kv_dtype="nvfp4",
    )
    args.update(overrides)
    return deployment.deployment_mismatch(**args)


def test_the_tuned_deployment_is_served():
    assert _mismatch() is None


@pytest.mark.parametrize(
    "overrides, reason",
    [
        (dict(capability=(10, 7)), "compute capability"),
        (dict(mapping=_dep16(enable_attention_dp=False)), "not DEP16"),
        (
            dict(
                mapping=Mapping(
                    world_size=8, tp_size=8, moe_tp_size=1, moe_ep_size=8, enable_attention_dp=True
                )
            ),
            "not DEP16",
        ),
        (dict(moe_backend="CUTLASS"), "moe_backend"),
        (dict(spec_config=None), "no speculative decoding"),
        (dict(spec_config=_spec(draft=3)), "max_draft_len 3"),
        (dict(spec_config=_spec(dspark=False)), "not standalone DSpark"),
        (dict(kv_cache_quant_algo="FP8"), "KV cache FP8"),
        (dict(indexer_kv_dtype="fp8"), "indexer_kv_dtype fp8"),
    ],
)
def test_other_deployments_are_refused(overrides, reason):
    mismatch = _mismatch(**overrides)
    assert mismatch is not None and reason in mismatch


def _moe_layer(identity=deployment.MOE_IDENTITY, scheduler="fused"):
    backend_type = type("Backend", (), {"descriptor": SimpleNamespace(identity=identity)})
    backend = backend_type()
    backend.scheduler_kind = scheduler
    return SimpleNamespace(
        block_sparse_moe=SimpleNamespace(experts=SimpleNamespace(backend=backend))
    )


def test_every_moe_layer_must_run_megamoe():
    dense = SimpleNamespace(block_sparse_moe=None)
    layers = [dense, _moe_layer(), _moe_layer()]
    assert deployment.moe_identity_refusals(layers, [1, 2], "fused") == []
    layers[2] = _moe_layer(identity="trtllm.cutlass.fused_moe.nvfp4")
    refused = deployment.moe_identity_refusals(layers, [1, 2], "fused")
    assert len(refused) == 1 and refused[0].startswith("layer 2")
    assert deployment.moe_identity_refusals([dense, _moe_layer()], [1, 2], "fused") == [
        "layer 2: not built"
    ]
