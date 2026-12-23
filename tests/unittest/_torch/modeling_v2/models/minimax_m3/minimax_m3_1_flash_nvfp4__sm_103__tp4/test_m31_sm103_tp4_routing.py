# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-M3.1-Flash routing gives the sm_103 tp4 decode ModelCore the deployment its `deployment.refused`
admits, and names the unmet requirement otherwise, CPU only. The ModelCore's modeling module is stubbed: this checks
the decision, not that the modeling code imports on this host.
"""

import json
import sys
import types
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__tp4 import (  # noqa: E501
        deployment,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

from tensorrt_llm._torch.modeling_v2.models.minimax_m3 import routing
from tensorrt_llm.llmapi.llm_args import DSparkDecodingConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.quantization.mode import QuantAlgo

pytestmark = pytest.mark.cpu_only

_SM103 = (10, 3)
_MODULE = "tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__tp4.modeling"
_CLASS = "ModelingV2MiniMaxM31FlashNvfp4Sm103Tp4"
_TP4 = dict(world_size=4, tp_size=4, moe_tp_size=4, moe_ep_size=1, enable_attention_dp=False)
_TEXT_CONFIG = dict(
    num_hidden_layers=60,
    hidden_size=6144,
    num_local_experts=128,
    intermediate_size=3072,
    num_attention_heads=64,
    num_key_value_heads=4,
    rope_theta=10_000_000,
    sparse_attention_config=dict(sparse_attention_freq=[1] * 60, sparse_num_index_heads=4),
)
_DRAFTER = dict(
    architectures=["DSparkMiniMaxDraftModel"],
    model_type="dspark_minimax",
    hidden_size=6144,
    vocab_size=200064,
    num_key_value_heads=4,
    head_dim=128,
    dspark_target_layer_ids=[3, 17, 31, 45, 59],
)


@pytest.fixture(autouse=True)
def stubs(monkeypatch):
    """A stand-in ModelCore module, the checkpoint's MXFP8 quantization and an NVFP4 KV cache."""
    module = types.ModuleType(_MODULE)
    setattr(module, _CLASS, type(_CLASS, (), {"__module__": _MODULE}))
    monkeypatch.setitem(sys.modules, _MODULE, module)
    monkeypatch.setattr(routing, "_quant_algo", lambda _config: QuantAlgo.MXFP8)
    monkeypatch.setattr(routing, "engine_kv_cache_quant_algo", lambda *args: QuantAlgo.NVFP4)


def _deployment(tmp_path, mapping_kwargs=None, max_batch_size=2, **sparse_overrides):
    (tmp_path / "config.json").write_text(json.dumps(_DRAFTER))
    model_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(
            text_config=SimpleNamespace(**_TEXT_CONFIG),
            quantization_config=dict(
                moe_quant_algo="NVFP4", moe_quant_format="nvfp4-pack-quantized"
            ),
        ),
        mapping=Mapping(**(mapping_kwargs or _TP4)),
        spec_config=DSparkDecodingConfig(max_draft_len=7, speculative_model=str(tmp_path)),
    )
    sparse = dict(
        implementation="msa",
        indexer_kv_dtype="nvfp4",
        fuse_qkv_index_projection=True,
        sparse_topk_blocks=16,
        sparse_init_blocks=0,
        sparse_local_blocks=1,
    )
    sparse.update(sparse_overrides)
    llm_args = SimpleNamespace(
        sparse_attention_config=SimpleNamespace(get_kv_cache_offload_config=lambda: None, **sparse),
        moe_config=SimpleNamespace(backend="TRTLLM"),
        max_batch_size=max_batch_size,
        cuda_graph_config=SimpleNamespace(batch_sizes=[1, 2]),
    )
    return model_config, llm_args


def test_the_decode_worker_lands_on_the_modelcore(tmp_path):
    assert routing.route(*_deployment(tmp_path), _SM103).__name__ == _CLASS


@pytest.mark.parametrize(
    "kwargs, reason",
    [
        (dict(max_batch_size=3), "max_batch_size 3, not 1..2"),
        (dict(sparse_local_blocks=2), "16 / 0 / 2, not 16 / 0 / 1"),
        (dict(indexer_kv_dtype="fp8"), "index-K cache other than NVFP4"),
    ],
    ids=["batch", "sparse_blocks", "fp8_index_k"],
)
def test_other_deployments_are_refused_with_the_reason(tmp_path, kwargs, reason):
    with pytest.raises(NoTarget, match=f"sm103 TP4 decode worker: .*{reason}"):
        routing.route(*_deployment(tmp_path, **kwargs), _SM103)


def test_the_batch_bound_is_the_modelcore_one():
    assert deployment.MAX_BATCH_SIZE == 2
