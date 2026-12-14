# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""K3.1 manager selection for DFlash2 latents and standalone GQA DSpark pages."""

import importlib
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_dsa_cache_manager import (
    KimiK3DSAHybridCacheManager,
)
from tensorrt_llm._torch.models.modeling_dspark import GQADSparkForCausalLM
from tensorrt_llm._torch.pyexecutor._util import KvCacheCreator
from tensorrt_llm.bindings import DataType
from tensorrt_llm.llmapi.llm_args import (
    DFlashDecodingConfig,
    DSparkDecodingConfig,
    KvCacheConfig,
    translate_speculators_dspark_config,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.quantization.mode import QuantMode

pytestmark = pytest.mark.cpu_only

PACKAGE = "tensorrt_llm._torch.modeling_v2.models.kimi_k31"


def _creator(target: str, is_disagg: bool) -> KvCacheCreator:
    """A KV cache creator for a K3.1 target serving DFlash2 as the K3.1 configs do, with the manager class the target
    declares (``runtime_hooks``); every other input allows the shared layout."""
    module = importlib.import_module(f"{PACKAGE}.{target}.modeling")
    target_cls = getattr(module, "KimiK31ForConditionalGeneration", None)
    if target_cls is None:
        target_cls = next(
            v
            for k, v in vars(module).items()
            if k.startswith("ModelingV2KimiK31") and hasattr(v, "runtime_hooks")
        )
    spec_config = DFlashDecodingConfig(
        max_draft_len=4,
        speculative_model="Kimi-K3.1-Dflash2-Preview",
        attention_backend="TRTLLM",
        use_rejection_sampling=True,
        skip_ctx_buffer_budget_check=True,
    )
    kv_cache_config = KvCacheConfig(
        use_kv_cache_manager_v2=True, tokens_per_block=64, enable_block_reuse=False
    )
    model_config = SimpleNamespace(
        sparse_attention_config=SimpleNamespace(algorithm="dsa"),
        quant_config=SimpleNamespace(quant_mode=QuantMode.from_quant_algo()),
        pretrained_config=SimpleNamespace(torch_dtype=torch.bfloat16),
    )
    creator = object.__new__(KvCacheCreator)
    creator._speculative_config = spec_config
    # The engine builds the subclass the target declares in place of the class it resolves
    # (test_modeling_v2_runtime.py covers the declared class).
    creator._kv_cache_manager_cls = target_cls.runtime_hooks.kv_cache_manager_cls
    # The creator reads the drafter off the loaded target, whose wrapper forwards ``draft_model``; an instance built
    # without __init__ stands for it.
    creator._model_engine = SimpleNamespace(
        model=SimpleNamespace(
            draft_model=object.__new__(module.DraftModel),
            model_config=model_config,
            config=model_config.pretrained_config,
        )
    )
    creator._draft_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(num_hidden_layers=5, torch_dtype=torch.bfloat16)
    )
    creator._mapping = SimpleNamespace(
        pp_size=1,
        cp_size=1,
        tp_size=8,
        enable_attention_dp=False,
        helix_repurposed_cp_size=1,
        has_cp_helix=lambda: False,
        pp_layers=lambda num_layers: list(range(num_layers)),
    )
    creator._llm_args = SimpleNamespace(attn_backend="TRTLLM", kv_cache_compression_config=None)
    creator._kv_cache_config = kv_cache_config
    creator._tokens_per_block = kv_cache_config.tokens_per_block
    creator._is_disagg = is_disagg
    creator._is_kv_cache_manager_v2 = True
    return creator


@pytest.mark.parametrize("is_disagg", [False, True], ids=["agg", "disagg"])
def test_the_dflash2_drafter_never_shares_the_target_manager(monkeypatch, is_disagg):
    # A launcher that asks for the shared layout under disaggregated serving.
    monkeypatch.setenv("TRTLLM_DISAGG_SHARED_DRAFT_KV", "1")
    creator = _creator("kimi_k31_pro_mxfp4__sm_10x__default", is_disagg)

    assert issubclass(creator._kv_cache_manager_cls, KimiK3DSAHybridCacheManager)
    assert not creator._kv_cache_manager_cls.accepts_appended_draft_layers()
    assert creator._dflash_unify_blocker() is not None
    assert not creator._should_unify_dflash_kv_cache()
    # A disaggregated server refuses the request for the shared layout at startup.
    if is_disagg:
        with pytest.raises(ValueError, match="TRTLLM_DISAGG_SHARED_DRAFT_KV=1 requires"):
            creator._check_shared_draft_kv_request()
    else:
        creator._check_shared_draft_kv_request()


def _dspark_creator(tp, attention_dp, *, is_disagg=True):
    package = "dep" if attention_dp else "tep"
    creator = _creator(f"kimi_k31_pro_mxfp4__sm_103__{package}", is_disagg)
    creator._speculative_config = DSparkDecodingConfig(
        max_draft_len=7, speculative_model="standalone-dspark", attention_backend="TRTLLM"
    )
    creator._sparse_attention_config = (
        creator._model_engine.model.model_config.sparse_attention_config
    )
    creator._mapping = Mapping(world_size=tp, tp_size=tp, enable_attention_dp=attention_dp)
    config = translate_speculators_dspark_config(
        {
            "speculators_model_type": "dspark",
            "aux_hidden_state_layer_ids": [76, 80, 84, 88, 92],
            "sliding_window_non_causal": False,
            "transformer_layer_config": {
                "model_type": "qwen3",
                "num_hidden_layers": 5,
                "num_attention_heads": 96,
                "num_key_value_heads": 16,
                "head_dim": 64,
                "use_sliding_window": True,
                "sliding_window": 2048,
                "layer_types": ["sliding_attention"] * 5,
            },
        }
    )
    draft = object.__new__(GQADSparkForCausalLM)
    torch.nn.Module.__init__(draft)
    draft.config = SimpleNamespace(**config)
    draft.dflash_attention_backend = "TRTLLM"
    draft._layer_windows = []
    draft._is_dflash2 = draft._uses_lilicorr = draft._sliding_layers_causal = False
    creator._draft_config = SimpleNamespace(
        pretrained_config=draft.config, mapping=creator._mapping
    )
    creator._model_engine.model.draft_model = draft
    return creator


@pytest.mark.parametrize(
    "tp,attention_dp,heads", [(16, True, 16), (32, True, 16), (8, False, 2), (16, False, 1)]
)
def test_disaggregated_dspark_uses_only_the_family_draft_pool(monkeypatch, tp, attention_dp, heads):
    monkeypatch.delenv("TRTLLM_DISAGG_SHARED_DRAFT_KV", raising=False)
    creator = _dspark_creator(tp, attention_dp)
    assert creator._unified_draft_cache_kwargs == dict(
        draft_num_layers=5,
        draft_kv_factor=2,
        draft_cp_size=1,
        draft_num_kv_heads=heads,
        draft_total_num_kv_heads=16,
        draft_head_dim=64,
        draft_dtype=DataType.BF16,
        draft_window_size=2048,
        draft_scratch_tokens=8,
    )
    assert not creator._should_unify_dflash_kv_cache()
    assert not creator._should_create_separate_draft_kv_cache()
    assert not creator._needs_gpu_kv_cache_budget_split(1_048_576)
    creator._check_shared_draft_kv_request()
    monkeypatch.setenv("TRTLLM_DISAGG_SHARED_DRAFT_KV", "1")
    creator._check_shared_draft_kv_request()


@pytest.mark.parametrize(
    "case", ["aggregated", "disabled", "mixed_attention", "private_backend", "embedded"]
)
def test_dspark_requires_a_transferable_windowed_context(monkeypatch, case):
    monkeypatch.setenv("TRTLLM_DISAGG_SHARED_DRAFT_KV", "0" if case == "disabled" else "auto")
    creator = _dspark_creator(16, False, is_disagg=case != "aggregated")
    draft = creator._model_engine.model.draft_model
    if case == "mixed_attention":
        draft.config.layer_types[-1] = "full_attention"
    if case == "private_backend":
        draft.dflash_attention_backend = "VANILLA"
    if case == "embedded":
        creator._speculative_config.__dict__["draft_is_embedded_in_target"] = True
    assert creator._unified_draft_cache_kwargs == {}
    assert creator._should_create_separate_draft_kv_cache() is (case != "embedded")
