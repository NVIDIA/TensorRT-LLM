# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import re
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from fmha_test_utils import FakeFmha, native_batch

from tensorrt_llm._torch.attention.backends.fmha import registry
from tensorrt_llm._torch.attention.backends.fmha.interface import Fmha
from tensorrt_llm._torch.attention.backends.fmha.unfused import UnfusedFmha
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention, TrtllmAttentionMetadata
from tensorrt_llm._torch.attention.backends.utils import create_attention
from tensorrt_llm._torch.metadata import KVCacheParams
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_qwen3 import qwen_fmha_libs
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

_ROOT = Path(__file__).resolve().parents[4]
_NATIVE_MEMBERS = {
    "mTrtllmGen": "trtllm_gen",
    "mFlashMla": "flash_mla",
    "mXqa": "xqa",
    "mFmhaV2": "fmha_v2",
    "mMmha": "mmha",
    "mUnfused": "unfused",
}

PRIMS_TS = "prims_ts"
PRIMS_TS_BLOCK_SPARSE = "prims_ts_block_sparse"
PRIMS_TS_SPARSE_MLA = "prims_ts_sparse_mla"
SAMPLING_SHARED_PREFIX = "sampling_shared_prefix"
PRIMS_TS_DSA_SPARSE_MLA = "prims_ts_dsa_sparse_mla"
NATIVE_LIBS = registry.FMHA_LIB_GROUPS["fallback"]


def _enabled_names() -> tuple[str, ...]:
    classes = registry.get_enabled_fmha_lib_classes()
    names_by_class = {cls: name for name, cls in registry.FMHA_LIBS.items()}
    return tuple(names_by_class[cls] for cls in classes)


def test_prims_ts_precedes_trtllm_gen_in_default_order() -> None:
    names = registry.DEFAULT_FMHA_LIBS
    assert names.index("triton_custom_mask") < names.index(PRIMS_TS)
    assert names.index(PRIMS_TS) < names.index("cute_dsl_mla")
    assert names.index(PRIMS_TS) < names.index("flashinfer_trtllm_gen")
    assert names.index(PRIMS_TS_SPARSE_MLA) < names.index("flashinfer_trtllm_gen")
    assert names.index(PRIMS_TS_SPARSE_MLA) < names.index("trtllm_gen")


def test_default_fmha_libs_include_prims_ts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TLLM_FMHA_LIBS", raising=False)

    assert PRIMS_TS in registry.DEFAULT_FMHA_LIBS
    assert PRIMS_TS_SPARSE_MLA in registry.DEFAULT_FMHA_LIBS
    assert PRIMS_TS_BLOCK_SPARSE in registry.DEFAULT_FMHA_LIBS
    assert set(registry.DEFAULT_FMHA_LIBS) <= set(registry.FMHA_LIBS)
    assert _enabled_names() == registry.DEFAULT_FMHA_LIBS


def test_dsa_sparse_mla_is_registered_by_default() -> None:
    assert PRIMS_TS_DSA_SPARSE_MLA in registry.FMHA_LIBS
    assert PRIMS_TS_DSA_SPARSE_MLA in registry.DEFAULT_FMHA_LIBS


@pytest.mark.cpu_only
def test_qwen_flags_extend_only_dense_qwen_layer_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    optional = (SAMPLING_SHARED_PREFIX, "flash_attn4_generation", "beam_shared_prefix")
    flags = [f"TLLM_QWEN_ENABLE_{name.upper()}" for name in optional]
    for flag in flags:
        monkeypatch.delenv(flag, raising=False)
    monkeypatch.delenv("TLLM_FMHA_LIBS", raising=False)

    def config(
        kind: str,
        backend: str = "TRTLLM",
        architecture: str = "",
        *,
        sparse: bool = False,
        num_experts: int = 0,
    ) -> ModelConfig:
        return cast(
            ModelConfig,
            SimpleNamespace(
                pretrained_config=SimpleNamespace(
                    model_type=kind, architectures=[architecture], num_experts=num_experts
                ),
                attn_backend=backend,
                sparse_attention_config=SimpleNamespace() if sparse else None,
                spec_config=None,
            ),
        )

    qwen = config("qwen3")
    gqa = [
        "gqa_kv_replica_fused",
        "gqa_kv_replica",
        "gqa_split_kv",
        "gqa_segmented",
        "gqa_decode",
    ]
    base: list[str | registry.FmhaCls] = [PRIMS_TS, *gqa, "flashinfer_trtllm_gen", "fallback"]
    assert qwen_fmha_libs(qwen) is None
    assert qwen_fmha_libs(qwen, base) is base
    assert not set(optional).intersection(_enabled_names())
    for flag, name in zip(flags, optional):
        monkeypatch.setenv(flag, "1")
        candidates = qwen_fmha_libs(qwen)
        assert candidates is not None
        assert [lib for lib in candidates if lib != name] == list(registry.DEFAULT_FMHA_LIBS)
        assert candidates[candidates.index(name) - 1] == (
            "flashinfer_trtllm_gen" if name == "beam_shared_prefix" else PRIMS_TS_DSA_SPARSE_MLA
        )
        monkeypatch.delenv(flag)

    for flag in flags:
        monkeypatch.setenv(flag, "1")
    expected = [PRIMS_TS, *optional[:2], *gqa, "flashinfer_trtllm_gen", optional[2], "fallback"]
    for kind in ("qwen2", "qwen3", "qwen3_5_text"):
        assert qwen_fmha_libs(config(kind), base) == expected
    assert qwen_fmha_libs(config("qwen3_next", architecture="Qwen3_5ForCausalLM"), base) == expected
    assert qwen_fmha_libs(config("qwen3_5_text", num_experts=8), base) is base
    for kind in ("llama", "qwen3_moe", "qwen3_5_moe_text", "qwen3_next"):
        assert qwen_fmha_libs(config(kind)) is None
    assert qwen_fmha_libs(config("qwen3", "FLASHINFER")) is None
    assert qwen_fmha_libs(config("qwen3", sparse=True)) is None
    assert all(lib not in base for lib in optional)
    assert not set(optional).intersection(_enabled_names())

    candidates = qwen_fmha_libs(qwen)
    assert candidates is not None
    sparse_end = candidates.index(PRIMS_TS_DSA_SPARSE_MLA) + 1
    native_start = candidates.index(NATIVE_LIBS[0])
    assert candidates[sparse_end : sparse_end + 2] == list(optional[:2])
    assert candidates[native_start - 2 : native_start] == [
        "flashinfer_trtllm_gen",
        "beam_shared_prefix",
    ]
    monkeypatch.setenv("TLLM_FMHA_LIBS", "-sampling_shared_prefix")
    assert registry.get_enabled_fmha_lib_classes(
        candidates
    ) == registry.get_enabled_fmha_lib_classes(
        [lib for lib in candidates if lib != SAMPLING_SHARED_PREFIX], use_fmha_libs_env=False
    )
    monkeypatch.setenv("TLLM_FMHA_LIBS", "fallback")
    assert registry.get_enabled_fmha_lib_classes(candidates) == [
        registry.FMHA_LIBS[name] for name in NATIVE_LIBS
    ]


@pytest.mark.cpu_only
def test_eagle3_draft_gets_only_fa4_from_a_dense_qwen_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.models import modeling_speculative
    from tensorrt_llm._torch.models.modeling_qwen import QwenModel
    from tensorrt_llm._torch.models.modeling_qwen3 import Qwen3Model
    from tensorrt_llm._torch.models.modeling_qwen3_next import Qwen3NextModel
    from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode

    target = SimpleNamespace(
        spec_config=SimpleNamespace(
            spec_dec_mode=SpeculativeDecodingMode.EAGLE3_ONE_MODEL, eagle3_model_arch="llama3"
        ),
        pretrained_config=SimpleNamespace(model_type="qwen3", num_hidden_layers=36),
        attn_backend="TRTLLM",
        sparse_attention_config=None,
    )
    draft = SimpleNamespace(
        pretrained_config=SimpleNamespace(model_type="llama"),
        attn_backend="TRTLLM",
        sparse_attention_config=None,
    )

    def capture(
        config: SimpleNamespace,
        start_layer_idx: int,
        *,
        fmha_libs: list[str | registry.FmhaCls] | None,
    ) -> list[str | registry.FmhaCls] | None:
        assert config is draft and start_layer_idx == 36
        return fmha_libs

    monkeypatch.setattr(modeling_speculative, "Eagle3ForCausalLM", capture)

    def build(model: object) -> list[str | registry.FmhaCls] | None:
        return modeling_speculative._build_eagle3_one_model_draft(target, draft, None, model)

    monkeypatch.setenv("TLLM_QWEN_ENABLE_BEAM_SHARED_PREFIX", "1")
    monkeypatch.setenv("TLLM_QWEN_ENABLE_SAMPLING_SHARED_PREFIX", "1")
    monkeypatch.delenv("TLLM_QWEN_ENABLE_FLASH_ATTN4_GENERATION", raising=False)
    monkeypatch.delenv("TLLM_FLASH_ATTN4_GENERATION_DRAFT", raising=False)
    assert build(Qwen3Model) is None
    monkeypatch.setenv("TLLM_QWEN_ENABLE_FLASH_ATTN4_GENERATION", "1")
    target_libs = qwen_fmha_libs(cast(ModelConfig, target))
    assert target_libs is not None
    assert SAMPLING_SHARED_PREFIX in target_libs and "beam_shared_prefix" not in target_libs
    expected = [lib for lib in target_libs if lib != SAMPLING_SHARED_PREFIX]
    for core, model_type in (
        (QwenModel, "qwen2"),
        (Qwen3Model, "qwen3"),
        (Qwen3NextModel, "qwen3_5_text"),
    ):
        target.pretrained_config.model_type = model_type
        assert build(core) == expected
    assert build(object()) is None
    target.pretrained_config.model_type = "qwen3_5_moe_text"
    assert build(Qwen3NextModel) is None
    target.pretrained_config.model_type = "qwen3"
    monkeypatch.setenv("TLLM_FLASH_ATTN4_GENERATION_DRAFT", "0")
    assert build(Qwen3Model) is None
    assert qwen_fmha_libs(cast(ModelConfig, target)) == target_libs
    monkeypatch.setenv("TLLM_FLASH_ATTN4_GENERATION_DRAFT", "1")
    draft.attn_backend = "FLASHINFER"
    assert build(Qwen3Model) is None
    draft.attn_backend = "TRTLLM"
    draft.sparse_attention_config = SimpleNamespace()
    assert build(Qwen3Model) is None
    draft.sparse_attention_config = None
    draft.pretrained_config.kv_lora_rank = 512
    assert build(Qwen3Model) is None


def test_only_the_block_sparse_fmha_declares_block_sparse_support() -> None:
    assert Fmha.supports_block_sparse_inputs is False
    for name, fmha_cls in registry.FMHA_LIBS.items():
        assert fmha_cls.supports_block_sparse_inputs is (name == PRIMS_TS_BLOCK_SPARSE), name


@pytest.mark.parametrize("value", ["", "   ", ", ,"])
def test_empty_fmha_lib_env_uses_default(
    monkeypatch: pytest.MonkeyPatch,
    value: str,
) -> None:
    monkeypatch.setenv("TLLM_FMHA_LIBS", value)

    assert _enabled_names() == registry.DEFAULT_FMHA_LIBS


def test_exact_fmha_lib_env_preserves_order_and_deduplicates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    other_name = "unfused"
    monkeypatch.setenv("TLLM_FMHA_LIBS", f" {other_name}, {PRIMS_TS}, {other_name} ")

    assert _enabled_names() == (other_name, PRIMS_TS)


@pytest.mark.cpu_only
@pytest.mark.parametrize("value", [" + prims_ts ", "-fallback, +mmha", "prims_ts,+fallback"])
def test_fmha_additions_are_rejected(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("TLLM_FMHA_LIBS", value)
    monkeypatch.setenv("TLLM_FMHA_ENABLE_PRIMS_TS_EXTRA", "1")
    for read in (registry.get_enabled_fmha_lib_classes, registry.dense_prims_ts_requested):
        with pytest.raises(ValueError, match=r"TLLM_FMHA_LIBS no longer accepts \+name"):
            read()
    assert registry.get_enabled_fmha_lib_classes(["unfused"], use_fmha_libs_env=False) == [
        UnfusedFmha
    ]


def test_delta_fmha_lib_env_removes_default_library(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TLLM_FMHA_LIBS", f"-{PRIMS_TS}")

    assert _enabled_names() == tuple(
        name for name in registry.DEFAULT_FMHA_LIBS if name != PRIMS_TS
    )


def test_mixed_exact_and_delta_fmha_lib_env_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TLLM_FMHA_LIBS", f"{PRIMS_TS},-{PRIMS_TS}")

    with pytest.raises(ValueError, match="either an exact comma-separated list"):
        registry.get_enabled_fmha_lib_classes()


def test_unknown_fmha_lib_env_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    unknown_name = "unknown"
    while unknown_name in registry.FMHA_LIBS:
        unknown_name += "_"
    monkeypatch.setenv("TLLM_FMHA_LIBS", f"{PRIMS_TS},{unknown_name}")

    with pytest.raises(ValueError, match=f"Unknown FMHA library '{unknown_name}'"):
        registry.get_enabled_fmha_lib_classes()


def test_empty_delta_fmha_lib_env_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TLLM_FMHA_LIBS", "-")

    with pytest.raises(ValueError, match="Invalid empty FMHA library entry"):
        registry.get_enabled_fmha_lib_classes()


def test_fallback_group_names_the_native_libraries(monkeypatch: pytest.MonkeyPatch) -> None:
    native = registry.FMHA_LIB_GROUPS["fallback"]
    monkeypatch.setenv("TLLM_FMHA_LIBS", f"{PRIMS_TS},fallback")
    assert _enabled_names() == (PRIMS_TS, *native)

    monkeypatch.setenv("TLLM_FMHA_LIBS", "-fallback")
    assert not set(_enabled_names()) & set(native)


@pytest.mark.parametrize("is_mla", [False, True], ids=["mha", "mla"])
@pytest.mark.parametrize("is_gen", [False, True], ids=["context", "generation"])
def test_registry_order_matches_native_priority(is_mla: bool, is_gen: bool) -> None:
    from tensorrt_llm._torch.attention.backends.fmha.fmha_v2 import FmhaV2Fmha

    def serving(libraries):
        # fmha_v2 serves no MHA generation, so its position there is free.
        return [
            lib
            for lib in libraries
            if lib.serves(is_mla, is_gen) and not (lib is FmhaV2Fmha and is_gen and not is_mla)
        ]

    variant = "MLA" if is_mla else "MHA"
    source = (_ROOT / "cpp/tensorrt_llm/thop/attentionVariant.h").read_text()
    match = re.search(
        rf"std::array<PhasedFmha<{variant}>\*, \d+> fmhas\(\) const\s*\{{\s*return \{{([^}}]*)\}};",
        source,
    )
    assert match, f"No {variant} fmhas() in attentionVariant.h"
    members = re.findall(r"(m\w+)\.get\(\)", match.group(1))
    native_priority = [registry.FMHA_LIBS[_NATIVE_MEMBERS[member]] for member in members]
    registry_order = [registry.FMHA_LIBS[name] for name in registry.FMHA_LIB_GROUPS["fallback"]]
    assert serving(registry_order) == serving(native_priority)


class _LocalFmha(Fmha):
    pass


@pytest.mark.parametrize(
    ("fmha_libs", "env", "expected"),
    [
        ([PRIMS_TS_SPARSE_MLA, UnfusedFmha, "fallback"], "-fallback", [PRIMS_TS_SPARSE_MLA]),
        (["fallback", PRIMS_TS], f"-{PRIMS_TS},-{PRIMS_TS}", list(NATIVE_LIBS)),
        # An exact list replaces all configured candidates, including an unnamed class.
        ([_LocalFmha, PRIMS_TS_SPARSE_MLA], f"{PRIMS_TS},fallback", [PRIMS_TS, *NATIVE_LIBS]),
    ],
    ids=["exclude_group", "repeat_exclusion", "exact_override"],
)
def test_fmha_lib_env_overrides_candidates(
    monkeypatch: pytest.MonkeyPatch,
    fmha_libs: list[str | registry.FmhaCls] | None,
    env: str,
    expected: list[str],
) -> None:
    monkeypatch.setenv("TLLM_FMHA_LIBS", env)

    assert registry.get_enabled_fmha_lib_classes(fmha_libs) == [
        registry.FMHA_LIBS[name] for name in expected
    ]


def test_explicit_list_can_disable_fmha_lib_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TLLM_FMHA_LIBS", "invalid")

    assert registry.get_enabled_fmha_lib_classes(["fallback"], use_fmha_libs_env=False) == [
        registry.FMHA_LIBS[name] for name in NATIVE_LIBS
    ]
    assert registry.get_enabled_fmha_lib_classes([], use_fmha_libs_env=False) == []


def test_initialized_libraries_supply_step_planners_and_stats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(registry, "INITIALIZED_FMHA_LIBS", set())
    monkeypatch.setenv("TLLM_FMHA_LIBS", f"{SAMPLING_SHARED_PREFIX},fallback")
    assert not registry.is_fmha_lib_enabled(SAMPLING_SHARED_PREFIX)
    assert registry.step_planning_fmha_lib_classes() == ()
    assert registry.step_stats_fmha_lib_classes() == ()

    shared_prefix = registry.FMHA_LIBS[SAMPLING_SHARED_PREFIX]
    registry.INITIALIZED_FMHA_LIBS.update(
        (shared_prefix, registry.FMHA_LIBS["flash_attn4_generation"])
    )
    assert registry.is_fmha_lib_enabled(SAMPLING_SHARED_PREFIX)
    assert registry.step_planning_fmha_lib_classes() == (shared_prefix,)
    assert registry.step_stats_fmha_lib_classes() == (shared_prefix,)
    registry.INITIALIZED_FMHA_LIBS.clear()
    assert registry.step_planning_fmha_lib_classes() == ()
    assert registry.step_stats_fmha_lib_classes() == ()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_prepare_refreshes_the_plan_for_an_explicit_fmha_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _AnonymousPlanner(FakeFmha):
        def __init__(self, attn: TrtllmAttention) -> None:
            super().__init__(attn, "anonymous", [])

        @classmethod
        def plan_step(cls, metadata: TrtllmAttentionMetadata) -> None:
            metadata.fmha_plan_caches["anonymous"] = int(metadata.kv_lens_runtime[0].item())

    monkeypatch.setattr(registry, "INITIALIZED_FMHA_LIBS", set())
    monkeypatch.setenv("TLLM_FMHA_LIBS", "unfused")
    with native_batch(torch.float16, num_contexts=0, num_generations=1) as (layer, metadata, _):
        assert metadata.support_steady_gen_step()
        attention = create_attention(
            "TRTLLM",
            layer_idx=0,
            num_heads=layer.num_heads,
            num_kv_heads=layer.num_kv_heads,
            head_dim=layer.head_dim,
            fmha_libs=[_AnonymousPlanner],
            use_fmha_libs_env=False,
        )
        assert isinstance(attention, TrtllmAttention)
        assert not metadata.support_steady_gen_step()

        metadata.prepare()
        assert metadata.fmha_plan_caches["anonymous"] == 9

        metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[9])
        metadata.prepare()
        assert metadata.fmha_plan_caches["anonymous"] == 10


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("deferred_init", [False, True])
def test_create_attention_keeps_explicit_fmha_configuration(
    monkeypatch: pytest.MonkeyPatch, deferred_init: bool
) -> None:
    class _AnonymousFmha(FakeFmha):
        def __init__(self, attn: TrtllmAttention) -> None:
            super().__init__(attn, "anonymous", [])

    monkeypatch.setenv("TLLM_FMHA_LIBS", "prims_ts")
    attn = create_attention(
        "TRTLLM",
        layer_idx=0,
        num_heads=8,
        num_kv_heads=2,
        head_dim=128,
        fmha_libs=[_AnonymousFmha, "unfused"],
        use_fmha_libs_env=False,
        skip_create_weights_in_init=deferred_init,
    )
    assert isinstance(attn, TrtllmAttention)
    if deferred_init:
        assert attn._fmha_manager is None
        attn.update_quant_config(None)

    first_manager = attn._fmha_manager
    assert first_manager is not None
    assert [type(lib) for lib in first_manager.fmha_libs] == [_AnonymousFmha, UnfusedFmha]
    first_anonymous = first_manager.fmha_libs[0]

    attn.update_quant_config(QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8))

    rebuilt_manager = attn._fmha_manager
    assert rebuilt_manager is not None
    assert rebuilt_manager is not first_manager
    assert [type(lib) for lib in rebuilt_manager.fmha_libs] == [_AnonymousFmha, UnfusedFmha]
    anonymous = rebuilt_manager.fmha_libs[0]
    assert anonymous.attn is attn
    assert anonymous is not first_anonymous
