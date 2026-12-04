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

import pytest

from tensorrt_llm._torch.attention.backends.fmha import registry
from tensorrt_llm._torch.attention.backends.fmha.interface import Fmha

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


def _canonical_names() -> tuple[str, ...]:
    return tuple(registry.FMHA_LIBS)


def _enabled_names() -> tuple[str, ...]:
    classes = registry.get_enabled_fmha_lib_classes()
    names_by_class = {cls: name for name, cls in registry.FMHA_LIBS.items()}
    return tuple(names_by_class[cls] for cls in classes)


def test_prims_ts_precedes_trtllm_gen_in_canonical_order() -> None:
    names = _canonical_names()
    assert names.index("triton_custom_mask") < names.index(PRIMS_TS)
    assert names.index(PRIMS_TS) < names.index("cute_dsl_mla")
    assert names.index(PRIMS_TS) < names.index("trtllm_gen")
    assert names.index(PRIMS_TS_SPARSE_MLA) < names.index("trtllm_gen")


def test_default_fmha_libs_include_prims_ts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TLLM_FMHA_LIBS", raising=False)

    assert PRIMS_TS in registry.DEFAULT_FMHA_LIBS
    assert PRIMS_TS_SPARSE_MLA in registry.DEFAULT_FMHA_LIBS
    assert PRIMS_TS_BLOCK_SPARSE in registry.DEFAULT_FMHA_LIBS
    assert set(registry.DEFAULT_FMHA_LIBS) <= set(registry.FMHA_LIBS)
    assert _enabled_names() == registry.DEFAULT_FMHA_LIBS


def test_sampling_shared_prefix_is_opt_in_and_precedes_the_native_libraries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TLLM_FMHA_LIBS", raising=False)
    assert SAMPLING_SHARED_PREFIX not in registry.DEFAULT_FMHA_LIBS
    assert not registry.is_fmha_lib_enabled(SAMPLING_SHARED_PREFIX)

    names = _canonical_names()
    assert names.index(SAMPLING_SHARED_PREFIX) < names.index("trtllm_gen")

    monkeypatch.setenv("TLLM_FMHA_LIBS", f"+{SAMPLING_SHARED_PREFIX}")
    assert registry.is_fmha_lib_enabled(SAMPLING_SHARED_PREFIX)
    enabled = _enabled_names()
    assert SAMPLING_SHARED_PREFIX in enabled
    assert enabled.index(SAMPLING_SHARED_PREFIX) < enabled.index("trtllm_gen")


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
    other_name = next(name for name in reversed(_canonical_names()) if name != PRIMS_TS)
    monkeypatch.setenv("TLLM_FMHA_LIBS", f" {other_name}, {PRIMS_TS}, {other_name} ")

    assert _enabled_names() == (other_name, PRIMS_TS)


def test_delta_fmha_lib_env_keeps_prims_ts_in_canonical_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TLLM_FMHA_LIBS", f"+{PRIMS_TS}")

    expected_names = set(registry.DEFAULT_FMHA_LIBS) | {PRIMS_TS}
    assert _enabled_names() == tuple(name for name in _canonical_names() if name in expected_names)


def test_delta_fmha_lib_env_removes_default_library(monkeypatch: pytest.MonkeyPatch) -> None:
    removed_name = PRIMS_TS
    monkeypatch.setenv("TLLM_FMHA_LIBS", f"-{removed_name}")

    expected_names = set(registry.DEFAULT_FMHA_LIBS) - {removed_name}
    assert _enabled_names() == tuple(name for name in _canonical_names() if name in expected_names)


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


@pytest.mark.parametrize(
    "value", ["flashinfer_trtllm_gen", "-flashinfer_trtllm_gen", "+flashinfer_trtllm_gen"]
)
def test_removed_flashinfer_trtllm_gen_env_names_trtllm_gen(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("TLLM_FMHA_LIBS", value)

    with pytest.raises(ValueError, match="was removed.*run on 'trtllm_gen'"):
        registry.get_enabled_fmha_lib_classes()


def test_empty_delta_fmha_lib_env_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TLLM_FMHA_LIBS", "+")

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


def test_beam_shared_prefix_is_opt_in_and_precedes_the_native_libraries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    beam = "beam_shared_prefix"
    monkeypatch.delenv("TLLM_FMHA_LIBS", raising=False)
    assert beam not in registry.DEFAULT_FMHA_LIBS
    assert beam not in _enabled_names()

    names = _canonical_names()
    assert names.index(beam) < names.index("trtllm_gen")

    monkeypatch.setenv("TLLM_FMHA_LIBS", f"+{beam}")
    enabled = _enabled_names()
    assert beam in enabled
    assert enabled.index(beam) < enabled.index("trtllm_gen")


def test_only_enabled_libraries_that_plan_steps_are_planned_and_report_counters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """prepare() runs ``plan_step`` of, and the executor reports ``step_stats`` of, the enabled
    libraries that define them; with the default libraries there are none, so steady decode steps
    stay available."""
    monkeypatch.delenv("TLLM_FMHA_LIBS", raising=False)
    assert registry.step_planning_fmha_lib_classes() == ()
    assert registry.step_stats_fmha_lib_classes() == ()

    shared_prefix = registry.FMHA_LIBS[SAMPLING_SHARED_PREFIX]
    monkeypatch.setenv("TLLM_FMHA_LIBS", f"+{SAMPLING_SHARED_PREFIX},+flash_attn4_generation")
    assert registry.step_planning_fmha_lib_classes() == (shared_prefix,)
    assert registry.step_stats_fmha_lib_classes() == (shared_prefix,)
    assert {name for name, cls in registry.FMHA_LIBS.items() if cls.plans_steps()} == {
        SAMPLING_SHARED_PREFIX
    }
