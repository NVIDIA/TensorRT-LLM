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

import functools
import os
from collections.abc import Sequence
from typing import TypeAlias

from .cute_dsl_mla import CuteDslMlaFmha
<<<<<<< HEAD
=======
from .fallback import FallbackFmha
from .flash_attn4_generation import FlashAttn4GenerationFmha
>>>>>>> origin/main
from .flashinfer_trtllm_gen import FlashInferTrtllmGenFmha
from .fp4_mla import Fp4MlaFmha
from .interface import Fmha
from .prims_ts import PrimsTSFmha
from .sampling_shared_prefix import SamplingSharedPrefixFmha
from .triton_custom_mask import TritonCustomMaskFmha

FmhaCls: TypeAlias = type[Fmha]


def init_fmha_libs() -> dict[str, "FmhaCls"]:
    """Build the ordered FMHA library registry.

    Backend classes are imported inside this factory rather than at module
    scope, so backends can import trtllm attention classes at module scope
    without an import cycle.
    """
    from .beam_shared_prefix import BeamSharedPrefixFmha
    from .flash_mla import FlashMlaFmha
    from .flashinfer_sparse_mla import FlashInferSparseMlaFmha
    from .fmha_v2 import FmhaV2Fmha
    from .gqa_decode import (
        GqaDecodeFmha,
        GqaKvReplicaFmha,
        GqaKvReplicaFusedFmha,
        GqaSegmentedFmha,
        GqaSplitKvFmha,
    )
    from .mmha import MmhaFmha
    from .msa_decode import MsaDecodeFmha
    from .msa_prefill import MsaPrefillFmha
    from .prims_ts_block_sparse import PrimsTSBlockSparseFmha
    from .prims_ts_dsa_sparse_mla import PrimsTSDsaSparseMlaFmha
    from .prims_ts_sparse_mla import PrimsTSSparseMlaFmha
    from .trtllm_gen import TrtllmGenFmha
    from .unfused import UnfusedFmha
    from .xqa import XqaFmha

    return {
        "fp4_mla": Fp4MlaFmha,
        "triton_custom_mask": TritonCustomMaskFmha,
        "prims_ts": PrimsTSFmha,
        "cute_dsl_mla": CuteDslMlaFmha,
        # A pair, not a priority: msa_decode serves a MiniMax-M3 MSA layer's
        # generation phase and msa_prefill its context phase, and neither will
        # take the other's.
        "msa_decode": MsaDecodeFmha,
        "msa_prefill": MsaPrefillFmha,
        "flashinfer_sparse_mla": FlashInferSparseMlaFmha,
        "prims_ts_block_sparse": PrimsTSBlockSparseFmha,
        # DeepSeek-V4 generation on the vendored PrimTS native sparse MLA
        # kernel. Enabled by default: it only reports itself available for
        # DeepSeek-V4 on SM100, so every other model and architecture never
        # sees it; everything else keeps the TRTLLM-Gen libraries below.
        "prims_ts_sparse_mla": PrimsTSSparseMlaFmha,
        # DSA generation on the PrimTS D576 sparse MLA kernel over NVFP4 KV records. It only
        # reports itself available for DSA layers whose cache uses the ``fp8rope`` NVFP4 layout,
        # and DSATrtllmAttention then hands it the records instead of gathered FP8 rows.
        "prims_ts_dsa_sparse_mla": PrimsTSDsaSparseMlaFmha,
        # Opt-in shared-prefix generation path (TLLM_FMHA_LIBS=+sampling_shared_prefix).
        # It must precede flashinfer_trtllm_gen, which takes every generation
        # batch it supports. It declines eager batches without a shared prefix
        # but serves every batch it plans when a CUDA graph is captured for it,
        # n = 1 requests included (each attended on its own).
        "sampling_shared_prefix": SamplingSharedPrefixFmha,
        # Opt-in FlashAttention-4 generation path on SM90 (TLLM_FMHA_LIBS=+flash_attn4_generation):
        # decode and linear speculative verification. After sampling_shared_prefix, which takes the
        # n-sample batches it plans.
        "flash_attn4_generation": FlashAttn4GenerationFmha,
        # GQA decode layers (GqaDecodeSetup) only: dedicated generation kernels in order of precedence, then
        # trtllm-gen with the module's KV append / deferred prologue.
        "gqa_kv_replica_fused": GqaKvReplicaFusedFmha,
        "gqa_kv_replica": GqaKvReplicaFmha,
        "gqa_split_kv": GqaSplitKvFmha,
        "gqa_segmented": GqaSegmentedFmha,
        "gqa_decode": GqaDecodeFmha,
        "flashinfer_trtllm_gen": FlashInferTrtllmGenFmha,
        # Opt-in wide-beam generation path (TLLM_FMHA_LIBS=+beam_shared_prefix);
        # takes generation-only beam-search batches ahead of the native libraries.
        "beam_shared_prefix": BeamSharedPrefixFmha,
        # The native attention op's libraries. One order serves MHA and MLA:
        # fmha_v2 serves no MHA generation and XQA no context phase.
        "trtllm_gen": TrtllmGenFmha,
        "flash_mla": FlashMlaFmha,
        "xqa": XqaFmha,
        "fmha_v2": FmhaV2Fmha,
        "mmha": MmhaFmha,
        "unfused": UnfusedFmha,
    }


FMHA_LIBS: dict[str, FmhaCls] = init_fmha_libs()
# Libraries left out of the default set and enabled explicitly through
# TLLM_FMHA_LIBS: beam_shared_prefix and sampling_shared_prefix are narrow-scope
# beam-search / n-sample paths; flash_attn4_generation is an SM90 generation path
# under evaluation.
_OPT_IN_FMHA_LIBS: frozenset[str] = frozenset(
    {"beam_shared_prefix", "sampling_shared_prefix", "flash_attn4_generation"}
)
DEFAULT_FMHA_LIBS: tuple[str, ...] = tuple(
    name for name in FMHA_LIBS if name not in _OPT_IN_FMHA_LIBS
)
# Names in TLLM_FMHA_LIBS that stand for several libraries.
FMHA_LIB_GROUPS: dict[str, tuple[str, ...]] = {
    "fallback": ("trtllm_gen", "flash_mla", "xqa", "fmha_v2", "mmha", "unfused"),
}


def _expand_fmha_lib_name(name: str) -> tuple[str, ...]:
    """The libraries one TLLM_FMHA_LIBS entry names: itself, or a group's members."""
    if name in FMHA_LIB_GROUPS:
        return FMHA_LIB_GROUPS[name]
    if name not in FMHA_LIBS:
        raise ValueError(f"Unknown FMHA library {name!r} in TLLM_FMHA_LIBS.")
    return (name,)


def _parse_fmha_libs_env() -> tuple[str, ...]:
    return _parse_fmha_libs_value(os.environ.get("TLLM_FMHA_LIBS"))


@functools.lru_cache(maxsize=8)
def _parse_fmha_libs_value(value: str | None) -> tuple[str, ...]:
    """Parse a ``TLLM_FMHA_LIBS`` value; cached because per-step host code queries it."""
    if value is None or not value.strip():
        return DEFAULT_FMHA_LIBS

    tokens = [token.strip() for token in value.split(",") if token.strip()]
    if not tokens:
        return DEFAULT_FMHA_LIBS

    has_delta_token = any(token[0] in "+-" for token in tokens)
    if has_delta_token and not all(token[0] in "+-" for token in tokens):
        raise ValueError(
            "TLLM_FMHA_LIBS must use either an exact comma-separated list "
            "or only +/- delta entries."
        )

    if has_delta_token:
        enabled_names = set(DEFAULT_FMHA_LIBS)
        for token in tokens:
            sign = token[0]
            name = token[1:].strip()
            if not name:
                raise ValueError(f"Invalid empty FMHA library entry in {value!r}.")
            members = _expand_fmha_lib_name(name)
            if sign == "+":
                enabled_names.update(members)
            else:
                enabled_names.difference_update(members)
        names = [name for name in FMHA_LIBS if name in enabled_names]
    else:
        names = []
        for token in tokens:
            for name in _expand_fmha_lib_name(token):
                if name not in names:
                    names.append(name)

    return tuple(names)


def get_enabled_fmha_lib_classes() -> list[FmhaCls]:
    return [FMHA_LIBS[name] for name in _parse_fmha_libs_env()]


def resolve_fmha_lib_classes(fmha_libs: Sequence[str | FmhaCls]) -> list[FmhaCls]:
    """The classes of an explicit library list, in its order; names follow TLLM_FMHA_LIBS."""
    classes: list[FmhaCls] = []
    for lib in fmha_libs:
        for fmha_cls in (
            (FMHA_LIBS[name] for name in _expand_fmha_lib_name(lib))
            if isinstance(lib, str)
            else (lib,)
        ):
            if fmha_cls not in classes:
                classes.append(fmha_cls)
    return classes


def is_fmha_lib_enabled(name: str) -> bool:
    """Whether ``TLLM_FMHA_LIBS`` enables the library registered as ``name``."""
    return name in _parse_fmha_libs_env()


@functools.lru_cache(maxsize=8)
def _step_planning_classes(names: tuple[str, ...]) -> tuple[FmhaCls, ...]:
    return tuple(FMHA_LIBS[name] for name in names if FMHA_LIBS[name].plans_steps())


@functools.lru_cache(maxsize=8)
def _step_stats_classes(names: tuple[str, ...]) -> tuple[FmhaCls, ...]:
    return tuple(FMHA_LIBS[name] for name in names if FMHA_LIBS[name].step_stats_field is not None)


def step_planning_fmha_lib_classes() -> tuple[FmhaCls, ...]:
    """Enabled libraries that plan every step (``Fmha.plan_step``); cached, prepare() calls it."""
    return _step_planning_classes(_parse_fmha_libs_env())


def step_stats_fmha_lib_classes() -> tuple[FmhaCls, ...]:
    """Enabled libraries that keep per-step counters (``Fmha.step_stats``)."""
    return _step_stats_classes(_parse_fmha_libs_env())


def fmha_step_stats(kv_cache_manager: object) -> dict[str, dict[str, int]] | None:
    """Cumulative per-step counters of the enabled libraries that keep them, for the steps attended
    on ``kv_cache_manager``'s cache, by iteration-stats record field; None when no such library is
    enabled. Cumulative, so a consumer that misses records still reads exact totals."""
    classes = step_stats_fmha_lib_classes()
    if not classes or kv_cache_manager is None:
        return None
    return {cls.step_stats_field: cls.step_stats(kv_cache_manager) for cls in classes}


def reset_fmha_step_stats(kv_cache_manager: object) -> None:
    """Zero the counters of ``kv_cache_manager`` (the executor drops its warmup steps)."""
    if kv_cache_manager is not None:
        for cls in step_stats_fmha_lib_classes():
            cls.reset_step_stats(kv_cache_manager)


__all__ = [
    "DEFAULT_FMHA_LIBS",
    "FMHA_LIB_GROUPS",
    "FMHA_LIBS",
    "FmhaCls",
    "fmha_step_stats",
    "get_enabled_fmha_lib_classes",
    "init_fmha_libs",
    "is_fmha_lib_enabled",
<<<<<<< HEAD
    "resolve_fmha_lib_classes",
=======
    "reset_fmha_step_stats",
    "step_planning_fmha_lib_classes",
    "step_stats_fmha_lib_classes",
>>>>>>> origin/main
]
