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

from .beam_shared_prefix import BeamSharedPrefixFmha  # noqa: F401
from .combined import CombinedFmha
from .cute_dsl_mla import CuteDslMlaFmha
from .fallback import NATIVE_FMHA_LIBS, FallbackFmha
from .flash_attn4_generation import FlashAttn4GenerationFmha  # noqa: F401
from .flash_mla import FlashMlaFmha
from .flashinfer_sparse_mla import FlashInferSparseMlaFmha
from .fmha_v2 import FmhaV2Fmha
from .fp4_mla import Fp4MlaFmha
from .global_selector import (
    BUILTIN_FMHA_PERF_TABLES_DIR,
    FMHA_GLOBAL_BATCH_SIZE_BUCKETS,
    FMHA_GLOBAL_CACHE_PATH_ENV,
    FMHA_GLOBAL_CACHE_SCHEMA_VERSION,
    FMHA_GLOBAL_KV_LEN_BUCKETS,
    FMHA_GLOBAL_SELECTOR_ENV,
    FMHA_PERF_TABLE_PATH_ENV,
    FMHA_PERF_TABLE_SCHEMA_VERSION,
    BackendPerfTable,
    FmhaGlobalDecision,
    FmhaLatencyCache,
    FmhaPerfTableStore,
    FmhaProfileKey,
    FmhaStaticSignature,
    GlobalFmhaSelector,
    LatencyPrediction,
    default_env_fingerprint,
    default_perf_tables_dir,
    normalize_batch_size_bucket,
    normalize_kv_len_bucket,
)
from .gqa_decode import GqaDecodeFmha
from .interface import Fmha, FmhaCompileCost, FmhaPhase
from .mmha import MmhaFmha
from .msa_decode import MsaDecodeFmha
from .msa_prefill import MsaPrefillFmha
from .phased import FmhaParams, PhasedFmha
from .prims_ts import PrimsTSFmha
from .prims_ts_block_sparse import PrimsTSBlockSparseFmha  # noqa: F401
from .prims_ts_dsa_sparse_mla import PrimsTSDsaSparseMlaFmha  # noqa: F401
from .prims_ts_sparse_mla import PrimsTSSparseMlaFmha
from .registry import (
    DEFAULT_FMHA_LIBS,
    FMHA_LIB_GROUPS,
    FMHA_LIBS,
    FmhaCls,
    fmha_lib,
    get_enabled_fmha_lib_classes,
)
from .sampling_shared_prefix import SamplingSharedPrefixFmha  # noqa: F401
from .selection import (
    FMHA_BYPASS_PERF_GATE_ENV,
    FMHA_SELECTION_SCHEMA_VERSION,
    FmhaRuleCondition,
    FmhaSelectionContext,
    FmhaSelectionPolicy,
    FmhaSelectionRule,
    FmhaSelectionTrace,
    FmhaSelector,
    bypass_fmha_perf_gates,
    expand_fmha_lib_names,
    fmha_lib_name,
    is_fmha_perf_gate_bypassed,
)
from .triton_custom_mask import TritonCustomMaskFmha
from .trtllm_gen import TrtllmGenFmha
from .unfused import UnfusedFmha
from .xqa import XqaFmha

__all__ = [
    "BUILTIN_FMHA_PERF_TABLES_DIR",
    "BackendPerfTable",
    "CombinedFmha",
    "CuteDslMlaFmha",
    "DEFAULT_FMHA_LIBS",
    "FMHA_BYPASS_PERF_GATE_ENV",
    "FMHA_GLOBAL_BATCH_SIZE_BUCKETS",
    "FMHA_GLOBAL_CACHE_PATH_ENV",
    "FMHA_GLOBAL_CACHE_SCHEMA_VERSION",
    "FMHA_GLOBAL_KV_LEN_BUCKETS",
    "FMHA_GLOBAL_SELECTOR_ENV",
    "FMHA_LIBS",
    "FMHA_LIB_GROUPS",
    "FMHA_PERF_TABLE_PATH_ENV",
    "FMHA_PERF_TABLE_SCHEMA_VERSION",
    "FMHA_SELECTION_SCHEMA_VERSION",
    "FallbackFmha",
    "FlashInferSparseMlaFmha",
    "FlashMlaFmha",
    "Fmha",
    "FmhaCls",
    "FmhaCompileCost",
    "FmhaGlobalDecision",
    "FmhaLatencyCache",
    "FmhaParams",
    "FmhaPerfTableStore",
    "FmhaPhase",
    "FmhaProfileKey",
    "FmhaRuleCondition",
    "FmhaSelectionContext",
    "FmhaSelectionPolicy",
    "FmhaSelectionRule",
    "FmhaSelectionTrace",
    "FmhaSelector",
    "FmhaStaticSignature",
    "FmhaV2Fmha",
    "Fp4MlaFmha",
    "GlobalFmhaSelector",
    "GqaDecodeFmha",
    "LatencyPrediction",
    "MmhaFmha",
    "MsaDecodeFmha",
    "MsaPrefillFmha",
    "NATIVE_FMHA_LIBS",
    "PhasedFmha",
    "PrimsTSFmha",
    "PrimsTSSparseMlaFmha",
    "TritonCustomMaskFmha",
    "TrtllmGenFmha",
    "UnfusedFmha",
    "XqaFmha",
    "bypass_fmha_perf_gates",
    "default_env_fingerprint",
    "default_perf_tables_dir",
    "expand_fmha_lib_names",
    "fmha_lib",
    "fmha_lib_name",
    "get_enabled_fmha_lib_classes",
    "is_fmha_perf_gate_bypassed",
    "normalize_batch_size_bucket",
    "normalize_kv_len_bucket",
]
