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
"""SM103 chunkwise GDP prefill ops (native DV=64 CuTe-DSL and FlashInfer fallback)."""

from . import gdp_prefill_cutedsl_dv64, gdp_prefill_fused_io, gdp_prefill_stage2_prefix_scan
from .gdp_prefill_cutedsl_dv64 import (
    CUTEDSL_DV64_BT,
    CUTEDSL_DV64_DK,
    CUTEDSL_DV64_DV,
    CUTEDSL_DV64_STAGE1_CTAS_PER_SM,
    CUTEDSL_DV64_SUPPORTED_BV,
    CutdslDv64ChunkPlan,
    build_cutedsl_dv64_chunk_plan,
    can_use_sm103_gdp_cutedsl_dv64,
    choose_cutedsl_dv64_stage1_grid,
    choose_cutedsl_dv64_stage2_bv,
    clear_cutedsl_dv64_caches,
    gdp_prefill_cutedsl_dv64_cpu_ref,
    is_sm103_gdp_cutedsl_dv64_available,
    prepare_cutedsl_dv64_chunk_plan,
    run_gdp_prefill_cutedsl_dv64,
    sm103_gdp_cutedsl_dv64_enabled,
)
from .gdp_prefill_fused_io import (
    can_use_sm103_gdp_fused_stage3_epilogue,
    clear_gdp_fused_io_caches,
    gdp_fused_stage3_epilogue_cpu_ref,
    is_sm103_gdp_fused_io_available,
    run_gdp_fused_stage3_epilogue,
    sm103_ctx_gdp_fused_io_enabled,
    sm103_ctx_gdp_fused_stage3_enabled,
)
from .gdp_prefill_stage2_prefix_scan import (
    CUTEDSL_DV64_Q_ROWS_V2,
    CutdslDv64SegmentPlan,
    CutdslDv64V2Workspace,
    build_stage2_v2_segment_tables,
    choose_stage2_v2_segments,
    clear_stage2_v2_caches,
    gdp_prefill_stage1_v2_stage2_prefix_scan_cpu_ref,
    prepare_stage2_v2_segment_plan,
    run_gdp_prefill_cutedsl_dv64_v2,
    sm103_ctx_gdp_stage1_v2_enabled,
    sm103_ctx_gdp_stage2_v2_enabled,
)

__all__ = [
    "CUTEDSL_DV64_BT",
    "CUTEDSL_DV64_DK",
    "CUTEDSL_DV64_DV",
    "CUTEDSL_DV64_Q_ROWS_V2",
    "CUTEDSL_DV64_STAGE1_CTAS_PER_SM",
    "CUTEDSL_DV64_SUPPORTED_BV",
    "CutdslDv64ChunkPlan",
    "CutdslDv64SegmentPlan",
    "CutdslDv64V2Workspace",
    "build_cutedsl_dv64_chunk_plan",
    "build_stage2_v2_segment_tables",
    "can_use_sm103_gdp_cutedsl_dv64",
    "can_use_sm103_gdp_fused_stage3_epilogue",
    "choose_cutedsl_dv64_stage1_grid",
    "choose_cutedsl_dv64_stage2_bv",
    "choose_stage2_v2_segments",
    "clear_cutedsl_dv64_caches",
    "clear_gdp_fused_io_caches",
    "clear_stage2_v2_caches",
    "gdp_fused_stage3_epilogue_cpu_ref",
    "gdp_prefill_cutedsl_dv64",
    "gdp_prefill_cutedsl_dv64_cpu_ref",
    "gdp_prefill_fused_io",
    "gdp_prefill_stage1_v2_stage2_prefix_scan_cpu_ref",
    "gdp_prefill_stage2_prefix_scan",
    "is_sm103_gdp_cutedsl_dv64_available",
    "is_sm103_gdp_fused_io_available",
    "prepare_cutedsl_dv64_chunk_plan",
    "prepare_stage2_v2_segment_plan",
    "run_gdp_fused_stage3_epilogue",
    "run_gdp_prefill_cutedsl_dv64",
    "run_gdp_prefill_cutedsl_dv64_v2",
    "sm103_ctx_gdp_fused_io_enabled",
    "sm103_ctx_gdp_fused_stage3_enabled",
    "sm103_ctx_gdp_stage1_v2_enabled",
    "sm103_ctx_gdp_stage2_v2_enabled",
    "sm103_gdp_cutedsl_dv64_enabled",
]
