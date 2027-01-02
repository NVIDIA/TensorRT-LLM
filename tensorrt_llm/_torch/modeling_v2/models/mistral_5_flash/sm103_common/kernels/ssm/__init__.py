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
"""SM103 Gated Delta Product (GDP) decode, verify, and state promotion kernels."""

from .gdp_decode_dep_v4_vsplit import (
    SM103_DEP_GDP_V4_MIN_BH,
    can_use_dep_gdp_decode_v4,
    dep_gdp_decode_v4_enabled,
    dep_gdp_decode_v4_mode,
    dep_gdp_decode_v4_ref,
    launch_sm103_dep_gdp_decode_v4,
    resolve_dep_gdp_v4_variant,
    warmup_sm103_dep_gdp_decode_v4,
)
from .gdp_decode_fused import (
    GdpVerifyTrafficStats,
    can_use_fused_gdp_decode,
    choose_gdp_decode_vsplit_block_v,
    compute_gdp_verify_traffic_bytes,
    fused_gdp_decode_step,
    fused_gdp_verify_conv,
    gdp_compact_verify_enabled,
    gdp_decode_vsplit_enabled,
    gdp_decode_vsplit_ref,
    promote_gdp_compact_verify_states,
)
from .gdp_decode_tep_v2 import (
    SM103_TEP_GDP_V2_MAX_BH,
    can_use_sm103_tep_gdp_v2,
    choose_tep_gdp_v2_v_tile,
    launch_sm103_tep_gdp_v2,
    sm103_tep_gdp_v2_enabled,
    tep_gdp_v2_ref,
    warmup_sm103_tep_gdp_v2,
)
from .gdp_promote_v3_tma import (
    can_use_gdp_promote_v3_tma,
    choose_gdp_promote_v3_persistent_ctas,
    dep_gdp_promote_v3_enabled,
    gdp_promote_v3_tma_ref,
    launch_sm103_gdp_promote_v3_tma,
    resolve_gdp_promote_v3_ctas_per_sm,
    warmup_sm103_gdp_promote_v3_tma,
)

__all__ = [
    "GdpVerifyTrafficStats",
    "SM103_DEP_GDP_V4_MIN_BH",
    "SM103_TEP_GDP_V2_MAX_BH",
    "can_use_dep_gdp_decode_v4",
    "can_use_fused_gdp_decode",
    "can_use_gdp_promote_v3_tma",
    "can_use_sm103_tep_gdp_v2",
    "choose_gdp_decode_vsplit_block_v",
    "choose_gdp_promote_v3_persistent_ctas",
    "choose_tep_gdp_v2_v_tile",
    "compute_gdp_verify_traffic_bytes",
    "dep_gdp_decode_v4_enabled",
    "dep_gdp_decode_v4_mode",
    "dep_gdp_decode_v4_ref",
    "dep_gdp_promote_v3_enabled",
    "fused_gdp_decode_step",
    "fused_gdp_verify_conv",
    "gdp_compact_verify_enabled",
    "gdp_decode_vsplit_enabled",
    "gdp_decode_vsplit_ref",
    "gdp_promote_v3_tma_ref",
    "launch_sm103_dep_gdp_decode_v4",
    "launch_sm103_gdp_promote_v3_tma",
    "launch_sm103_tep_gdp_v2",
    "promote_gdp_compact_verify_states",
    "resolve_dep_gdp_v4_variant",
    "resolve_gdp_promote_v3_ctas_per_sm",
    "sm103_tep_gdp_v2_enabled",
    "tep_gdp_v2_ref",
    "warmup_sm103_dep_gdp_decode_v4",
    "warmup_sm103_gdp_promote_v3_tma",
    "warmup_sm103_tep_gdp_v2",
]
