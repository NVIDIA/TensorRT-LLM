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
"""SM103 TEP Lamport-finish fused 3-stream wide-residual + RMSNorm kernels for Mistral 5 Flash."""

from .wide_res_lamport import (
    CLUSTER_THRESHOLD_ROWS,
    MAX_FUSED_FINISH_ROWS,
    ML5_HIDDEN_SIZE,
    ML5_LATENT_SIZE,
    ML5_PACKED_WIDTH,
    lamport_wide_res_finish_reference,
    ml5_lamport_wide_res_finish,
    select_cluster_size,
)

__all__ = [
    "CLUSTER_THRESHOLD_ROWS",
    "MAX_FUSED_FINISH_ROWS",
    "ML5_HIDDEN_SIZE",
    "ML5_LATENT_SIZE",
    "ML5_PACKED_WIDTH",
    "lamport_wide_res_finish_reference",
    "ml5_lamport_wide_res_finish",
    "select_cluster_size",
]
