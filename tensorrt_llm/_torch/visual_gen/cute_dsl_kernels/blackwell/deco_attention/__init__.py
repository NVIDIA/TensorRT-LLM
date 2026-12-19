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
"""DeCo-Attention kernels in CuTe DSL: NVFP4 or MXFP8 QK with FP8 PV on B200, GB300 and Rubin, NVFP4 QK with NVFP4 PV
or FP8 PV on RTX PRO 6000 (README.md)."""

from .api import (
    TENSOR_ALIGNMENT,
    attention,
    max_comp_channels,
    min_seq_len,
    prepare,
    pv_formats,
    qk_formats,
    rescale_thresholds,
    token_rows,
    workspace_size,
)
from .constants import PAGE_SIZES
from .inputs import (
    basis_inputs,
    capture_graph,
    modality_grams,
    modality_grams_and_k_mean,
    modality_k_mean,
    rank_pair,
    sample_count,
    sample_rows,
    smoothing_basis_inputs,
)
from .paged import paged_workspace_size, prepare_paged
from .target import default_rank

__all__ = [
    "PAGE_SIZES",
    "TENSOR_ALIGNMENT",
    "attention",
    "basis_inputs",
    "capture_graph",
    "default_rank",
    "max_comp_channels",
    "min_seq_len",
    "modality_grams",
    "modality_grams_and_k_mean",
    "modality_k_mean",
    "paged_workspace_size",
    "prepare",
    "prepare_paged",
    "pv_formats",
    "qk_formats",
    "rank_pair",
    "rescale_thresholds",
    "sample_count",
    "sample_rows",
    "smoothing_basis_inputs",
    "token_rows",
    "workspace_size",
]
