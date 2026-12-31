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

"""Row permutations for TRTLLM-Gen weight and scale operands."""

import torch

from tensorrt_llm.quantization.utils.fp4_utils import (
    get_reorder_rows_for_gated_act_gemm_row_indices,
    get_shuffle_matrix_a_row_indices,
    get_shuffle_matrix_sf_a_row_indices,
)


def trtllmgen_maybe_get_cached_w3_w1_permute_indices(
    dst_w3_w1_weight: torch.Tensor,
    cache_permute_indices: dict[tuple, torch.Tensor],
    epilogue_tile_m: int,
    num_elts_per_sf: int | None = None,
    is_gated_act_gemm: bool = True,
) -> torch.Tensor:
    # The gated flag is part of the key. The quant methods keep one cache per
    # class, so a gated layer and a non-gated one with the same w3/w1 shape
    # would otherwise share an entry, and the second would get the row order
    # of the first.
    gated = bool(is_gated_act_gemm)
    key = (
        dst_w3_w1_weight.shape,
        dst_w3_w1_weight.device,
        "w31",
        epilogue_tile_m,
        int(num_elts_per_sf or -1),
        gated,
    )

    if key not in cache_permute_indices:
        # Get permute indices and chain them together
        if is_gated_act_gemm:
            permute0 = get_reorder_rows_for_gated_act_gemm_row_indices(dst_w3_w1_weight)
        else:
            permute0 = torch.arange(dst_w3_w1_weight.shape[0], dtype=torch.long)
        if num_elts_per_sf is None:
            permute1 = get_shuffle_matrix_a_row_indices(
                dst_w3_w1_weight, epilogue_tile_m=epilogue_tile_m
            )
        else:
            permute1 = get_shuffle_matrix_sf_a_row_indices(
                dst_w3_w1_weight, epilogue_tile_m=epilogue_tile_m, num_elts_per_sf=num_elts_per_sf
            )
        # Memoize permute indices as recompute is **very** costly
        cache_permute_indices[key] = permute0[permute1].to(dst_w3_w1_weight.device)
    permute_indices = cache_permute_indices[key]
    return permute_indices


def trtllmgen_maybe_get_cached_w2_permute_indices(
    dst_w2_weight: torch.Tensor,
    cache_permute_indices: dict[tuple, torch.Tensor],
    epilogue_tile_m: int,
    num_elts_per_sf: int | None = None,
) -> torch.Tensor:
    key = (
        dst_w2_weight.shape,
        dst_w2_weight.device,
        "w2",
        epilogue_tile_m,
        int(num_elts_per_sf or -1),
    )
    if key not in cache_permute_indices:
        if num_elts_per_sf is None:
            permute_indices = get_shuffle_matrix_a_row_indices(dst_w2_weight, epilogue_tile_m).to(
                dst_w2_weight.device
            )
        else:
            permute_indices = get_shuffle_matrix_sf_a_row_indices(
                dst_w2_weight, epilogue_tile_m=epilogue_tile_m, num_elts_per_sf=num_elts_per_sf
            ).to(dst_w2_weight.device)
        # Memoize permute indices as recompute is **very** costly
        cache_permute_indices[key] = permute_indices
    permute_indices = cache_permute_indices[key]
    return permute_indices
