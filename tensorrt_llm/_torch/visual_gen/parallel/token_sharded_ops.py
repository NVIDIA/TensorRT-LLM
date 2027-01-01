# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Register VisualGen token-sharded collective operators and their fake implementations.

Each rank calls these operators in matching order. Outputs carry dependencies between
boundaries, which also transfer data through the copy-engine transport.
"""

from typing import List, Optional

import torch


@torch.library.custom_op("trtllm::token_sharded_fp8_ce_gather_gemms", mutates_args=())
def token_sharded_fp8_ce_gather_gemms(
    x_fp8: torch.Tensor,
    x_sf: torch.Tensor,
    weights: List[torch.Tensor],
    weight_scales: List[torch.Tensor],
    group_name: str,
    tp_rank: int,
    tp_size: int,
    batch_size: int,
    seq_len: int,
    padded_seq_len: int,
    biases: Optional[List[Optional[torch.Tensor]]] = None,
) -> List[torch.Tensor]:
    """Gather FP8 rows once and run all compatible column projections.

    Each source chunk feeds every weight before the payload slot is released.
    Optional biases share the output pass that removes token padding.
    Each TP rank must call the same projection sequence."""
    from tensorrt_llm._torch.visual_gen.parallel.token_sharded_ce_gather import ce_gather_gemms_impl

    return ce_gather_gemms_impl(
        x_fp8,
        x_sf,
        weights,
        weight_scales,
        group_name,
        tp_rank,
        tp_size,
        batch_size,
        seq_len,
        padded_seq_len,
        biases,
    )


@token_sharded_fp8_ce_gather_gemms.register_fake
def fake_gather_gemms(
    x_fp8: torch.Tensor,
    x_sf: torch.Tensor,
    weights: List[torch.Tensor],
    weight_scales: List[torch.Tensor],
    group_name: str,
    tp_rank: int,
    tp_size: int,
    batch_size: int,
    seq_len: int,
    padded_seq_len: int,
    biases: Optional[List[Optional[torch.Tensor]]] = None,
) -> List[torch.Tensor]:
    del x_sf, group_name, tp_rank, tp_size, padded_seq_len
    if not weights or len(weights) != len(weight_scales):
        raise ValueError("shared gather needs a nonempty weight list and one scale per weight")
    return [
        x_fp8.new_empty((batch_size * seq_len, w.shape[0]), dtype=torch.bfloat16) for w in weights
    ]


@torch.library.custom_op("trtllm::token_sharded_fp8_ce_gather_gemm", mutates_args=())
def token_sharded_fp8_ce_gather_gemm(
    x_fp8: torch.Tensor,
    x_sf: torch.Tensor,
    w_fp8: torch.Tensor,
    w_sf: torch.Tensor,
    group_name: str,
    tp_rank: int,
    tp_size: int,
    batch_size: int,
    seq_len: int,
    padded_seq_len: int,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Gather FP8 rows and run one column projection.

    Inputs contain this rank's quantized rows, packed scales, and the consumer's weight.
    The result contains all real token rows in BF16.
    Optional bias and padding removal share one output pass.
    Returned outputs carry dependencies between consecutive transport boundaries."""
    from tensorrt_llm._torch.visual_gen.parallel.token_sharded_ce_gather import ce_gather_gemm_impl

    return ce_gather_gemm_impl(
        x_fp8,
        x_sf,
        w_fp8,
        w_sf,
        group_name,
        tp_rank,
        tp_size,
        batch_size,
        seq_len,
        padded_seq_len,
        bias,
    )


@token_sharded_fp8_ce_gather_gemm.register_fake
def fake_gather_gemm(
    x_fp8: torch.Tensor,
    x_sf: torch.Tensor,
    w_fp8: torch.Tensor,
    w_sf: torch.Tensor,
    group_name: str,
    tp_rank: int,
    tp_size: int,
    batch_size: int,
    seq_len: int,
    padded_seq_len: int,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    del x_sf, w_sf, group_name, tp_rank, tp_size, padded_seq_len
    return x_fp8.new_empty((batch_size * seq_len, w_fp8.shape[0]), dtype=torch.bfloat16)


@torch.library.custom_op("trtllm::token_sharded_fp8_ce_gemm_reduce_scatter", mutates_args=())
def token_sharded_fp8_ce_gemm_reduce_scatter(
    x_fp8: torch.Tensor,
    x_sf: torch.Tensor,
    w_fp8: torch.Tensor,
    w_sf: torch.Tensor,
    bias: Optional[torch.Tensor],
    group_name: str,
    tp_rank: int,
    tp_size: int,
    batch_size: int,
    seq_len: int,
    padded_seq_len: int,
) -> torch.Tensor:
    """Compute destination GEMMs, transfer BF16 partials, and reduce local rows.

    Bias rounds with source zero's partial before fixed-order FP32 accumulation.
    The result retains padded rows until the next gather.
    Each TP rank must call the same projection sequence."""
    from tensorrt_llm._torch.visual_gen.parallel.token_sharded_ce_reduce_scatter import (
        ce_gemm_reduce_scatter_impl,
    )

    return ce_gemm_reduce_scatter_impl(
        x_fp8,
        x_sf,
        w_fp8,
        w_sf,
        bias,
        group_name,
        tp_rank,
        tp_size,
        batch_size,
        seq_len,
        padded_seq_len,
    )


@token_sharded_fp8_ce_gemm_reduce_scatter.register_fake
def fake_gemm_reduce_scatter(
    x_fp8: torch.Tensor,
    x_sf: torch.Tensor,
    w_fp8: torch.Tensor,
    w_sf: torch.Tensor,
    bias: Optional[torch.Tensor],
    group_name: str,
    tp_rank: int,
    tp_size: int,
    batch_size: int,
    seq_len: int,
    padded_seq_len: int,
) -> torch.Tensor:
    del x_sf, w_sf, bias, group_name, tp_rank, seq_len
    return x_fp8.new_empty(
        (batch_size * padded_seq_len // tp_size, w_fp8.shape[0]), dtype=torch.bfloat16
    )
