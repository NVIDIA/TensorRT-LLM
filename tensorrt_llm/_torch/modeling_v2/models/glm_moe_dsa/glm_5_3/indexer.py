# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 paged logits for the measured SM103 GLM-5.3 MTP7 verifier geometries."""

import torch


def mtp7_paged_scores(
    q: torch.Tensor,
    cache: torch.Tensor,
    weights: torch.Tensor,
    expanded_lengths: torch.Tensor,
    expanded_table: torch.Tensor,
    schedule: torch.Tensor,
    max_context: int,
    *,
    atom: int = 4,
    epilogue_subtiles: int = 2,
) -> torch.Tensor:
    """Score B×8 causal query rows with the runtime-selected CuTe DSL atom.

    The caller supplies the runtime's expanded block rows, lengths and matching
    schedule. Each atom reads its own request's cache. The two-subtile epilogue
    partitions the 32 index heads. The scorer does not change ownership of KV
    pages or write them. Keep the FP32 score buffer alive through selection.
    """
    if q.ndim != 3 or q.shape[1:] != (32, 128) or q.shape[0] not in (8, 56):
        raise ValueError("SM103 GLM-5.3 MTP7 scores require one or seven requests × 8 × 32 × 128")
    rows = q.shape[0]
    if atom not in (1, 2, 4) or (atom != 4 and (rows != 8 or epilogue_subtiles != 1)):
        raise ValueError(
            "The one- and two-row MTP7 atoms require a single request and one epilogue subtile"
        )
    atoms = rows // atom
    if q.dtype != torch.float8_e4m3fn or cache.dtype != torch.uint8:
        raise ValueError("MTP7 scores require E4M3 queries and byte-packed FP8 index pages")
    if weights.shape != (rows, 32) or epilogue_subtiles not in (1, 2):
        raise ValueError("expected 32 weights per query and one or two epilogue subtiles")
    if expanded_lengths.shape[0] < atoms or expanded_table.shape[0] < atoms:
        raise ValueError("MTP7 scores require an expanded KV row for each atom")
    return torch.ops.trtllm.cute_dsl_fp8_paged_mqa_logits(
        q.reshape(atoms, atom, 32, 128),
        cache,
        weights,
        expanded_lengths[:atoms],
        expanded_table[:atoms],
        schedule,
        max_context,
        num_epi_subtiles=epilogue_subtiles,
    )
