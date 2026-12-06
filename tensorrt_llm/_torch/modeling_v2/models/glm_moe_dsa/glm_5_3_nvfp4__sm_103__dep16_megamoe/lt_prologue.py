# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The token embedding of the decode step and of every MTP draft pass in one launch.

Under attention DP the embedding table is not parallel (``tp_size == 1``), and its masked lookup runs as
``get_masked_input_and_mask`` (seven elementwise launches) + ``F.embedding`` (``indexSelectSmallIndex``, 10-15 us at
12 rows on 48 CTAs) + ``masked_fill_``: nine launches, ~30 us at the head of the target forward and ~12-22 us at the
head of every draft pass (c2 nsys capture, b2 rank 0). The MTP layer looks tokens up through the target's own
``embed_tokens``, so one switch covers all six lookups of a step.

``Embedding.use_gather_kernel`` takes the built-in one-launch lookup (``embedding_gather``: one program per token,
PDL-aware), bitwise the masked path: rows of in-range ids copied, out-of-range ids (the rejection sampler's -1 pads)
zero rows.
"""

from tensorrt_llm._torch.modules.embedding import Embedding


def enable_one_launch_embedding(model) -> int:
    """Turn on the one-launch lookup on every non-parallel ``Embedding`` of ``model``; returns how many."""
    count = 0
    for module in model.modules():
        if type(module) is Embedding and module.tp_size == 1:
            module.use_gather_kernel = True
            count += 1
    return count
