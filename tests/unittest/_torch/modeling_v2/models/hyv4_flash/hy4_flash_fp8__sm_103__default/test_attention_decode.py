# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The rows a sparse layer's decode attends (CPU only); `test_cuda_graph.py` runs the decode itself."""

import torch

from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__default.modeling import (  # noqa: E501
    _recent_rows,
)


def test_recent_rows_are_a_valid_prefix_followed_by_padding():
    rows = _recent_rows(torch.tensor([0, 1, 2, 7], dtype=torch.int64), 4)
    assert rows.dtype == torch.int32
    assert rows.tolist() == [
        [0, -1, -1, -1],
        [1, 0, -1, -1],
        [2, 1, 0, -1],
        [7, 6, 5, 4],
    ]
