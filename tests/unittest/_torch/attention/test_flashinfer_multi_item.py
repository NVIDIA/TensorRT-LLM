# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from tensorrt_llm._torch.attention.backends.flashinfer import _multi_item_position_stride


@pytest.mark.cpu_only
def test_multi_item_position_stride_limits() -> None:
    # At stride 65535, the last of 65538 rows starts at UINT32_MAX.
    raw_lens = [3] * 65538
    assert _multi_item_position_stride(raw_lens, graph_stride=65535) == 65535

    raw_lens.append(3)
    with pytest.raises(ValueError, match="row offset exceeds uint32"):
        _multi_item_position_stride(raw_lens, graph_stride=65535)

    # Eager uses the longest suffix instead of the graph's fixed row width.
    assert _multi_item_position_stride(raw_lens, graph_stride=None) == 3
    raw_lens[0] = 65535
    with pytest.raises(ValueError, match="row offset exceeds uint32"):
        _multi_item_position_stride(raw_lens, graph_stride=None)
