# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import Mock, patch

import pytest
import torch

from tensorrt_llm._torch.attention.backends import flashinfer
from tensorrt_llm._torch.attention.backends.flashinfer import (
    FlashInferAttentionMetadata,
    _multi_item_position_stride,
)
from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.device_copy import CopySite, Direction
from tensorrt_llm.functional import AttentionMaskType

pytestmark = pytest.mark.cpu_only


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


@pytest.fixture
def metadata(monkeypatch: pytest.MonkeyPatch) -> FlashInferAttentionMetadata:
    monkeypatch.setattr(flashinfer, "prefer_pinned", lambda: False)
    metadata = object.__new__(FlashInferAttentionMetadata)
    metadata._num_contexts = 2
    metadata._num_generations = 0
    metadata._seq_lens = torch.tensor([8, 4], dtype=torch.int32)
    metadata._multi_item_cuda_graph_stride = 8
    metadata._multi_item_params = metadata._process_multi_item_part_lens(
        [[1, 5], [1, 1]], device=torch.device("cpu")
    )
    return metadata


def test_multi_item_custom_mask_rejected_only_for_eager_requests(
    metadata: FlashInferAttentionMetadata, monkeypatch: pytest.MonkeyPatch
) -> None:
    metadata._plan_params_to_wrappers = {}
    monkeypatch.setattr(metadata, "_page_size_one_prefill_wrapper_builder", Mock())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def plan() -> None:
        masks = [torch.eye(n, dtype=torch.bool).flatten() for n in (8, 4)]
        metadata.plan(
            num_heads=1,
            num_kv_heads=1,
            head_dim=64,
            q_dtype=torch.float16,
            kv_dtype=torch.float16,
            attention_mask_type=AttentionMaskType.custom_mask,
            attention_mask_data=torch.cat(masks),
        )

    with patch.object(metadata, "_plan_ragged_no_kv") as plan_ragged:
        plan()
        assert not metadata.can_capture_multi_item_cuda_graph()
        metadata._multi_item_cuda_graph_stride = None
        with pytest.raises(ValueError, match="multi-item and custom attention masks"):
            plan()
        plan_ragged.assert_called_once()


def test_multi_item_replay_updates_stable_length_buffers(
    metadata: FlashInferAttentionMetadata,
) -> None:
    params = metadata._multi_item_params
    assert params is not None

    with patch.object(device_copy, "copy", wraps=device_copy.copy) as copy:
        metadata.update_multi_item_cuda_graph([[2, 1, 2], [0, 2]])

    assert [call.args[0] for call in copy.call_args_list] == [
        CopySite.ATTN_MULTI_ITEM_PREFIX_LENS,
        CopySite.ATTN_MULTI_ITEM_MAX_LENS,
        CopySite.ATTN_MULTI_ITEM_MASK,
    ]
    assert [call.args[0].direction for call in copy.call_args_list] == [
        Direction.H2D,
        Direction.H2D,
        Direction.D2D,
    ]
    assert copy.call_args_list[0].args[1] is params.prefix_len_ptr
    assert copy.call_args_list[1].args[1] is params.max_item_len_ptr
    assert metadata._multi_item_params is params
    assert params.prefix_len_ptr.tolist() == [2, 0]
    assert params.max_item_len_ptr.tolist() == [2, 2]


def test_multi_item_replay_compacts_sparse_positions(
    metadata: FlashInferAttentionMetadata,
) -> None:
    params = metadata._multi_item_params
    assert params is not None
    positions = params.token_pos_in_items_ptr.view(2, 8)
    wide = [[0, 6], [0, 2]]
    for parts, width in (
        (wide, 8),
        ([[5, 1], [1, 1]], 3),
        ([[4, 1, 0], [0, 2]], 4),  # Include the dummy item and final delimiter.
        ([[1, 5], [1, 1]], 8),
        (wide, 8),
    ):
        with patch.object(device_copy, "copy", wraps=device_copy.copy) as copy:
            metadata.update_multi_item_cuda_graph(parts)

        expected = []
        for _, *items in parts:
            expected.append([i for length in items for i in range(length + 1)] + [0])
        copies = [
            call for call in copy.call_args_list if call.args[0] is CopySite.ATTN_MULTI_ITEM_MASK
        ]
        assert len(copies) == 1
        _, dst, src = copies[0].args
        assert dst.data_ptr() == positions.data_ptr()
        assert dst.view(2, width).stride() == (8, 1)
        assert src.numel() == 2 * width
        assert params.token_pos_in_items_len == 8
        for row, values in zip(positions, expected, strict=True):
            assert row[: len(values)].tolist() == values
