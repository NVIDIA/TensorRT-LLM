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
"""CPU coverage for DFlash capture projection and retained prefill writes."""

from collections import deque
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.speculative.dflash import DFlashSpecMetadata, DFlashWorker
from tensorrt_llm.llmapi import DFlashDecodingConfig
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only

LAYERS = (3, 7)
HIDDEN = 4
OUT = 2


def _metadata(*, project: bool = True, layers: tuple[int, ...] = LAYERS) -> DFlashSpecMetadata:
    empty = torch.empty

    def cpu_empty(*args, **kwargs) -> torch.Tensor:
        kwargs["device"] = "cpu"
        return empty(*args, **kwargs)

    with patch.object(torch, "empty", cpu_empty):
        return DFlashSpecMetadata(
            max_num_requests=2,
            max_num_tokens=8,
            max_draft_len=3,
            max_total_draft_tokens=3,
            layers_to_capture=list(layers),
            hidden_size=HIDDEN,
            dtype=torch.float32,
            project_captures=project,
        )


class _Drafter:
    context_kv_only = True

    def __init__(self) -> None:
        self.weight = torch.arange(OUT * HIDDEN * len(LAYERS), dtype=torch.float32).view(OUT, -1)

    @staticmethod
    def finish_capture_projection(projected: torch.Tensor) -> torch.Tensor:
        return projected + 1

    def capture_projection_blocks(self, num_captures: int) -> list[torch.Tensor]:
        return list(self.weight.chunk(num_captures, dim=1))

    @staticmethod
    def project_capture_tap(
        hidden: torch.Tensor, block: torch.Tensor, out: torch.Tensor, first: bool
    ) -> None:
        # CPU implementation of the optional model hook.
        out.addmm_(hidden, block.t(), beta=0 if first else 1)


def _worker() -> DFlashWorker:
    return DFlashWorker(DFlashDecodingConfig(max_draft_len=3), Mapping())


def test_capture_uses_current_weights_and_reuses_the_accumulator() -> None:
    worker, metadata, draft = _worker(), _metadata(layers=(7, 3)), _Drafter()
    hidden = torch.arange(3 * HIDDEN, dtype=torch.float32).view(3, HIDDEN)
    residual = torch.ones_like(hidden)
    buffer = None
    for _ in range(2):
        worker.prepare_capture(draft, metadata)
        if buffer is not None:
            assert metadata.projected_captures is buffer
        buffer = metadata.projected_captures
        assert buffer is not None and buffer.shape == (metadata.max_num_tokens, OUT)
        assert buffer.dtype == torch.float32 and metadata.captured_hidden_states is None
        metadata.maybe_capture_hidden_states(3, hidden, residual)
        metadata.maybe_capture_hidden_states(7, hidden * 2)
        expected = torch.cat([hidden * 2, hidden + residual], dim=1) @ draft.weight.t()
        torch.testing.assert_close(metadata.get_projected_captures(3), expected)
        draft.weight = -draft.weight


def test_rank_local_and_full_captures_reuse_distinct_buffers() -> None:
    metadata = _metadata()
    blocks = _Drafter().capture_projection_blocks(len(LAYERS))
    metadata.bind_capture_projection(blocks, rows=5)
    share = metadata.projected_captures
    assert share is not None and share.shape == (5, OUT) and share.dtype == torch.float32
    metadata.bind_capture_projection(blocks)
    whole = metadata.projected_captures
    assert whole is not None and whole.shape == (metadata.max_num_tokens, OUT)
    metadata.bind_capture_projection(blocks, rows=5)
    assert metadata.projected_captures is share
    metadata.bind_capture_projection(blocks, rows=metadata.max_num_tokens)
    assert metadata.projected_captures is whole


@pytest.mark.parametrize(
    "missing", ["context_kv_only", "capture_projection_blocks", "finish_capture_projection"]
)
def test_projection_requires_a_supported_context_drafter(missing: str) -> None:
    hooks = _Drafter()
    draft = SimpleNamespace(
        context_kv_only=True,
        capture_projection_blocks=hooks.capture_projection_blocks,
        finish_capture_projection=hooks.finish_capture_projection,
    )
    delattr(draft, missing)
    metadata = _metadata()
    with pytest.raises(ValueError, match="context_kv_only"):
        _worker().prepare_capture(draft, metadata)
    assert metadata.get_projected_captures(1) is None
    assert metadata.captured_hidden_states is None and metadata.projected_captures is None


def _store_worker() -> DFlashWorker:
    worker = _worker()
    worker._max_ctx = 8
    # Reverse the slots so page-table row and slot cannot be confused.
    worker._free_slots = deque([1, 0])
    worker._ctx_len = torch.zeros(2, dtype=torch.long)
    worker._ctx_len_host = [0, 0]
    worker._ctx_base_pages = torch.zeros_like(worker._ctx_len)
    worker._ctx_base_host = [0, 0]
    return worker


def test_projection_and_plain_capture_store_the_same_context() -> None:
    positions = torch.tensor([0, 1, 2, 0, 1])
    attn = SimpleNamespace(
        num_ctx_tokens=5, num_contexts=2, _seq_lens=[3, 2], kv_cache_manager=None
    )
    hidden = torch.arange(5 * HIDDEN, dtype=torch.float32).view(5, HIDDEN)
    draft = _Drafter()
    captured = torch.cat([hidden, -hidden], dim=1)
    expected = (captured @ draft.weight.t()) + 1 + positions[:, None]

    for project in (False, True):
        worker, metadata = _store_worker(), _metadata(project=project)
        worker._ctx_paged = False
        worker._ctx_k_buf = torch.zeros(2, 1, 8, 1, OUT)
        worker._ctx_v_buf = None
        metadata.request_ids = [10, 11]
        metadata.host_position_ids = positions
        worker.prepare_capture(draft, metadata)
        store = SimpleNamespace(
            precompute_context_kv=lambda proj, pos: ((proj + pos[:, None])[:, None, None, :], None)
        )
        if project:
            metadata.maybe_capture_hidden_states(LAYERS[0], hidden)
            metadata.maybe_capture_hidden_states(LAYERS[1], -hidden)
            store.finish_capture_projection = lambda proj: proj + 1
        else:
            assert metadata.projected_captures is None
            metadata.captured_hidden_states = captured
            store.project_target_hidden = lambda hs: hs @ draft.weight.t() + 1

        worker._store_prefill_context(store, metadata, attn, positions, len(positions))
        assert worker._ctx_len_host == worker._ctx_len.tolist() == [2, 3]
        torch.testing.assert_close(worker._ctx_k_buf[1, 0, :3, 0], expected[:3])
        torch.testing.assert_close(worker._ctx_k_buf[0, 0, :2, 0], expected[3:])


@pytest.mark.parametrize("fused", [False, True], ids=["generic", "fused_with_fallback"])
def test_retained_prefill_writes_each_row_once(fused: bool) -> None:
    worker = _store_worker()
    worker._ctx_paged = True
    pages = torch.full((3, 1, 1, 4, 1), -1.0)
    worker._ctx_kv_buf = [pages]
    worker._ctx_block_tables = torch.tensor([[2, 0], [1, -1]], dtype=torch.int32)
    worker._ctx_page_size = 4
    worker._ctx_block_counts_host = [2, 1]
    # Request 101 continues a prompt whose first two tokens are already stored.
    worker._req_to_slot[101] = worker._free_slots.popleft()
    worker._req_ctx_pos[101] = 2
    worker._ctx_len_host[1] = 2
    worker._ctx_len[1] = 2
    worker._ctx_kv_manager = SimpleNamespace(draft_retention_window_size=4)
    attempts = []
    generic_positions = []

    def store(
        draft: object,
        projected: torch.Tensor,
        start: int,
        end: int,
        row: int,
        block_table: torch.Tensor,
        buffers: list[torch.Tensor],
    ) -> bool:
        attempts.append(row)
        if row == 1:
            return False
        pos = torch.arange(start, end)
        buffers[0][block_table[row, pos // 4], 0, 0, pos % 4] = projected
        return True

    def precompute(proj: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, None]:
        generic_positions.append(pos.tolist())
        return proj[:, None, None, :], None

    worker.enable_fused_prefill_store(store if fused else None)
    draft = SimpleNamespace(
        project_target_hidden=lambda hidden: hidden, precompute_context_kv=precompute
    )
    hidden = torch.arange(9, dtype=torch.float32).view(9, 1)
    positions = torch.tensor([2, 3, 4, 5, 6, 7, 0, 1, 2])
    metadata = SimpleNamespace(
        request_ids=[101, 102], host_position_ids=positions, get_hidden_states=lambda n: hidden[:n]
    )
    attn = SimpleNamespace(
        num_contexts=2, num_ctx_tokens=9, _seq_lens=[6, 3], kv_cache_manager=None
    )
    worker._store_prefill_context(draft, metadata, attn, positions, len(positions))

    assert attempts == ([0, 1] if fused else [])
    assert generic_positions == ([[0, 1, 2]] if fused else [[4, 5, 6, 7], [0, 1, 2]])
    # Row 0 retains positions 4..7 on page 0. Row 1 fits on page 1.
    assert pages.view(3, 4).tolist() == [[2, 3, 4, 5], [6, 7, 8, -1], [-1, -1, -1, -1]]
    assert worker._ctx_len_host == worker._ctx_len.tolist() == [3, 8]
