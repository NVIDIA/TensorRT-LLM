# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests: PageAddressing's opt-in buffers memo (TRTLLM_MOONCAKE_STORE_ADDR_MEMO) returns what it computes."""

from test_mooncake_store_connector import make_layout  # noqa: F401

from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import addressing as A


def _all(addressing, layout):
    return [
        addressing.buffers(group.layer_group_id, page)
        for group in layout.groups
        for page in range(addressing.num_slots(group.layer_group_id))
    ]


def test_memo_is_bitwise_identical_and_bounded(monkeypatch):
    layout = make_layout(regions_per_group=2)
    base = _all(A.PageAddressing(layout), layout)
    monkeypatch.setenv(A.ADDR_MEMO_ENV, "3")
    memo = A.PageAddressing(layout)
    first = _all(memo, layout)
    second = _all(memo, layout)
    assert first == base and second == base
    assert len(memo._buffers_memo) <= 3
    # Callers get their own lists: mutating one does not change the next answer.
    group = layout.groups[0].layer_group_id
    a, s = memo.buffers(group, 0)
    a.append(-1)
    assert memo.buffers(group, 0) == base[0]


def test_memo_off_by_default(monkeypatch):
    monkeypatch.delenv(A.ADDR_MEMO_ENV, raising=False)
    assert A.PageAddressing(make_layout(regions_per_group=2))._buffers_memo is None
