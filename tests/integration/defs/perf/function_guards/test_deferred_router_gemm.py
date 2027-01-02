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
"""Host-side ownership and work contract before deferred router consumption."""

from collections.abc import Callable, Iterator
from typing import TypeVar

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from tensorrt_llm._torch.moe.kernels.blackwell.dsv4_fused_router_quant import (
    FUSED_ROUTER_HIDDEN_SIZE,
    FUSED_ROUTER_MIN_ROWS,
    FUSED_ROUTER_NUM_EXPERTS,
    DeferredRouterGemm,
)

pytestmark = [
    pytest.mark.cpu_only,
    pytest.mark.function_guard(
        card="dsv4_deferred_router_gemm_deferral",
        revision=1,
    ),
]

_Result = TypeVar("_Result")


def _tensors(value: object) -> Iterator[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _tensors(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _tensors(item)


def _storage(tensor: torch.Tensor) -> int:
    # Backing storage survives empty row views, whose tensor data_ptr may be zero.
    return tensor.untyped_storage().data_ptr()


class _RouterWork(TorchDispatchMode):
    """Record completed operations, including outputs discarded by the caller."""

    def __init__(self, x: torch.Tensor, weight: torch.Tensor) -> None:
        super().__init__()
        self.owners = {_storage(x), _storage(weight)}
        self.max_rows = x.shape[0]
        self.experts = weight.shape[0]
        self.clones: list[tuple[int, int]] = []
        self.matrix_ops: list[str] = []
        self.logits: list[tuple[str, tuple[int, ...]]] = []

    def __torch_dispatch__(
        self, func: Callable, types: tuple, args: tuple = (), kwargs: dict | None = None
    ) -> object:
        result = func(*args, **(kwargs or {}))
        name = str(func)
        operation = name.split(".")[1] if "." in name else name
        matrix_families = {
            "mm",
            "bmm",
            "matmul",
            "addmm",
            "addbmm",
            "baddbmm",
            "linear",
            "mv",
            "_scaled_mm",
            "_addmm_activation",
        }
        if operation == "clone" and isinstance(result, torch.Tensor):
            source = args[0]
            if isinstance(source, torch.Tensor) and _storage(source) != _storage(result):
                self.clones.append((_storage(source), _storage(result)))
        if operation in matrix_families or ("router" in name and "gemm" in name):
            self.matrix_ops.append(name)
        for tensor in _tensors(result):
            if (
                tensor.ndim == 2
                and 0 < tensor.shape[0] <= self.max_rows
                and tensor.shape[1] == self.experts
                and _storage(tensor) not in self.owners
            ):
                self.logits.append((name, tuple(tensor.shape)))
        return result


def _assert_no_eager_work(work: _RouterWork) -> None:
    assert not work.matrix_ops, f"deferred-work: eager matrix operations {work.matrix_ops}"


def _assert_no_logits(work: _RouterWork) -> None:
    assert not work.logits, f"deferred-logits: new full logits storage {work.logits}"


def _assert_weight_owner(child: DeferredRouterGemm, weight: torch.Tensor) -> None:
    assert child.weight is weight, "deferred-weight: replaced router weight owner"


def _assert_row_alias(child: DeferredRouterGemm, expected: torch.Tensor) -> None:
    for actual in (child.x, child.parts.squeeze(0)):
        assert _storage(actual) == _storage(expected), "deferred-alias: copied row storage"
        assert actual.storage_offset() == expected.storage_offset(), (
            "deferred-alias: incorrect row storage offset"
        )
        assert actual.stride() == expected.stride(), "deferred-alias: incorrect row strides"


def _observe(
    x: torch.Tensor,
    weight: torch.Tensor,
    operation: Callable[[], _Result],
) -> tuple[_Result, _RouterWork]:
    work = _RouterWork(x, weight)
    with work:
        result = operation()
    return result, work


@pytest.fixture(scope="module")
def calibrated_observer() -> None:
    # Calibration is separate from target work and uses the smallest nonempty rows.
    x = torch.ones((1, FUSED_ROUTER_HIDDEN_SIZE), dtype=torch.bfloat16)
    weight = torch.ones((FUSED_ROUTER_NUM_EXPERTS, FUSED_ROUTER_HIDDEN_SIZE), dtype=x.dtype)
    _, matrix = _observe(x, weight, lambda: x @ weight.T)
    assert matrix.matrix_ops and matrix.logits, "observer calibration missed real GEMM"
    _, allocation = _observe(x, weight, lambda: x.new_empty((x.shape[0], weight.shape[0])))
    assert allocation.logits and not allocation.matrix_ops, (
        "observer calibration missed logits allocation"
    )
    copied, copies = _observe(x, weight, lambda: (x.clone(), weight.clone()))
    assert copies.clones == [
        (_storage(x), _storage(copied[0])),
        (_storage(weight), _storage(copied[1])),
    ], "observer calibration missed completed clones"
    _, views = _observe(x, weight, lambda: (x[:], x.unsqueeze(0), weight[:]))
    assert not views.matrix_ops and not views.logits and not views.clones, (
        "observer rejected legal aliases"
    )


def _partitions(rows: int) -> list[list[int]]:
    # Three chunks, with quotient/remainder distribution as in scheduler chunking.
    chunks = min(3, rows)
    quotient, remainder = divmod(rows, chunks)
    balanced = [quotient + (index < remainder) for index in range(chunks)]
    return [[rows], balanced, [0, *balanced, 0]]


@pytest.mark.parametrize(
    "rows,offset,seed",
    [
        pytest.param(1, 0, 0, id="single-row"),
        pytest.param(2 * 3 + 1, 0, 0, id="uneven-chunks"),
        pytest.param(2 * 3 + 1, 1, 1, id="offset-second-seed"),
        pytest.param(FUSED_ROUTER_MIN_ROWS, 0, 0, id="production-threshold"),
    ],
)
def test_deferred_router_row_views(
    rows: int, offset: int, seed: int, calibrated_observer: None
) -> None:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    # Small integers are exactly representable in BF16; view-only values use zero tolerance.
    parent = torch.randint(
        -8,
        9,
        (rows + 2 * offset, FUSED_ROUTER_HIDDEN_SIZE),
        generator=generator,
        dtype=torch.int8,
    ).to(torch.bfloat16)
    x = parent[offset : offset + rows] if offset else parent
    weight = torch.randint(
        -8,
        9,
        (FUSED_ROUTER_NUM_EXPERTS, FUSED_ROUTER_HIDDEN_SIZE),
        generator=generator,
        dtype=torch.int8,
    ).to(torch.bfloat16)
    snapshot = x.clone()
    weight_snapshot = weight.clone()
    root, construction = _observe(x, weight, lambda: DeferredRouterGemm(x, weight))
    work_records = [construction]
    # Each reference is a view of a separate snapshot, never of a deferred result.
    descendants = [(root, 0, rows)]
    intervals = [(0, rows), (0, 1), (rows // 2, rows), (rows, rows)]
    for start, stop in intervals:
        child, work = _observe(x, weight, lambda: root[start:stop])
        descendants.append((child, start, stop))
        work_records.append(work)

    suffix, work = _observe(x, weight, lambda: root[rows // 2 : rows])
    work_records.append(work)
    composed, work = _observe(x, weight, lambda: suffix[:1])
    descendants.append((suffix, rows // 2, rows))
    descendants.append((composed, rows // 2, rows // 2 + 1))
    work_records.append(work)

    for sizes in _partitions(rows):
        assert sum(sizes) == rows
        children, work = _observe(x, weight, lambda: root.split(sizes))
        work_records.append(work)
        assert len(children) == len(sizes)
        start = 0
        for child, size in zip(children, sizes):
            descendants.append((child, start, start + size))
            start += size

    # Let every target complete before checking the independent behavior assertions.
    for work in work_records:
        _assert_no_eager_work(work)
        _assert_no_logits(work)
    for child, start, stop in descendants:
        assert isinstance(child, DeferredRouterGemm)
        assert child.parts.shape == (1, stop - start, FUSED_ROUTER_HIDDEN_SIZE)
        torch.testing.assert_close(child.x, snapshot[start:stop], rtol=0, atol=0)
        torch.testing.assert_close(child.parts.squeeze(0), snapshot[start:stop], rtol=0, atol=0)
        _assert_weight_owner(child, weight)
        _assert_row_alias(child, x[start:stop])
    torch.testing.assert_close(x, snapshot, rtol=0, atol=0)
    torch.testing.assert_close(weight, weight_snapshot, rtol=0, atol=0)

    # A state transition independently confirms that row descendants see their owner's writes.
    row = rows // 2
    original = x[row, 0].clone()
    try:
        x[row, 0] = original + 1
        for child, start, stop in descendants:
            if start <= row < stop:
                assert child.x[row - start, 0].item() == x[row, 0].item()
                assert child.parts[0, row - start, 0].item() == x[row, 0].item()
    finally:
        x[row, 0] = original
    torch.testing.assert_close(x, snapshot, rtol=0, atol=0)


def test_deferred_router_rejects_non_slice() -> None:
    x = torch.zeros((1, FUSED_ROUTER_HIDDEN_SIZE), dtype=torch.bfloat16)
    weight = torch.zeros((FUSED_ROUTER_NUM_EXPERTS, x.shape[1]), dtype=x.dtype)
    deferred = DeferredRouterGemm(x, weight)
    with pytest.raises(TypeError, match="row slices only"):
        deferred[0]
