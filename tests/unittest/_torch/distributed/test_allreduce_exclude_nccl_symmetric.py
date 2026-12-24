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
"""AllReduceRunner(exclude_nccl_symmetric=True) never tunes or runs NCCL_SYMMETRIC (plain NCCL instead);
without it the strategy selection is unchanged."""

import pytest
import torch

from tensorrt_llm._torch.custom_ops import torch_custom_ops as tco
from tensorrt_llm._torch.distributed import ops as dist_ops
from tensorrt_llm._torch.utils import model_extra_attrs
from tensorrt_llm.bindings.internal.thop import BufferKind
from tensorrt_llm.functional import AllReduceFusionOp, AllReduceStrategy
from tensorrt_llm.mapping import Mapping

SYMM = AllReduceStrategy.NCCL_SYMMETRIC.value
NCCL = AllReduceStrategy.NCCL.value


def _runner(exclude):
    return tco.AllReduceRunner(
        4,
        [0, 1, 2, 3],
        torch.bfloat16,
        int(AllReduceFusionOp.NONE),
        1e-6,
        False,
        exclude_nccl_symmetric=exclude,
    )


def _tactics(rows, hidden, exclude):
    inputs = [torch.empty((rows, hidden), dtype=torch.bfloat16)]
    return set(_runner(exclude).get_valid_tactics(inputs, None))


@pytest.mark.parametrize("rows,hidden", [(7, 4096), (65536, 1024)])
def test_nccl_symmetric_is_never_tuned(rows, hidden):
    stock = _tactics(rows, hidden, exclude=False)
    assert SYMM in stock
    tactics = _tactics(rows, hidden, exclude=True)
    assert tactics == stock - {SYMM}
    assert NCCL in tactics


def test_separate_tuning_cache_entries():
    assert _runner(True).unique_id() != _runner(False).unique_id()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "strategy",
    [
        AllReduceStrategy.AUTO,
        AllReduceStrategy.NCCL,
        AllReduceStrategy.NCCL_SYMMETRIC,
    ],
)
@pytest.mark.parametrize("env_tune_symmetric", ["1", "0"])
@pytest.mark.parametrize("exclude_attr", [False, True])
def test_uses_nccl_symmetric_memory_window_obeys_exclusion(
    monkeypatch: pytest.MonkeyPatch,
    strategy: AllReduceStrategy,
    env_tune_symmetric: str,
    exclude_attr: bool,
) -> None:
    """Disable NCCL window output buffers when NCCL symmetric is excluded."""
    monkeypatch.setattr(dist_ops, "_NCCL_SYMMETRIC_ZERO_COPY", True)
    monkeypatch.setattr(dist_ops, "mpi_disabled", lambda: False)
    monkeypatch.setattr(dist_ops, "get_allreduce_workspace", lambda _mapping: None)
    monkeypatch.setattr(
        dist_ops.MNNVLAllReduce, "is_mnnvl", staticmethod(lambda *args, **kwargs: False)
    )
    monkeypatch.setenv("TRTLLM_AR_TUNE_NCCL_SYMMETRIC", env_tune_symmetric)

    mapping = Mapping(world_size=2, rank=0, tp_size=2, gpus_per_node=2)
    with model_extra_attrs({"allreduce_exclude_nccl_symmetric": exclude_attr}):
        ar = dist_ops.AllReduce(mapping=mapping, strategy=strategy)

    expected = (env_tune_symmetric == "1") and not exclude_attr
    assert ar.uses_nccl_symmetric_memory_window() is expected
    expected_kind = int(BufferKind.NCCL_WINDOW if expected else BufferKind.DEFAULT)
    assert ar.output_buffer_kind == expected_kind
