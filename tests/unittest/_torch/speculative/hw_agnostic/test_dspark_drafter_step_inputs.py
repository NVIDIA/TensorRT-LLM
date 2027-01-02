# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where the DSpark worker's one-launch drafter step inputs apply, and where the stock lines run.

The kernel itself is checked against the stock lines on a GPU in
``test_spec_tail_kernels.py``.
"""

import pytest
import torch

from tensorrt_llm._torch.modules.embedding import Embedding
from tensorrt_llm._torch.modules.linear import TensorParallelMode
from tensorrt_llm._torch.speculative import dspark
from tensorrt_llm._torch.speculative.dspark import DSparkWorker
from tensorrt_llm._torch.speculative.spec_tail_kernels import dflash_drafter_step_inputs

pytestmark = pytest.mark.cpu_only


def _embedding(**attrs):
    emb = Embedding(num_embeddings=8, embedding_dim=4, dtype=torch.float32)
    for name, value in attrs.items():
        setattr(emb, name, value)
    return emb


def test_the_in_tree_worker_installs_the_kernel():
    worker = object.__new__(DSparkWorker)
    worker._install_fused_drafter_inputs()
    assert worker._fused_drafter_inputs is dspark._fused_drafter_step_inputs


def test_a_subclass_keeps_the_stock_lines():
    class ModelWorker(DSparkWorker):
        pass

    worker = object.__new__(ModelWorker)
    worker._install_fused_drafter_inputs()
    assert worker._fused_drafter_inputs is None


def test_a_later_install_replaces_the_kernel():
    worker = object.__new__(DSparkWorker)
    worker._install_fused_drafter_inputs()
    assert not worker.enable_fused_drafter_inputs(None)
    assert worker._fused_drafter_inputs is None


@pytest.mark.parametrize(
    "attrs",
    [{}, {"tp_mode": TensorParallelMode.COLUMN}],
    ids=["no_parallel_mode", "column_tp1"],
)
def test_a_whole_table_lookup_is_taken(attrs):
    emb = _embedding(**attrs)
    assert dspark._masked_lookup_table(emb) is emb.weight


def test_other_embeddings_are_not_taken():
    class Scaled(Embedding):
        pass

    shard = _embedding(
        tp_size=2,
        tp_rank=1,
        tp_mode=TensorParallelMode.COLUMN,
        vocab_start_index=8,
        vocab_end_index=16,
    )
    others = {
        "vocabulary shard": shard,
        "row mode": _embedding(tp_mode=TensorParallelMode.ROW),
        "subclass": Scaled(num_embeddings=8, embedding_dim=4, dtype=torch.float32),
        "torch embedding": torch.nn.Embedding(8, 4),
    }
    for name, emb in others.items():
        assert dspark._masked_lookup_table(emb) is None, name


def test_cpu_operands_run_the_stock_lines():
    emb = _embedding()
    accepted = torch.zeros((2, 4), dtype=torch.int32)
    num_accepted = torch.ones(2, dtype=torch.int32)
    slots = torch.arange(2)
    ctx_len = torch.zeros(2, dtype=torch.int64)
    args = (accepted, num_accepted, slots, ctx_len, 100, 1, None, 4, 4)
    assert dspark._fused_drafter_step_inputs(emb, *args) is None
    assert (
        dflash_drafter_step_inputs(
            accepted, num_accepted, slots, ctx_len, 100, emb.weight, None, 1, 4, 4
        )
        is None
    )
