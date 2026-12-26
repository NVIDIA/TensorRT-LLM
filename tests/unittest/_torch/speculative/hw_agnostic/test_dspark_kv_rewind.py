# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where the DSpark worker's one-launch KV bookkeeping applies, and where the stock lines run.

The kernel itself is checked against the stock lines on a GPU in
``test_spec_tail_kernels.py``.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.speculative.dflash import DFlashWorker
from tensorrt_llm._torch.speculative.dspark import DSparkWorker
from tensorrt_llm._torch.speculative.spec_tail_kernels import dflash_kv_rewind

pytestmark = pytest.mark.cpu_only


def test_the_in_tree_worker_installs_the_kernel():
    worker = object.__new__(DSparkWorker)
    worker._install_fused_kv_rewind()
    assert worker._fused_kv_rewind is dflash_kv_rewind


def test_a_subclass_keeps_the_stock_lines():
    class ModelWorker(DSparkWorker):
        pass

    worker = object.__new__(ModelWorker)
    worker._install_fused_kv_rewind()
    assert worker._fused_kv_rewind is None


def test_a_model_hook_installed_later_replaces_the_kernel():
    worker = object.__new__(DSparkWorker)
    worker._install_fused_kv_rewind()

    def model_rewind(num_accepted, kv_lens, nc, bs):
        return None

    assert worker.enable_fused_kv_rewind(model_rewind)
    assert worker._fused_kv_rewind is model_rewind


def test_cpu_operands_run_the_stock_lines():
    num_accepted = torch.ones(2, dtype=torch.int32)
    kv_lens = torch.arange(10, 12, dtype=torch.int32)
    assert dflash_kv_rewind(num_accepted, kv_lens, 0, 2) is None
    assert kv_lens.tolist() == [10, 11]


def test_a_declined_rewind_keeps_the_stock_lines():
    num_accepted = torch.tensor([1, 3, 2], dtype=torch.int32)

    def run(rewind):
        worker = object.__new__(DFlashWorker)
        worker._fused_kv_rewind = rewind
        metadata = SimpleNamespace(
            kv_lens_cuda=torch.arange(10, 13, dtype=torch.int32),
            update_for_spec_dec=lambda: None,
        )
        worker._prepare_kv_for_draft_forward(metadata, num_accepted, 1, 3)
        return worker, metadata

    stock, stock_metadata = run(None)
    declined, declined_metadata = run(dflash_kv_rewind)  # CPU tensors: the kernel declines
    assert torch.equal(declined_metadata.kv_lens_cuda, stock_metadata.kv_lens_cuda)
    assert torch.equal(declined._kv_rewind_amount, stock._kv_rewind_amount)
