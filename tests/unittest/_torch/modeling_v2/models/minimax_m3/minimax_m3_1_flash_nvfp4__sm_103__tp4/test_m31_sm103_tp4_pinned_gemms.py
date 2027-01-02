# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSpark drafter's pinned cuBLASLt GEMMs of the MiniMax-M3.1-Flash sm_103 tp4 ModelCore, bit for bit the stock
GEMMs they stand for, on one GB300 / B300 GPU.

The ModelCore takes them without comparing outputs at load, so these checks gate that they still give the stock bits
with the installed cuBLAS:

* `FcShard`: each rank's column shard of the drafter fc ([M, 30720] x [30720, 6144] bf16, 4 ranks), on the config
  cuBLASLt's heuristic picks for the full fc at each of 1..8 and 16 rows, equals its columns of `F.linear(x, w)`
  (a row count with no accepted config is skipped: the ModelCore runs the stock fc there);
* `HeadPin`: the LM-head vocab shard ([M, 6144] x [6144, 50016] bf16) on `CFGS` at 7 / 8 / 14 / 16 rows equals
  `F.linear(x, w)`.

Both on a real-scale probe and on one whose 128-column blocks are scaled by 2^-12..2^12.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

_PKG = "tensorrt_llm._torch.modeling_v2.models.minimax_m3"
_TP = 4
_FC_K = 30720
_FC_N = 6144

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="the pinned configs are the GB300 (sm_103) cuBLASLt algos",
)


@pytest.fixture(scope="module")
def mods():
    from tensorrt_llm._torch.modeling_v2._native import load_target_ops
    from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

    try:
        load_target_ops(f"{_PKG}.minimax_m3_1_flash_nvfp4__sm_103__tp4")
    except NoTarget as exc:
        pytest.skip(str(exc))
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__tp4.ops.gemm import (  # noqa: E501
        m31_fc_shard,
        m31_head_pin,
    )

    op = m31_fc_shard.fc_shard_op()
    if op is None:
        pytest.skip("minimax_m31_fc_shard_gemm is not built")
    return SimpleNamespace(fc_shard=m31_fc_shard, head_pin=m31_head_pin, op=op)


def _probes(rows: int, k: int, seed: int):
    """A real-scale and a 2^+-12 block-scaled bf16 probe [rows, k] (128-column blocks)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(rows, k, generator=g)
    yield x.to(torch.bfloat16).cuda()
    e = torch.randint(-12, 13, (rows, (k + 127) // 128), generator=g).float()
    yield (x * torch.pow(2.0, e).repeat_interleave(128, dim=1)[:, :k]).to(torch.bfloat16).cuda()


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and torch.equal(a.view(torch.int16), b.view(torch.int16))


@pytest.fixture(scope="module")
def fc_weight():
    g = torch.Generator(device="cpu").manual_seed(7)
    return (torch.randn(_FC_N, _FC_K, generator=g) * 0.02).to(torch.bfloat16).cuda()


@pytest.mark.parametrize("rows", [1, 8, 16])
def test_fc_shard_columns_equal_the_full_fc(mods, fc_weight, rows):
    cols = _FC_N // _TP
    if rows not in mods.fc_shard.FcShard(fc_weight, fc_weight[:cols], None, mods.op).rows:
        pytest.skip(f"cuBLASLt offers no shard config at {rows} rows; the stock fc runs there")
    for rank in range(_TP):
        shard = mods.fc_shard.FcShard(
            fc_weight, fc_weight[rank * cols : (rank + 1) * cols].contiguous(), None, mods.op
        )
        for x in _probes(rows, _FC_K, 31 * rows + rank):
            want = F.linear(x, fc_weight)[:, rank * cols : (rank + 1) * cols]
            assert _same(shard.partial(x), want), f"rank {rank}, {rows} rows"


@pytest.mark.parametrize("rows", [7, 8, 14, 16])
def test_head_pin_equals_the_stock_head(mods, rows):
    hp = mods.head_pin
    assert rows in hp.CFGS
    g = torch.Generator(device="cpu").manual_seed(rows)
    w = (torch.randn(hp.VOCAB_SHARD, hp.HIDDEN, generator=g) * 0.02).to(torch.bfloat16).cuda()
    pin = hp.HeadPin(w, hp.CFGS, mods.op)
    for x in _probes(rows, hp.HIDDEN, 97 * rows):
        assert _same(pin(x), F.linear(x, w)), f"{rows} rows"


def test_head_pin_releases_the_head_weight(mods):
    """An installed pin keeps neither its head's weight nor a stale entry: after the head is released the weight is
    freed, and the next install drops the dead pin."""
    import gc
    import weakref

    hp = mods.head_pin
    head = torch.nn.Linear(
        hp.HIDDEN, hp.VOCAB_SHARD, bias=False, dtype=torch.bfloat16, device="cuda"
    )
    hp.install(hp.HeadPin(head.weight, hp.CFGS, mods.op))
    weight = weakref.ref(head.weight)
    x = torch.randn(8, hp.HIDDEN, dtype=torch.bfloat16, device="cuda")
    assert _same(hp.head(head, x), F.linear(x, head.weight))
    del head
    gc.collect()
    assert weight() is None
    hp.install(None)
    assert all(pin.weight is not None for pin in hp._ACTIVE.values())
