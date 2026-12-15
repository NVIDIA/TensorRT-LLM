# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MLA decode split-KV plan (``ops/mla/mla_split_kv_plan``) over its cells: the device plan equals the op's
host reference integer for integer and writes no entry past its requests."""

import pytest
import torch
from _mla_dep16_inputs import driven_here

from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.ops.mla.mla_split_kv_plan import (  # noqa: E501
    mla_split_kv_plan,
)

__extra_import_path__ = ["../../../.."]
from _validating import validating  # noqa: E402

pytestmark = pytest.mark.skipif(
    not driven_here(mla_split_kv_plan), reason="mla_split_kv_plan.ARCHS"
)


@pytest.mark.parametrize(
    "cell", mla_split_kv_plan.CELLS, ids=[c.why for c in mla_split_kv_plan.CELLS]
)
def test_certified_cells(cell) -> None:
    spec = cell.spec
    lens = torch.tensor(spec["kv_lens"], dtype=torch.int32, device="cuda")
    batch = lens.numel()
    plan = torch.full((batch + 8,), -7, dtype=torch.int32, device="cuda")
    args = (lens, plan, batch, spec["rows_per_request"], spec["wave_clusters"])
    with validating(mla_split_kv_plan):
        got = mla_split_kv_plan(*args)
    assert got.tolist() == mla_split_kv_plan.reference(*args).tolist()
    assert bool((plan[batch:] == -7).all()), "the plan wrote past its requests"
