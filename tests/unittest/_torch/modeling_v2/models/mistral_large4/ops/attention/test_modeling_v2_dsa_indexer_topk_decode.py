# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU reference and guard tests for `ops/attention/dsa_indexer_topk_decode.py`."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_radix_topk_decode import (  # noqa: E501
    TOP_K,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.dsa_indexer_topk_decode import (  # noqa: E501
    build_decode_topk_selector,
    dsa_indexer_topk_decode,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="requires VR200/SM107",
)

_VERIFY_COLUMNS = (20480, 1048584)
_VERIFY_ROWS = tuple(range(4, 65, 4))
_SELECTORS: dict[tuple[int, bool], object] = {}


def _selector(width: int, enable_verify: bool):
    key = (width, enable_verify)
    sel = _SELECTORS.get(key)
    if sel is None:
        dev = torch.cuda.current_device()
        sel = _SELECTORS[key] = build_decode_topk_selector(
            dev,
            width,
            TOP_K,
            verify_columns=_VERIFY_COLUMNS if enable_verify else None,
            verify_rows=_VERIFY_ROWS if enable_verify else (),
        )
    return sel


@pytest.mark.parametrize(
    "cell",
    dsa_indexer_topk_decode.CELLS,
    ids=[c.why[:48] for c in dsa_indexer_topk_decode.CELLS],
)
def test_dsa_indexer_topk_decode_cells(cell, certifying) -> None:  # noqa: F811
    certifying(dsa_indexer_topk_decode)
    spec = cell.spec
    next_n, batch, width = spec["next_n"], spec["batch"], spec["width"]
    rows = batch * next_n
    sel = _selector(width, spec["enable_verify"])
    gen = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    logits = torch.randn((rows, width), dtype=torch.float32, device="cuda", generator=gen)
    kv_lens = torch.randint(
        TOP_K + next_n, width + 1, (batch,), dtype=torch.int32, device="cuda", generator=gen
    )
    out = torch.full((rows, TOP_K), -1, dtype=torch.int32, device="cuda")
    aux_idx = torch.empty((rows, 2048 * 16), dtype=torch.int32, device="cuda")
    aux_val = torch.empty((rows, 2048 * 16), dtype=torch.float32, device="cuda")
    ref = dsa_indexer_topk_decode.reference(
        logits, kv_lens, out, next_n, aux_idx, aux_val, selector=sel
    )
    got = dsa_indexer_topk_decode(logits, kv_lens, out, next_n, aux_idx, aux_val, selector=sel)
    assert got is out
    assert torch.equal(got.sort(dim=-1).values, ref.sort(dim=-1).values)


def test_dsa_indexer_topk_decode_guard() -> None:
    sel = _selector(32768, True)
    logits = torch.zeros((4, 32768), dtype=torch.float32, device="cuda")
    kv_lens = torch.tensor([32769], dtype=torch.int32, device="cuda")
    out = torch.empty((4, TOP_K), dtype=torch.int32, device="cuda")
    aux_idx = torch.empty((4, 2048 * 16), dtype=torch.int32, device="cuda")
    aux_val = torch.empty((4, 2048 * 16), dtype=torch.float32, device="cuda")
    with validating(dsa_indexer_topk_decode), pytest.raises(ValueError, match="seq_lens"):
        dsa_indexer_topk_decode(logits, kv_lens, out, 4, aux_idx, aux_val, selector=sel)
