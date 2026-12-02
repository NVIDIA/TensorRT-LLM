# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test: the short-sequence identity selection (runtime policy ``short_sequence_identity``) is the stock table.

The check is the family's ``_m3_identity_selection_cases.check_identity_selection``: the real scorer with extreme FP8
operands at the TP2 geometry; every causally valid block scores finite and the stock selection is the identity table.
"""

import pytest
import torch

__extra_import_path__ = ["../../ops/attention"]
from _m3_identity_selection_cases import (  # noqa: E402 — needs the path declared above
    KINDS,
    SEQ_LENS,
    check_identity_selection,
)

HEADS = 2

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)


@pytest.mark.parametrize("seq_lens", SEQ_LENS)
@pytest.mark.parametrize("q_kind", KINDS)
@pytest.mark.parametrize("k_kind", KINDS)
def test_stock_selection_of_a_short_step_is_the_identity_table(seq_lens, q_kind, k_kind) -> None:
    check_identity_selection(seq_lens, q_kind, k_kind, heads=HEADS)
