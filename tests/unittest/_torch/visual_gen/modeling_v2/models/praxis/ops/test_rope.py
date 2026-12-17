# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The two-part float64 rotary table of Praxis-1 and its split-half partial rotation."""

import math

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.rope import (
    RotaryTable,
    apply_rope,
    rope_frequencies,
    rope_table,
)

pytestmark = pytest.mark.cpu_only

BASE = 26_000_000
TABLE_SIZE = 1_000_000


def test_frequencies_rotate_the_leading_pairs_only():
    freqs = rope_frequencies(dim=128, effective_dim=64, base=BASE)
    assert freqs.dtype == torch.float32 and freqs.shape == (64,)
    exponent = torch.arange(0, 64, 2).float() / 64
    assert torch.equal(freqs[:32], 1.0 / (BASE**exponent))
    assert freqs[0] == 1.0 and (freqs[32:] == 0).all()


@pytest.mark.parametrize("dim, effective_dim", [(128, 0), (128, 130), (128, 63), (127, 64)])
def test_frequencies_reject_invalid_dims(dim, effective_dim):
    with pytest.raises(ValueError):
        rope_frequencies(dim=dim, effective_dim=effective_dim, base=BASE)


def test_table_below_the_split_is_the_float32_rounded_angle():
    """For ``p < table_size`` the high part is 0: the table is ``cos`` and ``sin`` of ``p * f``."""
    freqs = rope_frequencies(dim=16, effective_dim=16, base=BASE).double()
    positions = torch.tensor([[0, 1, 17, 360, 129_601, TABLE_SIZE - 1]])
    table = rope_table(positions, freqs, table_size=TABLE_SIZE)
    angle = positions.to(torch.float32).double()[..., None] * freqs
    assert table.dtype == torch.float32 and table.shape == (1, 6, 8, 2)
    assert torch.equal(table[..., 0], angle.cos().float())
    assert torch.equal(table[..., 1], angle.sin().float())


def test_table_is_exact_far_beyond_float32_positions():
    """Encoder positions reach ~2M, where float32 positions and angles are far off."""
    freqs = rope_frequencies(dim=128, effective_dim=64, base=BASE)
    positions = torch.tensor([[1_000_000, 1_234_567, 2_073_601, 16_777_217, 33_554_435]])
    table = rope_table(positions, freqs.double(), table_size=TABLE_SIZE)
    # A position times a float32 frequency is exact in float64, and math.cos rounds correctly.
    expected = torch.tensor(
        [[[math.cos(p * f) for f in freqs.tolist()] for p in row] for row in positions.tolist()]
    )
    torch.testing.assert_close(table[..., 0], expected.float(), rtol=0, atol=2e-6)
    naive = (positions.float()[..., None] * freqs).cos()
    assert (naive - expected.float()).abs().max() > 1e-2


def test_rotary_table_uses_float64_copies_of_float32_frequencies():
    table = RotaryTable(dim=8, effective_dim=4, base=BASE, table_size=TABLE_SIZE)
    positions = torch.tensor([[3, 1_500_000]])
    for _ in range(2):  # the second call reads the cached float64 copy
        assert torch.equal(
            table(positions),
            rope_table(positions, table.frequencies.double(), table_size=TABLE_SIZE),
        )
    assert table.frequencies.dtype == torch.float32


def test_apply_rope_pairs_channel_j_with_j_plus_half():
    """A unit vector on channel j turns towards channel j + D/2; unrotated pairs pass through."""
    dim = 8
    freqs = rope_frequencies(dim=dim, effective_dim=4, base=100).double()
    table = rope_table(torch.tensor([[5]]), freqs, table_size=TABLE_SIZE)
    x = torch.eye(dim).view(1, dim, 1, dim)  # [B=1, H=8 unit vectors, N=1, D=8]
    out = apply_rope(x, table)[0, :, 0]
    cos, sin = table[0, 0, :, 0], table[0, 0, :, 1]
    for j in range(dim // 2):
        assert torch.equal(out[j, j], cos[j]) and torch.equal(out[j, j + dim // 2], sin[j])
        assert torch.equal(out[j + dim // 2, j], -sin[j])
    # Channels 2, 3, 6 and 7 have zero frequency: cos 1, sin 0.
    for j in (2, 3, 6, 7):
        assert torch.equal(out[j], x[0, j, 0])


def test_apply_rope_keeps_the_input_dtype():
    freqs = rope_frequencies(dim=16, effective_dim=8, base=BASE).double()
    table = rope_table(torch.arange(5)[None], freqs, table_size=TABLE_SIZE)
    x = torch.randn(1, 3, 5, 16, generator=torch.Generator().manual_seed(0)).bfloat16()
    out = apply_rope(x, table)
    assert out.dtype == torch.bfloat16
    expected = apply_rope(x.float(), table).bfloat16()
    assert torch.equal(out, expected)
