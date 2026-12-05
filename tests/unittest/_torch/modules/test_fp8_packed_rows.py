# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fp8PackedRows: where the parts lie in the packed operand, what it holds, and that its GEMM columns are the
projections' own."""

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modules import fp8_packed_rows
from tensorrt_llm._torch.modules.fp8_packed_rows import Fp8PackedRows, packed_rows_linear
from tensorrt_llm._utils import is_sm_100f

_BLACKWELL = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_100f(), reason="requires Blackwell"
)


def _bf16(rows, cols, seed, scale=1.0, device="cpu"):
    gen = torch.Generator(device=device).manual_seed(seed)
    return (torch.randn(rows, cols, generator=gen, device=device) * scale).bfloat16()


def _fp8(weight):
    """The operands of an FP8 block-scale projection with the values of ``weight``."""
    own = Fp8PackedRows.pack([weight])
    return own.weight, own.weight_scale


def _exponents(weight_scale, blocks):
    """The scale exponent of every row and 128 columns."""
    words = torch.empty(weight_scale.shape, dtype=torch.int32, device=weight_scale.device)
    return words.copy_(weight_scale).view(torch.uint8)[:, :blocks].to(torch.int32) - 127


def _values(weight, weight_scale):
    exponent = _exponents(weight_scale, weight.shape[1] // 128)
    return torch.ldexp(weight.float(), exponent.repeat_interleave(128, dim=1))


def _relative_error(got, want):
    return (
        torch.linalg.vector_norm(got.float() - want.float())
        / torch.linalg.vector_norm(want.float())
    ).item()


@pytest.mark.cpu_only
@pytest.mark.parametrize("cols", [128, 640, 1024])
def test_bf16_rows_convert_in_128_row_blocks(cols):
    weight = _bf16(160, cols, 5)
    weight[:128, :128] = 0
    weight[130] *= 64
    packed = Fp8PackedRows.pack([weight])
    words = -(-cols // 512)
    assert packed.shape == (160, cols) and packed.ranges == ((0, 160),)
    assert packed.weight_scale.shape == (160, words) and packed.weight_scale.stride(0) == 1
    exponent = _exponents(packed.weight_scale, cols // 128)
    # One scale per 128-row block: the smallest power of two that holds the block's largest value.
    assert torch.equal(exponent[:128], exponent[:1].expand(128, -1))
    assert torch.equal(exponent[128:], exponent[128:129].expand(32, -1))
    amax = weight[128:].float().abs().view(32, cols // 128, 128).amax(dim=(0, 2))
    assert torch.all(amax <= 448 * torch.ldexp(torch.ones(()), exponent[128]))
    assert torch.all(amax > 224 * torch.ldexp(torch.ones(()), exponent[128]))
    values = _values(packed.weight, packed.weight_scale)
    assert torch.count_nonzero(values[:128, :128]) == 0
    assert _relative_error(values, weight) < 0.04
    # Converting the converted values changes nothing.
    again = Fp8PackedRows.pack([(packed.weight, packed.weight_scale)])
    assert torch.equal(_values(again.weight, again.weight_scale), values)


@pytest.mark.cpu_only
@pytest.mark.parametrize("indexer_scale", [0.125, 1.0, 8.0])
def test_fp8_parts_start_on_a_block_boundary_and_keep_their_values(indexer_scale):
    """[FP8 320 rows | BF16 160 rows | FP8 256 rows]: the BF16 rows follow the first part directly and share
    its last, half block; the second FP8 part lies behind 32 zero rows, from row 512."""
    first, gate = _fp8(_bf16(320, 640, 1)), _fp8(_bf16(256, 640, 2))
    indexer = _bf16(160, 640, 3, indexer_scale)
    packed = Fp8PackedRows.pack([first, indexer, gate])
    assert packed.ranges == ((0, 320), (320, 480), (512, 768)) and packed.shape == (768, 640)
    exponent = _exponents(packed.weight_scale, 5)
    for tile in range(6):
        rows = exponent[tile * 128 : (tile + 1) * 128]
        assert torch.equal(rows, rows[:1].expand_as(rows))
    values = _values(packed.weight, packed.weight_scale)
    assert torch.count_nonzero(values[480:512]) == 0
    # Blocks of an FP8 part alone keep its values.
    assert torch.equal(values[:256], _values(*first)[:256])
    assert torch.equal(values[512:], _values(*gate))
    # The shared block takes the larger scale; the FP8 rows keep their values, but for what a larger scale
    # moves below the E4M3 normal range, which is rounded to the smallest E4M3 step at that scale.
    shared = exponent[256] - _exponents(first[1], 5)[256]
    assert indexer_scale < 8 or torch.all(shared > 0)
    moved = (values[256:320] - _values(*first)[256:]).abs().view(64, 5, 128).amax(dim=(0, 2))
    assert torch.all(moved <= torch.ldexp(torch.ones(()), exponent[256] - 10))
    assert torch.count_nonzero(moved[shared <= 0]) == 0
    assert _relative_error(values[320:480], indexer) < 0.04
    # A row range from a 128-row boundary is an operand of its own: a view of the codes, the scales of its rows.
    for start, stop in ((0, 320), (512, 768), (256, 480)):
        part = packed[start:stop]
        assert part.shape == (stop - start, 640)
        assert part.weight.data_ptr() == packed.weight[start:stop].data_ptr()
        assert part.weight_scale.stride() == (1, stop - start)
        assert torch.equal(part.weight_scale, packed.weight_scale[start:stop])
        assert packed[start:stop] is part
    assert packed[:] is packed
    with pytest.raises(ValueError, match="128-row boundary"):
        packed[320:480]
    with pytest.raises(ValueError, match="128-row boundary"):
        packed[::2]


@pytest.mark.cpu_only
@pytest.mark.parametrize("chunk_elements", [1, 128 * 640, 3 * 128 * 640])
def test_rows_convert_in_chunks_of_whole_blocks(monkeypatch, chunk_elements):
    """The operand does not depend on how many 128-row blocks are converted at a time: chunks of one block, of
    three (the last chunk is short and ends in a partial block), and all rows at once."""
    parts = [
        _fp8(_bf16(320, 640, 1)),
        _bf16(160, 640, 3, 8.0),
        _fp8(_bf16(256, 640, 2)),
        _bf16(40, 640, 4),
    ]
    whole = Fp8PackedRows.pack(parts)
    assert whole.shape == (816, 640) and whole.ranges == (
        (0, 320),
        (320, 480),
        (512, 768),
        (768, 808),
    )
    monkeypatch.setattr(fp8_packed_rows, "_PACK_CHUNK_ELEMENTS", chunk_elements)
    chunked = Fp8PackedRows.pack(parts)
    assert chunked.ranges == whole.ranges
    assert torch.equal(chunked.weight.view(torch.uint8), whole.weight.view(torch.uint8))
    assert torch.equal(chunked.weight_scale, whole.weight_scale)
    assert chunked.weight_scale.stride() == whole.weight_scale.stride()
    bad = _bf16(300, 640, 5)
    bad[290, 7] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        Fp8PackedRows.pack([parts[0], bad])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_packing_holds_no_intermediate_of_the_operands_size():
    """Next to the operand, packing holds a few chunks of FP32 values on the GPU, not the FP32 values of the
    whole operand (4 bytes per element; several of them at once before the rows were converted in chunks)."""
    weights = [_bf16(n, 7168, n, device="cuda") for n in (2112, 192, 1536)]
    first, gate = _fp8(weights[0]), _fp8(weights[2])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    packed = Fp8PackedRows.pack([first, weights[1], gate])
    peak = torch.cuda.max_memory_allocated() - before
    assert packed.shape == (3840, 7168)
    operand = packed.weight.numel() + 4 * packed.weight_scale.numel()
    assert peak < operand + 12 * 4 * fp8_packed_rows._PACK_CHUNK_ELEMENTS
    assert peak < 2 * 4 * packed.weight.numel()


@pytest.mark.cpu_only
def test_rows_are_padded_to_whole_16_row_groups():
    packed = Fp8PackedRows.pack([_bf16(40, 128, 7)])
    assert packed.shape == (48, 128) and packed.ranges == ((0, 40),)
    assert torch.count_nonzero(_values(packed.weight, packed.weight_scale)[40:]) == 0


@pytest.mark.cpu_only
def test_rejects_what_the_gemms_do_not_take():
    codes, scale = _fp8(_bf16(96, 1024, 4))
    with pytest.raises(ValueError, match="float8_e4m3fn"):
        Fp8PackedRows(codes.view(torch.uint8), scale)
    with pytest.raises(ValueError, match="multiple of 16"):
        Fp8PackedRows(codes[:90], scale[:90])
    with pytest.raises(ValueError, match="MN-major"):
        Fp8PackedRows(codes, scale.contiguous())
    with pytest.raises(TypeError, match="BF16 matrix"):
        Fp8PackedRows.pack([_bf16(16, 128, 1).float()])
    with pytest.raises(ValueError, match="same K"):
        Fp8PackedRows.pack([_bf16(16, 128, 1), _bf16(16, 256, 2)])
    with pytest.raises(ValueError, match="same K"):
        Fp8PackedRows.pack([_bf16(16, 100, 1)])
    bad = _bf16(16, 128, 1)
    bad[3, 5] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        Fp8PackedRows.pack([bad])


@pytest.mark.cpu_only
def test_plain_rows_run_f_linear():
    weight, x = torch.randn(8, 16), torch.randn(3, 16)
    assert torch.equal(packed_rows_linear(x, weight), F.linear(x, weight))


@_BLACKWELL
@pytest.mark.parametrize("tokens", [1, 6, 24, 48, 300])
@torch.inference_mode()
def test_packed_gemm_columns_are_each_projections_gemm(tokens):
    """One GEMM on the packed rows gives, per FP8 projection, the values of that projection's own FP8 GEMM
    (another kernel tactic may differ in the last BF16 bit), and every part follows its BF16 values within the
    conversion's error. Row counts as a DSA layer packs them: an FP8 weight of 16.5 blocks, 160 BF16 rows of
    two small projections behind it, and an FP8 weight of 12 blocks from the next 128-row boundary."""
    import tensorrt_llm._torch.custom_ops  # noqa: F401 - registers torch.ops.trtllm

    cols = 2048
    weights = [_bf16(n, cols, tokens + n, cols**-0.5, "cuda") for n in (2112, 160, 1536)]
    # The BF16 rows are larger than the rows they share a block with.
    weights[1] *= 4
    first, gate = _fp8(weights[0]), _fp8(weights[2])
    packed = Fp8PackedRows.pack([first, weights[1], gate])
    assert packed.shape == (3840, cols) and packed.ranges == ((0, 2112), (2112, 2272), (2304, 3840))
    gen = torch.Generator(device="cuda").manual_seed(tokens)
    x = torch.randn(tokens, cols, generator=gen, device="cuda").bfloat16()
    out = packed.linear(x)
    assert out.shape == (tokens, 3840) and out.dtype == torch.bfloat16
    for (start, stop), weight in zip(packed.ranges, weights):
        assert _relative_error(out[:, start:stop], F.linear(x, weight)) < 0.06
    assert torch.count_nonzero(out[:, 2272:2304]) == 0
    for (start, stop), operands in ((packed.ranges[0], first), (packed.ranges[2], gate)):
        own = Fp8PackedRows(*operands).linear(x)
        assert _relative_error(out[:, start:stop], own) < 5e-3
        # The row range of the packed operand is that projection's GEMM.
        assert _relative_error(packed[start:stop].linear(x), own) < 5e-3
    # Written into a given tensor: the same kernel, the same values.
    into = torch.empty_like(out)
    assert packed.linear(x, out=into) is into
    assert torch.equal(into, out)
    with pytest.raises(ValueError, match="contiguous BF16"):
        packed.linear(x, out=torch.empty(tokens, 3840, device="cuda"))
    # Leading dimensions are kept.
    assert torch.equal(packed.linear(x.view(1, tokens, cols)), out.view(1, tokens, 3840))
