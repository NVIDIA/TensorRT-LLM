# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Drive the fused Marlin NVFP4 GEMM and expert entries against their references on SM90.

Each cell packs random linear NVFP4 weights with ``repack_marlin_linear`` or
``repack_marlin_expert_slice`` (``gptq_marlin_repack``), runs the op and compares it with
the entry's reference, which decodes the packed operands. The cell also compares the op
with the linear W4A16 reference of the checkpoint values, so a packing error that the
decoder repeats still fails. One block scale in 16 is a subnormal E4M3 value. Both
references decode such a block as the kernels that run: to zero for Marlin, exactly for
the TC and WGMMA expert kernels. An expert cell with ``tc=False`` gives no TC workspace, so
the op runs the Marlin kernels at a TC shape. An expert cell with ``wgmma_ep`` gives a WGMMA
config for that EP size, and ``wgmma_sms`` an SM count below the one of the GPU. An expert
cell with ``padding`` gives expert id -1 to every slot of its last tokens, as the ModelCore
does for the padding rows of a CUDA graph. An expert cell with ``cancel`` makes the two slots
of each token cancel, as its reason says.

The guard tests of both entries run on the CPU. The guards read shapes, dtypes, devices and
data pointers, and the expert guard also reads the locks, so CPU and meta tensors stand for
the CUDA operands.
"""

import dataclasses
import math
from collections.abc import Callable

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.moe import (
    grouped_experts_reference,
    soft_clamped_relu2,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.nvfp4_marlin import (
    _MARLIN_OPS,
    _TC_MAX_SLOTS,
    Nvfp4MarlinWgmmaMoeConfig,
    _aligned_activation,
    _expert_branch,
    _marlin_route_align,
    _moe_block_size,
    make_tc_workspace,
    nvfp4_marlin_experts,
    nvfp4_marlin_mm,
    precompile_tc_experts,
    precompile_wgmma_experts,
    repack_marlin_expert_slice,
    repack_marlin_linear,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.nvfp4_w4a16 import (
    _dequant_linear_reference,
)
from tensorrt_llm.math_utils import pad_up

__extra_import_path__ = ["../../../.."]
from _validating import ULP, assert_within_ulp, certifying  # noqa: E402,F401

_ON_SM90 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
requires_sm90 = pytest.mark.skipif(
    not _ON_SM90, reason="the Marlin NVFP4 entries are certified on SM90"
)

_CLAMP = 10.0
#: The E4M3 byte of 2^-6, the smallest normal value; bytes 0x01-0x07 are subnormal.
_E4M3_MIN_NORMAL_BYTE = 0x08


@pytest.fixture(scope="module", autouse=True)
def marlin_ops_registered() -> None:
    """Fail every test here on SM90 if the build does not register a Marlin op.

    Every SM90 build registers these ops. A skip would hide a missing op or a wrong op name,
    and the ModelCore then uses the linear path without an error. Elsewhere only the guard
    tests run, and they need no op.
    """
    if not _ON_SM90:
        return
    missing = [name for name in _MARLIN_OPS if not hasattr(torch.ops.trtllm, name)]
    if missing:
        pytest.fail(f"this SM90 build does not register torch.ops.trtllm ops {missing}")


@pytest.fixture(scope="module")
def tc_kernels() -> None:
    """Compile the TC expert kernels once, as the ModelCore does at load."""
    precompile_tc_experts(torch.device("cuda", torch.cuda.current_device()))


@pytest.fixture(scope="module")
def wgmma_kernels() -> None:
    """Compile the WGMMA expert kernels and their routing once, as the ModelCore does at load."""
    local_experts = {
        cell.spec["num_local"] for cell in nvfp4_marlin_experts.CELLS if "wgmma_ep" in cell.spec
    }
    precompile_wgmma_experts(torch.device("cuda", torch.cuda.current_device()), local_experts)


def _input(*shape: int) -> torch.Tensor:
    # Exactly representable BF16 values.
    return ((torch.arange(math.prod(shape), device="cuda").reshape(shape) % 31 - 15) / 8).bfloat16()


def _nvfp4_linear(
    shape: tuple[int, ...], seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random linear NVFP4 weights, E4M3 block scales near 2^-6 and FP32 scale_2.

    One block scale in 16 is subnormal (bytes 0x01-0x07, k * 2^-9). The others are normal:
    2^-6 times 1, 1.25, 1.5 or 1.75. A subnormal block is then about a third of a normal
    block, so a wrong decode of it is far outside the band.
    """
    gen = torch.Generator(device="cuda").manual_seed(seed)
    *bank, n, k = shape
    packed = torch.randint(
        0, 256, (*bank, n, k // 2), generator=gen, dtype=torch.uint8, device="cuda"
    )
    blocks = (*bank, n, k // 16)
    steps = torch.randint(0, 4, blocks, generator=gen, device="cuda")
    normal = (2.0**-6 * (1 + steps / 4)).to(torch.float8_e4m3fn).view(torch.uint8)
    subnormal = torch.randint(1, 8, blocks, generator=gen, dtype=torch.uint8, device="cuda")
    is_subnormal = torch.randint(0, 16, blocks, generator=gen, device="cuda") == 0
    sf = torch.where(is_subnormal, subnormal, normal)
    scale_2 = (
        torch.linspace(0.125, 0.5, bank[0], dtype=torch.float32, device="cuda")
        if bank
        else torch.full([1], 0.3, dtype=torch.float32, device="cuda")
    )
    return packed, sf, scale_2


def _expert_routing(
    tokens: int, num_local: int, ep_rank: int, topk: int, all_remote: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    if all_remote:
        # Global ids below num_local * ep_rank belong to lower EP ranks.
        span = num_local * ep_rank
    else:
        total = num_local * (ep_rank + 1)
        # Leave one local expert without tokens when ep_rank > 0.
        span = total - 1 if ep_rank > 0 and num_local > 1 else total
    expert_ids = torch.tensor(
        [[(t * 3 + k) % span for k in range(topk)] for t in range(tokens)],
        dtype=torch.int32,
        device="cuda",
    )
    scores = torch.linspace(0.15, 0.85, tokens * topk, dtype=torch.float32, device="cuda")
    return expert_ids, scores.reshape(tokens, topk)


def _marlin_bank(
    packed: torch.Tensor, sf: torch.Tensor, scale_2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    experts = [
        repack_marlin_expert_slice(packed[e], sf[e], scale_2[e]) for e in range(packed.shape[0])
    ]
    return tuple(torch.stack(parts) for parts in zip(*experts))


def _linear_reference(
    packed: torch.Tensor, sf: torch.Tensor, scale_2: torch.Tensor, *, flush_subnormal: bool
) -> torch.Tensor:
    # The Marlin global scale is BF16, so the linear reference uses the BF16 scale_2 too.
    if flush_subnormal:
        # The Marlin kernels decode a block with a subnormal E4M3 scale to zero.
        sf = sf.masked_fill(sf < _E4M3_MIN_NORMAL_BYTE, 0)
    return _dequant_linear_reference(packed, sf, scale_2.bfloat16().float())


def _fp32_slot_checkpoint(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    ep_rank: int,
    clamp: float,
) -> torch.Tensor:
    """The expert loop of the TC and WGMMA kernels, written apart from the entry's reference.

    Each slot rounds the up output and the activation to BF16 and keeps its down output in
    FP32. The slots of a token add to the FP32 output in slot order.
    """
    num_local = up.shape[0]
    local = expert_ids.long() - ep_rank * num_local
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for slot in range(expert_ids.shape[1]):
        for e in range(num_local):
            rows = (local[:, slot] == e).nonzero().flatten()
            h = (x[rows].float() @ up[e].T).to(x.dtype)
            a = (soft_clamped_relu2(h, clamp).float() * scores[rows, slot, None]).to(x.dtype)
            out[rows] += a.float() @ down[e].T
    return out


@requires_sm90
@pytest.mark.parametrize("cell", nvfp4_marlin_mm.CELLS, ids=lambda c: c.why)
def test_nvfp4_marlin_mm_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    """Band: 8 BF16 ulps of the row maximum element-wise, 4 in relative RMS.

    Both sides use the same exact weights. The kernel reduces up to four split-K partial
    sums through its BF16 output, rounds the sum and then multiplies it by the BF16 global
    scale. Each of these roundings is at most half an ulp of the row maximum. A wrong tile,
    scale or permutation is off by the values themselves. Both comparisons are row by row.
    """
    rows, n, k = cell.spec["rows"], cell.spec["n"], cell.spec["k"]
    x = _input(rows, k)
    packed, sf, scale_2 = _nvfp4_linear((n, k), seed=101 + rows)
    n_pad, k_pad = pad_up(n, 128), pad_up(k, 64)
    weight, scale, global_scale = repack_marlin_linear(packed, sf, scale_2, n_pad, k_pad)
    args = (x, weight, scale, global_scale, n, k, n_pad, k_pad)
    certifying(nvfp4_marlin_mm)
    actual = nvfp4_marlin_mm(*args)
    assert actual.shape == (rows, n) and actual.dtype == torch.bfloat16
    # A collective such as the attention-DP allgather reads the output as raw memory.
    assert actual.is_contiguous()
    assert_within_ulp(actual, nvfp4_marlin_mm.reference(*args), element_ulp=8.0, rms_ulp=4.0)
    with true_fp32_matmul():
        linear = _linear_reference(packed, sf, scale_2, flush_subnormal=True)
        checkpoint = (x.float() @ linear.T).to(x.dtype)
    assert_within_ulp(actual, checkpoint, element_ulp=8.0, rms_ulp=4.0)
    if cell is nvfp4_marlin_mm.CELLS[0]:
        # The guard does not depend on the shape, so one cell checks it. The kernel reads
        # the global scale as BF16 bits; an FP32 one gives a wrong product.
        with pytest.raises(AssertionError):
            nvfp4_marlin_mm.is_valid(x, weight, scale, global_scale.float(), n, k, n_pad, k_pad)
        # The kernel reads `x` in 16-byte vectors. The op copies an `x` that starts 2 bytes
        # past a 16-byte boundary, so the call gives the same result.
        shifted = _at(x, 2)
        expected = nvfp4_marlin_mm.reference(*args)
        assert_within_ulp(
            nvfp4_marlin_mm(shifted, *args[1:]), expected, element_ulp=8.0, rms_ulp=4.0
        )


def _assert_tc_batch_invariant(
    tokens: int,
    latent: int,
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    rest: tuple,
) -> None:
    """The row of a token has the same bits alone and in steps of 3, 5, 20 and 64 tokens.

    The first m tokens of the cell form a step of m tokens, so the first and the last token
    of the step keep their input and routing. The TC kernels pick 4 or 8 warps per CTA from
    the grid and so from M: the 1024-pair cell runs 8 warps alone and 4 at M=64. The first
    token takes the first place in its groups and the last token a later place. Random BF16
    inputs make the FP32 sums inexact, so a K order that changes with M changes bits.
    """
    gen = torch.Generator(device="cuda").manual_seed(1222 + tokens)
    x = torch.randn((tokens, latent), generator=gen, device="cuda").bfloat16()

    def run(lo: int, hi: int) -> torch.Tensor:
        return nvfp4_marlin_experts(x[lo:hi], expert_ids[lo:hi], scores[lo:hi], *rest)

    alone = {}
    for m in (3, 5, 20, 64):
        if m > tokens:
            break
        step = run(0, m)
        for row in (0, m - 1):
            if row not in alone:
                alone[row] = run(row, row + 1)[0]
            assert torch.equal(step[row], alone[row]), f"token {row}: M=1 and M={m} differ"


@requires_sm90
@pytest.mark.usefixtures("tc_kernels", "wgmma_kernels")
@pytest.mark.parametrize("cell", nvfp4_marlin_experts.CELLS, ids=lambda c: c.why)
def test_nvfp4_marlin_experts_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    """Band: 8 BF16 ulps of the row maximum element-wise, 4 in relative RMS.

    Both sides use the same exact weights and round the up output and the activation to
    BF16. On the Marlin branch, both also round the down output of each slot to BF16; on the
    TC and WGMMA branches, both keep it in FP32. The Marlin kernels round each GEMM output
    twice (the FP32 sum, then the product with the BF16 global scale) and compute tanh
    through exp, so single elements of the activation move by one ulp. The down projection
    sums those changes over `inter` terms, so the error scales with the row maximum, not
    with each output element. A plain-torch model of these rounding points gives at most 2.5 ulps
    element-wise and 1.3 ulps relative RMS on the Marlin cells. Below h / clamp = 1/16 the
    Marlin activation uses h as the clamped value, which is the BF16 value of
    clamp * tanh(h / clamp). So a cell with a large clamp, where tanh through exp would give
    0, keeps the same band.

    The TC kernels round the up output once and keep the down output of each slot in FP32,
    so they have fewer rounding points than the Marlin kernels. Their tanh.approx.f32 and
    their clamped value for h / clamp below 1/16 move single elements of the activation by
    at most one ulp, as the tanh through exp of the Marlin activation does. So the same
    band applies. The WGMMA kernels round at the same points as the TC kernels and add the
    K products of each output in K order, so the same band applies to them too.
    """
    s = cell.spec
    tokens, num_local, ep_rank, topk = s["tokens"], s["num_local"], s["ep_rank"], s["topk"]
    inter, latent = s["inter"], s["latent"]
    all_remote = s.get("all_remote", False)
    clamp = s.get("clamp", _CLAMP)
    padding = s.get("padding", 0)
    x = _input(tokens, latent)
    expert_ids, scores = _expert_routing(tokens, num_local, ep_rank, topk, all_remote)
    if padding:
        expert_ids[-padding:] = -1
    up_packed, up_sf, up_s2 = _nvfp4_linear((num_local, inter, latent), seed=201 + tokens)
    down_packed, down_sf, down_s2 = _nvfp4_linear((num_local, latent, inter), seed=301 + tokens)
    if s.get("cancel"):
        # Expert 1 is expert 0 with the sign bit of each E2M1 down weight flipped. A power
        # of two as global scale keeps the FP32 sums of FC1 exact for the inputs of `_input`.
        for t in (up_packed, up_sf, down_sf):
            t[1] = t[0]
        down_packed[1] = down_packed[0] ^ 0x88
        up_s2.fill_(0.25)
        down_s2.fill_(0.25)
        scores[:, 1] = scores[:, 0] * (1 + 2.0**-7)
    up = _marlin_bank(up_packed, up_sf, up_s2)
    down = _marlin_bank(down_packed, down_sf, down_s2)
    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    workspace = torch.zeros(sms * 4, dtype=torch.int32, device="cuda")
    tc_workspace = make_tc_workspace(_TC_MAX_SLOTS, inter, "cuda") if s.get("tc", True) else None
    wgmma = (
        Nvfp4MarlinWgmmaMoeConfig(ep_size=s["wgmma_ep"], num_sms=s.get("wgmma_sms", sms))
        if "wgmma_ep" in s
        else None
    )
    args = (x, expert_ids, scores, *up, *down, workspace, tc_workspace, ep_rank, clamp, wgmma)
    certifying(nvfp4_marlin_experts)
    actual = nvfp4_marlin_experts(*args)
    assert actual.shape == (tokens, latent) and actual.dtype == torch.float32
    # Each branch fixes the order of each sum by the shape and the routing, so more calls on
    # the same input give the same bits. The TC branch sums the slots of a token in an order
    # that the shape fixes; with at most two local slots per token every order gives the
    # same bits, so the cells with more local slots per token catch an order that changes
    # between calls. The Marlin GEMMs split K by the place of a block in their grid; the cell
    # with inter 640 and latent 384 catches a routing that moves a pair between the blocks
    # of its expert. The WGMMA cells with topk 4 catch a slot sum whose order changes.
    for _ in range(5):
        assert torch.equal(nvfp4_marlin_experts(*args), actual)
    if _expert_branch(tokens, topk, inter, latent, tc_workspace, wgmma) == "tc":
        _assert_tc_batch_invariant(tokens, latent, expert_ids, scores, args[3:])
    band = dict(element_ulp=8.0, rms_ulp=4.0, ulp=ULP[torch.bfloat16])
    assert_within_ulp(actual, nvfp4_marlin_experts.reference(*args), **band)
    flush = _expert_branch(tokens, topk, inter, latent, tc_workspace, wgmma) == "marlin"
    # The Marlin GEMMs round the down output of each slot to BF16; the TC and WGMMA kernels
    # do not.
    loop = grouped_experts_reference if flush else _fp32_slot_checkpoint
    with true_fp32_matmul():
        checkpoint = loop(
            x,
            expert_ids,
            scores,
            _linear_reference(up_packed, up_sf, up_s2, flush_subnormal=flush),
            _linear_reference(down_packed, down_sf, down_s2, flush_subnormal=flush),
            ep_rank,
            clamp,
        )
    assert_within_ulp(actual, checkpoint, **band)
    if all_remote:
        assert not actual.any()
    if padding:
        assert not actual[-padding:].any()
    # Every layer shares one workspace that is zeroed once, so the op must leave it zeroed.
    assert not workspace.any()
    if cell is nvfp4_marlin_experts.CELLS[0]:
        # The guard does not depend on the shape, so one cell checks it. The kernels read
        # the global scales as BF16 bits; FP32 ones give a wrong product.
        bad = (x, expert_ids, scores, up[0], up[1], up[2].float(), *down)
        with pytest.raises(AssertionError):
            nvfp4_marlin_experts.is_valid(*bad, workspace, tc_workspace, ep_rank, clamp)
        # With one lock less than 4 per SM of this GPU, a CTA can use a lock past the end.
        with pytest.raises(AssertionError):
            nvfp4_marlin_experts.is_valid(*args[:9], workspace[:-1], *args[10:])
        # The kernels read `x` in vectors of up to 16 bytes. The op copies an `x` that starts
        # 2 bytes past a 16-byte boundary, so the call gives the same bits.
        assert torch.equal(nvfp4_marlin_experts(_at(x, 2), *args[1:]), actual)


def _align_reference(
    local_ids: torch.Tensor, num_local: int, block: int
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """The moe_align_block_size format with the pairs of each expert in ascending order."""
    n, device = local_ids.numel(), local_ids.device
    experts, order = torch.sort(local_ids.long(), stable=True)
    counts = torch.bincount(local_ids.long(), minlength=num_local + 1)
    padded = (counts + block - 1) // block * block
    pad = padded - counts
    sorted_ids = torch.full((n + (num_local + 1) * block,), n, dtype=torch.int32, device=device)
    sorted_ids[torch.arange(n, device=device) + (torch.cumsum(pad, 0) - pad)[experts]] = order.int()
    ends = torch.cumsum(padded, 0)
    starts = torch.arange(-(-sorted_ids.numel() // block), device=device) * block
    owner = torch.searchsorted(ends, starts, right=True)
    block_experts = torch.where(starts < ends[-1], owner, 0).int()
    return sorted_ids, block_experts, int(ends[num_local - 1])


# MV2-EXCEPTION(unit-test): the routing only reorders pair indices and its contract is
# bit-identity with this reference, the format that the Marlin MoE GEMMs read; the op cells
# above do not reach 991 local experts, many routing CTAs or one expert over many blocks.
@requires_sm90
@pytest.mark.parametrize(
    "tokens,topk,num_local,ep_rank,skew",
    [
        (65, 10, 256, 0, False),  # one routing CTA, the first Marlin M
        (2112, 10, 256, 1, False),  # 21 routing CTAs, mixed local and remote pairs
        (300, 10, 256, 0, True),  # every token on the same 10 experts: 30 blocks each
        (200, 8, 991, 0, False),  # the most local experts: 1024 histogram bins
        (1100, 2, 4, 1, False),  # the routing of the 2200-pair cells
    ],
)
def test_marlin_route_align(tokens: int, topk: int, num_local: int, ep_rank: int, skew: bool):
    """The Marlin routing writes the moe_align_block_size format in ascending pair order.

    The native op orders the pairs of an expert by atomic adds. This routing must give the
    one order that depends only on the routing, on every call.
    """
    gen = torch.Generator(device="cuda").manual_seed(tokens)
    total = num_local * (ep_rank + 2)  # experts of lower and higher EP ranks too
    if skew:
        expert_ids = (ep_rank * num_local + torch.arange(topk, device="cuda")).repeat(tokens, 1)
    else:
        noise = torch.rand(tokens, total, generator=gen, device="cuda")
        expert_ids = noise.argsort(dim=1)[:, :topk]
    expert_ids = expert_ids.int()
    scores = torch.rand(tokens, topk, generator=gen, device="cuda")
    block = _moe_block_size(tokens)
    local = expert_ids - ep_rank * num_local
    is_local = (local >= 0) & (local < num_local)
    local_ids = torch.where(is_local, local, num_local).reshape(-1)
    want_ids, want_experts, want_end = _align_reference(local_ids, num_local, block)
    first = _marlin_route_align(expert_ids, scores, ep_rank, num_local, block)
    local_scores, sorted_ids, block_experts, num_local_padded = first
    assert torch.equal(local_scores, torch.where(is_local, scores, 0.0))
    assert torch.equal(sorted_ids, want_ids)
    assert torch.equal(block_experts, want_experts)
    assert num_local_padded.tolist() == [want_end]
    again = _marlin_route_align(expert_ids, scores, ep_rank, num_local, block)
    assert all(torch.equal(a, b) for a, b in zip(again, first))


def _at(t: torch.Tensor, offset: int) -> torch.Tensor:
    """A contiguous copy of ``t`` whose data pointer is ``offset`` bytes past a 16-byte boundary."""
    size = t.element_size()
    buffer = torch.empty(t.numel() + 32 // size, dtype=t.dtype, device=t.device)
    skip = (offset - buffer.data_ptr()) % 16 // size
    out = buffer[skip : skip + t.numel()].view(t.shape).copy_(t)
    assert out.data_ptr() % 16 == offset
    return out


@pytest.mark.cpu_only
def test_marlin_ops_copy_an_activation_that_is_not_aligned() -> None:
    """Both ops give the kernels a row-major `x` at a 16-byte aligned address.

    A contiguous view that starts 2 bytes into its allocation stays there under
    `contiguous`, so the ops copy it. An aligned row-major `x` goes to the kernels as it is.
    """
    x = torch.arange(256, dtype=torch.float32).bfloat16().view(2, 128)
    shifted = _at(x, 2)
    assert shifted.is_contiguous() and shifted.contiguous().data_ptr() % 16 == 2
    copied = _aligned_activation(shifted)
    assert copied.data_ptr() % 16 == 0 and torch.equal(copied, x)
    assert _aligned_activation(x) is x
    strided = _aligned_activation(x.t())
    assert strided.is_contiguous() and torch.equal(strided, x.t())


@pytest.mark.cpu_only
def test_nvfp4_marlin_mm_rejects_operands_the_kernel_misreads() -> None:
    """Each refused call would make the Marlin kernel read wrong values or fault.

    The kernel reads the weight and scale words in 16-byte vectors from their pointers, and
    the stored bits of each tensor on one device. The op copies an `x` that is not aligned,
    so the guard takes it.
    """
    n = k = 128
    base = dict(
        x=torch.zeros(2, k, dtype=torch.bfloat16),
        weight=torch.zeros(k // 16, 2 * n, dtype=torch.int32),
        scale=torch.zeros(k // 16, n, dtype=torch.uint8).view(torch.float8_e4m3fn),
        global_scale=torch.ones(1, dtype=torch.bfloat16),
        size_n=n,
        size_k=k,
        size_n_pad=n,
        size_k_pad=k,
    )

    def check(**changes: torch.Tensor) -> None:
        nvfp4_marlin_mm.is_valid(**{**base, **changes})

    check()
    check(x=_at(base["x"], 2))
    with pytest.raises(AssertionError, match="16-byte aligned weight and scale"):
        check(weight=_at(base["weight"], 8))
    shifted_scale = _at(base["scale"].view(torch.uint8), 1).view(torch.float8_e4m3fn)
    with pytest.raises(AssertionError, match="16-byte aligned weight and scale"):
        check(scale=shifted_scale)
    with pytest.raises(AssertionError, match="negated"):
        check(x=torch._neg_view(base["x"]))
    # A meta tensor stands for one on another device.
    with pytest.raises(AssertionError, match="one device"):
        check(global_scale=base["global_scale"].to("meta"))


def _guard_expert_args(num_local: int = 4, inter: int = 128, latent: int = 128) -> dict:
    """CPU operands of `nvfp4_marlin_experts` that its guard takes: 2 tokens on 2 slots each,
    a step of the TC kernels."""
    return dict(
        x=torch.zeros(2, latent, dtype=torch.bfloat16),
        expert_ids=torch.tensor([[0, 5], [3, -1]], dtype=torch.int32),
        scores=torch.full((2, 2), 0.5),
        up_weight=torch.zeros(num_local, latent // 16, inter, dtype=torch.int64),
        up_scale=torch.zeros(num_local, latent // 16, inter // 4, dtype=torch.int32),
        up_global_scale=torch.ones(num_local, dtype=torch.bfloat16),
        down_weight=torch.zeros(num_local, inter // 16, latent, dtype=torch.int64),
        down_scale=torch.zeros(num_local, inter // 16, latent // 4, dtype=torch.int32),
        down_global_scale=torch.ones(num_local, dtype=torch.bfloat16),
        workspace=torch.zeros(4, dtype=torch.int32),
        tc_workspace=make_tc_workspace(_TC_MAX_SLOTS, inter, "cpu"),
        ep_rank=0,
        clamp=_CLAMP,
    )


@pytest.mark.cpu_only
def test_nvfp4_marlin_experts_rejects_operands_the_kernels_misread() -> None:
    """Each refused call would make a kernel read wrong values, fault or write over an operand.

    The Marlin routing reads the expert ids in their own dtype, and the TC grouping and the
    WGMMA slot sum convert them to int32, so only int32 ids mean the same expert to each
    kernel. The kernels subtract the first local id in 32-bit arithmetic. Every branch reads
    the weights in 16-byte vectors; the Marlin and WGMMA kernels read the scales in 16 bytes,
    the TC kernels in 8. The TC kernels store and load the activation buffer in 4-byte words.
    The kernels read the stored bits of every tensor on one device, and write the locks and
    the TC buffers while they read the operands. The Marlin MoE GEMMs start from zeroed locks.
    Meta tensors have no memory, so the guard does not compare their data pointers or read
    their locks.
    """
    base = _guard_expert_args()
    tc = base["tc_workspace"]

    def check(**changes: object) -> None:
        nvfp4_marlin_experts.is_valid(**{**base, **changes})

    check()
    check(tc_workspace=None)
    meta = {name: v.to("meta") if torch.is_tensor(v) else v for name, v in base.items()}
    meta["tc_workspace"] = make_tc_workspace(_TC_MAX_SLOTS, 128, "meta")
    nvfp4_marlin_experts.is_valid(**meta)
    # An int64 id of 2**32 is remote in the routing and expert 0 in the TC grouping.
    with pytest.raises(AssertionError, match="as int32"):
        check(expert_ids=base["expert_ids"].long())
    # 4 local experts of rank 2**29 - 1 end at global id 2**31 - 1; one rank more does not fit.
    check(ep_rank=2**29 - 1)
    with pytest.raises(AssertionError, match="int32 global id"):
        check(ep_rank=2**29)
    with pytest.raises(AssertionError, match="negated"):
        check(scores=torch._neg_view(base["scores"]))
    with pytest.raises(AssertionError, match="one device"):
        check(down_scale=base["down_scale"].to("meta"))
    with pytest.raises(AssertionError, match="one device"):
        check(tc_workspace=dataclasses.replace(tc, grp_scr=tc.grp_scr.to("meta")))
    with pytest.raises(AssertionError, match="aligned weights"):
        check(up_weight=_at(base["up_weight"], 8))
    # Scales 8 bytes past a 16-byte boundary suit the TC kernels only.
    scale_8 = _at(base["down_scale"], 8)
    check(down_scale=scale_8)
    with pytest.raises(AssertionError, match="16-byte aligned scales"):
        check(down_scale=scale_8, tc_workspace=None)
    with pytest.raises(AssertionError, match="8-byte aligned scales"):
        check(up_scale=_at(base["up_scale"], 4))
    with pytest.raises(AssertionError, match="4-byte words"):
        check(tc_workspace=dataclasses.replace(tc, activation=_at(tc.activation, 2)))
    # Two TC buffers in the same bytes, a TC buffer under `x`, and locks over the expert ids
    # or a TC buffer. Each one passes every other check.
    with pytest.raises(AssertionError, match="share no byte"):
        check(tc_workspace=dataclasses.replace(tc, grp_slot=tc.grp_tok))
    with pytest.raises(AssertionError, match="share no byte"):
        check(x=tc.activation[: 2 * 128].view(2, 128))
    with pytest.raises(AssertionError, match="share no byte"):
        check(workspace=base["expert_ids"].view(-1))
    with pytest.raises(AssertionError, match="share no byte"):
        check(workspace=tc.grp_exp[:4])
    # The CPU counts as one SM of 4 locks; a last lock of -1 makes the split-K reduction hang.
    with pytest.raises(AssertionError, match="zeroed locks"):
        check(workspace=torch.tensor([0, 0, 0, -1], dtype=torch.int32))
