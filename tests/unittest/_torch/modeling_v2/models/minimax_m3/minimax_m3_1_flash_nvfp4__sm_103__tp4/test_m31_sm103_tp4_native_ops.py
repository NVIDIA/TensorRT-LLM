# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-M3.1-Flash sm_103 tp4 ModelCore's native ops (csrc/) against their references, bit for bit, on one
sm_103 GPU:

* `minimax_m31_tp4_router_tc_rows` against the shared `trtllm::minimax_m3_router_tc` (logits and NVFP4 rows);
* `minimax_m31_tp4_producer_nvfp4_idxk` against the sm_107 DEP ModelCore's
  `minimax_m3_nvfp4_qkv_indexer_norm_rope_kv_insert` with NVFP4 index-K pages (every output and cache byte);
* `minimax_m31_tp4_sparse_decode_lc` against the shared `trtllm::minimax_m3_sparse_decode_lc` (rows and the MXFP8
  hand-off), with and without the block-table staging;
* `minimax_m31_tp4_select_token_major` (with and without the dependents release) against a reference of MSA's
  forced-tail selection written here: quantized-score ties, the forced last block, short-row padding and the
  token-major output;
* `minimax_m31_tp4_draft_ar_norm` with the other three ranks' pushes written into its workspace, against the one-shot
  Lamport sum (FP32 in rank order, a 0x80000000 word sent as 0, bf16 once) followed by flashinfer's fused add +
  RMSNorm.
"""

import importlib
from types import SimpleNamespace

import pytest
import torch

_PKG = "tensorrt_llm._torch.modeling_v2.models.minimax_m3"

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="the ModelCore's kernels run on sm_103",
)


def _target_ops(core: str):
    from tensorrt_llm._torch.modeling_v2._native import load_target_ops
    from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

    try:
        return load_target_ops(f"{_PKG}.{core}")
    except NoTarget as exc:
        pytest.skip(str(exc))


@pytest.fixture(scope="module")
def ops():
    tp4 = _target_ops("minimax_m3_1_flash_nvfp4__sm_103__tp4")
    import tensorrt_llm._torch.custom_ops  # noqa: F401  (registers the shared trtllm ops)

    return SimpleNamespace(
        router_tc_rows=tp4.minimax_m31_tp4_router_tc_rows,
        producer=tp4.minimax_m31_tp4_producer_nvfp4_idxk,
        draft_ar_norm=tp4.minimax_m31_tp4_draft_ar_norm,
        sparse_decode_lc=tp4.minimax_m31_tp4_sparse_decode_lc,
        select=tp4.minimax_m31_tp4_select_token_major,
        sparse_decode_lc_ref=torch.ops.trtllm.minimax_m3_sparse_decode_lc,
        router_tc=torch.ops.trtllm.minimax_m3_router_tc,
    )


# The producer test's reference is another ModelCore's kernel, loaded only by that test, which skips when the build
# does not carry that ModelCore.
@pytest.fixture(scope="module")
def producer_ref():
    return _target_ops(
        "minimax_m3_1_flash_nvfp4__sm_107__dep"
    ).minimax_m3_nvfp4_qkv_indexer_norm_rope_kv_insert


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    )


@pytest.mark.parametrize("rows", [17, 48])
@pytest.mark.parametrize("nvfp4", [False, True])
def test_router_tc_rows_matches_the_shared_router(ops, rows, nvfp4):
    k = 6144
    g = torch.Generator(device="cuda").manual_seed(rows)
    w = torch.randn(128, k, generator=g, device="cuda") * 0.02
    # A row stride wider than K, as a slice of the hidden states.
    x = (torch.randn(rows, k + 64, generator=g, device="cuda") * 30.0).to(torch.bfloat16)[:, :k]
    sf_scale = torch.tensor([448.0 * 6.0 / 8.0], device="cuda") if nvfp4 else None
    got = ops.router_tc_rows(x, w, sf_scale, False)
    want = ops.router_tc(x, w, sf_scale, False)
    assert len(got) == len(want)
    for a, b in zip(got, want):
        assert _same(a, b)


@pytest.mark.parametrize("tokens", [1, 33])
def test_producer_matches_the_nvfp4_index_k_page_producer(ops, producer_ref, tokens):
    heads_q, head_dim, page, pages, positions = 16, 128, 128, 16, 1024
    g = torch.Generator(device="cuda").manual_seed(tokens)
    packed = (torch.randn(tokens, (heads_q + 4) * head_dim, generator=g, device="cuda") * 3.0).to(
        torch.bfloat16
    )
    slots = torch.randperm(pages * page, generator=g, device="cuda")[:tokens].to(torch.int32)
    pos = torch.randint(0, positions, (tokens,), generator=g, device="cuda", dtype=torch.int32)
    kv_quant_scale = torch.rand(3, generator=g, device="cuda") * 2.0 + 0.1
    inv_freq = torch.pow(10000.0, -torch.arange(32, device="cuda", dtype=torch.float32) / 32)
    theta = torch.arange(positions, device="cuda", dtype=torch.float32)[:, None] * inv_freq[None, :]
    rotary_cos_sin = torch.stack([torch.cos(theta), torch.sin(theta)], dim=1).contiguous()
    norms = [
        (torch.randn(head_dim, generator=g, device="cuda") * 0.1).to(torch.bfloat16)
        for _ in range(4)
    ]

    def caches():
        return (
            torch.zeros(pages, 2, 1, page, head_dim // 2, dtype=torch.uint8, device="cuda"),
            torch.zeros(pages, 2, 1, page, head_dim // 16, dtype=torch.uint8, device="cuda"),
            torch.zeros(pages, 1, page, 72, dtype=torch.uint8, device="cuda"),
        )

    got_caches, want_caches = caches(), caches()
    got = ops.producer(
        packed, *got_caches, slots, kv_quant_scale, 1e-6, *norms, rotary_cos_sin, pos, False, True
    )
    want = producer_ref(
        packed, *want_caches, slots, kv_quant_scale, heads_q, 1, 1, head_dim, 64, 1e-6, *norms,
        rotary_cos_sin, pos,
    )  # fmt: skip
    for a, b in zip(list(got) + list(got_caches), list(want) + list(want_caches)):
        assert _same(a, b)


def _lamport_sum(parts: torch.Tensor) -> torch.Tensor:
    words = parts.contiguous().view(torch.int32)
    words = torch.where(words == -(2**31), torch.zeros_like(words), words)
    sent = words.view(torch.bfloat16).float()
    acc = sent[0]
    for r in range(1, sent.shape[0]):
        acc = acc + sent[r]
    return acc.to(torch.bfloat16)


@pytest.mark.parametrize("rows, rank", [(7, 0), (14, 3)])
def test_draft_ar_norm_matches_lamport_then_flashinfer(ops, rows, rank):
    flashinfer = pytest.importorskip("flashinfer")
    hidden, world, max_rows, empty = 6144, 4, 32, -(2**31)
    g = torch.Generator(device="cuda").manual_seed(rows + 97 * rank)
    parts = (torch.randn(world, rows, hidden, generator=g, device="cuda") * 3.0).to(torch.bfloat16)
    parts[:, :, ::17] = 0.0
    parts[:, :, 1::23] = -0.0
    residual = (torch.randn(rows, hidden, generator=g, device="cuda") * 13.0).to(torch.bfloat16)
    weight = (torch.randn(hidden, generator=g, device="cuda") * 0.2 + 1.0).to(torch.bfloat16)
    # Two parities of [max_rows, world, hidden / 2] words; the other ranks' pushes of parity 0 written in advance and
    # this rank's push landing through the same pointer.
    ws = torch.full((2, max_rows, world, hidden // 2), empty, dtype=torch.int32, device="cuda")
    pushed = parts.view(torch.int32)
    pushed = torch.where(pushed == empty, torch.zeros_like(pushed), pushed)
    for r in range(world):
        if r != rank:
            ws[0, :rows, r] = pushed[r]
    flags = torch.zeros(max_rows, dtype=torch.int32, device="cuda")
    got_residual = residual.clone()
    got = ops.draft_ar_norm(
        parts[rank].contiguous(), got_residual, weight, 1e-6, 0.0, ws, ws.data_ptr(), flags, rank, world,
        max_rows, False,
    )  # fmt: skip
    want = _lamport_sum(parts)
    want_residual = residual.clone()
    flashinfer.norm.fused_add_rmsnorm(want, want_residual, weight, 1e-6)
    assert _same(got, want)
    assert _same(got_residual, want_residual)
    # The exchange is re-armed and the rows' call parity rotated.
    assert bool((ws == empty).all())
    assert bool((flags[:rows] == 1).all())


@pytest.mark.parametrize("linear_softmax", [False, True])
@pytest.mark.parametrize("btsmem", [False, True])
def test_sparse_decode_lc_matches_the_shared_kernel(ops, linear_softmax, btsmem):
    seq_lens, dql, pages = (5000, 12345), 8, 128
    g = torch.Generator(device="cuda").manual_seed(int(linear_softmax) + 2 * int(btsmem))
    tokens = len(seq_lens) * dql
    max_blocks = max((s + 127) // 128 for s in seq_lens)
    q = (torch.randn(tokens, 16, 128, generator=g, device="cuda") * 2).to(torch.float8_e4m3fn)
    k = torch.randint(0, 256, (pages, 1, 128, 64), generator=g, device="cuda", dtype=torch.uint8)
    v = torch.randint(0, 256, (pages, 1, 128, 64), generator=g, device="cuda", dtype=torch.uint8)

    def scales():
        s = torch.rand(pages, 1, 128, 8, generator=g, device="cuda") * 3 + 0.05
        return s.to(torch.float8_e4m3fn).view(torch.uint8)

    k_sc, v_sc = scales(), scales()
    k_gs = torch.tensor([0.7], device="cuda")
    v_gs = torch.tensor([1.3], device="cuda")
    block_table = torch.randint(
        0, pages, (len(seq_lens), max_blocks), generator=g, device="cuda", dtype=torch.int32
    )
    seq = torch.tensor(seq_lens, dtype=torch.int32, device="cuda")
    topk = torch.full((tokens, 16), -1, dtype=torch.int32, device="cuda")
    for tok in range(tokens):
        req, off = divmod(tok, dql)
        n_blocks = (seq_lens[req] - dql + off + 1 + 127) // 128
        n = min(16, n_blocks)
        topk[tok, :n] = torch.sort(
            torch.randperm(n_blocks, generator=g, device="cuda")[:n]
        ).values.int()
    results = []
    for run in (ops.sparse_decode_lc, ops.sparse_decode_lc_ref):
        out = torch.zeros(tokens, 2048, dtype=torch.bfloat16, device="cuda")
        q8 = torch.zeros(128, 2048, dtype=torch.uint8, device="cuda")
        sf = torch.zeros(128 * 2048 // 32, dtype=torch.uint8, device="cuda")
        args = (q.view(torch.uint8), k, v, k_sc, v_sc, k_gs, v_gs, topk, block_table, seq, out, q8, sf, 16, dql,
                0.0883883, linear_softmax, False)  # fmt: skip
        if run is ops.sparse_decode_lc:
            run(*args, btsmem)
        else:
            run(*args, True)
        results.append((out, q8, sf))
    for a, b in zip(*results):
        assert _same(a, b)


def _f32(x: float) -> float:
    return torch.tensor(x, dtype=torch.float32).item()


def _select_ref(
    scores: torch.Tensor, row_n: torch.Tensor, rows_per_head: int, heads: int
) -> torch.Tensor:
    """MSA's forced-tail top-16 block select, token-major [rows_per_head, heads, 16]. Row r is (head r // R, row
    r % R). A row of n <= 16 columns selects 0..n-1 and pads with -1. A longer row always selects column n - 1 and
    ranks the other n - 1: each score is quantized to 16 bits over the row's [min, max], and a quantized tie goes to
    the lower column. The 16 ids are written ascending."""
    out = torch.full((rows_per_head, heads, 16), -1, dtype=torch.int32)
    scores = scores.cpu()
    for r, n in enumerate(row_n.tolist()):
        dst = out[r % rows_per_head, r // rows_per_head]
        if n <= 16:
            dst[:n] = torch.arange(n, dtype=torch.int32)
            continue
        nvm = n - 1
        v = scores[r, :nvm]
        lo, hi = v.min().item(), v.max().item()
        scale = _f32(65534.0 / _f32(hi - lo)) if hi > lo else 0.0
        bias = _f32(-lo * scale + 1.5)
        q = (v.double() * scale + bias).float().clamp(max=65535.0).to(torch.int64)
        ids = torch.arange(nvm, dtype=torch.int64)
        keys = q * 65536 + (65535 - ids)
        picked = 65535 - (torch.topk(keys, 15).values & 0xFFFF)
        dst[:] = torch.sort(torch.cat([picked, torch.tensor([nvm])])).values.to(torch.int32)
    return out


@pytest.mark.parametrize("cols", [257, 2000])
@pytest.mark.parametrize("release", [False, True])
def test_select_token_major_matches_the_reference(ops, cols, release):
    rows_per_head, heads = 4, 4
    rows = rows_per_head * heads
    g = torch.Generator(device="cuda").manual_seed(cols)
    scores = torch.randn(rows, cols, generator=g, device="cuda")
    # Exact ties, and scores a fraction of one quantization step apart, which tie once quantized.
    scores[:, ::7] = scores[:, :1]
    scores[:, 3::11] = scores[:, 1:2] + 1e-7
    scores[:, 5::11] = scores[:, 1:2]
    row_n = torch.randint(17, cols + 1, (rows,), generator=g, device="cuda", dtype=torch.int32)
    # Short rows (padded with -1) and a full-width row.
    row_n[0], row_n[5], row_n[10], row_n[15] = 5, 16, 1, cols
    # The forced last column has the row's lowest score; it is selected anyway.
    for r, n in enumerate(row_n.tolist()):
        scores[r, n - 1] = -1e4
    got = torch.full((rows, 1, 16), -1, dtype=torch.int32, device="cuda")
    ops.select(scores, row_n, got, rows_per_head, heads, release)
    want = _select_ref(scores, row_n, rows_per_head, heads)
    assert torch.equal(got.view(rows_per_head, heads, 16).cpu(), want)


def _mx_scale_probe(kernel_module: str, amax: torch.Tensor) -> torch.Tensor:
    """The ModelCore's in-kernel MXFP8 block quantization (`_mx_osc`, `_mx_words`) run on device for each block
    absolute max: [UE8M0 code, the E4M3 word of (amax, 0, -amax, 0)] per block."""
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    k = importlib.import_module(kernel_module)

    @cute.kernel
    def probe(a: cute.Tensor, out: cute.Tensor):
        i = cute.arch.thread_idx()[0]
        v = a[i]
        code, osc = k._mx_osc(v)
        words = k._mx_words([v, cutlass.Float32(0.0), -v, cutlass.Float32(0.0)], osc)
        out[i, 0] = code
        out[i, 1] = words[0]

    @cute.jit
    def run(a: cute.Tensor, out: cute.Tensor, n: cutlass.Constexpr):
        probe(a, out).launch(grid=(1, 1, 1), block=(n, 1, 1))

    out = torch.zeros(amax.numel(), 2, dtype=torch.int32, device="cuda")
    run(from_dlpack(amax), from_dlpack(out), amax.numel())
    torch.cuda.synchronize()
    return out


def _e4m3_word(values: torch.Tensor) -> int:
    return int.from_bytes(
        bytes(values.to(torch.float8_e4m3fn).view(torch.uint8).tolist()), "little"
    )


def _check_mx_scale_codes_0_and_1(kernel_module: str):
    # Adjacent blocks: amax 2^-130 rounds to scale code 0, amax 2^-118 to scale code 1 (scale 2^-126).
    amax = torch.tensor([2.0**-130, 2.0**-118], device="cuda")
    got = _mx_scale_probe(kernel_module, amax).cpu()
    assert got[:, 0].tolist() == [0, 1]
    # Code 0: every element of the block quantizes to a signed zero, never to NaN.
    assert got[0, 1].item() & 0x7F7F7F7F == 0
    # Code 1: the elements are scaled by 2^126.
    v = 2.0**-118
    assert got[1, 1].item() == _e4m3_word(torch.tensor([v, 0.0, -v, 0.0]) * 2.0**126)


def test_moe_mx_scale_codes_0_and_1():
    _check_mx_scale_codes_0_and_1(
        f"{_PKG}.minimax_m3_1_flash_nvfp4__sm_103__tp4.ops.m3_moe.m3_moe_kernel_b2lag"
    )
