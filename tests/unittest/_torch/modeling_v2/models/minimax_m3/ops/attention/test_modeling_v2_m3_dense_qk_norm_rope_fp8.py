# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test (SM 10.7) for ops/attention/m3_dense_qk_norm_rope_fp8: the dense layers' FP8 q/k/v is held to the op's
reference, the BF16 ``fused_qk_norm_rope`` output cast to E4M3 (Q and K rounded to BF16 before E4M3, K is stored in
the FP8 cache, V is cast), and with ``kv_write`` the fused insert stores exactly the op's own K / V rows into the
layer's HND view of the pool (strided, as ``get_buffers`` returns it) and every row's Q into ``q_compact``.

Shapes: the op's ``CELLS`` (row counts) at the per-rank heads of the MiniMax-M3 sm_107 targets: tp4 (16 Q / 1 KV)
calls the op; tp2 (32 / 2) and tp8 (8 / 1) call the tp2 build of the same kernel
(``minimax_m3_sm107_tp2_dense_qk_norm_rope_fp8[_kv]``) directly, with no op wrapper, so their rows drive that kernel
against the same reference. All of them run NeoX RoPE with Gemma norms, the only variant the targets use.

Tolerance: one E4M3 code against the reference (derived at ``_check_fp8``); the insert is exact (a copy).
"""

import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers the trtllm ops)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m3_dense_qk_norm_rope_fp8 import (  # noqa: E501
    m3_dense_qk_norm_rope_fp8 as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops, has_op

if not torch.cuda.is_available():
    pytest.skip("the dense FP8 q/k/v op requires a CUDA device", allow_module_level=True)
if torch.cuda.get_device_capability() != (10, 7):
    pytest.skip("the sm_107 targets are certified on SM 10.7 only", allow_module_level=True)

D, ROT = 128, 64
#: Per-rank (Q, KV) heads of each target, and the kernel it calls without the op (None: through the op).
TARGETS = {
    2: (32, 2, "minimax_m3_sm107_tp2_dense_qk_norm_rope_fp8"),
    4: (16, 1, None),
    8: (8, 1, "minimax_m3_sm107_tp2_dense_qk_norm_rope_fp8"),
}
CELLS = [(tp, cell) for tp in TARGETS for cell in op.CELLS]
PAGES, LAYERS, LAYER, TPB = 16, 3, 1, 128


def _inputs(m: int, hq: int, hk: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    qkv = (torch.randn(m, (hq + 2 * hk) * D, device="cuda", generator=g) * 2).to(torch.bfloat16)
    pos = torch.randint(0, 1 << 20, (m,), device="cuda", generator=g, dtype=torch.int32)
    qw = (1 + 0.1 * torch.randn(D, device="cuda", generator=g)).to(torch.bfloat16)
    kw = (1 + 0.1 * torch.randn(D, device="cuda", generator=g)).to(torch.bfloat16)
    shape = (PAGES, LAYERS, 2, hk * TPB * D)
    raw = torch.randint(0, 256, shape, device="cuda", generator=g, dtype=torch.uint8)
    return (qkv, hq, hk, hk, ROT, 1e-6, qw, kw, 5e6, True, pos, True), raw, g


def _call(tp: int, args, kv_dest=()):
    kernel = TARGETS[tp][2]
    if kernel is None:
        return op(*args, *kv_dest)
    name = kernel + ("_kv" if kv_dest else "")
    if not has_op(name):
        pytest.skip(f"this build does not carry {name}")
    return getattr(family_ops(), name)(*args, *kv_dest)


def _layer(raw: torch.Tensor, hk: int, dtype=torch.uint8) -> torch.Tensor:
    """The layer's HND view [pages, 2, kv heads, TPB, 128] of a multi-layer pool, strided as get_buffers returns it."""
    return raw.view(dtype)[:, LAYER].view(PAGES, 2, hk, TPB, D)


def _check_fp8(out: torch.Tensor, ref: torch.Tensor, why: str) -> None:
    # Tolerance: atol=2**-9, rtol=2**-3 (one E4M3 code): kernel and reference both norm and rope in fp32 and round
    # to BF16, then to E4M3; their fp32 sums of squares over D=128 differ only in order (relative 128 * 2**-24) and
    # their RoPE sin / cos in the last fp32 bits, which moves the BF16 rounding by at most one BF16 ulp and so the
    # E4M3 rounding by at most one code (3 mantissa bits: 2**-3 of the value; 2**-9 is the subnormal step). V is a
    # cast of the same BF16 input (exact). A wrong head layout or a dropped norm / rotation is many codes.
    assert_close_to_reference(out.float(), ref.float(), atol=2**-9, rtol=2**-3, what=why[:40])


def _check_insert(raw, ours_raw, out, slots, live, hq, hk) -> None:
    """The pool holds exactly the op's own K / V rows of the live rows with a slot, and is untouched elsewhere.

    Tolerance: exact; the insert does no floating point arithmetic (it copies the op's E4M3 bytes into the slots)."""
    m = out.shape[0]
    k = out.view(torch.uint8)[:, hq * D : (hq + hk) * D].reshape(m, hk, D)
    v = out.view(torch.uint8)[:, (hq + hk) * D :].reshape(m, hk, D)
    rows = torch.arange(m, device="cuda")
    keep = (rows < live) & (slots >= 0)
    s = slots[keep].long()
    want = raw.clone()
    pool = _layer(want, hk)
    pool[s // TPB, 0, :, s % TPB] = k[keep]
    pool[s // TPB, 1, :, s % TPB] = v[keep]
    assert torch.equal(ours_raw, want)


@pytest.mark.parametrize("tp,cell", CELLS, ids=[f"tp{tp}-{c.why[:44]}" for tp, c in CELLS])
def test_certified_cells(tp, cell) -> None:
    hq, hk, _ = TARGETS[tp]
    m = cell.spec["m"]
    args, raw, g = _inputs(m, hq, hk, seed=m * 7 + hq)
    ref = op.reference(*args)
    if not cell.spec.get("kv_write"):
        _check_fp8(_call(tp, args), ref, cell.why)
        return
    slots = torch.randperm(PAGES * TPB, device="cuda", generator=g)[:m].to(torch.int32)
    q_compact = torch.empty(m, hq, D, device="cuda", dtype=torch.float8_e4m3fn)
    ours_raw = raw.clone()
    kv_dest = (_layer(ours_raw, hk, torch.float8_e4m3fn), slots, m, q_compact)
    out = _call(tp, args, kv_dest)
    _check_fp8(out, ref, cell.why)
    # Tolerance: exact; the Q compaction copies the op's own E4M3 Q bytes (no arithmetic).
    assert torch.equal(
        q_compact.view(m, hq * D).view(torch.uint8), out[:, : hq * D].view(torch.uint8)
    ), cell.why
    _check_insert(raw, ours_raw, out, slots, m, hq, hk)


#: Rows the fused insert must not store: (case, rows, live rows, a live row whose slot is the -1 sentinel).
_NO_SLOT = [
    ("padded rows past num_live_tokens (slot -1)", 8, 5, None),
    ("a live row whose slot is -1 (no write before the pool row)", 4, 4, 1),
]


@pytest.mark.parametrize("tp", list(TARGETS), ids=[f"tp{tp}" for tp in TARGETS])
@pytest.mark.parametrize("case,m,live,negative", _NO_SLOT, ids=[c[0][:32] for c in _NO_SLOT])
def test_guard_rows_without_a_slot_store_nothing(tp, case, m, live, negative) -> None:
    hq, hk, _ = TARGETS[tp]
    args, raw, g = _inputs(m, hq, hk, seed=m * 1000 + TPB + hq)
    slots = torch.randperm(PAGES * TPB, device="cuda", generator=g)[:m].to(torch.int32)
    slots[live:] = -1
    if negative is not None:
        slots[negative] = -1
    q_compact = torch.empty(m, hq, D, device="cuda", dtype=torch.float8_e4m3fn)
    ours_raw = raw.clone()
    out = _call(tp, args, (_layer(ours_raw, hk, torch.float8_e4m3fn), slots, live, q_compact))
    _check_fp8(out, op.reference(*args), case)
    _check_insert(raw, ours_raw, out, slots, live, hq, hk)
