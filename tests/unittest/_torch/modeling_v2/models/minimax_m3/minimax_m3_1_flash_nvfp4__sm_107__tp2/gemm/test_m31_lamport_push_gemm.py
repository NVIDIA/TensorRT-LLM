# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OPROJ_PUSH_GEMM's o_proj GEMM (``kernels/lamport_push_gemm``) on the installed FlashInfer, one GPU.

The kernel is FlashInfer's CuTe DSL MXFP8 dense GEMM with a Lamport-push epilogue: it stores the product into the
current Lamport data slot's local and peer sections (selected by the flag word, mod 3) with every 32-bit word
0x80000000 replaced by +0. Here the six slot pointers are scratch buffers, so no collective is needed. The kernel has
no op wrapper (a rule-4 issue in the model code), so at every pinned o_proj tactic of 49..256 rows its rows are held to
a plain torch reference (the MXFP8 operands dequantized, the product in float64, rounded once to BF16), and the push
rule exactly: the product lands in the flag's slot only, identical in its local and peer sections, with no -0 word,
rows that are all zero (signed zeros) included.

The 2-rank boundary (the GEMM pushing into the real workspace, then the prepushed all-reduce) is certified by
``comm/_ar_prepushed_op_matrix.py``.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._native import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2.kernels import (  # noqa: E501
        lamport_push_gemm as lpg,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm import (
    mxfp8_cute_pinned_tactics as pin,
)

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp  # noqa: E402 — needs the path declared above

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)

N, K = 6144, 4096
ROWS = (49, 65, 128, 129, 256)
NEG_ZERO_WORD = -(2**31)


def _dequant(q: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    """fp32 [rows, cols] of MXFP8 codes ``q`` under the 128x4-swizzled UE8M0 scales of ``mxfp8_quantize(.., True)``."""
    rows, cols = q.shape
    kb = cols // 32
    r = torch.arange(rows, device=q.device).view(-1, 1)
    c = torch.arange(kb, device=q.device).view(1, -1)
    index = (
        (r // 128) * (kb // 4) * 512
        + (c // 4) * 512
        + (r % 32) * 16
        + ((r % 128) // 32) * 4
        + c % 4
    )
    e = sf.contiguous().view(torch.uint8).reshape(-1)[index].float()
    codes = q.contiguous().view(torch.float8_e4m3fn).float().view(rows, kb, 32)
    return (codes * torch.exp2(e - 127.0)[..., None]).view(rows, cols)


def _tactic(rows: int):
    return pin.TACTICS[(N, K, max(64, 1 << (rows - 1).bit_length()))]


@pytest.fixture(scope="module")
def operands():
    torch.ops.trtllm.mxfp8_quantize  # noqa: B018 - the stock quantize must be registered
    g = torch.Generator(device="cuda").manual_seed(7)
    w_bf16 = (torch.randn(N, K, device="cuda", generator=g) * 0.05).to(torch.bfloat16)
    w, w_sf = torch.ops.trtllm.mxfp8_quantize(w_bf16, True)
    return w, w_sf


@pytest.fixture(scope="module")
def launcher():
    # Only the slot addressing reads the workspace; every call below passes its own slots and flag.
    ws = torch.zeros(8, dtype=torch.int64, device="cuda")
    return lpg.LamportPushGemmLauncher(ws, 0, N, K, lambda addr: 0)


@pytest.mark.parametrize("flag", [0, 4])
@pytest.mark.parametrize("rows", ROWS)
def test_push_gemm_against_reference_and_push_rule(operands, launcher, rows, flag):
    w, w_sf = operands
    tactic = _tactic(rows)
    assert tactic[4] == 1, "the epilogue serves non-split-K tactics only"
    g = torch.Generator(device="cuda").manual_seed(rows)
    x = (torch.randn(rows, K, device="cuda", generator=g) * 4).to(torch.bfloat16)
    x[: rows // 8] = 0
    x[rows // 8 : rows // 4] = -0.0
    act, act_sf = torch.ops.trtllm.mxfp8_quantize(x, True)
    ref = (
        _dequant(act.view(rows, K), act_sf).double() @ _dequant(w.view(N, K), w_sf).double().T
    ).to(torch.bfloat16)

    sentinel = torch.tensor(0x7FC07FC0, dtype=torch.int32, device="cuda")
    scratch = sentinel.expand(6, rows, N // 2).contiguous()
    flag_word = torch.full((1,), flag, dtype=torch.int32, device="cuda")
    dummy = torch.empty((rows, N), dtype=torch.bfloat16, device="cuda")
    launcher.run(
        tactic,
        act,
        act_sf,
        w,
        w_sf,
        dummy,
        slots=[scratch[i].data_ptr() for i in range(6)],
        flag_addr=flag_word.data_ptr(),
    )
    torch.cuda.synchronize()
    slot = flag % 3
    # Exact (the push rule moves words, no arithmetic): the sections outside the flag's slot keep the sentinel, the
    # slot's local and peer sections hold the same words, and no word is the Lamport "empty" -0 marker.
    for i in range(6):
        if i // 2 != slot:
            assert bool((scratch[i] == sentinel).all().item()), f"section {i} outside slot {slot}"
    assert torch.equal(scratch[2 * slot], scratch[2 * slot + 1]), "local and peer sections differ"
    assert not bool((scratch[2 * slot] == NEG_ZERO_WORD).any().item())
    out = scratch[2 * slot].view(torch.bfloat16).view(rows, N)
    # Tolerance: element_ulp=2, rms_ulp=0.5 (units of 2^-8 of each row's largest magnitude): the E4M3 x E4M3 products
    # and their power-of-two block scales are exact in fp32; the kernel sums the 4096 of them in fp32 (random signs, an
    # error far below a BF16 ulp of the result) and rounds once to BF16, as the reference does from float64, so an
    # element lands at most one BF16 ulp from the reference (up to 2^-7 relative, two units). The push's +0 for a -0
    # word is equal in value. A wrong tile, scale or row is O(1) of the row scale.
    assert_within_ulp(out, ref, element_ulp=2.0, rms_ulp=0.5)
