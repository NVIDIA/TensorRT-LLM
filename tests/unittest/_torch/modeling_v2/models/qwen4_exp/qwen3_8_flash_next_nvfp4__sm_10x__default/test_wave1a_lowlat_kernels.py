# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Wave 1A low-latency kernel audit, numerical parity, and CUDA-graph microbench tests.

Covers all four Wave 1A opt-in switches (each default OFF = 0):
  1. DENSE-1 (`TRTLLM_QWEN4_EXP_TEP8_GEMV_K768`):
     `bf16_gemv_pdl` K=768 (`M=1, 4`, `N=2560`) and `low_m_bf16_mm` TEP8 shapes
     `(2064, 2560)`, `(2816, 2560)`, `(2560, 768)` at `M=1..16` (including `M=4, 8`).
  2. HEAD-1 (`TRTLLM_QWEN4_EXP_VERIFY_BF16_HEAD`):
     strictly greedy-only guard (`is_all_greedy_sample == True`; never engages on
     `temperature > 0` / `temperature_only` / `top_p` / `top_k` / penalties / logprobs /
     guided decoding / `return_context_logits=True`), channel 1 isolation from draft
     channel 0, `sharded_target_logits = False` reset, and exact `_step` wiring.
  3. QSA-K4 (`TRTLLM_QWEN4_EXP_QSA_INDEX_RPR56`):
     `qsa_index_scores_fp8_cute_flat` for `rows_per_request in (5, 6)` across stock
     non-compact and compact C1 index caches, partial groups, causal bounds, plus
     `_decode_index_scores` BF16 rpr56 gating.
  4. HC-1/2 (`TRTLLM_QWEN4_EXP_HC_MIX2_128CTA`):
     `_First2` static-weight TMA hoist (AST-checked: zero activations read before
     `griddepcontrol_wait()`, both cluster-scope mailbox acquire fences intact) +
     `_Mix2` 80-CTA `BLOCK_H_OPT=32` 1-wave kernel with TMA `sU`, SMEM reuse,
     K-chunked `ldmatrix`, and 2x16-element NVFP4 epilogue across `rows=4, 8, 12, 16, 32`.
"""

from __future__ import annotations

import ast
import contextlib
import inspect
import os
import statistics
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp import archs
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention import (
    qsa_index_scores_fp8 as idx_fp8_mod,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_index_scores_fp8 import (
    index_anchors_to_fp8,
    qsa_index_scores_fp8,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_index_scores_fp8_cute_flat import (  # noqa: E501
    qsa_index_rpr56_enabled,
    qsa_index_scores_fp8_cute_flat,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm.bf16_gemv_pdl import (
    TILING as GEMV_TILING,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm.bf16_gemv_pdl import bf16_gemv_pdl
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm.low_m_bf16_mm import low_m_bf16_mm
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm.low_m_bf16_mm import (
    plan as low_m_plan,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.hc import (
    qwen4_exp_hc_decode_rows_tc as hc_mod,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_nvfp4__sm_10x__default import (  # noqa: E501
    modeling as M,
)

_GPU = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != archs.SM_103,
    reason="Wave 1A GPU tests require SM103 (GB300)",
)

_BF16_ULP = 2**-7
_TEP8_SHAPES = (
    (2064, 2560),  # GDN in_proj (padded to 8)
    (2816, 2560),  # attention attn_in
    (2560, 768),  # attention o_proj / GDN out_proj
)


@contextlib.contextmanager
def _temp_env(key: str, value: str | None):
    prev = os.environ.get(key)
    if value is None:
        os.environ.pop(key, None)
    else:
        os.environ[key] = value
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = prev


def _assert_bf16_parity(out: torch.Tensor, ref: torch.Tensor, *, element_ulp: float = 4.0) -> None:
    """Same BF16 summation-order tolerance band as `test_modeling_v2_low_m_bf16_mm.py`."""
    assert out.shape == ref.shape and out.dtype == torch.bfloat16 and out.is_contiguous()
    diff = (out.float() - ref.float()).abs()
    row_scale = ref.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    max_ulp = float((diff / (row_scale * _BF16_ULP)).max().item())
    rms_ulp = float(
        (diff.pow(2).mean(dim=-1).sqrt() / (row_scale.squeeze(-1) * _BF16_ULP)).max().item()
    )
    assert max_ulp <= element_ulp and rms_ulp <= 2.0, (
        f"BF16 parity exceeded band: max_ulp={max_ulp:.2f} (<= {element_ulp}), "
        f"rms_ulp={rms_ulp:.2f} (<= 2.0)"
    )


def _bench_cuda_graph(fn, *, reps: int = 12, warmup: int = 5, samples: int = 25) -> float:
    """Median per-call latency in microseconds under CUDA-graph replay."""
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()
    times_us = []
    for _ in range(samples):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        e1.synchronize()
        times_us.append(e0.elapsed_time(e1) * 1e3 / reps)
    return statistics.median(times_us)


# =============================================================================
# 1. CPU-only Default-OFF Invariant, Guards & Static Safety Audits
# =============================================================================


@pytest.mark.cpu_only
def test_default_off_invariants_all_four_switches(monkeypatch):
    """When all 4 Wave 1A env vars are unset or '0', every switch is OFF and baseline paths run."""
    for env_name in (
        M.TEP8_GEMV_K768_ENV,
        M.VERIFY_BF16_HEAD_ENV,
        idx_fp8_mod._QSA_INDEX_RPR56_ENV,
        hc_mod.HC_MIX2_128CTA_ENV,
    ):
        monkeypatch.delenv(env_name, raising=False)

    # DENSE-1 default OFF
    core_tp8 = SimpleNamespace(one_rank=False, dp_size=1, attn_tp_size=8)
    assert M._tep8_gemv_k768(core_tp8) is False

    # HEAD-1 default OFF
    assert M._build_verify_bf16_head(object(), object(), object()) is None

    # QSA-K4 default OFF
    assert idx_fp8_mod._qsa_index_rpr56_enabled() is False
    assert qsa_index_rpr56_enabled() is False

    # HC-1/2 default OFF
    assert hc_mod._hc_mix2_128cta_enabled() is False

    # Explicit "0" also keeps every switch OFF.
    for env_name in (
        M.TEP8_GEMV_K768_ENV,
        M.VERIFY_BF16_HEAD_ENV,
        idx_fp8_mod._QSA_INDEX_RPR56_ENV,
        hc_mod.HC_MIX2_128CTA_ENV,
    ):
        monkeypatch.setenv(env_name, "0")

    assert M._tep8_gemv_k768(core_tp8) is False
    assert M._build_verify_bf16_head(object(), object(), object()) is None
    assert idx_fp8_mod._qsa_index_rpr56_enabled() is False
    assert qsa_index_rpr56_enabled() is False
    assert hc_mod._hc_mix2_128cta_enabled() is False


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "env_val, one_rank, dp_size, attn_tp_size, expected, warns",
    [
        (None, False, 1, 8, False, False),
        ("0", False, 1, 8, False, False),
        ("1", False, 1, 8, True, False),
        ("1", False, 1, 4, False, True),
        ("1", False, 8, 1, False, True),
        ("1", True, 1, 1, False, True),
    ],
)
def test_dense1_switch_and_dispatch(
    monkeypatch, env_val, one_rank, dp_size, attn_tp_size, expected, warns
):
    warned = []
    monkeypatch.setattr(M.logger, "warning", warned.append)
    if env_val is None:
        monkeypatch.delenv(M.TEP8_GEMV_K768_ENV, raising=False)
    else:
        monkeypatch.setenv(M.TEP8_GEMV_K768_ENV, env_val)
    core = SimpleNamespace(one_rank=one_rank, dp_size=dp_size, attn_tp_size=attn_tp_size)
    assert M._tep8_gemv_k768(core) is expected
    assert bool(warned) is warns

    # Dispatch check: default-OFF never calls bf16_gemv_pdl for K=768 and never passes tep8_low_m.
    calls = []
    monkeypatch.setattr(M, "bf16_gemv_pdl", lambda a, b, pdl: calls.append(("gemv", a.shape[0])))
    monkeypatch.setattr(
        M,
        "low_m_bf16_mm",
        lambda a, b, pdl, wide=0, tep8_low_m=False: calls.append(("low_m", wide, tep8_low_m)),
    )
    M._decode_projection(torch.zeros(4, 768), torch.zeros(768, 2560), wide=3, tep8_k768=False)
    assert calls == [("low_m", 3, False)]

    calls.clear()
    proj = M._tep8_projection_fn(3)
    proj(torch.zeros(4, 768), torch.zeros(768, 2560))
    proj(torch.zeros(8, 768), torch.zeros(768, 2560))
    proj(torch.zeros(4, 2560), torch.zeros(2560, 2816))
    assert calls == [("gemv", 4), ("low_m", 3, True), ("low_m", 3, True)]
    assert 768 in GEMV_TILING and GEMV_TILING[768] == (32, 2, 8)


@pytest.mark.cpu_only
def test_qsa_k4_decode_index_scores_bf16_gating(monkeypatch):
    """BF16 index scoring enables rpr=5,6 prefetch/group ONLY when TRTLLM_QWEN4_EXP_QSA_INDEX_RPR56=1."""
    calls = []
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(
        M,
        "qsa_paged_index_scores",
        lambda **kw: calls.append((kw.get("prefetch", False), kw["rows_per_request"])),
    )
    core = SimpleNamespace(
        tep_index_prefetch=True,
        index_key_fp8=False,
        compress_ratio=4,
        tep_fast=True,
        tep_index_rows32=True,
        tep_index_split=0,
    )
    ic = torch.zeros(1, 32, 1, 128, dtype=torch.bfloat16)
    bt = torch.zeros(4, 4, dtype=torch.int32)
    pos = torch.zeros(15, dtype=torch.int64)
    req = torch.zeros(15, dtype=torch.int32)

    # Default OFF: b=1 (rows=5) and b=3 (rows=15) stay on baseline rpr=1, prefetch=False.
    monkeypatch.delenv(idx_fp8_mod._QSA_INDEX_RPR56_ENV, raising=False)
    M._decode_index_scores(core, torch.zeros(5, 4, 128), ic, bt, pos[:5], req[:5], 32, 5, True)
    M._decode_index_scores(core, torch.zeros(15, 4, 128), ic, bt, pos, req, 32, 5, True)
    assert calls == [(False, 1), (False, 1)]

    # Enabled (=1): b=1,2 (rows=5,10 for p=5; 6,12 for p=6) take prefetch=True, rpr=p;
    # b=3 (rows=15) takes grouped rpr=5.
    calls.clear()
    monkeypatch.setenv(idx_fp8_mod._QSA_INDEX_RPR56_ENV, "1")
    M._decode_index_scores(core, torch.zeros(5, 4, 128), ic, bt, pos[:5], req[:5], 32, 5, True)
    M._decode_index_scores(core, torch.zeros(10, 4, 128), ic, bt, pos[:10], req[:10], 32, 5, True)
    M._decode_index_scores(core, torch.zeros(15, 4, 128), ic, bt, pos, req, 32, 5, True)
    M._decode_index_scores(core, torch.zeros(6, 4, 128), ic, bt, pos[:6], req[:6], 32, 6, True)
    assert calls == [(True, 5), (True, 5), (False, 5), (True, 6)]


@pytest.mark.cpu_only
def test_head1_greedy_only_guard_and_channel_isolation(monkeypatch):
    """HEAD-1 must NEVER trigger on temperature > 0 / non-greedy / penalty / logprob / guided /
    non-plain logits_processor / return_context_logits=True, and uses TPKeyExchange channel 1."""
    from tensorrt_llm._torch.modules import bf16_draft_head as bdh
    from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor

    assert M._VERIFY_KEY_EXCHANGE_CHANNEL == 1
    assert M._VERIFY_KEY_EXCHANGE_CHANNEL != bdh.KEY_EXCHANGE_CHANNEL

    # Build a CPU stand-in _VerifyBf16Head bypassing CUDA device allocation of sample().
    lm_head = SimpleNamespace(
        weight=torch.zeros(64, 2560, dtype=torch.bfloat16),
        tp_size=8,
        tp_rank=3,
        out_features=64,
        output_dtype=torch.bfloat16,
    )
    ch_calls = []

    class _FakeExchange:
        nranks = 8
        num_channels = 2

        def channel_protocol_args(self, channel: int):
            ch_calls.append(channel)
            return torch.zeros(1, dtype=torch.int32), [0] * 8, 512

    head = M._VerifyBf16Head(lm_head, _FakeExchange(), rows=8)
    assert ch_calls == [1]
    assert head.vocab_offset == 3 * 64
    assert head.max_rows == 8

    sampled = []
    monkeypatch.setattr(
        head,
        "sample",
        lambda x: sampled.append(x.shape[0]) or torch.arange(x.shape[0], dtype=torch.int32),
    )

    plain_lp = LogitsProcessor()
    widening_lp = M._WideningLogitsProcessor()
    worker_ok = SimpleNamespace(
        guided_decoder=None,
        verifies_on_target_shard=True,
        _verifies_target_by_argmax=lambda: True,
    )
    rows4 = torch.zeros((4, 2560), dtype=torch.bfloat16)

    def _meta(**kw):
        base = dict(
            is_all_greedy_sample=True,
            temperature_only=False,
            enable_penalty=False,
            can_hold_logprob_request=False,
            has_logprob_request=False,
        )
        base.update(kw)
        return SimpleNamespace(**base)

    # Strictly greedy batch -> fires and returns int32 [4].
    toks = head.verify_tokens(worker_ok, lm_head, plain_lp, _meta(), rows4)
    assert toks is not None and toks.dtype == torch.int32 and toks.shape == (4,)
    assert sampled == [4]

    # Temperature > 0 (e.g. AgentX default temperature=1.0 -> is_all_greedy_sample=False,
    # temperature_only=True) -> MUST NOT fire!
    sampled.clear()
    assert (
        head.verify_tokens(
            worker_ok,
            lm_head,
            plain_lp,
            _meta(is_all_greedy_sample=False, temperature_only=True),
            rows4,
        )
        is None
    )
    # Non-greedy general sampling (top_p / top_k) -> MUST NOT fire!
    assert (
        head.verify_tokens(worker_ok, lm_head, plain_lp, _meta(is_all_greedy_sample=False), rows4)
        is None
    )
    # Penalties, logprobs, guided decoding, relaxed acceptance, non-plain logits_processor,
    # rows > max_rows, wrong head -> MUST NOT fire!
    assert (
        head.verify_tokens(worker_ok, lm_head, plain_lp, _meta(enable_penalty=True), rows4) is None
    )
    assert (
        head.verify_tokens(
            worker_ok, lm_head, plain_lp, _meta(can_hold_logprob_request=True), rows4
        )
        is None
    )
    assert (
        head.verify_tokens(worker_ok, lm_head, plain_lp, _meta(has_logprob_request=True), rows4)
        is None
    )
    worker_guided = SimpleNamespace(
        guided_decoder=object(),
        verifies_on_target_shard=True,
        _verifies_target_by_argmax=lambda: True,
    )
    assert head.verify_tokens(worker_guided, lm_head, plain_lp, _meta(), rows4) is None
    worker_relaxed = SimpleNamespace(
        guided_decoder=None,
        verifies_on_target_shard=True,
        _verifies_target_by_argmax=lambda: False,
    )
    assert head.verify_tokens(worker_relaxed, lm_head, plain_lp, _meta(), rows4) is None
    assert head.verify_tokens(worker_ok, lm_head, widening_lp, _meta(), rows4) is None
    assert (
        head.verify_tokens(
            worker_ok, lm_head, plain_lp, _meta(), torch.zeros((9, 2560), dtype=torch.bfloat16)
        )
        is None
    )
    assert head.verify_tokens(worker_ok, lm_head, plain_lp, None, rows4) is None
    assert sampled == []


@pytest.mark.cpu_only
def test_head1_step_wiring_clears_sharded_flag_and_respects_context_logits(monkeypatch):
    """`_step` clears `sharded_target_logits`, passes `_ShardVerifyLogits`, swaps placeholder on
    output, and skips `_VerifyBf16Head` when `return_context_logits=True`."""
    cls = M.ModelingV2Qwen38FlashNextNvfp4Sm10xDefault
    shell = cls.__new__(cls)
    torch.nn.Module.__init__(shell)
    shell.one_rank = False
    shell._dp_head_shard = None
    shell.lm_head = SimpleNamespace()

    from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor

    shell.logits_processor = LogitsProcessor()
    shell.draft_model = SimpleNamespace(mtp_layers=[SimpleNamespace(spec_metadata=None)])

    fake_placeholder = torch.full((8, 1), float("nan"), dtype=torch.float32)
    verify_calls = []

    class _StubVerifyHead:
        placeholder = fake_placeholder

        def verify_tokens(self, worker, lm_head, lp, spec_md, head_rows):
            verify_calls.append(head_rows.shape[0])
            return torch.tensor([11, 22, 33, 44], dtype=torch.int32)

    shell._verify_bf16_head = _StubVerifyHead()
    shell.model = type(
        "_Core",
        (),
        {
            "vocab": 248320,
            "begin_step": staticmethod(lambda *a, **kw: None),
            "split_spec_output": staticmethod(lambda x: x),
            "__call__": staticmethod(
                lambda **kw: (
                    torch.zeros(4, 2560, dtype=torch.bfloat16),
                    torch.zeros(4, 2560, dtype=torch.bfloat16),
                )
            ),
        },
    )()

    seen_logits = []
    seen_sharded_flag = []

    class _StubWorker:
        key_exchange = None

        def __call__(self, **kw):
            seen_logits.append(kw["logits"])
            seen_sharded_flag.append(kw["spec_metadata"].sharded_target_logits)
            return {"logits": kw["logits"]}

    shell.spec_worker = _StubWorker()
    monkeypatch.setattr(M, "_head_rows", lambda core, gids, final: final)
    monkeypatch.setattr(
        shell.logits_processor,
        "forward",
        lambda rows, lm_head, am, gather: torch.zeros(rows.shape[0], 16),
    )

    attn_md = SimpleNamespace(num_contexts=0, padded_num_tokens=None)
    spec_md = SimpleNamespace(gather_ids=None, sharded_target_logits=True)
    out = shell._step(
        attn_md,
        input_ids=torch.zeros(4, dtype=torch.int32),
        position_ids=torch.zeros(4, dtype=torch.int32),
        return_context_logits=False,
        spec_metadata=spec_md,
    )
    assert verify_calls == [4]
    assert seen_sharded_flag == [False]
    assert isinstance(seen_logits[0], M._ShardVerifyLogits)
    assert seen_logits[0].source == M.VERIFY_BF16_HEAD_ENV
    assert torch.equal(
        seen_logits[0].select_tokens(spec_md), torch.tensor([11, 22, 33, 44], dtype=torch.int32)
    )
    assert isinstance(out["logits"], torch.Tensor) and out["logits"].shape == (4, 1)

    # With return_context_logits=True, _VerifyBf16Head MUST NOT engage.
    verify_calls.clear()
    seen_logits.clear()
    out_ctx = shell._step(
        attn_md,
        input_ids=torch.zeros(4, dtype=torch.int32),
        position_ids=torch.zeros(4, dtype=torch.int32),
        return_context_logits=True,
        spec_metadata=SimpleNamespace(gather_ids=None, sharded_target_logits=False),
    )
    assert verify_calls == []
    assert isinstance(out_ctx["logits"], torch.Tensor) and out_ctx["logits"].shape == (4, 16)


@pytest.mark.cpu_only
def test_hc1_first2_reads_zero_activations_before_pdl_wait():
    """Static AST audit: `_First2.kernel` must read ZERO activation tensors (`mHc`, `mInj`,
    `mBlock`, `mShared`, `mGate`, `mTopW`, `mTopRows`) before `griddepcontrol_wait()`, and keep
    both cluster-scope mailbox waits + acquire fences intact."""
    src_path = Path(inspect.getsourcefile(hc_mod))
    tree = ast.parse(src_path.read_text(), filename=str(src_path))
    first2_kernel = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "_First2":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "kernel":
                    first2_kernel = item
    assert first2_kernel is not None

    wait_lines = [
        n.lineno
        for n in ast.walk(first2_kernel)
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "cute.arch.griddepcontrol_wait"
    ]
    assert len(wait_lines) == 1, (
        f"expected 1 griddepcontrol_wait in _First2.kernel, got {wait_lines}"
    )
    wait_line = wait_lines[0]

    activation_names = {"mHc", "mInj", "mBlock", "mShared", "mGate", "mTopW", "mTopRows"}
    pre_wait_act_refs = [
        (n.lineno, n.id)
        for n in ast.walk(first2_kernel)
        if isinstance(n, ast.Name) and n.id in activation_names and n.lineno < wait_line
    ]
    assert not pre_wait_act_refs, (
        f"_First2.kernel touches activation tensors before griddepcontrol_wait() (line {wait_line}): "
        f"{pre_wait_act_refs}"
    )

    # Confirm both cluster-scope mailbox waits + acquire fences remain intact.
    waits = [
        ast.unparse(n)
        for n in ast.walk(first2_kernel)
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "prims.mbarrier_try_wait_parity"
    ]
    fences = [
        ast.unparse(n)
        for n in ast.walk(first2_kernel)
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "prims.fence_sync_restrict"
    ]
    assert len(waits) == 2 and all(
        "MBarrierScope.CLUSTER" in w and "MemOrder.RELAXED" in w for w in waits
    )
    assert len(fences) == 2 and all("MemOrder.ACQUIRE" in f for f in fences)


# =============================================================================
# 2. GPU Numerical Parity + Microbench Tests (SM103 / Blackwell)
# =============================================================================


@_GPU
@pytest.mark.parametrize("m", [1, 4])
@pytest.mark.parametrize("pdl", [True, False])
def test_dense1_bf16_gemv_pdl_k768_parity(m: int, pdl: bool):
    """DENSE-1: `bf16_gemv_pdl` K=768 (`N=2560`, `M=1, 4`) matches FP32 reference within BF16 ULP."""
    g = torch.Generator(device="cuda").manual_seed(100 + m + int(pdl))
    a = torch.randn(m, 768, generator=g, device="cuda").to(torch.bfloat16)
    w = (torch.randn(2560, 768, generator=g, device="cuda") * (768**-0.5)).to(torch.bfloat16)
    b = w.t()
    bf16_gemv_pdl.is_valid(a, b, pdl)
    out = bf16_gemv_pdl(a, b, pdl)
    with true_fp32_matmul():
        ref = (a.float() @ b.float()).to(torch.bfloat16)
    _assert_bf16_parity(out, ref)


@_GPU
@pytest.mark.parametrize("n, k", _TEP8_SHAPES)
@pytest.mark.parametrize("m", [1, 2, 4, 8, 12, 16])
def test_dense1_low_m_bf16_mm_tep8_parity_and_plans(n: int, k: int, m: int):
    """DENSE-1: `low_m_bf16_mm(..., wide=3, tep8_low_m=True)` matches FP32 ref and env=0 baseline."""
    p_on = low_m_plan(m, n, k, wide=3, tep8_low_m=True)
    if (n, k) == (2560, 768) and m <= 4:
        assert p_on.kind == "direct", p_on
    elif (n, k) in ((2064, 2560), (2816, 2560)) and m <= 2:
        assert p_on.kind == "direct", p_on
    else:
        assert p_on.kind == "splitk", p_on

    g = torch.Generator(device="cuda").manual_seed(2000 + m * 31 + n)
    a = torch.randn(m, k, generator=g, device="cuda").to(torch.bfloat16)
    w = (torch.randn(n, k, generator=g, device="cuda") * (k**-0.5)).to(torch.bfloat16)
    b = w.t()

    out_on = low_m_bf16_mm(a, b, pdl=True, wide=3, tep8_low_m=True)
    out_off = low_m_bf16_mm(a, b, pdl=True, wide=3, tep8_low_m=False)
    with true_fp32_matmul():
        ref = (a.float() @ b.float()).to(torch.bfloat16)
    _assert_bf16_parity(out_on, ref)
    _assert_bf16_parity(out_off, ref)

    # Also test `_decode_projection` routing at M=4 (bf16_gemv_pdl) and M=8 (low_m_bf16_mm split-K).
    if m in (4, 8):
        proj_on = M._decode_projection(a, b, wide=3, tep8_k768=True)
        proj_off = M._decode_projection(a, b, wide=3, tep8_k768=False)
        _assert_bf16_parity(proj_on, ref)
        _assert_bf16_parity(proj_off, ref)


def _build_qsa_case(
    req_lens: list[int],
    rpr: int,
    *,
    compact: bool,
    table: int = 256,
    tpb: int = 32,
    cr: int = 4,
    seed: int = 42,
    total_rows: int | None = None,
):
    """Build realistic FP8 index-scoring operands for `rpr` rows/request (or partial last group)."""
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(seed)
    n_req = len(req_lens)
    pages_each = [(seq_len // tpb) + 1 for seq_len in req_lens]
    pool_pages = sum(pages_each) + 4
    bt = torch.full((n_req, table), -1, dtype=torch.int32, device=dev)
    ids = torch.randperm(pool_pages, generator=g, device=dev).to(torch.int32)
    cur = 0
    for r, npg in enumerate(pages_each):
        bt[r, :npg] = ids[cur : cur + npg]
        cur += npg

    pos_parts, req_parts = [], []
    for r, seq_len in enumerate(req_lens):
        pos_parts.append(
            torch.arange(
                max(seq_len - rpr, 0), max(seq_len - rpr, 0) + rpr, device=dev, dtype=torch.int64
            )
        )
        req_parts.append(torch.full((rpr,), r, device=dev, dtype=torch.int32))
    pos = torch.cat(pos_parts)
    req = torch.cat(req_parts)
    if total_rows is not None:
        pos = pos[:total_rows].contiguous()
        req = req[:total_rows].contiguous()
    rows = pos.numel()

    if compact:
        icache = (
            torch.randn(
                (pool_pages, tpb // cr, 1, 128), generator=g, device=dev, dtype=torch.float16
            )
            .to(torch.float8_e4m3fn)
            .contiguous()
        )
    else:
        raw = torch.randn((pool_pages, tpb, 2, 128), generator=g, device=dev, dtype=torch.bfloat16)
        icache = raw[:, :, :1]
        eff_lens = [max(seq_len, max(seq_len - rpr, 0) + rpr) for seq_len in req_lens]
        every = torch.cat(
            [
                torch.arange(cr - 1, el, cr, device=dev, dtype=torch.int64)
                for el in eff_lens
                if el >= cr
            ]
        )
        owners = torch.cat(
            [
                torch.full((el // cr,), r, device=dev, dtype=torch.int32)
                for r, el in enumerate(eff_lens)
                if el >= cr
            ]
        )
        if every.numel() > 0:
            index_anchors_to_fp8(icache, bt, owners, every, tpb, cr)

    scratch = torch.randn((rows, 6, 128), generator=g, device=dev, dtype=torch.bfloat16)
    q = scratch[:, :4]  # strided row layout matching production model
    return q, icache, bt, pos, req


@_GPU
@pytest.mark.parametrize("rpr", [5, 6])
@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("early", [False, True])
def test_qsa_k4_rpr56_parity_vs_row_by_row_and_fp64(rpr: int, compact: bool, early: bool):
    """QSA-K4: `qsa_index_scores_fp8_cute_flat` (`rpr=5, 6`) matches baseline ROW_BY_ROW bitwise
    and float64 reference across compact/non-compact caches, odd vis, vis=0, and partial groups."""
    # Mix of short, odd-vis, zero-vis (len=2 -> vis=0), tile-boundary crossing (256+ blocks), and long seqs.
    lens = [2, 19, 255, 257, 513, 1029, 2048, 3077]
    q, icache, bt, pos, req = _build_qsa_case(
        lens, rpr, compact=compact, table=256, seed=300 + rpr * 10 + int(compact)
    )
    max_blocks = bt.shape[1] * 32 // 4

    with _temp_env(idx_fp8_mod._QSA_INDEX_RPR56_ENV, "0"):
        ref_triton = qsa_index_scores_fp8(
            q, icache, bt, pos, req, 32, 4, True, False, rows_per_request=rpr, early=early
        )
    ref_fp64 = qsa_index_scores_fp8.reference(
        q, icache, bt, pos, req, 32, 4, True, False, rows_per_request=rpr, early=early
    )

    with _temp_env(idx_fp8_mod._QSA_INDEX_RPR56_ENV, "1"):
        got_dispatch = qsa_index_scores_fp8(
            q, icache, bt, pos, req, 32, 4, True, False, rows_per_request=rpr, early=early
        )
        got_direct = qsa_index_scores_fp8_cute_flat(
            q, icache, bt, pos, req, 32, 4, rows_per_request=rpr, early=early
        )

    for r in range(q.shape[0]):
        vis = min(max((int(pos[r]) + 1) // 4, 0), max_blocks)
        if vis == 0:
            continue
        assert torch.equal(got_dispatch[r, :vis], ref_triton[r, :vis]), (
            f"rpr={rpr} compact={compact} early={early} row={r}: dispatch != Triton ref"
        )
        assert torch.equal(got_direct[r, :vis], ref_triton[r, :vis]), (
            f"rpr={rpr} compact={compact} early={early} row={r}: direct != Triton ref"
        )
        torch.testing.assert_close(
            got_direct[r, :vis].double(), ref_fp64[r, :vis], rtol=1e-5, atol=1e-5
        )

    # Partial last group (rows not a multiple of rpr).
    partial_rows = rpr + 2
    qp, icp, btp, posp, reqp = _build_qsa_case(
        [513, 1029], rpr, compact=compact, table=128, seed=400 + rpr, total_rows=partial_rows
    )
    with _temp_env(idx_fp8_mod._QSA_INDEX_RPR56_ENV, "0"):
        ref_p = qsa_index_scores_fp8(
            qp, icp, btp, posp, reqp, 32, 4, True, False, rows_per_request=rpr, early=early
        )
    with _temp_env(idx_fp8_mod._QSA_INDEX_RPR56_ENV, "1"):
        got_p = qsa_index_scores_fp8_cute_flat(
            qp, icp, btp, posp, reqp, 32, 4, rows_per_request=rpr, early=early
        )
    for r in range(partial_rows):
        vis = min(max((int(posp[r]) + 1) // 4, 0), btp.shape[1] * 32 // 4)
        assert torch.equal(got_p[r, :vis], ref_p[r, :vis])


def _build_hc_operands(rows: int, seed: int, *, rank: int = 320):
    dev, bf = "cuda", torch.bfloat16
    hidden, hc_count, topk = 2560, 4, 10
    width = hidden * hc_count
    g = torch.Generator(device=dev).manual_seed(seed)
    rnd = lambda *s, sc=1.0: (torch.randn(*s, generator=g, device=dev) * sc).to(bf)  # noqa: E731
    order = torch.randperm(rows * topk + 37, generator=g, device=dev)[: rows * topk]
    slot_map = order.reshape(rows, topk).to(torch.int32)
    slot_map[1::2, -3:] = -1
    return dict(
        first=rnd(384, width, sc=0.01).t(),
        up=rnd(width, rank, sc=0.05).t(),
        norm=rnd(width, sc=0.1),
        hc=rnd(rows, width, sc=0.5),
        block=rnd(rows, hidden, sc=0.5),
        shared=rnd(rows, hidden, sc=0.5),
        gate=rnd(rows, 1),
        inject=(torch.rand(rows, hc_count, generator=g, device=dev) * 2).to(bf),
        gscale=torch.tensor([448.0 * 6.0 / 4.0], device=dev, dtype=torch.float32),
        perm=rnd(rows * topk + 37, hidden, sc=0.5),
        topk_rows=slot_map.contiguous(),
        topk_w=torch.softmax(torch.randn(rows, topk, generator=g, device=dev), -1).to(bf),
    )


@_GPU
@pytest.mark.parametrize("rows", [4, 8, 12, 16, 32])
@pytest.mark.parametrize("site", ["inject", "combine", "fold", "norm"])
def test_hc12_first2_mix2_bitwise_parity(rows: int, site: str):
    """HC-1/2: `TRTLLM_QWEN4_EXP_HC_MIX2_128CTA=1` vs `=0` must be bitwise identical across
    all site types and row counts (`4, 8, 12, 16, 32`) including NVFP4 `xq`/`xsf`."""
    if rows > hc_mod.MAX_ROWS and site == "fold":
        pytest.skip("fold site is one-group only (rows <= MAX_ROWS=16)")

    o = _build_hc_operands(rows, seed=5000 + rows * 7 + len(site))
    blk, inj = (None, None) if site == "norm" else (o["block"], o["inject"])
    kw = dict(shared=o["shared"], gate_logits=o["gate"]) if site in ("combine", "fold") else {}
    if site == "fold":
        blk = o["perm"]
        kw.update(topk_weights=o["topk_w"], topk_rows=o["topk_rows"])
    n_cols = hc_mod.RANK if site == "norm" else hc_mod.RANK + 4
    gs = o["gscale"] if site == "inject" else None
    groups = 1 if rows <= hc_mod.MAX_ROWS else 2

    def _run():
        hc_out, low, inj_out, rstd = hc_mod.first_rows(
            o["hc"], blk, inj, o["norm"], o["first"], 4, n_cols, 1e-6, **kw, groups=groups
        )
        mixed, xq, xsf = hc_mod.mix_rows(low, rstd, o["up"], hc_out, o["norm"], 4, gs)
        return hc_out, low, inj_out, rstd, mixed, xq, xsf

    with _temp_env(hc_mod.HC_MIX2_128CTA_ENV, "0"):
        res_off = _run()
    with _temp_env(hc_mod.HC_MIX2_128CTA_ENV, "1"):
        res_on = _run()

    names = ("hc_out", "low", "inj_out", "rstd", "mixed", "xq", "xsf")
    for name, a, b in zip(names, res_on, res_off):
        if b is None:
            assert a is None, f"{name} expected None"
        else:
            assert torch.equal(a, b), (
                f"HC-1/2 mismatch on {name} (rows={rows}, site={site}): "
                f"max_diff={(a.float() - b.float()).abs().max().item()}"
            )


@_GPU
def test_hc2_mix_rows_small_rank_overlay_fallback():
    """`mix_rows` must cleanly fall back (never AssertionError) when smaller `rank` cannot overlay
    `sL`/`sX`/`sV` inside `sU` at `rows=32`."""
    o = _build_hc_operands(32, seed=777, rank=64)
    low = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16)
    rstd = torch.ones(32, 4, device="cuda", dtype=torch.float32)
    with _temp_env(hc_mod.HC_MIX2_128CTA_ENV, "0"):
        m0, q0, s0 = hc_mod.mix_rows(low, rstd, o["up"], o["hc"], o["norm"], 4, o["gscale"])
    with _temp_env(hc_mod.HC_MIX2_128CTA_ENV, "1"):
        m1, q1, s1 = hc_mod.mix_rows(low, rstd, o["up"], o["hc"], o["norm"], 4, o["gscale"])
    assert torch.equal(m1, m0) and torch.equal(q1, q0) and torch.equal(s1, s0)


@_GPU
@pytest.mark.parametrize("m", [1, 4, 8])
def test_head1_verify_bf16_head_single_rank_gpu_parity(m: int):
    """HEAD-1: `_VerifyBf16Head.sample` matches `torch.argmax(x @ weight.T)` bitwise on GPU."""
    from tensorrt_llm._torch.modules import bf16_draft_head as bdh

    if bdh.max_rows(2560, torch.cuda.current_device()) < m:
        pytest.skip("trtllm::lm_head_argmax unavailable on this build/device")

    g = torch.Generator(device="cuda").manual_seed(900 + m)
    vocab = 31040  # TP8 shard size for 248320 vocab
    weight = (torch.randn(vocab, 2560, generator=g, device="cuda") * 0.05).to(torch.bfloat16)
    x = torch.randn(m, 2560, generator=g, device="cuda").to(torch.bfloat16)
    lm_head = SimpleNamespace(
        weight=weight, tp_size=1, tp_rank=0, out_features=vocab, output_dtype=torch.bfloat16
    )
    head = M._VerifyBf16Head(lm_head, key_exchange=None, rows=8)
    got = head.sample(x)
    with true_fp32_matmul():
        logits = (x.float() @ weight.float().t()).to(torch.bfloat16)
    want = torch.argmax(logits, dim=-1).to(torch.int32)
    assert torch.equal(got, want), f"got={got.tolist()} want={want.tolist()}"


# =============================================================================
# 3. Standalone SM103 Microbenchmark Runner
# =============================================================================


def _run_microbench() -> None:
    assert torch.cuda.is_available(), "Microbench requires a CUDA GPU"
    print(f"Device: {torch.cuda.get_device_name(0)} (cap={torch.cuda.get_device_capability(0)})")

    print("\n=== DENSE-1: bf16_gemv_pdl K=768 & low_m_bf16_mm TEP8 shapes ===")
    for n, k in _TEP8_SHAPES:
        for m in (4, 8):
            g = torch.Generator(device="cuda").manual_seed(11 + m + n)
            a = torch.randn(m, k, generator=g, device="cuda").to(torch.bfloat16)
            b = (torch.randn(n, k, generator=g, device="cuda") * (k**-0.5)).to(torch.bfloat16).t()
            t_off = _bench_cuda_graph(lambda: M._decode_projection(a, b, wide=3, tep8_k768=False))
            t_on = _bench_cuda_graph(lambda: M._decode_projection(a, b, wide=3, tep8_k768=True))
            out_on = M._decode_projection(a, b, wide=3, tep8_k768=True)
            with true_fp32_matmul():
                ref = (a.float() @ b.float()).to(torch.bfloat16)
            _assert_bf16_parity(out_on, ref)
            print(
                f"  (M={m:2d}, N={n:4d}, K={k:4d}): off={t_off:6.2f} us  on={t_on:6.2f} us  "
                f"speedup={t_off / t_on:.2f}x  [PASS]"
            )

    print("\n=== QSA-K4: qsa_index_scores_fp8_cute_flat rpr=5, 6 ===")
    for rpr in (5, 6):
        lens = [9038, 35043, 65837, 95168, 126691, 155093, 187694, 220800]
        q, ic, bt, pos, req = _build_qsa_case(lens, rpr, compact=False, table=8192, seed=77 + rpr)
        with _temp_env(idx_fp8_mod._QSA_INDEX_RPR56_ENV, "0"):
            ref = qsa_index_scores_fp8(
                q, ic, bt, pos, req, 32, 4, True, False, rows_per_request=rpr, early=True
            )
            t_off = _bench_cuda_graph(
                lambda: qsa_index_scores_fp8(
                    q, ic, bt, pos, req, 32, 4, True, False, rows_per_request=rpr, early=True
                )
            )
        with _temp_env(idx_fp8_mod._QSA_INDEX_RPR56_ENV, "1"):
            got = qsa_index_scores_fp8(
                q, ic, bt, pos, req, 32, 4, True, False, rows_per_request=rpr, early=True
            )
            t_on = _bench_cuda_graph(
                lambda: qsa_index_scores_fp8(
                    q, ic, bt, pos, req, 32, 4, True, False, rows_per_request=rpr, early=True
                )
            )
        for r in range(q.shape[0]):
            vis = min((int(pos[r]) + 1) // 4, bt.shape[1] * 32 // 4)
            assert torch.equal(got[r, :vis], ref[r, :vis])
        print(
            f"  rpr={rpr} (8 reqs, 9k..220k ctx): off={t_off:6.2f} us  on={t_on:6.2f} us  "
            f"speedup={t_off / t_on:.2f}x  [BITWISE PASS]"
        )

    print("\n=== HC-1/2: First2 + Mix2 (hidden=2560, hc=4, inject+NVFP4) ===")
    for rows in (4, 8, 12, 16):
        o = _build_hc_operands(rows, seed=88 + rows)

        def _site():
            hc_out, low, _, rstd = hc_mod.first_rows(
                o["hc"], o["block"], o["inject"], o["norm"], o["first"], 4, hc_mod.RANK + 4, 1e-6
            )
            return hc_mod.mix_rows(low, rstd, o["up"], hc_out, o["norm"], 4, o["gscale"])

        with _temp_env(hc_mod.HC_MIX2_128CTA_ENV, "0"):
            m0, q0, s0 = _site()
            t_off = _bench_cuda_graph(_site)
        with _temp_env(hc_mod.HC_MIX2_128CTA_ENV, "1"):
            m1, q1, s1 = _site()
            t_on = _bench_cuda_graph(_site)
        assert torch.equal(m1, m0) and torch.equal(q1, q0) and torch.equal(s1, s0)
        print(
            f"  rows={rows:2d}: off={t_off:6.2f} us  on={t_on:6.2f} us  "
            f"speedup={t_off / t_on:.2f}x  [BITWISE PASS]"
        )


if __name__ == "__main__":
    _run_microbench()
