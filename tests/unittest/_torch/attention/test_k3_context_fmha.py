# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regressions for K3 context FMHA metadata, old-O TMA stages and the TRTLLM_K3_CTX_FMHA_* gates."""

import importlib.util
import itertools
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="K3 FP8 context FMHA requires SM107",
)


def _nanosleep_op():
    """cute.arch.nanosleep, or inline PTX on CuTe DSL releases that do not provide it."""
    import cutlass.cute as cute
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import Int32, dsl_user_op

    @dsl_user_op
    def nanosleep(sleep_time: int, *, loc=None, ip=None) -> None:
        if hasattr(cute.arch, "nanosleep"):
            cute.arch.nanosleep(sleep_time=sleep_time, loc=loc, ip=ip)
            return
        llvm.inline_asm(
            res=None,
            operands_=[Int32(sleep_time).ir_value(loc=loc, ip=ip)],
            asm_string="nanosleep.u32 $0;",
            constraints="r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    return nanosleep


@pytest.fixture(scope="module", params=[None, 1, 3], ids=["normal", "delay-warp1", "delay-warp3"])
def run_fmha(request, tmp_path_factory):
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    from tensorrt_llm._torch.cute_dsl_kernels.rubin import k3_context_fmha
    from tensorrt_llm._torch.cute_dsl_kernels.rubin.k3_context_fmha import (
        RubinFusedMultiHeadAttentionForward,
    )
    from tensorrt_llm._torch.cute_dsl_kernels.rubin.k3_context_fmha_helpers import MaskEnum

    kernel_type = RubinFusedMultiHeadAttentionForward
    if request.param is not None:
        # Delay a non-issuer warp immediately before its O0 wait, after all
        # preceding pipeline releases. O1 can then finish before that wait.
        # Instrument a temporary copy so production needs no testing hook.
        source = Path(k3_context_fmha.__file__).read_text()
        wait = (
            "                    cute.arch.mbarrier_wait(old_o_tma_args[3], phase=old_o_tma_phase)"
        )
        assert source.count(wait) == 1
        delay = (
            f"                    if correction_warp_idx == {request.param}:\n"
            "                        if (row_idx - thread_idx) % self.cta_tiler[0] == 0:\n"
            "                            delay_start = cute.arch.clock64()\n"
            "                            while cute.arch.clock64() - delay_start < 2_000_000:\n"
            "                                _delay_nanosleep(1000)\n"
        )
        source_path = tmp_path_factory.mktemp("old_o_delay") / "delayed_fmha.py"
        source_path.write_text(source.replace(wait, delay + wait))
        module_name = f"{k3_context_fmha.__package__}._old_o_delay_{request.param}"
        spec = importlib.util.spec_from_file_location(module_name, source_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        module._delay_nanosleep = _nanosleep_op()

        class DelayedFmha(RubinFusedMultiHeadAttentionForward):
            correction_epilog = module.RubinFusedMultiHeadAttentionForward.correction_epilog

        kernel_type = DelayedFmha

    fmha = kernel_type(
        cutlass.Float32,
        cutlass.Float32,
        (128, 128),
        (192, 128),
        False,
        MaskEnum.RESIDUAL_MASK,
        False,
        False,
        use_tma_store=False,
        split_k_dims=(128, 64),
    )
    compiled = None

    def run(q, k, k_pe, v, output, stats, op):
        nonlocal compiled
        nq, heads, _ = q.shape
        nk = k.shape[0]
        cu_q = torch.tensor([0, nq], dtype=torch.int32, device="cuda")
        cu_k = torch.tensor([0, nk], dtype=torch.int32, device="cuda")
        scale = 1.0 / math.sqrt(192)
        args = (
            q.view(1, nq, heads, 1, 192),
            k.view(1, nk, heads, 1, 128),
            k_pe.view(1, nk, 1, 1, 64),
            v.view(1, nk, heads, 1, 128),
            output.view(1, nq, heads, 1, 128),
            tuple(cutlass.Int32(x) for x in (1, nq, nq, nk, heads, heads, 192, 128)),
            cu_q,
            cu_k,
            None,
            None,
            stats,
            op,
            cutlass.Float32(scale * math.log2(math.e)),
            cutlass.Float32(scale),
            cutlass.Float32(1.0),
            None,
            None,
            None,
            None,
            None,
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
            False,
        )
        if compiled is None:
            compile_args = tuple(
                from_dlpack(
                    x, assumed_align=x.element_size() if x.ndim == 1 else 16
                ).mark_layout_dynamic(leading_dim=x.ndim - 1)
                if isinstance(x, torch.Tensor)
                else x
                for x in args
            )
            compiled = cute.compile(
                fmha, *compile_args, options="--opt-level=2 --ptxas-options '--uumn'"
            )
            print(f"Compiled old-O regression kernel: delay_warp={request.param}", flush=True)
        compiled(*args)
        torch.cuda.synchronize()

    return run


@pytest.mark.parametrize("q_len", [256, 257, 512, 8192])
def test_k3_context_old_o_barrier(run_fmha, q_len: int) -> None:
    torch.manual_seed(q_len)
    heads, kv_len = 96, 256

    def fp8(*shape):
        return (torch.randn(*shape, device="cuda") * 0.125).to(torch.float8_e4m3fn)

    q = fp8(q_len, heads, 192)
    k = fp8(kv_len, heads, 128)
    k_pe = fp8(kv_len, 1, 64)
    v = fp8(kv_len, heads, 128)
    full_k = torch.cat((k.float(), k_pe.float().expand(-1, heads, -1)), dim=-1)
    scores = torch.einsum("qhd,khd->hqk", q.float(), full_k) / math.sqrt(192)
    current_max = scores.amax(dim=-1).transpose(0, 1)
    weights = (scores - current_max.transpose(0, 1).unsqueeze(-1)).exp()
    current_sum = weights.sum(dim=-1).transpose(0, 1)
    current_output = torch.einsum("hqk,khd->qhd", weights, v.float()) / current_sum[..., None]
    del scores, weights, full_k

    output = torch.full((q_len, heads, 128), torch.nan, dtype=torch.bfloat16, device="cuda")
    stats = torch.full((q_len, heads, 2), torch.nan, device="cuda")
    op = torch.tensor([2], dtype=torch.int64, device="cuda")
    run_fmha(q, k, k_pe, v, output, stats, op)
    torch.testing.assert_close(output.float(), current_output, atol=2e-3, rtol=2e-2)

    op.fill_(1)
    for _ in range(3):
        # Give the old result substantial weight, so a wrong old-O load cannot
        # hide behind a tiny merge coefficient. Each launch starts fresh.
        old_output = (torch.randn_like(output.float()) * 0.125).to(torch.bfloat16)
        old_max = torch.empty_like(current_max).uniform_(-0.5, 0.5)
        old_sum = torch.empty_like(current_sum).uniform_(128, 384)
        output.copy_(old_output)
        stats[..., 0].copy_(old_max)
        stats[..., 1].copy_(old_sum)
        merged_max = torch.maximum(old_max, current_max)
        old_weight = old_sum * (old_max - merged_max).exp()
        current_weight = current_sum * (current_max - merged_max).exp()
        merged_sum = old_weight + current_weight
        expected = (
            old_output.float() * old_weight[..., None] + current_output * current_weight[..., None]
        ) / merged_sum[..., None]

        run_fmha(q, k, k_pe, v, output, stats, op)
        torch.testing.assert_close(output.float(), expected, atol=2e-3, rtol=2e-2)
        torch.testing.assert_close(
            stats[..., 0] + stats[..., 1].log(),
            merged_max + merged_sum.log(),
            atol=3e-4,
            rtol=1e-5,
        )

    op.zero_()
    saved_output, saved_stats = output.clone(), stats.clone()
    run_fmha(q, k, k_pe, v, output, stats, op)
    torch.testing.assert_close(output, saved_output, atol=0, rtol=0)
    torch.testing.assert_close(stats, saved_stats, atol=0, rtol=0)


@pytest.mark.parametrize(
    "q_len,is_causal", [(256, False), (257, False), (512, False), (8192, False), (257, True)]
)
@pytest.mark.parametrize("heads", [96, 48, 24, 12, 6, 3])
def test_k3_context_fmha_cu_kv_dtypes(q_len: int, is_causal: bool, heads: int) -> None:
    from tensorrt_llm._torch.attention_backend.fmha.fp4_mla import Fp4MlaFmha
    from tensorrt_llm._torch.custom_ops.cute_dsl_k3_context_custom_ops import (
        CuteDSLK3ContextFmhaRunner,
    )

    torch.manual_seed(q_len)
    q_lens = [q_len, 17]
    kv_lens = [384, 128]
    nq, nk = sum(q_lens), sum(kv_lens)

    class Attention:
        is_mla_enable = True
        kv_lora_rank = 512
        num_heads = heads
        num_kv_heads = heads
        qk_nope_head_dim = 128
        qk_rope_head_dim = 64
        v_head_dim = 128
        q_scaling = 1.0

    attn = Attention()
    fmha = Fp4MlaFmha(attn)
    assert fmha.supports_k3_fp8_split_k_context()

    def fp8(*shape):
        return (torch.randn(*shape, device="cuda") * 0.125).to(torch.float8_e4m3fn)

    q, k_pe = fp8(nq, heads, 192), fp8(nk, 1, 64)
    # Match the noncompact K/V views produced by the combined KV-B projection.
    kv = fp8(nk, 2 * heads * 128)
    k, v = (part.view(nk, heads, 128) for part in kv.chunk(2, dim=-1))
    cu_q = torch.tensor([0, q_len, nq], dtype=torch.int32, device="cuda")
    cu_k = torch.tensor([0, kv_lens[0], nk], dtype=torch.int64, device="cuda")
    output = torch.empty((nq, heads, 128), dtype=torch.bfloat16, device="cuda")
    stats = torch.empty((nq, heads, 2), device="cuda")
    old_output = torch.randn_like(output) * 0.125
    old_max = torch.zeros_like(stats[..., 0])
    old_sum = torch.full_like(old_max, 256)
    expected, expected_lse = [], []
    expected_current, expected_current_lse = [], []
    q_start = k_start = 0
    for q_size, k_size in zip(q_lens, kv_lens):
        full_k = torch.cat(
            (
                k[k_start : k_start + k_size].float(),
                k_pe[k_start : k_start + k_size].float().expand(-1, heads, -1),
            ),
            -1,
        )
        scores = torch.einsum(
            "qhd,khd->hqk", q[q_start : q_start + q_size].float(), full_k
        ) / math.sqrt(192)
        if is_causal:
            # The wrapper uses WINDOW_MASK (top-left aligned), not
            # WINDOW_MASK_INFERENCE (bottom-right aligned).
            mask = (
                torch.arange(k_size, device="cuda")[None, :]
                > torch.arange(q_size, device="cuda")[:, None]
            )
            scores.masked_fill_(mask[None], -torch.inf)
        # Include the old partition directly in a stable reference merge.
        cur_max = scores.amax(-1).transpose(0, 1)
        merged_max = torch.maximum(cur_max, old_max[q_start : q_start + q_size])
        weights = (scores - merged_max.T[..., None]).exp()
        old_weight = old_sum[q_start : q_start + q_size] * (-merged_max).exp()
        merged_sum = weights.sum(-1).T + old_weight
        merged = (
            torch.einsum("hqk,khd->qhd", weights, v[k_start : k_start + k_size].float())
            + old_output[q_start : q_start + q_size].float() * old_weight[..., None]
        ) / merged_sum[..., None]
        expected.append(merged)
        expected_lse.append(merged_max + merged_sum.log())
        current_sum = weights.sum(-1).T
        current_output = (
            torch.einsum("hqk,khd->qhd", weights, v[k_start : k_start + k_size].float())
            / current_sum[..., None]
        )
        if is_causal:
            # Short causal prefixes fit in one 128-key tile. Model the kernel's
            # E4M3 P rounding (prescale=256, unrounded denominator) explicitly:
            # the FP32-only reference misses this error even with 96 heads.
            prefix = min(q_size, 128)
            p = (scores[:, :prefix] - cur_max[:prefix].T[..., None]).exp()
            p_quantized = (p * 256).to(torch.float8_e4m3fn).float() / 256
            current_output[:prefix] = (
                torch.einsum("hqk,khd->qhd", p_quantized, v[k_start : k_start + k_size].float())
                / p.sum(-1).T[..., None]
            )
        expected_current.append(current_output)
        expected_current_lse.append(merged_max + current_sum.log())
        q_start += q_size
        k_start += k_size
    expected, expected_lse = torch.cat(expected), torch.cat(expected_lse)
    op = torch.ones(2, dtype=torch.int64, device="cuda")
    cache_entries = {}
    for dtype in (torch.int32, torch.int64, torch.int32):
        output.copy_(old_output)
        stats[..., 0].copy_(old_max)
        stats[..., 1].copy_(old_sum)
        fmha.forward_k3_fp8_split_k_context_partition(
            q.flatten(1),
            k.flatten(1),
            k_pe,
            v.flatten(1),
            output.flatten(1),
            stats,
            op,
            cu_q,
            cu_k.to(dtype),
            max_q_len=max(q_lens),
            max_kv_len=max(kv_lens),
            is_causal=is_causal,
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(output.float(), expected, atol=2e-3, rtol=2e-2)
        torch.testing.assert_close(
            stats[..., 0] + stats[..., 1].log(), expected_lse, atol=3e-4, rtol=1e-5
        )
        key = (q.dtype, heads, is_causal, dtype)
        compiled = CuteDSLK3ContextFmhaRunner.kernel_cache[key]
        if dtype in cache_entries:
            assert compiled is cache_entries[dtype]
        cache_entries[dtype] = compiled
    assert cache_entries[torch.int32] is not cache_entries[torch.int64]

    # Exercise initialization and skip as well as the merge path above.
    output.fill_(torch.nan)
    stats.fill_(torch.nan)
    op.fill_(2)
    fmha.forward_k3_fp8_split_k_context_partition(
        q.flatten(1),
        k.flatten(1),
        k_pe,
        v.flatten(1),
        output.flatten(1),
        stats,
        op,
        cu_q,
        cu_k,
        max_q_len=max(q_lens),
        max_kv_len=max(kv_lens),
        is_causal=is_causal,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(output.float(), torch.cat(expected_current), atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(
        stats[..., 0] + stats[..., 1].log(),
        torch.cat(expected_current_lse),
        atol=3e-4,
        rtol=1e-5,
    )
    if is_causal:
        # Same logical heads through the original 96-head specialization must
        # agree exactly, independently of the FP8-vs-FP32 reference tolerance.
        repeats = 96 // heads
        baseline_output = torch.empty((nq, 96, 128), dtype=output.dtype, device="cuda")
        baseline_stats = torch.empty((nq, 96, 2), device="cuda")
        torch.ops.trtllm.cute_dsl_k3_context_fmha_rubin(
            torch.cat([q] * repeats, dim=1),
            torch.cat([k] * repeats, dim=1),
            k_pe,
            torch.cat([v] * repeats, dim=1),
            baseline_output,
            cu_q,
            cu_k,
            baseline_stats,
            op,
            max(q_lens),
            max(kv_lens),
            1.0 / math.sqrt(192),
            True,
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(output, baseline_output[:, :heads], atol=0, rtol=0)
        torch.testing.assert_close(stats, baseline_stats[:, :heads], atol=0, rtol=0)
    saved_output, saved_stats = output.clone(), stats.clone()
    op.zero_()
    fmha.forward_k3_fp8_split_k_context_partition(
        q.flatten(1),
        k.flatten(1),
        k_pe,
        v.flatten(1),
        output.flatten(1),
        stats,
        op,
        cu_q,
        cu_k,
        max_q_len=max(q_lens),
        max_kv_len=max(kv_lens),
        is_causal=is_causal,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(output, saved_output, atol=0, rtol=0)
    torch.testing.assert_close(stats, saved_stats, atol=0, rtol=0)


_K3_FMHA_GATES = (
    "PERSISTENT",
    "SKIP_CORRECTION",
    "EX2_EMULATION",
    "KV_STAGE",
    "REGS",
    "MMA_TILER",
    "CORR_DOUBLE_BUFFER",
    "NO_SEQ_BARRIER",
    "SPLIT_KV",
    "SPLIT_KV_MIN_KV",
    "SPLIT_KV_MAX_MB",
    "TVM_FFI",
)


@pytest.fixture
def k3_fmha_gates(monkeypatch):
    """Set TRTLLM_K3_CTX_FMHA_* gates (all others unset) and re-read them."""
    from tensorrt_llm._torch.custom_ops.cute_dsl_k3_context_custom_ops import k3_context_fmha_knobs

    def set_gates(**gates):
        for name in _K3_FMHA_GATES:
            monkeypatch.delenv(f"TRTLLM_K3_CTX_FMHA_{name}", raising=False)
        for name, value in gates.items():
            monkeypatch.setenv(f"TRTLLM_K3_CTX_FMHA_{name}", value)
        k3_context_fmha_knobs.cache_clear()
        return k3_context_fmha_knobs()

    yield set_gates
    monkeypatch.undo()
    k3_context_fmha_knobs.cache_clear()


def test_k3_context_fmha_gates_default_off(k3_fmha_gates) -> None:
    from tensorrt_llm._torch.custom_ops.cute_dsl_k3_context_custom_ops import (
        _DEFAULT_K3_CONTEXT_FMHA_KNOBS,
    )

    assert k3_fmha_gates() == _DEFAULT_K3_CONTEXT_FMHA_KNOBS
    knobs = k3_fmha_gates(KV_STAGE="4", REGS="200,80,32", SPLIT_KV="auto")
    assert knobs.kv_stage == 4 and knobs.num_regs == (200, 80, 32)
    assert knobs.split_kv == -1
    assert knobs.kernel_key() != _DEFAULT_K3_CONTEXT_FMHA_KNOBS.kernel_key()
    # Split-KV only changes the launch, not the compiled kernel.
    assert k3_fmha_gates(SPLIT_KV="4").kernel_key() == _DEFAULT_K3_CONTEXT_FMHA_KNOBS.kernel_key()
    # One split is the unsplit kernel, so 0 and 1 both mean off.
    assert k3_fmha_gates(SPLIT_KV="1") == _DEFAULT_K3_CONTEXT_FMHA_KNOBS
    assert k3_fmha_gates(SPLIT_KV="0") == _DEFAULT_K3_CONTEXT_FMHA_KNOBS
    assert k3_fmha_gates(SPLIT_KV=" AUTO ").split_kv == -1
    knobs = k3_fmha_gates(SPLIT_KV="3", SPLIT_KV_MIN_KV="0", SPLIT_KV_MAX_MB="4096")
    assert (knobs.split_kv, knobs.split_kv_min_kv, knobs.split_kv_max_mb) == (3, 0, 4096)
    with pytest.raises(ValueError):
        k3_fmha_gates(REGS="192,96")


@pytest.mark.parametrize(
    "name,value",
    [
        ("SPLIT_KV", "-2"),
        ("SPLIT_KV", "abc"),
        ("SPLIT_KV", "1.5"),
        ("SPLIT_KV_MIN_KV", "-1"),
        ("SPLIT_KV_MIN_KV", "4k"),
        ("SPLIT_KV_MAX_MB", "-512"),
        ("SPLIT_KV_MAX_MB", "4097"),
    ],
)
def test_k3_context_fmha_split_kv_gate_errors(k3_fmha_gates, name: str, value: str) -> None:
    """Negative or unparsable split-KV gates raise instead of silently meaning auto or off."""
    with pytest.raises(ValueError, match=f"TRTLLM_K3_CTX_FMHA_{name} must be"):
        k3_fmha_gates(**{name: value})


def test_k3_context_fmha_unknown_gate_refused(k3_fmha_gates, monkeypatch) -> None:
    """A TRTLLM_K3_CTX_FMHA_* variable this build does not read raises, naming it."""
    from tensorrt_llm._torch.custom_ops.cute_dsl_k3_context_custom_ops import (
        _DEFAULT_K3_CONTEXT_FMHA_KNOBS,
        _K3_CONTEXT_FMHA_GATES,
    )

    # The fixture clears exactly the gates the op reads.
    assert {f"TRTLLM_K3_CTX_FMHA_{name}" for name in _K3_FMHA_GATES} == _K3_CONTEXT_FMHA_GATES
    monkeypatch.setenv("TRTLLM_K3_CTX_FMHA_BOGUS", "0")
    with pytest.raises(ValueError, match="TRTLLM_K3_CTX_FMHA_BOGUS"):
        k3_fmha_gates()
    monkeypatch.delenv("TRTLLM_K3_CTX_FMHA_BOGUS")
    # Every known gate is accepted; empty values mean unset.
    assert k3_fmha_gates(**{name: "" for name in _K3_FMHA_GATES}) == _DEFAULT_K3_CONTEXT_FMHA_KNOBS


def _k3_partition_reference(q, k, k_pe, v, cu_q, cu_k, old_output, old_stats, op):
    """FP32 reference of one partition call with the kernel's merge-op semantics."""
    heads = q.shape[1]
    output = old_output.float().clone()
    lse = old_stats[..., 0] + old_stats[..., 1].log()
    for r in range(op.numel()):
        q0, q1, k0, k1 = int(cu_q[r]), int(cu_q[r + 1]), int(cu_k[r]), int(cu_k[r + 1])
        if int(op[r]) == 0 or q1 == q0 or k1 == k0:
            continue
        full_k = torch.cat((k[k0:k1].float(), k_pe[k0:k1].float().expand(-1, heads, -1)), -1)
        scores = torch.einsum("qhd,khd->qhk", q[q0:q1].float(), full_k) / math.sqrt(192)
        if int(op[r]) == 1:
            # The old partition is one more "key" with weight exp(lse_old).
            scores = torch.cat((scores, lse[q0:q1, :, None]), -1)
        weights = torch.softmax(scores, -1)
        new_output = torch.einsum("qhk,khd->qhd", weights[..., : k1 - k0], v[k0:k1].float())
        if int(op[r]) == 1:
            new_output += weights[..., -1:] * old_output[q0:q1].float()
        output[q0:q1] = new_output
        lse[q0:q1] = torch.logsumexp(scores, -1)
    return output, lse


def test_k3_context_fmha_gates(k3_fmha_gates) -> None:
    """Lossless gates are bit-exact; split-KV is as accurate as the unsplit kernel."""
    from tensorrt_llm._torch.custom_ops.cute_dsl_k3_context_custom_ops import (
        CuteDSLK3ContextFmhaRunner,
    )

    torch.manual_seed(7)
    heads, pad = 12, 7
    # Merge, copy, copy without KV (untouched) and skip, plus padding rows after cu_q[-1].
    q_lens, kv_lens, ops = [300, 64, 40, 5], [8192, 0, 1000, 2000], [1, 2, 2, 0]
    nq, nk = sum(q_lens), sum(kv_lens)
    q = torch.randn(nq + pad, heads, 192, device="cuda").to(torch.float8_e4m3fn)
    k_pe = torch.randn(nk, 1, 64, device="cuda").to(torch.float8_e4m3fn)
    kv = torch.randn(nk, 2 * heads * 128, device="cuda").to(torch.float8_e4m3fn)
    k, v = (part.view(nk, heads, 128) for part in kv.chunk(2, dim=-1))
    cu_q = torch.tensor([0, *itertools.accumulate(q_lens)], dtype=torch.int32, device="cuda")
    cu_k = torch.tensor([0, *itertools.accumulate(kv_lens)], dtype=torch.int64, device="cuda")
    op = torch.tensor(ops, dtype=torch.int64, device="cuda")
    old_output = (torch.randn(nq + pad, heads, 128, device="cuda") * 0.125).to(torch.bfloat16)
    old_stats = torch.stack(
        (
            torch.randn(nq + pad, heads, device="cuda"),
            torch.full((nq + pad, heads), 256.0, device="cuda"),
        ),
        -1,
    )

    def run(is_causal=False, **gates):
        k3_fmha_gates(**gates)
        output, stats = old_output.clone(), old_stats.clone()
        if is_causal:
            # New tokens attending to themselves: KV = the same rows.
            args = (k[:nq], k_pe[:nq], v[:nq], output, cu_q, cu_q.to(torch.int64))
        else:
            args = (k, k_pe, v, output, cu_q, cu_k)
        torch.ops.trtllm.cute_dsl_k3_context_fmha_rubin(
            q,
            *args,
            stats,
            op,
            max(q_lens),
            max(q_lens) if is_causal else max(kv_lens),
            1.0 / math.sqrt(192),
            is_causal,
        )
        torch.cuda.synchronize()
        return output, stats

    base_output, base_stats = run()
    lossless = dict(CORR_DOUBLE_BUFFER="1", NO_SEQ_BARRIER="1", KV_STAGE="4")
    for gates in (lossless, dict(TVM_FFI="1")):
        output, stats = run(**gates)
        torch.testing.assert_close(output, base_output, atol=0, rtol=0)
        torch.testing.assert_close(stats, base_stats, atol=0, rtol=0)

    ref_output, ref_lse = _k3_partition_reference(
        q, k, k_pe, v, cu_q, cu_k, old_output, old_stats, op
    )
    active = torch.zeros(nq + pad, dtype=torch.bool, device="cuda")
    for r, (q0, q1) in enumerate(itertools.pairwise(cu_q.tolist())):
        active[q0:q1] = ops[r] != 0 and kv_lens[r] > 0

    def errors(output, stats):
        diff = output[active].float() - ref_output[active]
        lse = stats[..., 0] + stats[..., 1].log()
        return (
            (diff.norm() / ref_output[active].norm()).item(),
            (lse[active] - ref_lse[active]).abs().max().item(),
        )

    base_rel, base_lse = errors(base_output, base_stats)
    knobs = k3_fmha_gates(SPLIT_KV="auto", SPLIT_KV_MIN_KV="1024")
    splits = CuteDSLK3ContextFmhaRunner._kv_splits(
        knobs, nq + pad, heads, 192, nk, max(q_lens), max(kv_lens), op.numel()
    )
    assert splits > 1
    # The workspace cap bounds the split count (5 MiB hold 2 splits of 416 rows x 12 heads).
    knobs = k3_fmha_gates(SPLIT_KV="8", SPLIT_KV_MAX_MB="5")
    assert (
        CuteDSLK3ContextFmhaRunner._kv_splits(
            knobs, nq + pad, heads, 192, nk, max(q_lens), max(kv_lens), op.numel()
        )
        == 2
    )
    for gates in (
        dict(SPLIT_KV="3"),
        dict(SPLIT_KV="auto", SPLIT_KV_MIN_KV="1024"),
        dict(SPLIT_KV="auto", SPLIT_KV_MIN_KV="1024", TVM_FFI="1", **lossless),
    ):
        output, stats = run(**gates)
        # Skipped requests, requests without KV and padding rows stay untouched.
        torch.testing.assert_close(output[~active], old_output[~active], atol=0, rtol=0)
        torch.testing.assert_close(stats[~active], old_stats[~active], atol=0, rtol=0)
        rel, lse_err = errors(output, stats)
        assert rel <= 1.25 * base_rel + 1e-4, (gates, rel, base_rel)
        assert lse_err <= 2 * base_lse + 1e-4, (gates, lse_err, base_lse)

    # Split-KV leaves causal partitions to the unsplit kernel.
    base_output, base_stats = run(is_causal=True)
    output, stats = run(is_causal=True, SPLIT_KV="3")
    torch.testing.assert_close(output, base_output, atol=0, rtol=0)
    torch.testing.assert_close(stats, base_stats, atol=0, rtol=0)


@dataclass
class _K3Partition:
    """One non-causal partition call: FP8 inputs, metadata and the old output/stats it merges into."""

    q: torch.Tensor
    k: torch.Tensor
    k_pe: torch.Tensor
    v: torch.Tensor
    cu_q: torch.Tensor
    cu_k: torch.Tensor
    op: torch.Tensor
    old_output: torch.Tensor
    old_stats: torch.Tensor
    max_q: int
    max_kv: int
    # Rows the op may change: requests with a nonzero merge op and KV in the partition.
    active: torch.Tensor


def _k3_partition(q_lens, kv_lens, ops, heads: int, pad: int = 0, seed: int = 0) -> _K3Partition:
    torch.manual_seed(seed)
    nq, nk = sum(q_lens), sum(kv_lens)
    # K/V are views of one combined KV-B output, as in chunked prefill.
    kv = torch.randn(nk, 2 * heads * 128, device="cuda").to(torch.float8_e4m3fn)
    k, v = (part.view(nk, heads, 128) for part in kv.chunk(2, dim=-1))
    cu_q = [0, *itertools.accumulate(q_lens)]
    active = torch.zeros(nq + pad, dtype=torch.bool)
    for (q0, q1), kv_len, op in zip(itertools.pairwise(cu_q), kv_lens, ops):
        active[q0:q1] = op != 0 and kv_len > 0
    return _K3Partition(
        q=torch.randn(nq + pad, heads, 192, device="cuda").to(torch.float8_e4m3fn),
        k=k,
        k_pe=torch.randn(nk, 1, 64, device="cuda").to(torch.float8_e4m3fn),
        v=v,
        cu_q=torch.tensor(cu_q, dtype=torch.int32, device="cuda"),
        cu_k=torch.tensor([0, *itertools.accumulate(kv_lens)], dtype=torch.int64, device="cuda"),
        op=torch.tensor(ops, dtype=torch.int64, device="cuda"),
        old_output=(torch.randn(nq + pad, heads, 128, device="cuda") * 0.125).to(torch.bfloat16),
        old_stats=torch.stack(
            (
                torch.randn(nq + pad, heads, device="cuda"),
                torch.full((nq + pad, heads), 256.0, device="cuda"),
            ),
            -1,
        ),
        max_q=max(q_lens),
        max_kv=max(kv_lens),
        active=active.cuda(),
    )


def _k3_call(p: _K3Partition, output, stats, cu_q=None, cu_k=None, op=None) -> None:
    """Launch the op on ``p`` (no sync); metadata overrides default to ``p``'s."""
    torch.ops.trtllm.cute_dsl_k3_context_fmha_rubin(
        p.q,
        p.k,
        p.k_pe,
        p.v,
        output,
        p.cu_q if cu_q is None else cu_q,
        p.cu_k if cu_k is None else cu_k,
        stats,
        p.op if op is None else op,
        p.max_q,
        p.max_kv,
        1.0 / math.sqrt(192),
        False,
    )


def _k3_run(p: _K3Partition):
    output, stats = p.old_output.clone(), p.old_stats.clone()
    _k3_call(p, output, stats)
    torch.cuda.synchronize()
    return output, stats


def _k3_check_split(p: _K3Partition, output, stats, base_output, base_stats) -> None:
    """Untouched rows stay bit-identical; split errors stay within those of the unsplit kernel."""
    torch.testing.assert_close(output[~p.active], p.old_output[~p.active], atol=0, rtol=0)
    torch.testing.assert_close(stats[~p.active], p.old_stats[~p.active], atol=0, rtol=0)
    ref_output, ref_lse = _k3_partition_reference(
        p.q, p.k, p.k_pe, p.v, p.cu_q.cpu(), p.cu_k.cpu(), p.old_output, p.old_stats, p.op.cpu()
    )

    def errors(out, st):
        diff = out[p.active].float() - ref_output[p.active]
        lse = st[..., 0] + st[..., 1].log()
        return (
            (diff.norm() / ref_output[p.active].norm()).item(),
            (lse[p.active] - ref_lse[p.active]).abs().max().item(),
        )

    (rel, lse_err), (base_rel, base_lse) = errors(output, stats), errors(base_output, base_stats)
    assert torch.isfinite(output[p.active].float()).all()
    assert rel <= 1.25 * base_rel + 1e-4, (rel, base_rel)
    assert lse_err <= 2 * base_lse + 1e-4, (lse_err, base_lse)


@pytest.fixture
def split_kv_launches(monkeypatch):
    """(Q rows, splits) of every split-KV launch, the one-row warmup launches included."""
    from tensorrt_llm._torch.custom_ops.cute_dsl_k3_context_custom_ops import (
        CuteDSLK3ContextFmhaRunner,
    )

    launches = []
    run_split_kv = CuteDSLK3ContextFmhaRunner._run_split_kv.__func__

    def record(cls, q, *args):
        launches.append((q.shape[0], args[-2]))
        run_split_kv(cls, q, *args)

    monkeypatch.setattr(CuteDSLK3ContextFmhaRunner, "_run_split_kv", classmethod(record))
    return launches


def test_k3_context_fmha_split_kv_caps(k3_fmha_gates, split_kv_launches, monkeypatch) -> None:
    """Workspace and grid caps lower the executed split count; below 2 the unsplit kernel runs."""
    from tensorrt_llm._torch.custom_ops.cute_dsl_k3_context_custom_ops import (
        CuteDSLK3ContextFmhaRunner,
    )

    # Merge, copy, copy without KV (untouched) and skip, plus padding rows after cu_q[-1].
    p = _k3_partition([300, 64, 40, 5], [8192, 0, 1000, 2000], [1, 2, 2, 0], 12, pad=7, seed=7)
    k3_fmha_gates()
    base_output, base_stats = _k3_run(p)

    def check(splits, **gates):
        knobs = k3_fmha_gates(**gates)
        assert (
            CuteDSLK3ContextFmhaRunner._kv_splits(
                knobs, *p.q.shape, p.k.shape[0], p.max_q, p.max_kv, p.op.numel()
            )
            == splits
        ), gates
        split_kv_launches.clear()
        output, stats = _k3_run(p)
        # The launch, not only the decision, uses the capped count.
        executed = [s for rows, s in split_kv_launches if rows == p.q.shape[0]]
        assert executed == ([splits] if splits > 1 else []), (gates, executed)
        if splits > 1:
            _k3_check_split(p, output, stats, base_output, base_stats)
        else:
            torch.testing.assert_close(output, base_output, atol=0, rtol=0)
            torch.testing.assert_close(stats, base_stats, atol=0, rtol=0)

    # Workspace cap: 5 MiB hold 2 of the 8 requested splits of 416 rows x 12 heads.
    check(2, SPLIT_KV="8", SPLIT_KV_MAX_MB="5")
    check(1, SPLIT_KV="8", SPLIT_KV_MAX_MB="0")
    # Grid cap (the virtual batch is grid z): 4 requests x 3 splits fit a limit of 12.
    monkeypatch.setattr(CuteDSLK3ContextFmhaRunner, "_max_grid_z", 12)
    check(3, SPLIT_KV="8")
    check(3, SPLIT_KV="auto", SPLIT_KV_MIN_KV="1024")
    # Fewer than 2 splits per request fit: the unsplit kernel runs.
    monkeypatch.setattr(CuteDSLK3ContextFmhaRunner, "_max_grid_z", 7)
    check(1, SPLIT_KV="8")


def test_k3_context_fmha_split_kv_grid_limit(k3_fmha_gates, split_kv_launches) -> None:
    """16 splits of 4100 requests would need 65600 grid z slices (CUDA limit 65535): 15 run."""
    from tensorrt_llm._torch.custom_ops.cute_dsl_k3_context_custom_ops import (
        CuteDSLK3ContextFmhaRunner,
    )

    num_requests = 4100
    q_lens, kv_lens, ops = [1] * num_requests, [0] * num_requests, [2] * num_requests
    # Two requests hold KV: 8 tiles (7 of the 15 pieces are empty) merged into the old
    # output, and 24 tiles written fresh.
    q_lens[7], kv_lens[7], ops[7] = 64, 1000, 1
    q_lens[4000], kv_lens[4000] = 200, 3000
    p = _k3_partition(q_lens, kv_lens, ops, 12, seed=5)
    k3_fmha_gates()
    base_output, base_stats = _k3_run(p)
    knobs = k3_fmha_gates(SPLIT_KV="16")
    assert (
        CuteDSLK3ContextFmhaRunner._kv_splits(
            knobs, *p.q.shape, p.k.shape[0], p.max_q, p.max_kv, num_requests
        )
        == 15
    )
    split_kv_launches.clear()
    output, stats = _k3_run(p)
    assert [s for rows, s in split_kv_launches if rows == p.q.shape[0]] == [15]
    _k3_check_split(p, output, stats, base_output, base_stats)


def test_k3_context_fmha_split_kv_warmup(k3_fmha_gates, split_kv_launches, monkeypatch) -> None:
    """The first op call reserves the workspace and compiles the split path.

    The first split call afterwards compiles no kernel and allocates no memory, also with
    another cu_kv dtype, another batch size and metadata rows that are not 16-byte aligned
    (chunked prefill passes rows of its [loops, requests] tables). Neither call syncs the host.
    """
    import triton

    from tensorrt_llm._torch.custom_ops.cute_dsl_k3_context_custom_ops import (
        CuteDSLK3ContextFmhaRunner,
    )

    # No other test splits with 24 heads: the split kernels compile in this test.
    heads, device = 24, torch.cuda.current_device()
    p = _k3_partition([200, 33, 17], [16384, 5000, 0], [2, 1, 2], heads, seed=3)
    k3_fmha_gates()
    base_output, base_stats = _k3_run(p)
    compiles = []

    def record_compile(*args, **kwargs):
        # Called by Triton on every in-memory cache miss, before it compiles.
        compiles.append(str(kwargs.get("repr", args)))
        return False

    def call_without_host_sync(partition, output, stats, **metadata):
        torch.cuda.set_sync_debug_mode("error")
        try:
            _k3_call(partition, output, stats, **metadata)
        finally:
            torch.cuda.set_sync_debug_mode("default")
        torch.cuda.synchronize()

    monkeypatch.setattr(triton.knobs.runtime, "jit_cache_hook", record_compile)
    knobs = k3_fmha_gates(SPLIT_KV="auto")
    # Like mla.py's split-K context warmup: 128 tokens over 128 KV tokens, which do not split.
    w = _k3_partition([128], [128], [2], heads, seed=4)
    call_without_host_sync(w, w.old_output.clone(), w.old_stats.clone())
    assert split_kv_launches == [(1, 2), (1, 2)]
    assert CuteDSLK3ContextFmhaRunner._split_kv_ready[(device, heads)] is knobs
    assert CuteDSLK3ContextFmhaRunner._split_kv_workspaces[device].numel() == 512 << 20
    split_key = (torch.float8_e4m3fn, heads, False, torch.int64, torch.float16)
    assert split_key in CuteDSLK3ContextFmhaRunner.kernel_cache
    # Setup kernel: one compile per cu_kv dtype; merge kernel: one.
    assert sum("_k3_split_kv_setup_kernel" in c for c in compiles) == 2, compiles
    assert sum("_k3_split_kv_merge_kernel" in c for c in compiles) == 1, compiles

    num_requests = p.op.numel()
    cu_q = torch.zeros(2, num_requests + 2, dtype=torch.int32, device="cuda")[1, :-1]
    cu_k = torch.zeros(2, num_requests + 2, dtype=torch.int32, device="cuda")[1, :-1]
    op = torch.zeros(2, num_requests, dtype=torch.int64, device="cuda")[1]
    assert all(t.data_ptr() % 16 for t in (cu_q, cu_k, op))
    cu_q.copy_(p.cu_q)
    cu_k.copy_(p.cu_k)
    op.copy_(p.op)
    output, stats = p.old_output.clone(), p.old_stats.clone()
    cute_keys = set(CuteDSLK3ContextFmhaRunner.kernel_cache)
    compiles.clear()
    split_kv_launches.clear()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    allocated = torch.cuda.memory_allocated()
    call_without_host_sync(p, output, stats, cu_q=cu_q, cu_k=cu_k, op=op)
    assert len(split_kv_launches) == 1 and split_kv_launches[0][1] > 1, split_kv_launches
    assert compiles == []
    assert set(CuteDSLK3ContextFmhaRunner.kernel_cache) == cute_keys
    # The workspace is the persistent buffer, so the split call allocates nothing.
    assert torch.cuda.max_memory_allocated() == allocated
    _k3_check_split(p, output, stats, base_output, base_stats)


def test_k3_context_fmha_split_kv_streams(k3_fmha_gates) -> None:
    """Split calls on two streams share the workspace in order, without a host sync."""
    problems = [_k3_partition([200, 33], [16384, 5000], [2, 1], 12, seed=s) for s in (21, 22)]
    k3_fmha_gates(SPLIT_KV="4")
    expected = [_k3_run(p) for p in problems]
    results = [(p.old_output.clone(), p.old_stats.clone()) for p in problems]
    side = torch.cuda.Stream()
    torch.cuda.synchronize()
    # The default stream sleeps (~0.4 s), so the first call queues behind it.
    torch.cuda._sleep(1_000_000_000)
    _k3_call(problems[0], *results[0])
    with torch.cuda.stream(side):
        _k3_call(problems[1], *results[1])
    time.sleep(0.05)
    # The host is back while the default stream sleeps, and the side-stream call waits for it
    # instead of overwriting the workspace of the queued first call.
    assert not side.query()
    torch.cuda.synchronize()
    for (output, stats), (expected_output, expected_stats) in zip(results, expected):
        torch.testing.assert_close(output, expected_output, atol=0, rtol=0)
        torch.testing.assert_close(stats, expected_stats, atol=0, rtol=0)
