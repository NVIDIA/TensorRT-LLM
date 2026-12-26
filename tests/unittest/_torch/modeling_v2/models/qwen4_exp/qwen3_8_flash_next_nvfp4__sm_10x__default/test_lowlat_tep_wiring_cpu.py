# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for Qwen3.8 NVFP4 low-latency & TEP modeling.py wiring and guards."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm import (
    bf16_sharded_shared_fused_pdl as sh_fused,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import bf16_gemv_lamport_ar as gemv_ar
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import (
    nvls_multimem_gemv_finar as nvls_mm,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import tiny_m_nvfp4_moe_fc12 as tiny_m
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_nvfp4__sm_10x__default import (
    modeling as M,
)


@pytest.mark.cpu_only
def test_default_off_env_switches(monkeypatch):
    """Every newly wired low-latency / TEP env switch defaults OFF when unset."""
    env_vars = (
        M.FAST_BF16_HEAD_ENV,
        M.VERIFY_BF16_HEAD_ENV,
        M.VERIFY_BF16_GUMBEL_ENV,
        M.TEP_ROUTE_FIRST_ENV,
        M.FAST_MTP_FCH_ENV,
        M.MTP_HEAD_HC_PAIR_ENV,
        M.TEP_GDN_LOWBATCH_LEAN_ENV,
        M.TEP_GEMV_AR_ENV,
        M.TEP_FINAR_SHARED_PDL_ENV,
        sh_fused.SHARED_1LAUNCH_ENV,
        nvls_mm.TEP_NVLS_MULTIMEM_ENV,
        tiny_m.TINY_M_MOE_FC12_ENV,
        tiny_m.TINY_M_MOE_FC1_ENV,
    )
    for var in env_vars:
        monkeypatch.delenv(var, raising=False)
        assert not M._switch(var, default=False), f"{var} should default OFF"
    assert not sh_fused.shared_1launch_enabled()
    assert not nvls_mm.nvls_multimem_enabled()
    assert not tiny_m.tiny_m_moe_fc12_enabled()
    assert not tiny_m.tiny_m_moe_fc1_enabled()


@pytest.mark.cpu_only
def test_tiny_m_moe_fc12_enabled_integer_overrides(monkeypatch):
    """Integer max-M overrides (e.g. =8) must report enabled=True and max_m=8."""
    for val in ("", "0", "false", "no", "off"):
        monkeypatch.setenv(tiny_m.TINY_M_MOE_FC12_ENV, val)
        assert tiny_m.tiny_m_moe_fc12_enabled() is False
        assert tiny_m.tiny_m_moe_fc12_max_m() == 0
    for val in ("1", "true", "yes", "on"):
        monkeypatch.setenv(tiny_m.TINY_M_MOE_FC12_ENV, val)
        assert tiny_m.tiny_m_moe_fc12_enabled() is True
        assert tiny_m.tiny_m_moe_fc12_max_m() == tiny_m.DEFAULT_MAX_M
    for val in ("4", "8", "16", "32"):
        monkeypatch.setenv(tiny_m.TINY_M_MOE_FC12_ENV, val)
        assert tiny_m.tiny_m_moe_fc12_enabled() is True
        assert tiny_m.tiny_m_moe_fc12_max_m() == int(val)


@pytest.mark.cpu_only
def test_tep_route_first_active_modes(monkeypatch):
    """TEP_ROUTE_FIRST mode gating across off/1/all and invalid rejection."""
    core4 = SimpleNamespace(attn_tp_size=4, mapping=SimpleNamespace(tp_size=4))
    core8 = SimpleNamespace(attn_tp_size=8, mapping=SimpleNamespace(tp_size=8))

    for off_val in ("", "0", "false", "off", "no"):
        monkeypatch.setattr(M, "_TEP_ROUTE_FIRST", off_val)
        assert M._tep_route_first_active(core4, 4) is False
        assert M._tep_route_first_active(core8, 12) is False

    monkeypatch.setattr(M, "_TEP_ROUTE_FIRST", "1")
    assert M._tep_route_first_active(core4, 4) is True
    assert M._tep_route_first_active(core4, 8) is False
    assert M._tep_route_first_active(core8, 4) is True
    assert M._tep_route_first_active(core8, 8) is False
    assert M._tep_route_first_active(core8, 12) is True

    monkeypatch.setattr(M, "_TEP_ROUTE_FIRST", "all")
    assert M._tep_route_first_active(core4, 8) is True
    assert M._tep_route_first_active(core8, 8) is True

    monkeypatch.setattr(M, "_TEP_ROUTE_FIRST", "bogus")
    with pytest.raises(ValueError, match=M.TEP_ROUTE_FIRST_ENV):
        M._tep_route_first_active(core4, 4)


@pytest.mark.cpu_only
def test_nvls_wrappers_pf_cfg_and_out_validation():
    """TepNvlsFinar / TepNvlsTpSum reject non-None pf_cfg and validate out= buffers."""
    finar_stub = object.__new__(nvls_mm.TepNvlsFinar)
    finar_stub.max_rows = 64
    with pytest.raises(NotImplementedError):
        finar_stub(None, None, None, 4, 0, pf_cfg=object())
    # pf_cfg=None reaches operand validation (RuntimeError), not TypeError/NotImplementedError.
    with pytest.raises((RuntimeError, AttributeError)):
        finar_stub(
            torch.zeros(1), torch.zeros(1), torch.zeros(1, dtype=torch.int32), 4, 0, pf_cfg=None
        )

    tpsum_stub = object.__new__(nvls_mm.TepNvlsTpSum)
    tpsum_stub.max_rows = 64
    tpsum_stub.small_max_rows = 16
    with pytest.raises(NotImplementedError):
        tpsum_stub(torch.zeros(4, nvls_mm.HIDDEN, dtype=torch.bfloat16), pf_cfg=object())
    # Invalid operand shape fails with RuntimeError (not TypeError/NotImplementedError) under pf_cfg=None
    with pytest.raises(RuntimeError, match="invalid operand"):
        tpsum_stub(torch.zeros(4, 16, dtype=torch.bfloat16), pf_cfg=None)
    # Invalid out= shape fails with RuntimeError under pf_cfg=None
    with pytest.raises(RuntimeError, match="invalid out"):
        tpsum_stub(
            torch.zeros(4, nvls_mm.HIDDEN, dtype=torch.bfloat16),
            pf_cfg=None,
            out=torch.zeros(2, nvls_mm.HIDDEN, dtype=torch.bfloat16),
        )

    gemv_stub = object.__new__(gemv_ar.TepGemvLamportAr)
    gemv_stub.k = 1536
    gemv_stub.max_rows = 8
    gemv_stub.tc_fns = {}
    with pytest.raises(RuntimeError, match="invalid operands"):
        gemv_stub(
            torch.zeros(4, 1536, dtype=torch.bfloat16),
            torch.zeros(1536, gemv_ar.HIDDEN, dtype=torch.bfloat16),
        )


@pytest.mark.cpu_only
def test_verify_bf16_head_p0_guards():
    """_VerifyBf16Head.verify_tokens enforces temperature_only, watermark_ready,
    is_ragged_verify, use_rejection_sampling, greedy_on/gumbel_on, and worker invariants."""
    head = object.__new__(M._VerifyBf16Head)
    w = torch.zeros(128, 256, dtype=torch.bfloat16)
    lm_head = SimpleNamespace(weight=w, tp_size=4)
    head.lm_head = lm_head
    head.hidden_size = 256
    head.weight_dtype = torch.bfloat16
    head.max_rows = 4
    head._greedy_on = False
    head._gumbel_on = True
    head._pdl = False
    head.sample = lambda x: torch.zeros(x.shape[0], dtype=torch.int32)

    lp = object.__new__(M.LogitsProcessor)
    worker = SimpleNamespace(
        guided_decoder=None,
        verifies_on_target_shard=True,
        samples_sharded_temperature=True,
        _verifies_target_by_argmax=lambda: True,
        _gumbel_seed=torch.zeros(1, dtype=torch.int64),
    )
    rows = torch.zeros(2, 256, dtype=torch.bfloat16)

    def _md(**kw):
        base = dict(
            is_all_greedy_sample=False,
            temperature_only=True,
            is_ragged_verify=False,
            enable_penalty=False,
            can_hold_logprob_request=False,
            has_logprob_request=False,
            watermark_ready=False,
            use_rejection_sampling=False,
            temperatures=torch.ones(2, dtype=torch.float32),
        )
        base.update(kw)
        return SimpleNamespace(**base)

    # Greedy must not fire when _greedy_on=False (even if is_all_greedy_sample=True)
    assert (
        head.verify_tokens(
            worker, lm_head, lp, _md(is_all_greedy_sample=True, temperature_only=False), rows
        )
        is None
    )
    # Non-temperature-only must not fire Gumbel
    assert head.verify_tokens(worker, lm_head, lp, _md(temperature_only=False), rows) is None
    # Watermark ready must bail out
    assert head.verify_tokens(worker, lm_head, lp, _md(watermark_ready=True), rows) is None
    # Ragged verify must bail out
    assert head.verify_tokens(worker, lm_head, lp, _md(is_ragged_verify=True), rows) is None
    # Rejection sampling must bail out
    assert head.verify_tokens(worker, lm_head, lp, _md(use_rejection_sampling=True), rows) is None
    # Missing samples_sharded_temperature must bail out
    worker_no_temp = SimpleNamespace(**{**worker.__dict__, "samples_sharded_temperature": False})
    assert head.verify_tokens(worker_no_temp, lm_head, lp, _md(), rows) is None
    # Greedy fires when _greedy_on=True and is_all_greedy_sample=True
    head._greedy_on = True
    got = head.verify_tokens(
        worker, lm_head, lp, _md(is_all_greedy_sample=True, temperature_only=False), rows
    )
    assert got is not None and tuple(got.shape) == (2,)


@pytest.mark.cpu_only
def test_tep_finar_shared_modes_and_served_collective_free(monkeypatch):
    """_tep_finar_shared_served stays host-only and widens rows under PDL / 1-launch switches."""
    core = SimpleNamespace(attn_tp_size=8, shared_inter=640, hidden=2560)
    monkeypatch.setenv(M.TEP_FINAR_SHARED_ENV, "1")
    monkeypatch.delenv(M.TEP_FINAR_SHARED_PDL_ENV, raising=False)
    monkeypatch.delenv(sh_fused.SHARED_1LAUNCH_ENV, raising=False)

    assert M._tep_finar_shared_modes(core) == (False, False)
    served_default = M._tep_finar_shared_served(core, (1, 4, 8, 12, 16))
    assert served_default is not None and all(r in M._TEP_FINAR_SHARED_ROWS for r in served_default)

    monkeypatch.setenv(sh_fused.SHARED_1LAUNCH_ENV, "1")
    assert M._tep_finar_shared_modes(core) == (False, True)
    served_1l = M._tep_finar_shared_served(core, (1, 4, 8, 12, 16, 20, 24, 28, 32))
    assert served_1l == M._TEP_FINAR_SHARED_PDL_ROWS


@pytest.mark.cpu_only
def test_lowlat_tep_switch_registry_has_three_fields():
    """CODE_RULES.md ModelCore rule: every registered switch documents why, default, and when."""
    assert len(M._LOWLAT_TEP_SWITCHES) >= 35
    for name, entry in M._LOWLAT_TEP_SWITCHES.items():
        assert name.startswith("TRTLLM_QWEN4_EXP_")
        assert isinstance(entry, tuple) and len(entry) == 3
        why, default, when = entry
        assert why.strip() and default.strip() and when.strip(), f"incomplete entry for {name}"


@pytest.mark.cpu_only
def test_w2_dep_combine_fold_pf_cfg_and_route6144_wiring(monkeypatch):
    """Wave-2 DEP combine-fold XLAYER_PF unpacking, route6144 tile32 defaults, and early kwarg."""
    import inspect

    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import (
        dep_a2a_combine_fold as a2a_cf,
    )
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import route6144_fast as r6_fast

    # _unpack_pf_cfg supports None, 2-tuple (mode, spans), 5-tuple, and disabled switch
    assert a2a_cf._unpack_pf_cfg(None) == (0, 0, 0, 0, 0)
    monkeypatch.setattr(a2a_cf, "_A2A_FOLD_XLAYER_PF", True)
    assert a2a_cf._unpack_pf_cfg((2, ())) == (0, 0, 0, 0, 0)
    assert a2a_cf._unpack_pf_cfg((2, ((4096, 16384),))) == (2, 4096, 16384, 0, 0)
    assert a2a_cf._unpack_pf_cfg((2, ((4096, 16384), (8192, 32768)))) == (
        2,
        4096,
        16384,
        8192,
        32768,
    )
    assert a2a_cf._unpack_pf_cfg((1, 1024, 2048, 4096, 8192)) == (1, 1024, 2048, 4096, 8192)
    # Invalid mode, null base pointers, misaligned bulk addr, and non-multiple-of-16 bulk bytes
    assert a2a_cf._unpack_pf_cfg((5, 4096, 16384, 0, 0)) == (0, 0, 0, 0, 0)
    assert a2a_cf._unpack_pf_cfg((1, 0, 16384, 0, 0)) == (0, 0, 0, 0, 0)
    assert a2a_cf._unpack_pf_cfg((1, 4098, 16384, 0, 0)) == (0, 0, 0, 0, 0)
    assert a2a_cf._unpack_pf_cfg((1, 4096, 20, 0, 0)) == (1, 4096, 16, 0, 0)
    assert a2a_cf._unpack_pf_cfg((1, 4096, 12, 0, 0)) == (0, 0, 0, 0, 0)
    monkeypatch.setattr(a2a_cf, "_A2A_FOLD_XLAYER_PF", False)
    assert a2a_cf._unpack_pf_cfg((2, ((4096, 16384),))) == (0, 0, 0, 0, 0)

    # A2aFold.ensure_pf_compiled covers 2k, 1k, and strided (ct < 0 -> pf_mode=0 clamp)
    monkeypatch.setattr(a2a_cf, "_A2A_FOLD_XLAYER_PF", True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    poll_keys: list[tuple] = []
    comp_calls: list[tuple] = []
    monkeypatch.setattr(a2a_cf, "_compile_poll_2k", lambda k: poll_keys.append(k))
    fold = object.__new__(a2a_cf.A2aFold)
    fold.rank, fold.world, fold.hidden, fold.topk, fold.hc_count = 0, 8, 2560, 10, 4
    fold.pdl, fold.fast, fold.dbg, fold.sm_count = True, False, 0, 152
    fold.compiled = lambda ct, f, inj, pf_mode=0: comp_calls.append((ct, f, inj, pf_mode))
    monkeypatch.setattr(a2a_cf._dep_a2a_config, "use_two_kernels", lambda _w, sl: sl == 16)
    fold.ctas = lambda sl: -2 if sl == 64 else 4
    fold.ensure_pf_compiled(
        2, [16, 32, 64], fold_rows={16: ("fin",), 32: ("inject",), 64: ("fin",)}
    )
    assert [k[-1] for k in poll_keys] == [0, 2]
    assert (4, False, True, 0) in comp_calls and (4, False, True, 2) in comp_calls
    assert (-2, True, False, 0) in comp_calls and (-2, True, False, 2) not in comp_calls

    # route6144_fast CPU device handling and skip_pass1 guard
    cpu_buf = r6_fast.get_part_buf(torch.device("cpu"), 32, ncta=64)
    assert cpu_buf.shape == (64, 32) and cpu_buf.device.type == "cpu"
    with pytest.raises(ValueError, match="part_buf"):
        r6_fast.route6144_ids32_fast(
            torch.zeros((8, 10), dtype=torch.int32),
            torch.zeros(64, dtype=torch.int32),
            128,
            0,
            32,
            skip_pass1=True,
            part_buf=None,
        )

    # pf_cfg / pf_mode / early APIs wired across combine-fold, route6144, and modeling
    assert "pf_cfg" in inspect.signature(a2a_cf.A2aFold.run).parameters
    assert "pf_cfg" in inspect.signature(a2a_cf.run_2k).parameters
    assert "pf_mode" in inspect.signature(a2a_cf.A2aFold.compiled).parameters
    assert hasattr(a2a_cf.A2aFold, "ensure_pf_compiled")
    assert "early" in inspect.signature(r6_fast.route6144_ids32_fast).parameters
    assert "pf_cfg" in inspect.signature(M._dp_a2a_routed).parameters
    assert "pf_cfg" in inspect.signature(M._dp_a2a_fold_combine).parameters

    # ROUTE6144_TILE32 defaults OFF; XLAYER_PF auto DEP widens to 16:128
    import os

    if not os.environ.get("TRTLLM_QWEN4_EXP_ROUTE6144_TILE32"):
        assert M._ROUTE6144_TILE32 is False
        assert M._R6_TILES == (128, 256)
        assert M._R6_MIN_G == 512


@pytest.mark.cpu_only
def test_w2_group_sharded_sampling_cute_gather_and_gumbel_defaults():
    """Wave-2 GroupShardedVerify CuTeDSL gather & fused Gumbel switches default OFF."""
    import inspect
    import os

    from tensorrt_llm._torch.speculative import group_sharded_sampling as gss

    if not os.environ.get("TRTLLM_QWEN4_EXP_GSS_CUTE_GATHER"):
        assert gss._GSS_CUTE_GATHER is False
    if not os.environ.get("TRTLLM_QWEN4_EXP_GSS_FUSED_GUMBEL"):
        assert gss._GSS_FUSED_GUMBEL is False
    if not os.environ.get("TRTLLM_QWEN4_EXP_GSS_1CTA"):
        assert gss._GSS_1CTA is False
    assert "FUSED_KEYS" in inspect.signature(gss._select_kernel.fn).parameters

    stub = object.__new__(gss.GroupShardedVerify)
    stub._peers_aligned16 = True
    stub.hidden = 2560
    stub.max_rows = 4
    stub.group_size = 4
    stub._local_keys = None
    stub.weight = torch.empty((16, 2560), dtype=torch.bfloat16)
    stub.calls = torch.zeros(1, dtype=torch.int64)
    assert stub.prewarm_cute_gather() is False
    assert stub.prewarm_fused_gumbel(16) is False
    # Bounds and device checks reject invalid inputs BEFORE touching gather/collectives
    with pytest.raises(ValueError, match="0 < count"):
        stub.logits(torch.empty((0, 2560), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="0 < count"):
        stub.logits(torch.empty((5, 2560), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="CUDA bfloat16"):
        stub.logits(torch.empty((2, 2560), dtype=torch.bfloat16))
