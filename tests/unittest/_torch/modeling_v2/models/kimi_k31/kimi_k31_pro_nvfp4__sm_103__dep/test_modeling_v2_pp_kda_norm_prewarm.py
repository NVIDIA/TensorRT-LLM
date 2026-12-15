# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common import (
    jit_prewarm,
)


@pytest.mark.cpu_only
def test_ep10_prefill_prewarm_uses_serving_layouts(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import gather_k_cache_paged
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm import kda_prefill_conv

    conv, gather = Mock(), Mock()
    monkeypatch.setattr(kda_prefill_conv, "kda_retained_prefill_conv", conv)
    monkeypatch.setattr(gather_k_cache_paged, "k31_gather_k_cache_paged", gather)
    jit_prewarm.prewarm_pp_ep10_prefill(torch.device("meta"))

    conv.assert_called_once()
    packed, weight, state, starts, slots, init, rows = conv.call_args.args
    assert rows == 8192
    assert packed.shape == (rows, 49152) and packed.stride() == (49152, 1)
    assert weight.shape == (36864, 4) and state.shape == (1, 36864, 3)
    assert packed.dtype == weight.dtype == state.dtype == torch.bfloat16
    assert starts.dtype == slots.dtype == torch.int32 and init.dtype == torch.bool
    assert (starts.numel(), slots.numel(), init.numel()) == (2, 1, 1)
    gather.assert_called_once()
    page, key, scale, start, count, dim = gather.call_args.args
    assert page.shape == (1, 64, 1, 132) and page.dtype == torch.uint8
    assert key.dtype == scale.dtype == torch.int64
    assert (start, count, dim) == (0, 1, 128)


@pytest.mark.cpu_only
def test_tvm_ffi_build_dir_rejects_symlink_and_world_writable(tmp_path) -> None:
    import os
    from pathlib import Path

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention._tvm_ffi_build import (
        resolve_tvm_ffi_build_dir,
    )

    good_root = tmp_path / "good"
    good_root.mkdir(mode=0o700)
    resolved = Path(resolve_tvm_ffi_build_dir("unit_test_mod", [str(good_root)]))
    assert resolved == good_root / f"tllm-tvm-ffi-{os.getuid()}" / "unit_test_mod"
    assert resolved.is_dir()
    assert (os.lstat(resolved).st_mode & 0o777) == 0o700

    # A pre-planted symlink at the target build dir must be rejected and fall back.
    bad_root = tmp_path / "bad_symlink"
    bad_root.mkdir(mode=0o700)
    user_dir = bad_root / f"tllm-tvm-ffi-{os.getuid()}"
    user_dir.mkdir(mode=0o700)
    decoy = tmp_path / "decoy"
    decoy.mkdir(mode=0o700)
    (user_dir / "unit_test_mod").symlink_to(decoy)
    fallback = Path(resolve_tvm_ffi_build_dir("unit_test_mod", [str(bad_root), str(good_root)]))
    assert fallback == resolved

    # A non-sticky world-writable root must be rejected too.
    ww_root = tmp_path / "ww_root"
    ww_root.mkdir()
    os.chmod(ww_root, 0o777)
    fallback2 = Path(resolve_tvm_ffi_build_dir("unit_test_mod", [str(ww_root), str(good_root)]))
    assert fallback2 == resolved


@pytest.mark.cpu_only
@pytest.mark.parametrize("lowm_env", ["1", "0"])
def test_prewarm_mxfp8_launches_variants_with_isolation(
    monkeypatch: pytest.MonkeyPatch, lowm_env: str
) -> None:
    from contextlib import nullcontext
    from dataclasses import dataclass
    from types import SimpleNamespace
    from unittest.mock import Mock

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm import mxfp8_lowm_gemm as mx
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm import (
        mxfp8_quantize_r128c4 as q,
    )

    monkeypatch.setenv("TRTLLM_K31_MXFP8_LOWM", lowm_env)

    @dataclass(frozen=True)
    class _FakeTactic:
        weight_panels: bool

    def _fake_cache_fn(calls):
        def _fn(*args):
            calls.append(args)
            return None

        _fn.cache_info = lambda: SimpleNamespace(currsize=len(calls))
        return _fn

    low_compiled, mid_compiled, midq_compiled, q_compiled = [], [], [], []
    gemm_launches, preq_launches, quant_launches = [], [], []
    tactic_a = _FakeTactic(weight_panels=False)
    tactic_b = _FakeTactic(weight_panels=True)

    monkeypatch.setattr(mx, "_compiled_low_kernel", _fake_cache_fn(low_compiled))
    monkeypatch.setattr(mx, "_compiled_mid_kernel", _fake_cache_fn(mid_compiled))
    monkeypatch.setattr(mx, "_compiled_mid_quant", _fake_cache_fn(midq_compiled))
    monkeypatch.setattr(q, "_compiled", _fake_cache_fn(q_compiled))
    monkeypatch.setattr(
        jit_prewarm,
        "_mxfp8_variant_rows",
        lambda _s, _p: {
            ("low", (128, 128, tactic_a, False, False)): 8,
            ("low", (128, 128, tactic_b, False, True)): 16,
        },
    )
    monkeypatch.setattr(mx, "pack_mxfp8_weight_panels_inplace", lambda w: w)
    monkeypatch.setattr(
        mx,
        "run_mxfp8_lowm_gemm",
        lambda x, w, ws, *, tactic, use_pdl: (
            gemm_launches.append((tuple(x.shape), tactic)),
            (_ for _ in ()).throw(RuntimeError("simulated launch failure")),
        ),
    )
    monkeypatch.setattr(
        mx,
        "run_mxfp8_lowm_prequantized",
        lambda xq, xs, w, ws, *, tactic, use_pdl: preq_launches.append((tuple(xq.shape), tactic)),
    )
    monkeypatch.setattr(q, "default_config", lambda _m, _k: (1, 1, 1))
    monkeypatch.setattr(
        q,
        "mxfp8_quantize_r128c4",
        lambda x, *, config: quant_launches.append((tuple(x.shape), config)),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda _d: nullcontext())
    stream = Mock(synchronize=Mock())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: stream)
    real_device = torch.device
    monkeypatch.setattr(torch, "device", lambda *_a, **_kw: real_device("meta"))
    monkeypatch.setattr(
        torch.Tensor,
        "new_zeros",
        lambda self, *shape, dtype=None, device=None: torch.empty(
            tuple(shape[0]) if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape,
            dtype=dtype or self.dtype,
            device="meta",
        ),
    )

    def _meta_zeros(*shape, dtype=None, device=None):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return torch.empty(shape, dtype=dtype, device="meta")

    monkeypatch.setattr(torch, "zeros", _meta_zeros)
    monkeypatch.setattr(
        torch,
        "full",
        lambda shape, _val, dtype=None, device=None: torch.empty(shape, dtype=dtype, device="meta"),
    )

    gemm_cnt, quant_cnt = jit_prewarm.prewarm_mxfp8({(128, 128)}, {(128, 128)}, launch=True)
    if lowm_env == "1":
        assert gemm_cnt == 2 and quant_cnt == 1
        assert len(low_compiled) == 2
        assert len(gemm_launches) == 1
        assert len(preq_launches) == 1
    else:
        assert gemm_cnt == 0 and quant_cnt == 1
        assert low_compiled == [] and mid_compiled == [] and midq_compiled == []
        assert gemm_launches == [] and preq_launches == []
    assert len(q_compiled) == 1
    assert len(quant_launches) == 1
    stream.synchronize.assert_called_once()


@pytest.mark.cpu_only
def test_prewarm_packed_conv_launches_all_variants(monkeypatch: pytest.MonkeyPatch) -> None:
    from contextlib import nullcontext
    from unittest.mock import Mock

    import cuda.bindings.driver as cuda

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.ssm import (
        kda_packed_prefill_conv as conv,
    )

    launched: list[tuple[int, int]] = []
    variants = jit_prewarm.packed_conv_variants()

    def _fake_compile(requests: int, warps: int, _stream):
        return lambda *_args, _r=requests, _w=warps: launched.append((_r, _w))

    monkeypatch.setattr(conv, "_kernels", {})
    monkeypatch.setattr(conv, "_compile", _fake_compile)
    monkeypatch.setattr(cuda, "CUstream", lambda s: s)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda _d: nullcontext())
    stream = Mock(cuda_stream=0, synchronize=Mock())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: stream)
    real_device = torch.device
    monkeypatch.setattr(torch, "device", lambda *_a, **_kw: real_device("meta"))
    monkeypatch.setattr(
        torch.Tensor,
        "new_zeros",
        lambda self, *shape, dtype=None, device=None: torch.empty(
            tuple(shape[0]) if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape,
            dtype=dtype or self.dtype,
            device="meta",
        ),
    )

    def _meta_zeros(*shape, dtype=None, device=None):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return torch.empty(shape, dtype=dtype, device="meta")

    monkeypatch.setattr(torch, "zeros", _meta_zeros)
    monkeypatch.setattr(
        torch,
        "full",
        lambda shape, _val, dtype=None, device=None: torch.empty(shape, dtype=dtype, device="meta"),
    )
    monkeypatch.setattr(
        torch,
        "arange",
        lambda n, dtype=None, device=None: torch.empty((n,), dtype=dtype, device="meta"),
    )

    count = jit_prewarm.prewarm_packed_conv()
    assert count == len(variants)
    assert launched == list(variants)
    stream.synchronize.assert_called_once()


@pytest.mark.cpu_only
def test_prewarm_dep24_wide_shared_verify_calls_compiled_stage_with_six_args(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.kernels.moe import (
        dep_nvfp4_megamoe as megamoe_mod,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.kernels.moe import (
        dep_nvfp4_stage as stage_mod,
    )

    seen_calls: list[tuple] = []
    monkeypatch.setattr(megamoe_mod, "precompile_workspace", lambda *_a, **_kw: None)
    monkeypatch.setattr(stage_mod, "_compiled_stage", lambda *args: seen_calls.append(args))

    bucket = SimpleNamespace(topk_idx=torch.empty((1,), dtype=torch.int32, device="meta"))
    workspace = SimpleNamespace(
        wide_shared_bucket=bucket,
        wide_full_shared_bucket=None,
        _replace=lambda **_kw: SimpleNamespace(),
    )
    experts = SimpleNamespace(
        mega_fc1_weight=None,
        mega_fc1_weight_sf=None,
        mega_fc2_weight=None,
        mega_fc2_weight_sf=None,
        fc1_alpha=None,
        fc2_alpha=None,
        fc1_norm_const=None,
        _padded_ep_size=24,
    )
    jit_prewarm.prewarm_dep24_wide_shared_verify(workspace, experts)
    assert len(seen_calls) == 2
    assert all(len(c) == 6 for c in seen_calls)
    assert [c[-1] for c in seen_calls] == [stage_mod._ROUTE_ONLY, stage_mod._QUANT_ONLY]
