# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common import (
    jit_prewarm,
)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("max_num_tokens", "ep", "rank", "pdl", "has_table"),
    [
        (8192, 4, 7, True, True),
        (10240, 4, 7, False, True),
        (12288, 10, 13, True, True),
        (32768, 4, 7, True, True),
        (32768, 4, 3, True, False),
        (65536, 4, 7, True, True),
    ],
)
def test_pp4_context_prewarms_shared_situ_and_attn_res(
    monkeypatch: pytest.MonkeyPatch,
    max_num_tokens: int,
    ep: int,
    rank: int,
    pdl: bool,
    has_table: bool,
) -> None:
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.activation import (
        situ_and_mul,
        situ_and_mul_mxfp8,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep import (
        modeling,
    )
    from tensorrt_llm.mapping import Mapping

    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", str(int(pdl)))
    monkeypatch.setenv("TRTLLM_K31_NV_PREWARM_ALL", "1" if ep == 10 else "0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    mapping = Mapping(
        world_size=4 * ep,
        rank=rank,
        tp_size=ep,
        pp_size=4,
        moe_ep_size=ep,
        enable_attention_dp=True,
    )
    config = SimpleNamespace(
        mapping=mapping,
        max_num_tokens=max_num_tokens,
        moe_load_balancer=None,
        use_cuda_graph=False,
        sparse_attention_config=SimpleNamespace(indexer_k_dtype="fp8"),
    )
    meta = torch.device("meta")
    table = torch.empty(2 * 65536, device=meta) if has_table else None
    monkeypatch.setattr(torch, "device", lambda *_: meta)
    shared = Mock(spec=modeling.K31Nvfp4Mxfp8SituMLP, _situ_table=table, _mxfp8_lowm=True)
    kda = Mock(
        spec=modeling.K31Nvfp4DepKDALinearAttention,
        _pp_retained_conv=modeling.pp_prefill.uses_pp4_attention(config),
        _pp_packed_gnq=False,
    )
    model = SimpleNamespace(
        _hidden_size=7168,
        _pp_layer_indices=list(mapping.pp_layers(93)),
        _attn_res_block_size=12,
        _pp_prefill_mix=False,
        _pp_shared_mx=False,
        modules=lambda: (shared, kda),
    )

    attn_res, post_add, retained, context = Mock(), Mock(), Mock(), Mock()
    monkeypatch.setattr(jit_prewarm, "prewarm_pp_attn_res", attn_res)
    monkeypatch.setattr(jit_prewarm, "prewarm_pp_persistent_post_add", post_add)
    monkeypatch.setattr(jit_prewarm, "prewarm_pp_retained_conv", retained)
    monkeypatch.setattr(jit_prewarm, "prewarm_pp_indexer_topk", Mock())
    monkeypatch.setattr(modeling.pp_runtime, "prewarm_pp_context_kernels", context)
    bf16, kernel = Mock(), MagicMock()
    monkeypatch.setattr(situ_and_mul, "situ_and_mul", bf16)
    monkeypatch.setattr(situ_and_mul_mxfp8, "get_sm_version", lambda: 103)
    monkeypatch.setattr(situ_and_mul_mxfp8, "_situ_and_mul_mxfp8_kernel", kernel)
    prewarm = Mock(wraps=jit_prewarm.prewarm_pp_shared_situ)
    monkeypatch.setattr(jit_prewarm, "prewarm_pp_shared_situ", prewarm)

    target = SimpleNamespace(model_config=config, model=model, spec_worker=None)
    modeling.ModelingV2KimiK31ProNvfp4Sm103Dep.post_load_weights(target)

    prewarm.assert_called_once_with(table, warm_bf16=not mapping.is_first_pp_rank())
    assert bf16.called == (not mapping.is_first_pp_rank())
    attn_res.assert_called_once_with(model._pp_layer_indices, 12, warm_coefficients=True)
    post_add.assert_called_once_with(model._pp_layer_indices, 12)
    assert retained.called == (jit_prewarm.prewarm_enabled() and kda._pp_retained_conv)
    assert context.call_args.kwargs["pp4_prefill_max_rows"] == max_num_tokens

    # Triton specializes on row alignment, the table pointer type and the compile-time flags.
    variants = set()
    for call in kernel.__getitem__.return_value.call_args_list:
        args = call.kwargs
        assert args["x_ptr"].shape == (args["rows"], 2 * 6144)
        assert args["x_ptr"].dtype == torch.bfloat16
        assert args["table"] is None or args["table"] is table
        assert args["LAUNCH_WITH_PDL"] == (pdl and not args["SHARED_VERIFY"])
        assert args["SHARED_CAPS"] == args["SHARED_VERIFY"]
        if args["rows"] == 1:
            continue
        variants.add(
            (
                args["rows"] % 16 == 0,
                args["table"] is not None,
                args["BLOCK_SIZE"],
                args["FILL_PADDING"],
                args["FLAT_TILES"],
            )
        )
    for aligned in (False, True):
        assert (aligned, False, 1024, False, 0) in variants
        assert (aligned, False, 2048, False, 0) in variants
        assert (aligned, False, 2048, True, 0) in variants
        assert ((aligned, True, 1024, False, 0) in variants) == has_table
        assert ((aligned, True, 1024, False, 6) in variants) == (
            has_table and max_num_tokens >= 65536
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize("max_num_tokens", [8192, 10240, 32768])
def test_pp4_large_context_prewarms_shorter_steps(
    monkeypatch: pytest.MonkeyPatch, max_num_tokens: int
) -> None:
    from contextlib import nullcontext

    from tensorrt_llm._torch.custom_ops import cute_dsl_kimi_k3_custom_ops
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.ssm import (
        reset_recurrent_state_rows,
        rms_norm_gated,
        rubin_kda_prefill_ops,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common import (
        pp_runtime,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.gemm import (
        ctx_cublas_mxfp8,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import dep_mla_ctx_q_fp8
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec import strict_accept

    meta = torch.device("meta")
    monkeypatch.setattr(torch, "device", lambda *_: meta)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    stream = Mock()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: stream)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (10, 3))
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(multi_processor_count=152)
    )
    monkeypatch.setattr(
        reset_recurrent_state_rows, "_reset_recurrent_state_rows_kernel", MagicMock()
    )
    monkeypatch.setattr(dep_mla_ctx_q_fp8, "dep_mla_ctx_q_fp8", Mock())
    monkeypatch.setattr(dep_mla_ctx_q_fp8, "dep_mla_ctx_q_fp8_and_pad_pe", Mock())
    monkeypatch.setattr(strict_accept, "strict_accept", Mock())
    monkeypatch.setattr(cute_dsl_kimi_k3_custom_ops, "_compile_prefill", Mock())
    monkeypatch.setattr(rubin_kda_prefill_ops, "_compile_prefill", Mock())
    monkeypatch.setattr(jit_prewarm, "prewarm_packed_conv", Mock())
    monkeypatch.setattr(jit_prewarm, "prewarm_mxfp8", Mock())
    monkeypatch.setattr(jit_prewarm, "prewarm_flashinfer_ctx", Mock())
    monkeypatch.setattr(jit_prewarm, "prewarm_gvr_prefill", Mock())

    norm, bmm, project = MagicMock(), Mock(), Mock()
    monkeypatch.setattr(rms_norm_gated, "_pdl_device_policy", lambda _: (True, 152))
    monkeypatch.setattr(rms_norm_gated, "_rms_norm_gated_fwd_multirow_kernel", norm)
    monkeypatch.setattr(torch, "bmm", bmm)
    monkeypatch.setattr(ctx_cublas_mxfp8, "ctx_cublas_min_rows", lambda: 2048)
    monkeypatch.setattr(ctx_cublas_mxfp8, "nv_mxfp8_project", project)
    pp_runtime.prewarm_pp_context_kernels(pp4_prefill_max_rows=max_num_tokens)

    stream.synchronize.assert_called_once()
    launches = norm.__getitem__.return_value.call_args_list
    assert {
        (call.kwargs["LARGE_CONTEXT"], call.kwargs["LAUNCH_WITH_PDL"])
        for call in launches
        if call.args[2].dtype == torch.bfloat16
    } == {(False, True), (False, False), (True, False)}
    assert any(call.args[0].shape == (96, 5873, 512) for call in bmm.call_args_list)
    assert {2048, 2049, 2561} <= {
        call.args[0].shape[0]
        for call in project.call_args_list
        if call.args[1].shape == (49152, 7168)
    }


@pytest.mark.cpu_only
def test_ep10_prefill_prewarm_uses_serving_layouts(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import (
        gather_k_cache_paged,
        indexer_topk_prefill,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm import kda_prefill_conv

    conv, gather = Mock(), Mock()
    monkeypatch.setattr(kda_prefill_conv, "kda_retained_prefill_conv", conv)
    monkeypatch.setattr(gather_k_cache_paged, "k31_gather_k_cache_paged", gather)
    jit_prewarm.prewarm_pp_retained_conv(torch.device("meta"))

    conv.assert_called_once()
    packed, weight, state, starts, slots, init, rows = conv.call_args.args
    assert rows == 8192
    assert packed.shape == (rows, 49152) and packed.stride() == (49152, 1)
    assert weight.shape == (36864, 4) and state.shape == (1, 36864, 3)
    assert packed.dtype == weight.dtype == state.dtype == torch.bfloat16
    assert starts.dtype == slots.dtype == torch.int32 and init.dtype == torch.bool
    assert (starts.numel(), slots.numel(), init.numel()) == (2, 1, 1)

    indexer = Mock(use_fp4=False, index_topk=2048)
    indexer.weights_proj.weight.device = torch.device("cuda")
    monkeypatch.setattr(indexer_topk_prefill, "indexer_topk_prefill", Mock())
    monkeypatch.setattr(
        torch,
        "zeros",
        lambda shape, *, dtype, device: torch.empty(shape, dtype=dtype, device="meta"),
    )
    jit_prewarm.prewarm_pp_indexer_topk([indexer])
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
