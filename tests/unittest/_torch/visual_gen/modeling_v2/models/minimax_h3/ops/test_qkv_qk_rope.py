# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch import cute_dsl_utils
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels import (
    qkv_qk_rope_cute as qkv_qk_rope_cute_module,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels import (
    qkv_qk_rope_push_cute as push_module,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels.qkv_qk_rope_cute import (
    EPS,
    HEAD_DIM,
    K_DIM,
    N_QKV,
    NUM_HEADS,
    ROT,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.qkv_qk_rope import (
    h3_qkv_qk_norm_rope,
)
from tensorrt_llm._utils import get_sm_version


@pytest.mark.cpu_only
def test_h3_qkv_qk_norm_rope_guards_reject_ineligible_module_or_cpu(monkeypatch):
    monkeypatch.setattr(h3_qkv_qk_norm_rope, "available", lambda: True)
    proj = SimpleNamespace(
        has_any_quant=True,
        tp_size=1,
        has_bias=False,
        all_reduce=None,
        in_features=K_DIM,
        out_features=N_QKV,
    )
    norm = SimpleNamespace(
        weight=torch.ones(HEAD_DIM, dtype=torch.bfloat16),
        variance_epsilon=EPS,
    )
    assert not h3_qkv_qk_norm_rope.supports_module(
        qkv_proj=proj,
        norm_q=norm,
        norm_k=norm,
        local_num_heads=NUM_HEADS,
        local_num_kv_heads=NUM_HEADS,
        head_dim=HEAD_DIM,
    )
    x = torch.empty((1, 16, K_DIM), dtype=torch.bfloat16)
    w = torch.empty((N_QKV, K_DIM), dtype=torch.bfloat16)
    cos = torch.empty((16, ROT), dtype=torch.float32)
    assert not h3_qkv_qk_norm_rope.can_use(
        enabled=True,
        weight=w,
        norm_q_weight=norm.weight,
        norm_k_weight=norm.weight,
        hidden_states=x,
        rotary_emb=(cos, cos),
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("module", "kernel_name", "group_args"),
    [
        (qkv_qk_rope_cute_module, "FusedQKVNormRope", ()),
        (push_module, "FusedQKVNormRopePush", (4,)),
    ],
    ids=["local", "push"],
)
def test_h3_qkv_compile_uses_process_target_and_selects_exact_reduction(
    monkeypatch, module, kernel_name, group_args
):
    device = torch.device("cuda:1")
    capabilities = {torch.device("cuda:0"): (10, 0)}
    monkeypatch.setattr(torch.cuda, "get_device_capability", capabilities.__getitem__)
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(module, "_cache", {})

    options_seen = []

    def compile_kernel(op, *args, options):
        options_seen.append((op.exact, options))
        return object()

    monkeypatch.setattr(module, "cute", SimpleNamespace(sym_int=lambda: 16, compile=compile_kernel))
    monkeypatch.setattr(module, kernel_name, SimpleNamespace, raising=False)
    monkeypatch.setattr(module, "make_fake_compact_tensor", lambda *a, **kw: None, raising=False)
    monkeypatch.setattr(module, "make_fake_stream", lambda **kw: None, raising=False)
    monkeypatch.setattr(module, "BF16", torch.bfloat16, raising=False)
    monkeypatch.setattr(module, "F32", torch.float32, raising=False)
    if module is push_module:
        monkeypatch.setattr(module, "make_fake_tensor", lambda *a, **kw: None, raising=False)
    else:
        monkeypatch.setattr(
            module,
            "utils",
            SimpleNamespace(
                HardwareInfo=lambda: SimpleNamespace(get_max_active_clusters=lambda _: 1)
            ),
            raising=False,
        )

    capabilities[device] = (10, 0)
    sm100 = module._get_compiled(device, *group_args)
    capabilities[device] = (10, 3)
    sm103 = module._get_compiled(device, *group_args)
    assert module._get_compiled(device, *group_args) is sm103
    # The simulated device index stays the same to exercise the architecture cache key.
    capabilities[device] = (10, 7)
    sm107 = module._get_compiled(device, *group_args)
    assert module._get_compiled(device, *group_args) is sm107
    assert sm107 is not sm103 and sm103 is not sm100
    assert options_seen == [
        (False, "--enable-tvm-ffi"),
        (True, "--enable-tvm-ffi"),
        (True, "--enable-tvm-ffi"),
    ]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("target", "available_devices"),
    [
        ("sm_100a", {100}),
        ("sm_100f", {100}),
        ("sm_103a", {103}),
        ("sm_107a", {107}),
        ("sm_90a", set()),
    ],
)
def test_h3_qkv_local_and_push_require_matching_process_target(
    monkeypatch, target, available_devices
) -> None:
    capabilities = {
        torch.device("cuda", 0): (10, 0),
        torch.device("cuda", 1): (10, 3),
        torch.device("cuda", 2): (10, 7),
    }
    monkeypatch.setattr(qkv_qk_rope_cute_module, "_CUTE_DSL_AVAILABLE", True)
    monkeypatch.setattr(cute_dsl_utils, "IS_CUTLASS_DSL_AVAILABLE", True)
    monkeypatch.setattr(cute_dsl_utils, "_cute_dsl_process_target", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", capabilities.__getitem__)
    target_reads = []

    def get_arch_enum():
        target_reads.append(target)
        return SimpleNamespace(name=target)

    monkeypatch.setattr(
        cute_dsl_utils,
        "BaseDSL",
        SimpleNamespace(_get_dsl=lambda: SimpleNamespace(get_arch_enum=get_arch_enum)),
        raising=False,
    )

    for available in (
        qkv_qk_rope_cute_module.qkv_qk_rope_cute_available,
        push_module.qkv_qk_rope_push_available,
    ):
        for device, (major, minor) in capabilities.items():
            assert available(device) == (major * 10 + minor in available_devices)
    assert target_reads == [target]


@pytest.mark.cpu_only
def test_h3_qkv_qk_rope_cute_compile_failure_propagates_and_recovers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cuda_dev = torch.device("cuda:0")
    seq_len = 4
    x = SimpleNamespace(
        ndim=2, shape=(seq_len, K_DIM), dtype=torch.bfloat16, device=cuda_dev, is_cuda=True
    )
    w = SimpleNamespace(
        ndim=2, shape=(N_QKV, K_DIM), dtype=torch.bfloat16, device=cuda_dev, is_cuda=True
    )
    wq = SimpleNamespace(
        ndim=1, shape=(HEAD_DIM,), dtype=torch.bfloat16, device=cuda_dev, is_cuda=True
    )
    wk = SimpleNamespace(
        ndim=1, shape=(HEAD_DIM,), dtype=torch.bfloat16, device=cuda_dev, is_cuda=True
    )
    cos = SimpleNamespace(
        ndim=2, shape=(seq_len, ROT), dtype=torch.float32, device=cuda_dev, is_cuda=True
    )
    sin = SimpleNamespace(
        ndim=2, shape=(seq_len, ROT), dtype=torch.float32, device=cuda_dev, is_cuda=True
    )

    monkeypatch.setattr(qkv_qk_rope_cute_module, "_CUTE_DSL_AVAILABLE", True)
    monkeypatch.setattr(qkv_qk_rope_cute_module, "cute_dsl_target_matches", lambda _: True)
    monkeypatch.setattr(qkv_qk_rope_cute_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        qkv_qk_rope_cute_module.torch.cuda, "get_device_capability", lambda _dev=None: (10, 0)
    )
    monkeypatch.setattr(
        qkv_qk_rope_cute_module,
        "_fallback_qkv_qk_epilogue",
        lambda *_a, **_kw: pytest.fail("compile failure must not silently fall back"),
    )
    monkeypatch.setattr(qkv_qk_rope_cute_module, "_ensure_aligned_contiguous", lambda t: t)
    monkeypatch.setattr(
        qkv_qk_rope_cute_module.torch,
        "empty",
        lambda shape, *, dtype, device: torch.zeros(shape, dtype=dtype),
    )

    def _boom(_device: torch.device) -> Callable[..., None]:
        raise RuntimeError("transient qkv compile error")

    monkeypatch.setattr(qkv_qk_rope_cute_module, "_get_compiled", _boom)
    with pytest.raises(RuntimeError, match="transient qkv compile error"):
        qkv_qk_rope_cute_module.qkv_qk_rope_cute._init_fn(x, w, wq, wk, cos, sin)
    assert qkv_qk_rope_cute_module.qkv_qk_rope_cute_available(cuda_dev) is True

    compile_calls = 0
    run_calls: list[int] = []

    def _fake_kernel(
        _x: object,
        _w: object,
        _wq: object,
        _wk: object,
        _cos: object,
        _sin: object,
        q_out: torch.Tensor,
        k_out: torch.Tensor,
        v_out: torch.Tensor,
    ) -> None:
        q_out.fill_(1.0)
        k_out.fill_(2.0)
        v_out.fill_(3.0)
        run_calls.append(q_out.shape[0])

    def _fake_get_compiled(_dev: torch.device) -> Callable[..., None]:
        nonlocal compile_calls
        compile_calls += 1
        return _fake_kernel

    monkeypatch.setattr(qkv_qk_rope_cute_module, "_get_compiled", _fake_get_compiled)
    q_out, k_out, v_out = qkv_qk_rope_cute_module.qkv_qk_rope_cute._init_fn(x, w, wq, wk, cos, sin)
    assert compile_calls == 1
    assert run_calls == [seq_len]
    assert q_out.shape == (seq_len, qkv_qk_rope_cute_module.HD)
    assert float(q_out[0, 0]) == 1.0 and float(k_out[0, 0]) == 2.0 and float(v_out[0, 0]) == 3.0


@pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() not in (100, 103),
    reason="MiniMax-H3 CuTe-DSL QKV epilogue requires SM100 or SM103",
)
@pytest.mark.parametrize("cell", h3_qkv_qk_norm_rope.CELLS, ids=lambda cell: cell.why)
def test_h3_qkv_qk_norm_rope_matches_reference(cell, monkeypatch):
    tokens = cell.spec["tokens"]
    gen = torch.Generator(device="cuda").manual_seed(7)
    x = torch.randn((tokens, K_DIM), dtype=torch.bfloat16, device="cuda", generator=gen)
    w = (
        torch.randn((N_QKV, K_DIM), dtype=torch.bfloat16, device="cuda", generator=gen)
        * K_DIM**-0.5
    )
    wq = (
        1.0 + 0.25 * torch.randn((HEAD_DIM,), dtype=torch.float32, device="cuda", generator=gen)
    ).to(torch.bfloat16)
    wk = (
        1.0 + 0.25 * torch.randn((HEAD_DIM,), dtype=torch.float32, device="cuda", generator=gen)
    ).to(torch.bfloat16)
    angles = torch.randn((tokens, ROT), dtype=torch.float32, device="cuda", generator=gen)
    cos, sin = torch.cos(angles), torch.sin(angles)

    cute_calls = 0
    orig_cute_run = qkv_qk_rope_cute_module.run

    def _spy_cute_run(*args, **kwargs):
        nonlocal cute_calls
        result = orig_cute_run(*args, **kwargs)
        cute_calls += 1
        return result

    monkeypatch.setattr(qkv_qk_rope_cute_module, "run", _spy_cute_run)
    assert h3_qkv_qk_norm_rope.available(x.device)
    h3_qkv_qk_norm_rope.is_valid(x, w, wq, wk, cos, sin)
    q, k, v = h3_qkv_qk_norm_rope(x, w, wq, wk, cos, sin)
    assert cute_calls == 1
    q_ref, k_ref, v_ref = h3_qkv_qk_norm_rope.reference(x, w, wq, wk, cos, sin)
    torch.testing.assert_close(q, q_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(k, k_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(v, v_ref, rtol=2e-2, atol=2e-2)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("capability", "supported"),
    (((10, 0), True), ((10, 3), True), ((10, 7), True), ((9, 0), False), ((12, 0), False)),
)
def test_qkv_qk_rope_cute_admits_sm100_sm103_and_sm107(monkeypatch, capability, supported):
    monkeypatch.setattr(qkv_qk_rope_cute_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        qkv_qk_rope_cute_module.torch.cuda, "get_device_capability", lambda device=None: capability
    )
    assert qkv_qk_rope_cute_module._is_supported_device(torch.device("cuda", 0)) is supported


# SM103 and SM107 compile the QKV kernels with the reduction tree of the unfused path.
EXACT_SMS = (103, 107)


def _same_bits(got: torch.Tensor, expected: torch.Tensor) -> bool:
    return torch.equal(got.contiguous().view(torch.int16), expected.contiguous().view(torch.int16))


@pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() not in EXACT_SMS,
    reason="the exact reduction tree is compiled for SM103 and SM107",
)
@pytest.mark.parametrize("tokens", (257, 9478))
def test_h3_qkv_qk_norm_rope_exact_kernel_is_byte_identical_to_unfused_path(tokens, monkeypatch):
    gen = torch.Generator(device="cuda").manual_seed(11)
    x = torch.randn((tokens, K_DIM), dtype=torch.bfloat16, device="cuda", generator=gen)
    w = (
        torch.randn((N_QKV, K_DIM), dtype=torch.bfloat16, device="cuda", generator=gen)
        * K_DIM**-0.5
    )
    wq = (
        1.0 + 0.25 * torch.randn((HEAD_DIM,), dtype=torch.float32, device="cuda", generator=gen)
    ).to(torch.bfloat16)
    wk = (
        1.0 + 0.25 * torch.randn((HEAD_DIM,), dtype=torch.float32, device="cuda", generator=gen)
    ).to(torch.bfloat16)
    angles = torch.randn((tokens, ROT), dtype=torch.float32, device="cuda", generator=gen)
    cos, sin = torch.cos(angles), torch.sin(angles)

    cute_calls = 0
    orig_cute_run = qkv_qk_rope_cute_module.run

    def _spy_cute_run(*args, **kwargs):
        nonlocal cute_calls
        result = orig_cute_run(*args, **kwargs)
        cute_calls += 1
        return result

    monkeypatch.setattr(qkv_qk_rope_cute_module, "run", _spy_cute_run)
    assert h3_qkv_qk_norm_rope.available(x.device)
    q, k, v = h3_qkv_qk_norm_rope(x, w, wq, wk, cos, sin)
    assert cute_calls == 1
    q_ref, k_ref, v_ref = qkv_qk_rope_cute_module._fallback_qkv_qk_epilogue(x, w, wq, wk, cos, sin)
    for out, ref in ((q, q_ref), (k, k_ref), (v, v_ref)):
        assert _same_bits(out, ref)


@pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() not in (100, *EXACT_SMS),
    reason="the MiniMax-H3 PUSH kernel requires SM100, SM103 or SM107",
)
def test_h3_qkv_push_stores_the_local_kernel_bits_into_each_owner():
    """The real PUSH kernel, two ranks and ordinary destination tensors: each owner's head slice
    holds the bits of the local fused kernel (and, on SM103 and SM107, of the unfused path),
    and nothing is stored past this rank's rows."""
    tokens, group = 257, 2  # 257 rows: a partial last 128-row block
    gen = torch.Generator(device="cuda").manual_seed(13)
    x = torch.randn((tokens, K_DIM), dtype=torch.bfloat16, device="cuda", generator=gen)
    w = (
        torch.randn((N_QKV, K_DIM), dtype=torch.bfloat16, device="cuda", generator=gen)
        * K_DIM**-0.5
    )
    wq = (
        1.0 + 0.25 * torch.randn((HEAD_DIM,), dtype=torch.float32, device="cuda", generator=gen)
    ).to(torch.bfloat16)
    wk = (
        1.0 + 0.25 * torch.randn((HEAD_DIM,), dtype=torch.float32, device="cuda", generator=gen)
    ).to(torch.bfloat16)
    angles = torch.randn((tokens, ROT), dtype=torch.float32, device="cuda", generator=gen)
    cos, sin = torch.cos(angles), torch.sin(angles)

    width = NUM_HEADS // group * HEAD_DIM
    group_rows = tokens + 64  # rows of the other rank follow this rank's rows
    planes = [
        torch.full((3, group_rows, width), float("nan"), dtype=torch.bfloat16, device="cuda")
        for _ in range(group)
    ]
    destinations = [plane[:, :tokens].permute(1, 2, 0) for plane in planes]
    assert push_module._push_input_error(x, w, wq, wk, cos, sin) == ""
    assert push_module._destination_error(destinations, tokens, group) == ""
    push_module.run_push(x, w, wq, wk, cos, sin, destinations)

    assert h3_qkv_qk_norm_rope.available(x.device)
    compiled_gate = torch.compile(
        lambda tensor: tensor + int(h3_qkv_qk_norm_rope.available(tensor.device)),
        backend="eager",
        fullgraph=True,
    )
    assert torch.equal(compiled_gate(x), x + 1)
    references = [h3_qkv_qk_norm_rope(x, w, wq, wk, cos, sin)]
    if get_sm_version() in EXACT_SMS:
        references.append(qkv_qk_rope_cute_module._fallback_qkv_qk_epilogue(x, w, wq, wk, cos, sin))
    for reference in references:
        for kind, out in enumerate(reference):
            for rank, plane in enumerate(planes):
                assert _same_bits(plane[kind, :tokens], out[:, rank * width : (rank + 1) * width])
    for plane in planes:
        assert plane[:, tokens:].isnan().all()
