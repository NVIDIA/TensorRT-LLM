# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch import cute_dsl_utils
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters.fa4 import (
    H3FA4Attention,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters.runtime import (
    H3AttentionRuntime,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels import (
    dit_attn_cute as kernel_mod,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.dit_attn_cute import (
    H3DitAttnCuteCache,
    h3_dit_attn_cute,
)
from tensorrt_llm._utils import get_sm_version


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("capability", "supported"),
    [
        ((10, 0), True),
        ((10, 3), True),
        ((10, 7), False),
        ((12, 0), False),
        ((9, 0), False),
    ],
)
def test_dit_attn_cute_admits_blackwell_sm100_and_sm103_only(monkeypatch, capability, supported):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    assert kernel_mod._is_supported_device(torch.device("cuda", 0)) is supported


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("target", "available_devices"),
    [
        ("sm_100a", {100}),
        ("sm_100f", {100}),
        ("sm_103a", {103}),
        ("sm_107a", set()),
        ("sm_120a", set()),
        ("sm_90a", set()),
    ],
)
def test_dit_attn_cute_requires_matching_process_target(monkeypatch, target, available_devices):
    capabilities = {
        torch.device("cuda", 0): (10, 0),
        torch.device("cuda", 1): (10, 3),
        torch.device("cuda", 2): (10, 7),
        torch.device("cuda", 3): (12, 0),
    }
    monkeypatch.setattr(kernel_mod, "_CUTE_DSL_AVAILABLE", True)
    monkeypatch.setattr(cute_dsl_utils, "IS_CUTLASS_DSL_AVAILABLE", True)
    monkeypatch.setattr(cute_dsl_utils, "_cute_dsl_process_target", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", capabilities.__getitem__)
    monkeypatch.setattr(
        cute_dsl_utils,
        "BaseDSL",
        SimpleNamespace(
            _get_dsl=lambda: SimpleNamespace(get_arch_enum=lambda: SimpleNamespace(name=target))
        ),
        raising=False,
    )
    for device, (major, minor) in capabilities.items():
        assert kernel_mod.dit_attn_cute_available(device) is (
            major * 10 + minor in available_devices
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("num_sms", "expected_clusters"),
    [(148, 74), (152, 76), (160, 80), (1, 1)],
)
def test_device_pass2_clusters_reads_sm_count_dynamically(monkeypatch, num_sms, expected_clusters):
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device=None: SimpleNamespace(multi_processor_count=num_sms),
    )
    assert kernel_mod._device_pass2_clusters(torch.device("cuda", 0)) == expected_clusters


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("num_sms", "seq_len", "heads", "expected_main"),
    [
        # 148-SM B200: 74 clusters x 512 rows = 37,888 boundary.
        (148, 37912, 7, 37888),
        (148, 37912, 14, 37888),
        (148, 37912, 28, 37888),
        # U=1 (56 heads): 2 * 56 > 74 clusters, so one call avoids an 896-block split-key tail.
        (148, 37912, 56, 0),
        # Exact boundary or below boundary needs no tail split.
        (148, 37888, 7, 0),
        (148, 37872, 7, 0),
        # 152-SM GB200: 76 clusters x 512 rows = 38,912 boundary.
        (152, 37912, 7, 0),
        (152, 37912, 28, 0),
        (152, 38920, 7, 38912),
        (152, 38920, 56, 0),
    ],
)
def test_tail_split_rows_derives_boundaries_from_sm_count(
    monkeypatch, num_sms, seq_len, heads, expected_main
):
    class _StubCudaTensor:
        is_cuda = True
        device = torch.device("cuda", 0)

        def __init__(self, shape):
            self.shape = shape

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device=None: SimpleNamespace(multi_processor_count=num_sms),
    )
    t = _StubCudaTensor((1, seq_len, heads, kernel_mod.D))
    assert h3_dit_attn_cute.tail_split_rows(t, t, t) == expected_main


@pytest.mark.cpu_only
def test_cache_resolves_prefix_masks_and_releases_on_cleanup():
    runtime = H3AttentionRuntime()
    cache = runtime.get_resource(H3DitAttnCuteCache)
    cache.workspaces[(0, 4, 2, 1)] = (torch.zeros(10), torch.zeros(4), torch.zeros(2))
    cache.tail_lengths[(0, 128)] = torch.tensor([128], dtype=torch.int32)

    prefix = torch.tensor([[True, True, True, False, False]], dtype=torch.bool)
    non_prefix = torch.tensor([[True, False, True, True, False]], dtype=torch.bool)
    empty = torch.zeros((1, 5), dtype=torch.bool)
    assert cache.resolve_prefix_keys(prefix, 5) == 3
    assert cache.resolve_prefix_keys(prefix, 5) == 3
    assert cache.resolve_prefix_keys(non_prefix, 5) is None
    assert cache.resolve_prefix_keys(empty, 5) is None

    runtime.cleanup()
    assert not cache.workspaces
    assert not cache.tail_lengths
    assert not cache._prefix_masks


@pytest.mark.cpu_only
def test_compile_failure_propagates_without_latching(monkeypatch):
    device = torch.device("cuda", 0)
    monkeypatch.setattr(kernel_mod, "_CUTE_DSL_AVAILABLE", True)
    monkeypatch.setattr(kernel_mod, "cute_dsl_target_matches", lambda _: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (10, 0))
    monkeypatch.setattr(kernel_mod, "_compiled", {})
    monkeypatch.setattr(kernel_mod, "allocate_workspace", lambda *a: (None, None, None))

    q = torch.zeros((1, 16, 2, kernel_mod.D), dtype=torch.bfloat16)
    out = torch.empty_like(q)

    def _boom(*_args):
        raise RuntimeError("transient compile error")

    monkeypatch.setattr(kernel_mod, "_get_compiled", _boom)
    with pytest.raises(RuntimeError, match="transient compile error"):
        kernel_mod.run(q, q, q, out)
    assert kernel_mod.dit_attn_cute_available(device) is True

    calls = []
    monkeypatch.setattr(
        kernel_mod,
        "_get_compiled",
        lambda *_a: lambda q_v, k_v, v_v, o_v, *_ws: (o_v.fill_(1.5), calls.append(q_v.shape)),
    )
    monkeypatch.setattr(torch.cuda, "device", lambda _d: _NullContext())
    kernel_mod.run(q, q, q, out)
    assert calls == [(1, 16, 2, kernel_mod.D)]
    assert float(out[0, 0, 0, 0]) == 1.5


class _NullContext:
    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


@pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() not in (100, 103),
    reason="MiniMax-H3 CuTe-DSL 2-CTA attention requires Blackwell SM100 or SM103",
)
@pytest.mark.parametrize("cell", h3_dit_attn_cute.CELLS, ids=lambda cell: cell.why)
def test_h3_dit_attn_cute_matches_reference(cell):
    q_len = cell.spec["q_len"]
    kv_len = cell.spec["kv_len"]
    heads = cell.spec["heads"]
    stride_heads = cell.spec["head_stride_heads"]
    extreme = cell.spec["extreme"]

    gen = torch.Generator(device="cuda").manual_seed(17)
    scale_factor = 40.0 if extreme else 1.0
    q_buf = (
        torch.randn(
            (1, q_len, stride_heads, kernel_mod.D),
            dtype=torch.bfloat16,
            device="cuda",
            generator=gen,
        )
        * scale_factor
    )
    k_buf = (
        torch.randn(
            (1, kv_len, stride_heads, kernel_mod.D),
            dtype=torch.bfloat16,
            device="cuda",
            generator=gen,
        )
        * scale_factor
    )
    v_buf = torch.randn(
        (1, kv_len, stride_heads, kernel_mod.D), dtype=torch.bfloat16, device="cuda", generator=gen
    )
    q = q_buf[:, :, :heads]
    k = k_buf[:, :, :heads]
    v = v_buf[:, :, :heads]

    assert h3_dit_attn_cute.available(q.device)
    h3_dit_attn_cute.is_valid(q, k, v)
    cache = H3DitAttnCuteCache()
    out, flags = h3_dit_attn_cute(q, k, v, workspace_cache=cache, return_flags=True)
    ref = h3_dit_attn_cute.reference(q, k, v)
    assert out.shape == q.shape and out.dtype == q.dtype
    assert torch.isfinite(out).all()
    if extreme:
        assert int(flags[-1].item()) > 0
    torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=2e-2)
    cache.cleanup()


@pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() not in (100, 103),
    reason="MiniMax-H3 CuTe-DSL 2-CTA attention requires Blackwell SM100 or SM103",
)
def test_h3_fa4_adapter_cute_forward_and_last_head_apart_match_bit_for_bit():
    """H3FA4Attention forward and forward_last_head_apart match bit for bit on SM100/SM103."""
    runtime = H3AttentionRuntime()
    heads = 7
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    seq_len = (sms // 2) * kernel_mod.CLUSTER_M + 8
    gen = torch.Generator(device="cuda").manual_seed(23)
    q = torch.randn(
        (1, seq_len, heads, kernel_mod.D), dtype=torch.bfloat16, device="cuda", generator=gen
    )
    k = torch.randn(
        (1, seq_len, heads, kernel_mod.D), dtype=torch.bfloat16, device="cuda", generator=gen
    )
    v = torch.randn(
        (1, seq_len, heads, kernel_mod.D), dtype=torch.bfloat16, device="cuda", generator=gen
    )
    mask = torch.ones((1, seq_len), dtype=torch.bool, device="cuda")
    mask[:, seq_len - 3 :] = False

    adapter = H3FA4Attention(num_heads=heads, head_dim=kernel_mod.D, runtime=runtime)
    assert adapter.last_head_apart_decline(q, k) is None

    seen_first: list[torch.Tensor] = []
    with torch.inference_mode():
        full = adapter.forward(q, k, v, key_padding_mask=mask)
        last, tail = adapter.forward_last_head_apart(
            q, k, v, between=seen_first.append, key_padding_mask=mask
        )

    assert len(seen_first) == 1
    assert tail is not None
    main_rows = seen_first[0].shape[1]
    assert main_rows == (sms // 2) * kernel_mod.CLUSTER_M
    assert torch.equal(
        seen_first[0].view(torch.int16), full[:, :main_rows, :-1].contiguous().view(torch.int16)
    )
    assert torch.equal(
        last[:, :main_rows].view(torch.int16),
        full[:, :main_rows, -1:].contiguous().view(torch.int16),
    )
    assert torch.equal(tail.view(torch.int16), full[:, main_rows:].contiguous().view(torch.int16))
    assert runtime.find_resource(H3DitAttnCuteCache) is not None
    runtime.cleanup()
    cache = runtime.find_resource(H3DitAttnCuteCache)
    assert cache is not None and not cache.workspaces
