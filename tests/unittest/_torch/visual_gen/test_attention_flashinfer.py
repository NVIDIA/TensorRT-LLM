# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Numerical and routing coverage for the VisualGen FlashInfer backend."""

import importlib
import math
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.attention.backends.interface import PredefinedAttentionMask
from tensorrt_llm._torch.visual_gen.attention.backends.flashinfer import FlashInferAttention
from tensorrt_llm._torch.visual_gen.attention.backends.utils import get_visual_gen_attention_backend
from tensorrt_llm.visual_gen.args import QuantAttentionConfig


@pytest.fixture
def require_flashinfer_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.fail("FlashInfer attention CI tests require CUDA.", pytrace=False)
    try:
        importlib.import_module("flashinfer")
    except (ImportError, OSError) as error:
        pytest.fail(f"FlashInfer is unavailable: {error}", pytrace=False)


def _reference_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool = False,
    key_padding_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    query = q.transpose(1, 2)
    key = k.transpose(1, 2)
    value = v.transpose(1, 2)
    if query.shape[1] != key.shape[1]:
        repeats = query.shape[1] // key.shape[1]
        key = key.repeat_interleave(repeats, dim=1)
        value = value.repeat_interleave(repeats, dim=1)
    attention_mask = key_padding_mask[:, None, None, :] if key_padding_mask is not None else None
    output = F.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=attention_mask,
        is_causal=is_causal,
    )
    return output.transpose(1, 2)


def _reference_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    is_causal: bool = False,
    key_padding_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if q.shape[2] != k.shape[2]:
        k = k.repeat_interleave(q.shape[2] // k.shape[2], dim=2)
    scores = torch.einsum("bqhd,bkhd->bhqk", q.float(), k.float()) / math.sqrt(q.shape[-1])
    if is_causal:
        causal_mask = torch.ones((q.shape[1], k.shape[1]), device=q.device, dtype=torch.bool).tril()
        scores.masked_fill_(~causal_mask, -torch.inf)
    if key_padding_mask is not None:
        scores.masked_fill_(~key_padding_mask[:, None, None, :], -torch.inf)
    return torch.logsumexp(scores, dim=-1)


def _require_sm12x_nvfp4() -> None:
    capability = torch.cuda.get_device_capability()
    if capability[0] != 12:
        pytest.skip("This FlashInfer NVFP4 recipe requires SM120 or SM121.")
    flashinfer = importlib.import_module("flashinfer")
    required_apis = ("nvfp4_attention_sm120_quantize_qkv", "nvfp4_attention_sm120_fwd")
    missing_apis = [name for name in required_apis if not hasattr(flashinfer, name)]
    if missing_apis:
        pytest.fail(
            "The installed FlashInfer is missing required SM12x NVFP4 APIs: "
            + ", ".join(missing_apis),
            pytrace=False,
        )


@pytest.mark.cpu_only
def test_flashinfer_backend_is_registered() -> None:
    assert get_visual_gen_attention_backend("FLASHINFER") is FlashInferAttention


@pytest.mark.parametrize(
    (
        "dtype",
        "batch_size",
        "query_length",
        "key_value_length",
        "num_kv_heads",
        "attention_mask",
        "use_padding",
    ),
    (
        pytest.param(
            torch.bfloat16, 1, 47, 47, 4, PredefinedAttentionMask.FULL, False, id="bf16_self"
        ),
        pytest.param(
            torch.bfloat16,
            2,
            47,
            47,
            4,
            PredefinedAttentionMask.FULL,
            True,
            id="bf16_self_padding",
        ),
        pytest.param(
            torch.bfloat16,
            2,
            47,
            53,
            4,
            PredefinedAttentionMask.FULL,
            True,
            id="bf16_cross_padding",
        ),
        pytest.param(
            torch.bfloat16,
            2,
            47,
            47,
            2,
            PredefinedAttentionMask.CAUSAL,
            False,
            id="bf16_causal_gqa",
        ),
        pytest.param(
            torch.float16, 2, 47, 47, 4, PredefinedAttentionMask.FULL, False, id="fp16_self"
        ),
    ),
)
@pytest.mark.usefixtures("require_flashinfer_cuda")
def test_flashinfer_attention_matches_sdpa(
    dtype: torch.dtype,
    batch_size: int,
    query_length: int,
    key_value_length: int,
    num_kv_heads: int,
    attention_mask: PredefinedAttentionMask,
    use_padding: bool,
) -> None:
    torch.manual_seed(0)
    q = torch.randn((batch_size, query_length, 4, 64), device="cuda", dtype=dtype) * 0.2
    k = (
        torch.randn(
            (batch_size, key_value_length, num_kv_heads, 64),
            device="cuda",
            dtype=dtype,
        )
        * 0.2
    )
    v = torch.randn_like(k)
    key_padding_mask = None
    if use_padding:
        key_padding_mask = torch.ones(
            (batch_size, key_value_length), device="cuda", dtype=torch.bool
        )
        key_padding_mask[0, -4:] = False
        if batch_size > 1:
            key_padding_mask[1, -2:] = False
    attention = FlashInferAttention(num_heads=4, num_kv_heads=num_kv_heads, head_dim=64)

    output, lse = attention.forward_with_lse(
        q,
        k,
        v,
        attention_mask=attention_mask,
        key_padding_mask=key_padding_mask,
    )
    reference = _reference_attention(
        q,
        k,
        v,
        is_causal=attention_mask == PredefinedAttentionMask.CAUSAL,
        key_padding_mask=key_padding_mask,
    )

    torch.testing.assert_close(output, reference, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(
        lse,
        _reference_lse(
            q,
            k,
            is_causal=attention_mask == PredefinedAttentionMask.CAUSAL,
            key_padding_mask=key_padding_mask,
        ),
        rtol=0,
        atol=6e-2,
    )


@pytest.mark.cpu_only
def test_flashinfer_mask_identity_uses_weakref_and_bounds_immutable_plans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gc
    import weakref

    import tensorrt_llm._torch.visual_gen.attention.backends.flashinfer as fi_mod
    from tensorrt_llm._torch.visual_gen.config import clear_attention_metadata_state

    cpu_dev = torch.device("cpu")
    state: dict = {
        "_ltx23_static_global_scale": 1.0,
        "flashinfer_immutable_workspaces": {cpu_dev: torch.zeros(1, dtype=torch.uint8)},
    }
    attn = FlashInferAttention(num_heads=2, head_dim=64, attention_metadata_state=state)

    mask = torch.tensor([[True, False, True, True]], dtype=torch.bool)
    mask_ref = weakref.ref(mask)
    digest = attn._prefill_mask_digest(mask, capturing=False)
    assert isinstance(digest, str)
    # While mask is alive, capture-mode lookup succeeds.
    assert attn._prefill_mask_digest(mask, capturing=True) == digest
    # Dropping the caller's reference lets the mask be garbage-collected and auto-evicted.
    del mask
    gc.collect()
    assert mask_ref() is None
    assert len(state["flashinfer_mask_identities"]) == 0

    # Verify bounded LRU eviction on unpinned entries while keeping pinned plans resident.
    monkeypatch.setattr(fi_mod, "_MAX_IMMUTABLE_PREFILL_PLANS", 2)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda _dev=None: Mock(synchronize=Mock(), cuda_stream=0)
    )
    capturing_flag = [False]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing_flag[0])

    class _FakeWrapper:
        def __init__(self, workspace: torch.Tensor, layout: str) -> None:
            self.workspace = workspace

        def plan(self, *args: object, **kwargs: object) -> None:
            pass

        def run(
            self,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            return_lse: bool = True,
            lse_base: str = "log2",
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return q, torch.zeros((q.shape[0], q.shape[1]), dtype=torch.float32)

    attn._batch_prefill_cls = _FakeWrapper

    # Warm & capture plan A (seq=4), then run eager plans 8, 12, hit 8, then 16 -> 12 evicted.
    q_a = torch.zeros((1, 4, 2, 64), dtype=torch.bfloat16)
    attn._run_capture_safe_batch_prefill(q_a, q_a, q_a, is_causal=False, key_padding_mask=None)
    capturing_flag[0] = True
    attn._run_capture_safe_batch_prefill(q_a, q_a, q_a, is_causal=False, key_padding_mask=None)
    capturing_flag[0] = False

    for seq in (8, 12, 8, 16):
        q = torch.zeros((1, seq, 2, 64), dtype=torch.bfloat16)
        attn._run_capture_safe_batch_prefill(q, q, q, is_causal=False, key_padding_mask=None)

    plans = state["flashinfer_immutable_prefill_plans"]
    # 1 pinned (seq=4) + 2 unpinned (seq=8 refreshed via LRU hit, seq=16 newest).
    assert len(plans) == 3
    assert {key[2] for key in plans} == {4, 8, 16}

    # Regression for LTX-2.3 multi-module working set: pinning 62 plans must not starve
    # a 5-key working set warmed across layers before its capture pass.
    monkeypatch.setattr(fi_mod, "_MAX_IMMUTABLE_PREFILL_PLANS", 64)
    clear_attention_metadata_state(state)
    state["flashinfer_immutable_workspaces"][cpu_dev] = torch.zeros(1, dtype=torch.uint8)
    for seq in range(1, 63):
        q = torch.zeros((1, seq, 2, 64), dtype=torch.bfloat16)
        attn._run_capture_safe_batch_prefill(q, q, q, is_causal=False, key_padding_mask=None)
        capturing_flag[0] = True
        attn._run_capture_safe_batch_prefill(q, q, q, is_causal=False, key_padding_mask=None)
        capturing_flag[0] = False
    working_set = [100 + i for i in range(5)]
    for _ in range(2):
        for seq in working_set:
            q = torch.zeros((1, seq, 2, 64), dtype=torch.bfloat16)
            attn._run_capture_safe_batch_prefill(q, q, q, is_causal=False, key_padding_mask=None)
    capturing_flag[0] = True
    for seq in working_set:
        q = torch.zeros((1, seq, 2, 64), dtype=torch.bfloat16)
        attn._run_capture_safe_batch_prefill(q, q, q, is_causal=False, key_padding_mask=None)
    capturing_flag[0] = False
    assert len(plans) == 67

    clear_attention_metadata_state(state)
    assert len(plans) == 0
    assert len(state["flashinfer_captured_immutable_plan_keys"]) == 0


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("capability", "expected_runner"),
    (
        pytest.param((10, 0), "batch", id="sm100"),
        pytest.param((10, 3), "batch", id="sm103"),
        pytest.param((12, 0), "single", id="sm120"),
    ),
)
def test_flashinfer_unquantized_batch_size_one_dispatches_by_architecture(
    capability: tuple[int, int],
    expected_runner: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    q = torch.empty((1, 4, 2, 64), dtype=torch.bfloat16)
    attention = FlashInferAttention(num_heads=2, head_dim=64)
    single_prefill = Mock(return_value=(q, torch.empty(0)))
    batch_prefill = Mock(return_value=(q, torch.empty(0)))

    def get_device_capability(_device: object = None) -> tuple[int, int]:
        return capability

    monkeypatch.setattr(attention, "_validate_inputs", Mock())
    monkeypatch.setattr(attention, "_run_single_prefill", single_prefill)
    monkeypatch.setattr(attention, "_run_batch_prefill", batch_prefill)
    monkeypatch.setattr(torch.cuda, "get_device_capability", get_device_capability)

    attention.forward_with_lse(q, q, q)

    expected = single_prefill if expected_runner == "single" else batch_prefill
    unexpected = batch_prefill if expected_runner == "single" else single_prefill
    expected.assert_called_once()
    unexpected.assert_not_called()


class _StubPrefillWrapper:
    """Stands in for ``BatchPrefillWithRaggedKVCacheWrapper``.

    Keeps the workspace it is built on and counts its plans.
    """

    def __init__(self, workspace: torch.Tensor, layout: str) -> None:
        self.workspace = workspace
        self.plans = 0

    def plan(self, *args: object, **kwargs: object) -> None:
        self.plans += 1

    def run(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        return_lse: bool,
        lse_base: str = "log2",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert return_lse and lse_base == "ln"
        return q.clone(), torch.zeros(q.shape[:2], dtype=torch.float32)


class _FailingPlanWrapper(_StubPrefillWrapper):
    """A wrapper whose ``plan`` raises."""

    def plan(self, *args: object, **kwargs: object) -> None:
        raise RuntimeError("plan failed")


def _stub_plan_cache_attention(
    monkeypatch: pytest.MonkeyPatch, *, capturing: bool = False
) -> FlashInferAttention:
    """A CPU ``FlashInferAttention`` whose batched prefill runs on ``_StubPrefillWrapper``."""
    flashinfer_module = importlib.import_module(FlashInferAttention.__module__)
    stream = Mock(cuda_stream=0)
    monkeypatch.setattr(flashinfer_module, "_WORKSPACE_BYTES", 16)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: stream)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    attention = FlashInferAttention(num_heads=2, head_dim=4)
    attention._batch_prefill_cls = _StubPrefillWrapper
    return attention


def _run_stub_batch_prefill(
    attention: FlashInferAttention, query_length: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the query and the output and LSE of a stubbed batched prefill."""
    q = torch.arange(1, 2 * query_length * 2 * 4 + 1, dtype=torch.float32)
    q = q.to(torch.bfloat16).view(2, query_length, 2, 4)
    output, lse = attention._run_batch_prefill(q, q, q, is_causal=False, key_padding_mask=None)
    return q, output, lse


def _cached_wrappers(attention: FlashInferAttention) -> dict[int, _StubPrefillWrapper]:
    cache = attention._metadata_state["flashinfer_prefill_plan_cache"]
    # Key layout: (device, stream, batch, query length, ...).
    return {key[3]: entry["wrapper"] for key, entry in cache.items()}


@pytest.mark.cpu_only
def test_flashinfer_prefill_plan_cache_keeps_the_most_recent_shapes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flashinfer_module = importlib.import_module(FlashInferAttention.__module__)
    cap = flashinfer_module._MAX_PREFILL_PLAN_ENTRIES
    assert cap == 64
    attention = _stub_plan_cache_attention(monkeypatch)

    def run(query_length: int) -> None:
        _run_stub_batch_prefill(attention, query_length)

    def wrappers() -> dict[int, _StubPrefillWrapper]:
        return _cached_wrappers(attention)

    for query_length in range(1, cap + 1):
        run(query_length)
    kept = wrappers()[1]
    # Reusing the oldest shape makes it the most recent one.
    run(1)
    run(cap + 1)
    run(cap + 2)
    cached = wrappers()
    assert len(cached) == cap
    assert cached[1] is kept and kept.plans == 1
    # The least recently used shapes went first.
    assert 2 not in cached and 3 not in cached
    assert sorted(cached) == [1, *range(4, cap + 3)]
    # A dropped shape is planned again on a new wrapper.
    run(2)
    assert wrappers()[2].plans == 1 and len(wrappers()) == cap


@pytest.mark.cpu_only
def test_flashinfer_prefill_plan_cache_keeps_its_entries_when_a_plan_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cap = importlib.import_module(FlashInferAttention.__module__)._MAX_PREFILL_PLAN_ENTRIES
    attention = _stub_plan_cache_attention(monkeypatch)
    for query_length in range(1, cap + 1):
        _run_stub_batch_prefill(attention, query_length)
    before = list(_cached_wrappers(attention).items())
    assert len(before) == cap

    attention._batch_prefill_cls = _FailingPlanWrapper
    with pytest.raises(RuntimeError, match="plan failed"):
        _run_stub_batch_prefill(attention, cap + 1)
    # Every cached plan survives in its LRU order; the failed shape is not cached.
    assert list(_cached_wrappers(attention).items()) == before


@pytest.mark.cpu_only
def test_flashinfer_prefill_plan_cache_replans_after_a_failed_replan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attention = _stub_plan_cache_attention(monkeypatch)
    q = torch.zeros((2, 3, 2, 4), dtype=torch.bfloat16)
    mask_a = torch.ones((2, 3), dtype=torch.bool)
    mask_b = mask_a.clone()
    mask_b[0, -1] = False

    def run(key_padding_mask: torch.Tensor) -> None:
        attention._run_batch_prefill(q, q, q, is_causal=False, key_padding_mask=key_padding_mask)

    run(mask_a)
    (wrapper,) = _cached_wrappers(attention).values()
    assert wrapper.plans == 1
    with monkeypatch.context() as patch:
        patch.setattr(wrapper, "plan", Mock(side_effect=RuntimeError("plan failed")))
        with pytest.raises(RuntimeError, match="plan failed"):
            run(mask_b)
    # The failed re-plan leaves the cached wrapper unplanned, so mask A is planned again.
    run(mask_a)
    assert _cached_wrappers(attention) == {3: wrapper}
    assert wrapper.plans == 2


@pytest.mark.cpu_only
def test_flashinfer_prefill_plans_share_one_workspace_per_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attention = _stub_plan_cache_attention(monkeypatch)
    _run_stub_batch_prefill(attention, 1)
    _run_stub_batch_prefill(attention, 2)
    other_stream = Mock(cuda_stream=1)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: other_stream)
    _run_stub_batch_prefill(attention, 3)

    wrappers = _cached_wrappers(attention)
    assert sorted(wrappers) == [1, 2, 3]
    # Two plan shapes on one stream share its workspace; another stream gets its own.
    assert wrappers[1] is not wrappers[2]
    assert wrappers[2].workspace is wrappers[1].workspace
    assert wrappers[3].workspace is not wrappers[1].workspace
    workspaces = list(attention._metadata_state["flashinfer_workspace_cache"].values())
    assert len(workspaces) == 2
    assert workspaces[0] is wrappers[1].workspace and workspaces[1] is wrappers[3].workspace


@pytest.mark.cpu_only
def test_flashinfer_prefill_plan_cache_miss_during_capture_builds_no_wrapper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attention = _stub_plan_cache_attention(monkeypatch)
    warmup_stream = torch.cuda.current_stream()
    _run_stub_batch_prefill(attention, 1)
    before = list(_cached_wrappers(attention).items())
    workspaces = attention._metadata_state["flashinfer_workspace_cache"]
    workspace_keys = list(workspaces)

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    attention._batch_prefill_cls = Mock(side_effect=AssertionError("wrapper built"))
    capture_stream = Mock(cuda_stream=1)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: capture_stream)
    # A shape warmed only on another stream is a miss on the capture stream.
    with pytest.raises(ValueError, match="while the CUDA stream is capturing"):
        _run_stub_batch_prefill(attention, 1)
    attention._batch_prefill_cls.assert_not_called()
    assert list(_cached_wrappers(attention).items()) == before
    assert list(workspaces) == workspace_keys

    # A plan cached for the current stream still runs during capture.
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: warmup_stream)
    q, output, lse = _run_stub_batch_prefill(attention, 1)
    torch.testing.assert_close(output, q, rtol=0, atol=0)
    assert lse.shape == (2, 2, 1)
    assert torch.equal(lse, torch.zeros_like(lse))


@pytest.mark.usefixtures("require_flashinfer_cuda")
def test_flashinfer_rejects_causal_cross_attention() -> None:
    q = torch.randn((1, 47, 4, 64), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((1, 53, 4, 64), device="cuda", dtype=torch.bfloat16)
    attention = FlashInferAttention(num_heads=4, head_dim=64)

    with pytest.raises(ValueError, match="equal Q and K/V lengths"):
        attention(q, k, k, attention_mask=PredefinedAttentionMask.CAUSAL)


@pytest.mark.usefixtures("require_flashinfer_cuda")
def test_flashinfer_rejects_causal_attention_with_padding_mask() -> None:
    q = torch.randn((1, 47, 4, 64), device="cuda", dtype=torch.bfloat16)
    key_padding_mask = torch.ones((1, 47), device="cuda", dtype=torch.bool)
    attention = FlashInferAttention(num_heads=4, head_dim=64)

    with pytest.raises(ValueError, match="does not combine causal and padding masks"):
        attention(
            q,
            q,
            q,
            attention_mask=PredefinedAttentionMask.CAUSAL,
            key_padding_mask=key_padding_mask,
        )


@pytest.mark.parametrize(
    ("num_kv_heads", "attention_mask"),
    (
        pytest.param(2, PredefinedAttentionMask.FULL, id="mha"),
        pytest.param(1, PredefinedAttentionMask.CAUSAL, id="causal_gqa"),
    ),
)
@pytest.mark.parametrize("qk_dtype", ("mxfp8", "nvfp4"))
@pytest.mark.usefixtures("require_flashinfer_cuda")
def test_flashinfer_blockscaled_attention_sm10x_matches_sdpa(
    qk_dtype: str,
    num_kv_heads: int,
    attention_mask: PredefinedAttentionMask,
) -> None:
    capability = torch.cuda.get_device_capability()
    if capability not in ((10, 0), (10, 3)):
        pytest.skip("This FlashInfer block-scaled recipe requires SM100 or SM103.")

    torch.manual_seed(2)
    q = torch.randn((1, 129, 2, 128), device="cuda", dtype=torch.bfloat16) * 0.2
    k = torch.randn((1, 129, num_kv_heads, 128), device="cuda", dtype=torch.bfloat16) * 0.2
    v = torch.randn_like(k)
    attention = FlashInferAttention(
        num_heads=2,
        num_kv_heads=num_kv_heads,
        head_dim=128,
        quant_attention_config=QuantAttentionConfig(qk_dtype=qk_dtype, v_dtype="fp8"),
    )

    output, lse = attention.forward_with_lse(q, k, v, attention_mask=attention_mask)
    is_causal = attention_mask == PredefinedAttentionMask.CAUSAL
    reference = _reference_attention(
        q,
        k,
        v,
        is_causal=is_causal,
    )
    cosine = F.cosine_similarity(output.float().flatten(), reference.float().flatten(), dim=0)

    assert cosine > 0.98
    torch.testing.assert_close(lse, _reference_lse(q, k, is_causal=is_causal), rtol=0, atol=6e-2)


@pytest.mark.parametrize(
    "attention_mask",
    (
        pytest.param(PredefinedAttentionMask.FULL, id="full"),
        pytest.param(PredefinedAttentionMask.CAUSAL, id="causal"),
    ),
)
@pytest.mark.usefixtures("require_flashinfer_cuda")
def test_flashinfer_nvfp4_attention_sm12x_matches_sdpa(
    attention_mask: PredefinedAttentionMask,
) -> None:
    _require_sm12x_nvfp4()

    torch.manual_seed(3)
    q = torch.randn((1, 128, 2, 128), device="cuda", dtype=torch.bfloat16) * 0.2
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    attention = FlashInferAttention(
        num_heads=2,
        head_dim=128,
        quant_attention_config=QuantAttentionConfig(qk_dtype="nvfp4", v_dtype="nvfp4"),
    )

    output, lse = attention.forward_with_lse(q, k, v, attention_mask=attention_mask)
    is_causal = attention_mask == PredefinedAttentionMask.CAUSAL
    reference = _reference_attention(q, k, v, is_causal=is_causal)
    cosine = F.cosine_similarity(output.float().flatten(), reference.float().flatten(), dim=0)

    assert cosine > 0.98
    # Early causal rows do not average V quantization error; cosine measures output parity.
    if not is_causal:
        torch.testing.assert_close(output, reference, rtol=5e-2, atol=7e-2)
    torch.testing.assert_close(lse, _reference_lse(q, k, is_causal=is_causal), rtol=0, atol=6e-2)


@pytest.mark.usefixtures("require_flashinfer_cuda")
def test_flashinfer_nvfp4_attention_sm12x_rejects_unaligned_sequence_length() -> None:
    _require_sm12x_nvfp4()
    q = torch.randn((1, 129, 2, 128), device="cuda", dtype=torch.bfloat16)
    attention = FlashInferAttention(
        num_heads=2,
        head_dim=128,
        quant_attention_config=QuantAttentionConfig(qk_dtype="nvfp4", v_dtype="nvfp4"),
    )

    with pytest.raises(ValueError, match="multiple of 128"):
        attention(q, q, q)


@pytest.mark.usefixtures("require_flashinfer_cuda")
def test_flashinfer_mxfp8_attention_is_rejected_on_sm12x() -> None:
    capability = torch.cuda.get_device_capability()
    if capability[0] != 12:
        pytest.skip("This FlashInfer MXFP8 rejection test requires SM120 or SM121.")

    q = torch.randn((1, 128, 2, 128), device="cuda", dtype=torch.bfloat16)
    attention = FlashInferAttention(
        num_heads=2,
        head_dim=128,
        quant_attention_config=QuantAttentionConfig(qk_dtype="mxfp8", v_dtype="fp8"),
    )

    with pytest.raises(RuntimeError, match="qk_dtype='mxfp8'.*SM100/SM103"):
        attention(q, q, q)
