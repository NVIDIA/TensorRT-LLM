# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared KDA breakable-graph initialization and output contracts."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modules.kimi_kda.kimi_kda_mixer import KimiKDALinearAttention


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "unsupported,use_qkvg_module,match",
    [
        (None, False, None),
        (None, True, None),
        ("bfa", False, "finalized QKVG/BFA"),
        ("indexed", False, "TLLM_KDA_ENABLE_INDEXED_STATE_POOL=1"),
        ("decode", False, None),
        ("gate", False, "use_full_rank_gate=True"),
        ("weights", False, "finalized QKVG/BFA"),
    ],
)
def test_engine_validates_kda_bcg_before_capture(unsupported, use_qkvg_module, match):
    import weakref

    from tensorrt_llm._torch.pyexecutor.model_engine import ModelEngine
    from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend

    attention = KimiKDALinearAttention.__new__(KimiKDALinearAttention)
    torch.nn.Module.__init__(attention)
    attention._dispatch = SimpleNamespace(
        uses_optimized_decode=unsupported != "decode",
        use_indexed_ssm_pool=unsupported != "indexed",
    )
    attention.use_full_rank_gate = unsupported != "gate"
    attention._qkvg_proj_weight = (
        None if unsupported == "weights" or use_qkvg_module else torch.empty(1)
    )
    attention.qkvg_proj = torch.nn.Module() if use_qkvg_module else None
    attention._bfa_proj_weight = None if unsupported == "bfa" else torch.empty(1)
    engine = object.__new__(ModelEngine)
    engine.model = SimpleNamespace(
        model_config=SimpleNamespace(extra_attrs={"kda_layers": {"0": weakref.ref(attention)}})
    )
    engine.input_processor = None
    engine.llm_args = SimpleNamespace(
        prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE, disable_mm_encoder=False
    )
    with pytest.raises(ValueError, match=match) if match is not None else nullcontext():
        engine._validate_breakable_cuda_graph_compatibility()
    # The restrictions must not change the eager or PCG fallback contracts.
    for backend in (PrefillCudaGraphBackend.DISABLED, PrefillCudaGraphBackend.PIECEWISE):
        engine.llm_args.prefill_cuda_graph_backend = backend
        engine._validate_breakable_cuda_graph_compatibility()


@pytest.mark.cpu_only
@pytest.mark.parametrize("context_only", [True, False], ids=["context_only", "generation_capable"])
def test_warmup_validates_kda_bcg_decode_only_for_generation_cache(
    monkeypatch: pytest.MonkeyPatch, context_only: bool
) -> None:
    import contextlib
    import weakref

    from tensorrt_llm._torch.modules.kimi_kda.cache_manager import KimiK3HybridCacheManager
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import warmup as warmup_mod
    from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
    from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend

    attention = KimiKDALinearAttention.__new__(KimiKDALinearAttention)
    torch.nn.Module.__init__(attention)
    attention._dispatch = SimpleNamespace(
        uses_optimized_decode=False,
        use_indexed_ssm_pool=True,
    )

    cache = object.__new__(KimiK3HybridCacheManager)
    cache.kda_context_only = context_only
    cache.fp4_mla_layout = None
    resources = SimpleNamespace(
        get_resource_manager=lambda key: (
            cache if key == ResourceManagerType.KV_CACHE_MANAGER else None
        )
    )

    events: list[str] = []
    monkeypatch.setattr(
        warmup_mod, "warmup_named_allreduce_topologies", lambda _m: events.append("allreduce")
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.attention.backends.fmha.prims_ts_precompile.warmup_workers",
        lambda: contextlib.nullcontext(),
    )
    monkeypatch.setattr(
        warmup_mod.KernelBuilder,
        "get",
        lambda: SimpleNamespace(warmup_pass=lambda _p: contextlib.nullcontext()),
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.modules.low_m_gemm.release_mma_staging_buffers",
        lambda: None,
    )

    runner = object.__new__(warmup_mod.DecoderWarmup)
    runner._config = SimpleNamespace(
        prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE,
    )
    runner.model = SimpleNamespace(
        model_config=SimpleNamespace(extra_attrs={"kda_layers": {"0": weakref.ref(attention)}})
    )

    class _NullTimer:
        purpose = "warmup"

        def __enter__(self) -> "_NullTimer":
            return self

        def __exit__(self, *_args: object) -> bool:
            return False

    runner._warmup_timer = _NullTimer()
    runner._warmup_scheduled = lambda _res, _mgr: (events.append("scheduled"), None)[1]
    monkeypatch.setattr(
        warmup_mod,
        "runtime_hooks_of",
        lambda _m: SimpleNamespace(sparse_attention=None),
    )

    if context_only:
        runner.run(resources)
        assert events == ["allreduce", "scheduled"]
    else:
        with pytest.raises(ValueError, match="optimized KDA decode"):
            runner.run(resources)
        assert events == []

    # Non-BCG backends skip the BCG decode check even on generation-capable caches.
    events.clear()
    for backend in (PrefillCudaGraphBackend.DISABLED, PrefillCudaGraphBackend.PIECEWISE):
        runner._config.prefill_cuda_graph_backend = backend
        runner.run(resources)
    assert events == ["allreduce", "scheduled", "allreduce", "scheduled"]


class _PaddingLayer:
    def _forward_impl(
        self, hidden_states: torch.Tensor, metadata: SimpleNamespace, output: torch.Tensor
    ) -> torch.Tensor:
        output[: metadata.num_tokens].fill_(1.0)
        return output


@pytest.mark.cpu_only
@pytest.mark.parametrize("num_tokens", [5, 8], ids=["padded", "exact"])
def test_shared_core_break_zeroes_only_padding_rows(
    monkeypatch: pytest.MonkeyPatch, num_tokens: int
) -> None:
    from tensorrt_llm._torch.modules.kimi_kda import kimi_kda_mixer

    metadata = SimpleNamespace(num_tokens=num_tokens)
    layer = _PaddingLayer()
    monkeypatch.setattr(
        kimi_kda_mixer, "_extract_kda_extra_attrs", lambda layer_idx: (metadata, layer)
    )
    output = torch.full((8, 2, 4), float("nan"))
    kimi_kda_mixer.kda_core_inplace(torch.zeros(8, 16), "0", output)
    assert torch.equal(output[:num_tokens], torch.ones(num_tokens, 2, 4))
    assert torch.equal(output[num_tokens:], torch.zeros(8 - num_tokens, 2, 4))
