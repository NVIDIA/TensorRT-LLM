# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`TRTLLM_QWEN4_EXP_CTX_COLDIDX`: when the cold index codec is offered to the KV cache manager,
which layouts it declines, and that the forward marks pooled groups only over e4m3 anchors with
the switch on. No kernel runs (the GPU round trip is the codec op's test)."""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp import qsa_cold_pages as P
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_nvfp4__sm_10x__default import (  # noqa: E501
    modeling as M,
)
from tensorrt_llm._torch.pyexecutor._util import KvCacheCreator

pytestmark = pytest.mark.cpu_only


def _kv_config(offsets=(2,), reuse=True):
    return SimpleNamespace(
        enable_block_reuse=reuse,
        mamba_state_config=SimpleNamespace(additional_snapshot_offsets_from_end=list(offsets)),
    )


@pytest.mark.parametrize(
    "kwargs, config, engaged",
    [
        (dict(index_key_fp8=True, max_draft_len=3), _kv_config(), True),
        (dict(index_key_fp8=False, max_draft_len=3), _kv_config(), False),
        (dict(index_key_fp8=True, max_draft_len=2), _kv_config(), False),
        (dict(index_key_fp8=True, max_draft_len=3), _kv_config(offsets=(2, 5)), False),
        (dict(index_key_fp8=True, max_draft_len=3), _kv_config(reuse=False), False),
        (dict(index_key_fp8=True, max_draft_len=3, compress_ratio=2), _kv_config(), False),
    ],
)
def test_the_provider_is_offered_only_where_it_was_shown_exact(
    monkeypatch, kwargs, config, engaged
):
    warned = []
    monkeypatch.setattr(P.logger, "warning", warned.append)
    provider = P.qsa_cold_pages_provider(config, **kwargs)
    assert (provider is not None) is engaged
    assert bool(warned) is not engaged
    if engaged:
        assert provider.provides_cold_page_codec and not provider.uses_iteration_lifecycle


@pytest.mark.parametrize(
    "nbytes, planes",
    [(13 * 8192 + 384, 13), (12 * 8192 + 384, 12), (13 * 8192 + 384 + 4096, None), (384, None)],
)
def test_side_plane_count(nbytes, planes):
    assert P._side_planes(nbytes) == planes


@pytest.mark.parametrize(
    "fp8, switch, clear_pos0, marks",
    [
        (True, True, False, True),
        (True, True, True, True),
        (True, False, True, False),
        (False, True, True, False),
    ],
)
def test_anchor_writers_mark_only_over_e4m3_anchors_with_the_switch(
    monkeypatch, fp8, switch, clear_pos0, marks
):
    calls = []
    monkeypatch.setattr(M, "index_anchors_to_fp8", lambda *a: calls.append(("convert", None)))
    monkeypatch.setattr(
        M, "qsa_cold_index_mark", lambda *a, **kw: calls.append(("mark", kw.get("clear_pos0")))
    )
    core = SimpleNamespace(compress_ratio=4, index_key_fp8=fp8, cold_index_marks=fp8 and switch)
    M._index_anchors_fp8(core, None, None, None, None, 32, clear_pos0=clear_pos0)
    expected = (
        [("convert", None), ("mark", clear_pos0)] if marks else ([("convert", None)] if fp8 else [])
    )
    assert calls == expected


@pytest.mark.parametrize("switch", [False, True])
def test_the_shell_offers_its_codec_under_the_switch(monkeypatch, switch):
    if switch:
        monkeypatch.setenv(M.CTX_COLDIDX_ENV, "1")
    else:
        monkeypatch.delenv(M.CTX_COLDIDX_ENV, raising=False)
    hooks = M._runtime_hooks(SimpleNamespace(max_draft_len=3))
    assert (hooks.cold_page_codec is not None) is switch


@pytest.mark.parametrize(
    "is_disagg, role, uses_codec",
    [
        (False, None, True),
        (True, "context", True),
        (True, "generation", False),
        (True, None, False),
    ],
)
def test_workers_that_can_receive_unmarked_pages_use_plain_migration(
    monkeypatch, is_disagg, role, uses_codec
):
    monkeypatch.setenv(M.INDEX_KEY_FP8_ENV, "1")
    monkeypatch.setenv(M.CTX_COLDIDX_ENV, "1")
    monkeypatch.delenv(M.HOT_COMPACT_INDEX_ENV, raising=False)
    monkeypatch.delenv("TRTLLM_DISAGG_ROLE", raising=False)
    hooks = M._runtime_hooks(SimpleNamespace(max_draft_len=3))
    creator = KvCacheCreator.__new__(KvCacheCreator)
    creator._llm_args = SimpleNamespace(
        kv_cache_compression_config=None,
        env_overrides={"TRTLLM_DISAGG_ROLE": role} if role else None,
    )
    creator._model_engine = SimpleNamespace(model=SimpleNamespace(runtime_hooks=hooks))
    creator._is_disagg = is_disagg
    creator._cold_page_codec_provider_built = False

    provider = creator._create_kv_cache_compression_manager(_kv_config())
    assert (provider is not None) is uses_codec


@pytest.mark.parametrize("side_role", ["qsa_side_planes", "qsa_side_planes_fp8"])
def test_the_codec_state_names_every_attention_layer(monkeypatch, side_role):
    """The native adapter reads `codec_state.layer_ids` (the layers whose lifecycles it routes to
    the provider) when the codec is created: every attention layer, the one holding the side planes
    and the others. Without it the context servers died at KV cache creation
    (`'_CodecState' object has no attribute 'layer_ids'`, in a disaggregated GSM8K run)."""
    import tensorrt_llm.runtime.kv_cache_manager_v2 as kvm
    from tensorrt_llm.bindings.internal import kv_cache_compression as native

    class Attention(SimpleNamespace):
        pass

    class Host(SimpleNamespace):
        pass

    created = []
    monkeypatch.setattr(kvm, "AttentionLayerConfig", Attention)
    monkeypatch.setattr(kvm, "HostCacheTierConfig", Host)
    monkeypatch.setattr(
        native,
        "create_python_cold_page_codec",
        lambda provider, state: created.append(state) or "codec",
    )
    monkeypatch.setattr(P.torch.cuda, "current_device", lambda: 0)

    def buffers(*roles):
        sizes = {"key": 4096, "value": 4096, side_role: 13 * 8192 + 384}
        return [SimpleNamespace(role=r, size=sizes[r]) for r in roles]

    config = SimpleNamespace(
        cache_tiers=[Host()],
        tokens_per_block=P.TOKENS_PER_BLOCK,
        layers=[
            SimpleNamespace(layer_id=0, buffers=[]),
            Attention(layer_id=7, buffers=buffers("key", "value")),
            Attention(layer_id=3, buffers=buffers("key", "value", side_role)),
            SimpleNamespace(layer_id=4, buffers=[]),
        ],
    )
    codec = P.QsaColdIndexPages().create_cold_page_codec(
        config, runtime_dtype=None, pp_layers=[], num_kv_heads_per_layer=[], head_dim_per_layer=[]
    )
    assert codec == "codec"
    (state,) = created
    assert state.layer_ids == (3, 7) and state.num_planes == 13


def test_cold_provider_run_noop_on_zero_pages(monkeypatch):
    """`_run` returns immediately for `num_pages == 0` without calling `_pairs`."""
    provider = object.__new__(P.QsaColdIndexPages)
    monkeypatch.setattr(
        P, "_pairs", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("called"))
    )
    provider._run(True, None, 0, 0, 0, 0, 0)


def test_pairs_stages_owned_copy_and_enqueues_non_blocking(monkeypatch):
    """`_pairs` copies borrowed host indices into owned staging memory before calling
    `.to(device, non_blocking=True)` so the caller can overwrite `page_indices` immediately."""
    import ctypes

    import torch

    src = (ctypes.c_int32 * 4)(10, 20, 30, 40)
    recorded = {}

    def fake_to(self, device, *args, **kwargs):
        recorded["non_blocking"] = kwargs.get("non_blocking")
        recorded["staged"] = self
        return self

    monkeypatch.setattr(P, "prefer_pinned", lambda: False)
    monkeypatch.setattr(torch.Tensor, "to", fake_to)
    out = P._pairs(ctypes.addressof(src), 2, torch.device("cpu"))
    # Mutate caller's borrowed buffer immediately after `_pairs` returns.
    for i in range(4):
        src[i] = -1
    assert recorded["non_blocking"] is True
    assert out.tolist() == [10, 20, 30, 40]


@pytest.mark.parametrize("ratio, engaged", [(4, True), (2, False)])
def test_runtime_hooks_forwards_core_compress_ratio_to_cold_codec(monkeypatch, ratio, engaged):
    """`_runtime_hooks` forwards `core.compress_ratio` into `qsa_cold_pages_provider` so a
    ratio-2 core declines the ratio-4 cold index codec while a ratio-4 core engages it."""
    monkeypatch.setenv(M.INDEX_KEY_FP8_ENV, "1")
    monkeypatch.setenv(M.CTX_COLDIDX_ENV, "1")
    monkeypatch.setattr(M, "_host_step_forms", lambda core: {})
    hooks = M._runtime_hooks(
        SimpleNamespace(max_draft_len=3), core=SimpleNamespace(compress_ratio=ratio)
    )
    assert hooks.cold_page_codec is not None
    provider = hooks.cold_page_codec(_kv_config())
    assert (provider is not None) is engaged
