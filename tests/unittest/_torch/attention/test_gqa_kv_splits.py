# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""KV splits of the GQA generation chosen from the KV lengths of the step (fmha/kv_splits.py)."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import backend_case
import pytest
import torch
from backend_case import BackendCase, run_case

from tensorrt_llm._torch.attention.attention import Attention
from tensorrt_llm._torch.attention.backends.fmha import kv_splits, trtllm_gen
from tensorrt_llm._torch.attention.backends.fmha.kv_splits import (
    GQA_KV_SPLITS_BY_LENGTH_ENV,
    KERNEL_SELECTION_SPLITS,
    KvSplitRule,
    kv_splits_variant,
    resolve_kv_split_rule,
)
from tensorrt_llm._torch.attention.backends.fmha.trtllm_gen import TrtllmGenFmha
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention, TrtllmAttentionMetadata
from tensorrt_llm._torch.attention.metadata.base import _Registry
from tensorrt_llm._torch.attention.metadata.core import GQA_KV_SPLITS_VARIANT, TrtllmCoreMetadata
from tensorrt_llm._torch.model_config import KVCacheLayerSpec
from tensorrt_llm._utils import is_blackwell_datacenter
from tensorrt_llm.mapping import Mapping

# Llama 8B with an FP8 KV cache on 148 SMs: a KV head stores (K + V) x 128 bytes for a token.
RULE = KvSplitRule(num_heads=32, num_kv_heads=8, kv_bytes_per_token=256, sm_count=148)


@pytest.fixture
def switch_on(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """Turns the KV splits by length on, on a simulated GPU with the SMs of ``RULE``."""
    monkeypatch.setattr(kv_splits, "is_blackwell_datacenter", lambda: True)
    monkeypatch.setattr(kv_splits.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        kv_splits, "get_multi_processor_count_for_device", lambda device: RULE.sm_count
    )
    monkeypatch.setenv(GQA_KV_SPLITS_BY_LENGTH_ENV, "1")
    return monkeypatch


@pytest.mark.cpu_only
@pytest.mark.parametrize("query_len", [1, 4])
@pytest.mark.parametrize(
    "kv_lens, split",
    [
        pytest.param([1024] * 32, False, id="equal_short"),
        pytest.param([32768] * 32, False, id="equal_long"),
        pytest.param([28000 + 256 * i for i in range(32)], False, id="nearly_equal"),
        pytest.param([800] + [100] * 31, False, id="skewed_but_short"),
        pytest.param([131072] + [4096] * 31, True, id="one_long"),
        pytest.param([131072] + [16384] * 31, True, id="one_long_among_medium"),
        pytest.param([131072] + [4096] * 127, True, id="one_long_in_a_large_batch"),
        # The scratch of the CTAs bounds the splits of a very large batch.
        pytest.param([131072] + [4096] * 255, False, id="one_long_in_a_very_large_batch"),
        # The kernel selection splits a small batch over all SMs without help.
        pytest.param([131072], False, id="single_request"),
    ],
)
def test_rule_splits_when_the_longest_request_ends_last(
    kv_lens: list[int], split: bool, query_len: int
) -> None:
    splits = RULE.min_kv_splits(len(kv_lens), query_len, max(kv_lens), sum(kv_lens))
    if split:
        assert splits == RULE.split_budget(len(kv_lens), query_len)
        assert splits > RULE.own_splits(len(kv_lens))
    else:
        assert splits == KERNEL_SELECTION_SPLITS


def _generation_call(**changes: Any) -> SimpleNamespace:
    """The FmhaParams fields of a single-token decode of 32 requests, one of them much longer."""
    meta = SimpleNamespace(
        is_cuda_graph=False,
        is_spec_dec_tree=False,
        enable_helix=False,
        beam_width=1,
        kv_lens_runtime=torch.tensor([131072] + [4096] * 31, dtype=torch.int),
        decode_graph_variant=lambda name: None,
        fmha_step_caches={},
    )
    params = SimpleNamespace(
        meta=meta,
        batch_size=32,
        seq_offset=0,
        input_seq_length=1,
        max_past_kv_length=131072,
        cyclic_attention_window_size=131072,
        is_prepared_query=False,
        is_cross=False,
        use_spec_decoding=False,
        min_kv_splits=KERNEL_SELECTION_SPLITS,
    )
    for name, value in changes.items():
        setattr(meta if hasattr(meta, name) else params, name, value)
    return params


def _launched_splits(params: SimpleNamespace, rule: KvSplitRule | None = RULE) -> int:
    fmha = TrtllmGenFmha.__new__(TrtllmGenFmha)
    fmha.kv_split_rule = rule
    with patch.object(trtllm_gen.thop, "trtllm_gen_run_generation") as launch:
        fmha.run_generation(params)
    launch.assert_called_once_with(params)
    return params.min_kv_splits


@pytest.mark.cpu_only
def test_eager_generation_call_takes_the_split_of_its_lengths() -> None:
    budget = RULE.split_budget(32, 1)
    assert _launched_splits(_generation_call()) == budget
    drafts = _generation_call(input_seq_length=4, use_spec_decoding=True)
    assert _launched_splits(drafts) == budget
    assert _launched_splits(_generation_call(), rule=None) == KERNEL_SELECTION_SPLITS


@pytest.mark.cpu_only
def test_layers_of_a_step_share_the_choice() -> None:
    budget = RULE.split_budget(32, 1)
    first_layer = _generation_call()
    meta = first_layer.meta
    assert _launched_splits(first_layer) == budget
    # The next layer does not read the lengths again. A read per layer slows a step with prefill.
    meta.kv_lens_runtime = None
    assert _launched_splits(_generation_call(meta=meta)) == budget
    # Not every step empties the step caches. A launch that differs from the last one in its longest
    # request, batch size, query or rule makes a new choice, and the cache does not grow.
    uneven = [65536] + [1024] * 23
    fewer_heads = RULE._replace(num_kv_heads=4)
    for lens, query_len, rule, splits in (
        ([65536] * 32, 1, RULE, KERNEL_SELECTION_SPLITS),
        (uneven, 1, RULE, RULE.split_budget(24, 1)),
        (uneven, 64, RULE, KERNEL_SELECTION_SPLITS),
        (uneven, 1, RULE, RULE.split_budget(24, 1)),
        (uneven, 1, fewer_heads, fewer_heads.split_budget(24, 1)),
    ):
        meta.kv_lens_runtime = torch.tensor(lens)
        later = _generation_call(
            meta=meta,
            batch_size=len(lens),
            input_seq_length=query_len,
            max_past_kv_length=max(lens),
        )
        assert _launched_splits(later, rule) == splits
    assert [len(cache) for cache in meta.fmha_step_caches.values()] == [1]


@pytest.mark.cpu_only
def test_eager_generation_call_uses_the_lengths_of_its_own_rows() -> None:
    """The context rows of a step are generation rows of its draft passes after the first one."""
    equal = torch.full((32,), 16384, dtype=torch.int)
    draft_pass = _generation_call(kv_lens_runtime=equal, max_past_kv_length=16384)
    # prepare() counted all rows as context.
    draft_pass.meta.host_total_kv_lens = torch.tensor([32 * 16384, 0])
    assert _launched_splits(draft_pass) == KERNEL_SELECTION_SPLITS
    # Context rows before the generation rows do not count.
    mixed_step = _generation_call(seq_offset=32)
    generation = mixed_step.meta.kv_lens_runtime
    mixed_step.meta.kv_lens_runtime = torch.cat([torch.full_like(generation, 131072), generation])
    assert _launched_splits(mixed_step) == RULE.split_budget(32, 1)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "changes",
    [
        dict(is_prepared_query=True),
        dict(is_cross=True),
        dict(enable_helix=True),
        dict(beam_width=2),
        dict(is_spec_dec_tree=True, use_spec_decoding=True, input_seq_length=4),
        # 4 heads per KV head x 64 tokens are more query rows than one CTA takes.
        dict(input_seq_length=64),
        dict(cyclic_attention_window_size=4096),
    ],
    ids=lambda changes: next(iter(changes)),
)
def test_other_generation_calls_keep_the_split_of_the_kernel_selection(changes: dict) -> None:
    assert _launched_splits(_generation_call(**changes)) == KERNEL_SELECTION_SPLITS


@pytest.mark.cpu_only
def test_call_with_a_split_of_its_own_keeps_it() -> None:
    assert _launched_splits(_generation_call(min_kv_splits=3)) == 3


@pytest.mark.cpu_only
def test_cuda_graph_call_splits_when_its_graph_does() -> None:
    """At capture, the host lengths are those of the warmup, so a graph must not use them."""

    def splits(value: int | None, rule: KvSplitRule = RULE) -> int:
        variants = {GQA_KV_SPLITS_VARIANT: value}
        call = _generation_call(is_cuda_graph=True, decode_graph_variant=variants.get)
        return _launched_splits(call, rule)

    budget = RULE.split_budget(32, 1)
    assert splits(None) == splits(KERNEL_SELECTION_SPLITS) == KERNEL_SELECTION_SPLITS
    assert splits(budget) == budget
    # Another rule chose the graph; this layer has fewer KV heads and splits each of them more.
    fewer_heads = RULE._replace(num_kv_heads=4)
    assert splits(budget, fewer_heads) == fewer_heads.split_budget(32, 1) > budget
    # One KV head for each head is too many pairs for more splits.
    assert splits(budget, RULE._replace(num_kv_heads=32, sm_count=74)) == KERNEL_SELECTION_SPLITS


@pytest.mark.cpu_only
def test_variant_captures_both_graphs_only_for_shapes_that_can_split() -> None:
    variant = kv_splits_variant(RULE, max_seq_len=131072)
    budget = RULE.split_budget(32, 1)
    for draft_len in (0, 3):
        assert variant.values(32, draft_len) == (KERNEL_SELECTION_SPLITS, budget)
        assert variant.of_step(32, draft_len, [131072] + [4096] * 31) == budget
        assert variant.of_step(32, draft_len, [4096] * 32) == KERNEL_SELECTION_SPLITS
    # One request has all SMs already, and one CTA does not take the rows of 64 query tokens.
    assert variant.values(1, 0) == (KERNEL_SELECTION_SPLITS,)
    assert variant.values(32, 63) == (KERNEL_SELECTION_SPLITS,)
    # With short sequences, no batch of 32 is uneven enough. The runner does not measure such steps.
    short = kv_splits_variant(RULE, max_seq_len=4096)
    assert short.values(32, 0) == (KERNEL_SELECTION_SPLITS,)
    assert short.of_step(32, 0, [4096] + [1] * 31) == KERNEL_SELECTION_SPLITS
    # Memory pressure can skip a capture; the other graph of the shape then serves the step.
    assert variant.replayable(budget, [KERNEL_SELECTION_SPLITS]) == KERNEL_SELECTION_SPLITS
    assert variant.replayable(KERNEL_SELECTION_SPLITS, [budget]) == budget
    assert variant.replayable(budget, []) == budget


@pytest.mark.cpu_only
@pytest.mark.parametrize("metadata_cls", [TrtllmAttentionMetadata, TrtllmCoreMetadata])
def test_metadata_serves_the_variant(metadata_cls: type) -> None:
    metadata = metadata_cls.__new__(metadata_cls)
    if metadata_cls is TrtllmCoreMetadata:
        metadata._registry = _Registry()
        metadata._registry.add(metadata)
    assert metadata.decode_graph_variant(GQA_KV_SPLITS_VARIANT) is None
    metadata.set_decode_graph_variant(GQA_KV_SPLITS_VARIANT, 4)
    assert metadata.decode_graph_variant(GQA_KV_SPLITS_VARIANT) == 4
    with pytest.raises(ValueError, match="other"):
        metadata.set_decode_graph_variant("other", 1)


def _layer(**changes: Any) -> SimpleNamespace:
    fields = dict(
        is_mla_enable=False,
        sparse_params=None,
        gqa_decode=None,
        has_fp8_kv_cache=True,
        has_fp4_kv_cache=False,
        num_heads=32,
        num_kv_heads=8,
        head_dim=128,
    )
    return SimpleNamespace(**(fields | changes))


@pytest.mark.cpu_only
def test_rule_of_a_layer(switch_on: pytest.MonkeyPatch) -> None:
    assert resolve_kv_split_rule(_layer()) == RULE
    assert resolve_kv_split_rule(_layer(has_fp8_kv_cache=False)).kv_bytes_per_token == 512
    # These decodes split their KV by rules of their own.
    assert resolve_kv_split_rule(_layer(is_mla_enable=True)) is None
    assert resolve_kv_split_rule(_layer(has_fp4_kv_cache=True)) is None
    assert resolve_kv_split_rule(_layer(sparse_params=object())) is None
    assert resolve_kv_split_rule(_layer(gqa_decode=object())) is None
    # Deterministic attention gives each KV head of a request one CTA.
    with switch_on.context() as deterministic:
        deterministic.setenv("FORCE_ATTENTION_KERNEL_DETERMINISTIC", "1")
        assert resolve_kv_split_rule(_layer()) is None
    # The rule was measured on SM100 and SM103 only.
    with switch_on.context() as other_gpu:
        other_gpu.setattr(kv_splits, "is_blackwell_datacenter", lambda: False)
        assert resolve_kv_split_rule(_layer()) is None
    # Off by default.
    switch_on.delenv(GQA_KV_SPLITS_BY_LENGTH_ENV)
    assert resolve_kv_split_rule(_layer()) is None


def _attention_module(*rules: KvSplitRule | None, **window: int | None) -> Mock:
    """An attention module whose layer has one trtllm-gen library for each rule."""
    libraries = []
    for rule in rules:
        library = TrtllmGenFmha.__new__(TrtllmGenFmha)
        library.kv_split_rule = rule
        libraries.append(library)
    module = Mock(spec=Attention)
    module.configure_mock(**window)
    module.attn = TrtllmAttention.__new__(TrtllmAttention)
    module.attn._fmha_manager = SimpleNamespace(fmha_libs=[object(), *libraries])
    return module


@pytest.mark.cpu_only
def test_model_declares_the_variant_of_most_target_layers(switch_on: pytest.MonkeyPatch) -> None:
    def values(
        *target: Any,
        encoder: tuple = (),
        drafter: tuple = (),
        mapping: Mapping = Mapping(),
        **kv_cache: int,
    ) -> dict[str, tuple[int, ...]]:
        """The values that each declared variant has for 32 requests."""
        # The layers of a drafter are also modules of the target.
        decoder = SimpleNamespace(modules=lambda: [torch.nn.Identity(), *target, *drafter])
        if drafter:
            decoder.draft_model = SimpleNamespace(modules=lambda: drafter)
        model = decoder
        if encoder:
            model = SimpleNamespace(modules=lambda: [*encoder, *decoder.modules()], llm=decoder)
        kv_cache = dict(max_beam_width=1, max_seq_len=131072) | kv_cache
        with patch.object(kv_splits.logger, "warning_once") as warning:
            declared = TrtllmAttention.decode_graph_variants(
                kv_cache_manager=SimpleNamespace(**kv_cache),
                model=model,
                mapping=mapping,
                sm_count_fn=lambda: RULE.sm_count,
            )
        # The user hears of a switch without effect.
        assert warning.called == (not declared)
        return {variant.name: variant.values(32, 0) for variant in declared}

    layer, other = _attention_module(RULE), _attention_module(RULE._replace(num_kv_heads=4))
    expected = {GQA_KV_SPLITS_VARIANT: (KERNEL_SELECTION_SPLITS, RULE.split_budget(32, 1))}
    assert values(layer) == values(other, layer, layer) == expected
    assert values(layer, max_seq_len=4096) == {GQA_KV_SPLITS_VARIANT: (KERNEL_SELECTION_SPLITS,)}
    # The model can have more of these layers than full-attention layers of the target.
    assert values(layer, encoder=(other, other)) == expected
    assert values(layer, drafter=(other, other)) == expected
    for name in ("attention_window_size", "sliding_window"):
        local = _attention_module(RULE._replace(num_kv_heads=4), **{name: 4096})
        assert values(layer, local, local) == expected
        assert values(local) == {}
        # No request is longer than this window.
        assert values(_attention_module(RULE, **{name: 131072})) == expected
    # Some models give all layers the window size, also the layers without a window.
    full = _attention_module(RULE, attention_window_size=None, sliding_window=4096)
    assert values(full) == expected
    # A layer can have no rule, or no trtllm-gen library.
    without_rule = (_attention_module(None), _attention_module())
    assert values(*without_rule) == values(*without_rule, drafter=(layer,)) == {}
    helix = Mock(spec=Mapping, **{"has_cp_helix.return_value": True})
    assert values(layer, mapping=helix) == {}
    assert values(layer, max_beam_width=2) == {}


@pytest.mark.cpu_only
def test_model_declares_no_variant_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(GQA_KV_SPLITS_BY_LENGTH_ENV, raising=False)
    with patch.object(kv_splits.logger, "warning_once") as warning:
        assert not kv_splits.resolve_kv_splits_variants(
            kv_cache_manager=None, model=torch.nn.Identity(), mapping=Mapping()
        )
    warning.assert_not_called()


@pytest.mark.cpu_only
def test_kv_cache_sizing_reserves_the_scratch_of_each_launch(
    switch_on: pytest.MonkeyPatch,
) -> None:
    def reserve(
        layer_head_dims: tuple[int, ...] = (), max_batch_size: int = 2048, **config: Any
    ) -> int:
        model_config = SimpleNamespace(
            pretrained_config=SimpleNamespace(**config),
            sparse_attention_config=None,
            kv_cache_layer_specs=[
                KVCacheLayerSpec(head_dim=head_dim, num_kv_heads=8, num_q_heads=32)
                for head_dim in layer_head_dims
            ],
        )
        return TrtllmAttention.runtime_workspace_fixed_bytes(
            model_config,
            Mapping(),
            max_batch_size=max_batch_size,
            max_num_tokens=8192,
            max_seq_len=131072,
            enable_cuda_graph=True,
        )

    llama = dict(hidden_size=4096, num_attention_heads=32)
    # getMultiCtasKvScratchSize (cpp/tensorrt_llm/thop/phasedFmha.cpp): 256 rows for each CTA, each
    # with 128 BF16 values and 2 FP32 statistics.
    scratch_per_cta = 256 * (128 * 2 + 2 * 4)
    most_ctas = max(
        (RULE.split_budget(batch_size, 1) or 0) * batch_size * RULE.num_kv_heads
        for batch_size in range(1, 2049)
    )
    assert 0 < most_ctas * scratch_per_cta <= reserve(**llama) < 150_000_000
    assert reserve(**llama, head_dim=512) > reserve(**llama)
    # The layers of a model can have different head sizes.
    assert reserve((256, 512), **llama, head_dim=256) == reserve(**llama, head_dim=512)
    # One request never gets more splits, also when it has draft tokens.
    for num_kv_heads in (1, 8, 32):
        rule = RULE._replace(num_kv_heads=num_kv_heads)
        assert not any(
            rule.min_kv_splits(1, query_len, longest=131072, total=131072) for query_len in (1, 4)
        )
    assert reserve(**llama, max_batch_size=1) == 0
    assert reserve(**llama, max_batch_size=2) == reserve(**llama)
    # MLA has no rule.
    assert reserve(**llama, kv_lora_rank=512, qk_rope_head_dim=64) == 0
    switch_on.delenv(GQA_KV_SPLITS_BY_LENGTH_ENV)
    assert reserve(**llama) == 0


@pytest.mark.skipif(
    not is_blackwell_datacenter(), reason="the KV splits by length need an SM100 or SM103 GPU"
)
@pytest.mark.parametrize("query_len, kv_dtype", [(1, "bfloat16"), (4, "fp8")])
def test_split_generation_matches_golden(
    monkeypatch: pytest.MonkeyPatch, query_len: int, kv_dtype: str
) -> None:
    """Eager and in a CUDA graph, a launch with more splits gives the golden output."""
    monkeypatch.setattr(backend_case, "BACKENDS_UNDER_TEST", ("TRTLLM",))
    monkeypatch.setenv(GQA_KV_SPLITS_BY_LENGTH_ENV, "1")
    cached = [20000] + [300] * 23
    launched = []
    launch = trtllm_gen.thop.trtllm_gen_run_generation

    def recording_launch(params) -> None:
        launched.append((params.meta.is_cuda_graph, params.min_kv_splits))
        launch(params)

    monkeypatch.setattr(trtllm_gen.thop, "trtllm_gen_run_generation", recording_launch)
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    budget = RULE._replace(sm_count=sm_count).split_budget(len(cached), query_len)
    monkeypatch.setattr(TrtllmAttentionMetadata, "gqa_kv_splits", budget)
    run_case(
        BackendCase(
            num_heads=32,
            num_kv_heads=8,
            head_dim=128,
            seq_lens=[query_len] * len(cached),
            num_cached_tokens=cached,
            num_contexts=0,
            dtype="bfloat16",
            kv_dtype=kv_dtype,
            page_size=32,
            kv_layout="HND",
        )
    )
    assert set(launched) == {(False, budget), (True, budget)}
