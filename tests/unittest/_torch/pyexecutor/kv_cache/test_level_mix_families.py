# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix on every KV-cache-manager-V2 family: the modes without a low GPU level run through the same
configuration, and a mode that asks for a low GPU level on a family that cannot read one runs with the levels the
family supports instead of refusing.

No GPU: the mode each manager class runs for each requested mode (``effective_level_mix`` with the four methods
of the class), the process-wide switch after the rewrite, the argument-level rules.

GPU (real manager classes, built the way the executor builds them: the mode is decided and the codec provider is
created from the class before the manager exists): every family builds in every mode with the levels the rewrite
says; ``cold_page`` on a plain KV cache stores exactly what main's own cold-page compression stores; the
high-precision levels and the lossless ``raw`` format return every byte that was written; pages reach a disk
level and return; the level rules of every layer group (life cycle) are read off the native manager.
"""

import os
from types import SimpleNamespace

import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_switch
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_wiring as wiring
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix import (
    COLD_PAGE_BLOB,
    RAW_FORMAT,
    LevelMixFacts,
    LevelMixSettings,
    LowFormat,
    ModelDeclaration,
    effective_settings,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, SamplingConfig
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor, is_sm_100f
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel, CachePrecision

needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_100f(), reason="a CUDA GPU of the SM100 family is required"
)
ENV = level_mix_switch.LEVEL_MIX_ENV
HIGH, LOW = CachePrecision.HIGH, CachePrecision.LOW
BLOCK = 32
FIRST_LAST_N = {"mode": "first_last_n", "policy": {"name": "first_last_n", "first_n": 64, "last_n": 64}}


@pytest.fixture(autouse=True)
def clean_switch(monkeypatch):
    """Every test starts without the variable and gives back what a configuration exported."""
    for name in (ENV, wiring.LOW_FRACTION_ENV, wiring.TRACE_ENV, wiring.SHORT_SEQ_MHA_ENV, wiring.CHECK_ENV):
        monkeypatch.delenv(name, raising=False)
    level_mix_switch.apply_level_mix_config(None, reset=True)
    yield
    level_mix_switch.apply_level_mix_config(None, reset=True)


@pytest.fixture
def warnings(monkeypatch):
    """The warnings of the wiring module (the package's logger does not reach pytest's capture)."""
    lines = []
    monkeypatch.setattr(wiring.logger, "warning", lambda message, *args, **kwargs: lines.append(str(message)))
    return lines


def _facts(dtype=DataType.FP8, **fields):
    return LevelMixFacts(kv_cache_config=fields.pop("kv_cache_config", SimpleNamespace(dtype="auto")),
                         kv_dtype=dtype, **fields)


# ---- the mode a family runs (no GPU) -----------------------------------------------------------------------------


def test_rewrite_table_of_the_plan():
    """Each row of "runs with the levels it can support": the pure rule, with declarations written here."""
    records = ModelDeclaration("Records", (LowFormat("records", frozenset({"convert"})),))
    blob = ModelDeclaration("Blob", (LowFormat(COLD_PAGE_BLOB),))
    nothing = ModelDeclaration("Nothing")
    refused = ModelDeclaration("Refused", (LowFormat(COLD_PAGE_BLOB, unsupported_reason="already NVFP4"),))
    no_reader = ("no reader",)

    def run(mode, model, reasons=(), **fields):
        result = effective_settings(LevelMixSettings(mode=mode, **fields), model, reasons)
        return result.mode, result.low_format

    # A family with a reader and a format: every mode runs as asked.
    for mode in ("cold_page", "no_requant_cold_page", "first_last_n"):
        assert run(mode, records) == (mode, "records")
    assert run("offload", records) == ("offload", None)
    # A mode with gpu.lo, no reader, a low format: no_requant_cold_page is cold_page exactly; first_last_n and
    # policy keep every level below the GPU high (the owner's answer a).
    assert run("no_requant_cold_page", blob, no_reader) == ("cold_page", COLD_PAGE_BLOB)
    assert run("first_last_n", blob, no_reader) == ("offload", None)
    assert run("policy", blob, no_reader, policy="least_recently_selected") == ("offload", None)
    assert run("cold_page", blob, no_reader) == ("cold_page", COLD_PAGE_BLOB)  # no gpu.lo asked: reasons unused
    # The format has no GPU reader although the deployment gave no other reason.
    assert run("no_requant_cold_page", blob) == ("cold_page", COLD_PAGE_BLOB)
    assert run("first_last_n", blob) == ("offload", None)
    # A deployment reason on a family that has a reader (an attention backend that reads level 0 only).
    assert run("no_requant_cold_page", records, ("backend",)) == ("cold_page", "records")
    assert run("first_last_n", records, ("backend",)) == ("offload", None)
    # Any mode with a low-precision level, no low format (none declared, or declared and not for this
    # deployment): the same hardware levels, all high.
    for model in (nothing, refused):
        for mode in ("cold_page", "no_requant_cold_page", "first_last_n"):
            assert run(mode, model, no_reader) == ("offload", None)
    narrowed = effective_settings(LevelMixSettings(mode="cold_page"), refused)
    assert narrowed.changed and "already NVFP4" in narrowed.describe() and not narrowed.has_low_level
    # A named format: taken when declared; a name nobody declares is the user's error, as before.
    both = ModelDeclaration("Both", (LowFormat(COLD_PAGE_BLOB), LowFormat(RAW_FORMAT)))
    assert run("cold_page", both) == ("cold_page", COLD_PAGE_BLOB)
    assert run("cold_page", both, low_format=RAW_FORMAT) == ("cold_page", RAW_FORMAT)
    with pytest.raises(ValueError, match="'nope' is not a registered low-precision format"):
        run("cold_page", blob, low_format="nope")
    assert run("cold_page", refused, low_format=COLD_PAGE_BLOB) == ("offload", None)
    # no_requant_cold_page narrowed to cold_page keeps the user's routes that do not go through gpu.lo.
    narrowed = effective_settings(
        LevelMixSettings(
            mode="no_requant_cold_page",
            lo_fraction={"gpu": 0.4},
            pressure_order={"gpu.hi": ("gpu.lo", "host.lo"), "gpu.lo": ("host.lo",)},
        ),
        blob,
        no_reader,
    )
    assert narrowed.settings.mode == "cold_page" and dict(narrowed.settings.pressure_order) == {"gpu.hi": ("host.lo",)}
    assert not narrowed.has_gpu_lo and narrowed.has_low_level and narrowed.requested_mode == "no_requant_cold_page"


class _OwnAttentionManager(KVCacheManagerV2):
    """A model family that brings attention code of its own on top of the base manager: it has not said (in its
    own body: ``level_mix_attention_enters_staging``) that its attention runs inside main's staging context,
    so it has no reader for a low-precision GPU level: a method that asks for one is inactive (the levels below
    the GPU hold high precision) and nothing is refused."""


def _manager_classes():
    from tensorrt_llm._torch.attention.backends.fp4_mla.cache_manager import Fp4MlaKVCacheManagerV2
    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheManager
    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.cache_manager import DeepseekV4CacheManager
    from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2
    from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.cache_manager import MiniMaxM3KVCacheManagerV2
    from tensorrt_llm._torch.attention.backends.sparse.rocket.cache_manager import RocketKVCacheManagerV2
    from tensorrt_llm._torch.modeling_v2.models.inkling2.inkling_2_small_nvfp4__sm_103__tep4.cache import (
        Inkling2KVCacheManager,
    )
    from tensorrt_llm._torch.attention.backends.sparse.glm_kpool.cache_manager import Glm5NextCacheManager
    from tensorrt_llm._torch.modules.fla.cache_manager import Qwen35HybridCacheManager
    from tensorrt_llm._torch.modules.kimi_kda.cache_manager import KimiK3HybridCacheManager
    from tensorrt_llm._torch.modules.mamba.cache_manager import NemotronHybridCacheManager
    from tensorrt_llm._torch.modules.qwen4_exp.cache_manager import Qwen4ExpHybridCacheManager

    return SimpleNamespace(
        dense=KVCacheManagerV2, dsa=DSACacheManagerV2, dsv4=DeepseekV4CacheManager, fp4_mla=Fp4MlaKVCacheManagerV2,
        csa2=CSA2CacheManager, rocket=RocketKVCacheManagerV2, inkling2=Inkling2KVCacheManager,
        minimax_m3=MiniMaxM3KVCacheManagerV2, nemotron=NemotronHybridCacheManager, qwen35=Qwen35HybridCacheManager,
        qwen4exp=Qwen4ExpHybridCacheManager, kimi_k3=KimiK3HybridCacheManager, glm5next=Glm5NextCacheManager,
        own_attention=_OwnAttentionManager,
    )


@pytest.mark.skipif(not is_sm_100f(), reason="main's NVFP4 cold-page codec is declared on the SM100 family only")
def test_the_mode_each_manager_class_runs():
    """What each manager class declares, and the mode it runs for each requested mode."""
    classes = _manager_classes()

    def run(cls, mode, facts, **fields):
        result = wiring.effective_level_mix(LevelMixSettings(mode=mode, **fields), cls, facts)
        return result.mode, result.low_format

    trtllm = dict(attn_backend="TRTLLM")
    # The two record families: unchanged for an FP8 level 0.
    for cls, records in ((classes.dsa, "fp8rope"), (classes.dsv4, "dsv4_records")):
        for mode in ("cold_page", "no_requant_cold_page", "first_last_n"):
            assert run(cls, mode, _facts(**trtllm)) == (mode, records), (cls.__name__, mode)
        # The family's records, and main's cold-page page BY NAME: host and disk levels only, never taken by
        # "auto" (main's cold-page compression configured alone runs as the cold-page method with main's codec).
        declared, mains_page, *lossless = cls.level_mix_low_formats(_facts())
        assert (mains_page.name, mains_page.by_name) == (COLD_PAGE_BLOB, True)
        # The DSA class also has the lossless format, by name, read by its gather (LevelMixRawRead).
        assert [(fmt.name, fmt.readers, fmt.by_name) for fmt in lossless] == (
            [(RAW_FORMAT, frozenset({"convert"}), True)] if cls is classes.dsa else []
        )
        assert declared.name == records and declared.readers == wiring.RECORD_READERS
        assert declared.provider == "LevelMixRecordCodecProvider"
        provider = cls.create_level_mix_codec_provider(records, None, None)
        assert type(provider).__name__ == "LevelMixRecordCodecProvider"
        # A BF16 level 0 has no record format: main's cold-page pages on host and disk, no low GPU level.
        bf16 = _facts(DataType.BF16, **trtllm)
        assert run(cls, "cold_page", bf16) == ("cold_page", COLD_PAGE_BLOB)
        assert run(cls, "no_requant_cold_page", bf16) == ("cold_page", COLD_PAGE_BLOB)
        assert run(cls, "first_last_n", bf16) == ("offload", None)
        # NVFP4 and the inline-scale layout: high-precision levels only.
        for facts in (_facts(DataType.NVFP4, **trtllm),
                      _facts(kv_cache_config=SimpleNamespace(dtype="fp8_ds_mla"), **trtllm)):
            for mode in ("cold_page", "no_requant_cold_page", "first_last_n"):
                assert run(cls, mode, facts) == ("offload", None), (cls.__name__, mode)
        # An attention backend that reads level 0 only, a separate draft manager, a policy without block reuse.
        # The DSA family's Python backend reads both GPU levels (test_level_mix_sparse_paths.py);
        # DeepSeek-V4 has no such backend.
        vanilla = cls is classes.dsa
        assert run(cls, "first_last_n", _facts(attn_backend="VANILLA")) == (
            ("first_last_n", records) if vanilla else ("offload", None)
        )
        assert run(cls, "no_requant_cold_page", _facts(attn_backend="VANILLA")) == (
            ("no_requant_cold_page", records) if vanilla else ("cold_page", records)
        )
        # A separate draft KV cache manager is no reason (the draft forward reads one GPU level as on main).
        assert run(cls, "first_last_n", _facts(separate_draft_kv=True, **trtllm)) == ("first_last_n", records)
        # A Modeling V2 target runs model-private attention code.
        assert run(cls, "first_last_n", _facts(modeling_v2_target=True, **trtllm)) == ("offload", None)
        assert run(cls, "cold_page", _facts(modeling_v2_target=True, **trtllm)) == ("cold_page", records)
        no_reuse = _facts(kv_cache_config=SimpleNamespace(dtype="auto", enable_block_reuse=False), **trtllm)
        assert run(cls, "first_last_n", no_reuse) == ("offload", None)
        assert run(cls, "no_requant_cold_page", no_reuse) == ("no_requant_cold_page", records)
    # A plain KV cache (the base manager class: dense K / V, dense MLA): its attention runs inside main's
    # staging context, so the staging reader reads a low-precision GPU level through the default connection.
    dense = classes.dense
    for dtype in (DataType.FP8, DataType.BF16, DataType.HALF):
        facts = _facts(dtype, **trtllm)
        # Without a low GPU level ``auto`` stays main's cold-page pages; with one it is the row records.
        assert run(dense, "cold_page", facts) == ("cold_page", COLD_PAGE_BLOB), dtype
        assert run(dense, "no_requant_cold_page", facts) == ("no_requant_cold_page", wiring.NVFP4_ROWS)
        assert run(dense, "first_last_n", facts) == ("first_last_n", wiring.NVFP4_ROWS)
        assert run(dense, "cold_page", facts, low_format=RAW_FORMAT) == ("cold_page", RAW_FORMAT)
        assert run(dense, "first_last_n", facts, low_format=RAW_FORMAT) == ("first_last_n", RAW_FORMAT)
        assert run(dense, "cold_page", facts, low_format=wiring.NVFP4_ROWS) == ("cold_page", wiring.NVFP4_ROWS)
        assert run(dense, "first_last_n", facts, low_format=wiring.NVFP4_ROWS) == ("first_last_n", wiring.NVFP4_ROWS)
    formats = {fmt.name: fmt for fmt in dense.level_mix_low_formats(_facts())}
    assert list(formats) == [wiring.NVFP4_ROWS, COLD_PAGE_BLOB, RAW_FORMAT]
    # Connection names only: the default connection (the staging is the reader's kind, not a connection).
    assert formats[wiring.NVFP4_ROWS].readers == formats[RAW_FORMAT].readers == frozenset({"convert"})
    assert not formats[COLD_PAGE_BLOB].readers and formats[RAW_FORMAT].by_name
    assert not formats[wiring.NVFP4_ROWS].by_name and formats[wiring.NVFP4_ROWS].auto_needs_gpu_lo
    assert dense.level_mix_gpu_lo_unsupported_reasons(_facts(**trtllm)) == []
    # A level-0 dtype without a lower-precision row format: the declaration of a class without a reader.
    (blob, rows) = dense.level_mix_low_formats(_facts(DataType.NVFP4))
    assert (blob.name, rows.name) == (COLD_PAGE_BLOB, wiring.NVFP4_ROWS) and not blob.readers and not rows.readers
    assert rows.by_name and rows.unsupported_reason
    assert formats[wiring.NVFP4_ROWS].unsupported_reason is None
    by_name = {fmt.name: fmt for fmt in dense.level_mix_low_formats(_facts(head_dims=(40,)))}
    assert by_name[wiring.NVFP4_ROWS].unsupported_reason
    # What the default connection of dense attention does not serve: the method is inactive (the levels below
    # the GPU hold high precision), nothing is refused.
    for reason, facts in (
        ("VANILLA attention backend", _facts(attn_backend="VANILLA")),
        ("separate draft KV cache manager", _facts(separate_draft_kv=True, **trtllm)),
        ("read another layer's KV", _facts(num_kv_shared_layers=4, **trtllm)),
        ("HELIX", _facts(cp_helix=True, **trtllm)),
        ("sparse attention", _facts(sparse_attention_config=SimpleNamespace(algorithm="rocket"), **trtllm)),
        ("Blackwell", _facts(sm_version=90, **trtllm)),
        ("not a multiple of 16", _facts(head_dims=(64, 40), **trtllm)),
    ):
        assert run(dense, "first_last_n", facts) == ("offload", None), reason
        assert any(reason in why for why in dense.level_mix_gpu_lo_unsupported_reasons(facts)), reason
    # What main's cold-page codec does not take stays as it was for a mode WITHOUT a low GPU level: the row
    # records are not taken by ``auto`` there (a format of the GPU reader), so the levels are high.
    for facts in (_facts(DataType.NVFP4), _facts(cp_helix=True), _facts(mixed_layer_dtypes=True),
                  _facts(DataType.FLOAT), _facts(head_dims=(64, 40)), _facts(kv_buffers=258)):
        assert run(dense, "cold_page", facts) == ("offload", None), facts
        assert run(dense, "cold_page", facts, low_format=RAW_FORMAT) == ("cold_page", RAW_FORMAT)
    # More than 256 buffers in a layer group: main's cold-page codec does not take them, the row records do.
    assert run(dense, "first_last_n", _facts(kv_buffers=258, **trtllm)) == ("first_last_n", wiring.NVFP4_ROWS)
    # The hybrid / MiniMax-M3 families: main's cold-page pages, no reader: each says in ONE place (its class
    # attribute level_mix_attention_enters_staging, not inherited) whether its attention enters the staging.
    # (Kimi K3's class does and reads a low-precision GPU level through the staging: test_level_mix_kimi_k3.py.)
    for cls in (classes.nemotron, classes.qwen35, classes.minimax_m3, classes.qwen4exp, classes.glm5next,
                classes.own_attention):
        for dtype in (DataType.FP8, DataType.BF16, DataType.HALF):
            facts = _facts(dtype, **trtllm)
            assert run(cls, "cold_page", facts) == ("cold_page", COLD_PAGE_BLOB), (cls.__name__, dtype)
            assert run(cls, "no_requant_cold_page", facts) == ("cold_page", COLD_PAGE_BLOB)
            assert run(cls, "first_last_n", facts) == ("offload", None)
            assert run(cls, "cold_page", facts, low_format=RAW_FORMAT) == ("cold_page", RAW_FORMAT)
            # The row records of the dense staging reader, by name; no GPU reader for them in this class.
            assert run(cls, "cold_page", facts, low_format=wiring.NVFP4_ROWS) == ("cold_page", wiring.NVFP4_ROWS)
            assert run(cls, "first_last_n", facts, low_format=wiring.NVFP4_ROWS) == ("offload", None)
        (blob, rows) = cls.level_mix_low_formats(_facts())
        assert (blob.name, rows.name) == (COLD_PAGE_BLOB, wiring.NVFP4_ROWS) and not blob.readers and not rows.readers
        assert rows.by_name and not blob.by_name  # auto never takes the rows, also when the blob cannot serve
        assert cls.level_mix_low_formats(_facts(DataType.NVFP4))[1].unsupported_reason
        assert cls.level_mix_low_formats(_facts(head_dims=(40,)))[1].unsupported_reason
        # What main's cold-page codec does not take: an NVFP4 or FP32 cache, HELIX, layer specs of several
        # dtypes, a head dim that is not a multiple of 16, more than 256 buffers in a layer group.
        for facts in (_facts(DataType.NVFP4), _facts(cp_helix=True), _facts(mixed_layer_dtypes=True),
                      _facts(DataType.FLOAT), _facts(head_dims=(64, 40)), _facts(kv_buffers=258)):
            assert run(cls, "cold_page", facts) == ("offload", None), (cls.__name__, facts)
            # The lossless format needs no codec of the family: it serves any layout.
            assert run(cls, "cold_page", facts, low_format=RAW_FORMAT) == ("cold_page", RAW_FORMAT)
        (reason,) = cls.level_mix_gpu_lo_unsupported_reasons(_facts())
        assert "has no reader for a low-precision GPU level" in reason
    # Families without a low-precision format.
    for cls in (classes.fp4_mla, classes.csa2, classes.rocket, classes.inkling2):
        assert cls.level_mix_low_formats(_facts()) == ()
        for mode in ("cold_page", "no_requant_cold_page", "first_last_n"):
            assert run(cls, mode, _facts()) == ("offload", None), (cls.__name__, mode)
        assert cls.create_level_mix_codec_provider(None, None, None) is None
    # The provider of each generic format.
    assert type(KVCacheManagerV2.create_level_mix_codec_provider(RAW_FORMAT, None, None)).__name__ == (
        "LevelMixRawCodecProvider"
    )
    assert type(KVCacheManagerV2.create_level_mix_codec_provider(wiring.NVFP4_ROWS, None, None)).__name__ == (
        "LevelMixRowCodecProvider"
    )
    with pytest.raises(ValueError, match="has no codec for the low-precision format 'fp8rope'"):
        KVCacheManagerV2.create_level_mix_codec_provider("fp8rope", None, None)


def test_the_switch_holds_the_mode_that_runs(monkeypatch, warnings):
    """After the rewrite the process-wide variable spells the mode that runs: the modules that read only the
    variable take "a low GPU level exists" from it. One warning says why; the next executor starts fresh."""
    apply, narrow = level_mix_switch.apply_level_mix_config, level_mix_switch.export_effective_setting
    config = KvCacheConfig(max_tokens=4096, host_cache_size=64 << 20, level_mix=dict(FIRST_LAST_N))
    # From a configuration.
    apply(config, reset=True)
    assert os.environ[ENV] == "first_last_n:64:64" and level_mix_switch.low_gpu_level_requested()
    assert level_mix_switch.policy_moves_blocks()
    narrow("cold_page_host")
    assert os.environ[ENV] == "cold_page_host" and level_mix_switch.switch_is_from_config()
    assert not level_mix_switch.low_gpu_level_requested() and not level_mix_switch.policy_moves_blocks()
    narrow("")
    assert ENV not in os.environ and not level_mix_switch.level_mix_enabled()
    # The user's variable: replaced for this executor, back for the next one.
    monkeypatch.setenv(ENV, "first_last_n:8:8")
    narrow("cold_page_host")
    assert os.environ[ENV] == "cold_page_host" and not level_mix_switch.switch_is_from_config()
    narrow("")
    assert os.environ[ENV] == "off" and not level_mix_switch.level_mix_enabled()
    apply(None, reset=True)
    assert os.environ[ENV] == "first_last_n:8:8"
    monkeypatch.delenv(ENV)

    # The executor's call for a family without a reader (MiniMax-M3: its modules call the backend outside
    # main's staging context, and its class has not declared otherwise): first_last_n runs with
    # high-precision levels only. (A plain KV cache reads the low GPU level through the staging now.)
    no_reader = _manager_classes().minimax_m3
    apply(config, reset=True)
    facts = _facts(attn_backend="TRTLLM", kv_cache_config=config)
    effective = wiring.export_effective_level_mix(config, no_reader, facts)
    assert (effective.requested_mode, effective.mode, effective.low_format) == ("first_last_n", "offload", None)
    assert ENV not in os.environ and level_mix_switch.deployment_facts() is facts
    assert len(warnings) == 1 and "has no reader for a low-precision GPU level" in warnings[0]
    assert "kv_cache_config.level_mix.mode='first_last_n'" in warnings[0] and no_reader.__name__ in warnings[0]
    assert "level_mix_attention_enters_staging" in warnings[0]  # the one place a family says it
    # Asked again for the same executor (the estimation build, the real build): no second warning.
    wiring.export_effective_level_mix(config, no_reader, facts)
    assert len(warnings) == 1
    # A plain KV cache: the mode runs as asked, with the row records of the staging reader; nothing is warned.
    apply(config, reset=True)
    effective = wiring.export_effective_level_mix(config, KVCacheManagerV2, facts)
    assert (effective.mode, effective.low_format) == ("first_last_n", wiring.NVFP4_ROWS)
    assert os.environ[ENV] == "first_last_n:64:64" and len(warnings) == 1
    apply(config, reset=True)
    wiring.export_effective_level_mix(config, no_reader, facts)
    assert ENV not in os.environ
    # A separate draft manager exports its configuration like every manager (the requested spelling is back in
    # the variable) and keeps one GPU level without deciding a mode: the decided "off" must be back afterwards,
    # or the read-path modules would see a low GPU level the target manager does not have.
    draft = SimpleNamespace(is_draft=True)
    apply(config)
    assert os.environ[ENV] == "first_last_n:64:64"
    assert wiring.resolve_level_mix(
        draft, config, None, is_disagg=False, enable_locality_domains=False, has_kv_connector=False
    ) is None
    assert ENV not in os.environ
    # ... but a mode that runs as asked stays: a draft manager next to a GLM-5.2-like target changes nothing.
    classes = _manager_classes()
    apply(None, reset=True)
    wiring.export_effective_level_mix(config, classes.dsa, facts)
    assert os.environ[ENV] == "first_last_n:64:64"
    assert wiring.resolve_level_mix(
        draft, config, None, is_disagg=False, enable_locality_domains=False, has_kv_connector=False
    ) is None
    assert os.environ[ENV] == "first_last_n:64:64"
    apply(None, reset=True)
    assert level_mix_switch.deployment_facts() is None

    # kv_cache_compression_config: taken when the family's low-precision format is main's cold-page page.
    cold = KvCacheConfig(max_tokens=4096, host_cache_size=64 << 20, level_mix={"mode": "cold_page"})
    compression = SimpleNamespace(algorithm="quantization_for_cold_page")
    if is_sm_100f():
        effective = wiring.export_effective_level_mix(
            cold, KVCacheManagerV2, _facts(kv_cache_config=cold, compression_config=compression)
        )
        assert (effective.mode, effective.low_format) == ("cold_page", COLD_PAGE_BLOB)
        assert os.environ[ENV] == "cold_page_host"
        apply(None, reset=True)
    classes = _manager_classes()
    for cls, text in ((classes.dsa, "hold the 'fp8rope' format"), (classes.fp4_mla, "high-precision levels only")):
        with pytest.raises(ValueError, match="cannot be combined with kv_cache_compression_config") as refusal:
            wiring.export_effective_level_mix(
                cold, cls, _facts(kv_cache_config=cold, compression_config=compression, attn_backend="TRTLLM")
            )
        assert text in str(refusal.value)
        apply(None, reset=True)


def test_arguments_leave_the_family_questions_to_the_manager():
    """At argument validation the family is not known: main's cold-page compression config and any attention
    backend are accepted together with level_mix; another compression algorithm and beam search are not."""
    from tensorrt_llm.llmapi.llm_args import (
        ColdPageQuantizationCompressionConfig,
        TorchLlmArgs,
        TriAttentionKvCacheCompressionConfig,
    )

    def args(level_mix, block_reuse=True, **fields):
        kv = KvCacheConfig(
            max_tokens=4096, host_cache_size=64 << 20, level_mix=level_mix, enable_block_reuse=block_reuse
        )
        return TorchLlmArgs(model="/tmp/dummy_model", kv_cache_config=kv, **fields)

    for mode in ("cold_page", "no_requant_cold_page", "first_last_n"):
        accepted = args({"mode": mode}, kv_cache_compression_config=ColdPageQuantizationCompressionConfig())
        assert accepted.kv_cache_compression_config.algorithm == "quantization_for_cold_page"
        assert args({"mode": mode}, attn_backend="VANILLA").attn_backend == "VANILLA"
    # (Built without validation: the algorithm's own fields are not the subject here.)
    other = TriAttentionKvCacheCompressionConfig.model_construct(algorithm="triattention")
    with pytest.raises(ValueError, match="cannot be combined with.*algorithm='triattention'"):
        args({"mode": "cold_page"}, block_reuse=False, kv_cache_compression_config=other)
    with pytest.raises(ValueError, match="requires single-beam execution"):
        args({"mode": "first_last_n"}, max_beam_width=2)
    assert args({"mode": "cold_page"}, max_beam_width=2).max_beam_width == 2


# ---- real managers (GPU) -------------------------------------------------------------------------------------------


def _engine(pretrained_config=None):
    """What the cold-page codec factory reads of a model engine."""
    pretrained_config = pretrained_config or SimpleNamespace(model_type="plain", architectures=[])
    return SimpleNamespace(
        mapping=SimpleNamespace(has_cp_helix=lambda: False),
        spec_config=None,
        model=SimpleNamespace(model_config=SimpleNamespace(pretrained_config=pretrained_config, quant_config=None)),
    )


def _kv(level_mix=None, max_tokens=2048, host_bytes=64 << 20, **fields):
    fields.setdefault("enable_block_reuse", True)
    return KvCacheConfig(max_tokens=max_tokens, host_cache_size=host_bytes, level_mix=level_mix, **fields)


def _dense_options(kv_cache_config, dtype=DataType.FP8, **overrides):
    options = dict(
        kv_cache_config=kv_cache_config,
        kv_cache_type=CacheType.SELF,
        num_layers=2,
        num_kv_heads=2,
        head_dim=64,
        tokens_per_block=BLOCK,
        max_seq_len=1024,
        max_batch_size=2,
        mapping=Mapping(),
        dtype=dtype,
        enable_stats=True,
    )
    options.update(overrides)
    return options


def _build_dense(kv_cache_config, provider, **overrides):
    return KVCacheManagerV2(**_dense_options(kv_cache_config, cold_page_codec_provider=provider, **overrides))


def _build_own_attention(kv_cache_config, provider, **overrides):
    """The dense layout on a subclass that has not declared that its attention enters main's staging context."""
    return _OwnAttentionManager(**_dense_options(kv_cache_config, cold_page_codec_provider=provider, **overrides))


def _build_own_attention_window(kv_cache_config, provider, **overrides):
    """The same subclass with two sliding-window layers and two full-history layers."""
    kv_cache_config = kv_cache_config.model_copy(update={"max_attention_window": [64, 1024, 64, 1024]})
    return _build_own_attention(kv_cache_config, provider, num_layers=4, **overrides)


def _build_dense_window(kv_cache_config, provider, **overrides):
    """Two layers with a 64-token sliding window, two with the full history (the Gemma 3 / GPT-OSS shape)."""
    kv_cache_config = kv_cache_config.model_copy(update={"max_attention_window": [64, 1024, 64, 1024]})
    return _build_dense(kv_cache_config, provider, num_layers=4, **overrides)


def _build_dense_geometry(kv_cache_config, provider, **overrides):
    """Per-layer KV geometry (the Gemma 4 shape): window layers with another head count and head dim."""
    kv_cache_config = kv_cache_config.model_copy(update={"max_attention_window": [64, 1024, 64, 1024]})
    return _build_dense(
        kv_cache_config, provider, num_layers=4, num_kv_heads=[1, 2, 1, 2], head_dim=[32, 64, 32, 64], **overrides
    )


def _build_dense_mla(kv_cache_config, provider, **overrides):
    """The dense MLA latent of DeepSeek-V3 / R1: key only, one head of 512 + 64."""
    return _build_dense(
        kv_cache_config, provider, kv_cache_type=CacheType.SELFKONLY, num_kv_heads=1, head_dim=576, **overrides
    )


def _build_hybrid(manager_cls_name):
    def build(kv_cache_config, provider, dtype=DataType.HALF, **overrides):
        import test_mamba_cache_manager as hybrid

        cls = getattr(_manager_classes(), manager_cls_name)
        return hybrid._build_v2_hybrid_with_mamba_layer(
            kv_cache_config=kv_cache_config,
            cold_page_codec_provider=provider,
            model_manager_cls=cls,
            conv_state_layout="q_k_v" if manager_cls_name in ("qwen35", "qwen4exp") else "x_b_c",
            num_mamba_layers=2,
            num_attention_layers=2,
            dtype=dtype,
            enable_stats=True,
            **overrides,
        )

    return build


def _build_minimax_m3(kv_cache_config, provider, dtype=DataType.FP8, **overrides):
    from tensorrt_llm.llmapi.llm_args import MiniMaxM3SparseAttentionConfig

    return _manager_classes().minimax_m3(
        kv_cache_config,
        CacheType.SELF,
        num_layers=4,
        num_kv_heads=[2, 2, 2, 2],
        head_dim=128,
        tokens_per_block=128,
        max_seq_len=1024,
        max_batch_size=2,
        max_num_tokens=1024,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        dtype=dtype,
        vocab_size=16,
        sparse_attention_config=MiniMaxM3SparseAttentionConfig(implementation="msa", indexer_kv_dtype="fp8"),
        cold_page_codec_provider=provider,
        enable_stats=True,
        **overrides,
    )


def _build_csa2(kv_cache_config, provider, dtype=DataType.BF16, **overrides):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2Layout

    # The DeepSeek-V4.1 attention layout (as tests/unittest/_torch/attention/sparse/csa2/test_page_turnover.py).
    layout = CSA2Layout(
        (0, 0) + (2,) * 18 + (1,) * 20,
        (2, 8, 14, 20),
        (2, 8, 14, 20, 24, 28, 32, 36),
        candidate_source_layer_id=20,
    )
    return _manager_classes().csa2(
        kv_cache_config,
        CacheType.SELFKONLY,
        num_layers=40,
        tokens_per_block=128,
        max_seq_len=2048,
        max_batch_size=2,
        max_num_tokens=1024,
        mapping=Mapping(),
        dtype=dtype,
        vocab_size=129280,
        layout=layout,
        cold_page_codec_provider=provider,
        enable_stats=True,
        **overrides,
    )


def _build_fp4_mla(kv_cache_config, provider, dtype=DataType.NVFP4, **overrides):
    return _manager_classes().fp4_mla(
        kv_cache_config.model_copy(update={"dtype": "nvfp4"}),
        CacheType.SELFKONLY,
        num_layers=1,
        num_kv_heads=1,
        head_dim=576,
        tokens_per_block=128,
        max_seq_len=1024,
        max_batch_size=2,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=dtype,
        max_num_tokens=1024,
        pretrained_config=SimpleNamespace(kv_lora_rank=512),
        cold_page_codec_provider=provider,
        enable_stats=True,
        **overrides,
    )


def _build_rocket(kv_cache_config, provider, dtype=DataType.HALF, **overrides):
    from tensorrt_llm.llmapi import RocketSparseAttentionConfig

    return _manager_classes().rocket(
        kv_cache_config.model_copy(update={"enable_block_reuse": False}),
        CacheType.SELF,
        num_layers=2,
        num_kv_heads=2,
        head_dim=64,
        tokens_per_block=BLOCK,
        max_seq_len=1024,
        max_batch_size=2,
        mapping=Mapping(),
        dtype=dtype,
        sparse_attention_config=RocketSparseAttentionConfig(page_size=4),
        cold_page_codec_provider=provider,
        enable_stats=True,
        **overrides,
    )


def _build_dsa(kv_cache_config, provider, dtype=DataType.FP8, **overrides):
    from test_level_mix_capacity import _dsa_manager

    return _dsa_manager(kv_cache_config=kv_cache_config, cold_page_codec_provider=provider, dtype=dtype, **overrides)


# name -> (builder, manager class attribute of _manager_classes(), level-0 dtype, what the family stores below
# the GPU in a mode with a low-precision level: "records" (its own record format and a reader), "rows" (the
# dense staging reader: main's cold-page pages without a low GPU level, the NVFP4 row records with one), "blob"
# (main's cold-page pages, no reader), "none" (no low-precision format: high-precision levels only))
FAMILIES = {
    "dense_fp8": (_build_dense, "dense", DataType.FP8, "rows"),
    "dense_bf16": (_build_dense, "dense", DataType.BF16, "rows"),
    "dense_fp16": (_build_dense, "dense", DataType.HALF, "rows"),
    "dense_window": (_build_dense_window, "dense", DataType.FP8, "rows"),
    "dense_per_layer_geometry": (_build_dense_geometry, "dense", DataType.BF16, "rows"),
    "dense_mla_576": (_build_dense_mla, "dense", DataType.FP8, "rows"),
    # A family without a reader: a subclass that has not declared that its attention enters the staging context.
    "dense_own_attention": (_build_own_attention, "own_attention", DataType.FP8, "blob"),
    "dense_own_attention_window": (_build_own_attention_window, "own_attention", DataType.FP8, "blob"),
    "hybrid_nemotron": (_build_hybrid("nemotron"), "nemotron", DataType.HALF, "blob"),
    "hybrid_qwen35": (_build_hybrid("qwen35"), "qwen35", DataType.HALF, "blob"),
    # The hybrid helper's shape (dense K/V attention layers + recurrent-state layers) on the manager classes of
    # Qwen4-Exp, Kimi K3 and GLM-5.3-Flash (the last adds an index_key buffer, which main's codec copies).
    "hybrid_qwen4exp": (_build_hybrid("qwen4exp"), "qwen4exp", DataType.HALF, "blob"),
    # Kimi K3's class is built with its real layer layout, in every mode, in test_level_mix_kimi_k3.py (it reads
    # a low-precision GPU level now, so the "blob only" expectations of this table no longer hold for it).
    "hybrid_glm5next": (_build_hybrid("glm5next"), "glm5next", DataType.HALF, "blob"),
    "minimax_m3": (_build_minimax_m3, "minimax_m3", DataType.FP8, "blob"),
    "csa2": (_build_csa2, "csa2", DataType.BF16, "none"),
    "fp4_mla": (_build_fp4_mla, "fp4_mla", DataType.NVFP4, "none"),
    "rocketkv": (_build_rocket, "rocket", DataType.HALF, "none"),
    "dsa_fp8": (_build_dsa, "dsa", DataType.FP8, "records"),
    "dsa_bf16": (_build_dsa, "dsa", DataType.BF16, "blob"),
}


def _build(family, level_mix, pretrained_config=None, **kv_fields):
    """Build a family's manager the way the executor does: decide the mode of its class and export it, create
    the codec provider the class names, then build the manager."""
    builder, cls_name, dtype, _ = FAMILIES[family]
    cls = getattr(_manager_classes(), cls_name)
    kv_cache_config = _kv(level_mix, **kv_fields)
    if cls_name == "rocket":
        kv_cache_config = kv_cache_config.model_copy(update={"enable_block_reuse": False})
    level_mix_switch.apply_level_mix_config(kv_cache_config, reset=True)
    provider = None
    if level_mix_switch.level_mix_enabled():
        facts = LevelMixFacts(kv_cache_config=kv_cache_config, kv_dtype=dtype, attn_backend="TRTLLM")
        effective = wiring.export_effective_level_mix(kv_cache_config, cls, facts)
        if level_mix_switch.level_mix_enabled():
            provider = cls.create_level_mix_codec_provider(
                effective.low_format, _engine(pretrained_config), kv_cache_config
            )
    return builder(kv_cache_config, provider, dtype=dtype)


def _precisions(manager):
    native = manager.impl
    return [native.cache_precision(CacheLevel(level)) for level in range(len(native.cache_tier_list))]


def _expected(kind, mode, low_format="auto"):
    """(level names, precisions, the mode that runs, the low-precision format) for a family of that kind."""
    high = (("gpu.hi", "host.hi"), [HIGH, HIGH], "offload", None)
    if low_format == RAW_FORMAT and (mode == "cold_page" or kind != "records"):
        return (("gpu.hi", "host.lo"), [HIGH, LOW], "cold_page", RAW_FORMAT) if mode != "first_last_n" else high
    if kind == "none":
        return high
    if kind == "blob":
        return (("gpu.hi", "host.lo"), [HIGH, LOW], "cold_page", COLD_PAGE_BLOB) if mode != "first_last_n" else high
    # A family with a reader: its record format, or (the dense staging reader) main's cold-page pages without
    # a low GPU level and the NVFP4 row records with one.
    low, gpu_low = ("fp8rope", "fp8rope") if kind == "records" else (COLD_PAGE_BLOB, wiring.NVFP4_ROWS)
    return {
        "cold_page": (("gpu.hi", "host.lo"), [HIGH, LOW], "cold_page", low),
        "no_requant_cold_page": (("gpu.hi", "gpu.lo", "host.lo"), [HIGH, LOW, LOW], "no_requant_cold_page", gpu_low),
        "first_last_n": (("gpu.hi", "gpu.lo", "host.hi", "host.lo"), [HIGH, LOW, HIGH, LOW], "first_last_n", gpu_low),
    }[mode]


ROWS = {"mode": "cold_page", "low_format": "nvfp4_rows"}
MODES = {
    "cold_page": {"mode": "cold_page"},
    "no_requant_cold_page": {"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.4},
    "first_last_n": dict(FIRST_LAST_N, gpu_lo_fraction=0.5),
    "cold_page_raw": {"mode": "cold_page", "low_format": RAW_FORMAT},
}


@needs_gpu
@pytest.mark.parametrize("family", list(FAMILIES))
@pytest.mark.parametrize("mode", list(MODES))
def test_every_family_builds_every_mode(family, mode, warnings):
    """Every manager class builds in every mode, with the levels the rewrite says; a narrowed mode logs one
    warning that names the reasons; the level rules of every layer group are there."""
    level_mix = MODES[mode]
    kind = FAMILIES[family][3]
    names, precisions, runs, low_format = _expected(kind, level_mix["mode"], level_mix.get("low_format", "auto"))
    manager = _build(family, level_mix)
    try:
        native = manager.impl
        rules = manager._level_mix_rules
        print(f"{family} / {mode}: {type(manager).__name__} runs {rules['mode']!r} with {rules['levels']}, "
              f"format {rules['low_format']!r}")
        for line in wiring.describe_life_cycle_rules(rules["life_cycles"]):
            print(f"  {line}")
        for line in warnings:
            print(f"  WARNING {line}")
        assert tuple(rules["levels"]) == names
        assert rules["admission"] == f"a request must fit {names[0]} by itself; the policy moves blocks when it can"
        assert _precisions(manager) == precisions
        assert (rules["requested_mode"], rules["mode"], rules["low_format"]) == (level_mix["mode"], runs, low_format)
        effective = manager._level_mix_effective
        assert (effective.mode, effective.low_format) == (runs, low_format)
        narrowed = [line for line in warnings if "runs as mode" in line]
        if runs == level_mix["mode"]:
            assert not narrowed and rules["reasons"] == []
        else:
            # One warning for the executor's decision and the manager's (the same text). The hybrid helper
            # builds a subclass of the model's manager class, so there the manager's is logged under its name.
            assert len(narrowed) == (2 if family.startswith("hybrid") else 1) and rules["reasons"]
            assert f"mode={level_mix['mode']!r}" in narrowed[-1] and type(manager).__name__ in narrowed[-1]
        if runs == "offload":
            # Main's tiers: no level table, no codec, no runtime of the levels, the switch off.
            assert manager._level_mix is None and manager._level_plan is None and manager._level_mix_mover is None
            assert not native.has_level_table and native.read_in_place_level is None
            assert list(manager.kv_cache_manager_py_config.cache_tier_precisions) == []
            assert not level_mix_switch.level_mix_enabled()
        else:
            mover = manager._level_mix_mover
            assert native.has_level_table and mover.level_names == names
            assert manager._level_plan.low_format == low_format
            state = mover.state()
            assert state["levels"] == list(names) and state["layer_group"] in state["layer_groups"]
            if "gpu.lo" in names:
                assert os.environ[ENV] != "cold_page_host" and mover.reader is not None
                # The ONE reader of the manager, with the default connection; a layer with a sliding window
                # (layers 0 and 2 of the windowed layouts) is never read in the low GPU level.
                reader = manager.level_mix_reader
                assert reader is mover.reader and reader.read_mode == "convert" == state["read_taken"]
                assert state["read_kind"] == reader.kind == ("staging" if kind == "rows" else "gather")
                windowed = family in ("dense_window", "dense_per_layer_geometry")
                assert manager.level_mix_layer_has_reader(1 if windowed else 0)
                assert not (windowed and manager.level_mix_layer_has_reader(0))
            else:
                assert os.environ[ENV] == "cold_page_host" and mover.reader is None
                assert native.read_in_place_level is None and not manager.level_mix_layer_has_reader(0)
                assert not hasattr(manager, "level_mix_reader") and "read_kind" not in state
        # One rule row per layer group; every group is read in level 0 and holds pages there.
        groups = len(native.get_life_cycle_pool_group_indices(CacheLevel(0)))
        assert [row["layer_group"] for row in rules["life_cycles"]] == list(range(groups))
        for row in rules["life_cycles"]:
            assert row["read_at"][0] == "gpu.hi" and row["holds"][0]["level"] == "gpu.hi"
            assert row["route"][-1]["to"] == "drop"
    finally:
        manager.shutdown()


@needs_gpu
@pytest.mark.parametrize("mode", list(MODES))
def test_kimi_k3_layout_runs_with_the_hardware_levels(mode, warnings, monkeypatch):
    """Kimi K3's own cache layout (the manager of ``test_mamba_cache_manager``'s Kimi K3 tests: a KDA state
    layer and an FP4 MLA layer on an NVFP4 KV cache), decided as for a Modeling V2 target. Level 0 is NVFP4
    already, so there is no lower format: every mode runs with the hardware levels (main's GPU and host tiers,
    one warning with the reason), and only the lossless ``raw`` format, named by the user, gives it a
    low-precision host level. The level rules of every layer group are there."""
    from tensorrt_llm._torch.attention.backends.fp4_mla import FP4_MLA_ATTENTION_BACKEND_ENV, FP4_MLA_TOKENS_PER_BLOCK
    from tensorrt_llm._torch.kimi_k3_cache_policy import KIMI_K3_FP8_KV_LAYERS_ENV

    monkeypatch.setenv(FP4_MLA_ATTENTION_BACKEND_ENV, "triton")
    monkeypatch.delenv(KIMI_K3_FP8_KV_LAYERS_ENV, raising=False)
    cls = _manager_classes().kimi_k3
    level_mix = MODES[mode]
    names, precisions, runs, low_format = _expected("none", level_mix["mode"], level_mix.get("low_format", "auto"))
    kv_cache_config = _kv(level_mix, max_tokens=1024).model_copy(
        update={"dtype": "nvfp4", "enable_partial_reuse": False}
    )
    level_mix_switch.apply_level_mix_config(kv_cache_config, reset=True)
    facts = LevelMixFacts(
        kv_cache_config=kv_cache_config, kv_dtype=DataType.NVFP4, attn_backend="TRTLLM", modeling_v2_target=True
    )
    effective = wiring.export_effective_level_mix(kv_cache_config, cls, facts)
    assert (effective.mode, effective.low_format) == (runs, low_format)
    provider = None
    if level_mix_switch.level_mix_enabled():
        provider = cls.create_level_mix_codec_provider(effective.low_format, _engine(), kv_cache_config)
    manager = cls(
        mamba_d_state=8,
        mamba_d_conv=4,
        mamba_num_heads=4,
        mamba_n_groups=1,
        mamba_head_dim=8,
        mamba_num_layers=1,
        mamba_layer_mask=[True, False],
        mamba_cache_dtype=torch.float16,
        mamba_ssm_cache_dtype=torch.float16,
        kv_cache_config=kv_cache_config,
        kv_cache_type=CacheType.SELFKONLY,
        num_layers=1,
        num_kv_heads=1,
        head_dim=96,
        tokens_per_block=FP4_MLA_TOKENS_PER_BLOCK,
        max_seq_len=512,
        max_batch_size=2,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        layer_mask=[False, True],
        vocab_size=1024,
        dtype=DataType.NVFP4,
        pretrained_config=SimpleNamespace(num_hidden_layers=2, kv_lora_rank=32, qk_rope_head_dim=64),
        cold_page_codec_provider=provider,
        enable_stats=True,
    )
    try:
        native = manager.impl
        rules = manager._level_mix_rules
        print(f"Kimi K3 layout / {mode}: {type(manager).__name__} runs {rules['mode']!r} with {rules['levels']}, "
              f"format {rules['low_format']!r}")
        for line in wiring.describe_life_cycle_rules(rules["life_cycles"]):
            print(f"  {line}")
        for line in warnings:
            print(f"  WARNING {line}")
        assert tuple(rules["levels"]) == names and _precisions(manager) == precisions
        assert (rules["requested_mode"], rules["mode"], rules["low_format"]) == (level_mix["mode"], runs, low_format)
        narrowed = [line for line in warnings if "runs as mode" in line]
        if runs == level_mix["mode"]:
            assert not narrowed and rules["reasons"] == []
            assert native.has_level_table and manager._level_mix_mover.level_names == names
            assert manager._level_mix_mover.reader is None and native.read_in_place_level is None
        else:
            # The reason of a policy mode is the low GPU level nothing reads (a Modeling V2 target, no reader);
            # the cold-page modes name the format.
            reason = "low-precision GPU level" if level_mix["mode"] == "first_last_n" else "already NVFP4"
            assert len(narrowed) == 1 and reason in narrowed[0] and type(manager).__name__ in narrowed[0]
            assert "Modeling V2" in narrowed[0] or level_mix["mode"] == "cold_page"
            assert manager._level_mix is None and manager._level_plan is None and manager._level_mix_mover is None
            assert not native.has_level_table and not level_mix_switch.level_mix_enabled()
            assert list(manager.kv_cache_manager_py_config.cache_tier_precisions) == []
        groups = len(native.get_life_cycle_pool_group_indices(CacheLevel(0)))
        assert groups >= 2 and [row["layer_group"] for row in rules["life_cycles"]] == list(range(groups))
        # The KDA state and the FP4 MLA pages each have their rules; every layer group is read in level 0 only.
        assert "state" in {row["kind"] for row in rules["life_cycles"]}
        for row in rules["life_cycles"]:
            assert list(row["read_at"]) == ["gpu.hi"] and row["holds"][0]["level"] == "gpu.hi"
            assert row["route"][-1]["to"] == "drop"
        assert manager.get_kv_cache_stats() is not None
    finally:
        manager.shutdown()


@needs_gpu
def test_inkling2_manager_needs_its_model():
    """Inkling 2's manager is not built here: besides the base arguments it needs the model's text config (the
    dimensions of its short-convolution windows, ``InklingDims.from_config``). Its class declaration is checked
    in ``test_the_mode_each_manager_class_runs``; the manager is the plain one otherwise, and block reuse is
    refused, so only pages of suspended requests ever leave the GPU."""
    classes = _manager_classes()
    with pytest.raises((AttributeError, TypeError, ValueError)):
        classes.inkling2(
            **_dense_options(_kv(None, enable_block_reuse=False), dtype=DataType.BF16), pretrained_config=None
        )


# ---- bytes through the levels --------------------------------------------------------------------------------------


def _request(request_id, tokens):
    return LlmRequest(
        request_id=request_id,
        max_new_tokens=1,
        input_tokens=tokens,
        sampling_config=SamplingConfig(1),
        is_streaming=False,
    )


def _prefill(manager, request):
    """Allocate the request's prompt (the reused prefix comes back to the GPU here) the way the executor does."""
    assert manager.prepare_context(request)
    assert manager.resize_context(request, request.prompt_len - request.context_current_position)
    torch.cuda.synchronize()
    return manager.kv_cache_map[request.py_request_id]


def _commit_and_end(manager, request):
    request.move_to_next_context_chunk()
    manager.update_context_resources(SimpleNamespace(context_requests=[request]))
    manager.free_resources(request)


class _Level0:
    """Byte views of the level-0 slots of every pool group, addressed by layer group and slot: the page of a
    block of a layer group is one slot of each pool of its pool group."""

    def __init__(self, manager):
        native = manager.impl
        self.views = {
            int(group.pool_group_index): [
                convert_to_torch_tensor(
                    TensorWrapper(int(pool.base_address), torch.uint8, [int(group.num_slots), int(pool.slot_bytes)])
                )
                for pool in group.pools
            ]
            for group in native.pool_group_descs
        }
        self.pool_group = [int(index) for index in native.get_life_cycle_pool_group_indices(CacheLevel(0))]

    @property
    def layer_groups(self):
        return range(len(self.pool_group))

    def slots(self, cache, layer_group):
        """The level-0 slot of every block of a request for a layer group (negative: no page in level 0)."""
        return [int(slot) for slot in cache.get_base_page_indices(layer_group)][: int(cache.num_blocks)]

    def read(self, layer_group, slot):
        return torch.cat([view[slot] for view in self.views[self.pool_group[layer_group]]]).clone()

    def write(self, layer_group, slot, data):
        offset = 0
        for view in self.views[self.pool_group[layer_group]]:
            view[slot] = data[offset : offset + view.shape[1]]
            offset += view.shape[1]

    def page_bytes(self, layer_group):
        return sum(int(view.shape[1]) for view in self.views[self.pool_group[layer_group]])


def _random_page(num_bytes, dtype, generator):
    """Bytes of finite numbers of the KV dtype (a quantizing codec must not meet NaN or infinity)."""
    if dtype == DataType.FP8:
        magnitude = torch.randint(0, 0x7F, (num_bytes,), generator=generator, dtype=torch.uint8)
        sign = torch.randint(0, 2, (num_bytes,), generator=generator, dtype=torch.uint8) << 7
        return (magnitude | sign).cuda()
    kind = torch.bfloat16 if dtype == DataType.BF16 else torch.float16
    values = torch.randn((num_bytes + 1) // 2, generator=generator).to(kind)
    return values.view(torch.uint8)[:num_bytes].contiguous().cuda()


def _round_trip(manager, dtype, seed=20261202, prompt_blocks=6, max_fillers=400, through_levels=1):
    """One prompt is prefilled with known bytes in every layer group and ended; distinct filler prompts push
    its pages off the GPU (out of the first ``through_levels`` levels); a second request with the same prompt
    brings them back. Returns what was written, what the second request finds in level 0, and what the
    levels counted."""
    native, level0 = manager.impl, _Level0(manager)
    generator = torch.Generator().manual_seed(seed)
    tokens = prompt_blocks * BLOCK if int(manager.tokens_per_block) == BLOCK else prompt_blocks * int(
        manager.tokens_per_block
    )
    prompt = [1000 + token for token in range(tokens)]
    first = _request(1, prompt)
    cache = _prefill(manager, first)
    written = {}
    for group in level0.layer_groups:
        for block, slot in enumerate(level0.slots(cache, group)):
            if slot >= 0:
                data = _random_page(level0.page_bytes(group), dtype, generator)
                level0.write(group, slot, data)
                written[(group, block)] = data
    torch.cuda.synchronize()
    _commit_and_end(manager, first)
    # Push them out: fillers until every pool group of these levels has evicted more pages than it holds.
    fillers = 0
    while fillers < max_fillers:
        if all(_pushed_out(native, level, level0.layer_groups, len(written)) for level in range(through_levels)):
            break
        filler = _request(100 + fillers, [100000 * (fillers + 1) + token for token in range(tokens)])
        _prefill(manager, filler)
        _commit_and_end(manager, filler)
        fillers += 1
    torch.cuda.synchronize()
    before = {str(name): int(pages) for name, pages in native.migration_op_pages().items()}
    below = [
        [(int(stats.total) - int(stats.free)) for stats in native.get_storage_statistics(CacheLevel(level))]
        for level in range(len(native.cache_tier_list))
    ]
    second = _request(2, prompt + [7, 8, 9])
    cache = _prefill(manager, second)
    reused_blocks = int(cache.num_committed_tokens) // int(manager.tokens_per_block)
    by_level = [int(count) for count in cache.cached_tokens_by_level]
    returned = {}
    for group in level0.layer_groups:
        for block, slot in enumerate(level0.slots(cache, group)[:reused_blocks]):
            if slot >= 0:
                returned[(group, block)] = level0.read(group, slot)
    after = {str(name): int(pages) for name, pages in native.migration_op_pages().items()}
    _commit_and_end(manager, second)
    # What the executor reads every iteration when statistics are on (the launcher's result file).
    manager.get_kv_cache_stats()
    manager.get_iteration_stats()
    return SimpleNamespace(
        written=written, returned=returned, fillers=fillers, reused_blocks=reused_blocks, by_level=by_level,
        ops_before=before, ops=after, in_use_before_reuse=below, prompt_blocks=prompt_blocks,
    )


def _pushed_out(native, level, layer_groups, extra):
    """Whether the pool group of each of these layer groups at this level has evicted more pages than it holds
    (so what was written first has left the level)."""
    stats = native.get_storage_statistics(CacheLevel(level))
    pool_groups = native.get_life_cycle_pool_group_indices(CacheLevel(level))
    return all(
        int(stats[pool_groups[group]].evicted_blocks) >= int(stats[pool_groups[group]].total) + extra
        for group in layer_groups
        if native.holds_layer_group(CacheLevel(level), group)
    )


def _report(name, result):
    print(
        f"{name}: {result.fillers} fillers; pages in use per level and pool group before the reuse "
        f"{result.in_use_before_reuse}; reused {result.reused_blocks} of {result.prompt_blocks} blocks, tokens "
        f"by level {result.by_level}; conversions before the reuse {result.ops_before}, after {result.ops}; "
        f"{len(result.written)} pages written, {len(result.returned)} read back"
    )


def _same_bytes(result):
    """Every page the second request got back holds the bytes that were written."""
    wrong = [key for key, data in result.returned.items() if not torch.equal(data, result.written[key])]
    return not wrong and len(result.returned) > 0


@needs_gpu
@pytest.mark.parametrize("family", ["dense_fp8", "dense_bf16", "dense_mla_576", "dense_window"])
def test_cold_page_stores_what_mains_cold_page_compression_stores(family):
    """``mode: cold_page`` on a plain KV cache is main's cold-page compression with a precision list: the same
    codec, the same two levels. With the same data, every block that returns from the host holds the bytes it
    holds on main's own path (``kv_cache_compression_config``, no ``level_mix``), and the conversions are
    counted the same."""
    from tensorrt_llm._torch.pyexecutor._util import create_kv_cache_compression_manager
    from tensorrt_llm.llmapi.llm_args import ColdPageQuantizationCompressionConfig

    builder, _, dtype, _ = FAMILIES[family]
    results = {}
    manager = _build(family, {"mode": "cold_page"}, max_tokens=1024)
    try:
        assert manager._level_plan.low_format == COLD_PAGE_BLOB and manager.impl.has_level_table
        results["level_mix"] = _round_trip(manager, dtype)
    finally:
        manager.shutdown()
    level_mix_switch.apply_level_mix_config(None, reset=True)
    kv_cache_config = _kv(None, max_tokens=1024)
    provider = create_kv_cache_compression_manager(
        ColdPageQuantizationCompressionConfig(), model_engine=_engine(), kv_cache_config=kv_cache_config
    )
    manager = builder(kv_cache_config, provider, dtype=dtype)
    try:
        assert manager._level_mix is None and not manager.impl.has_level_table
        results["main"] = _round_trip(manager, dtype)
    finally:
        manager.shutdown()
    mix, main = results["level_mix"], results["main"]
    _report(f"{family} level_mix cold_page", mix)
    _report(f"{family} main cold-page compression", main)
    assert mix.reused_blocks == main.reused_blocks == mix.prompt_blocks
    assert mix.by_level == main.by_level and mix.by_level[0] == 0  # the whole prompt came back from the host
    assert mix.returned.keys() == main.returned.keys() and len(mix.returned) > 0
    assert all(torch.equal(mix.returned[key], main.returned[key]) for key in mix.returned)
    assert (mix.ops, mix.ops_before, mix.fillers) == (main.ops, main.ops_before, main.fillers)
    assert mix.ops["ENCODE_LOW"] > 0 and mix.ops["DECODE_LOW"] - mix.ops_before["DECODE_LOW"] > 0
    # The codec really converted: what returns is not what was written (NVFP4 of random numbers).
    assert not _same_bytes(mix)


@needs_gpu
@pytest.mark.parametrize("family", ["dense_fp8", "dense_bf16", "dense_window", "dense_mla_576", "hybrid_nemotron"])
def test_cold_page_with_the_row_records_by_name(family):
    """``low_format: nvfp4_rows``: host.lo holds the NVFP4 row records of the dense staging reader's page
    codec (the full-history attention layers are converted; a window layer group and recurrent state are
    stored as they are). In this stage the format has no GPU reader, so it serves host and disk levels."""
    dtype = FAMILIES[family][2]
    manager = _build(family, ROWS, max_tokens=1024)
    try:
        rules = manager._level_mix_rules
        for line in wiring.describe_life_cycle_rules(rules["life_cycles"]):
            print(line)
        assert rules["levels"] == ["gpu.hi", "host.lo"] and rules["low_format"] == wiring.NVFP4_ROWS
        assert _precisions(manager) == [HIGH, LOW] and manager.impl.read_in_place_level is None
        assert type(manager._level_mix_mover).__name__ == "LevelMixMover" and manager._level_mix_mover.reader is None
        full = [row for row in rules["life_cycles"] if row["kind"] == "full history"]
        assert full and all(row["route"][0]["changes_size"] for row in full)
        if family.startswith("hybrid"):
            return  # driven with snapshots in test_hybrid_pages_through_the_levels; here: it builds
        result = _round_trip(manager, dtype)
        _report(f"{family} / cold_page with nvfp4_rows", result)
        assert result.reused_blocks == result.prompt_blocks and result.by_level[0] == 0
        assert result.ops["ENCODE_LOW"] > 0 and result.ops["DECODE_LOW"] > result.ops_before["DECODE_LOW"]
        # Lossy for the converted layer group, byte for byte for a layer group the codec does not own.
        converted = {row["layer_group"] for row in full}
        changed = {key[0] for key, data in result.returned.items() if not torch.equal(data, result.written[key])}
        assert changed == converted, (changed, converted)
    finally:
        manager.shutdown()


@needs_gpu
@pytest.mark.parametrize(
    "family, mode",
    [
        ("dense_own_attention", "first_last_n"),
        ("dense_fp8", "cold_page_raw"),
        ("dense_bf16", "cold_page_raw"),
        ("dense_own_attention_window", "first_last_n"),
        ("dense_window", "cold_page_raw"),
        ("dense_per_layer_geometry", "cold_page_raw"),
        ("dense_mla_576", "cold_page_raw"),
        ("dsa_bf16", "first_last_n"),
        ("dsa_fp8", "cold_page_raw"),
    ],
)
def test_lossless_levels_return_every_byte(family, mode):
    """The high-precision levels (a mode the family runs with high-precision levels only) and the lossless
    ``raw`` low-precision format: every page that leaves the GPU and returns holds the bytes that were
    written, in every layer group, the sliding-window one included."""
    dtype = FAMILIES[family][2]
    manager = _build(family, MODES[mode], max_tokens=1024)
    try:
        rules = manager._level_mix_rules
        result = _round_trip(manager, dtype)
        _report(f"{family} / {mode} ({rules['levels']}, format {rules['low_format']!r})", result)
        assert result.reused_blocks == result.prompt_blocks and result.by_level[0] == 0
        assert _same_bytes(result)
        groups = {group for group, _ in result.returned}
        assert groups == set(range(len(rules["life_cycles"]))), "a layer group returned no page"
        moved = result.ops["DECODE_LOW" if mode == "cold_page_raw" else "DECODE_HIGH"]
        assert moved - result.ops_before["DECODE_LOW" if mode == "cold_page_raw" else "DECODE_HIGH"] > 0
        if mode == "cold_page_raw":
            assert result.ops["ENCODE_LOW"] > 0 and result.ops["ENCODE_HIGH"] == 0
        else:
            assert result.ops["ENCODE_HIGH"] > 0 and result.ops["ENCODE_LOW"] == 0
    finally:
        manager.shutdown()


@needs_gpu
@pytest.mark.parametrize("mode", ["cold_page", "cold_page_raw", "first_last_n"])
def test_pages_reach_the_disk_level_and_return(mode, tmp_path):
    """With a disk cache below a small host cache: ``cold_page`` builds gpu.hi, host.lo, disk.lo; a mode a
    family without a reader runs with high-precision levels only (``first_last_n`` on a subclass that has not
    declared that its attention enters the staging context) builds main's gpu, host, disk. Pages go all the
    way down and come back; with a lossless level every byte is the one written."""
    level_mix = MODES[mode]
    family = "dense_own_attention" if mode == "first_last_n" else "dense_fp8"
    manager = _build(
        family, level_mix, max_tokens=1024, host_bytes=1 << 20, disk_cache_size=256 << 20,
        disk_cache_path=str(tmp_path),
    )
    try:
        rules = manager._level_mix_rules
        low = mode != "first_last_n"
        assert tuple(rules["levels"]) == (("gpu.hi", "host.lo", "disk.lo") if low else ("gpu.hi", "host.hi", "disk.hi"))
        assert _precisions(manager) == ([HIGH, LOW, LOW] if low else [HIGH, HIGH, HIGH])
        result = _round_trip(manager, DataType.FP8, max_fillers=2500, through_levels=2)
        _report(f"{family} / {mode} with a disk ({rules['levels']})", result)
        assert result.reused_blocks == result.prompt_blocks
        assert result.by_level[0] == 0 and result.by_level[2] > 0, "the prompt did not reach the disk level"
        native = manager.impl
        host = native.get_storage_statistics(CacheLevel(1))
        assert sum(int(stats.evicted_blocks) for stats in host) > 0  # host -> disk
        if mode != "cold_page":
            assert _same_bytes(result)
        route = rules["life_cycles"][0]["route"]
        assert [(hop["from"], hop["to"]) for hop in route] == [
            (rules["levels"][0], rules["levels"][1]), (rules["levels"][1], rules["levels"][2]),
            (rules["levels"][2], "drop"),
        ]
    finally:
        manager.shutdown()


# ---- the level rules of every layer group (life cycle) ------------------------------------------------------------


def _rows(manager):
    return {row["layer_group"]: row for row in manager._level_mix_rules["life_cycles"]}


def _hops(entries):
    return [(entry["from"], entry["to"], entry["conversion"]) for entry in entries]


@needs_gpu
def test_rules_of_a_glm52_like_manager():
    """GLM-5.2 (DSA): one full-history layer group. Four levels: read in gpu.hi and gpu.lo; under pressure
    gpu.hi -> host.hi (lossless) and gpu.lo -> host.lo (copy); a page of host.lo returns to gpu.lo by a copy
    and is read there, a page of host.hi returns to gpu.hi."""
    manager = _build("dsa_fp8", MODES["first_last_n"])
    try:
        rules = manager._level_mix_rules
        assert rules["levels"] == ["gpu.hi", "gpu.lo", "host.hi", "host.lo"] and rules["warnings"] == []
        (row,) = rules["life_cycles"]
        assert row["kind"] == "full history" and row["layers"] == [0, 1] and row["reader"]
        assert row["shares_pool_group"] == []
        assert [entry["level"] for entry in row["holds"]] == rules["levels"]
        assert row["read_at"] == ["gpu.hi", "gpu.lo"]
        assert _hops(row["route"]) == [
            ("gpu.hi", "host.hi", "lossless pack"),
            ("gpu.lo", "host.lo", "plain copy"),
            ("host.hi", "drop", "dropped"),
            ("host.lo", "drop", "dropped"),
        ]
        assert _hops(row["returns"]) == [
            ("gpu.lo", "gpu.lo", "read where it is"),
            ("host.hi", "gpu.hi", "lossless unpack"),
            ("host.lo", "gpu.lo", "plain copy"),
        ]
        # The record page is smaller than the FP8 page: the encode is a real conversion.
        sizes = {entry["level"]: entry["page_bytes"] for entry in row["holds"]}
        assert sizes["gpu.lo"] == sizes["host.lo"] < sizes["gpu.hi"]
        text = "\n".join(wiring.describe_life_cycle_rules(rules["life_cycles"]))
        print(text)
        assert "Attention reads it in: gpu.hi, gpu.lo" in text and "host.lo -> gpu.lo (plain copy)" in text
        # A layer group that is read in the low GPU level and that no reader covers would be misread: refused.
        uncovered = wiring.life_cycle_rules(manager, tuple(rules["levels"]), reader_groups=())
        with pytest.raises(RuntimeError, match=r"layer group\(s\) \[0\].*the attached reader does not cover them"):
            wiring.check_life_cycle_rules(manager, uncovered, tuple(rules["levels"]))
    finally:
        manager.shutdown()


@needs_gpu
def test_rules_of_a_deepseek_v4_like_manager(warnings):
    """DeepSeek-V4: the compressed history is read in gpu.lo; the sliding-window caches and the compressor
    state hold no pages there (the default), go gpu.hi -> host and come back to gpu.hi. With the option off
    they hold slots in gpu.lo although nothing reads them there: one warning."""
    from test_level_mix_config import _dsv4_manager

    from tensorrt_llm._torch.kv_cache_compression.level_mix_record_codec import LevelMixRecordCodecProvider

    def build(level_mix, host_bytes):
        kv_cache_config = KvCacheConfig(
            max_tokens=4096, enable_block_reuse=True, event_buffer_max_size=0, host_cache_size=host_bytes,
            level_mix=level_mix,
        )
        return _dsv4_manager(kv_cache_config, LevelMixRecordCodecProvider())

    manager = build({"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.3}, 3 << 30)
    try:
        rules = manager._level_mix_rules
        for line in wiring.describe_life_cycle_rules(rules["life_cycles"]):
            print(line)
        print("warnings:", rules["warnings"])
        assert rules["levels"] == ["gpu.hi", "gpu.lo", "host.lo"]
        rows = _rows(manager)
        history = [row for row in rows.values() if row["read_at"] == ["gpu.hi", "gpu.lo"]]
        others = [row for row in rows.values() if row["read_at"] == ["gpu.hi"]]
        assert len(history) == 1 and len(others) == len(rows) - 1 >= 2
        (history,) = history
        assert history["kind"] == "full history" and history["reader"]
        assert _hops(history["route"]) == [
            ("gpu.hi", "gpu.lo", "encode to low precision"),
            ("gpu.lo", "host.lo", "plain copy"),
            ("host.lo", "drop", "dropped"),
        ]
        assert _hops(history["returns"]) == [
            ("gpu.lo", "gpu.lo", "read where it is"),
            ("host.lo", "gpu.lo", "plain copy"),
        ]
        for row in others:
            assert row["kind"] == "sliding window" and row["window_tokens"] > 0 and not row["reader"]
            assert [entry["level"] for entry in row["holds"]] == ["gpu.hi", "host.lo"]
            # Straight to the host and back to level 0; the codec does not own them, so the bytes are copied.
            assert _hops(row["route"]) == [
                ("gpu.hi", "host.lo", "encode to low precision"),
                ("host.lo", "drop", "dropped"),
            ]
            assert not row["route"][0]["changes_size"]
            assert _hops(row["returns"]) == [("host.lo", "gpu.hi", "decode from low precision")]
        assert not any("never read in the low GPU level" in line for line in rules["warnings"])
    finally:
        manager.shutdown()
    level_mix_switch.apply_level_mix_config(None, reset=True)

    manager = build(
        {"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.3, "gpu_lo_only_read_in_place": False}, 3 << 30
    )
    try:
        rules = manager._level_mix_rules
        (unread,) = [line for line in rules["warnings"] if "never read in the low GPU level" in line]
        print(unread)
        assert "hold slots there" in unread
        assert any(unread in line for line in warnings)
        for row in _rows(manager).values():
            assert [entry["level"] for entry in row["holds"]] == ["gpu.hi", "gpu.lo", "host.lo"]
    finally:
        manager.shutdown()
    level_mix_switch.apply_level_mix_config(None, reset=True)

    # A small host level below a large low GPU level: the sliding-window layer groups, which skip the low
    # GPU level, have far less room below level 0 than the history, so their pages are dropped first.
    manager = build({"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.7}, 8 << 20)
    try:
        rules = manager._level_mix_rules
        print("warnings:", rules["warnings"])
        (early,) = [line for line in rules["warnings"] if "much earlier" in line]
        assert "are dropped from host.lo much earlier" in early and "a block is reused only while" in early
        assert f"layer group {history['layer_group']}" in early
    finally:
        manager.shutdown()


@needs_gpu
@pytest.mark.parametrize("family", ["dense_fp8", "dense_window", "hybrid_nemotron", "hybrid_qwen35"])
def test_rules_of_dense_windowed_and_hybrid_managers(family):
    """A plain KV cache (one full-history layer group), one with sliding-window layers (a layer group per
    window), and a hybrid with recurrent-state layers: in ``cold_page`` every layer group goes gpu.hi -> host.lo
    and back to gpu.hi and is read in gpu.hi only; the codec converts the attention layers and copies the
    state."""
    manager = _build(family, MODES["cold_page"])
    try:
        rules = manager._level_mix_rules
        for line in wiring.describe_life_cycle_rules(rules["life_cycles"]):
            print(line)
        print("warnings:", rules["warnings"])
        assert rules["levels"] == ["gpu.hi", "host.lo"] and rules["low_format"] == COLD_PAGE_BLOB
        rows = _rows(manager)
        kinds = sorted(row["kind"] for row in rows.values())
        if family == "dense_fp8":
            assert kinds == ["full history"]
        elif family == "dense_window":
            assert kinds == ["full history", "sliding window"]
            (window,) = [row for row in rows.values() if row["kind"] == "sliding window"]
            assert window["window_tokens"] == 64 and window["layers"] == [0, 2]
            # The window layers and the full-history layers have the same page bytes (the GPT-OSS shape): the
            # two layer groups share one pool group in level 0, and the cold-page page of both is the same size,
            # so they share one in every low-precision level too (pool groups below level 0 are per precision).
            assert len({row["holds"][0]["pool_group"] for row in rows.values()}) == 1
            for row in rows.values():
                (other,) = [group for group in rows if group != row["layer_group"]]
                assert row["shares_pool_group"] == [
                    {"where": "level 0", "levels": ["gpu.hi"], "with": [other]},
                    {"where": "every low-precision level", "levels": ["host.lo"], "with": [other]},
                ]
            assert "Shares its slots (one pool group) with layer group(s)" in "\n".join(
                wiring.describe_life_cycle_rules(rules["life_cycles"])
            )
        else:
            assert "full history" in kinds and "state" in kinds
        if family != "dense_window":
            assert all(row["shares_pool_group"] == [] for row in rows.values())
        for row in rows.values():
            assert row["read_at"] == ["gpu.hi"] and not row["reader"]
            assert _hops(row["route"]) == [
                ("gpu.hi", "host.lo", "encode to low precision"),
                ("host.lo", "drop", "dropped"),
            ]
            assert _hops(row["returns"]) == [("host.lo", "gpu.hi", "decode from low precision")]
            if row["kind"] == "state":
                assert not row["route"][0]["changes_size"]  # the codec owns attention layers only
            elif row["kind"] == "full history":
                assert row["route"][0]["changes_size"]
        mover = manager._level_mix_mover
        full = [row["layer_group"] for row in rows.values() if row["kind"] == "full history"]
        assert mover.layer_group_id in full and mover.reader_layer_groups == ()
    finally:
        manager.shutdown()


# ---- hybrid managers: recurrent state, snapshot commits, a replay region -----------------------------------------


def _hybrid_manager(level_mix, replay, provider="family", max_tokens=512, host_bytes=512 << 20):
    """A real ``NemotronHybridCacheManager`` (two Mamba2 layers, two attention layers) with block reuse and a
    snapshot at the prompt end; with ``replay`` also MTP replay, whose history is a request region with a
    fixed slot count. ``provider``: "family" = what the executor builds for the class, "main" = main's own
    cold-page compression (no ``level_mix``)."""
    import test_mamba_cache_manager as hybrid

    from tensorrt_llm._torch.pyexecutor._util import create_kv_cache_compression_manager
    from tensorrt_llm.llmapi.llm_args import (
        ColdPageQuantizationCompressionConfig,
        MambaStateConfig,
        MTPDecodingConfig,
    )

    cls = _manager_classes().nemotron
    kv_cache_config = KvCacheConfig(
        max_tokens=max_tokens,
        host_cache_size=host_bytes,
        enable_block_reuse=True,
        level_mix=level_mix,
        mamba_state_config=MambaStateConfig(additional_snapshot_offsets_from_end=[0]),
    )
    level_mix_switch.apply_level_mix_config(kv_cache_config, reset=True)
    codec_provider = None
    if provider == "main":
        codec_provider = create_kv_cache_compression_manager(
            ColdPageQuantizationCompressionConfig(), model_engine=_engine(), kv_cache_config=kv_cache_config
        )
    elif level_mix_switch.level_mix_enabled():
        facts = LevelMixFacts(kv_cache_config=kv_cache_config, kv_dtype=DataType.HALF, attn_backend="TRTLLM")
        effective = wiring.export_effective_level_mix(kv_cache_config, cls, facts)
        if level_mix_switch.level_mix_enabled():
            codec_provider = cls.create_level_mix_codec_provider(effective.low_format, _engine(), kv_cache_config)
    extra = dict(spec_config=MTPDecodingConfig(max_draft_len=2), use_replay_state_update=True) if replay else {}
    return hybrid._build_v2_hybrid_with_mamba_layer(
        kv_cache_config=kv_cache_config,
        cold_page_codec_provider=codec_provider,
        model_manager_cls=cls,
        num_mamba_layers=2,
        num_attention_layers=2,
        # Large recurrent states: the state pool of level 0 holds few snapshots, so they leave the GPU too.
        mamba_num_heads=128,
        enable_stats=True,
        **extra,
    )


def _hybrid_round_trip(manager, max_fillers=400):
    """A prompt with a snapshot at its end is prefilled (recurrent state 3 everywhere, known bytes in the
    attention pages) and ended; fillers push its attention pages AND its state snapshot off the GPU; a probe
    one token longer reuses it: the state comes back from the snapshot and the attention pages return to
    level 0."""
    import test_mamba_cache_manager as hybrid

    from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests

    native, level0 = manager.impl, _Level0(manager)
    attention = [row["layer_group"] for row in wiring.layer_group_kinds(manager) if row["kind"] == "full history"]
    generator = torch.Generator().manual_seed(7)
    block = int(manager.tokens_per_block)
    prompt = list(range(1000, 1000 + 2 * block))
    first = hybrid._make_v2_prompt_request(1, prompt)
    hybrid._run_v2_hybrid_context(manager, first, state_value=3)
    cache = manager.kv_cache_map[1]
    written = {}
    for group in attention:
        for index, slot in enumerate(level0.slots(cache, group)):
            if slot >= 0:
                data = _random_page(level0.page_bytes(group), DataType.HALF, generator)
                level0.write(group, slot, data)
                written[(group, index)] = data
    torch.cuda.synchronize()
    manager.free_resources(first)
    # The layer groups whose pages must leave level 0: the attention layers and the recurrent state (its
    # snapshots). A replay region is private to a request and never leaves.
    leaving = attention + [int(manager.ssm_layer_group_id)]
    host_stats = native.get_storage_statistics(CacheLevel(1))
    host_groups = native.get_life_cycle_pool_group_indices(CacheLevel(1))
    host_pages = min(int(host_stats[host_groups[group]].total) for group in attention)
    fillers = 0
    while fillers < max_fillers and not _pushed_out(native, 0, leaving, 2):
        assert 2 * (fillers + 2) < host_pages, "the fillers would push the prompt out of the host level too"
        filler = hybrid._make_v2_prompt_request(100 + fillers, [100000 * (fillers + 1) + t for t in range(2 * block)])
        hybrid._run_v2_hybrid_context(manager, filler, state_value=9)
        manager.free_resources(filler)
        fillers += 1
    torch.cuda.synchronize()
    assert _pushed_out(native, 0, leaving, 2), f"{fillers} fillers did not push the prompt's pages off the GPU"

    def state_restored():
        pool_group = native.get_life_cycle_pool_group_indices(CacheLevel(0))[int(manager.ssm_layer_group_id)]
        return int(native.get_storage_statistics(CacheLevel(0))[pool_group].restored_blocks)

    restored_before = state_restored()
    before = {str(name): int(pages) for name, pages in native.migration_op_pages().items()}
    probe = hybrid._make_v2_prompt_request(2, prompt + [5])
    manager.prepare_expect_snapshot_points([probe])
    assert manager.prepare_context(probe)
    batch = ScheduledRequests()
    batch.append_context_request(probe)
    manager.prepare_resources(batch)
    torch.cuda.synchronize()
    cache = manager.kv_cache_map[2]
    reused = int(probe.prepopulated_prompt_len)
    state_index = manager.get_state_indices([2], [False])[0]
    states = [buffer[state_index].clone() for buffer in (*manager.all_ssm_states, *manager.all_conv_states)]
    returned = {}
    for group in attention:
        for index, slot in enumerate(level0.slots(cache, group)[: reused // block]):
            if slot >= 0:
                returned[(group, index)] = level0.read(group, slot)
    result = SimpleNamespace(
        written=written, returned=returned, fillers=fillers, reused_blocks=reused // block, prompt_blocks=2,
        by_level=[int(count) for count in cache.cached_tokens_by_level], ops_before=before,
        ops={str(name): int(pages) for name, pages in native.migration_op_pages().items()},
        in_use_before_reuse=[], states=states, state_pages_restored=state_restored() - restored_before,
    )
    manager.free_resources(probe)
    # What the executor reads every iteration when statistics are on.
    manager.get_kv_cache_stats()
    manager.get_iteration_stats()
    return result


@needs_gpu
@pytest.mark.parametrize("replay", [False, True], ids=["snapshots", "snapshots_and_replay_region"])
@pytest.mark.parametrize("mode", ["cold_page", "cold_page_raw", "first_last_n"])
def test_hybrid_pages_through_the_levels(mode, replay, warnings):
    """A hybrid (attention + recurrent state) manager with snapshot commits, and with a replay region: in
    ``cold_page`` the attention pages are stored as on main's own cold-page path (the same bytes return) and
    the recurrent state returns unchanged; with the lossless format and with high-precision levels only
    (``first_last_n`` on a family without a reader of a low GPU level) every byte returns."""
    manager = _hybrid_manager(MODES[mode], replay)
    try:
        rules = manager._level_mix_rules
        for line in wiring.describe_life_cycle_rules(rules["life_cycles"]):
            print(line)
        kinds = [row["kind"] for row in rules["life_cycles"]]
        assert kinds.count("full history") == 1 and kinds.count("state") >= (2 if replay else 1)
        assert rules["levels"] == (["gpu.hi", "host.hi"] if mode == "first_last_n" else ["gpu.hi", "host.lo"])
        if replay:
            assert manager.replay_layer_group_id is not None
            assert len(manager.kv_cache_manager_py_config.regions) == 1
        assert manager.kv_cache_manager_py_config.commit_min_snapshot
        result = _hybrid_round_trip(manager)
    finally:
        manager.shutdown()
    _report(f"hybrid ({'replay region' if replay else 'no region'}) / {mode}", result)
    assert result.reused_blocks == 2 and result.by_level[0] == 0 and result.by_level[1] > 0
    assert len(result.returned) == 2
    # The recurrent state of the snapshot: what the first request left, bit for bit, in every mode, and it
    # came back from the level below the GPU.
    assert result.states and all(torch.all(state == 3) for state in result.states)
    assert result.state_pages_restored > 0, "the state snapshot never left the GPU"
    if mode != "cold_page":
        assert _same_bytes(result)
        return
    assert not _same_bytes(result) and result.ops["DECODE_LOW"] > result.ops_before["DECODE_LOW"]
    level_mix_switch.apply_level_mix_config(None, reset=True)
    manager = _hybrid_manager(None, replay, provider="main")
    try:
        assert manager._level_mix is None and not manager.impl.has_level_table
        main = _hybrid_round_trip(manager)
    finally:
        manager.shutdown()
    _report(f"hybrid ({'replay region' if replay else 'no region'}) / main cold-page compression", main)
    assert main.returned.keys() == result.returned.keys() and main.by_level == result.by_level
    assert all(torch.equal(main.returned[key], result.returned[key]) for key in main.returned)
    assert all(torch.all(state == 3) for state in main.states)
    assert (main.ops, main.fillers) == (result.ops, result.fillers)


@needs_gpu
@pytest.mark.parametrize("mode", list(MODES))
def test_hybrid_manager_builds_with_the_pressure_budget(mode):
    """The launcher's memory-pressure budget (12,288 tokens on the GPU, a host cache) in every mode: a hybrid
    manager sizes its state, snapshot and region slots against the GPU tier, which the modes it runs do not
    split (it gets no low GPU level)."""
    manager = _hybrid_manager(MODES[mode], replay=True, max_tokens=12288, host_bytes=1 << 30)
    try:
        rules = manager._level_mix_rules
        assert "gpu.lo" not in rules["levels"] and manager.impl.read_in_place_level is None
        assert manager._first_level_below_gpu == 1 and manager.can_evict
    finally:
        manager.shutdown()
