# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU source-level activation tests for SM103 ML4 GEN sparse handoff opt-in."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from transformers import PretrainedConfig

from tensorrt_llm._torch.configs.mistral_large4 import MistralLarge4Config
from tensorrt_llm._torch.distributed.communicator import ReduceOp
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.mistral_large4 import deployment
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.cache import cache_manager
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.cache.cache_manager import (
    MistralLarge4CacheManager,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.cache.sparse_layout import (
    LOGICAL_MAX_SEQ_LEN,
    SPARSE_HANDOFF_DEPTH_ENV,
    SPARSE_PREFETCH_FOLLOWERS_ENV,
    SUPPORTED_SPARSE_HANDOFF_DEPTH,
    SUPPORTED_SPARSE_HANDOFF_DEPTHS,
    expected_dspark_manager_max_seq_len,
    plan_sparse_layout,
    requested_sparse_handoff_depth,
    requested_sparse_prefetch_followers,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.runtime_hooks import (
    MistralLarge4PerfCacheManager,
    MistralLarge4SparseHandoffDepth3PrefetchPerfCacheManager,
    MistralLarge4SparseHandoffDepth12PerfCacheManager,
    MistralLarge4SparseHandoffDepth12PrefetchPerfCacheManager,
    MistralLarge4SparseHandoffDepth24PerfCacheManager,
    MistralLarge4SparseHandoffDepth24PrefetchPerfCacheManager,
    MistralLarge4SparseHandoffDepth33PerfCacheManager,
    MistralLarge4SparseHandoffDepth33PrefetchPerfCacheManager,
    MistralLarge4SparseHandoffDepth39PerfCacheManager,
    MistralLarge4SparseHandoffDepth39PrefetchPerfCacheManager,
    MistralLarge4SparseHandoffDepth45PerfCacheManager,
    MistralLarge4SparseHandoffDepth45PrefetchPerfCacheManager,
    MistralLarge4SparseHandoffPerfCacheManager,
    Ml4HbmAwareAdmissionPlanner,
    build_dep_runtime_hooks,
    build_tep_runtime_hooks,
    build_tp_runtime_hooks,
    resolve_dep_kv_cache_manager_cls,
)
from tensorrt_llm._torch.pyexecutor._util import (
    get_kv_cache_manager_cls,
    model_declared_kv_cache_manager_cls,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2, Role
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType as CacheTypeCpp
from tensorrt_llm.llmapi.llm_args import (
    CacheTransceiverConfig,
    DeepSeekSparseAttentionConfig,
    DSparkDecodingConfig,
    KvCacheConfig,
    KvCacheConnectorConfig,
    TorchLlmArgs,
)
from tensorrt_llm.mapping import CpType, Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.runtime.kv_cache_manager_v2 import LayerId

pytestmark = pytest.mark.cpu_only

_DUMMY_MODEL = "/tmp/dummy_ml4_model"
_SOURCES = [35 if i > 35 and i % 4 == 3 else i for i in range(72)]
_INDEXERS = [i <= 16 or i % 4 in (0, 3) for i in range(72)]
_INDEX_SHARING = ["full" if full else "shared" for full in _INDEXERS]


def _dep_mapping(world: int = 8) -> Mapping:
    return Mapping(
        world_size=world,
        tp_size=world,
        pp_size=1,
        moe_ep_size=world,
        moe_tp_size=1,
        enable_attention_dp=True,
        gpus_per_node=min(world, 4),
    )


def _native_dspark_config(*, allow_separate_draft_kv_cache: bool = True) -> DSparkDecodingConfig:
    spec = DSparkDecodingConfig(
        max_draft_len=3,
        block_size=3,
        target_layer_ids=[1, 18, 36, 54, 71],
        mask_token_id=204800,
        markov_rank=512,
        markov_head_type="rnn",
        attention_backend="VANILLA",
    )
    spec._draft_model_config = {
        "n_layers": 3,
        "depth": 3,
        "ragged_attention": "2048,2048,2048",
        "norm_strategy": "eagle",
        "dspark": {
            "draft_input": "position_specific",
            "head_type": "rnn",
            "markov_rank": 512,
        },
    }
    spec._use_shared_kv_cache = False
    spec._allow_separate_draft_kv_cache = allow_separate_draft_kv_cache
    return spec


def _model_cfg(
    mapping: Mapping,
    *,
    spec_config=None,
    offload: bool = False,
    max_seq_len: int | None = LOGICAL_MAX_SEQ_LEN,
) -> ModelConfig:
    pretrained = PretrainedConfig(
        architectures=["MistralLarge4ForCausalLM"],
        num_hidden_layers=72,
        hidden_size=6144,
        num_attention_heads=64,
        n_routed_experts=128,
        n_shared_experts=1,
        moe_intermediate_size=6144,
        intermediate_size=24576,
        vocab_size=204800,
        max_position_embeddings=LOGICAL_MAX_SEQ_LEN,
    )
    sparse = DeepSeekSparseAttentionConfig(
        index_n_heads=32,
        index_head_dim=128,
        index_topk=2048,
        enable_kv_cache_offload=offload,
    )
    return ModelConfig(
        pretrained_config=pretrained,
        mapping=mapping,
        spec_config=spec_config,
        sparse_attention_config=sparse,
        quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8),
        max_seq_len=max_seq_len,
    )


def _llm_args(
    *,
    offload: bool = False,
    disagg: bool = True,
    backend: str = "NIXL",
    transceiver_runtime: str | None = "PYTHON",
    tokens_per_block: int = 32,
    max_seq_len: int = LOGICAL_MAX_SEQ_LEN,
    max_beam_width: int = 1,
    rebalance: bool = False,
    kv_connector_config: KvCacheConnectorConfig | None = None,
    gen_prompt_tail_tokens: int | None = None,
    enable_block_reuse: bool = False,
) -> TorchLlmArgs:
    sparse = DeepSeekSparseAttentionConfig(
        index_n_heads=32,
        index_head_dim=128,
        index_topk=2048,
        enable_kv_cache_offload=offload,
    )
    transceiver = (
        CacheTransceiverConfig(backend=backend, transceiver_runtime=transceiver_runtime)
        if disagg
        else None
    )
    return TorchLlmArgs(
        model=_DUMMY_MODEL,
        modeling_v2="require",
        max_seq_len=max_seq_len,
        max_beam_width=max_beam_width,
        gen_prompt_tail_tokens=gen_prompt_tail_tokens,
        sparse_attention_config=sparse,
        cache_transceiver_config=transceiver,
        kv_connector_config=kv_connector_config,
        kv_cache_config=KvCacheConfig(
            use_kv_cache_manager_v2=True,
            dtype="fp8_ds_mla",
            tokens_per_block=tokens_per_block,
            enable_kv_pool_rebalance=rebalance,
            enable_block_reuse=enable_block_reuse,
        ),
    )


def test_default_dense_opt_in_and_hook_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default hooks stay dense with depth=None; explicit depth=3 selects the matched manager."""
    monkeypatch.delenv(SPARSE_HANDOFF_DEPTH_ENV, raising=False)
    monkeypatch.delenv(SPARSE_PREFETCH_FOLLOWERS_ENV, raising=False)
    monkeypatch.delenv("TRTLLM_DISAGG_ROLE", raising=False)
    assert requested_sparse_handoff_depth() is None
    assert MistralLarge4CacheManager._sparse_handoff_depth is None
    assert MistralLarge4PerfCacheManager._sparse_handoff_depth is None
    assert MistralLarge4PerfCacheManager._prefetch_sparse_followers is False

    mapping = _dep_mapping(8)
    assert build_dep_runtime_hooks(mapping, use_cuda_graph=True).kv_cache_manager_cls is (
        MistralLarge4CacheManager
    )
    assert (
        build_dep_runtime_hooks(mapping, use_cuda_graph=True, perf_hooks=True).kv_cache_manager_cls
        is MistralLarge4PerfCacheManager
    )
    assert (
        build_dep_runtime_hooks(
            mapping, use_cuda_graph=True, allow_sparse_handoff=True
        ).kv_cache_manager_cls
        is MistralLarge4PerfCacheManager
    )
    assert (
        build_dep_runtime_hooks(
            mapping, use_cuda_graph=False, allow_sparse_handoff=True
        ).kv_cache_manager_cls
        is MistralLarge4PerfCacheManager
    )

    monkeypatch.setenv(SPARSE_HANDOFF_DEPTH_ENV, str(SUPPORTED_SPARSE_HANDOFF_DEPTH))
    assert requested_sparse_handoff_depth() == 3

    # Non-SM103-DEP callers keep the ordinary dense manager even if the env var is set.
    assert (
        build_dep_runtime_hooks(mapping, use_cuda_graph=True, perf_hooks=True).kv_cache_manager_cls
        is MistralLarge4PerfCacheManager
    )
    assert (
        build_tp_runtime_hooks(mapping, use_cuda_graph=True, perf_hooks=True).kv_cache_manager_cls
        is MistralLarge4PerfCacheManager
    )
    assert (
        build_tep_runtime_hooks(mapping, use_cuda_graph=True, perf_hooks=True).kv_cache_manager_cls
        is MistralLarge4PerfCacheManager
    )

    # Matched SM103 DEP CTX (use_cuda_graph=False) keeps prefetch OFF while CUDA-graph GEN
    # (use_cuda_graph=True) enables native follower prefetch by default when depth is active.
    ctx_hooks = build_dep_runtime_hooks(mapping, use_cuda_graph=False, allow_sparse_handoff=True)
    gen_hooks = build_dep_runtime_hooks(mapping, use_cuda_graph=True, allow_sparse_handoff=True)
    assert ctx_hooks.kv_cache_manager_cls is MistralLarge4SparseHandoffPerfCacheManager
    assert gen_hooks.kv_cache_manager_cls is (
        MistralLarge4SparseHandoffDepth3PrefetchPerfCacheManager
    )
    assert MistralLarge4SparseHandoffPerfCacheManager._sparse_handoff_depth == 3
    assert MistralLarge4SparseHandoffPerfCacheManager._prefetch_sparse_followers is False
    assert MistralLarge4SparseHandoffDepth3PrefetchPerfCacheManager._sparse_handoff_depth == 3
    assert (
        MistralLarge4SparseHandoffDepth3PrefetchPerfCacheManager._prefetch_sparse_followers is True
    )

    # KvCacheCreator validates via model_declared_kv_cache_manager_cls against DSACacheManagerV2.
    fake_model = SimpleNamespace(runtime_hooks=gen_hooks)
    assert (
        model_declared_kv_cache_manager_cls(fake_model, cache_manager.DSACacheManagerV2)
        is MistralLarge4SparseHandoffDepth3PrefetchPerfCacheManager
    )
    fake_ctx_model = SimpleNamespace(runtime_hooks=ctx_hooks)
    assert (
        model_declared_kv_cache_manager_cls(fake_ctx_model, cache_manager.DSACacheManagerV2)
        is MistralLarge4SparseHandoffPerfCacheManager
    )

    # Draft KV cache resolution bypasses target RuntimeHooks.kv_cache_manager_cls and resolves to
    # ordinary dense KVCacheManagerV2 for the standalone DSpark drafter.
    draft_cfg = ModelConfig(
        pretrained_config=PretrainedConfig(
            num_hidden_layers=3,
            hidden_size=6144,
            num_attention_heads=64,
            num_key_value_heads=1,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            qk_nope_head_dim=128,
            v_head_dim=128,
            sliding_window=2048,
        ),
        mapping=mapping,
        sparse_attention_config=None,
        spec_config=None,
    )
    draft_cls = get_kv_cache_manager_cls(
        draft_cfg,
        KvCacheConfig(use_kv_cache_manager_v2=True, tokens_per_block=32),
        is_disagg=True,
        cache_transceiver_config=CacheTransceiverConfig(
            backend="NIXL", transceiver_runtime="PYTHON"
        ),
    )
    assert issubclass(draft_cls, KVCacheManagerV2)
    assert not issubclass(draft_cls, MistralLarge4CacheManager)

    # Invalid depths fail loudly instead of silently falling back to dense.
    for bad in ("0", "1", "4", "46", "60", "-3", "abc"):
        monkeypatch.setenv(SPARSE_HANDOFF_DEPTH_ENV, bad)
        with pytest.raises(ValueError, match=SPARSE_HANDOFF_DEPTH_ENV):
            resolve_dep_kv_cache_manager_cls(allow_sparse_handoff=True)


def test_sparse_handoff_check_deployment_gates_before_allocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """check_deployment enforces role, depth, 1M, 32-token pages, DSpark, and prerequisites."""
    mapping = _dep_mapping(8)
    spec = _native_dspark_config()

    # Ordinary dense deployment works with opt-in unset.
    monkeypatch.delenv(SPARSE_HANDOFF_DEPTH_ENV, raising=False)
    monkeypatch.delenv(SPARSE_PREFETCH_FOLLOWERS_ENV, raising=False)
    monkeypatch.delenv("TRTLLM_DISAGG_ROLE", raising=False)
    deployment.check_deployment(
        "mistral_large_4_nvfp4__sm_103__dep",
        _model_cfg(mapping, spec_config=spec, offload=False),
        _llm_args(offload=False),
        (10, 3),
    )

    # Offload without explicit opt-in fails before allocation.
    with pytest.raises(NoTarget, match=SPARSE_HANDOFF_DEPTH_ENV):
        deployment.check_deployment(
            "mistral_large_4_nvfp4__sm_103__dep",
            _model_cfg(mapping, spec_config=spec, offload=True),
            _llm_args(offload=True),
            (10, 3),
        )

    # Verify standalone prerequisite probing before weight allocation: when runtime prerequisites
    # are absent on the current tree, check_deployment fails closed; when present, both GEN offload
    # and matched dense CTX pass without mocking.
    monkeypatch.setenv(SPARSE_HANDOFF_DEPTH_ENV, "3")
    if cache_manager._ml4_sparse_runtime_prerequisites_missing(require_gen_apis=True):
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")
        with pytest.raises(NoTarget, match="missing required components"):
            deployment.check_deployment(
                "mistral_large_4_nvfp4__sm_103__dep",
                _model_cfg(mapping, spec_config=spec, offload=True),
                _llm_args(offload=True),
                (10, 3),
            )
    if cache_manager._ml4_sparse_runtime_prerequisites_missing(require_gen_apis=False):
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
        with pytest.raises(NoTarget, match="missing required components"):
            deployment.check_deployment(
                "mistral_large_4_nvfp4__sm_103__dep",
                _model_cfg(_dep_mapping(4), spec_config=None, offload=False),
                _llm_args(offload=False),
                (10, 3),
            )

    # With runtime prerequisites satisfied, valid GEN sparse offload and matched dense CTX pass.
    monkeypatch.setattr(
        cache_manager,
        "_ml4_sparse_runtime_prerequisites_missing",
        lambda *, require_gen_apis: [],
    )
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")
    deployment.check_deployment(
        "mistral_large_4_nvfp4__sm_103__dep",
        _model_cfg(mapping, spec_config=spec, offload=True),
        _llm_args(offload=True),
        (10, 3),
    )
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    deployment.check_deployment(
        "mistral_large_4_nvfp4__sm_103__dep",
        _model_cfg(_dep_mapping(4), spec_config=None, offload=False),
        _llm_args(offload=False),
        (10, 3),
    )

    # When cross-component prerequisites are missing, check_deployment fails closed before
    # allocation on both GEN offload and matched dense CTX handoff.
    with monkeypatch.context() as missing_mp:
        missing_mp.setattr(
            cache_manager,
            "_ml4_sparse_runtime_prerequisites_missing",
            lambda *, require_gen_apis: (
                ["SparseCacheConfig.max_input_tokens (simulated)"]
                if require_gen_apis
                else ["PeerRegistrar.get_pool_pairs (simulated)"]
            ),
        )
        missing_mp.setenv("TRTLLM_DISAGG_ROLE", "generation")
        with pytest.raises(NoTarget, match="missing required components"):
            deployment.check_deployment(
                "mistral_large_4_nvfp4__sm_103__dep",
                _model_cfg(mapping, spec_config=spec, offload=True),
                _llm_args(offload=True),
                (10, 3),
            )
        missing_mp.setenv("TRTLLM_DISAGG_ROLE", "context")
        with pytest.raises(NoTarget, match="missing required components"):
            deployment.check_deployment(
                "mistral_large_4_nvfp4__sm_103__dep",
                _model_cfg(_dep_mapping(4), spec_config=None, offload=False),
                _llm_args(offload=False),
                (10, 3),
            )

    # Never claim a dense fallback on GEN as activated sparse, and never offload on CTX.
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")
    with pytest.raises(NoTarget, match="dense CTX"):
        deployment.check_deployment(
            "mistral_large_4_nvfp4__sm_103__dep",
            _model_cfg(mapping, spec_config=spec, offload=False),
            _llm_args(offload=False),
            (10, 3),
        )
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    with pytest.raises(NoTarget, match="TRTLLM_DISAGG_ROLE=generation"):
        deployment.check_deployment(
            "mistral_large_4_nvfp4__sm_103__dep",
            _model_cfg(mapping, spec_config=spec, offload=True),
            _llm_args(offload=True),
            (10, 3),
        )

    # Reject non-disagg, wrong page size, reduced context, rebalance, missing DSpark, non-SM103.
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")
    with pytest.raises(NoTarget, match="disaggregated serving"):
        deployment.check_deployment(
            "mistral_large_4_nvfp4__sm_103__dep",
            _model_cfg(mapping, spec_config=spec, offload=True),
            _llm_args(offload=True, disagg=False),
            (10, 3),
        )
    with pytest.raises(NoTarget, match="32-token pages"):
        deployment.check_deployment(
            "mistral_large_4_nvfp4__sm_103__dep",
            _model_cfg(mapping, spec_config=spec, offload=True),
            _llm_args(offload=True, tokens_per_block=64),
            (10, 3),
        )
    with pytest.raises(NoTarget, match="1048576"):
        deployment.check_deployment(
            "mistral_large_4_nvfp4__sm_103__dep",
            _model_cfg(mapping, spec_config=spec, offload=True, max_seq_len=131072),
            _llm_args(offload=True, max_seq_len=131072),
            (10, 3),
        )
    with pytest.raises(ValidationError, match=r"fp8_ds_mla.*enable_kv_pool_rebalance"):
        _llm_args(offload=True, rebalance=True)
    # Also exercise deployment.check_deployment()'s defense-in-depth rebalance guard when a
    # caller bypasses KvCacheConfig validation.
    rebalance_base = _llm_args(offload=True)
    rebalance_llm_args = SimpleNamespace(
        sparse_attention_config=rebalance_base.sparse_attention_config,
        cache_transceiver_config=rebalance_base.cache_transceiver_config,
        kv_cache_config=SimpleNamespace(
            use_kv_cache_manager_v2=True,
            dtype="fp8_ds_mla",
            tokens_per_block=32,
            enable_kv_pool_rebalance=True,
        ),
        max_beam_width=rebalance_base.max_beam_width,
        max_seq_len=rebalance_base.max_seq_len,
        kv_connector_config=rebalance_base.kv_connector_config,
    )
    with pytest.raises(NoTarget, match="rebalance"):
        deployment.check_deployment(
            "mistral_large_4_nvfp4__sm_103__dep",
            _model_cfg(mapping, spec_config=spec, offload=True),
            rebalance_llm_args,
            (10, 3),
        )
    with pytest.raises(NoTarget, match="separate dense draft"):
        deployment.check_deployment(
            "mistral_large_4_nvfp4__sm_103__dep",
            _model_cfg(
                mapping,
                spec_config=_native_dspark_config(allow_separate_draft_kv_cache=False),
                offload=True,
            ),
            _llm_args(offload=True),
            (10, 3),
        )
    with pytest.raises(NoTarget, match="only on SM103 DEP"):
        deployment.check_deployment(
            "mistral_large_4_nvfp4__sm_107__dep",
            _model_cfg(mapping, spec_config=spec, offload=True),
            _llm_args(offload=True),
            (10, 7),
        )
    # Reject non-NIXL backend, CPP/None transceiver runtime, kv_connector_config, beam>1, Helix,
    # non-3 max_total_draft_tokens, embedded draft, and early llm_args=None bypass.
    with pytest.raises(NoTarget, match="NIXL cache transceiver backend"):
        deployment.check_deployment(
            "mistral_large_4_nvfp4__sm_103__dep",
            _model_cfg(mapping, spec_config=spec, offload=True),
            _llm_args(offload=True, backend="UCX"),
            (10, 3),
        )
    for bad_runtime in ("CPP", None):
        with pytest.raises(NoTarget, match="transceiver_runtime != 'CPP'"):
            deployment.check_deployment(
                "mistral_large_4_nvfp4__sm_103__dep",
                _model_cfg(mapping, spec_config=spec, offload=True),
                _llm_args(offload=True, transceiver_runtime=bad_runtime),
                (10, 3),
            )
    connector_cfg = KvCacheConnectorConfig(
        connector_module="dummy.connector",
        connector_scheduler_class="DummyScheduler",
        connector_worker_class="DummyWorker",
    )
    with pytest.raises(NoTarget, match="kv_connector_config"):
        deployment.check_deployment(
            "mistral_large_4_nvfp4__sm_103__dep",
            _model_cfg(mapping, spec_config=spec, offload=True),
            _llm_args(offload=True, kv_connector_config=connector_cfg),
            (10, 3),
        )
    # Fail-fast validation rejects gen_prompt_tail_tokens > 0 with GEN sparse offload (both real
    # TorchLlmArgs with gen_prompt_tail_tokens=256 and bypassed stubs with positive values), while
    # allowing gen_prompt_tail_tokens=None on sparse GEN and gen_prompt_tail_tokens=256 on dense GEN.
    with pytest.raises(NoTarget, match="gen_prompt_tail_tokens"):
        deployment.check_deployment(
            "mistral_large_4_nvfp4__sm_103__dep",
            _model_cfg(mapping, spec_config=spec, offload=True),
            _llm_args(offload=True, gen_prompt_tail_tokens=256),
            (10, 3),
        )
    prompt_tail_stub = SimpleNamespace(
        sparse_attention_config=_llm_args(offload=True).sparse_attention_config,
        cache_transceiver_config=_llm_args(offload=True).cache_transceiver_config,
        kv_cache_config=SimpleNamespace(
            use_kv_cache_manager_v2=True,
            dtype="fp8_ds_mla",
            tokens_per_block=32,
            enable_kv_pool_rebalance=False,
        ),
        max_beam_width=1,
        max_seq_len=LOGICAL_MAX_SEQ_LEN,
        kv_connector_config=None,
        gen_prompt_tail_tokens=1,
    )
    with pytest.raises(NoTarget, match="gen_prompt_tail_tokens"):
        deployment.check_deployment(
            "mistral_large_4_nvfp4__sm_103__dep",
            _model_cfg(mapping, spec_config=spec, offload=True),
            prompt_tail_stub,
            (10, 3),
        )
    # Dense GEN (opt-in env unset, offload=False) continues to allow gen_prompt_tail_tokens=256.
    with monkeypatch.context() as dense_mp:
        dense_mp.delenv(SPARSE_HANDOFF_DEPTH_ENV, raising=False)
        dense_mp.delenv("TRTLLM_DISAGG_ROLE", raising=False)
        deployment.check_deployment(
            "mistral_large_4_nvfp4__sm_103__dep",
            _model_cfg(_dep_mapping(16), spec_config=spec, offload=False),
            _llm_args(offload=False, gen_prompt_tail_tokens=256),
            (10, 3),
        )
    with pytest.raises(NoTarget, match="single-beam"):
        deployment.check_deployment(
            "mistral_large_4_nvfp4__sm_103__dep",
            _model_cfg(mapping, spec_config=spec, offload=True),
            _llm_args(offload=True, max_beam_width=2),
            (10, 3),
        )
    helix_mapping = Mapping(
        world_size=8,
        tp_size=4,
        cp_size=2,
        cp_config={"cp_type": CpType.HELIX},
        pp_size=1,
        moe_ep_size=8,
        moe_tp_size=1,
        enable_attention_dp=True,
        gpus_per_node=4,
    )
    with pytest.raises(NoTarget, match="Helix"):
        deployment.check_deployment(
            "mistral_large_4_nvfp4__sm_103__dep",
            _model_cfg(helix_mapping, spec_config=spec, offload=True),
            _llm_args(offload=True),
            (10, 3),
        )
    bad_total_spec = _native_dspark_config()
    bad_total_spec.max_total_draft_tokens = 4
    with pytest.raises(NoTarget, match="max_total_draft_tokens=3"):
        deployment.check_deployment(
            "mistral_large_4_nvfp4__sm_103__dep",
            _model_cfg(mapping, spec_config=bad_total_spec, offload=True),
            _llm_args(offload=True),
            (10, 3),
        )
    embedded_spec = _native_dspark_config()
    embedded_spec.__dict__["draft_is_embedded_in_target"] = True
    with pytest.raises(NoTarget, match="non-embedded"):
        deployment.check_deployment(
            "mistral_large_4_nvfp4__sm_103__dep",
            _model_cfg(mapping, spec_config=embedded_spec, offload=True),
            _llm_args(offload=True),
            (10, 3),
        )
    # llm_args=None must not bypass role, spec, or prerequisite checks.
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    with pytest.raises(NoTarget, match="TRTLLM_DISAGG_ROLE=generation"):
        deployment.check_deployment(
            "mistral_large_4_nvfp4__sm_103__dep",
            _model_cfg(mapping, spec_config=spec, offload=True),
            None,
            (10, 3),
        )


def test_manager_init_length_role_and_partition_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    """Expanded DSpark lengths, role checks, and matching INDEX_KEY partition on both peers."""
    assert expected_dspark_manager_max_seq_len(disable_overlap_scheduler=True) == 1048581
    assert expected_dspark_manager_max_seq_len(disable_overlap_scheduler=False) == 1048584

    pretrained = MistralLarge4Config(
        num_hidden_layers=72,
        kv_source_layers=_SOURCES,
        index_sharing=_INDEX_SHARING,
    )
    gen_sparse = DeepSeekSparseAttentionConfig(
        index_n_heads=32, index_head_dim=128, index_topk=2048, enable_kv_cache_offload=True
    )
    ctx_sparse = DeepSeekSparseAttentionConfig(
        index_n_heads=32, index_head_dim=128, index_topk=2048, enable_kv_cache_offload=False
    )
    kv_cfg = KvCacheConfig(use_kv_cache_manager_v2=True, dtype="fp8_ds_mla", tokens_per_block=32)
    mapping = _dep_mapping(8)
    spec = _native_dspark_config()

    # Budget estimation matches 63 GPU owners on CTX and 60 GPU + 3 Host owners on GEN.
    assert (
        MistralLarge4SparseHandoffPerfCacheManager.get_cache_size_per_token(
            SimpleNamespace(pretrained_config=pretrained, sparse_attention_config=ctx_sparse),
            mapping,
        )
        == 47136
    )
    assert (
        MistralLarge4SparseHandoffPerfCacheManager.get_cache_size_per_token(
            SimpleNamespace(pretrained_config=pretrained, sparse_attention_config=gen_sparse),
            mapping,
        )
        == 45168
    )

    # Both dense and sparse managers group all 44 head-independent Role.INDEX_KEY layers
    # into a single contiguous disagg PoolView, while keeping Role.KEY partitioned by heads.
    for cls in (
        MistralLarge4CacheManager,
        MistralLarge4PerfCacheManager,
        MistralLarge4SparseHandoffPerfCacheManager,
    ):
        mgr = object.__new__(cls)
        mgr.layer_specs = None
        mgr.num_kv_heads_per_layer = [int(i == src) for i, src in enumerate(_SOURCES)]
        assert mgr.get_disagg_pool_view_partition(
            LayerId(68), Role.INDEX_KEY
        ) == mgr.get_disagg_pool_view_partition(LayerId(71), Role.INDEX_KEY)
        assert mgr.get_disagg_pool_view_partition(
            LayerId(68), Role.KEY
        ) != mgr.get_disagg_pool_view_partition(LayerId(71), Role.KEY)

    # Verify manager constructor fails before native super().__init__ on missing prerequisites
    # or wrong role/length, and passes through with expected 1M / 1048581 / 1048584 lengths.
    assert MistralLarge4CacheManager._supports_dspark_sparse_offload is False
    assert MistralLarge4PerfCacheManager._supports_dspark_sparse_offload is False
    assert MistralLarge4SparseHandoffPerfCacheManager._supports_dspark_sparse_offload is False

    super_calls: list[tuple[bool, int, int, dict]] = []

    def _stop_before_native(self, *args, **kwargs):
        super_calls.append(
            (
                self._supports_dspark_sparse_offload,
                self._ml4_verify_tokens,
                self._ml4_max_input_tokens,
                kwargs,
            )
        )
        raise RuntimeError("reached_native_super_init")

    monkeypatch.setattr(cache_manager.DSACacheManagerV2, "__init__", _stop_before_native)
    monkeypatch.setattr(cache_manager, "get_sm_version", lambda: 103)

    # Simulate each prerequisite missing and verify _ml4_sparse_runtime_prerequisites_missing
    # reports every gap and the manager constructor fails closed before native super().__init__.
    from tensorrt_llm._torch.disaggregation.native.peer import PeerRegistrar
    from tensorrt_llm._torch.disaggregation.native.transfer import TransferWorker

    with monkeypatch.context() as missing_mp:
        missing_mp.setattr(PeerRegistrar, "get_pool_pairs", None, raising=False)
        missing_mp.setattr(
            cache_manager, "SparseCacheConfig", type("_StubSparseCacheConfig", (), {})
        )
        missing_mp.setattr(cache_manager, "sparse_cache_config", lambda **kwargs: None)
        missing_mp.setattr(
            cache_manager, "NativeKVCacheManagerV2", type("_StubNativeKVCacheManagerV2", (), {})
        )
        missing_mp.setattr(
            TransferWorker, "_wait_for_kv_dram_registration_readiness", None, raising=False
        )
        missing_mp.setattr(cache_manager, "KVCacheManagerV2", type("_StubKVCacheManagerV2", (), {}))
        missing_mp.setattr(cache_manager, "offload_kernels", SimpleNamespace())

        ctx_missing = cache_manager._ml4_sparse_runtime_prerequisites_missing(
            require_gen_apis=False
        )
        assert any("PeerRegistrar.get_pool_pairs" in item for item in ctx_missing)

        gen_missing = cache_manager._ml4_sparse_runtime_prerequisites_missing(require_gen_apis=True)
        assert any("PeerRegistrar.get_pool_pairs" in item for item in gen_missing)
        assert any("SparseCacheConfig.max_input_tokens" in item for item in gen_missing)
        assert any("sparse_cache_config(..., max_input_tokens=...)" in item for item in gen_missing)
        assert any("wait_for_sparse_registration" in item for item in gen_missing)
        assert any("_wait_for_kv_dram_registration_readiness" in item for item in gen_missing)
        assert any("_supports_dspark_sparse_offload" in item for item in gen_missing)
        assert any("merge_verify_selections" in item for item in gen_missing)
        assert any("merge_and_select_verify_history" in item for item in gen_missing)
        assert any("gather_sparse_write_slots" in item for item in gen_missing)
        assert any("remap_verify_slots" in item for item in gen_missing)

        missing_mp.setenv("TRTLLM_DISAGG_ROLE", "generation")
        with pytest.raises(NotImplementedError, match="missing required components"):
            MistralLarge4SparseHandoffPerfCacheManager(
                kv_cfg,
                CacheTypeCpp.SELFKONLY,
                num_layers=72,
                num_kv_heads=1,
                head_dim=576,
                tokens_per_block=32,
                max_seq_len=1048584,
                max_batch_size=32,
                mapping=mapping,
                dtype=DataType.FP8,
                spec_config=spec,
                sparse_attention_config=gen_sparse,
                pretrained_config=pretrained,
                is_disagg=True,
                disable_overlap_scheduler=False,
            )
        missing_mp.setenv("TRTLLM_DISAGG_ROLE", "context")
        with pytest.raises(NotImplementedError, match="missing required components"):
            MistralLarge4SparseHandoffPerfCacheManager(
                kv_cfg,
                CacheTypeCpp.SELFKONLY,
                num_layers=72,
                num_kv_heads=1,
                head_dim=576,
                tokens_per_block=32,
                max_seq_len=LOGICAL_MAX_SEQ_LEN,
                max_batch_size=128,
                mapping=_dep_mapping(4),
                dtype=DataType.FP8,
                spec_config=None,
                sparse_attention_config=ctx_sparse,
                pretrained_config=pretrained,
                is_disagg=True,
                disable_overlap_scheduler=False,
            )
    assert super_calls == []

    # With prerequisites satisfied, verify overlap (1048584) and non-overlap (1048581) on
    # GEN, and 1048576 dense CTX, while rejecting mismatched lengths or swapped roles.
    monkeypatch.setattr(
        cache_manager,
        "_ml4_sparse_runtime_prerequisites_missing",
        lambda *, require_gen_apis: [],
    )
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")
    for disable_overlap, valid_len, invalid_len in (
        (False, 1048584, 1048581),
        (True, 1048581, 1048584),
    ):
        with pytest.raises(NotImplementedError, match="TRTLLM_DISAGG_ROLE=generation"):
            MistralLarge4SparseHandoffPerfCacheManager(
                kv_cfg,
                CacheTypeCpp.SELFKONLY,
                num_layers=72,
                num_kv_heads=1,
                head_dim=576,
                tokens_per_block=32,
                max_seq_len=invalid_len,
                max_batch_size=32,
                mapping=mapping,
                dtype=DataType.FP8,
                spec_config=spec,
                sparse_attention_config=gen_sparse,
                pretrained_config=pretrained,
                is_disagg=True,
                disable_overlap_scheduler=disable_overlap,
            )
        with pytest.raises(RuntimeError, match="reached_native_super_init"):
            MistralLarge4SparseHandoffPerfCacheManager(
                kv_cfg,
                CacheTypeCpp.SELFKONLY,
                num_layers=72,
                num_kv_heads=1,
                head_dim=576,
                tokens_per_block=32,
                max_seq_len=valid_len,
                max_batch_size=32,
                mapping=mapping,
                dtype=DataType.FP8,
                spec_config=spec,
                sparse_attention_config=gen_sparse,
                pretrained_config=pretrained,
                is_disagg=True,
                disable_overlap_scheduler=disable_overlap,
            )

    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    with pytest.raises(RuntimeError, match="reached_native_super_init"):
        MistralLarge4SparseHandoffPerfCacheManager(
            kv_cfg,
            CacheTypeCpp.SELFKONLY,
            num_layers=72,
            num_kv_heads=1,
            head_dim=576,
            tokens_per_block=32,
            max_seq_len=LOGICAL_MAX_SEQ_LEN,
            max_batch_size=128,
            mapping=_dep_mapping(4),
            dtype=DataType.FP8,
            spec_config=None,
            sparse_attention_config=ctx_sparse,
            pretrained_config=pretrained,
            is_disagg=True,
            disable_overlap_scheduler=False,
        )
    # Only the verified GEN sparse instances set _supports_dspark_sparse_offload=True;
    # dense CTX keeps it False with verify=1 and max_input=1.
    assert [(flag, v, m) for flag, v, m, _ in super_calls] == [
        (True, 4, 10),
        (True, 4, 10),
        (False, 1, 1),
    ]

    # Dense fallback on GEN with depth-3 manager is rejected before super().__init__.
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")
    with pytest.raises(NotImplementedError, match="TRTLLM_DISAGG_ROLE=context"):
        MistralLarge4SparseHandoffPerfCacheManager(
            kv_cfg,
            CacheTypeCpp.SELFKONLY,
            num_layers=72,
            num_kv_heads=1,
            head_dim=576,
            tokens_per_block=32,
            max_seq_len=LOGICAL_MAX_SEQ_LEN,
            max_batch_size=32,
            mapping=mapping,
            dtype=DataType.FP8,
            spec_config=spec,
            sparse_attention_config=ctx_sparse,
            pretrained_config=pretrained,
            is_disagg=True,
            disable_overlap_scheduler=False,
        )
    # Sparse GEN offload must also fail before allocation if an estimation pass is attempted.
    with pytest.raises(NotImplementedError, match="context estimation"):
        MistralLarge4SparseHandoffPerfCacheManager(
            kv_cfg,
            CacheTypeCpp.SELFKONLY,
            num_layers=72,
            num_kv_heads=1,
            head_dim=576,
            tokens_per_block=32,
            max_seq_len=1048584,
            max_batch_size=32,
            mapping=mapping,
            dtype=DataType.FP8,
            spec_config=spec,
            sparse_attention_config=gen_sparse,
            pretrained_config=pretrained,
            is_disagg=True,
            is_estimating_kv_cache=True,
            disable_overlap_scheduler=False,
        )
    # KV connector or joint draft reuse on GEN sparse offload must fail before allocation.
    with pytest.raises(NotImplementedError, match="KV connectors or joint draft reuse"):
        MistralLarge4SparseHandoffPerfCacheManager(
            kv_cfg,
            CacheTypeCpp.SELFKONLY,
            num_layers=72,
            num_kv_heads=1,
            head_dim=576,
            tokens_per_block=32,
            max_seq_len=1048584,
            max_batch_size=32,
            mapping=mapping,
            dtype=DataType.FP8,
            spec_config=spec,
            sparse_attention_config=gen_sparse,
            pretrained_config=pretrained,
            is_disagg=True,
            kv_connector_manager=object(),
            disable_overlap_scheduler=False,
        )
    with pytest.raises(NotImplementedError, match="KV connectors or joint draft reuse"):
        MistralLarge4SparseHandoffPerfCacheManager(
            kv_cfg,
            CacheTypeCpp.SELFKONLY,
            num_layers=72,
            num_kv_heads=1,
            head_dim=576,
            tokens_per_block=32,
            max_seq_len=1048584,
            max_batch_size=32,
            mapping=mapping,
            dtype=DataType.FP8,
            spec_config=spec,
            sparse_attention_config=gen_sparse,
            pretrained_config=pretrained,
            is_disagg=True,
            joint_kv_cache_reuse=True,
            disable_overlap_scheduler=False,
        )
    # Non-3 max_total_draft_tokens, beam>1, and Helix CP must fail before allocation.
    bad_total_spec = _native_dspark_config()
    bad_total_spec.max_total_draft_tokens = 4
    with pytest.raises(NotImplementedError, match="DSpark K=3"):
        MistralLarge4SparseHandoffPerfCacheManager(
            kv_cfg,
            CacheTypeCpp.SELFKONLY,
            num_layers=72,
            num_kv_heads=1,
            head_dim=576,
            tokens_per_block=32,
            max_seq_len=1048584,
            max_batch_size=32,
            mapping=mapping,
            dtype=DataType.FP8,
            spec_config=bad_total_spec,
            sparse_attention_config=gen_sparse,
            pretrained_config=pretrained,
            is_disagg=True,
            disable_overlap_scheduler=False,
        )
    with pytest.raises(NotImplementedError, match="single-beam"):
        MistralLarge4SparseHandoffPerfCacheManager(
            kv_cfg,
            CacheTypeCpp.SELFKONLY,
            num_layers=72,
            num_kv_heads=1,
            head_dim=576,
            tokens_per_block=32,
            max_seq_len=1048584,
            max_batch_size=32,
            mapping=mapping,
            dtype=DataType.FP8,
            spec_config=spec,
            max_beam_width=2,
            sparse_attention_config=gen_sparse,
            pretrained_config=pretrained,
            is_disagg=True,
            disable_overlap_scheduler=False,
        )
    helix_mapping = Mapping(
        world_size=8,
        tp_size=4,
        cp_size=2,
        cp_config={"cp_type": CpType.HELIX},
        pp_size=1,
        moe_ep_size=8,
        moe_tp_size=1,
        enable_attention_dp=True,
        gpus_per_node=4,
    )
    with pytest.raises(NotImplementedError, match="without Helix"):
        MistralLarge4SparseHandoffPerfCacheManager(
            kv_cfg,
            CacheTypeCpp.SELFKONLY,
            num_layers=72,
            num_kv_heads=1,
            head_dim=576,
            tokens_per_block=32,
            max_seq_len=1048584,
            max_batch_size=32,
            mapping=helix_mapping,
            dtype=DataType.FP8,
            spec_config=spec,
            sparse_attention_config=gen_sparse,
            pretrained_config=pretrained,
            is_disagg=True,
            disable_overlap_scheduler=False,
        )

    # _prefetch_sparse_followers=True is rejected on dense / CTX managers (must have depth + sparse_layout).
    class _PrefetchingManager(MistralLarge4CacheManager):
        _prefetch_sparse_followers = True

    with pytest.raises(NotImplementedError, match="prefetch"):
        _PrefetchingManager(
            kv_cfg,
            CacheTypeCpp.SELFKONLY,
            num_layers=72,
            num_kv_heads=1,
            head_dim=576,
            tokens_per_block=32,
            max_seq_len=LOGICAL_MAX_SEQ_LEN,
            max_batch_size=32,
            mapping=mapping,
            dtype=DataType.FP8,
            spec_config=spec,
            sparse_attention_config=ctx_sparse,
            pretrained_config=pretrained,
            is_disagg=True,
            disable_overlap_scheduler=False,
        )

    # Also rejected on a depth-backed CTX dense manager (sparse_layout is None).
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    with pytest.raises(NotImplementedError, match="prefetch"):
        MistralLarge4SparseHandoffDepth3PrefetchPerfCacheManager(
            kv_cfg,
            CacheTypeCpp.SELFKONLY,
            num_layers=72,
            num_kv_heads=1,
            head_dim=576,
            tokens_per_block=32,
            max_seq_len=LOGICAL_MAX_SEQ_LEN,
            max_batch_size=128,
            mapping=_dep_mapping(4),
            dtype=DataType.FP8,
            spec_config=None,
            sparse_attention_config=ctx_sparse,
            pretrained_config=pretrained,
            is_disagg=True,
            disable_overlap_scheduler=False,
        )
    # _sparse_layout(sparse=None) returns None safely without AttributeError.
    assert MistralLarge4CacheManager._sparse_layout(_SOURCES, _INDEXERS, None) is None
    assert (
        MistralLarge4SparseHandoffPerfCacheManager._sparse_layout(_SOURCES, _INDEXERS, None) is None
    )
    assert len(super_calls) == 3


def test_transfer_registers_sparse_readiness_stubbed_worker() -> None:
    """_transfer_registers_sparse_readiness checks TransferWorker readiness without getsource."""

    class _MissingFenceWorker:
        def _register_kv_cache(self):
            pass

    class _NonCallableFenceWorker:
        _wait_for_kv_dram_registration_readiness = True

    class _ReadyWorker:
        def _wait_for_kv_dram_registration_readiness(self, memory_descs):
            del memory_descs

    assert cache_manager._transfer_registers_sparse_readiness(_MissingFenceWorker) is False
    assert cache_manager._transfer_registers_sparse_readiness(_NonCallableFenceWorker) is False
    assert cache_manager._transfer_registers_sparse_readiness(_ReadyWorker) is True


def test_post_super_init_validation_shuts_down_and_allreduces_ctx_clamp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Post-super().__init__ failures call shutdown(), and multi-rank CTX clamp allreduces MIN."""
    pretrained = MistralLarge4Config(
        num_hidden_layers=72,
        kv_source_layers=_SOURCES,
        index_sharing=_INDEX_SHARING,
    )
    ctx_sparse = DeepSeekSparseAttentionConfig(
        index_n_heads=32, index_head_dim=128, index_topk=2048, enable_kv_cache_offload=False
    )
    gen_sparse = DeepSeekSparseAttentionConfig(
        index_n_heads=32, index_head_dim=128, index_topk=2048, enable_kv_cache_offload=True
    )
    kv_cfg = KvCacheConfig(use_kv_cache_manager_v2=True, dtype="fp8_ds_mla", tokens_per_block=32)
    spec = _native_dspark_config()
    owners = {i for i, src in enumerate(_SOURCES) if src == i}

    monkeypatch.setattr(cache_manager, "get_sm_version", lambda: 103)
    monkeypatch.setattr(
        cache_manager,
        "_ml4_sparse_runtime_prerequisites_missing",
        lambda *, require_gen_apis: [],
    )

    shutdown_calls: list[int] = []
    allreduce_calls: list[tuple[int, ReduceOp]] = []

    def _fake_super_init(self, *args, **kwargs):
        self.pp_layers = list(range(kwargs["num_layers"]))
        self.is_estimating_kv_cache = bool(kwargs.get("is_estimating_kv_cache", False))
        self.max_seq_len = int(kwargs["max_seq_len"])
        self._fake_has_key = set(owners)
        self.has_buffer = lambda local, role: role == Role.KEY and local in self._fake_has_key

    monkeypatch.setattr(cache_manager.DSACacheManagerV2, "__init__", _fake_super_init)
    monkeypatch.setattr(
        cache_manager.DSACacheManagerV2,
        "shutdown",
        lambda self: shutdown_calls.append(1),
    )

    # Case 1: Multi-rank CTX where local rank has full 1M max_seq_len, but a peer clamped to 512K.
    # All ranks must allreduce(MIN) and symmetrically shut down + raise ValueError.
    class _PeerClampedDist:
        def allreduce(self, value, op=ReduceOp.SUM):
            allreduce_calls.append((value, op))
            return 524288

    monkeypatch.setattr(
        cache_manager.Distributed,
        "get",
        staticmethod(lambda mapping: _PeerClampedDist()),
    )
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    with pytest.raises(ValueError, match="CTX pools cannot hold"):
        MistralLarge4SparseHandoffPerfCacheManager(
            kv_cfg,
            CacheTypeCpp.SELFKONLY,
            num_layers=72,
            num_kv_heads=1,
            head_dim=576,
            tokens_per_block=32,
            max_seq_len=LOGICAL_MAX_SEQ_LEN,
            max_batch_size=128,
            mapping=_dep_mapping(4),
            dtype=DataType.FP8,
            spec_config=None,
            sparse_attention_config=ctx_sparse,
            pretrained_config=pretrained,
            is_disagg=True,
            disable_overlap_scheduler=False,
        )
    assert allreduce_calls == [(LOGICAL_MAX_SEQ_LEN, ReduceOp.MIN)]
    assert len(shutdown_calls) == 1

    # Case 2: Post-super().__init__ physical owner mismatch on sparse GEN also shuts down cleanly.
    def _fake_bad_owners_super_init(self, *args, **kwargs):
        _fake_super_init(self, *args, **kwargs)
        self._fake_has_key.discard(0)

    monkeypatch.setattr(cache_manager.DSACacheManagerV2, "__init__", _fake_bad_owners_super_init)
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")
    with pytest.raises(RuntimeError, match="do not match KV sources"):
        MistralLarge4SparseHandoffPerfCacheManager(
            kv_cfg,
            CacheTypeCpp.SELFKONLY,
            num_layers=72,
            num_kv_heads=1,
            head_dim=576,
            tokens_per_block=32,
            max_seq_len=1048584,
            max_batch_size=32,
            mapping=_dep_mapping(8),
            dtype=DataType.FP8,
            spec_config=spec,
            sparse_attention_config=gen_sparse,
            pretrained_config=pretrained,
            is_disagg=True,
            disable_overlap_scheduler=False,
        )
    assert len(shutdown_calls) == 2

    # Case 3: Post-super().__init__ clamped sparse GEN max_seq_len shuts down cleanly.
    def _fake_clamped_gen_super_init(self, *args, **kwargs):
        _fake_super_init(self, *args, **kwargs)
        self.max_seq_len = 524288

    monkeypatch.setattr(cache_manager.DSACacheManagerV2, "__init__", _fake_clamped_gen_super_init)
    with pytest.raises(ValueError, match="requested context and DSpark margin"):
        MistralLarge4SparseHandoffPerfCacheManager(
            kv_cfg,
            CacheTypeCpp.SELFKONLY,
            num_layers=72,
            num_kv_heads=1,
            head_dim=576,
            tokens_per_block=32,
            max_seq_len=1048584,
            max_batch_size=32,
            mapping=_dep_mapping(8),
            dtype=DataType.FP8,
            spec_config=spec,
            sparse_attention_config=gen_sparse,
            pretrained_config=pretrained,
            is_disagg=True,
            disable_overlap_scheduler=False,
        )
    assert allreduce_calls == [
        (LOGICAL_MAX_SEQ_LEN, ReduceOp.MIN),
        (524288, ReduceOp.MIN),
    ]
    assert len(shutdown_calls) == 3


def test_sparse_gen_hbm_admission_bounded_by_host_history_capacity() -> None:
    """Sparse GEN admission capacity is bounded by min(primary_blocks, _host_history_capacity_blocks)."""
    hooks = build_dep_runtime_hooks(
        SimpleNamespace(local_rank=0, enable_attention_dp=True),
        use_cuda_graph=True,
        allow_sparse_handoff=True,
        sparse_handoff_depth=3,
    )
    planner = hooks.kv_balanced_admission_planner
    assert isinstance(planner, Ml4HbmAwareAdmissionPlanner)
    layout = plan_sparse_layout(_SOURCES, _INDEXERS, depth=3)

    # When host history capacity is tighter than GPU primary blocks, register the host bound.
    tight_mgr = object.__new__(MistralLarge4SparseHandoffPerfCacheManager)
    tight_mgr.is_estimating_kv_cache = False
    tight_mgr.enable_block_reuse = False
    tight_mgr.max_num_blocks = 120_000
    tight_mgr.tokens_per_block = 32
    tight_mgr.sparse_layout = layout
    tight_mgr._host_history_capacity_blocks = 80_000
    tight_mgr._max_util_for_resume = 0.985
    tight_mgr._registered_hbm_planners = ()
    tight_mgr._maybe_register_hbm_admission_capacity()
    assert planner.rank_hbm_tokens == 80_000 * 32

    # When host history capacity exceeds GPU primary blocks, keep the GPU primary bound.
    wide_mgr = object.__new__(MistralLarge4SparseHandoffPerfCacheManager)
    wide_mgr.is_estimating_kv_cache = False
    wide_mgr.enable_block_reuse = False
    wide_mgr.max_num_blocks = 90_000
    wide_mgr.tokens_per_block = 32
    wide_mgr.sparse_layout = layout
    wide_mgr._host_history_capacity_blocks = 150_000
    wide_mgr._max_util_for_resume = 0.985
    wide_mgr._registered_hbm_planners = ()
    wide_mgr._maybe_register_hbm_admission_capacity()
    assert planner.rank_hbm_tokens == 90_000 * 32

    # Dense managers ignore _host_history_capacity_blocks.
    dense_mgr = object.__new__(MistralLarge4PerfCacheManager)
    dense_mgr.is_estimating_kv_cache = False
    dense_mgr.enable_block_reuse = False
    dense_mgr.max_num_blocks = 110_000
    dense_mgr.tokens_per_block = 32
    dense_mgr.sparse_layout = None
    dense_mgr._host_history_capacity_blocks = 50_000
    dense_mgr._max_util_for_resume = 0.985
    dense_mgr._registered_hbm_planners = ()
    dense_mgr._maybe_register_hbm_admission_capacity()
    assert planner.rank_hbm_tokens == 110_000 * 32

    for registered in dense_mgr._registered_hbm_planners:
        registered.reset_rank_capacity()
    assert planner.rank_hbm_tokens is None


def test_multidepth_sparse_handoff_selection_deployment_and_layouts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-depth (3, 12, 24, 33, 39, 45) env parsing, managers, deployment, and layouts."""
    assert SUPPORTED_SPARSE_HANDOFF_DEPTH == 3
    assert SUPPORTED_SPARSE_HANDOFF_DEPTHS == (3, 12, 24, 33, 39, 45)

    # Expected owner/group structure for each supported sparse offload depth.
    expected_specs = {
        3: dict(
            cls=MistralLarge4SparseHandoffPerfCacheManager,
            prefetch_cls=MistralLarge4SparseHandoffDepth3PrefetchPerfCacheManager,
            first_offloaded=68,
            num_groups=1,
            num_followers=2,
            device_bytes=45168,
            groups=((68, 69, 70),),
            singleton_layers=(),
        ),
        12: dict(
            cls=MistralLarge4SparseHandoffDepth12PerfCacheManager,
            prefetch_cls=MistralLarge4SparseHandoffDepth12PrefetchPerfCacheManager,
            first_offloaded=56,
            num_groups=4,
            num_followers=8,
            device_bytes=39264,
            groups=((56, 57, 58), (60, 61, 62), (64, 65, 66), (68, 69, 70)),
            singleton_layers=(),
        ),
        24: dict(
            cls=MistralLarge4SparseHandoffDepth24PerfCacheManager,
            prefetch_cls=MistralLarge4SparseHandoffDepth24PrefetchPerfCacheManager,
            first_offloaded=40,
            num_groups=8,
            num_followers=16,
            device_bytes=31392,
            groups=(
                (40, 41, 42),
                (44, 45, 46),
                (48, 49, 50),
                (52, 53, 54),
                (56, 57, 58),
                (60, 61, 62),
                (64, 65, 66),
                (68, 69, 70),
            ),
            singleton_layers=(),
        ),
        33: dict(
            cls=MistralLarge4SparseHandoffDepth33PerfCacheManager,
            prefetch_cls=MistralLarge4SparseHandoffDepth33PrefetchPerfCacheManager,
            first_offloaded=29,
            num_groups=12,
            num_followers=21,
            device_bytes=25488,
            groups=(
                (29, 30),
                (31,),
                (32, 33, 34),
                (36, 37, 38),
                (40, 41, 42),
                (44, 45, 46),
                (48, 49, 50),
                (52, 53, 54),
                (56, 57, 58),
                (60, 61, 62),
                (64, 65, 66),
                (68, 69, 70),
            ),
            singleton_layers=(31,),
        ),
        39: dict(
            cls=MistralLarge4SparseHandoffDepth39PerfCacheManager,
            prefetch_cls=MistralLarge4SparseHandoffDepth39PrefetchPerfCacheManager,
            first_offloaded=23,
            num_groups=15,
            num_followers=24,
            device_bytes=21552,
            groups=(
                (23,),
                (24, 25, 26),
                (27,),
                (28, 29, 30),
                (31,),
                (32, 33, 34),
                (36, 37, 38),
                (40, 41, 42),
                (44, 45, 46),
                (48, 49, 50),
                (52, 53, 54),
                (56, 57, 58),
                (60, 61, 62),
                (64, 65, 66),
                (68, 69, 70),
            ),
            singleton_layers=(23, 27, 31),
        ),
        45: dict(
            cls=MistralLarge4SparseHandoffDepth45PerfCacheManager,
            prefetch_cls=MistralLarge4SparseHandoffDepth45PrefetchPerfCacheManager,
            first_offloaded=17,
            num_groups=18,
            num_followers=27,
            device_bytes=17616,
            groups=(
                (17, 18),
                (19,),
                (20, 21, 22),
                (23,),
                (24, 25, 26),
                (27,),
                (28, 29, 30),
                (31,),
                (32, 33, 34),
                (36, 37, 38),
                (40, 41, 42),
                (44, 45, 46),
                (48, 49, 50),
                (52, 53, 54),
                (56, 57, 58),
                (60, 61, 62),
                (64, 65, 66),
                (68, 69, 70),
            ),
            singleton_layers=(19, 23, 27, 31),
        ),
    }

    mapping = _dep_mapping(8)
    ctx_mapping = _dep_mapping(4)
    spec = _native_dspark_config()
    pretrained = MistralLarge4Config(
        num_hidden_layers=72,
        kv_source_layers=_SOURCES,
        index_sharing=_INDEX_SHARING,
    )
    gen_sparse = DeepSeekSparseAttentionConfig(
        index_n_heads=32, index_head_dim=128, index_topk=2048, enable_kv_cache_offload=True
    )
    ctx_sparse = DeepSeekSparseAttentionConfig(
        index_n_heads=32, index_head_dim=128, index_topk=2048, enable_kv_cache_offload=False
    )
    kv_cfg = KvCacheConfig(use_kv_cache_manager_v2=True, dtype="fp8_ds_mla", tokens_per_block=32)

    monkeypatch.delenv(SPARSE_PREFETCH_FOLLOWERS_ENV, raising=False)
    monkeypatch.delenv("TRTLLM_DISAGG_ROLE", raising=False)

    # Unset / whitespace-only keeps default dense manager.
    for unset_val in (None, "", "   "):
        if unset_val is None:
            monkeypatch.delenv(SPARSE_HANDOFF_DEPTH_ENV, raising=False)
        else:
            monkeypatch.setenv(SPARSE_HANDOFF_DEPTH_ENV, unset_val)
        assert requested_sparse_handoff_depth() is None
        assert requested_sparse_prefetch_followers() is False
        assert (
            resolve_dep_kv_cache_manager_cls(allow_sparse_handoff=True)
            is MistralLarge4PerfCacheManager
        )
        assert MistralLarge4CacheManager._sparse_handoff_depth is None
        assert MistralLarge4PerfCacheManager._sparse_handoff_depth is None

    # Unsupported depths fail loudly across env parsing, hook resolution, and check_deployment.
    for bad in ("0", "1", "4", "46", "60", "-1", "3.0", "nope"):
        monkeypatch.setenv(SPARSE_HANDOFF_DEPTH_ENV, bad)
        with pytest.raises(ValueError, match=SPARSE_HANDOFF_DEPTH_ENV):
            requested_sparse_handoff_depth()
        with pytest.raises(ValueError, match=SPARSE_HANDOFF_DEPTH_ENV):
            resolve_dep_kv_cache_manager_cls(allow_sparse_handoff=True)
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")
        with pytest.raises(NoTarget, match=SPARSE_HANDOFF_DEPTH_ENV):
            deployment.check_deployment(
                "mistral_large_4_nvfp4__sm_103__dep",
                _model_cfg(mapping, spec_config=spec, offload=True),
                _llm_args(offload=True),
                (10, 3),
            )
    for bad_int in (0, 1, 4, 46, 60, -3, True):
        with pytest.raises(ValueError, match="supports only depths"):
            resolve_dep_kv_cache_manager_cls(
                allow_sparse_handoff=True, sparse_handoff_depth=bad_int
            )

    super_calls: list[tuple[int, bool, bool, int]] = []

    def _stop_before_native(self, *args, **kwargs):
        super_calls.append(
            (
                type(self)._sparse_handoff_depth,
                type(self)._prefetch_sparse_followers,
                self._supports_dspark_sparse_offload,
                len(self.sparse_layout.offloaded) if self.sparse_layout is not None else 0,
            )
        )
        raise RuntimeError("reached_native_super_init")

    monkeypatch.setattr(cache_manager.DSACacheManagerV2, "__init__", _stop_before_native)
    monkeypatch.setattr(cache_manager, "get_sm_version", lambda: 103)
    monkeypatch.setattr(
        cache_manager,
        "_ml4_sparse_runtime_prerequisites_missing",
        lambda *, require_gen_apis: [],
    )

    for depth, expected in expected_specs.items():
        monkeypatch.setenv(SPARSE_HANDOFF_DEPTH_ENV, str(depth))
        monkeypatch.delenv(SPARSE_PREFETCH_FOLLOWERS_ENV, raising=False)
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")
        assert requested_sparse_handoff_depth() == depth
        assert requested_sparse_prefetch_followers() is True

        # Class identity, stability across repeated calls, and default-off on non-SM103-DEP.
        # With PREFETCH env unset, CUDA-graph GEN defaults to the prefetch manager while eager
        # CTX (and explicit prefetch_sparse_followers=False) resolves to the non-prefetch class.
        sync_cls = expected["cls"]
        prefetch_cls = expected["prefetch_cls"]
        assert resolve_dep_kv_cache_manager_cls(allow_sparse_handoff=True) is prefetch_cls
        assert (
            resolve_dep_kv_cache_manager_cls(allow_sparse_handoff=True, sparse_handoff_depth=depth)
            is prefetch_cls
        )
        assert (
            resolve_dep_kv_cache_manager_cls(
                allow_sparse_handoff=True,
                sparse_handoff_depth=depth,
                prefetch_sparse_followers=False,
            )
            is sync_cls
        )
        assert issubclass(sync_cls, MistralLarge4PerfCacheManager)
        assert issubclass(prefetch_cls, MistralLarge4PerfCacheManager)
        assert sync_cls._sparse_handoff_depth == depth
        assert sync_cls._prefetch_sparse_followers is False
        assert sync_cls._supports_dspark_sparse_offload is False
        assert prefetch_cls._sparse_handoff_depth == depth
        assert prefetch_cls._prefetch_sparse_followers is True
        assert prefetch_cls._supports_dspark_sparse_offload is False
        assert (
            resolve_dep_kv_cache_manager_cls(allow_sparse_handoff=False)
            is MistralLarge4PerfCacheManager
        )
        assert (
            build_dep_runtime_hooks(
                mapping, use_cuda_graph=True, allow_sparse_handoff=True
            ).kv_cache_manager_cls
            is prefetch_cls
        )
        assert (
            build_dep_runtime_hooks(
                ctx_mapping, use_cuda_graph=False, allow_sparse_handoff=True
            ).kv_cache_manager_cls
            is sync_cls
        )

        # Layout & protocol.py:sparse_plan parity.
        layout = plan_sparse_layout(_SOURCES, _INDEXERS, depth=depth)
        assert len(layout.offloaded) == depth
        assert layout.offloaded[0] == expected["first_offloaded"]
        assert layout.offloaded[-1] == 70
        assert 35 in layout.resident and 35 not in layout.offloaded
        assert layout.protected == (35,)
        assert layout.groups == expected["groups"]
        assert len(layout.groups) == expected["num_groups"]
        assert sum(len(g) - 1 for g in layout.groups) == expected["num_followers"]
        # Match protocol.py:sparse_plan indexer grouping rule.
        proto_groups: dict[int, list[int]] = {}
        for layer in layout.offloaded:
            indexer = layer if layer < 17 or layer % 4 in (0, 3) else layer - layer % 4
            proto_groups.setdefault(indexer, []).append(layer)
        assert tuple(tuple(v) for _, v in sorted(proto_groups.items())) == layout.groups
        sel_owners = layout.selection_owners()
        for layer in expected["singleton_layers"]:
            assert sel_owners[layer] is None
        for group in layout.groups:
            if len(group) > 1:
                for member in group:
                    assert sel_owners[member] == group[0]

        # Per-token device byte budget matches capacity table on both sync and prefetch classes.
        for cls in (sync_cls, prefetch_cls):
            assert (
                cls.get_cache_size_per_token(
                    SimpleNamespace(
                        pretrained_config=pretrained, sparse_attention_config=ctx_sparse
                    ),
                    ctx_mapping,
                )
                == 47136
            )
            assert (
                cls.get_cache_size_per_token(
                    SimpleNamespace(
                        pretrained_config=pretrained, sparse_attention_config=gen_sparse
                    ),
                    mapping,
                )
                == expected["device_bytes"]
            )

        # deployment.check_deployment accepts matched GEN/CTX with PREFETCH env unset and rejects
        # role mismatches.
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")
        deployment.check_deployment(
            "mistral_large_4_nvfp4__sm_103__dep",
            _model_cfg(mapping, spec_config=spec, offload=True),
            _llm_args(offload=True),
            (10, 3),
        )
        with pytest.raises(NoTarget, match="dense CTX"):
            deployment.check_deployment(
                "mistral_large_4_nvfp4__sm_103__dep",
                _model_cfg(mapping, spec_config=spec, offload=False),
                _llm_args(offload=False),
                (10, 3),
            )
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
        deployment.check_deployment(
            "mistral_large_4_nvfp4__sm_103__dep",
            _model_cfg(ctx_mapping, spec_config=None, offload=False),
            _llm_args(offload=False),
            (10, 3),
        )
        with pytest.raises(NoTarget, match="TRTLLM_DISAGG_ROLE=generation"):
            deployment.check_deployment(
                "mistral_large_4_nvfp4__sm_103__dep",
                _model_cfg(ctx_mapping, spec_config=spec, offload=True),
                _llm_args(offload=True),
                (10, 3),
            )

        # Cache manager __init__ reaches native super().__init__ on both matched GEN (prefetch)
        # and CTX (dense sync).
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")
        with pytest.raises(RuntimeError, match="reached_native_super_init"):
            prefetch_cls(
                kv_cfg,
                CacheTypeCpp.SELFKONLY,
                num_layers=72,
                num_kv_heads=1,
                head_dim=576,
                tokens_per_block=32,
                max_seq_len=1048584,
                max_batch_size=32,
                mapping=mapping,
                dtype=DataType.FP8,
                spec_config=spec,
                sparse_attention_config=gen_sparse,
                pretrained_config=pretrained,
                is_disagg=True,
                disable_overlap_scheduler=False,
            )
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
        with pytest.raises(RuntimeError, match="reached_native_super_init"):
            sync_cls(
                kv_cfg,
                CacheTypeCpp.SELFKONLY,
                num_layers=72,
                num_kv_heads=1,
                head_dim=576,
                tokens_per_block=32,
                max_seq_len=LOGICAL_MAX_SEQ_LEN,
                max_batch_size=128,
                mapping=ctx_mapping,
                dtype=DataType.FP8,
                spec_config=None,
                sparse_attention_config=ctx_sparse,
                pretrained_config=pretrained,
                is_disagg=True,
                disable_overlap_scheduler=False,
            )

    assert super_calls == [
        (3, True, True, 3),
        (3, False, False, 0),
        (12, True, True, 12),
        (12, False, False, 0),
        (24, True, True, 24),
        (24, False, False, 0),
        (33, True, True, 33),
        (33, False, False, 0),
        (39, True, True, 39),
        (39, False, False, 0),
        (45, True, True, 45),
        (45, False, False, 0),
    ]

    # Cache manager rejects unsupported custom _sparse_handoff_depth subclasses directly.
    for bad_depth in (0, 1, 4, 46, 60):

        class _UnsupportedDepthManager(MistralLarge4CacheManager):
            _sparse_handoff_depth = bad_depth

        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
        with pytest.raises(NotImplementedError, match="depth in"):
            _UnsupportedDepthManager(
                kv_cfg,
                CacheTypeCpp.SELFKONLY,
                num_layers=72,
                num_kv_heads=1,
                head_dim=576,
                tokens_per_block=32,
                max_seq_len=LOGICAL_MAX_SEQ_LEN,
                max_batch_size=32,
                mapping=ctx_mapping,
                dtype=DataType.FP8,
                spec_config=None,
                sparse_attention_config=ctx_sparse,
                pretrained_config=pretrained,
                is_disagg=True,
                disable_overlap_scheduler=False,
            )


def test_multidepth_sparse_decode_slot_offset_arithmetic() -> None:
    """SparseDecode origins, offsets, leaders, followers, and order across depths 3/12/24/33/39/45."""
    import torch

    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep.sparse_decode import (  # noqa: E501
        SparseDecode,
    )

    max_batch_size = 4
    slots_per_layer = 12320
    expected_singletons = {
        3: (),
        12: (),
        24: (),
        33: (31,),
        39: (23, 27, 31),
        45: (19, 23, 27, 31),
    }
    for depth in (3, 12, 24, 33, 39, 45):
        layout = plan_sparse_layout(_SOURCES, _INDEXERS, depth=depth)
        # Non-trivial reversed physical buffer permutation inside the shared arena.
        permuted_layers = list(reversed(layout.offloaded))
        origins = {layer: idx * slots_per_layer for idx, layer in enumerate(permuted_layers)}
        arena = torch.empty(
            (max_batch_size * depth * slots_per_layer, 1, 1, 656), dtype=torch.uint8
        )

        class _StubManager:
            def __init__(self) -> None:
                self.sparse_layout = layout
                self.max_batch_size = max_batch_size
                self._prefetch_sparse_followers = False

            def sparse_arena(self) -> tuple[torch.Tensor, dict[int, int]]:
                return arena, dict(origins)

            def fetch_sparse_indices(self, *args, **kwargs):
                return None

        cache = SparseDecode(_StubManager())
        assert cache.order == layout.offloaded
        assert cache.lease_rows == depth * slots_per_layer
        assert cache.member_rows == slots_per_layer
        assert cache.fetch_stream is None
        assert cache.ready == {}

        expected_leaders = {layer: group[0] for group in layout.groups for layer in group}
        expected_followers = {group[0]: group[1:] for group in layout.groups if len(group) > 1}
        assert cache.leaders == expected_leaders
        assert cache.followers == expected_followers
        for singleton in expected_singletons[depth]:
            assert cache.leaders[singleton] == singleton
            assert cache.offsets[singleton] == 0
            assert singleton not in cache.followers

        # Validate both write-slot leader-relative offset and incremental select() step displacement.
        for group in layout.groups:
            leader = group[0]
            assert cache.offsets[leader] == 0
            for lease in range(max_batch_size):
                leader_slot = lease * cache.lease_rows + origins[leader] + 17
                # Write slots stay leader-relative; adding cache.offsets[member] reaches member's row.
                for member in group:
                    expected_slot = lease * cache.lease_rows + origins[member] + 17
                    assert leader_slot + cache.offsets[member] == expected_slot
                    assert (expected_slot % cache.lease_rows) - origins[member] == 17
                # Incremental select() transitions advance from previous member to current member.
                cur_slot = leader_slot
                for prev_member, cur_member in zip(group, group[1:]):
                    assert (
                        0
                        <= (cur_slot % cache.lease_rows) - origins[prev_member]
                        < cache.member_rows
                    )
                    cur_slot = cur_slot + (origins[cur_member] - origins[prev_member])
                    expected_slot = lease * cache.lease_rows + origins[cur_member] + 17
                    assert cur_slot == expected_slot
                    assert (
                        0 <= (cur_slot % cache.lease_rows) - origins[cur_member] < cache.member_rows
                    )


def test_sparse_follower_prefetch_env_manager_and_deployment_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default-ON sparse GEN prefetch, explicit '0' opt-out, subclasses, and CTX/GEN guards."""
    mapping = _dep_mapping(8)
    ctx_mapping = _dep_mapping(4)
    spec = _native_dspark_config()
    pretrained = MistralLarge4Config(
        num_hidden_layers=72,
        kv_source_layers=_SOURCES,
        index_sharing=_INDEX_SHARING,
    )
    gen_sparse = DeepSeekSparseAttentionConfig(
        index_n_heads=32, index_head_dim=128, index_topk=2048, enable_kv_cache_offload=True
    )
    ctx_sparse = DeepSeekSparseAttentionConfig(
        index_n_heads=32, index_head_dim=128, index_topk=2048, enable_kv_cache_offload=False
    )
    kv_cfg = KvCacheConfig(use_kv_cache_manager_v2=True, dtype="fp8_ds_mla", tokens_per_block=32)

    # 1. Default dense mode (HANDOFF_DEPTH unset): unset / empty / whitespace / '0' all return False.
    monkeypatch.delenv(SPARSE_HANDOFF_DEPTH_ENV, raising=False)
    monkeypatch.delenv("TRTLLM_DISAGG_ROLE", raising=False)
    for off_val in (None, "", "   ", "0", " 0 "):
        if off_val is None:
            monkeypatch.delenv(SPARSE_PREFETCH_FOLLOWERS_ENV, raising=False)
        else:
            monkeypatch.setenv(SPARSE_PREFETCH_FOLLOWERS_ENV, off_val)
        assert requested_sparse_prefetch_followers() is False
        assert (
            resolve_dep_kv_cache_manager_cls(allow_sparse_handoff=True)
            is MistralLarge4PerfCacheManager
        )

    # 2. Invalid values fail loudly with ValueError across env parser, hook resolver, deployment.
    for bad in ("true", "false", "2", "-1", "yes", "on", "01"):
        monkeypatch.setenv(SPARSE_PREFETCH_FOLLOWERS_ENV, bad)
        with pytest.raises(ValueError, match=SPARSE_PREFETCH_FOLLOWERS_ENV):
            requested_sparse_prefetch_followers()
        with pytest.raises(ValueError, match=SPARSE_PREFETCH_FOLLOWERS_ENV):
            resolve_dep_kv_cache_manager_cls(allow_sparse_handoff=True)
        with pytest.raises(NoTarget, match=SPARSE_PREFETCH_FOLLOWERS_ENV):
            deployment.check_deployment(
                "mistral_large_4_nvfp4__sm_103__dep",
                _model_cfg(mapping, spec_config=spec, offload=False),
                _llm_args(offload=False),
                (10, 3),
            )

    # 3. Setting PREFETCH=1 without HANDOFF_DEPTH fails loudly with ValueError / NoTarget.
    monkeypatch.delenv(SPARSE_HANDOFF_DEPTH_ENV, raising=False)
    monkeypatch.setenv(SPARSE_PREFETCH_FOLLOWERS_ENV, "1")
    with pytest.raises(ValueError, match=SPARSE_HANDOFF_DEPTH_ENV):
        requested_sparse_prefetch_followers()
    with pytest.raises(ValueError, match=SPARSE_HANDOFF_DEPTH_ENV):
        resolve_dep_kv_cache_manager_cls(allow_sparse_handoff=True)
    with pytest.raises(NoTarget, match=SPARSE_HANDOFF_DEPTH_ENV):
        deployment.check_deployment(
            "mistral_large_4_nvfp4__sm_103__dep",
            _model_cfg(mapping, spec_config=spec, offload=True),
            _llm_args(offload=True),
            (10, 3),
        )
    # Explicit prefetch_sparse_followers=True without depth or non-bool also raises ValueError.
    monkeypatch.delenv(SPARSE_PREFETCH_FOLLOWERS_ENV, raising=False)
    with pytest.raises(ValueError, match="sparse handoff depth"):
        resolve_dep_kv_cache_manager_cls(allow_sparse_handoff=True, prefetch_sparse_followers=True)
    with pytest.raises(ValueError, match="must be a bool"):
        resolve_dep_kv_cache_manager_cls(
            allow_sparse_handoff=True,
            sparse_handoff_depth=24,
            prefetch_sparse_followers=1,  # type: ignore[arg-type]
        )
    with pytest.raises(NotImplementedError, match="only on SM103 DEP"):
        resolve_dep_kv_cache_manager_cls(allow_sparse_handoff=False, prefetch_sparse_followers=True)

    # 4. Per-depth manager selection: unset/empty/'1' -> default-ON prefetch on CUDA-graph GEN,
    # '0' -> explicit opt-out sync class, always OFF on CTX/non-DEP, and strict CTX validation.
    expected_classes = {
        3: (
            MistralLarge4SparseHandoffPerfCacheManager,
            MistralLarge4SparseHandoffDepth3PrefetchPerfCacheManager,
        ),
        12: (
            MistralLarge4SparseHandoffDepth12PerfCacheManager,
            MistralLarge4SparseHandoffDepth12PrefetchPerfCacheManager,
        ),
        24: (
            MistralLarge4SparseHandoffDepth24PerfCacheManager,
            MistralLarge4SparseHandoffDepth24PrefetchPerfCacheManager,
        ),
        33: (
            MistralLarge4SparseHandoffDepth33PerfCacheManager,
            MistralLarge4SparseHandoffDepth33PrefetchPerfCacheManager,
        ),
        39: (
            MistralLarge4SparseHandoffDepth39PerfCacheManager,
            MistralLarge4SparseHandoffDepth39PrefetchPerfCacheManager,
        ),
        45: (
            MistralLarge4SparseHandoffDepth45PerfCacheManager,
            MistralLarge4SparseHandoffDepth45PrefetchPerfCacheManager,
        ),
    }

    super_calls: list[tuple[int, bool, bool, int]] = []

    def _stop_before_native(self, *args, **kwargs):
        super_calls.append(
            (
                type(self)._sparse_handoff_depth,
                type(self)._prefetch_sparse_followers,
                self._supports_dspark_sparse_offload,
                len(self.sparse_layout.offloaded) if self.sparse_layout is not None else 0,
            )
        )
        raise RuntimeError("reached_native_super_init")

    monkeypatch.setattr(cache_manager.DSACacheManagerV2, "__init__", _stop_before_native)
    monkeypatch.setattr(cache_manager, "get_sm_version", lambda: 103)
    monkeypatch.setattr(
        cache_manager,
        "_ml4_sparse_runtime_prerequisites_missing",
        lambda *, require_gen_apis: [],
    )

    for depth, (sync_cls, prefetch_cls) in expected_classes.items():
        monkeypatch.setenv(SPARSE_HANDOFF_DEPTH_ENV, str(depth))
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")

        # Explicit PREFETCH='0' opts out cleanly to the non-prefetch class.
        monkeypatch.setenv(SPARSE_PREFETCH_FOLLOWERS_ENV, "0")
        assert requested_sparse_prefetch_followers() is False
        assert resolve_dep_kv_cache_manager_cls(allow_sparse_handoff=True) is sync_cls
        assert (
            build_dep_runtime_hooks(
                mapping, use_cuda_graph=True, allow_sparse_handoff=True
            ).kv_cache_manager_cls
            is sync_cls
        )
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
        deployment.check_deployment(
            "mistral_large_4_nvfp4__sm_103__dep",
            _model_cfg(ctx_mapping, spec_config=None, offload=False),
            _llm_args(offload=False),
            (10, 3),
        )
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")

        # Native default-ON when PREFETCH env is unset or empty: GEN CUDA-graph enables prefetch
        # with zero new env vars, while matched CTX dense keeps prefetch OFF and passes deployment.
        for default_on_val in (None, "", "   "):
            if default_on_val is None:
                monkeypatch.delenv(SPARSE_PREFETCH_FOLLOWERS_ENV, raising=False)
            else:
                monkeypatch.setenv(SPARSE_PREFETCH_FOLLOWERS_ENV, default_on_val)
            assert requested_sparse_prefetch_followers() is True
            assert resolve_dep_kv_cache_manager_cls(allow_sparse_handoff=True) is prefetch_cls
            assert (
                build_dep_runtime_hooks(
                    mapping, use_cuda_graph=True, allow_sparse_handoff=True
                ).kv_cache_manager_cls
                is prefetch_cls
            )
            assert (
                build_dep_runtime_hooks(
                    ctx_mapping, use_cuda_graph=False, allow_sparse_handoff=True
                ).kv_cache_manager_cls
                is sync_cls
            )
            monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
            assert (
                build_dep_runtime_hooks(
                    ctx_mapping, use_cuda_graph=True, allow_sparse_handoff=True
                ).kv_cache_manager_cls
                is sync_cls
            )
            # CTX dense with HANDOFF_DEPTH set and PREFETCH unset/empty MUST pass cleanly.
            deployment.check_deployment(
                "mistral_large_4_nvfp4__sm_103__dep",
                _model_cfg(ctx_mapping, spec_config=None, offload=False),
                _llm_args(offload=False),
                (10, 3),
            )
            monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")
            deployment.check_deployment(
                "mistral_large_4_nvfp4__sm_103__dep",
                _model_cfg(mapping, spec_config=spec, offload=True),
                _llm_args(offload=True),
                (10, 3),
            )

        # Explicit PREFETCH='1' on GEN CUDA-graph SM103 DEP selects the cached prefetch subclass
        # and continues to fail loudly on dense CTX in deployment.check_deployment.
        monkeypatch.setenv(SPARSE_PREFETCH_FOLLOWERS_ENV, "1")
        assert requested_sparse_prefetch_followers() is True
        assert resolve_dep_kv_cache_manager_cls(allow_sparse_handoff=True) is prefetch_cls
        assert (
            resolve_dep_kv_cache_manager_cls(
                allow_sparse_handoff=True,
                sparse_handoff_depth=depth,
                prefetch_sparse_followers=True,
            )
            is prefetch_cls
        )
        assert issubclass(prefetch_cls, MistralLarge4PerfCacheManager)
        assert prefetch_cls._sparse_handoff_depth == depth
        assert prefetch_cls._prefetch_sparse_followers is True
        assert (
            build_dep_runtime_hooks(
                mapping, use_cuda_graph=True, allow_sparse_handoff=True
            ).kv_cache_manager_cls
            is prefetch_cls
        )
        # Non-SM103-DEP callers (TP/TEP or allow_sparse_handoff=False) stay dense/off.
        assert (
            build_dep_runtime_hooks(
                mapping, use_cuda_graph=True, allow_sparse_handoff=False, perf_hooks=True
            ).kv_cache_manager_cls
            is MistralLarge4PerfCacheManager
        )
        assert (
            build_tp_runtime_hooks(
                mapping, use_cuda_graph=True, perf_hooks=True
            ).kv_cache_manager_cls
            is MistralLarge4PerfCacheManager
        )
        assert (
            build_tep_runtime_hooks(
                mapping, use_cuda_graph=True, perf_hooks=True
            ).kv_cache_manager_cls
            is MistralLarge4PerfCacheManager
        )

        # Matched CTX side (use_cuda_graph=False or role='context') keeps prefetch OFF.
        assert (
            build_dep_runtime_hooks(
                ctx_mapping, use_cuda_graph=False, allow_sparse_handoff=True
            ).kv_cache_manager_cls
            is sync_cls
        )
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
        assert (
            build_dep_runtime_hooks(
                ctx_mapping, use_cuda_graph=True, allow_sparse_handoff=True
            ).kv_cache_manager_cls
            is sync_cls
        )
        # deployment.check_deployment rejects explicit PREFETCH=1 on dense CTX and accepts GEN.
        with pytest.raises(NoTarget, match=SPARSE_PREFETCH_FOLLOWERS_ENV):
            deployment.check_deployment(
                "mistral_large_4_nvfp4__sm_103__dep",
                _model_cfg(ctx_mapping, spec_config=None, offload=False),
                _llm_args(offload=False),
                (10, 3),
            )
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")
        deployment.check_deployment(
            "mistral_large_4_nvfp4__sm_103__dep",
            _model_cfg(mapping, spec_config=spec, offload=True),
            _llm_args(offload=True),
            (10, 3),
        )

        # Prefetch manager __init__ reaches super().__init__ on GEN sparse offload and keeps
        # all SM103 DEP / DSpark / 1M / 32-token / single-beam / non-Helix / non-CTX guards.
        with pytest.raises(RuntimeError, match="reached_native_super_init"):
            prefetch_cls(
                kv_cfg,
                CacheTypeCpp.SELFKONLY,
                num_layers=72,
                num_kv_heads=1,
                head_dim=576,
                tokens_per_block=32,
                max_seq_len=1048584,
                max_batch_size=32,
                mapping=mapping,
                dtype=DataType.FP8,
                spec_config=spec,
                sparse_attention_config=gen_sparse,
                pretrained_config=pretrained,
                is_disagg=True,
                disable_overlap_scheduler=False,
            )
        # Rejected when instantiated without sparse offload (dense CTX).
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
        with pytest.raises(NotImplementedError, match="prefetch"):
            prefetch_cls(
                kv_cfg,
                CacheTypeCpp.SELFKONLY,
                num_layers=72,
                num_kv_heads=1,
                head_dim=576,
                tokens_per_block=32,
                max_seq_len=LOGICAL_MAX_SEQ_LEN,
                max_batch_size=128,
                mapping=ctx_mapping,
                dtype=DataType.FP8,
                spec_config=None,
                sparse_attention_config=ctx_sparse,
                pretrained_config=pretrained,
                is_disagg=True,
                disable_overlap_scheduler=False,
            )

    assert super_calls == [
        (3, True, True, 3),
        (12, True, True, 12),
        (24, True, True, 24),
        (33, True, True, 33),
        (39, True, True, 39),
        (45, True, True, 45),
    ]

    # Prefetch subclass with unsupported depth still fails loudly even with sparse_layout.
    class _BadDepthPrefetchManager(MistralLarge4CacheManager):
        _sparse_handoff_depth = 6
        _prefetch_sparse_followers = True

    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")
    with pytest.raises(NotImplementedError, match="prefetch"):
        _BadDepthPrefetchManager(
            kv_cfg,
            CacheTypeCpp.SELFKONLY,
            num_layers=72,
            num_kv_heads=1,
            head_dim=576,
            tokens_per_block=32,
            max_seq_len=1048584,
            max_batch_size=32,
            mapping=mapping,
            dtype=DataType.FP8,
            spec_config=spec,
            sparse_attention_config=gen_sparse,
            pretrained_config=pretrained,
            is_disagg=True,
            disable_overlap_scheduler=False,
        )


def test_steady_dsa_metadata_sparse_offload_equivalence_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`MistralLarge4SteadyDSAMetadata` snapshots and runs steady decode steps with
    `sparse_offload_state`, stays bit-identical to full `prepare()`, and falls back cleanly
    without premature mutation on churn/span overflow."""
    import numpy as np
    import torch

    from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4 import runtime_hooks as rh
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
        CUDA_GRAPH_DUMMY_REQUEST_ID,
    )

    n_cols = 32
    tpb = 32
    num_blocks = 128
    page_scale = 2

    def _make_setup(req_ids: list[int], host_kv: torch.Tensor, slot_map: dict[int, int]):
        events: list[tuple] = []
        row_map = {100: 2, 101: 0, 102: 3, 103: 1, 104: 4}
        sparse_state = SimpleNamespace(
            prepared=True,
            batch_rows=torch.full((6,), -1, dtype=torch.int32),
            active_request_count=torch.zeros((1,), dtype=torch.int32),
            selected_history_units=torch.full((6, 8), 99, dtype=torch.int32),
            fetched_indices={1: torch.full((6, 1, 8), 99, dtype=torch.int32)},
            write_indices={1: torch.full((6, 1, 10), 99, dtype=torch.int32)},
        )

        class _FakeMapper:
            def get_copy_index(self, rids, _num_ctx, _beam):
                return torch.tensor([slot_map[r] for r in rids], dtype=torch.int32)

        class _FakeCacheMgr:
            _enable_kv_cache_offload = True
            _sparse_batch_prepared = True
            _sparse_verify_tokens = 4
            host_kv_cache_block_offsets = host_kv
            index_mapper = _FakeMapper()
            tokens_per_block = tpb
            max_seq_len = 2048
            indexer_k_cache_page_scale = page_scale

            def __init__(self) -> None:
                self.num_blocks = num_blocks

            def _is_sparse_padding(self, rid: int) -> bool:
                return 0 <= CUDA_GRAPH_DUMMY_REQUEST_ID - rid < 2 * self._sparse_verify_tokens

            def copy_batch_block_offsets(self, _dst, rids, *_args, **_kw):
                events.append(("copy_batch_block_offsets", list(rids)))

            def get_pool_block_indices(self, num_seqs, *, request_ids, num_contexts, beam_width):
                del num_contexts, beam_width
                idx = self.index_mapper.get_copy_index(request_ids, 0, 1).long()
                assert idx.numel() == num_seqs
                return host_kv[0, idx, 0, :].clamp(min=0, max=self.num_blocks - 1).to(torch.int32)

            def prepare_sparse_batch(self, rids):
                events.append(("prepare_sparse_batch", list(rids)))
                padding = False
                for rid in rids:
                    if self._is_sparse_padding(rid):
                        padding = True
                    elif padding:
                        raise ValueError("CUDA-graph dummy requests must form a trailing suffix")

            def prepare_sparse_offload(self, state, rids, *, beam_width):
                assert beam_width == 1
                events.append(("prepare_sparse_offload", list(rids), beam_width))
                live_rids = [r for r in rids if not self._is_sparse_padding(r)]
                assert all(self._is_sparse_padding(r) for r in rids[len(live_rids) :])
                rows = [row_map[r] for r in live_rids] + [-1] * (
                    state.batch_rows.numel() - len(live_rids)
                )
                state.batch_rows.copy_(torch.tensor(rows, dtype=torch.int32))
                state.active_request_count.fill_(len(live_rids))
                state.selected_history_units.fill_(-1)
                state.fetched_indices[1].fill_(-1)
                state.write_indices[1].fill_(-1)
                state.prepared = True

        mgr = _FakeCacheMgr()
        md = object.__new__(rh.MistralLarge4SteadyDSAMetadata)
        b = len(req_ids)
        md.__dict__.update(
            _ml4_steady_dsa_snapshot=None,
            _ml4_bt_stage_ring=[],
            _ml4_bt_stage_events=[],
            _ml4_bt_stage_idx=0,
            _ml4_bt_stage_cap=0,
            _ml4_ix_row_event=None,
            kv_cache_manager=mgr,
            draft_kv_cache_manager=None,
            is_cuda_graph=True,
            _num_contexts=0,
            _num_generations=b,
            _seq_lens=torch.full((b,), 4, dtype=torch.int32),
            _seq_lens_kv=torch.full((b,), 4, dtype=torch.int32),
            beam_width=1,
            enable_helix=False,
            ragged_verify_lens=None,
            enable_ragged_verification=False,
            device_windows_mode=False,
            sparse_offload_state=sparse_state,
            skip_indexer_for_gen_reqs=False,
            fp4_mla_state=None,
            mixed_precision_high_block_table=None,
            kv_cache_params=SimpleNamespace(
                use_cache=True,
                num_cached_tokens_per_seq=[0] * b,
                num_extra_kv_tokens=0,
                use_full_generation_page_table=False,
            ),
            use_expanded_buffers_for_mtp=False,
            expand_for_dsl=False,
            draft_indexer_k_cache_block_offsets=None,
            request_ids=list(req_ids),
            enable_indexer_skip=False,
            num_sparse_topk=2048,
            enable_context_mla_with_cached_kv=False,
            max_gen_seq_len=4,
            kv_lens=torch.zeros(b, dtype=torch.int32),
            kv_lens_cuda=torch.zeros(b, dtype=torch.int32),
            prompt_lens_cpu=torch.zeros(b, dtype=torch.int32),
            prompt_lens_cuda=torch.zeros(b, dtype=torch.int32),
            host_total_kv_lens=torch.zeros(2, dtype=torch.int64),
            host_request_types=torch.zeros(b, dtype=torch.int32),
            kv_cache_block_offsets=torch.zeros((1, b, 2, n_cols), dtype=torch.int32),
            host_indexer_k_cache_block_offsets=torch.zeros((b, n_cols), dtype=torch.int32),
            indexer_k_cache_block_offsets=torch.zeros((b, n_cols), dtype=torch.int32),
            block_table=torch.full((b, n_cols), -1, dtype=torch.int32),
            _steady_block_table_keys=(None, None),
        )
        return md, mgr, sparse_state, events

    host_kv = torch.full((1, 6, 1, n_cols), -1, dtype=torch.int32)
    host_kv[0, 0, 0, :3] = torch.tensor([10, 11, 12], dtype=torch.int32)
    host_kv[0, 1, 0, :2] = torch.tensor([20, 21], dtype=torch.int32)
    host_kv[0, 2, 0, :4] = torch.tensor([30, 31, 32, 33], dtype=torch.int32)
    host_kv[0, 3, 0, :3] = torch.tensor([40, 41, 42], dtype=torch.int32)
    host_kv[0, 4, 0, :5] = torch.tensor([50, 51, 52, 53, 54], dtype=torch.int32)
    host_kv[0, 5, 0, :1] = torch.tensor([0], dtype=torch.int32)
    slot_map = {100: 0, 101: 1, 102: 2, 103: 3, 104: 4, CUDA_GRAPH_DUMMY_REQUEST_ID: 5}

    md, mgr, state, events = _make_setup([100, 101, 102, 103], host_kv, slot_map)

    # _can_snapshot_steady_dsa allows sparse_offload_state iff _enable_kv_cache_offload is True.
    assert md._can_snapshot_steady_dsa() is True
    mgr._enable_kv_cache_offload = False
    assert md._can_snapshot_steady_dsa() is False
    mgr._enable_kv_cache_offload = True
    assert md._can_snapshot_steady_dsa() is True

    # Seed initial snapshot and buffers from step 0 (matching full prepare()).
    init_nb = [3, 2, 4, 3]
    for s, rid in enumerate((100, 101, 102, 103)):
        row_vals = host_kv[0, slot_map[rid], 0].clamp(0, num_blocks - 1)
        md.host_indexer_k_cache_block_offsets[s] = row_vals * page_scale
        md.indexer_k_cache_block_offsets[s] = row_vals * page_scale
        md.block_table[s, : init_nb[s]] = row_vals[: init_nb[s]]
    raw_init = np.stack(
        [host_kv.numpy()[0, slot_map[r], 0, :] for r in (100, 101, 102, 103)], axis=0
    ).copy()
    md._ml4_steady_dsa_snapshot = rh._SteadyDsaSnapshot(
        request_ids=(100, 101, 102, 103),
        raw_blocks=raw_init,
        num_blocks=list(init_nb),
        max_blocks=4,
        tokens_per_step=4,
    )
    assert md.supports_steady_decode_step is True

    # Step 1: surviving req 100 grows by 1 block, req 101 churns to req 104 (5 blocks).
    host_kv[0, 0, 0, 3] = 13
    step1_reqs = [100, 104, 102, 103]
    step1_kv_lens = [128, 160, 128, 96]
    md.request_ids = list(step1_reqs)

    monkeypatch.setattr(AttentionMetadata, "prepare", lambda _self: None)
    monkeypatch.setattr(md, "_invalidate_mla_scheduler_buffers", lambda: None)
    monkeypatch.setattr(md, "_invalidate_pool_view_cache", lambda: None)
    monkeypatch.setattr(md, "_bind_runtime_views", lambda **_kw: None)
    monkeypatch.setattr(rh, "get_model_extra_attrs", lambda: object())
    monkeypatch.setattr(rh.h2d_cache, "forget", lambda _t: None)
    monkeypatch.setattr(rh.step_inputs, "is_open", lambda: False)
    monkeypatch.setattr(rh.step_inputs, "copy_", lambda dst, src: dst.copy_(src))
    monkeypatch.setattr(rh, "maybe_pin_memory", lambda t: t)

    orig_validate = md._validate_dsa_sparse_offload_batch

    def _spy_validate():
        events.append(("validate_sparse", state.prepared))
        orig_validate()

    monkeypatch.setattr(md, "_validate_dsa_sparse_offload_batch", _spy_validate)
    monkeypatch.setattr(
        md,
        "prepare",
        lambda: (_ for _ in ()).throw(AssertionError("steady sparse step must not call prepare()")),
    )

    md.prepare_steady_decode_step(step1_kv_lens, prompt_lens=[80, 140, 110, 88])

    # Verify exact sparse lifecycle call order and state refresh.
    assert [e[0] for e in events] == [
        "validate_sparse",
        "prepare_sparse_batch",
        "copy_batch_block_offsets",
        "prepare_sparse_offload",
    ]
    assert events[1] == ("prepare_sparse_batch", step1_reqs)
    assert events[3] == ("prepare_sparse_offload", step1_reqs, 1)
    assert state.prepared is True
    assert state.selected_history_units.eq(-1).all()
    assert state.fetched_indices[1].eq(-1).all()
    assert state.write_indices[1].eq(-1).all()

    # Compare bit-identically against full DSAtrtllmAttentionMetadata prepare logic on step 1.
    ref_md, ref_mgr, ref_state, _ = _make_setup(step1_reqs, host_kv, slot_map)
    ref_md.kv_cache_params.num_cached_tokens_per_seq = [kl - 4 for kl in step1_kv_lens]
    ref_md.prepare_for_indexer_k_cache()
    ref_mgr.prepare_sparse_offload(ref_state, step1_reqs, beam_width=1)

    assert torch.equal(md.indexer_k_cache_block_offsets, ref_md.indexer_k_cache_block_offsets)
    assert torch.equal(md.block_table[:, :5], ref_md.block_table[:, :5])
    assert torch.equal(state.batch_rows, ref_state.batch_rows)
    assert state.active_request_count.item() == 4

    # (a) `_sparse_batch_prepared=False` forces clean fallback to full `prepare()` before
    # diffing potentially stale host_kv_cache_block_offsets or mutating sparse_offload_state.
    events.clear()
    mgr._sparse_batch_prepared = False
    assert state.prepared is True
    assert md._try_prepare_steady_dsa(step1_kv_lens) is False
    assert state.prepared is True
    assert events == []
    fallback_unprepared: list[str] = []
    monkeypatch.setattr(md, "prepare", lambda: fallback_unprepared.append("full_prepare"))
    md.prepare_steady_decode_step(step1_kv_lens)
    assert fallback_unprepared == ["full_prepare"]
    assert md._ml4_steady_dsa_snapshot is None
    assert state.prepared is True
    assert events == []
    mgr._sparse_batch_prepared = True

    # Restore snapshot at step 1 to exercise (b) trailing CUDA-graph dummy padding and
    # (c) `enable_indexer_skip` short-graph boundary fallback.
    md._ml4_steady_dsa_snapshot = rh._SteadyDsaSnapshot(
        request_ids=tuple(step1_reqs),
        raw_blocks=np.stack(
            [host_kv.numpy()[0, slot_map[r], 0, :] for r in step1_reqs], axis=0
        ).copy(),
        num_blocks=[4, 5, 4, 3],
        max_blocks=5,
        tokens_per_step=4,
    )
    monkeypatch.setattr(
        md,
        "prepare",
        lambda: (_ for _ in ()).throw(
            AssertionError("padded steady sparse step must not call prepare()")
        ),
    )

    # (b) Trailing CUDA-graph dummy padding (live=3 < b=4) stays on steady path and maps
    # live rows to their Batch rows and trailing dummy slot + tail capacity to -1.
    padded_reqs = [100, 104, 102, CUDA_GRAPH_DUMMY_REQUEST_ID]
    padded_kv_lens = [128, 160, 128, 4]
    md.request_ids = list(padded_reqs)
    events.clear()
    md.prepare_steady_decode_step(padded_kv_lens, prompt_lens=[80, 140, 110, 0])
    assert [e[0] for e in events] == [
        "validate_sparse",
        "prepare_sparse_batch",
        "copy_batch_block_offsets",
        "prepare_sparse_offload",
    ]
    assert events[1] == ("prepare_sparse_batch", padded_reqs)
    assert events[3] == ("prepare_sparse_offload", padded_reqs, 1)
    assert state.prepared is True
    assert state.active_request_count.item() == 3
    assert state.batch_rows.tolist() == [2, 4, 3, -1, -1, -1]
    ref_pad_md, ref_pad_mgr, ref_pad_state, _ = _make_setup(padded_reqs, host_kv, slot_map)
    ref_pad_md.kv_cache_params.num_cached_tokens_per_seq = [kl - 4 for kl in padded_kv_lens]
    ref_pad_md.prepare_for_indexer_k_cache()
    ref_pad_mgr.prepare_sparse_offload(ref_pad_state, padded_reqs, beam_width=1)
    assert torch.equal(md.indexer_k_cache_block_offsets, ref_pad_md.indexer_k_cache_block_offsets)
    assert torch.equal(md.block_table[:, :5], ref_pad_md.block_table[:, :5])
    assert torch.equal(state.batch_rows, ref_pad_state.batch_rows)

    # (c) `enable_indexer_skip` short-graph boundary (`max_kv_len <= num_sparse_topk - num_extra`)
    # falls back cleanly without mutating sparse_offload_state.
    events.clear()
    md.enable_indexer_skip = True
    md.num_sparse_topk = 160
    md.kv_cache_params.num_extra_kv_tokens = 0
    assert md._try_prepare_steady_dsa(padded_kv_lens) is False
    assert state.prepared is True
    assert events == []
    # Strictly above boundary passes steady path.
    md.num_sparse_topk = 159
    assert md._try_prepare_steady_dsa(padded_kv_lens) is True
    assert state.prepared is True
    md.enable_indexer_skip = False
    md.num_sparse_topk = 2048

    # Full-batch churn fallback: _try_prepare_steady_dsa returns False BEFORE touching
    # sparse_offload_state.prepared or invoking sparse batch validation/prepare, then
    # prepare_steady_decode_step falls back cleanly to full prepare().
    events.clear()
    fallback_calls: list[str] = []
    md.request_ids = [200, 201, 202, 203]
    assert state.prepared is True
    assert md._try_prepare_steady_dsa([128, 128, 128, 128]) is False
    assert state.prepared is True
    assert events == []

    monkeypatch.setattr(md, "prepare", lambda: fallback_calls.append("full_prepare"))
    md.prepare_steady_decode_step([128, 128, 128, 128])
    assert fallback_calls == ["full_prepare"]
    assert md._ml4_steady_dsa_snapshot is None

    # Span overflow fallback: also returns False without mutating sparse_offload_state.prepared.
    md._ml4_steady_dsa_snapshot = rh._SteadyDsaSnapshot(
        request_ids=tuple(step1_reqs),
        raw_blocks=np.stack(
            [host_kv.numpy()[0, slot_map[r], 0, :] for r in step1_reqs], axis=0
        ).copy(),
        num_blocks=[4, 5, 4, 3],
        max_blocks=5,
        tokens_per_step=4,
    )
    md.request_ids = list(step1_reqs)
    host_kv[0, 0, 0, :32] = torch.arange(1, 33, dtype=torch.int32)
    monkeypatch.setattr(md, "DSA_BLOCK_PATCH_MAX_SPAN", 4)
    events.clear()
    assert md._try_prepare_steady_dsa(step1_kv_lens) is False
    assert state.prepared is True
    assert events == []


def test_disagg_gen_hbm_admission_auto_activation_and_readback_invariance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default disagg DEP GEN keeps kv_balanced_admission=False (native bucket-first DefaultADPRouter)
    while attaching & bucket-configuring Ml4HbmAwareAdmissionPlanner for explicit opt-in."""
    from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_mod
    from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import (
        ConversationAwareADPRouter,
        DefaultADPRouter,
    )
    from tensorrt_llm.llmapi.llm_args import AttentionDpConfig

    info_logs: list[str] = []
    monkeypatch.setattr(
        py_executor_mod.logger, "info", lambda msg, *a, **kw: info_logs.append(str(msg))
    )

    def _make_engine(hooks, *, padded: bool = True, batch_sizes: list[int] | None = None):
        return SimpleNamespace(
            enable_overlap_headroom=False,
            cuda_graph_config=object() if padded else None,
            cuda_graph_padding_enabled=padded,
            cuda_graph_batch_sizes=list(batch_sizes)
            if batch_sizes is not None
            else [16, 4, 18, 8, 20, 12, 24, 32],
            model=SimpleNamespace(runtime_hooks=hooks),
        )

    def _make_executor(
        *,
        transceiver: object | None,
        enable_block_reuse: bool | None,
        attention_dp_config: AttentionDpConfig | None,
        tp_size: int = 4,
    ):
        kv_mgr = (
            SimpleNamespace(enable_block_reuse=enable_block_reuse)
            if enable_block_reuse is not None
            else None
        )
        return SimpleNamespace(
            dist=SimpleNamespace(tp_size=tp_size, tp_rank=0, has_cp_helix=False),
            kv_cache_manager=kv_mgr,
            kv_cache_transceiver=transceiver,
            llm_args=SimpleNamespace(attention_dp_config=attention_dp_config),
            async_transfer_manager=None,
        )

    # (a) Disagg DEP GEN with attention_dp_config=None -> does NOT auto-activate
    # DefaultADPRouter.kv_balanced_admission (keeps native bucket-first min-heap routing),
    # while attaching the planner and keeping llm_args.attention_dp_config strictly None.
    gen_hooks = build_dep_runtime_hooks(
        SimpleNamespace(local_rank=0, enable_attention_dp=True, tp_size=4),
        use_cuda_graph=True,
        perf_hooks=True,
    )
    planner = gen_hooks.kv_balanced_admission_planner
    assert isinstance(planner, Ml4HbmAwareAdmissionPlanner)
    gen_exec = _make_executor(
        transceiver=object(),
        enable_block_reuse=False,
        attention_dp_config=None,
    )
    gen_router = py_executor_mod.PyExecutor._create_adp_router(gen_exec, _make_engine(gen_hooks))
    assert isinstance(gen_router, DefaultADPRouter)
    assert gen_router.kv_balanced_admission is False
    assert gen_router._kv_balanced_admission_planner is planner
    assert gen_exec.llm_args.attention_dp_config is None
    if planner.cuda_graph_batch_sizes:
        assert planner.cuda_graph_batch_sizes == (4, 8, 12, 16, 18, 20, 24, 32)
    assert gen_router._cuda_graph_batch_sizes == (4, 8, 12, 16, 18, 20, 24, 32)
    assert not any("auto-enabled KV-balanced admission" in line for line in info_logs)

    # Disabling CUDA-graph padding clears planner.cuda_graph_batch_sizes and keeps kv_balanced_admission=False.
    info_logs.clear()
    gen_router_unpadded = py_executor_mod.PyExecutor._create_adp_router(
        gen_exec, _make_engine(gen_hooks, padded=False)
    )
    assert isinstance(gen_router_unpadded, DefaultADPRouter)
    assert gen_router_unpadded.kv_balanced_admission is False
    assert gen_router_unpadded._kv_balanced_admission_planner is planner
    assert planner.cuda_graph_batch_sizes == ()
    assert gen_exec.llm_args.attention_dp_config is None

    # (b1) CTX worker (enable_block_reuse=True, attention_dp_config=None) -> NOT auto-activated.
    info_logs.clear()
    ctx_exec_none_cfg = _make_executor(
        transceiver=object(),
        enable_block_reuse=True,
        attention_dp_config=None,
    )
    ctx_router_none_cfg = py_executor_mod.PyExecutor._create_adp_router(
        ctx_exec_none_cfg, _make_engine(gen_hooks)
    )
    assert isinstance(ctx_router_none_cfg, DefaultADPRouter)
    assert ctx_router_none_cfg.kv_balanced_admission is False
    assert ctx_exec_none_cfg.llm_args.attention_dp_config is None
    assert info_logs == []

    # (b2) Real CTX worker (enable_block_reuse=True + conversation affinity) -> ConversationAwareADPRouter.
    ctx_hooks = build_dep_runtime_hooks(
        SimpleNamespace(local_rank=0, enable_attention_dp=True, tp_size=8),
        use_cuda_graph=False,
        perf_hooks=True,
    )
    assert ctx_hooks.kv_balanced_admission_planner is None
    ctx_cfg = AttentionDpConfig(kv_cache_routing_conversation_affinity=True)
    ctx_exec = _make_executor(
        transceiver=object(),
        enable_block_reuse=True,
        attention_dp_config=ctx_cfg,
        tp_size=8,
    )
    ctx_router = py_executor_mod.PyExecutor._create_adp_router(
        ctx_exec, _make_engine(ctx_hooks, padded=False)
    )
    assert isinstance(ctx_router, ConversationAwareADPRouter)
    assert ctx_exec.llm_args.attention_dp_config is ctx_cfg

    # (b3) Aggregated worker (kv_cache_transceiver=None, even with enable_block_reuse=False) -> NOT auto-activated.
    agg_exec = _make_executor(
        transceiver=None,
        enable_block_reuse=False,
        attention_dp_config=None,
    )
    agg_router = py_executor_mod.PyExecutor._create_adp_router(agg_exec, _make_engine(gen_hooks))
    assert isinstance(agg_router, DefaultADPRouter)
    assert agg_router.kv_balanced_admission is False
    assert agg_exec.llm_args.attention_dp_config is None

    # (b4) Explicit AttentionDpConfig(enable_kv_balanced_admission=False) is strictly respected.
    explicit_off_cfg = AttentionDpConfig(enable_kv_balanced_admission=False)
    explicit_off_exec = _make_executor(
        transceiver=object(),
        enable_block_reuse=False,
        attention_dp_config=explicit_off_cfg,
    )
    explicit_off_router = py_executor_mod.PyExecutor._create_adp_router(
        explicit_off_exec, _make_engine(gen_hooks)
    )
    assert isinstance(explicit_off_router, DefaultADPRouter)
    assert explicit_off_router.kv_balanced_admission is False
    assert explicit_off_router._kv_balanced_admission_planner is planner
    assert explicit_off_exec.llm_args.attention_dp_config is explicit_off_cfg

    # (b5) Explicit AttentionDpConfig(enable_kv_balanced_admission=True) opts in cleanly with planner.
    info_logs.clear()
    explicit_on_cfg = AttentionDpConfig(enable_kv_balanced_admission=True)
    explicit_on_exec = _make_executor(
        transceiver=object(),
        enable_block_reuse=False,
        attention_dp_config=explicit_on_cfg,
    )
    explicit_on_router = py_executor_mod.PyExecutor._create_adp_router(
        explicit_on_exec, _make_engine(gen_hooks)
    )
    assert isinstance(explicit_on_router, DefaultADPRouter)
    assert explicit_on_router.kv_balanced_admission is True
    assert explicit_on_router._kv_balanced_admission_planner is planner
    if planner.cuda_graph_batch_sizes:
        assert planner.cuda_graph_batch_sizes == (4, 8, 12, 16, 18, 20, 24, 32)
    assert explicit_on_exec.llm_args.attention_dp_config is explicit_on_cfg
    assert not any("auto-enabled KV-balanced admission" in line for line in info_logs)

    # (b6) Partial stub without kv_cache_transceiver attribute does not raise AttributeError.
    partial_exec = SimpleNamespace(
        dist=SimpleNamespace(tp_size=2, tp_rank=0, has_cp_helix=False),
        kv_cache_manager=None,
        llm_args=SimpleNamespace(attention_dp_config=None),
        async_transfer_manager=None,
    )
    partial_router = py_executor_mod.PyExecutor._create_adp_router(
        partial_exec, _make_engine(gen_hooks)
    )
    assert isinstance(partial_router, DefaultADPRouter)
    assert partial_router.kv_balanced_admission is False


def test_hbm_admission_planner_cuda_graph_bucket_guard_and_determinism() -> None:
    """CUDA-graph bucket-rise guard reduces padded batch size while keeping HBM safety primary."""
    from tensorrt_llm._torch.pyexecutor.executor_request_queue import RequestQueueItem
    from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import DefaultADPRouter
    from tensorrt_llm._torch.pyexecutor.scheduler.rank_state import RankState
    from tensorrt_llm._torch.pyexecutor.scheduler.waiting_queue import FCFSWaitingQueue
    from tensorrt_llm.bindings.executor import RequestType
    from tensorrt_llm.executor.request import DEFAULT_REQUEST_PRIORITY

    buckets = (1, 2, 4, 8, 12, 16, 18, 20, 22, 24, 28, 32)
    # (c1) Bucket-rise tie-breaking at a bucket ceiling:
    # With counts=[16, 16, 15, 15] and count_slack=2 (count_limit=17), both 16->17 and 15->16
    # have count excess 0. Without bucket guard, lower-HBM ranks 0 & 1 win -> counts [17, 17, 15, 15]
    # (padded bucket 18, spread=2). With bucket guard, ranks 0 & 1 rise bucket 16->18 (+2) while
    # ranks 2 & 3 stay in bucket 16 (rise=0), so ranks 2 & 3 win -> counts [16, 16, 16, 16]
    # (padded bucket 16, spread=0)!
    planner_no_guard = Ml4HbmAwareAdmissionPlanner(
        rank_hbm_tokens=3_300_000,
        max_util_for_resume=0.985,
        count_slack=2,
        cuda_graph_batch_sizes=None,
    )
    planner_guarded = Ml4HbmAwareAdmissionPlanner(
        rank_hbm_tokens=3_300_000,
        max_util_for_resume=0.985,
        count_slack=2,
        cuda_graph_batch_sizes=buckets,
    )
    kwargs_boundary = dict(
        candidate_tokens=[120_000, 100_000],
        candidate_forced=[False, False],
        rank_tokens=[1_000_000, 1_050_000, 1_800_000, 1_900_000],
        rank_num_requests=[16, 16, 15, 15],
        max_requests_per_rank=32,
        max_new_requests=4,
        candidate_groups=[0, 0],
    )
    plan_un = planner_no_guard.plan(**kwargs_boundary)
    plan_gd = planner_guarded.plan(**kwargs_boundary)
    # Without guard, both requests go to lower-load ranks 0 and 1 -> counts [17, 17, 15, 15] -> bucket 18.
    assert plan_un == [(0, 0), (1, 1)]
    # With guard, both requests fill ranks 2 and 3 to 16 -> counts [16, 16, 16, 16] -> bucket 16, spread=0!
    assert plan_gd == [(0, 2), (1, 3)]

    def _padded_bucket_after(base_counts: list[int], plan: list[tuple[int, int]]) -> int:
        c = list(base_counts)
        for _, r in plan:
            c[r] += 1
        return planner_guarded._graph_bucket(max(c))

    assert _padded_bucket_after([16, 16, 15, 15], plan_un) == 18
    assert _padded_bucket_after([16, 16, 15, 15], plan_gd) == 16

    # (c2) With default count_slack=1: when the lowest-count rank is HBM-full (filtered out of fitting),
    # bucket guard keeps the global padded bucket at 16 instead of stepping up to 18.
    planner_s1_un = Ml4HbmAwareAdmissionPlanner(
        rank_hbm_tokens=2_330_000, max_util_for_resume=0.985, count_slack=1
    )
    planner_s1_gd = Ml4HbmAwareAdmissionPlanner(
        rank_hbm_tokens=2_330_000,
        max_util_for_resume=0.985,
        count_slack=1,
        cuda_graph_batch_sizes=buckets,
    )
    # Ranks 0 and 2 (count=15, load=2_250_000) fail HBM fit (2_250_000 + 15*768 + 100_000 > 2_295_050).
    # Fitting ranks: rank 1 (16 -> 17, bucket 18, rise=+2, excess=1, load=1.0M) vs
    # rank 3 (15 -> 16, bucket 16, rise=0, excess=0, load=1.8M) -> rank 3 keeps bucket at 16.
    plan_s1_gd = planner_s1_gd.plan(
        candidate_tokens=[100_000],
        candidate_forced=[False],
        rank_tokens=[2_250_000, 1_000_000, 2_250_000, 1_800_000],
        rank_num_requests=[15, 16, 15, 15],
        max_requests_per_rank=32,
        max_new_requests=4,
        candidate_groups=[0],
    )
    assert plan_s1_gd == [(0, 3)]
    assert _padded_bucket_after([15, 16, 15, 15], plan_s1_gd) == 16

    # Also verify bucket guard with default count_slack=1 when BOTH fitting ranks have excess=0:
    # counts=[12, 12, 12, 12], buckets=(1, 2, 4, 8, 12, 16, 18, ...): first request must raise
    # bucket 12 -> 16 (every rank rises by +4, so lowest effective load wins).
    plan_all_rise = planner_s1_gd.plan(
        candidate_tokens=[100_000],
        candidate_forced=[False],
        rank_tokens=[1_500_000, 1_100_000, 1_400_000, 1_300_000],
        rank_num_requests=[12, 12, 12, 12],
        max_requests_per_rank=32,
        max_new_requests=4,
        candidate_groups=[0],
    )
    assert plan_all_rise == [(0, 1)]
    assert _padded_bucket_after([12, 12, 12, 12], plan_all_rise) == 16

    # And when counts=[16, 16, 15, 14] with count_slack=1:
    # rank 3 (count=14) is HBM-full, so fitting={0, 1, 2}, min_count=14, count_limit=15.
    # Rank 2 (15 -> 16, bucket 16, rise=0, excess=1) beats rank 0 (16 -> 17, bucket 18, rise=+2, excess=2).
    plan_s1_asym = planner_s1_gd.plan(
        candidate_tokens=[100_000],
        candidate_forced=[False],
        rank_tokens=[1_000_000, 1_050_000, 1_900_000, 2_250_000],
        rank_num_requests=[16, 16, 15, 14],
        max_requests_per_rank=32,
        max_new_requests=4,
        candidate_groups=[0],
    )
    assert plan_s1_asym == [(0, 2)]
    assert _padded_bucket_after([16, 16, 15, 14], plan_s1_asym) == 16

    # Also verify non-uniform bucket step sizes: counts=[16, 16, 12, 12] with count_slack=5
    # (count_limit=17, so both 16->17 and 12->13 have excess=0): max_current_bucket=16.
    # Rank 0 (16->17, bucket 18, rise=+2) vs rank 2 (12->13, bucket 16, rise=0) ->
    # bucket guard picks rank 2 even with higher HBM load, keeping padded bucket at 16.
    planner_s5_un = Ml4HbmAwareAdmissionPlanner(
        rank_hbm_tokens=3_300_000, max_util_for_resume=0.985, count_slack=5
    )
    planner_s5_gd = Ml4HbmAwareAdmissionPlanner(
        rank_hbm_tokens=3_300_000,
        max_util_for_resume=0.985,
        count_slack=5,
        cuda_graph_batch_sizes=buckets,
    )
    kwargs_s5 = dict(
        candidate_tokens=[100_000],
        candidate_forced=[False],
        rank_tokens=[900_000, 950_000, 2_000_000, 2_100_000],
        rank_num_requests=[16, 16, 12, 12],
        max_requests_per_rank=32,
        max_new_requests=4,
        candidate_groups=[0],
    )
    assert planner_s5_un.plan(**kwargs_s5) == [(0, 0)]
    assert planner_s5_gd.plan(**kwargs_s5) == [(0, 2)]
    assert _padded_bucket_after([16, 16, 12, 12], planner_s5_un.plan(**kwargs_s5)) == 18
    assert _padded_bucket_after([16, 16, 12, 12], planner_s5_gd.plan(**kwargs_s5)) == 16

    # (c3) HBM admission safety remains strictly primary: a rank that avoids a bucket rise but would
    # exceed rank_plan_cap is NEVER chosen; if no rank fits under cap, request stays queued ([]).
    plan_hbm_safe = planner_s1_gd.plan(
        candidate_tokens=[500_000],
        candidate_forced=[False],
        rank_tokens=[2_000_000, 1_000_000, 2_000_000, 2_000_000],
        rank_num_requests=[15, 16, 15, 15],
        max_requests_per_rank=32,
        max_new_requests=4,
        candidate_groups=[0],
    )
    # Only rank 1 fits (1_000_000 + 16*768 + 500_000 <= 2_295_050) despite rising bucket 16 -> 18.
    assert plan_hbm_safe == [(0, 1)]

    plan_none_fit = planner_s1_gd.plan(
        candidate_tokens=[1_500_000],
        candidate_forced=[False],
        rank_tokens=[1_000_000, 1_000_000, 1_000_000, 1_000_000],
        rank_num_requests=[15, 16, 15, 15],
        max_requests_per_rank=32,
        max_new_requests=4,
        candidate_groups=[0],
    )
    assert plan_none_fit == []

    # (c4) Above the largest captured CUDA-graph bucket (eager decode), bucket guard disables cleanly.
    plan_above_max = planner_s1_gd.plan(
        candidate_tokens=[100_000],
        candidate_forced=[False],
        rank_tokens=[1_500_000, 1_000_000, 1_500_000, 1_500_000],
        rank_num_requests=[33, 33, 33, 33],
        max_requests_per_rank=48,
        max_new_requests=4,
        candidate_groups=[0],
    )
    assert plan_above_max == planner_s1_un.plan(
        candidate_tokens=[100_000],
        candidate_forced=[False],
        rank_tokens=[1_500_000, 1_000_000, 1_500_000, 1_500_000],
        rank_num_requests=[33, 33, 33, 33],
        max_requests_per_rank=48,
        max_new_requests=4,
        candidate_groups=[0],
    )
    assert plan_above_max == [(0, 1)]

    # (c5) Exact multi-rank determinism across 8 independent DP rank routers/planners (zero rank-local leakage).
    def _make_gen_item(req_id: int, tokens: int) -> RequestQueueItem:
        req = SimpleNamespace(
            request_type=RequestType.REQUEST_TYPE_GENERATION_ONLY,
            num_input_tokens=tokens,
            py_prompt_trimmed_prefix=0,
            py_scheduling_params=None,
            py_conversation_params=None,
            priority=DEFAULT_REQUEST_PRIORITY,
        )
        return RequestQueueItem(id=req_id, request=req, num_input_tokens=tokens)

    all_rank_states = [
        RankState(rank=r, num_active_requests=c, num_active_tokens=t)
        for r, (t, c) in enumerate(
            [
                (1_100_000, 16),
                (1_450_000, 15),
                (1_200_000, 16),
                (1_600_000, 15),
                (1_300_000, 16),
                (1_550_000, 15),
                (1_150_000, 16),
                (1_500_000, 15),
            ]
        )
    ]
    queue_tokens = [250_000, 90_000, 400_000, 120_000, 180_000, 60_000]
    rank_outputs = []
    for tp_rank in range(8):
        p = Ml4HbmAwareAdmissionPlanner(
            rank_hbm_tokens=3_300_000,
            max_util_for_resume=0.985,
            cuda_graph_batch_sizes=list(reversed(buckets)),
        )
        router = DefaultADPRouter(
            dist=SimpleNamespace(tp_size=8, tp_rank=tp_rank, has_cp_helix=False),
            kv_balanced_admission=True,
            kv_balanced_admission_planner=p,
            cuda_graph_batch_sizes=buckets,
        )
        q = FCFSWaitingQueue()
        for rid, tok in enumerate(queue_tokens):
            q.add_request(_make_gen_item(rid, tok))
        chosen, placement = router.pop_requests(
            q, all_rank_states, max_new_requests=8, max_num_active_requests=32
        )
        routed, expected = router.route_requests(
            all_rank_states, chosen, max_num_active_requests=32, placement=placement
        )
        rank_outputs.append(
            (
                [item.id for item in chosen],
                placement,
                {r: [it.id for it in items] for r, items in routed.items()},
                expected,
            )
        )
    assert all(out == rank_outputs[0] for out in rank_outputs)
    assert rank_outputs[0][0] == [0, 1, 2, 3, 4, 5]


def test_sparse_offload_rank_plan_cap_reflects_expanded_d24_d33_d39_d45_capacity() -> None:
    """_maybe_register_hbm_admission_capacity unlocks full sparse d24/d33/d39/d45 rank_plan_cap."""
    hooks = build_dep_runtime_hooks(
        SimpleNamespace(local_rank=0, enable_attention_dp=True, tp_size=4),
        use_cuda_graph=True,
        allow_sparse_handoff=True,
        sparse_handoff_depth=24,
    )
    planner = hooks.kv_balanced_admission_planner
    assert isinstance(planner, Ml4HbmAwareAdmissionPlanner)

    # Dense GEN baseline (~2.33M tok/rank = 72,812 blocks x 32 tok/block).
    # Bind get_primary_block_counts via a tiny subclass since _resolve_primary_max_num_blocks checks type(self).
    class _DenseStub(MistralLarge4PerfCacheManager):
        def get_primary_block_counts(self) -> tuple[int, int]:
            return (0, 72_812)

    dense_stub = object.__new__(_DenseStub)
    dense_stub.is_estimating_kv_cache = False
    dense_stub.enable_block_reuse = False
    dense_stub.sparse_layout = None
    dense_stub.tokens_per_block = 32
    dense_stub._max_util_for_resume = 0.985
    dense_stub._registered_hbm_planners = ()
    dense_stub._maybe_register_hbm_admission_capacity()
    dense_cap = planner.rank_plan_cap
    assert planner.rank_hbm_tokens == 72_812 * 32
    assert dense_cap == int(72_812 * 32 * 0.985)

    # Sparse GEN depths d24 (~3.30M tok), d33 (~3.97M tok), d39 (~4.63M tok), d45 (~5.57M tok):
    # verify both (1) full GPU expansion when host_history_blocks >= primary_blocks, and
    # (2) tight host_history_blocks clamping when host history is smaller than GPU primary blocks.
    depth_cases = [
        (24, MistralLarge4SparseHandoffDepth24PrefetchPerfCacheManager, 103_078, 120_000, 95_000),
        (33, MistralLarge4SparseHandoffDepth33PrefetchPerfCacheManager, 124_062, 140_000, 110_000),
        (39, MistralLarge4SparseHandoffDepth39PrefetchPerfCacheManager, 144_688, 160_000, 130_000),
        (45, MistralLarge4SparseHandoffDepth45PrefetchPerfCacheManager, 174_062, 190_000, 150_000),
    ]
    prev_cap = dense_cap
    for depth, base_cls, primary_blocks, wide_host_blocks, tight_host_blocks in depth_cases:
        layout = plan_sparse_layout(_SOURCES, _INDEXERS, depth=depth)

        class _SparseStub(base_cls):
            def get_primary_block_counts(self, _pb=primary_blocks) -> tuple[int, int]:
                return (0, _pb)

        mgr = object.__new__(_SparseStub)
        mgr.is_estimating_kv_cache = False
        mgr.enable_block_reuse = False
        mgr.sparse_layout = layout
        mgr.tokens_per_block = 32
        mgr._host_history_capacity_blocks = wide_host_blocks
        mgr._max_util_for_resume = 0.985
        mgr._registered_hbm_planners = ()
        mgr._maybe_register_hbm_admission_capacity()
        assert planner.rank_hbm_tokens == primary_blocks * 32
        assert planner.rank_plan_cap == int(primary_blocks * 32 * 0.985)
        assert planner.rank_plan_cap > prev_cap
        prev_cap = planner.rank_plan_cap

        # Host-constrained sparse configuration clamps cleanly via min(primary_blocks, host_history_blocks).
        mgr._host_history_capacity_blocks = tight_host_blocks
        mgr._maybe_register_hbm_admission_capacity()
        assert planner.rank_hbm_tokens == tight_host_blocks * 32
        assert planner.rank_plan_cap == int(tight_host_blocks * 32 * 0.985)

        # Default KvCacheConfig.max_util_for_resume=0.95 must NOT tighten planner below
        # DEFAULT_MAX_UTIL_FOR_RESUME (0.985).
        mgr._host_history_capacity_blocks = wide_host_blocks
        mgr._max_util_for_resume = 0.95
        mgr._maybe_register_hbm_admission_capacity()
        assert planner.max_util_for_resume == pytest.approx(
            Ml4HbmAwareAdmissionPlanner.DEFAULT_MAX_UTIL_FOR_RESUME
        )
        assert planner.rank_plan_cap == int(
            primary_blocks * 32 * Ml4HbmAwareAdmissionPlanner.DEFAULT_MAX_UTIL_FOR_RESUME
        )

    for registered in dense_stub._registered_hbm_planners:
        registered.reset_rank_capacity()
    assert planner.rank_hbm_tokens is None
