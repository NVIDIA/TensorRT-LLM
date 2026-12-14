# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tensorrt_llm._torch.attention.backends.flashinfer import FlashInferAttention
from tensorrt_llm._torch.attention.backends.vanilla import VanillaAttention
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.routing import route as route_qwen3_5_v2
from tensorrt_llm._torch.models.modeling_qwen3_5 import (
    Qwen3_5ForCausalLM,
    Qwen3_5VLModel,
    Qwen35ConfigCompat,
    _normalize_qwen35_vl_config,
    get_qwen35_full_attention_mask_mode,
)
from tensorrt_llm._torch.models.modeling_qwen3_next import (
    Qwen3NextFullAttentionDecoderLayer,
    Qwen3NextModel,
    build_block_bidirectional_variable_window,
)
from tensorrt_llm._torch.pyexecutor.engine.runners.common import get_top_level_model
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.mamba_cache_manager_v2 import (
    MambaHybridCacheManagerV2,
)
from tensorrt_llm._torch.pyexecutor.model_engine import ModelEngine
from tensorrt_llm._torch.pyexecutor.model_loader import _validate_and_adjust_mamba_snapshot_config
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler
from tensorrt_llm.executor.base_worker import BaseWorker
from tensorrt_llm.executor.request import GenerationRequest
from tensorrt_llm.executor.zmq_wire.codec import uncarried_field_reason
from tensorrt_llm.inputs.prompt_embeds import build_prompt_embeds
from tensorrt_llm.llmapi.engine_client.grpc.errors import EngineValidationError
from tensorrt_llm.llmapi.engine_client.grpc_proxy import GenerationExecutorGrpcProxy
from tensorrt_llm.llmapi.llm import BaseLLM, PreprocessedInputs
from tensorrt_llm.llmapi.llm_args import (
    KvCacheConfig,
    MambaStateConfig,
    PrefillCudaGraphBackend,
    TorchCompileConfig,
)
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_only


def test_build_block_bidirectional_variable_window_all_cases() -> None:
    device = torch.device("cpu")

    # 1. Cold two-block request (P=4, S=3 -> total=7) + cached-prefix request (P=4, cached=2, ctx=5 -> total=7)
    #    + exact-prefix-hit request (P=4, cached=4, ctx=3 -> total=7) + warmup/single-block (P=None, ctx=3)
    starts, ends = build_block_bidirectional_variable_window(
        context_lens=[7, 5, 3, 3],
        cached_token_lens=[0, 2, 4, 0],
        block_prefix_lens=[4, 4, 4, None],
        device=device,
    )
    assert starts.dtype == torch.int32
    assert ends.dtype == torch.int32
    assert starts.is_contiguous() and ends.is_contiguous()
    assert starts.tolist() == [0] * 18
    assert ends.tolist() == (
        [3, 3, 3, 3, 6, 6, 6]  # cold: Block 0 -> [0,3], Block 1 -> [0,6]
        + [3, 3, 6, 6, 6]  # partial Block 0 hit: remaining 2 tokens -> [0,3], Block 1 -> [0,6]
        + [6, 6, 6]  # exact Block 0 hit: Block 1 -> [0,6]
        + [2, 2, 2]  # warmup / single block -> [0,2]
    )

    # 2. Block-0-only chunk (total == P)
    starts_b0, ends_b0 = build_block_bidirectional_variable_window(
        context_lens=[4],
        cached_token_lens=[0],
        block_prefix_lens=[4],
        device=device,
    )
    assert starts_b0.tolist() == [0, 0, 0, 0]
    assert ends_b0.tolist() == [3, 3, 3, 3]

    # 3. Recompute replay: original prompt L0=6 (P=3) plus 2 generated tokens -> total=8.
    #    Block 0 [0..2] -> 2, Block 1 [3..5] -> 5, generated replay [6, 7] -> causal [6, 7].
    #    Also cover cached=P replay, P=None replay, and trailing spec verification row (L0=0).
    starts_rec, ends_rec = build_block_bidirectional_variable_window(
        context_lens=[8, 5, 6, 3],
        cached_token_lens=[0, 3, 0, 10],
        block_prefix_lens=[3, 3, None, None],
        orig_prompt_lens=[6, 6, 4, 0],
        device=device,
    )
    assert starts_rec.tolist() == [0] * 22
    assert ends_rec.tolist() == (
        [2, 2, 2, 5, 5, 5, 6, 7]  # cold recompute with P=3, L0=6
        + [5, 5, 5, 6, 7]  # cached=P recompute with P=3, L0=6
        + [3, 3, 3, 3, 4, 5]  # P=None recompute with L0=4 + 2 generated
        + [10, 11, 12]  # trailing speculative verification row (L0=0 -> causal)
    )


def _make_scheduler(
    max_context_length: int | None,
    *,
    block_bidirectional_attention: bool = False,
) -> KVCacheV2Scheduler:
    sched = object.__new__(KVCacheV2Scheduler)
    sched.max_context_length = max_context_length
    sched.block_bidirectional_attention = block_bidirectional_attention
    return sched


def test_align_chunk_to_attention_block() -> None:
    sched = _make_scheduler(max_context_length=128, block_bidirectional_attention=True)
    req = SimpleNamespace(
        py_request_id=7,
        py_attention_block_prefix_len=60,
        orig_prompt_len=100,
        context_current_position=0,
    )

    # Full prompt fits -> untouched.
    assert (
        sched._align_chunk_to_attention_block(req, 100, remaining_budget=100, context_remaining=100)
        == 100
    )

    # Boundary lands strictly inside Block 0 [0, 60): snap up to 60 when budget allows.
    assert (
        sched._align_chunk_to_attention_block(req, 32, remaining_budget=64, context_remaining=100)
        == 60
    )
    # When budget cannot absorb Block 0, defer (0).
    assert (
        sched._align_chunk_to_attention_block(req, 32, remaining_budget=40, context_remaining=100)
        == 0
    )

    # Boundary lands strictly inside Block 1 [60, 100): prefer snap up to 100 if budget allows.
    assert (
        sched._align_chunk_to_attention_block(req, 80, remaining_budget=100, context_remaining=100)
        == 100
    )
    # Otherwise snap down to exact Block 0 boundary (60).
    assert (
        sched._align_chunk_to_attention_block(req, 80, remaining_budget=80, context_remaining=100)
        == 60
    )

    # Starting at lo=60 (Block 0 cached/done): never split Block 1 [60, 100).
    req_b1 = SimpleNamespace(
        py_request_id=8,
        py_attention_block_prefix_len=60,
        orig_prompt_len=100,
        context_current_position=60,
    )
    assert (
        sched._align_chunk_to_attention_block(req_b1, 20, remaining_budget=40, context_remaining=40)
        == 40
    )
    assert (
        sched._align_chunk_to_attention_block(req_b1, 20, remaining_budget=30, context_remaining=40)
        == 0
    )

    # Omitted P on block_bidirectional checkpoint protects the entire original prompt as one block.
    req_no_p = SimpleNamespace(
        py_request_id=9,
        py_attention_block_prefix_len=None,
        orig_prompt_len=80,
        context_current_position=0,
    )
    assert (
        sched._align_chunk_to_attention_block(
            req_no_p, 32, remaining_budget=80, context_remaining=80
        )
        == 80
    )
    assert (
        sched._align_chunk_to_attention_block(
            req_no_p, 32, remaining_budget=64, context_remaining=80
        )
        == 0
    )

    # Recompute with generated tokens past orig_prompt_len: generated tail is causal and chunkable.
    req_recompute = SimpleNamespace(
        py_request_id=10,
        py_attention_block_prefix_len=60,
        orig_prompt_len=100,
        context_current_position=100,
    )
    assert (
        sched._align_chunk_to_attention_block(
            req_recompute, 16, remaining_budget=16, context_remaining=40
        )
        == 16
    )

    # Block larger than max_context_length raises defensively.
    tiny_sched = _make_scheduler(max_context_length=32, block_bidirectional_attention=True)
    with pytest.raises(ValueError, match="bidirectional prefix block"):
        tiny_sched._align_chunk_to_attention_block(
            req, 16, remaining_budget=32, context_remaining=100
        )


def test_py_executor_validates_oversized_bidirectional_blocks_at_admission() -> None:
    executor = object.__new__(PyExecutor)
    executor.max_num_tokens = 4096
    executor.max_beam_width = 1
    executor._is_kv_manager_v2 = False
    executor.kv_cache_transceiver = None
    executor.kv_connector_manager = None
    executor.model_engine = SimpleNamespace(
        model=SimpleNamespace(is_block_bidirectional_attention=True)
    )
    executor.sampler = SimpleNamespace(validate_request=lambda req: None)
    executor._configure_csa2_remote_tail = lambda req: None
    executor._validate_token_id_range = lambda req: None
    executor._validate_embedding_bias = lambda req: None
    executor._validate_request_budget = lambda req: None

    def _make_req(
        orig_prompt_len: int,
        prefix_len: int | None,
        *,
        gen_only: bool = False,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            raise_if_validation_failed=lambda: None,
            is_generation_only_request=gen_only,
            is_context_only_request=False,
            llm_request_type=None,
            kv_cache_retention_config=None,
            py_disaggregated_params=None,
            sampling_config=None,
            py_multimodal_data=None,
            prompt_len=orig_prompt_len,
            orig_prompt_len=orig_prompt_len,
            py_attention_block_prefix_len=prefix_len,
        )

    # Healthy two-block request (3000 + 3000, both <= 4096) passes admission.
    executor._validate_request(_make_req(6000, 3000))

    # Oversized Block 0 (5000 > 4096) fails single-request admission loudly.
    with pytest.raises(ValueError, match="bidirectional prefix block"):
        executor._validate_request(_make_req(6000, 5000))

    # Oversized Block 1 (5000 > 4096) fails single-request admission loudly.
    with pytest.raises(ValueError, match="bidirectional suffix block"):
        executor._validate_request(_make_req(6000, 1000))

    # Oversized single block (P=None, 5000 > 4096) fails admission loudly.
    with pytest.raises(ValueError, match="bidirectional prompt block"):
        executor._validate_request(_make_req(5000, None))

    # Generation-only disaggregated request consumes transferred KV and is exempt.
    executor._validate_request(_make_req(6000, 5000, gen_only=True))


def test_qwen35_modeling_overrides_config_propagation_v2_guard_and_v2_cache_req() -> None:
    overrides = {
        "attention": {"full_attention": "block_bidirectional", "linear_attention": "causal"},
        "readout": "slot_lm",
    }
    raw = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "modeling_overrides": overrides,
        "text_config": {
            "hidden_size": 5120,
            "intermediate_size": 17408,
            "num_hidden_layers": 4,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "vocab_size": 248320,
        },
        "vision_config": {"hidden_size": 1152},
    }
    flat = Qwen35ConfigCompat.normalize(raw)
    assert flat["modeling_overrides"] == overrides
    flat_cfg = SimpleNamespace(**flat)
    assert get_qwen35_full_attention_mask_mode(flat_cfg) == "block_bidirectional"
    assert Qwen3_5ForCausalLM.requires_kv_cache_manager_v2(flat_cfg) is True
    assert Qwen3_5ForCausalLM.requires_kv_cache_manager_v2(SimpleNamespace()) is False

    composite = SimpleNamespace(
        architectures=["Qwen3_5ForConditionalGeneration"],
        modeling_overrides=overrides,
        text_config=SimpleNamespace(
            architectures=None,
            intermediate_size=17408,
            rope_parameters=None,
            rope_scaling=None,
        ),
        vision_config=SimpleNamespace(
            rope_parameters={"rope_theta": 10000.0, "rope_type": "axial"},
        ),
    )
    _normalize_qwen35_vl_config(composite, inner_arch="Qwen3_5ForCausalLM")
    assert composite.text_config.modeling_overrides == overrides
    assert get_qwen35_full_attention_mask_mode(composite.text_config) == "block_bidirectional"
    assert Qwen3_5VLModel.requires_kv_cache_manager_v2(composite) is True
    assert composite.vision_config.rope_parameters["rope_type"] == "default"
    assert composite.vision_config.rope_theta == 10000.0

    # Modeling V2 router declines non-causal modeling_overrides on outer or text_config
    # (including after model_kwargs.text_config updates effective text_config).
    fake_model_config = SimpleNamespace(
        pretrained_config=composite,
        mapping=SimpleNamespace(world_size=1),
        spec_config=None,
    )
    with pytest.raises(NoTarget, match="block_bidirectional"):
        route_qwen3_5_v2(fake_model_config, SimpleNamespace(), (12, 0))

    nested_override = SimpleNamespace(
        pretrained_config=SimpleNamespace(
            modeling_overrides={"attention": {"full_attention": "causal"}},
            text_config=SimpleNamespace(modeling_overrides=overrides),
        ),
        mapping=SimpleNamespace(world_size=1),
        spec_config=None,
    )
    with pytest.raises(NoTarget, match="block_bidirectional"):
        route_qwen3_5_v2(nested_override, SimpleNamespace(), (12, 0))

    bad_linear = SimpleNamespace(
        pretrained_config=SimpleNamespace(
            text_config=SimpleNamespace(
                modeling_overrides={
                    "attention": {"full_attention": "causal", "linear_attention": "noncausal"}
                }
            )
        ),
        mapping=SimpleNamespace(world_size=1),
        spec_config=None,
    )
    with pytest.raises(NoTarget, match="linear_attention"):
        route_qwen3_5_v2(bad_linear, SimpleNamespace(), (12, 0))


def test_qwen3_next_forward_wires_bounds_rejects_vanilla_and_skips_pure_verify() -> None:
    # Build minimal stubbed Qwen3NextModel without GPU weight allocation.
    def _make_stub_model(backend: Any) -> tuple[Qwen3NextModel, list[dict[str, Any]]]:
        recorded: list[dict[str, Any]] = []

        class _FakeFullLayer(Qwen3NextFullAttentionDecoderLayer):
            def __init__(self, attn_backend: Any) -> None:
                torch.nn.Module.__init__(self)
                self.self_attn = SimpleNamespace(attn=attn_backend)

            def forward(
                self,
                position_ids: Any,
                hidden_states: torch.Tensor,
                attn_metadata: Any,
                residual: Any = None,
                spec_metadata: Any = None,
                **kwargs: Any,
            ) -> tuple[torch.Tensor, Any]:
                del position_ids, attn_metadata, spec_metadata
                recorded.append(dict(kwargs))
                return hidden_states, residual

        model = object.__new__(Qwen3NextModel)
        torch.nn.Module.__init__(model)
        model.num_hidden_layers = 1
        model._full_attention_mask_mode = "block_bidirectional"
        model.layers = torch.nn.ModuleList([_FakeFullLayer(backend)])
        model.norm = lambda h, r: (h, r)
        model.model_config = SimpleNamespace(
            pretrained_config=SimpleNamespace(torch_dtype=torch.bfloat16)
        )
        return model, recorded

    # FlashInfer-backed full-attention layer receives packed bounds for mixed prefill + verify.
    fi_backend = object.__new__(FlashInferAttention)
    fi_backend.supports_variable_window = lambda meta: True  # type: ignore[method-assign]
    model_fi, recorded_fi = _make_stub_model(fi_backend)
    assert model_fi.is_block_bidirectional_attention is True
    assert model_fi.supports_prefill_cuda_graph is False
    # get_top_level_model unwraps outer ForCausalLM to Qwen3NextModel; trait must survive unwrap.
    outer = SimpleNamespace(model=model_fi)
    assert get_top_level_model(outer).is_block_bidirectional_attention is True
    meta_mixed = SimpleNamespace(
        num_contexts=2,
        num_chunked_ctx_requests=1,
        is_cuda_graph=False,
        mamba_metadata=None,
        context_lens=torch.tensor([6, 3], dtype=torch.int32),
        kv_cache_params=SimpleNamespace(num_cached_tokens_per_seq=[0, 10]),
    )
    embeds = torch.zeros((9, 4), dtype=torch.float32)
    model_fi.forward(
        attn_metadata=meta_mixed,
        inputs_embeds=embeds,
        position_ids=torch.arange(9),
        attention_block_prefix_lens=[4],
        attention_block_orig_prompt_lens=[6],
    )
    assert len(recorded_fi) == 1
    assert recorded_fi[0]["variable_window_token_starts"].tolist() == [0] * 9
    assert recorded_fi[0]["variable_window_token_ends"].tolist() == [
        3,
        3,
        3,
        3,
        5,
        5,
        10,
        11,
        12,
    ]

    # Pure speculative verification (num_real_ctx == 0) skips variable-window builder so CUDA graph
    # replay does not freeze Python cached lengths.
    recorded_fi.clear()
    meta_verify_only = SimpleNamespace(
        num_contexts=1,
        num_chunked_ctx_requests=1,
        is_cuda_graph=True,
        mamba_metadata=None,
        context_lens=torch.tensor([3], dtype=torch.int32),
        kv_cache_params=SimpleNamespace(num_cached_tokens_per_seq=[10]),
    )
    model_fi.forward(
        attn_metadata=meta_verify_only,
        inputs_embeds=torch.zeros((3, 4), dtype=torch.float32),
        position_ids=torch.arange(10, 13),
    )
    assert len(recorded_fi) == 1
    assert "variable_window_token_starts" not in recorded_fi[0]

    # Vanilla backend does not support variable-window bounds and fails loudly.
    vanilla_backend = object.__new__(VanillaAttention)
    model_van, _ = _make_stub_model(vanilla_backend)
    meta_ctx = SimpleNamespace(
        num_contexts=1,
        num_chunked_ctx_requests=0,
        is_cuda_graph=False,
        mamba_metadata=None,
        context_lens=torch.tensor([4], dtype=torch.int32),
        kv_cache_params=SimpleNamespace(num_cached_tokens_per_seq=[0]),
    )
    with pytest.raises(RuntimeError, match="block_bidirectional full attention"):
        model_van.forward(
            attn_metadata=meta_ctx,
            inputs_embeds=torch.zeros((4, 4), dtype=torch.float32),
            position_ids=torch.arange(4),
            attention_block_prefix_lens=[2],
        )


def test_model_engine_disables_prefill_cuda_graphs_for_block_bidirectional() -> None:
    def _run_norm(
        backend: PrefillCudaGraphBackend,
        compile_cfg: TorchCompileConfig | None,
    ) -> SimpleNamespace:
        engine = object.__new__(ModelEngine)
        engine.model = SimpleNamespace(is_block_bidirectional_attention=True)
        engine.torch_compile_enabled = compile_cfg is not None
        fake_args = SimpleNamespace(
            prefill_cuda_graph_backend=backend,
            torch_compile_config=compile_cfg,
            cuda_graph_config="keep-decode",
        )
        fake_args.model_copy = lambda *, update: SimpleNamespace(
            **{
                "prefill_cuda_graph_backend": fake_args.prefill_cuda_graph_backend,
                "torch_compile_config": fake_args.torch_compile_config,
                "cuda_graph_config": fake_args.cuda_graph_config,
                **update,
            }
        )
        engine.llm_args = fake_args
        engine._disable_prefill_cuda_graphs_for_block_bidirectional()
        return engine.llm_args

    # Breakable backend is disabled while preserving decode cuda_graph_config.
    res_break = _run_norm(PrefillCudaGraphBackend.BREAKABLE, None)
    assert res_break.prefill_cuda_graph_backend == PrefillCudaGraphBackend.DISABLED
    assert res_break.cuda_graph_config == "keep-decode"

    # compile_only_piecewise_graphs=True drops prefill-only torch_compile_config.
    res_pw_only = _run_norm(
        PrefillCudaGraphBackend.PIECEWISE,
        TorchCompileConfig(compile_only_piecewise_graphs=True),
    )
    assert res_pw_only.prefill_cuda_graph_backend == PrefillCudaGraphBackend.DISABLED
    assert res_pw_only.torch_compile_config is None

    # Independent torch_compile_config is preserved with enable_piecewise_cuda_graph cleared.
    res_pw_keep = _run_norm(
        PrefillCudaGraphBackend.PIECEWISE,
        TorchCompileConfig(enable_piecewise_cuda_graph=True, enable_fullgraph=True),
    )
    assert res_pw_keep.prefill_cuda_graph_backend == PrefillCudaGraphBackend.DISABLED
    assert res_pw_keep.torch_compile_config is not None
    assert res_pw_keep.torch_compile_config.enable_piecewise_cuda_graph is False
    assert res_pw_keep.torch_compile_config.enable_fullgraph is True


def test_flat_block_bidirectional_mamba_snapshot_validation_keeps_reuse() -> None:
    pretrained = SimpleNamespace(
        architectures=["Qwen3_5ForCausalLM"],
        model_type="qwen3_5_text",
        layer_types=["linear_attention", "full_attention"],
        modeling_overrides={"attention": {"full_attention": "block_bidirectional"}},
    )
    config = SimpleNamespace(pretrained_config=pretrained)
    kv_cfg = KvCacheConfig(
        enable_block_reuse=True,
        use_kv_cache_manager_v2=True,
        mamba_state_config=MambaStateConfig(),
    )
    llm_args = SimpleNamespace(kv_cache_config=kv_cfg)
    _validate_and_adjust_mamba_snapshot_config(config, llm_args)
    assert kv_cfg.enable_block_reuse is True
    assert kv_cfg.mamba_state_config.additional_snapshot_offsets_from_end == [0]


def test_generation_request_and_zmq_wire_and_grpc_rejection() -> None:
    sp = SamplingParams(max_tokens=1)
    req = GenerationRequest([1, 2, 3, 4], sampling_params=sp, attention_block_prefix_len=2)
    assert req.attention_block_prefix_len == 2
    assert uncarried_field_reason(req) is not None
    assert "attention_block_prefix_len" in (uncarried_field_reason(req) or "")

    plain_req = GenerationRequest([1, 2, 3, 4], sampling_params=sp)
    assert plain_req.attention_block_prefix_len is None
    assert uncarried_field_reason(plain_req) is None

    for bad in (0, -1, True, "2"):
        with pytest.raises(ValueError, match="positive integer"):
            GenerationRequest([1, 2, 3], sampling_params=sp, attention_block_prefix_len=bad)

    # gRPC proxy rejects attention_block_prefix_len explicitly.
    proxy = object.__new__(GenerationExecutorGrpcProxy)
    proxy._session = object()
    proxy._mapper = object()
    proxy._closing = False
    proxy._engine_dead = False
    proxy._fatal_error = None
    proxy._reconnecting = False
    proxy._verified_ready = True
    with pytest.raises(EngineValidationError, match="attention_block_prefix_len"):
        asyncio.run(proxy._async_submit(1, req))


def test_llm_preprocess_preserves_prefix_len_and_allows_prompt_embeds() -> None:
    llm = object.__new__(BaseLLM)
    llm._encode_only = False
    llm.args = SimpleNamespace(
        backend="pytorch",
        return_perf_metrics=False,
        mm_encoder_only=False,
    )
    llm.tokenizer = None
    llm._post_processor_hook = None
    llm._prepare_sampling_params = lambda sp: sp or SamplingParams(max_tokens=1)
    llm._preprocess = lambda inputs, sp, dp: (list(inputs["prompt_token_ids"]), None, None, None)
    llm._check_arguments = lambda n, sp, is_gen_only=False: None
    llm._is_encoder_decoder_model = lambda: False

    captured: list[dict[str, Any]] = []

    class _FakeExec:
        def is_shutdown(self) -> bool:
            return False

        def shutdown(self) -> None:
            return None

        def generate_async(self, prompt_token_ids: list[int], **kwargs: Any) -> SimpleNamespace:
            captured.append({"prompt_token_ids": prompt_token_ids, **kwargs})
            return SimpleNamespace(
                request_id=1,
                _streaming=False,
                metrics_dict={},
            )

    llm._executor = _FakeExec()

    # preprocess() preserves attention_block_prefix_len on PreprocessedInputs.
    pre = llm.preprocess({"prompt_token_ids": [10, 20, 30, 40], "attention_block_prefix_len": 2})
    assert isinstance(pre, PreprocessedInputs)
    assert pre.attention_block_prefix_len == 2

    # generate_async(PreprocessedInputs) restores attention_block_prefix_len.
    llm.generate_async(pre, sampling_params=SamplingParams(max_tokens=1))
    assert captured[-1]["attention_block_prefix_len"] == 2

    # prompt_embeds + attention_block_prefix_len is accepted without extra-key error.
    embeds_tensor = torch.ones((4, 8), dtype=torch.bfloat16)
    llm.generate_async(
        {
            "prompt_token_ids": [10, 20, 30, 40],
            "prompt_embeds": embeds_tensor,
            "prompt_embeds_mask": [True, True, True, True],
            "attention_block_prefix_len": 2,
        },
        sampling_params=SamplingParams(max_tokens=1),
    )
    assert captured[-1]["attention_block_prefix_len"] == 2
    assert captured[-1]["prompt_embeds"] is not None


def test_base_worker_effective_cache_salt_isolates_bidirectional_prefix_and_embeds() -> None:
    worker = object.__new__(BaseWorker)
    worker.doing_shutdown = True
    worker.llm_args = None
    worker.engine = SimpleNamespace(
        model_engine=SimpleNamespace(model=SimpleNamespace(is_block_bidirectional_attention=True)),
        kv_cache_manager=SimpleNamespace(keys_prompt_embeds_rows=True),
    )
    sp = SamplingParams(max_tokens=1)
    tokens_128 = list(range(1, 193))

    req_p128 = GenerationRequest(tokens_128, sampling_params=sp, attention_block_prefix_len=128)
    req_p64 = GenerationRequest(tokens_128, sampling_params=sp, attention_block_prefix_len=64)
    req_p64_same_prefix = GenerationRequest(
        tokens_128[:64] + [999] * 128, sampling_params=sp, attention_block_prefix_len=64
    )
    req_none = GenerationRequest(tokens_128, sampling_params=sp)

    salt_p128 = worker._effective_cache_salt(req_p128)
    salt_p64 = worker._effective_cache_salt(req_p64)
    salt_p64_same = worker._effective_cache_salt(req_p64_same_prefix)
    salt_none = worker._effective_cache_salt(req_none)

    assert salt_p128 != salt_p64
    assert salt_p64 == salt_p64_same
    assert salt_none != salt_p128
    assert salt_none != salt_p64

    # Single-block prompt (P=None): different prompt_embeds isolate even when V2 keys rows.
    _, snap_a = build_prompt_embeds([1, 2, 3, 4], torch.zeros((4, 8), dtype=torch.bfloat16))
    _, snap_b = build_prompt_embeds([1, 2, 3, 4], torch.ones((4, 8), dtype=torch.bfloat16))
    req_emb_a = GenerationRequest([1, 2, 3, 4], sampling_params=sp, prompt_embeds=snap_a)
    req_emb_b = GenerationRequest([1, 2, 3, 4], sampling_params=sp, prompt_embeds=snap_b)
    assert worker._effective_cache_salt(req_emb_a) != worker._effective_cache_salt(req_emb_b)

    # Explicit P < L0: changing only suffix embeddings preserves Block 0 prefix salt, while
    # changing a prefix embedding isolates it.
    emb_s1 = torch.zeros((4, 8), dtype=torch.bfloat16)
    emb_s2 = torch.zeros((4, 8), dtype=torch.bfloat16)
    emb_s2[3] = 1.0
    emb_p_diff = torch.zeros((4, 8), dtype=torch.bfloat16)
    emb_p_diff[0] = 2.0
    _, snap_s1 = build_prompt_embeds([1, 2, 3, 4], emb_s1)
    _, snap_s2 = build_prompt_embeds([1, 2, 3, 4], emb_s2)
    _, snap_p_diff = build_prompt_embeds([1, 2, 3, 4], emb_p_diff)
    req_s1 = GenerationRequest(
        [1, 2, 3, 4], sampling_params=sp, prompt_embeds=snap_s1, attention_block_prefix_len=2
    )
    req_s2 = GenerationRequest(
        [1, 2, 3, 4], sampling_params=sp, prompt_embeds=snap_s2, attention_block_prefix_len=2
    )
    req_p_diff = GenerationRequest(
        [1, 2, 3, 4], sampling_params=sp, prompt_embeds=snap_p_diff, attention_block_prefix_len=2
    )
    assert worker._effective_cache_salt(req_s1) == worker._effective_cache_salt(req_s2)
    assert worker._effective_cache_salt(req_s1) != worker._effective_cache_salt(req_p_diff)

    # Trimmed disaggregated generation-only request does not read missing full prompt_token_ids.
    class _TrimmedReq:
        _prompt_trimmed_prefix = 3840
        cache_salt = "user-salt"
        prompt_embeds = None
        attention_block_prefix_len = None

        @property
        def prompt_token_ids(self) -> list[int]:
            raise RuntimeError("trimmed request cannot read full prompt_token_ids")

    assert worker._effective_cache_salt(_TrimmedReq()) == "user-salt"  # type: ignore[arg-type]


def test_mamba_cache_manager_snapshots_at_block_prefix_boundary() -> None:
    mgr = object.__new__(MambaHybridCacheManagerV2)
    mgr.kv_connector_manager = None
    mgr.is_estimating_kv_cache = False
    mgr.enable_block_reuse = True
    mgr.is_draft = False
    mgr.kv_cache_config = KvCacheConfig(
        enable_block_reuse=True,
        mamba_state_config=MambaStateConfig(periodic_snapshot_interval=64),
    )
    mgr._waiter_snapshot_points = {}
    mgr._has_cp_helix = False
    mgr._attention_cache_layout_policy = None
    mgr._align_snapshot_points = lambda req: None
    mgr._add_waiter_snapshot_point = lambda owner, num_tokens: True

    req_block = SimpleNamespace(
        prompt_len=163,
        orig_prompt_len=163,
        py_attention_block_prefix_len=102,
        expect_snapshot_points=[],
    )
    # Recompute with P == orig_prompt_len and generated replay tail still caps snapshot at P.
    req_recompute_eq = SimpleNamespace(
        prompt_len=544,
        orig_prompt_len=512,
        py_attention_block_prefix_len=512,
        expect_snapshot_points=[],
    )
    req_plain = SimpleNamespace(
        prompt_len=163,
        orig_prompt_len=163,
        py_attention_block_prefix_len=None,
        expect_snapshot_points=[],
    )
    mgr.prepare_expect_snapshot_points([req_block, req_recompute_eq, req_plain])

    assert req_block.expect_snapshot_points == [102]
    assert req_recompute_eq.expect_snapshot_points == [512]
    assert req_plain.expect_snapshot_points == [64, 128]

    # Waiter snapshot requests beyond P are rejected; <= P remain allowed.
    assert mgr.request_prefix_snapshot(req_block, 128) is False
    assert mgr.request_prefix_snapshot(req_block, 102) is True

    # KVCacheManagerV2 reuse claim limit caps bidirectional requests at P.
    kv_mgr = object.__new__(KVCacheManagerV2)
    kv_mgr._spec_recompute_tail = 0
    claim_req = SimpleNamespace(
        py_return_prompt_logprobs=False,
        is_dummy=False,
        py_attention_block_prefix_len=102,
    )
    assert kv_mgr.context_reuse_claim_limit(claim_req) == 102  # type: ignore[arg-type]
