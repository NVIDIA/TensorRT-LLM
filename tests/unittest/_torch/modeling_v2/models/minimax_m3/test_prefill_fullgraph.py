# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compile real prefill host dispatch, substituting CPU math for GPU kernels."""

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch._dynamo.testing import CompileCounter

from tensorrt_llm._torch.attention.backends.interface import RopeParams
from tensorrt_llm._torch.compilation.backend import Backend
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_103__tp4 import (
    modeling as sm103_tp4,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2 import (
    modeling as tp2,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4 import (
    modeling as tp4,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8 import (
    modeling as tp8,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm.mxfp8_state import (
    _mx_mode,
    _Mxfp8GemmState,
)
from tensorrt_llm._torch.modules.linear import (
    flashinfer_mxfp8_autotune,
    flashinfer_mxfp8_decode_graph_capture,
)
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import enable_breakable_cuda_graph
from tensorrt_llm._torch.pyexecutor.engine import model_setup
from tensorrt_llm._torch.pyexecutor.engine.runners.common import pad_input_tokens
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner import PrefillCompiledModel
from tensorrt_llm._torch.utils import (
    get_per_request_prefill_cuda_graph_flag,
    model_extra_attrs,
    set_per_request_prefill_cuda_graph_flag,
    torch_compiling,
)
from tensorrt_llm.llmapi import PrefillCudaGraphBackend, TorchCompileConfig
from tensorrt_llm.llmapi.llm_args import _DEFAULT_PREFILL_CAPTURE_NUM_TOKENS, TorchLlmArgs
from tensorrt_llm.quantization.mode import QuantAlgo

pytestmark = pytest.mark.cpu_only
_TARGETS = {
    sm103_tp4: (
        sm103_tp4.MiniMaxM3Tp4ModelingV2,
        sm103_tp4.ModelingV2MiniMaxM3Nvfp4Sm103Tp4,
        4,
        None,
    ),
    tp2: (
        tp2.MiniMaxM3Tp2ModelingV2,
        tp2.ModelingV2MiniMaxM3Nvfp4Sm107Tp2,
        2,
        "SPARSE_DECODE_LC_PREFETCH_SELF_KV",
    ),
    tp4: (
        tp4.MiniMaxM3Tp4ModelingV2,
        tp4.ModelingV2MiniMaxM3Nvfp4Sm107Tp4,
        4,
        "SPARSE_DECODE_LC_PREFETCH_NEXT_KV",
    ),
    tp8: (
        tp8.MiniMaxM3Tp8ModelingV2,
        tp8.ModelingV2MiniMaxM3Nvfp4Sm107Tp8,
        8,
        "SPARSE_DECODE_LC8_PREFETCH_NEXT_KV",
    ),
}


@pytest.fixture
def make_cpu_model(
    monkeypatch: pytest.MonkeyPatch, make_m3_config: Callable[..., ModelConfig]
) -> Callable[..., torch.nn.Module]:
    def make_model(
        modeling: ModuleType,
        *,
        fused_projection: bool = False,
        shell: bool = False,
        nvfp4: bool = False,
        max_num_tokens: int = 32,
        moe_max_num_tokens: int | None = None,
    ) -> torch.nn.Module:
        core_type, shell_type, tp, prefetch_flag = _TARGETS[modeling]
        config = make_m3_config(
            tp,
            head_dim=16,
            fused_projection=fused_projection,
        )
        if nvfp4:
            config.quant_config.kv_cache_quant_algo = QuantAlgo.NVFP4
            config.pretrained_config.num_attention_heads = 16 * tp
        config.max_num_tokens = max_num_tokens
        if moe_max_num_tokens is not None:
            config.moe_max_num_tokens = moe_max_num_tokens
        # The constructors allocate CUDA resources that the host dispatch tests never use.
        with monkeypatch.context() as setup:
            if prefetch_flag is not None:
                setup.setattr(modeling, prefetch_flag, False)
            setup.setattr(torch.cuda, "Stream", lambda: None)
            setup.setattr(torch.cuda, "Event", lambda: None)
            setup.setattr(
                RopeParams,
                "create_rope_const_params",
                lambda self, **kwargs: (None, torch.empty(self.max_positions, self.dim)),
            )
            setup.setattr(
                modeling,
                "create_attention",
                lambda *args, **kwargs: Mock(
                    spec=modeling.MiniMaxM3MsaSparseAttention, attn_layer_config=SimpleNamespace()
                ),
            )
            if shell:
                setup.setattr(torch.cuda, "get_device_capability", lambda *args: modeling._SM)
                setup.setattr(modeling, "_require", [False])
                return shell_type(config)
            return core_type(config)

    return make_model


@dataclass
class _AttentionStep:
    num_tokens: int
    index_cache: torch.Tensor
    msa_out_cache_loc: torch.Tensor
    kv_cache_manager: object = None
    num_contexts: int = 1
    num_ctx_tokens: int = 0
    padded_num_tokens: int | None = None

    def msa_idx_k_cache(self, layer: int) -> torch.Tensor:
        return self.index_cache


@torch.library.custom_op("trtllm_test::m3_write_index_cache", mutates_args=("cache",))
def _write_index_cache(
    idx_qk: torch.Tensor, cache: torch.Tensor, slots: torch.Tensor
) -> torch.Tensor:
    cache.index_copy_(0, slots, idx_qk)
    return idx_qk.clone()


@_write_index_cache.register_fake
def _write_index_cache_fake(
    idx_qk: torch.Tensor, cache: torch.Tensor, slots: torch.Tensor
) -> torch.Tensor:
    return torch.empty_like(idx_qk)


@pytest.mark.parametrize(
    "modeling,nvfp4",
    [
        pytest.param(sm103_tp4, False, id="sm103-tp4"),
        pytest.param(tp2, False, id="tp2"),
        pytest.param(tp4, False, id="tp4"),
        pytest.param(tp8, False, id="tp8"),
        pytest.param(sm103_tp4, True, id="sm103-tp4-nvfp4"),
    ],
)
@pytest.mark.parametrize("attention_kind", ["dense", "fused_sparse", "unfused_sparse"])
def test_prefill_fullgraph_keeps_token_rows_dynamic(
    monkeypatch: pytest.MonkeyPatch,
    make_cpu_model,
    modeling: ModuleType,
    attention_kind: str,
    nvfp4: bool,
) -> None:
    fused = attention_kind == "fused_sparse"
    sparse = attention_kind != "dense"
    layer = int(sparse)
    core = make_cpu_model(modeling, fused_projection=fused, nvfp4=nvfp4)
    sentinel = -123
    metadata = _AttentionStep(
        num_tokens=0,
        index_cache=torch.full((105, 16), sentinel, dtype=torch.bfloat16),
        msa_out_cache_loc=torch.arange(105),
    )

    # Use identity projections and observe the arguments at the GPU kernel boundary.
    identity = torch.eye(16, dtype=torch.bfloat16)
    projection_rows = core.q_size + 2 * core.kv_size
    core.w[f"l{layer}_qkv_w"] = torch.nn.Parameter(
        identity.repeat(projection_rows // 16, 1), requires_grad=False
    )
    core.w[f"l{layer}_idx_w"] = torch.nn.Parameter(identity, requires_grad=False)
    core.w[f"l{layer}_o_w"] = torch.nn.Parameter(
        torch.cat((identity, torch.zeros(16, core.q_size - 16, dtype=identity.dtype)), dim=1),
        requires_grad=False,
    )
    warnings = []
    monkeypatch.setattr(modeling, "_require", [False])
    monkeypatch.setattr(modeling, "_logged", set())
    monkeypatch.setattr(modeling.logger, "warning", warnings.append)
    if nvfp4:
        core.kv_scales[layer] = torch.ones(3)
        core.inv_kv_scales[layer] = torch.ones(3)

    def attention(backend, q, k, v, idx_q, step, out, is_sparse, inv_scale, scale):
        assert is_sparse is sparse
        assert (k is None) is fused
        assert (v is None) is fused
        assert (idx_q is not None) is sparse
        assert q.shape[0] == step.num_tokens
        assert inv_scale is (core.inv_kv_scales[layer] if nvfp4 else None)
        assert scale is (core.kv_scales[layer] if nvfp4 else None)
        if sparse and not fused:
            torch.testing.assert_close(metadata.index_cache[: step.num_tokens], idx_q)
            assert (metadata.index_cache[step.num_tokens :] == sentinel).all()
        out.copy_(q + 1)

    def fused_producer(core, layer, packed, positions, *cache_args):
        assert packed.shape[0] == positions.shape[-1] == metadata.num_tokens
        return packed[:, : core.q_size], packed[:, :16]

    def write_index(core, layer, projected, positions, cache_for_layer, slots):
        assert positions.shape[-1] == projected.shape[0]
        return _write_index_cache(projected, cache_for_layer(layer), slots[: projected.shape[0]])

    monkeypatch.setattr(
        modeling, "_mxfp8_linear", lambda core, hidden, weight, scale, mode: hidden @ weight.t()
    )
    monkeypatch.setattr(modeling, "m3_msa_attention", attention)
    monkeypatch.setattr(modeling, "_qk_norm_rope", lambda core, layer, qkv, *args: qkv)
    if modeling in (tp2, tp8) and not sparse:
        monkeypatch.setattr(modeling, "_dense_qk_norm_rope_fp8", lambda core, layer, qkv, pos: qkv)
    if fused:
        monkeypatch.setattr(modeling, "_sparse_qkv_producer", fused_producer)
    elif sparse:
        monkeypatch.setattr(modeling, "m3_bf16_linear", lambda x, w: x @ w.t())
        monkeypatch.setattr(modeling, "_fp8_index_qk_norm_rope", write_index)
    target = modeling.PrefillTarget(core)

    def forward(inputs_embeds: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(inputs_embeds.shape[0])[None]
        step = target.step_args(metadata)
        output, _ = target._attention(layer, positions, inputs_embeds, step)
        return output

    # Use the production graph split with CPU execution of each segment.
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: (0, 0))
    monkeypatch.setattr(Backend, "build_custom_passes", lambda *args: [])
    compiler = Backend(enable_inductor=False, enable_piecewise_cuda_graph=True)
    counter = CompileCounter()

    def compile_piecewise(gm: torch.fx.GraphModule, inputs: list[torch.Tensor]) -> Callable:
        counter(gm, inputs)
        return compiler(gm, inputs)

    torch._dynamo.reset()
    compiled = torch.compile(forward, fullgraph=True, dynamic=True, backend=compile_piecewise)
    generator = torch.Generator().manual_seed(7090784)
    with (
        model_extra_attrs({"attention_metadata": lambda: metadata}),
        torch_compiling(True),
        enable_breakable_cuda_graph(),
    ):
        # More than Dynamo's recompile limit, with one padding row each time.
        for rows in range(65, 105):
            metadata.num_tokens = rows
            metadata.num_ctx_tokens = rows
            metadata.padded_num_tokens = rows + 1
            metadata.index_cache.fill_(sentinel)
            hidden = torch.randn(rows + 1, 16, generator=generator, dtype=torch.bfloat16)
            torch.testing.assert_close(compiled(hidden)[:rows], hidden[:rows] + 1)
    assert counter.frame_count == 1
    assert len(compiler._piecewise_runners) == 2
    assert not warnings

    metadata.padded_num_tokens = rows
    with torch_compiling(False):
        torch.testing.assert_close(forward(hidden[:rows]), hidden[:rows] + 1)
        if nvfp4 and sparse and not fused:
            assert len(warnings) == 1
            assert "fuse_qkv_index_projection is disabled" in warnings[0]
            torch.testing.assert_close(forward(hidden[:rows]), hidden[:rows] + 1)
            assert len(warnings) == 1
            modeling._require[0] = True
            with pytest.raises(modeling.FastPathUnavailable, match="fuse_qkv_index_projection"):
                forward(hidden[:rows])

            def catches_required_failure(inputs_embeds: torch.Tensor) -> torch.Tensor:
                try:
                    return forward(inputs_embeds)
                except modeling.FastPathUnavailable:
                    return inputs_embeds - 1

            required = torch.compile(catches_required_failure, fullgraph=True, backend="eager")
            torch.testing.assert_close(required(hidden[:rows]), hidden[:rows] - 1)


def test_require_refuses_unfused_nvfp4_before_compile(
    monkeypatch: pytest.MonkeyPatch,
    make_cpu_model: Callable[..., torch.nn.Module],
) -> None:
    monkeypatch.setattr(sm103_tp4, "_require", [True])
    make_cpu_model(sm103_tp4, nvfp4=True, fused_projection=True)
    make_cpu_model(sm103_tp4)
    with pytest.raises(sm103_tp4.FastPathUnavailable, match="fuse_qkv_index_projection"):
        make_cpu_model(sm103_tp4, nvfp4=True)


def test_compiled_mxfp8_mode_is_fixed_at_construction() -> None:
    state = _Mxfp8GemmState()
    method = state.quant_method
    method.backend = "auto"
    with flashinfer_mxfp8_decode_graph_capture(), flashinfer_mxfp8_autotune():
        with torch_compiling(False):
            eager = _mx_mode(state)
            assert eager.decode_graph and eager.autotune and eager.flashinfer
        with torch_compiling(True):
            assert _mx_mode(state) is state.compiled_mode
    # The engine's warmup flips the tuning flags after the first compile and before capture.
    method.enable_native_autotune()
    method.tune_mxfp8_backends = True
    method.mark_native_autotuned()
    method.mark_flashinfer_autotuned()
    with torch_compiling(True):
        compiled = _mx_mode(state)
    assert compiled is state.compiled_mode
    assert not (compiled.decode_graph or compiled.autotune or compiled.tuned_quantize_gemm)
    assert not compiled.flashinfer


@pytest.fixture
def make_meta_model(
    make_cpu_model: Callable[..., torch.nn.Module],
) -> Callable[..., torch.nn.Module]:
    """A real core or shell with meta weights. Tracing runs every op's fake, so compiled prefill dispatch runs
    exactly as written, with no GPU kernel and nothing stubbed."""

    def make_core(
        modeling: ModuleType,
        *,
        fused_projection: bool,
        shell: bool = False,
        max_num_tokens: int = 32,
    ) -> torch.nn.Module:
        model = make_cpu_model(
            modeling,
            fused_projection=fused_projection,
            shell=shell,
            max_num_tokens=max_num_tokens,
        )
        core = model.model if shell else model
        for weight in core.w.values():
            weight.data.fill_(1)
        # post_load_weights derives the MoE kernel scalars on the host before the targets are built.
        moe = {i: core._derive_moe(i) for i in sorted(core.moe_layers)}
        core.to("meta")
        core.moe = {
            i: dataclasses.replace(
                scalars,
                **{
                    field.name: getattr(scalars, field.name).to("meta")
                    for field in dataclasses.fields(scalars)
                },
            )
            for i, scalars in moe.items()
        }
        core._prefill = modeling.PrefillTarget(core)
        core._decode = modeling.DecodeTarget(core)
        return model

    return make_core


def _embedding_owner(
    table: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    rows: int,
    id_dtype: torch.dtype,
) -> SimpleNamespace:
    return SimpleNamespace(
        table=table,
        weight=weight,
        eps=eps,
        raw=table.new_empty((rows, table.shape[1])),
        output=table.new_empty((rows, table.shape[1])),
        use_pdl=True,
    )


@dataclass
class _UnreadCaches:
    """The metadata handles ``step_args`` borrows. Compiled prefill reads them only inside the attention boundary."""

    kv_cache_manager: object = None
    msa_out_cache_loc: object = None

    def msa_idx_k_cache(self, layer: int) -> torch.Tensor:
        raise AssertionError("traced prefill code read the index-K cache")


class _GraphRecorder:
    def __init__(self) -> None:
        self.graphs: list[torch.fx.GraphModule] = []

    def __call__(self, gm: torch.fx.GraphModule, inputs: list[torch.Tensor]) -> Callable:
        self.graphs.append(gm)
        return gm.forward

    def ops(self, graph: torch.fx.GraphModule) -> list[str]:
        return [str(node.target) for node in graph.graph.nodes if node.op == "call_function"]


_TARGET_IDS = ((sm103_tp4, "sm103-tp4"), (tp2, "tp2"), (tp4, "tp4"), (tp8, "tp8"))
_ATTENTION = "trtllm.modeling_v2_m3_prefill_attention.default"
_ROUTED_EXPERTS = "trtllm.modeling_v2_m3_prefill_routed_experts.default"
# The serving token budget. The MoE runner then gets every trailing argument at its default, which the dispatcher
# drops before calling the op's fake.
_SERVING_TOKENS = {"max_num_tokens": 8192, "moe_max_num_tokens": 8192}


@pytest.mark.parametrize(
    (
        "modeling",
        "fused_projection",
        "core_attrs",
        "buckets",
        "op",
        "calls_per_graph",
        "value_dump",
    ),
    [
        # Descending buckets across the eager dispatch's row thresholds (8, 9..48, 32) share one graph.
        *(
            pytest.param(
                modeling,
                fused,
                _SERVING_TOKENS,
                (64, 48, 33, 32, 9, 8, 2),
                _ATTENTION,
                [2],
                False,
                id=f"{name}-{'fused' if fused else 'unfused'}",
            )
            for modeling, name in _TARGET_IDS
            for fused in (True, False)
        ),
        # TP2's tensor-core router takes up to 48 rows: one graph above them, one at or below.
        pytest.param(
            tp2,
            True,
            {**_SERVING_TOKENS, "router_tc_cluster16": True},
            (64, 48, 9, 8, 2),
            "trtllm.minimax_m3_router_tc",
            [0, 1],
            False,
            id="tp2-router-tc",
        ),
        # 16-row MoE chunks over the default capture buckets: the chunk loop is one op per MoE layer, so no chunk
        # count compiles a graph of its own (the one-row bucket is Dynamo's size-1 specialization).
        *(
            pytest.param(
                modeling,
                True,
                {
                    "moe_max_num_tokens": 16,
                    "max_num_tokens": max(_DEFAULT_PREFILL_CAPTURE_NUM_TOKENS),
                },
                sorted(_DEFAULT_PREFILL_CAPTURE_NUM_TOKENS, reverse=True),
                _ROUTED_EXPERTS,
                [1, 1],
                False,
                id=f"{name}-moe-chunks",
            )
            for modeling, name in _TARGET_IDS
        ),
        pytest.param(
            sm103_tp4,
            True,
            {
                "moe_max_num_tokens": 16,
                "max_num_tokens": max(_DEFAULT_PREFILL_CAPTURE_NUM_TOKENS),
            },
            sorted(_DEFAULT_PREFILL_CAPTURE_NUM_TOKENS, reverse=True),
            _ROUTED_EXPERTS,
            [1, 1],
            True,
            id="sm103-tp4-value-dump",
        ),
    ],
)
def test_compiled_prefill_core_graphs(
    monkeypatch: pytest.MonkeyPatch,
    make_meta_model: Callable[..., torch.nn.Module],
    modeling: ModuleType,
    fused_projection: bool,
    core_attrs: dict,
    buckets: tuple[int, ...],
    op: str,
    calls_per_graph: list[int],
    value_dump: bool,
) -> None:
    monkeypatch.setattr(modeling, "_VALUE_DUMP", value_dump)
    monkeypatch.setattr(modeling, "_VALUES", set())
    core = make_meta_model(modeling, fused_projection=fused_projection)
    for name, value in core_attrs.items():
        setattr(core, name, value)
    # TRTLLM_MODELING_V2_VALIDATE's step-contract check is pending until the first eager prefill clears it.
    core._prefill._contract_pending = True
    recorder = _GraphRecorder()
    torch._dynamo.reset()
    compiled = torch.compile(core, fullgraph=True, dynamic=True, backend=recorder)
    with (
        torch._dynamo.config.patch(cache_size_limit=model_setup.DYNAMO_RECOMPILE_LIMIT),
        torch_compiling(True),
        model_extra_attrs({}),
    ):
        for rows in buckets:
            output = compiled(
                attn_metadata=_UnreadCaches(),
                input_ids=torch.empty(rows, dtype=torch.long, device="meta"),
                position_ids=torch.empty(1, rows, dtype=torch.int32, device="meta"),
                has_context=True,
            )
            assert output.shape == (rows, core.hidden)
            core._prefill._contract_pending = False

    assert [recorder.ops(graph).count(op) for graph in recorder.graphs] == calls_per_graph
    assert not modeling._VALUES
    modeling._record("eager-control", 5)
    assert modeling._VALUES == ({("eager-control", 5)} if value_dump else set())
    for graph in recorder.graphs:
        ops = recorder.ops(graph)
        # Request-dependent attention runs at a piecewise boundary, once per layer.
        assert ops.count(_ATTENTION) == core.num_layers
        # Eager-only kernels stay out: the C++ dense SwiGLU and directly launched Triton kernels.
        assert not [op for op in ops if "swiglu_oai" in op or "triton_kernel_wrapper" in op]


@pytest.mark.parametrize(
    "modeling", [sm103_tp4, tp2, tp4, tp8], ids=["sm103-tp4", "tp2", "tp4", "tp8"]
)
def test_shell_compiles_only_eligible_prefill(
    monkeypatch: pytest.MonkeyPatch,
    make_meta_model: Callable[..., torch.nn.Module],
    modeling: ModuleType,
) -> None:
    monkeypatch.setattr(modeling, "_require", [False])
    monkeypatch.setattr(modeling, "_logged", set())
    monkeypatch.setattr(modeling, "_VALUES", set())
    shell = make_meta_model(modeling, shell=True, fused_projection=True, max_num_tokens=8192)
    core = shell.model
    original_embedding = modeling.m3_embedding

    with monkeypatch.context() as setup:
        setup.setattr(modeling, "DecodeEmbedding", _embedding_owner)
        core._build_embed_owners()

    def embedding(input_ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if torch.compiler.is_compiling():
            return original_embedding(input_ids, weight)
        raise _EagerPrefillEmbedding

    def decode_embedding(*args: object, **kwargs: object) -> torch.Tensor:
        raise _EagerDecodeEmbedding

    monkeypatch.setattr(modeling, "m3_embedding", embedding)
    monkeypatch.setattr(modeling, "m3_embedding_firstnorm", decode_embedding)
    monkeypatch.setattr(shell.logits_processor, "forward", lambda hidden, *args: hidden)
    recorder = _GraphRecorder()
    args = TorchLlmArgs.model_construct(
        prefill_cuda_graph_backend=PrefillCudaGraphBackend.PIECEWISE,
        prefill_capture_num_tokens=[8, 32],
        torch_compile_config=TorchCompileConfig(),
    )
    model, prefill_only = model_setup.apply_torch_compile(
        shell, recorder, llm_args=args, fullgraph=True
    )
    # Decode and above-ceiling prefill keep their eager dispatch.
    assert model is shell and prefill_only
    assert isinstance(shell.model, PrefillCompiledModel)
    previous_flag = get_per_request_prefill_cuda_graph_flag()
    torch._dynamo.reset()
    try:
        for contexts, generations, rows, eligible, expected_graphs in (
            (0, 8, 8, False, 0),
            (1, 0, 8, True, 1),
            (1, 1, 8, True, 1),
            (1, 0, 65, False, 1),
        ):
            metadata = _ShellStep(contexts, generations, rows)
            buffer_rows = max(rows, max(args.prefill_capture_num_tokens))
            input_ids = torch.empty(buffer_rows, dtype=torch.long, device="meta")
            position_ids = torch.empty(1, buffer_rows, dtype=torch.int32, device="meta")
            padded_rows = pad_input_tokens(
                metadata,
                rows,
                contexts,
                None,
                input_ids=input_ids,
                position_ids=position_ids,
                dist=None,
                enable_attention_dp=False,
                prefill_cuda_graph_backend=args.prefill_cuda_graph_backend,
                prefill_cuda_graph_num_tokens=args.prefill_capture_num_tokens,
            )
            assert get_per_request_prefill_cuda_graph_flag() is eligible
            with torch_compiling(eligible):
                if eligible:
                    output = model(
                        attn_metadata=metadata,
                        input_ids=input_ids[:padded_rows],
                        position_ids=position_ids[..., :padded_rows],
                    )
                    assert output.shape == (rows, core.hidden)
                else:
                    expected_kernel = (
                        _EagerDecodeEmbedding if contexts == 0 else _EagerPrefillEmbedding
                    )
                    with pytest.raises(expected_kernel):
                        model(
                            attn_metadata=metadata,
                            input_ids=input_ids[:padded_rows],
                            position_ids=position_ids[..., :padded_rows],
                        )
            assert len(recorder.graphs) == expected_graphs
    finally:
        set_per_request_prefill_cuda_graph_flag(previous_flag)


@pytest.mark.parametrize(
    ("rows", "expected_chunk_rows"),
    [(33, [11, 11, 11]), (35, [12, 12, 11])],
    ids=("equal-33", "unequal-35"),
)
def test_compiled_prefill_routed_chunks(
    monkeypatch: pytest.MonkeyPatch,
    make_cpu_model: Callable[..., torch.nn.Module],
    rows: int,
    expected_chunk_rows: list[int],
) -> None:
    core = make_cpu_model(
        sm103_tp4, fused_projection=True, max_num_tokens=64, moe_max_num_tokens=16
    )
    routed_layer = min(core.moe_layers)
    target = sm103_tp4.PrefillTarget(core)
    chunk_rows: list[int] = []

    def experts(
        owner: torch.nn.Module,
        layer: int,
        hidden: torch.Tensor,
        scales: torch.Tensor | None,
        logits: torch.Tensor,
        finalize: bool,
    ) -> torch.Tensor:
        assert owner is core and layer == routed_layer and scales is None and finalize
        assert hidden.shape[0] <= core.moe_max_num_tokens
        chunk_rows.append(hidden.shape[0])
        return hidden * 2 + logits[:, :1]

    monkeypatch.setattr(sm103_tp4, "_routed_experts", experts)
    monkeypatch.setattr(sm103_tp4, "m3_fp32_linear", lambda hidden, weight: hidden[:, :8])

    def forward(hidden: torch.Tensor) -> torch.Tensor:
        return target._routed(routed_layer, hidden)

    recorder = _GraphRecorder()
    torch._dynamo.reset()
    compiled = torch.compile(forward, fullgraph=True, dynamic=True, backend=recorder)
    with torch_compiling(True):
        for offset in (0, 7):
            hidden = (
                torch.arange(rows, dtype=torch.bfloat16)[:, None]
                .expand(-1, core.hidden)
                .contiguous()
                + offset
            )
            chunk_rows.clear()
            torch.testing.assert_close(compiled(hidden), hidden * 2 + hidden[:, :1])
            assert chunk_rows == expected_chunk_rows
            assert sum(chunk_rows) == rows
            if rows == 35:
                assert len(set(chunk_rows)) > 1
    assert len(recorder.graphs) == 1
    assert recorder.ops(recorder.graphs[0]).count(_ROUTED_EXPERTS) == 1


class _EagerPrefillEmbedding(RuntimeError):
    pass


class _EagerDecodeEmbedding(RuntimeError):
    pass


class _ShellStep(_UnreadCaches):
    padded_num_tokens = None
    msa_decode_span = 1
    msa_block_table = None
    msa_seq_lens_cuda = None
    _msa_short_ok = False
    msa_short_table = None
    msa_proxy_max_score_view = None
    msa_worst_case_max_k_tiles = 0
    msa_n_valid_blocks = None

    def __init__(self, contexts: int, generations: int, rows: int) -> None:
        self.contexts = contexts
        self.num_seqs = contexts + generations
        self.num_tokens = rows
        self.num_ctx_tokens = rows - generations
        self.max_seq_len = self.num_ctx_tokens if contexts else 1

    @property
    def num_contexts(self) -> int:
        if torch.compiler.is_compiling():
            raise AssertionError("the compiled core read the shell's phase from metadata")
        return self.contexts


@dataclass
class _Batch:
    num_tokens: int
    num_contexts: int


class _TargetProbe:
    def __init__(self, name: str) -> None:
        self.name = name

    def forward(self, *args: object) -> str:
        return self.name


class _NoCounts:
    """Attention metadata whose step counts must not be read."""

    def __getattr__(self, name: str) -> object:
        raise AssertionError(f"the core read attn_metadata.{name}")


@pytest.mark.parametrize("fullgraph", [False, True])
def test_sm103_decode_rejects_whole_core_compile(
    monkeypatch: pytest.MonkeyPatch,
    make_meta_model: Callable[..., torch.nn.Module],
    fullgraph: bool,
) -> None:
    monkeypatch.setattr(sm103_tp4, "_require", [False])
    shell = make_meta_model(sm103_tp4, shell=True, fused_projection=True)
    with monkeypatch.context() as setup:
        setup.setattr(sm103_tp4, "DecodeEmbedding", _embedding_owner)
        shell.model._build_embed_owners()

    def decode_embedding(*args: object, **kwargs: object) -> torch.Tensor:
        raise _EagerDecodeEmbedding("decode embedding boundary reached")

    monkeypatch.setattr(sm103_tp4, "m3_embedding_firstnorm", decode_embedding)
    args = TorchLlmArgs.model_construct(
        prefill_cuda_graph_backend=PrefillCudaGraphBackend.DISABLED,
        torch_compile_config=TorchCompileConfig(enable_fullgraph=fullgraph),
    )
    recorder = _GraphRecorder()
    model, prefill_only = model_setup.apply_torch_compile(
        shell, recorder, llm_args=args, fullgraph=fullgraph
    )
    assert not prefill_only
    torch._dynamo.reset()
    try:
        with (
            torch_compiling(True),
            pytest.raises(
                RuntimeError,
                match="requires prefill_cuda_graph_backend='piecewise' for torch.compile",
            ),
        ):
            model(
                attn_metadata=_ShellStep(0, 8, 8),
                input_ids=torch.empty(8, dtype=torch.long, device="meta"),
                position_ids=torch.empty(1, 8, dtype=torch.int32, device="meta"),
            )
        assert not recorder.graphs
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize(
    "modeling", [sm103_tp4, tp2, tp4, tp8], ids=["sm103-tp4", "tp2", "tp4", "tp8"]
)
def test_core_dispatches_on_the_shell_phase(make_cpu_model, modeling: ModuleType) -> None:
    core = make_cpu_model(modeling)
    core._prefill = _TargetProbe("prefill")
    core._decode = _TargetProbe("decode")
    forward = _TARGETS[modeling][0].forward
    input_ids = torch.ones(4, dtype=torch.long)

    # Direct calls derive the phase from the context count: mixed steps belong to prefill.
    for num_contexts, expected in ((0, "decode"), (1, "prefill"), (7, "prefill")):
        metadata = _Batch(num_tokens=4, num_contexts=num_contexts)
        assert forward(core, metadata, input_ids) == expected

    # The shell's phase wins, and the core then reads no step count.
    assert forward(core, _NoCounts(), input_ids, has_context=True) == "prefill"
    assert forward(core, _NoCounts(), input_ids, has_context=False) == "decode"
