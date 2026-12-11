# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DEP core on the served sparse config: ``indexer_kv_dtype="nvfp4"`` with the fused QKV/index projection.

* Main's built-in runtime check refuses that config; the DEP core admits it while it builds main's model, only then,
  and keeps every other check of main's (wrong dtype, wrong implementation, no quantized main KV cache).
* Building the DEP target with the served config reaches main's model construction with the check passing.
* The NVFP4 index-K producers the core installs on main's attention layers write what the kernels and the sink pack
  write (bitwise): the horizontal producer through the FP8 sink and its pack, or (DEP_IDXK_PRODUCER_NVFP4) into the
  pages itself; the index-only producer through the sink. An FP8 index-K layer runs main's producers.
"""

import importlib
import inspect
import types

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.minimax_m3 import MiniMaxM3MsaSparseAttention
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
    idxk_nvfp4,
    native_ops,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.kernels import nvfp4_index_k
from tensorrt_llm._torch.models import modeling_minimaxm3 as _mm3

PAGE = 128
DIM = 128
NUM_PAGES = 4
BYTES_PER_TOKEN = DIM // 2 + DIM // 16
# Two requests of 8 query tokens: page edges, a padded row (-1); every slot inside the pool (the sink pack and the
# producers see the cache manager's slots, which always are).
SLOTS = (0, 1, 127, 128, 129, 255, -1, 300, 301, 302, 303, 304, 256, 257, 258, 511)
POSITIONS = tuple(range(100, 108)) + tuple(range(7, 15))
NUM_HEADS_Q, NUM_KV_HEADS = 64, 4
EPS = 1e-5


def _quant_mode(fp4_kv=True, fp8_kv=False):
    return types.SimpleNamespace(has_fp4_kv_cache=lambda: fp4_kv, has_fp8_kv_cache=lambda: fp8_kv)


def _model_config(indexer="nvfp4", implementation="msa", fuse=True, fp4_kv=True):
    sparse = types.SimpleNamespace(
        algorithm="minimax_m3",
        implementation=implementation,
        fuse_qkv_index_projection=fuse,
        indexer_kv_dtype=indexer,
    )
    quant = types.SimpleNamespace(quant_mode=_quant_mode(fp4_kv=fp4_kv))
    return types.SimpleNamespace(sparse_attention_config=sparse, quant_config=quant)


def test_main_check_refuses_the_served_config_outside_the_dep_scope():
    with pytest.raises(ValueError, match="indexer_kv_dtype='fp8'"):
        _mm3._validate_sparse_attention_runtime_config(_model_config())
    with idxk_nvfp4.admit_served_sparse_config():
        _mm3._validate_sparse_attention_runtime_config(_model_config())
        _mm3._validate_sparse_attention_runtime_config(_model_config(indexer="fp8"))
        # Main's other checks stay.
        with pytest.raises(ValueError, match="indexer_kv_dtype='fp8'"):
            _mm3._validate_sparse_attention_runtime_config(_model_config(indexer="bf16"))
        with pytest.raises(ValueError, match="NVFP4 KV cache requires"):
            _mm3._validate_sparse_attention_runtime_config(_model_config(implementation="triton"))
        with pytest.raises(ValueError, match="'msa' implementation"):
            _mm3._validate_sparse_attention_runtime_config(
                _model_config(implementation="triton", fp4_kv=False)
            )
        with pytest.raises(ValueError, match="FP8 or NVFP4 main KV cache"):
            _mm3._validate_sparse_attention_runtime_config(_model_config(fp4_kv=False))
    # Restored on exit, also after an exception inside the scope.
    with pytest.raises(RuntimeError):
        with idxk_nvfp4.admit_served_sparse_config():
            raise RuntimeError("inside")
    assert _mm3._validate_sparse_attention_runtime_config is idxk_nvfp4._MAIN_VALIDATE
    with pytest.raises(ValueError, match="indexer_kv_dtype='fp8'"):
        _mm3._validate_sparse_attention_runtime_config(_model_config())


def test_main_model_reads_the_check_through_the_module():
    # The scope swaps the module attribute; main's model must look it up there at construction.
    source = inspect.getsource(_mm3.MiniMaxM3Model.__init__)
    assert "_validate_sparse_attention_runtime_config(model_config)" in source


class _Reached(Exception):
    pass


def test_dep_target_build_admits_the_served_sparse_config(monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
        modeling,
    )

    seen = []

    def main_init(self, model_config):
        # Main's model runs this check first (MiniMaxM3Model.__init__); the rest needs real weights and devices.
        _mm3._validate_sparse_attention_runtime_config(model_config)
        seen.append(model_config.sparse_attention_config.indexer_kv_dtype)
        raise _Reached

    monkeypatch.setattr(modeling.MiniMaxM3VLForConditionalGeneration, "__init__", main_init)
    config = _model_config()
    config.mapping = types.SimpleNamespace(rank=0, world_size=8, moe_ep_size=8)
    with pytest.raises(_Reached):
        modeling.ModelingV2MiniMaxM31FlashNvfp4Sm107Dep(config)
    assert seen == ["nvfp4"]
    assert _mm3._validate_sparse_attention_runtime_config is idxk_nvfp4._MAIN_VALIDATE


def test_megamoe_local_leaf_builds_through_the_megamoe_constructor(monkeypatch):
    # The DEP core's MoE layers resolve to the family MegaMoE local leaf (registered ahead of the stock leaf); the
    # backend factory must build it with the stock MegaMoE leaf's arguments, not refuse it as an unknown backend.
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.moe.megamoe_local import local_impl
    from tensorrt_llm._torch.moe.fused_moe.mega_moe import MegaMoECuteDsl
    from tensorrt_llm._torch.moe.fused_moe.moe_resolution import IMPL_PRIORITY

    # fused_moe re-exports the create_moe function under the factory module's name: import the module by path.
    factory = importlib.import_module("tensorrt_llm._torch.moe.fused_moe.create_moe")

    leaf = local_impl.TrtllmCutedslMegaMoeLocalNvfp4Impl
    assert IMPL_PRIORITY.index(leaf) + 1 == IMPL_PRIORITY.index(MegaMoECuteDsl)
    # A virtual subclass: the factory's MegaMoE branch takes it, and nothing of the stock leaf is inherited.
    assert issubclass(leaf, MegaMoECuteDsl)
    assert MegaMoECuteDsl not in leaf.__mro__
    for name in (
        "takes_router_logit_partials",
        "fuse_shared_expert",
        "release_ugpu_localized_weights",
    ):
        assert getattr(leaf, name, None) is not getattr(MegaMoECuteDsl, name), name
    seen = {}
    monkeypatch.setattr(leaf, "__init__", lambda self, **kwargs: seen.update(kwargs))
    built = factory.create_moe_backend(
        moe_cls=leaf,
        routing_method=None,
        num_experts=8,
        hidden_size=128,
        intermediate_size=256,
        dtype=torch.bfloat16,
        layer_idx=3,
    )
    assert type(built) is leaf
    assert (
        seen["num_experts"],
        seen["hidden_size"],
        seen["intermediate_size"],
        seen["layer_idx"],
    ) == (
        8,
        128,
        256,
        3,
    )
    assert seen["init_load_balancer"] is False


@pytest.mark.parametrize("core", ["dep", "dep2ctx", "tp2", "tp2ctx", "tp8"])
def test_family_msa_step_metadata_is_the_family_backends(core):
    # A target whose layers run the family MSA backend must also declare it as the engine's attention backend, so the
    # step metadata the engine builds (``backend.Metadata``) is the one those layers read.
    import importlib

    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa import engine
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.msa_backend import (
        MiniMaxM31MsaSparseAttention,
    )

    module = importlib.import_module(
        f"tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__{core}.modeling"
    )
    if hasattr(module, "_runtime_hooks"):  # tp2 / tp8 build their hooks per instance
        declared = [("_runtime_hooks", module._runtime_hooks(None))]
    else:
        declared = [
            (v.__name__, vars(v)["runtime_hooks"])
            for v in vars(module).values()
            if isinstance(v, type)
            and v.__module__ == module.__name__
            and "runtime_hooks" in vars(v)
        ]
    assert declared, core
    assert engine.family_msa_enabled()
    for name, hooks in declared:
        assert hooks is not None and hooks.sparse_attention is not None, name
        assert hooks.sparse_attention.backend is MiniMaxM31MsaSparseAttention, name
        assert hooks.attention_backend_cls is MiniMaxM31MsaSparseAttention, name
        assert issubclass(MiniMaxM31MsaSparseAttention, MiniMaxM3MsaSparseAttention)
    assert hasattr(MiniMaxM31MsaSparseAttention.Metadata, "msa_nvfp4_decode_workspace")


def test_megamoe_local_route_quant_offer_is_the_scheduler_contract(monkeypatch):
    # The MoE scheduler reads the fused route+quant result as MoEFusedRouteQuant fields; the leaf's staged tensors
    # (ids, weights, NVFP4 rows, scale rows) must reach it in that type and order, and a decline stays None.
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.moe.megamoe_local import local_impl
    from tensorrt_llm._torch.moe.fused_moe.impl_contract import MoEFusedRouteQuant

    leaf = local_impl.TrtllmCutedslMegaMoeLocalNvfp4Impl
    staged = tuple(torch.full((2,), float(i)) for i in range(4))
    monkeypatch.setattr(leaf, "_fused_route_quant_staged", lambda self, x, logits: staged)
    got = leaf.try_fused_route_quant(object.__new__(leaf), None, None)
    assert isinstance(got, MoEFusedRouteQuant)
    assert (got.token_selected_experts, got.token_final_scales, got.x, got.x_sf) == staged
    assert got.routing_tables is None and got.routes_counted is False
    monkeypatch.setattr(leaf, "_fused_route_quant_staged", lambda self, x, logits: None)
    assert leaf.try_fused_route_quant(object.__new__(leaf), None, None) is None


# --- the producers on SM107 --------------------------------------------------------------------------------------


def _require_sm107():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("the NVFP4 index-K pages need SM107")


def _rope_cache(max_positions, rotary_dim=64, base=5_000_000.0):
    positions = torch.arange(max_positions, dtype=torch.float32, device="cuda")
    inverse_frequency = 1.0 / (
        base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device="cuda") / rotary_dim)
    )
    frequency = torch.outer(positions, inverse_frequency)
    return torch.stack((frequency.cos(), frequency.sin()), dim=1).contiguous()


class _Caches:
    """The caches a cache manager hands one layer: NVFP4 main K/V + scales, the NVFP4 index-K pages, the FP8 sink."""

    def __init__(self):
        self.data = torch.zeros(
            NUM_PAGES, 2, NUM_KV_HEADS, PAGE, 64, dtype=torch.uint8, device="cuda"
        )
        self.scales = torch.zeros(
            NUM_PAGES, 2, NUM_KV_HEADS, PAGE, 8, dtype=torch.uint8, device="cuda"
        )
        self.pages = torch.zeros(
            NUM_PAGES, 1, PAGE, BYTES_PER_TOKEN, dtype=torch.uint8, device="cuda"
        )
        self.sink = torch.zeros(NUM_PAGES, 1, PAGE, DIM, dtype=torch.float8_e4m3fn, device="cuda")

    def manager(self):
        caches = self
        return types.SimpleNamespace(
            get_buffers=lambda layer_idx, kv_layout: caches.data,
            is_nvfp4_layer=lambda layer_idx: True,
            get_block_scale_buffers=lambda layer_idx, kv_layout: caches.scales,
            get_nvfp4_index_k_sink=lambda: caches.sink,
            offloads_layer=lambda layer_idx: False,
        )


def _inputs(seed=1234):
    torch.manual_seed(seed)
    total_heads = NUM_HEADS_Q + 3 * NUM_KV_HEADS + 1
    packed = torch.randn(len(SLOTS), total_heads * DIM, dtype=torch.bfloat16, device="cuda")
    weights = [torch.randn(DIM, dtype=torch.bfloat16, device="cuda") * 0.5 for _ in range(4)]
    positions = torch.tensor(POSITIONS, dtype=torch.int32, device="cuda")
    slots = torch.tensor(SLOTS, dtype=torch.int32, device="cuda")
    inv_scales = torch.tensor([1.0, 1.75, 0.625], dtype=torch.float32, device="cuda")
    return packed, weights, positions, slots, inv_scales, _rope_cache(512)


def _attention(weights, inv_scales, rope, indexer="nvfp4"):
    """Main's attention layer as far as its index-K producers read it."""
    backend = object.__new__(MiniMaxM3MsaSparseAttention)
    backend.indexer_kv_dtype = indexer
    norms = [types.SimpleNamespace(weight=w, variance_epsilon=EPS) for w in weights]
    attn = types.SimpleNamespace(
        attn=backend,
        layer_idx=3,
        is_sparse_attention_layer=True,
        enable_fused_qkv_index_projection=True,
        main_kv_is_fp8=False,
        main_kv_is_nvfp4=True,
        num_heads=NUM_HEADS_Q,
        num_key_value_heads=NUM_KV_HEADS,
        sparse_num_index_heads=NUM_KV_HEADS,
        head_dim=DIM,
        sparse_index_dim=DIM,
        use_gemma_norm=True,
        q_norm=norms[0],
        k_norm=norms[1],
        index_q_norm=norms[2],
        index_k_norm=norms[3],
        rotary_emb=types.SimpleNamespace(rotary_cos_sin=rope),
        pos_embd_params=types.SimpleNamespace(
            is_neox=True, rope=types.SimpleNamespace(dim=64, theta=5_000_000.0)
        ),
        qkv_proj=types.SimpleNamespace(inv_kv_scales=inv_scales),
        main_calls=[],
    )
    attn._fused_fp8_qkv_indexer_norm_rope_kv_insert = lambda *a, **k: attn.main_calls.append("qkv")
    attn._fused_fp8_index_qk_norm_rope = lambda *a, **k: attn.main_calls.append("index")
    # The install also wraps the attention core (DEP_IDXQ_FOLD); main's core is not called here.
    attn._msa_attention_core = lambda *a, **k: attn.main_calls.append("core")
    idxk_nvfp4.install(
        [types.SimpleNamespace(self_attn=attn), types.SimpleNamespace(self_attn=None)]
    )
    return attn


def _metadata(caches, slots, num_contexts=1):
    return types.SimpleNamespace(
        kv_cache_manager=caches.manager(),
        msa_idx_k_cache=lambda layer_idx: caches.pages,
        msa_out_cache_loc=slots,
        num_contexts=num_contexts,
        sparse_offload_state=None,
    )


def _reference(packed, weights, positions, slots, inv_scales, rope, direct):
    """The kernels by hand: the producer into the pages (direct) or into the sink and the pack from it."""
    caches = _Caches()
    index_cache = caches.pages if direct else caches.sink
    q, index_q = native_ops.minimax_m3_nvfp4_qkv_indexer_norm_rope_kv_insert(
        packed,
        caches.data,
        caches.scales,
        index_cache,
        slots,
        inv_scales,
        NUM_HEADS_Q,
        NUM_KV_HEADS,
        NUM_KV_HEADS,
        DIM,
        64,
        EPS,
        *weights,
        rope,
        positions,
    )
    if not direct:
        nvfp4_index_k.write_from_sink(caches.sink, slots, len(SLOTS), caches.pages)
    return q.flatten(1), index_q.flatten(1), caches


def _assert_bitwise(got, want):
    assert torch.equal(got.contiguous().view(torch.uint8), want.contiguous().view(torch.uint8))


@pytest.mark.parametrize("direct", [False, True], ids=["sink_pack", "direct_pages"])
@pytest.mark.parametrize("num_contexts", [1, 0], ids=["mixed", "pure_decode"])
@torch.inference_mode()
def test_horizontal_producer_writes_what_the_kernels_write(direct, num_contexts, monkeypatch):
    _require_sm107()
    monkeypatch.setattr(idxk_nvfp4, "_IDXK_PRODUCER_NVFP4", direct)
    monkeypatch.setattr(idxk_nvfp4, "_IDX_PDL_EARLY_TRIGGER", True)
    packed, weights, positions, slots, inv_scales, rope = _inputs()
    attn = _attention(weights, inv_scales, rope)
    caches = _Caches()
    got = attn._fused_fp8_qkv_indexer_norm_rope_kv_insert(
        packed, positions, _metadata(caches, slots, num_contexts)
    )
    torch.cuda.synchronize()
    assert got is not None and attn.main_calls == []
    q, index_q, want = _reference(packed, weights, positions, slots, inv_scales, rope, direct)
    _assert_bitwise(got[0], q)
    _assert_bitwise(got[1], index_q)
    for name in ("data", "scales", "pages", "sink"):
        _assert_bitwise(getattr(caches, name), getattr(want, name))
    assert torch.count_nonzero(caches.pages).item() > 0
    # The pages: the sink pack leaves E4M3 rows behind, the direct mode never touches the sink.
    assert (torch.count_nonzero(caches.sink.view(torch.uint8)).item() == 0) == direct


@torch.inference_mode()
def test_index_only_producer_writes_the_sink_and_packs():
    _require_sm107()
    packed, weights, positions, slots, inv_scales, rope = _inputs(seed=99)
    attn = _attention(weights, inv_scales, rope)
    idx_qk = packed[:, -(NUM_KV_HEADS + 1) * DIM :].contiguous()
    caches = _Caches()
    got = attn._fused_fp8_index_qk_norm_rope(idx_qk, positions, _metadata(caches, slots))
    torch.cuda.synchronize()
    want = _Caches()
    index_q = torch.ops.trtllm.minimax_m3_fp8_indexer_qk_norm_rope(
        idx_qk,
        want.sink,
        slots,
        NUM_KV_HEADS,
        DIM,
        64,
        EPS,
        weights[2],
        weights[3],
        5_000_000.0,
        positions,
    )
    nvfp4_index_k.write_from_sink(want.sink, slots, len(SLOTS), want.pages)
    torch.cuda.synchronize()
    _assert_bitwise(got, index_q.flatten(1))
    _assert_bitwise(caches.sink, want.sink)
    _assert_bitwise(caches.pages, want.pages)
    assert torch.count_nonzero(caches.pages).item() > 0


@torch.inference_mode()
def test_fp8_index_layer_keeps_main_producers():
    _require_sm107()
    packed, weights, positions, slots, inv_scales, rope = _inputs()
    attn = _attention(weights, inv_scales, rope, indexer="fp8")
    caches = _Caches()
    metadata = _metadata(caches, slots)
    attn._fused_fp8_qkv_indexer_norm_rope_kv_insert(packed, positions, metadata)
    attn._fused_fp8_index_qk_norm_rope(packed[:, -(NUM_KV_HEADS + 1) * DIM :], positions, metadata)
    assert attn.main_calls == ["qkv", "index"]


@torch.inference_mode()
def test_offloaded_nvfp4_index_layer_is_refused():
    _require_sm107()
    packed, weights, positions, slots, inv_scales, rope = _inputs()
    attn = _attention(weights, inv_scales, rope)
    caches = _Caches()
    metadata = _metadata(caches, slots)
    metadata.sparse_offload_state = object()
    metadata.kv_cache_manager.offloads_layer = lambda layer_idx: True
    with pytest.raises(NotImplementedError, match="sparse KV offload"):
        attn._fused_fp8_qkv_indexer_norm_rope_kv_insert(packed, positions, metadata)


def test_dep2ctx_core_runs_its_own_nvfp4_index_k_rules():
    # The DEP2 context core builds its own model (no main model, so no main runtime check) and its producers take
    # the served NVFP4 index-K cache.
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep2ctx import (  # noqa: E501
        modeling as dep2ctx,
    )

    source = inspect.getsource(dep2ctx)
    assert "_validate_sparse_attention_runtime_config" not in source
    assert "modeling_minimaxm3 import" not in source.replace("modeling_minimaxm3_vl import", "")
    assert source.count('indexer_kv_dtype not in ("fp8", "nvfp4")') >= 2
