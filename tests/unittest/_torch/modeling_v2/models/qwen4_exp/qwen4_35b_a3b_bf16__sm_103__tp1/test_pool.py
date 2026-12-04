# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The pools this target binds (`pool.py`), against the stock manager the engine builds for it.

`pool.pool_geometry` and `pool.pool_layers` derive the pools from this checkpoint's config. The CPU
cases hold them to this checkpoint's numbers and hold each `check_*` to rejecting, on meta tensors,
a pool its kernel would accept and mis-address. The GPU cases build the stock
`Qwen4ExpHybridCacheManager` the way the engine does for the gates: the config through
`ModelConfig.from_pretrained`, the loader's KV and recurrent-state dtype resolution, the composite
model's text config handed to the manager, `get_kv_cache_manager_cls` and
`_create_kv_cache_manager`, at the gates' options (BF16 K/V, block reuse off, an 8 GiB host
cache, `mamba_ssm_cache_dtype` left at `auto`, max_seq_len 5120, max_batch_size 64). They build it
without MTP, and with MTP at depths 1 and 3 together with the draft manager. Each takes every view
through `pool.take_pools`, `pool.take_verify_pools` and `pool.take_draft_pools`, which check them
against the geometry.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path

import pytest
import torch
from utils.llm_data import llm_models_root

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_bf16__sm_103__tp1 import (
    pool as P,
)

CHECKPOINT = "qwen4_35b_a3b_bf16"
NUM_LAYERS = 40

# This checkpoint's config.json, which is all the engine reads to size the pools.
_TEXT = dict(
    attention_bias=False,
    attention_dropout=0.0,
    bos_token_id=248044,
    dtype="bfloat16",
    eos_token_id=248044,
    full_attention_interval=4,
    hc_count=4,
    hc_lowrank=256,
    head_dim=256,
    heads_per_ngram=8,
    hidden_act="silu",
    hidden_size=2048,
    indexer_budget=2048,
    indexer_compress_ratio=4,
    indexer_head_dim=128,
    indexer_kv_heads=1,
    indexer_n_heads=4,
    initializer_range=0.02,
    layer_types=["full_attention" if i % 4 == 3 else "linear_attention" for i in range(NUM_LAYERS)],
    linear_conv_kernel_dim=4,
    linear_key_head_dim=128,
    linear_num_key_heads=16,
    linear_num_value_heads=32,
    linear_value_head_dim=128,
    make_ngram_vocab_size_divisible_by=512,
    mamba_ssm_dtype="float32",
    max_position_embeddings=1048576,
    model_type="qwen4_moe_text",
    moe_intermediate_size=512,
    mtp=dict(
        hybrid=True,
        layer_types=["full_attention"],
        mtp_use_hidden_state_from_layer=None,
        num_hidden_layers=1,
        rope_theta=10000000,
    ),
    mtp_num_hidden_layers=1,
    mtp_use_dedicated_embeddings=False,
    ngram_size=3,
    ngram_vocab_size_base=10000000,
    num_attention_heads=16,
    num_experts=256,
    num_experts_per_tok=8,
    num_hidden_layers=NUM_LAYERS,
    num_key_value_heads=2,
    output_gate_type="sigmoid",
    output_router_logits=False,
    pad_token_id=None,
    partial_rotary_factor=0.25,
    ple_conv_kernel_size=4,
    ple_embed_dim=2048,
    ple_layer_ids=[2],
    rms_norm_eps=1e-06,
    rope_parameters=dict(
        mrope_interleaved=True,
        mrope_section=[11, 11, 10],
        partial_rotary_factor=0.25,
        rope_theta=10000000,
        rope_type="default",
    ),
    router_aux_loss_coef=0.001,
    shared_expert_intermediate_size=512,
    split_ngram_parts=128,
    tie_word_embeddings=False,
    use_cache=True,
    vocab_size=248320,
)
_VISION = dict(
    deepstack_visual_indexes=[],
    depth=27,
    hidden_act="gelu_pytorch_tanh",
    hidden_size=1152,
    in_channels=3,
    initializer_range=0.02,
    intermediate_size=4304,
    model_type="qwen4_moe_vision",
    num_heads=16,
    num_position_embeddings=2304,
    out_hidden_size=2048,
    patch_size=16,
    spatial_merge_size=2,
    temporal_patch_size=2,
)
CONFIG = dict(
    architectures=["Qwen4MoeForConditionalGeneration"],
    image_token_id=248056,
    language_model_only=False,
    model_type="qwen4_moe",
    text_config=_TEXT,
    tie_word_embeddings=False,
    transformers_version="5.8.0.dev0",
    video_token_id=248057,
    vision_config=_VISION,
    vision_end_token_id=248054,
    vision_start_token_id=248053,
)

TOKENS_PER_BLOCK = 32  # `kv_cache_config.tokens_per_block`'s default, which the gates keep

#: What the target binds for this checkpoint.
GEOMETRY = dict(
    tokens_per_block=TOKENS_PER_BLOCK,
    heads_kv=2,
    head_dim=256,
    index_kv_heads=1,
    index_head_dim=128,
    conv_dim=2 * 16 * 128 + 32 * 128,
    conv_kernel=4,
    num_k_heads=16,
    num_v_heads=32,
    head_k_dim=128,
    head_v_dim=128,
    stream=4 * 2048,
    ple_state_len=(4 - 1) * 3,
    ngram_context_len=3 - 1,
    dtype=torch.bfloat16,
)
ATTN_LAYERS = tuple(range(3, NUM_LAYERS, 4))
GDN_LAYERS = tuple(i for i in range(NUM_LAYERS) if i % 4 != 3)
PLE_LAYER = 1  # `ple_layer_ids: [2]` counts from one
MTP_LAYER = NUM_LAYERS

#: The gates' engine arguments (task.yaml's runtime block and the unit's LLM-API options).
MAX_SEQ_LEN = 5120
MAX_BATCH_SIZE = 64
MAX_NUM_TOKENS = 8192
GATE_KV_CACHE = dict(enable_block_reuse=False, host_cache_size=8 << 30)
#: A device budget for the test's managers; the gates size theirs from free memory.
MAX_TOKENS = 16384

_needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the manager allocates its pools on the GPU"
)


@pytest.fixture(scope="module")
def config_dir(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp(CHECKPOINT)
    (path / "config.json").write_text(json.dumps(CONFIG))
    return path


@pytest.fixture(scope="module")
def text_config(config_dir):
    """The text config the engine sizes the manager from: the composite config's, as the loader
    reads it."""
    from tensorrt_llm._torch.pyexecutor.config_utils import load_pretrained_config

    return load_pretrained_config(str(config_dir), trust_remote_code=True).text_config


@pytest.fixture(scope="module")
def g(text_config) -> P.PoolGeometry:
    return P.pool_geometry(text_config, tokens_per_block=TOKENS_PER_BLOCK, dtype=torch.bfloat16)


# ------------------------------------------------------- the geometry, on CPU ---


@pytest.mark.cpu_only
def test_the_config_is_the_checkpoints():
    root = llm_models_root()
    path = None if root is None else root / CHECKPOINT / "config.json"
    if path is None or not path.is_file():
        pytest.skip(f"{CHECKPOINT} is not under LLM_MODELS_ROOT")
    assert json.loads(path.read_text()) == CONFIG


@pytest.mark.cpu_only
def test_the_geometry_and_layers_are_this_checkpoints(text_config, g):
    assert g._asdict() == GEOMETRY
    assert g.conv_sections == (16 * 128, 16 * 128, 32 * 128)
    assert P.pool_layers(text_config) == P.PoolLayers(ATTN_LAYERS, GDN_LAYERS, PLE_LAYER, MTP_LAYER)
    # The checkpoint asks for an fp32 SSM; the cache dtype is not read from it (see pool.py).
    assert text_config.mamba_ssm_dtype == "float32"


@pytest.mark.cpu_only
def test_pool_layers_refuse_a_ple_layer_outside_the_gdn_slots(text_config, monkeypatch):
    monkeypatch.setattr(text_config, "ple_layer_ids", [4])  # layer 3, full attention
    with pytest.raises(ValueError, match="ple_layer_ids"):
        P.pool_layers(text_config)


# ------------------------------------------------- the contract, on meta ---

SLOTS = 70
HISTORY = P.GDN_REPLAY_HISTORY
G = P.PoolGeometry(**GEOMETRY)


def _t(*shape, dtype=torch.bfloat16):
    return torch.empty(*shape, dtype=dtype, device="meta")


def _coalesced(*shape, share=3, dtype=torch.bfloat16):
    """`[slots, *row]` whose slots lie `share` rows apart, as V2 lays out a pool shared by
    several layers or roles."""
    return _t(shape[0], share, *shape[1:], dtype=dtype)[:, share - 1]


def _kv(slots=9, share=20, dtype=torch.bfloat16):
    """Paged K/V `[slots, 2, H, block, D]` in a pool coalesced over `share` pages a slot."""
    return _t(slots, share, G.heads_kv, G.tokens_per_block, G.head_dim, dtype=dtype)[:, 2:4]


def _conv(**kw):
    return _coalesced(SLOTS, G.conv_dim, G.conv_kernel - 1, **kw)


def _ssm(dtype=torch.bfloat16):
    return _coalesced(SLOTS, G.num_v_heads, G.head_v_dim, G.head_k_dim, dtype=dtype)


def _history(slots=SLOTS):
    return (
        _t(slots, 2, HISTORY, G.num_v_heads, G.head_v_dim),
        _t(slots, 2, HISTORY, G.num_k_heads, G.head_k_dim),
        _t(slots, 2, G.num_v_heads, HISTORY, dtype=torch.float32),
    )


@pytest.mark.cpu_only
def test_valid_pools_pass():
    P.check_position_plane(G, _coalesced(9, 32, 3, dtype=torch.int32))
    P.check_attention_pools(G, 3, _coalesced(9, 32, 1, 128, share=10), _kv())
    P.check_recurrent_pools(G, _conv(), _ssm())
    P.check_conv_layout(G, [2048, 2048, 4096])
    P.check_ple_pools(
        G, _coalesced(SLOTS, G.stream, G.ple_state_len), _t(SLOTS, 2, dtype=torch.int64), _conv()
    )
    P.check_state_slots(MAX_BATCH_SIZE, MAX_BATCH_SIZE + 1)
    for width in (2, 4):
        P.check_step_buffers(
            G,
            width,
            _t(MAX_BATCH_SIZE, width, G.conv_dim, G.conv_kernel - 1),
            _conv(),
            _t(MAX_BATCH_SIZE, dtype=torch.int32),
        )
        P.check_replay_state(
            HISTORY,
            width,
            _t(SLOTS + 3, dtype=torch.int32),
            _t(SLOTS + 3, dtype=torch.int32),
            _ssm(),
            SLOTS + 3,
        )
    P.check_replay_history(G, 0, HISTORY, SLOTS, *_history())


def _transposed_conv():
    return _t(SLOTS, G.conv_kernel - 1, G.conv_dim).transpose(1, 2)


def _kv_v_apart():
    """K and V of a slot one page apart from each other: not adjacent role planes."""
    return _t(9, 4, G.heads_kv, G.tokens_per_block, G.head_dim)[:, ::2]


_REJECTED = {
    # The position plane: its dtype, its page and its axes.
    "position-bf16": (P.check_position_plane, lambda: (G, _t(9, 32, 3)), "torch.int32"),
    "position-block": (
        P.check_position_plane,
        lambda: (G, _t(9, 16, 3, dtype=torch.int32)),
        "expected",
    ),
    "position-axes": (
        P.check_position_plane,
        lambda: (G, _t(9, 32, 2, dtype=torch.int32)),
        "expected",
    ),
    # One attention layer: index plane width and dtype, K/V dtype, layout and role adjacency.
    "index-width": (
        P.check_attention_pools,
        lambda: (G, 3, _t(9, 32, 1, 64), _kv()),
        "QSA index plane",
    ),
    "index-fp16": (
        P.check_attention_pools,
        lambda: (G, 3, _t(9, 32, 1, 128, dtype=torch.float16), _kv()),
        "QSA index plane",
    ),
    "kv-fp8": (
        P.check_attention_pools,
        lambda: (G, 3, _t(9, 32, 1, 128), _kv(dtype=torch.float8_e4m3fn)),
        "paged K/V",
    ),
    "kv-nhd": (
        P.check_attention_pools,
        lambda: (G, 3, _t(9, 32, 1, 128), _t(9, 2, G.tokens_per_block, G.heads_kv, G.head_dim)),
        "paged K/V",
    ),
    "kv-roles-apart": (
        P.check_attention_pools,
        lambda: (G, 3, _t(9, 32, 1, 128), _kv_v_apart()),
        "adjacent",
    ),
    # GDN state: a transposed conv window, an fp32 state, a key-major state, slot mismatch.
    "conv-transposed": (
        P.check_recurrent_pools,
        lambda: (G, _transposed_conv(), _ssm()),
        "dense",
    ),
    "ssm-fp32": (
        P.check_recurrent_pools,
        lambda: (G, _conv(), _ssm(torch.float32)),
        "mamba_ssm_cache_dtype",
    ),
    "ssm-key-major": (
        P.check_recurrent_pools,
        lambda: (G, _conv(), _t(SLOTS, G.num_v_heads, G.head_k_dim, G.head_v_dim).transpose(2, 3)),
        "dense",
    ),
    "ssm-slots": (
        P.check_recurrent_pools,
        lambda: (G, _conv(), _t(SLOTS - 1, G.num_v_heads, G.head_v_dim, G.head_k_dim)),
        "slots",
    ),
    "conv-x-b-c": (P.check_conv_layout, lambda: (G, [4096, 2048, 2048]), "q_k_v"),
    # PLE: the conv taps, an int32 history and a slot space of its own.
    "ple-taps": (
        P.check_ple_pools,
        lambda: (G, _t(SLOTS, G.stream, 3), _t(SLOTS, 2, dtype=torch.int64), _conv()),
        "PLE conv state",
    ),
    "ple-int32": (
        P.check_ple_pools,
        lambda: (G, _t(SLOTS, G.stream, 9), _t(SLOTS, 2, dtype=torch.int32), _conv()),
        "torch.int64",
    ),
    "ple-slots": (
        P.check_ple_pools,
        lambda: (G, _t(SLOTS + 1, G.stream, 9), _t(SLOTS + 1, 2, dtype=torch.int64), _conv()),
        "slot",
    ),
    "no-padding-dummy": (P.check_state_slots, lambda: (MAX_BATCH_SIZE, MAX_BATCH_SIZE), "dummy"),
    # MTP verify: missing or narrow windows, a converting window, int64 indices.
    "no-windows": (
        P.check_step_buffers,
        lambda: (G, 2, None, _conv(), _t(64, dtype=torch.int32)),
        "rolled back",
    ),
    "windows-width": (
        P.check_step_buffers,
        lambda: (G, 4, _t(64, 2, G.conv_dim, 3), _conv(), _t(64, dtype=torch.int32)),
        "writes 4",
    ),
    "windows-fp32": (
        P.check_step_buffers,
        lambda: (G, 2, _t(64, 2, G.conv_dim, 3, dtype=torch.float32), _conv(),
                 _t(64, dtype=torch.int32)),
        "per-step conv buffer",
    ),
    "indices-int64": (
        P.check_step_buffers,
        lambda: (G, 2, _t(64, 2, G.conv_dim, 3), _conv(), _t(64, dtype=torch.int64)),
        "int32",
    ),
    "history-8": (
        P.check_replay_state,
        lambda: (8, 2, _t(SLOTS, dtype=torch.int32), _t(SLOTS, dtype=torch.int32), _ssm(), SLOTS),
        "replay_history_size",
    ),
    "width-9": (
        P.check_replay_state,
        lambda: (HISTORY, 9, _t(SLOTS, dtype=torch.int32), _t(SLOTS, dtype=torch.int32), _ssm(),
                 SLOTS),
        "replay_step_width",
    ),
    "bookkeeping-short": (
        P.check_replay_state,
        lambda: (HISTORY, 2, _t(SLOTS, dtype=torch.int32), _t(SLOTS, dtype=torch.int32), _ssm(),
                 SLOTS + 1),
        "replay slot",
    ),
    "history-single-buffered": (
        P.check_replay_history,
        lambda: (G, 0, HISTORY, SLOTS, _t(SLOTS, 1, HISTORY, 32, 128), *_history()[1:]),
        "old_x",
    ),
    "history-dt-bf16": (
        P.check_replay_history,
        lambda: (G, 0, HISTORY, SLOTS, *_history()[:2], _t(SLOTS, 2, 32, HISTORY)),
        "old_dt",
    ),
}  # fmt: skip


@pytest.mark.cpu_only
@pytest.mark.parametrize("case", list(_REJECTED))
def test_each_check_rejects_what_its_kernel_would_misaddress(case):
    check, args, match = _REJECTED[case]
    with pytest.raises(AssertionError, match=match):
        check(*args())


class _MetaManager:
    """The stock manager's views on meta: one slot space per pool group, coalesced slots."""

    PAGES = 48

    def __init__(self, layers=(*ATTN_LAYERS, *GDN_LAYERS), side_planes=None):
        self.layer_offsets = {layer: local for local, layer in enumerate(sorted(layers))}
        self.conv_section_dims = list(G.conv_sections)
        self.max_batch_size = MAX_BATCH_SIZE
        self.qsa_side_planes_size = side_planes
        self.slots = MAX_BATCH_SIZE + 1
        self.ssm_dtype = torch.bfloat16
        self._position = _coalesced(self.PAGES, G.tokens_per_block, 3, dtype=torch.int32)

    def get_buffers(self, layer, kv_layout="NHD"):
        assert kv_layout == "HND"
        return _kv(slots=self.PAGES)

    def get_index_k_buffer(self, layer):
        return _coalesced(self.PAGES, G.tokens_per_block, 1, 128, share=10)

    def get_qsa_position_buffer(self):
        return self._position

    def get_conv_states(self, layer):
        return _coalesced(self.slots, G.conv_dim, G.conv_kernel - 1, share=8)

    def get_ssm_states(self, layer):
        return _coalesced(self.slots, 32, 128, 128, share=2, dtype=self.ssm_dtype)

    def ple_layer_cache(self, layer):
        if layer != PLE_LAYER:
            return None
        return (
            _coalesced(self.slots, G.stream, G.ple_state_len, share=1),
            _t(self.slots, G.ngram_context_len, dtype=torch.int64),
        )


@pytest.mark.cpu_only
def test_take_pools_binds_a_manager_of_this_layout():
    layers = P.PoolLayers(ATTN_LAYERS, GDN_LAYERS, PLE_LAYER, MTP_LAYER)
    pools = P.take_pools(_MetaManager(), G, layers)
    assert sorted(pools.kv) == list(ATTN_LAYERS) and sorted(pools.conv) == list(GDN_LAYERS)
    assert tuple(pools.kv[3].v.shape[1:]) == (G.heads_kv, G.tokens_per_block, G.head_dim)
    # A layer's pool offset is its place among every mapped layer, GDN layers included.
    assert pools.pool_idx == {i: i for i in ATTN_LAYERS}

    trunk_and_draft = _MetaManager(layers=(*ATTN_LAYERS, *GDN_LAYERS, MTP_LAYER))
    with pytest.raises(AssertionError, match="draft manager of its own"):
        P.take_pools(trunk_and_draft, G, layers)
    with pytest.raises(AssertionError, match="QSA_SIDE_PLANES"):
        P.take_pools(_MetaManager(side_planes=8 * 8192 + 384), G, layers)
    fp32 = _MetaManager()
    fp32.ssm_dtype = torch.float32
    with pytest.raises(AssertionError, match="recurrent state pool is torch.float32"):
        P.take_pools(fp32, G, layers)

    draft = P.take_draft_pools(_MetaManager(layers=(MTP_LAYER,)), G, MTP_LAYER)
    assert draft.pool_idx == 0
    with pytest.raises(AssertionError, match="holds alone"):
        P.take_draft_pools(trunk_and_draft, G, MTP_LAYER)


# ------------------------------------------- the stock manager, on GPU ---


@contextlib.contextmanager
def _manager(config_dir, *, max_draft_len=None, is_draft=False, mamba_ssm_cache_dtype="auto"):
    """The trunk manager, or with `is_draft` the separate draft manager, the engine builds for
    this checkpoint at tp1 with the gates' options."""
    # Imported here: the stock factory pulls in the executor, which the cpu_only cases skip.
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.pyexecutor._util import (
        _create_kv_cache_manager,
        get_kv_cache_manager_cls,
    )
    from tensorrt_llm._torch.pyexecutor.model_loader import (
        validate_and_set_kv_cache_quant,
        validate_and_set_mamba_ssm_cache_dtype,
    )
    from tensorrt_llm._torch.speculative.utils import update_spec_config_from_model_config
    from tensorrt_llm.llmapi.llm_args import (
        KvCacheConfig,
        MTPDecodingConfig,
        QSASparseAttentionConfig,
    )
    from tensorrt_llm.mapping import Mapping

    # The unit's speculative_config, and what the loader reads into it from the checkpoint.
    spec = None if max_draft_len is None else MTPDecodingConfig(max_draft_len=max_draft_len)
    model_config = ModelConfig.from_pretrained(
        str(config_dir),
        trust_remote_code=True,
        mapping=Mapping(),
        spec_config=spec,
        # The architecture's model default (`get_model_defaults`).
        sparse_attention_config=QSASparseAttentionConfig(),
        max_num_tokens=MAX_NUM_TOKENS,
        max_seq_len=MAX_SEQ_LEN,
    )
    if spec is not None:
        update_spec_config_from_model_config(spec, model_config.pretrained_config)
    kv_cache_config = KvCacheConfig(
        **GATE_KV_CACHE,
        mamba_ssm_cache_dtype=mamba_ssm_cache_dtype,
        max_tokens=MAX_TOKENS,
        # What the engine resolves `auto` to (`get_preferred_kv_cache_manager_version`).
        use_kv_cache_manager_v2=True,
    )
    validate_and_set_kv_cache_quant(model_config, kv_cache_config.dtype)
    validate_and_set_mamba_ssm_cache_dtype(model_config, kv_cache_config.mamba_ssm_cache_dtype)
    # The composite model builds its language model, and the managers, from the text config
    # (`Qwen3VLModelBase.post_config`).
    model_config.pretrained_config = model_config.pretrained_config.text_config
    cls = get_kv_cache_manager_cls(model_config, kv_cache_config)
    cm = _create_kv_cache_manager(
        None,
        cls,
        model_config.mapping,
        kv_cache_config,
        tokens_per_block=TOKENS_PER_BLOCK,
        max_seq_len=MAX_SEQ_LEN,
        max_batch_size=MAX_BATCH_SIZE,
        spec_config=spec,
        sparse_attention_config=model_config.sparse_attention_config,
        max_num_tokens=MAX_NUM_TOKENS,
        max_beam_width=1,
        kv_connector_manager=None,
        model_config=model_config,
        dtype=model_config.pretrained_config.torch_dtype,
        is_draft=is_draft,
        max_cuda_graph_batch_size=MAX_BATCH_SIZE,
    )
    try:
        yield cm, model_config, spec
    finally:
        cm.shutdown()


def _check_manager_numbers(cm, g: P.PoolGeometry, layers: P.PoolLayers) -> None:
    """The manager's own numbers are the geometry's and the layers'."""
    from tensorrt_llm._torch.modules.qwen4_exp.cache_manager import Qwen4ExpHybridCacheManager
    from tensorrt_llm.bindings import DataType

    assert type(cm) is Qwen4ExpHybridCacheManager
    assert cm.dtype == DataType.BF16
    assert cm.qsa_side_planes_size is None
    assert (cm.qsa_index_kv_heads, cm.qsa_index_dim) == (g.index_kv_heads, g.index_head_dim)
    attention = [i for i in layers.attention if i in cm.layer_offsets]
    assert {cm.num_kv_heads_per_layer[cm.layer_offsets[i]] for i in attention} <= {g.heads_kv}
    assert {cm.head_dim_per_layer[cm.layer_offsets[i]] for i in attention} <= {g.head_dim}


@_needs_gpu
def test_the_stock_manager_serves_the_trunk(config_dir, g, text_config):
    """Without MTP: every trunk view passes the contract, the recurrent state is the bf16 the
    loader resolves `auto` to, and one slot space holds the GDN and PLE state."""
    layers = P.pool_layers(text_config)
    with _manager(config_dir) as (cm, model_config, _):
        assert model_config.quant_config.mamba_ssm_cache_dtype == torch.bfloat16
        assert model_config.quant_config.kv_cache_quant_algo is None
        assert cm.ssm_state_dtype == torch.bfloat16
        _check_manager_numbers(cm, g, layers)
        assert sorted(cm.qsa_sparse_layer_ids) == list(layers.attention)
        assert sorted(cm.mamba_pp_layers) == list(layers.gdn)
        assert cm._ple_layer_ids == [layers.ple]
        assert list(cm.conv_state_shape) == [g.conv_dim, g.conv_kernel - 1]
        assert list(cm.ssm_state_shape) == [g.num_v_heads, g.head_v_dim, g.head_k_dim]
        assert cm._num_reserved_dummy_slots == P.CUDA_GRAPH_PADDING_DUMMY_SLOTS
        assert not cm.is_speculative()

        pools = P.take_pools(cm, g, layers)
        assert len(set(pools.pool_idx.values())) == len(layers.attention)
        # One slot space for every QSA view and K/V page, one for the recurrent and PLE state.
        slots = {view.shape[0] for view in (pools.position_cache, *pools.index_cache.values())}
        slots |= {planes.k.shape[0] for planes in pools.kv.values()}
        assert len(slots) == 1
        state_slots = {t.shape[0] for t in (*pools.conv.values(), *pools.ssm.values())}
        assert state_slots == {pools.ple_state[0].shape[0]}
        # Each view addresses memory of its own: no two layers' pages alias.
        pointers = [planes.k.data_ptr() for planes in pools.kv.values()]
        pointers += [t.data_ptr() for t in (*pools.conv.values(), *pools.ssm.values())]
        assert len(set(pointers)) == len(pointers)


@_needs_gpu
def test_an_fp32_recurrent_state_is_refused(config_dir, g, text_config):
    """`kv_cache_config.mamba_ssm_cache_dtype` is the switch that decides the state's dtype: at
    float32 the manager allocates the checkpoint's fp32, which this target does not serve."""
    with _manager(config_dir, mamba_ssm_cache_dtype="float32") as (cm, _, _):
        assert cm.ssm_state_dtype == torch.float32
        with pytest.raises(AssertionError, match="recurrent state pool is torch.float32"):
            P.take_pools(cm, g, P.pool_layers(text_config))


@_needs_gpu
@pytest.mark.parametrize("max_draft_len", [1, 3], ids=["mtp", "mtp3"])
def test_with_mtp_the_managers_hold_the_verify_and_draft_pools(
    config_dir, g, text_config, monkeypatch, max_draft_len
):
    """With one-model MTP (the unit's depth 1, the variant's 3): the trunk manager keeps the
    trunk's views and adds the cached replay's verify buffers at `max_draft_len + 1` rows a step;
    a separate draft manager holds the draft layer alone, at the trunk's shapes."""
    from tensorrt_llm._torch.speculative.interface import should_use_separate_draft_kv_cache
    from tensorrt_llm._torch.speculative.utils import get_num_spec_layers

    for name in ("TRTLLM_USE_GDN_REPLAY", "TRTLLM_USE_GDN_FLASHINFER_REPLAY"):
        monkeypatch.delenv(name, raising=False)
    layers = P.pool_layers(text_config)
    with _manager(config_dir, max_draft_len=max_draft_len) as (cm, _, spec):
        assert spec.max_draft_len == max_draft_len and get_num_spec_layers(spec) == 1
        assert should_use_separate_draft_kv_cache(spec)
        assert cm.is_speculative() and cm.ssm_state_dtype == torch.bfloat16
        _check_manager_numbers(cm, g, layers)
        pools = P.take_pools(cm, g, layers)
        verify = P.take_verify_pools(cm, g, pools, max_draft_len)
        assert sorted(verify.conv_windows) == list(layers.gdn)
        assert verify.replay.replay_step_width == spec.tokens_per_gen_step == max_draft_len + 1
        assert verify.state_indices.shape[0] >= MAX_BATCH_SIZE

    with _manager(config_dir, max_draft_len=max_draft_len, is_draft=True) as (cm, _, _):
        _check_manager_numbers(cm, g, layers)
        draft = P.take_draft_pools(cm, g, layers.draft)
        assert cm.local_num_mamba_layers == 0
        assert cm.ple_layer_cache(layers.ple) is None
        assert cm.num_kv_heads_per_layer[draft.pool_idx] == g.heads_kv
        assert draft.kv.k.shape[0] >= MAX_BATCH_SIZE
