# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for `mistral_large_4_nvfp4__sm_10x__default/modeling.py`.

Exercises the unified Mapping-driven `ModelingV2MistralLarge4Nvfp4Sm10xDefault`,
`MistralLarge4DefaultModelingV2`, `PrefillTarget`, and `DecodeTarget` on CPU across all five
4-rank topologies (`tp4`, `tep4`, `dep4`, `dep4_lm_head_tp`, `tp4_moetp2_ep2`) without GPU
allocations:
* layout derivation from `model_config.mapping` (heads, MoE slices, FlashMLA vs CuTe DSL
  decode selection, `lm_head` shape vs `weights.lm_head_shard`, runtime hooks);
* text-only admission refusal (`validate_request` and `forward` multimodal backstop) and
  speculation refusal (constructor and `forward`);
* `_layer_views`, `initialize_dummy_state`, `_select_target`, `step_args` / contract checking,
  and `load_weights` end-to-end against real `DecoderModelForCausalLM` shell + `LMHead`;
* mocked-op forward dispatch for both `PrefillTarget` and `DecodeTarget` across attention TP
  (`tp4`, `tep4`, `tp4_moetp2_ep2`) and attention DP (`dep4`, `dep4_lm_head_tp`), verifying
  collectives, MoE runner slice arguments, padding-row masking, and final `tanh_softcap`.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_10x__default import (  # noqa: E501
    MistralLarge4DefaultModelingV2,
    ModelingV2MistralLarge4Nvfp4Sm10xDefault,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_10x__default import (
    modeling as M,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_10x__default import (
    weights as W,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.cache.cache_manager import (
    MistralLarge4CacheManager,
)
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only

_WORLD = 4
_GPUS_PER_NODE = 4
_TINY_LAYERS = 8

_TINY_CFG = dict(
    num_hidden_layers=_TINY_LAYERS,
    hidden_size=256,
    num_attention_heads=8,
    qk_nope_head_dim=64,
    qk_rope_head_dim=64,
    v_head_dim=128,
    kv_lora_rank=128,
    rms_norm_eps=1e-5,
    indexer_norm_eps=1e-6,
    nope_layer_flags=[i % 4 == 3 for i in range(_TINY_LAYERS)],
    indexer_nope_layer_flags=[i % 4 == 3 for i in range(_TINY_LAYERS)],
    kv_source_layers=[0, 1, 2, 3, 4, 5, 6, 3],
    index_sharing=["full", "full", "shared", "full", "full", "shared", "shared", "full"],
    index_n_heads=4,
    index_head_dim=128,
    index_topk=16,
    first_k_dense_replace=1,
    n_routed_experts=8,
    num_experts_per_tok=4,
    moe_intermediate_size=512,
    n_shared_experts=1,
    intermediate_size=1024,
    vocab_size=512,
    softmax_tanh_gating=30.0,
    max_position_embeddings=256,
    tie_word_embeddings=False,
    torch_dtype=torch.bfloat16,
    rope_parameters=dict(
        rope_type="yarn",
        attention_factor=1.0,
        beta_fast=32.0,
        beta_slow=1.0,
        factor=2048.0,
        mscale_all_dim=1,
        original_max_position_embeddings=512,
        rope_theta=10000.0,
    ),
)

_LAYOUTS: dict[str, dict] = {
    "tp4": dict(
        world_size=_WORLD,
        gpus_per_node=_GPUS_PER_NODE,
        tp_size=_WORLD,
        moe_tp_size=4,
        moe_ep_size=1,
        enable_attention_dp=False,
        enable_lm_head_tp_in_adp=False,
    ),
    "tep4": dict(
        world_size=_WORLD,
        gpus_per_node=_GPUS_PER_NODE,
        tp_size=_WORLD,
        moe_tp_size=1,
        moe_ep_size=4,
        enable_attention_dp=False,
        enable_lm_head_tp_in_adp=False,
    ),
    "dep4": dict(
        world_size=_WORLD,
        gpus_per_node=_GPUS_PER_NODE,
        tp_size=_WORLD,
        moe_tp_size=1,
        moe_ep_size=4,
        enable_attention_dp=True,
        enable_lm_head_tp_in_adp=False,
    ),
    "dep4_lm_head_tp": dict(
        world_size=_WORLD,
        gpus_per_node=_GPUS_PER_NODE,
        tp_size=_WORLD,
        moe_tp_size=1,
        moe_ep_size=4,
        enable_attention_dp=True,
        enable_lm_head_tp_in_adp=True,
    ),
    "tp4_moetp2_ep2": dict(
        world_size=_WORLD,
        gpus_per_node=_GPUS_PER_NODE,
        tp_size=_WORLD,
        moe_tp_size=2,
        moe_ep_size=2,
        enable_attention_dp=False,
        enable_lm_head_tp_in_adp=False,
    ),
}

_ALL_LAYOUTS = tuple(_LAYOUTS.keys())


@pytest.fixture(autouse=True)
def _no_device_memory():
    """Verify no test here allocates CUDA device memory."""
    yield
    if torch.cuda.is_initialized():
        assert torch.cuda.memory_reserved() == 0, "CPU modeling test allocated on GPU"


def _make_model_config(
    layout: str,
    rank: int = 0,
    *,
    spec_config=None,
    vision_config=None,
    max_num_tokens: int = 256,
    max_seq_len: int = 256,
) -> ModelConfig:
    cfg = dict(_TINY_CFG)
    if vision_config is not None:
        cfg["vision_config"] = vision_config
    mapping = Mapping(rank=rank, **_LAYOUTS[layout])
    return ModelConfig(
        pretrained_config=SimpleNamespace(**cfg),
        mapping=mapping,
        spec_config=spec_config,
        max_num_tokens=max_num_tokens,
        max_seq_len=max_seq_len,
    )


def _tiny_checkpoint(seed: int = 0) -> dict[str, torch.Tensor]:
    """Minimal Mistral-named checkpoint matching `_TINY_CFG`, plus vision & DSpark keys."""
    c = SimpleNamespace(**_TINY_CFG)
    g = torch.Generator().manual_seed(seed)
    bf16 = lambda *s: torch.randn(*s, generator=g).to(torch.bfloat16)  # noqa: E731
    scalar = lambda: torch.rand((), generator=g) * 1e-3 + 1e-5  # noqa: E731

    def fp8(name: str, n: int, k: int) -> dict[str, torch.Tensor]:
        codes = (torch.rand(n, k, generator=g) * 400 - 200).to(torch.float8_e4m3fn)
        exps = torch.randint(-12, -8, (n // 128, 1, k // 128, 1), generator=g).float()
        return {f"{name}.weight": codes, f"{name}.weight_scale": torch.exp2(exps)}

    def nvfp4(name: str, n: int, k: int, ws2: torch.Tensor, isc: torch.Tensor) -> dict:
        codes = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=g)
        sf = (torch.rand(n, k // 16, generator=g) * 200 + 1).to(torch.float8_e4m3fn)
        return {
            f"{name}.weight": codes,
            f"{name}.weight_scale": sf,
            f"{name}.weight_scale_2": ws2.clone(),
            f"{name}.input_scale": isc.clone(),
        }

    h, qk = c.hidden_size, c.qk_nope_head_dim + c.qk_rope_head_dim
    ck = {
        "tok_embeddings.weight": bf16(c.vocab_size, h),
        "norm.weight": bf16(h),
        "output.weight": bf16(c.vocab_size, h),
        "lerope.alpha": bf16(c.qk_rope_head_dim // 2),
        # Deliberately ignored vision and DSpark draft tensors.
        "vision_encoder.patch_conv.weight": bf16(8, 3, 2, 2),
        "patch_merger.merging_layer.weight": bf16(8, 32),
        "pre_mm_projector_norm.weight": bf16(8),
        "vision_language_adapter.w_in.weight": bf16(h, 8),
        "mtp_dspark.backbone.final_norm.weight": bf16(h),
    }
    for i in range(c.num_hidden_layers):
        p = f"layers.{i}"
        nope = c.nope_layer_flags[i]
        ck[f"{p}.attention_norm.weight"] = bf16(h)
        ck[f"{p}.ffn_norm.weight"] = bf16(h)
        ck.update(fp8(f"{p}.attention.wq", c.num_attention_heads * qk, h))
        ck.update(fp8(f"{p}.attention.wo", h, c.num_attention_heads * c.v_head_dim))
        ck[f"{p}.attention.ssmax_scaling.s"] = bf16(c.num_attention_heads)
        ck[f"{p}.attention.ssmax_scaling.b"] = bf16(c.num_attention_heads)
        per_head = (qk if nope else c.qk_nope_head_dim) + c.v_head_dim
        ck[f"{p}.attention.wkv_b.weight"] = bf16(c.num_attention_heads * per_head, c.kv_lora_rank)
        if c.kv_source_layers[i] == i:
            lat = c.kv_lora_rank + (0 if nope else c.qk_rope_head_dim)
            ck[f"{p}.attention.wkv_a_with_mqa.weight"] = bf16(lat, h)
            ck[f"{p}.attention.kv_a_norm.weight"] = bf16(c.kv_lora_rank)
        if c.index_sharing[i] == "full":
            x = f"{p}.attention.indexer"
            ck.update(fp8(f"{x}.wq_b", c.index_n_heads * c.index_head_dim, h))
            ck[f"{x}.wk.weight"] = bf16(c.index_head_dim, h)
            ck[f"{x}.weights_proj.weight"] = bf16(c.index_n_heads, h)
            for norm, n in (("q_input_norm", h), ("k_norm", c.index_head_dim)):
                ck[f"{x}.{norm}.weight"] = bf16(n)
                ck[f"{x}.{norm}.bias"] = bf16(n)
            ck[f"{x}.ssmax_scaling.s"] = bf16(c.index_n_heads)
            ck[f"{x}.ssmax_scaling.b"] = bf16(c.index_n_heads)
        if i < c.first_k_dense_replace:
            ck.update(fp8(f"{p}.feed_forward.w1", c.intermediate_size, h))
            ck.update(fp8(f"{p}.feed_forward.w3", c.intermediate_size, h))
            ck.update(fp8(f"{p}.feed_forward.w2", h, c.intermediate_size))
            continue
        ck[f"{p}.gate.weight"] = bf16(c.n_routed_experts, h)
        inter = c.moe_intermediate_size
        ck.update(fp8(f"{p}.shared_experts.w1", inter, h))
        ck.update(fp8(f"{p}.shared_experts.w3", inter, h))
        ck.update(fp8(f"{p}.shared_experts.w2", h, inter))
        isc1, isc2 = scalar(), scalar()
        for e in range(c.n_routed_experts):
            m = f"{p}.experts.{e}"
            ws2_13 = scalar()
            ck.update(nvfp4(f"{m}.w1", inter, h, ws2_13, isc1))
            ck.update(nvfp4(f"{m}.w3", inter, h, ws2_13, isc1))
            ck.update(nvfp4(f"{m}.w2", h, inter, scalar(), isc2))
    return ck


# ------------------------------------------------------------------ construction & layout


_TINY_VISION = SimpleNamespace(
    num_hidden_layers=30,
    hidden_size=2048,
    num_attention_heads=16,
    intermediate_size=6144,
    num_channels=3,
    image_size=1540,
    patch_size=14,
    rope_theta=10000.0,
    spatial_merge_size=2,
    image_token_id=10,
)


@pytest.mark.parametrize("layout", _ALL_LAYOUTS)
@pytest.mark.parametrize("rank", [0, 1, 2, 3])
def test_shell_and_core_layout_derivation_and_weight_load(layout: str, rank: int):
    """Verify every Mapping-derived dimension, runtime hook, dummy scale init, layer view, and
    real `DecoderModelForCausalLM` + `LMHead` weight load across all 5 layouts and all 4 ranks."""
    mc = _make_model_config(layout, rank=rank, vision_config=_TINY_VISION)
    shell = ModelingV2MistralLarge4Nvfp4Sm10xDefault(mc)
    core = shell.model
    assert isinstance(core, MistralLarge4DefaultModelingV2)
    assert shell.runtime_hooks.kv_cache_manager_cls is MistralLarge4CacheManager
    assert shell.softcap == 30.0
    assert shell.spec_worker is None
    assert shell.draft_model is None
    assert shell.multimodal_token_ids is None
    assert shell.set_guided_decoder(None) is False

    is_dp = layout in ("dep4", "dep4_lm_head_tp")
    assert core.enable_attention_dp is is_dp
    assert core.use_flash_mla_gen is is_dp
    assert core.heads == (8 if is_dp else 2)

    expected_moe = {
        "tp4": (128, 8, 0),
        "tep4": (512, 2, rank * 2),
        "dep4": (512, 2, rank * 2),
        "dep4_lm_head_tp": (512, 2, rank * 2),
        "tp4_moetp2_ep2": (256, 4, (rank % 2) * 4),
    }[layout]
    assert (core.moe_inter, core.local_experts, core.expert_offset) == expected_moe

    # LMHead weight shape matches DecoderModelForCausalLM + LMHead semantics:
    # under attention DP, LMHead overrides tensor_parallel_mode=None and keeps the full vocab
    # matrix even when enable_lm_head_tp_in_adp=True.
    expected_lm_rows = _TINY_CFG["vocab_size"] if is_dp else _TINY_CFG["vocab_size"] // _WORLD
    assert tuple(shell.lm_head.weight.shape) == (expected_lm_rows, _TINY_CFG["hidden_size"])

    # initialize_dummy_state fills int32 packed scales with UE8M0 1.0 (0x7F7F7F7F).
    core.initialize_dummy_state(-1.0, 1.0, 0)
    int32_params = [p for p in core.w.values() if p.dtype == torch.int32]
    assert int32_params
    assert all(bool((p.data == 0x7F7F7F7F).all()) for p in int32_params)

    # Layer views match per-rank heads and MoE shapes.
    views = M._layer_views(core)
    assert len(views) == _TINY_LAYERS
    assert views[0].moe is None and views[1].moe is not None
    assert views[7].owner is False and views[7].kv_source == 3
    assert views[0].k_b.shape == (core.heads, 64, 128)
    assert views[3].k_b.shape == (core.heads, 128, 128)
    assert views[0].v_b_t.shape == (core.heads, 128, 128)

    # Verify load_weights succeeds on every layout, including dep4_lm_head_tp.
    ck = _tiny_checkpoint(seed=7)
    shell.load_weights(dict(ck))
    if is_dp:
        assert torch.equal(shell.lm_head.weight.data, ck["output.weight"])
    else:
        lo = rank * expected_lm_rows
        assert torch.equal(
            shell.lm_head.weight.data, ck["output.weight"][lo : lo + expected_lm_rows]
        )


def test_dep4_lm_head_tp_lm_head_weight_shape_vs_weights_shard():
    """Verify the contract between real `LMHead` under `dep4` + `enable_lm_head_tp_in_adp`
    and `weights.py`: `LMHead` keeps full `[vocab, hidden]` weight (`tensor_parallel_mode=None`)
    under attention DP, so `lm_head_shard` returns None and `load_weights` loads the whole matrix."""
    mc = _make_model_config("dep4_lm_head_tp", rank=0)
    shell = ModelingV2MistralLarge4Nvfp4Sm10xDefault(mc)
    assert shell.lm_head.enable_lm_head_tp_in_adp is True
    assert shell.lm_head.tp_mode is None
    assert tuple(shell.lm_head.weight.shape) == (_TINY_CFG["vocab_size"], _TINY_CFG["hidden_size"])
    d = W.MODEL_WEIGHTS.dims(shell.model)
    assert W.MODEL_WEIGHTS.lm_head_shard(d) is None
    ck = _tiny_checkpoint(seed=9)
    shell.load_weights(dict(ck))
    assert torch.equal(shell.lm_head.weight.data, ck["output.weight"])


# ------------------------------------------------------------------ admission & guards


def test_validate_request_refuses_media_and_admits_text():
    shell = ModelingV2MistralLarge4Nvfp4Sm10xDefault(_make_model_config("tep4"))
    # Text-only requests (None, empty dict, or empty nested dict) pass admission.
    for data in (None, {}, {"image": None}, {"image": {}}, {"mrope_config": {"a": 1}}):
        shell.validate_request(SimpleNamespace(py_multimodal_data=data))
    # Image / video / multimodal embeddings fail admission with ValueError.
    for media in (
        {"image": {"pixel_values": torch.zeros(1)}},
        {"image": {"image_sizes": [[56, 84]]}},
        {"video": {"pixel_values_videos": torch.zeros(1)}},
        {"multimodal_embedding": torch.zeros(1, 8)},
    ):
        with pytest.raises(ValueError, match="serves text only"):
            shell.validate_request(SimpleNamespace(py_multimodal_data=media))


def test_forward_refuses_multimodal_params_and_speculation():
    shell = ModelingV2MistralLarge4Nvfp4Sm10xDefault(_make_model_config("tep4"))
    with pytest.raises(ValueError, match="speculative decoding"):
        shell.forward(None, spec_metadata=object())
    with pytest.raises(ValueError, match="serves text only"):
        shell.forward(
            None,
            multimodal_params=[
                SimpleNamespace(multimodal_data={"image": {"pixel_values": torch.zeros(1)}})
            ],
        )
    with pytest.raises(ValueError, match="speculative decoding"):
        ModelingV2MistralLarge4Nvfp4Sm10xDefault(
            _make_model_config("tep4", spec_config=SimpleNamespace(max_draft_len=3))
        )


def test_derive_first_step_rejects_wrong_cache_manager():
    core = MistralLarge4DefaultModelingV2(_make_model_config("tep4"))
    core._rope = SimpleNamespace(rows=256)
    bad_mgr = SimpleNamespace(latent_layout="fp8", kv_source_layers=core.kv_source)
    md = SimpleNamespace(kv_cache_manager=bad_mgr, max_seq_len=256)
    with pytest.raises(RuntimeError, match="fp8_ds_mla"):
        core._derive_first_step(md)

    bad_src_mgr = SimpleNamespace(
        latent_layout="fp8_ds_mla", kv_source_layers=list(range(_TINY_LAYERS))
    )
    with pytest.raises(RuntimeError, match="kv_source_layers"):
        core._derive_first_step(SimpleNamespace(kv_cache_manager=bad_src_mgr, max_seq_len=256))


def test_select_target_picks_decode_only_when_no_contexts():
    core = MistralLarge4DefaultModelingV2(_make_model_config("tep4"))
    core._prefill = M.PrefillTarget(core)
    core._decode = M.DecodeTarget(core)
    assert core._select_target(SimpleNamespace(num_contexts=0)) is core._decode
    assert core._select_target(SimpleNamespace(num_contexts=1)) is core._prefill
    assert core._select_target(SimpleNamespace(num_contexts=4)) is core._prefill


# ------------------------------------------------------------------ mocked forward paths


def _fake_metadata(
    *,
    num_contexts: int,
    num_ctx_tokens: int,
    num_tokens: int,
    num_seqs: int,
    all_rank_num_tokens: list[int] | None = None,
    max_seq_len: int = 256,
    max_num_tokens: int = 256,
):
    owners = [i for i, s in enumerate(_TINY_CFG["kv_source_layers"]) if s == i]
    owner_row = {i: owners.index(s) for i, s in enumerate(_TINY_CFG["kv_source_layers"])}
    latent_pool = torch.zeros(4, len(owners), 32, 656, dtype=torch.uint8)
    ix_pool = torch.zeros(4, 32, 132, dtype=torch.uint8)
    mgr = SimpleNamespace(
        latent_layout="fp8_ds_mla",
        kv_source_layers=_TINY_CFG["kv_source_layers"],
        kv_owner_layers=owners,
        latent_pool_row=lambda i: owner_row[i],
        get_latent_pool=lambda: latent_pool,
        get_indexer_k_cache_buffers=lambda i: ix_pool,
    )
    seq_lens = (
        torch.tensor([num_ctx_tokens] + [1] * (num_seqs - 1), dtype=torch.int32)
        if num_contexts
        else torch.ones(num_seqs, dtype=torch.int32)
    )
    cu = torch.tensor([0, num_ctx_tokens], dtype=torch.int32) if num_contexts else None
    return SimpleNamespace(
        kv_cache_manager=mgr,
        runtime_features=SimpleNamespace(chunked_prefill=False, cache_reuse=False),
        max_num_tokens=max_num_tokens,
        max_num_requests=16,
        max_seq_len=max_seq_len,
        tokens_per_block=32,
        num_seqs=num_seqs,
        num_tokens=num_tokens,
        num_contexts=num_contexts,
        num_ctx_tokens=num_ctx_tokens,
        seq_lens=seq_lens,
        seq_lens_cuda=seq_lens,
        kv_lens_cuda_runtime=seq_lens,
        kv_lens_runtime=seq_lens,
        prompt_lens_cpu_runtime=seq_lens,
        kv_cache_block_offsets=torch.zeros(num_seqs, 2, dtype=torch.int32),
        host_kv_cache_pool_pointers=torch.zeros(1, dtype=torch.int64),
        host_kv_cache_pool_mapping=torch.zeros(1, dtype=torch.int32),
        block_table=torch.zeros(num_seqs, 8, dtype=torch.int32),
        req_idx_per_token=torch.zeros(num_tokens, dtype=torch.int32),
        slot_mapping_fp8=torch.zeros(num_tokens, dtype=torch.int64),
        slot_mapping_scale=torch.zeros(num_tokens, dtype=torch.int64),
        skip_indexer_for_ctx_reqs=True,
        skip_indexer_for_gen_reqs=True,
        enable_indexer_skip=True,
        topk_indices_buffer=torch.zeros(num_tokens, _TINY_CFG["index_topk"], dtype=torch.int32),
        indexer_k_cache_block_offsets=torch.zeros(num_seqs, 2, dtype=torch.int32),
        scheduler_metadata_buffer=torch.zeros(4, dtype=torch.int32),
        radix_aux_indices=torch.zeros(1, dtype=torch.int32),
        radix_aux_logits=torch.zeros(1, dtype=torch.float32),
        cu_seqlen_ks=torch.zeros(num_tokens, dtype=torch.int32),
        cu_seqlen_ke=torch.ones(num_tokens, dtype=torch.int32),
        indexer_prefill_chunks=None,
        indexer_prefill_q_split=None,
        num_ctx_kv_tokens=num_ctx_tokens,
        slot_mapping_fp8_fullkv=torch.zeros(max(1, num_ctx_tokens), dtype=torch.int64),
        slot_mapping_scale_fullkv=torch.zeros(max(1, num_ctx_tokens), dtype=torch.int64),
        enable_context_mla_with_cached_kv=False,
        mla_prepare_ctx_cu_seqlens=lambda: cu,
        all_rank_num_tokens=all_rank_num_tokens or [num_tokens] * _WORLD,
    )


class _DummyStream:
    def wait_stream(self, other):
        return None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.mark.parametrize("layout", _ALL_LAYOUTS)
@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_mocked_forward_exercises_layout_collectives_and_moe_slices(
    monkeypatch: pytest.MonkeyPatch, layout: str, phase: str
):
    """Drive `PrefillTarget.forward` and `DecodeTarget.forward` through all 8 tiny layers on CPU
    with op call spies, checking:
    * TP layouts (`tp4`, `tep4`, `tp4_moetp2_ep2`) invoke Lamport `cute_dsl_allreduce_add_rmsnorm`
      twice per layer, CuTe DSL decode on decode steps, and never call DP allgather/reducescatter;
    * DP layouts (`dep4`, `dep4_lm_head_tp`) invoke local `flashinfer_rmsnorm`, FlashMLA decode on
      decode steps, and `dep4_allgather` + `dep4_reducescatter` on every MoE layer (layers 1..7),
      with padding rows masked to -1 when rank counts differ;
    * `fp4_block_scale_moe_runner` receives the exact Mapping-derived `(moe_inter, expert_offset,
      local_experts)` for every layout including MoE TP2 x EP2 (`256, 4, 4` on rank 1).
    """
    rank = 1
    mc = _make_model_config(layout, rank=rank)
    shell = ModelingV2MistralLarge4Nvfp4Sm10xDefault(mc)
    core = shell.model
    is_dp = core.enable_attention_dp

    # Populate weights with deterministic finite values without loading a checkpoint.
    for p in core.w.values():
        if p.dtype in (torch.bfloat16, torch.float32):
            p.data.fill_(0.01)
        elif p.dtype == torch.float8_e4m3fn:
            p.data.fill_(1.0)
        elif p.dtype == torch.int32:
            p.data.fill_(0x7F7F7F7F)
        else:
            p.data.zero_()
    shell.lm_head.weight.data.fill_(0.01)

    # Wire CPU stand-ins for CUDA-only runtime helpers.
    core._rope = SimpleNamespace(
        rows=256,
        indexer=torch.zeros(256, 64, dtype=torch.float32),
        identity=torch.zeros(256, 64, dtype=torch.float32),
    )
    core._ix_k = {False: "ix_k_strided", True: "ix_k_contig"}
    core._ix_topk = "ix_topk"
    core._mla_decode = None if is_dp else "mla_decode_16h"
    core._lamport = None if is_dp else "lamport_ws"
    core._side_stream = _DummyStream() if is_dp else None
    core._pool_row = [0 if i == 0 else i for i in range(_TINY_LAYERS)]
    core._stride_factor = 7 * 32
    core._max_ctx_len = 256
    core.prefill_logits_budget = 1 << 20
    core.ctx_workspace_rows = 64
    core.expert_call_tokens = 131072
    core.expert_tune_tokens = 256
    core._prefill = M.PrefillTarget(core)
    core._decode = M.DecodeTarget(core)

    calls: dict[str, list] = {
        "lamport": [],
        "dep4_allgather": [],
        "dep4_reducescatter": [],
        "moe": [],
        "cute_decode": [],
        "flash_decode": [],
        "flash_prefill": [],
        "softcap": [],
    }

    monkeypatch.setattr(
        M,
        "flashinfer_rmsnorm",
        lambda x, w, eps, out=None: (out.copy_(x) if out is not None else x.clone()),
    )
    monkeypatch.setattr(
        M,
        "fp8_quantize_1x128_packed_ue8m0",
        lambda x: (x.to(torch.float8_e4m3fn), torch.ones(1, x.shape[0], dtype=torch.int32)),
    )
    monkeypatch.setattr(
        M,
        "fp8_prequantized_swap_ab_gemm",
        lambda codes, scale, w, w_s, dtype, flag: torch.zeros(
            codes.shape[0], w.shape[0], dtype=dtype
        ),
    )
    monkeypatch.setattr(
        M,
        "cublas_mm",
        lambda x, wt, bias=None, out_dtype=None: torch.zeros(
            x.shape[0], wt.shape[1], dtype=out_dtype or x.dtype
        ),
    )
    monkeypatch.setattr(
        M,
        "bmm_out",
        lambda a, b, out: out.zero_(),
    )
    monkeypatch.setattr(
        M,
        "ssmax_scaling_fused_q",
        lambda q3, pos, s, b, out_q, out_tail, rope: out_tail.zero_(),
    )
    monkeypatch.setattr(
        M,
        "cute_dsl_indexer_k_cache_update",
        lambda k, knw, knb, pos, tbl, k_pool, *a, **kw: k_pool,
    )
    monkeypatch.setattr(M, "ds_mla_rope_append", lambda *a, **kw: None)
    monkeypatch.setattr(M, "ds_mla_dequant_gather", lambda pool, row, req, pos, bt, ws: ws)
    monkeypatch.setattr(
        M,
        "convert_req_index_to_global",
        lambda req_idx, bt, topk_buf, *a: torch.zeros_like(topk_buf),
    )
    monkeypatch.setattr(M, "get_mla_metadata", lambda: (torch.zeros(1, dtype=torch.int32), None))
    monkeypatch.setattr(
        M,
        "flashinfer_silu_and_mul",
        lambda x: torch.zeros(x.shape[0], x.shape[1] // 2, dtype=x.dtype),
    )
    monkeypatch.setattr(
        M,
        "renorm_moe_routing_op",
        lambda logits, topk, dtype: (
            torch.zeros(logits.shape[0], topk, dtype=torch.int32),
            torch.full((logits.shape[0], topk), 0.25, dtype=dtype),
        ),
    )
    monkeypatch.setattr(
        M,
        "fp4_quantize",
        lambda x, gscale, vec, ue8m0, linear: (
            torch.zeros(x.shape[0], x.shape[1] // 2, dtype=torch.uint8),
            torch.zeros(x.shape[0], x.shape[1] // 16, dtype=torch.uint8),
        ),
    )

    def _spy_flash_prefill(q, ws, idx, scale, out):
        calls["flash_prefill"].append((tuple(q.shape), tuple(out.shape)))
        return out.zero_()

    def _spy_flash_decode(q, kv, slots, sched, scale, out):
        calls["flash_decode"].append((tuple(q.shape), None if out is None else tuple(out.shape)))
        return (
            torch.zeros(q.shape[0], q.shape[1], core.kv_lora, dtype=q.dtype)
            if out is None
            else out.zero_()
        )

    def _spy_cute_decode(q, kv, slots, scale, out, compiled=None):
        calls["cute_decode"].append((tuple(q.shape), tuple(out.shape), compiled))
        return out.zero_()

    def _spy_lamport(partial, residual, norm, out, ws):
        calls["lamport"].append((tuple(partial.shape), ws))
        return out.zero_()

    def _spy_ag(x, sizes, group, pg):
        calls["dep4_allgather"].append((tuple(x.shape), sizes, list(group)))
        return x.repeat(len(group), 1)

    def _spy_rs(x, sizes, group, pg):
        calls["dep4_reducescatter"].append((tuple(x.shape), sizes, list(group)))
        return x[: x.shape[0] // len(group)].clone()

    def _spy_moe(
        _r0,
        _r1,
        xq,
        xs,
        fc1_w,
        fc1_s,
        _b0,
        _b1,
        _b2,
        _b3,
        fc2_w,
        fc2_s,
        _b4,
        o1,
        o1g,
        o2,
        num_experts,
        topk,
        _g0,
        _g1,
        moe_inter,
        expert_offset,
        local_experts,
        _p0,
        routing_method,
        do_finalize,
        act_type,
        *,
        topk_weights,
        topk_ids,
        tune_max_num_tokens,
    ):
        calls["moe"].append(
            dict(
                rows=xq.shape[0],
                moe_inter=moe_inter,
                expert_offset=expert_offset,
                local_experts=local_experts,
                has_masked_pad=bool((topk_ids == -1).any()),
                tune_max_num_tokens=tune_max_num_tokens,
            )
        )
        return [torch.zeros(xq.shape[0], core.hidden, dtype=torch.bfloat16)]

    def _spy_softcap(logits, cap):
        calls["softcap"].append((tuple(logits.shape), cap))
        return torch.tanh(logits / cap) * cap

    monkeypatch.setattr(M, "flash_mla_sparse_prefill", _spy_flash_prefill)
    monkeypatch.setattr(M, "flash_mla_sparse_decode", _spy_flash_decode)
    monkeypatch.setattr(M, "cute_dsl_ds_mla_sparse_decode", _spy_cute_decode)
    monkeypatch.setattr(M, "cute_dsl_allreduce_add_rmsnorm", _spy_lamport)
    monkeypatch.setattr(M, "dep4_allgather", _spy_ag)
    monkeypatch.setattr(M, "dep4_reducescatter", _spy_rs)
    monkeypatch.setattr(M, "fp4_block_scale_moe_runner", _spy_moe)
    monkeypatch.setattr(M, "tanh_softcap", _spy_softcap)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **kw: _DummyStream())
    monkeypatch.setattr(torch.cuda, "stream", lambda s: s)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    if phase == "prefill":
        # Unequal DP rank counts (rank 1 holds 3 rows, rank 0 holds 5) to exercise pad masking.
        rows = 3
        all_rank_counts = [5, 3, 2, 4]
        md = _fake_metadata(
            num_contexts=1,
            num_ctx_tokens=rows,
            num_tokens=rows,
            num_seqs=1,
            all_rank_num_tokens=all_rank_counts,
        )
    else:
        rows = 2
        all_rank_counts = [2, 2, 2, 2]
        md = _fake_metadata(
            num_contexts=0,
            num_ctx_tokens=0,
            num_tokens=rows,
            num_seqs=rows,
            all_rank_num_tokens=all_rank_counts,
        )

    core._derived_for = md.kv_cache_manager
    input_ids = torch.arange(rows, dtype=torch.int32)
    position_ids = torch.arange(rows, dtype=torch.int32)

    # Run core directly and also verify shell forward applies softcap.
    hidden = core.forward(md, input_ids=input_ids, position_ids=position_ids)
    assert tuple(hidden.shape) == (rows, core.hidden)
    assert hidden.dtype == torch.bfloat16

    num_moe_layers = _TINY_LAYERS - 1
    assert len(calls["moe"]) == num_moe_layers
    expected_moe_slice = {
        "tp4": (128, 0, 8),
        "tep4": (512, 2, 2),
        "dep4": (512, 2, 2),
        "dep4_lm_head_tp": (512, 2, 2),
        "tp4_moetp2_ep2": (256, 4, 4),
    }[layout]
    for entry in calls["moe"]:
        assert (entry["moe_inter"], entry["expert_offset"], entry["local_experts"]) == (
            expected_moe_slice
        )
        if is_dp:
            assert entry["rows"] == max(all_rank_counts) * _WORLD
            assert entry["has_masked_pad"] is (phase == "prefill")
        else:
            assert entry["rows"] == rows
            assert entry["has_masked_pad"] is False

    if is_dp:
        assert len(calls["lamport"]) == 0
        assert len(calls["dep4_allgather"]) == num_moe_layers
        assert len(calls["dep4_reducescatter"]) == num_moe_layers
        if phase == "decode":
            assert len(calls["flash_decode"]) == _TINY_LAYERS
            assert len(calls["cute_decode"]) == 0
        else:
            assert len(calls["flash_prefill"]) == _TINY_LAYERS
    else:
        assert len(calls["lamport"]) == 2 * _TINY_LAYERS
        assert len(calls["dep4_allgather"]) == 0
        assert len(calls["dep4_reducescatter"]) == 0
        if phase == "decode":
            assert len(calls["cute_decode"]) == _TINY_LAYERS
            assert len(calls["flash_decode"]) == 0
        else:
            assert len(calls["flash_prefill"]) == _TINY_LAYERS

    # Shell forward calls logits_processor + tanh_softcap(logits, 30.0).
    monkeypatch.setattr(
        shell.logits_processor,
        "forward",
        lambda h, lm_head, attn_md, return_ctx: torch.ones(
            md.num_seqs, _TINY_CFG["vocab_size"], dtype=torch.float32
        ),
    )
    logits = shell.forward(md, input_ids=input_ids, position_ids=position_ids)
    assert tuple(logits.shape) == (md.num_seqs, _TINY_CFG["vocab_size"])
    assert calls["softcap"] == [((md.num_seqs, _TINY_CFG["vocab_size"]), 30.0)]
