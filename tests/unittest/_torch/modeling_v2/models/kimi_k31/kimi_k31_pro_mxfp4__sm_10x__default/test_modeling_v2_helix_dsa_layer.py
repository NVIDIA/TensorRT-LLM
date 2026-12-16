# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The general target's Kimi K3.1 DSA MLA layer under Helix CP, checked against the same layer on one GPU.

Every rank first runs the layer (``K31MLARuntime``) without CP as the reference: one prefill of prompts longer than
the indexer's Top-K (so the indexer runs and selects), then a few decode steps. The Helix layer then serves the same
requests:

* ``prefill-chunks``: the Helix layer runs the whole prefill in one step, with chunked prefill on and a small indexer
  budget, so the indexer runs one chunk per request and a chunk starts at a key that is not a multiple of four. Each
  rank must store only its own pages of the latent KV and of the indexer keys.
* ``mixed``: as in aggregated serving, the last prompt's prefill shares a step with the first decode tokens of the
  others.

Each compares the layer outputs and the pages each rank stores. The layer is one MLA layer at reduced widths (32
heads, hidden 256) with K3.1's latent, head and indexer shapes and seeded weights.

``writes-host`` and ``writes-device`` check the owner-only cache writes on their own: the layer's attention backend
appends a context batch's latent KV and its indexer writes the keys, with the slot mappings the host builds in
``prepare`` or the device rebuilds in ``on_update_kv_lens``. Each rank must store exactly the tokens it owns, at their
rank-local slots, and leave the rest of the request's pages untouched.
"""

import copy
import sys
import traceback
import weakref
import zlib
from dataclasses import dataclass

import pytest
import torch
from torch import nn

import tensorrt_llm
from tensorrt_llm._torch.attention.backends.interface import AttentionRuntimeFeatures, KVCacheParams
from tensorrt_llm._torch.attention.backends.sparse.dsa import indexer as dsa_indexer
from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2
from tensorrt_llm._torch.configs.kimi_linear import KimiLinearConfig
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.pyexecutor.engine.metadata import build_attention_metadata
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.utils import AuxStreamType, model_extra_attrs
from tensorrt_llm._utils import mpi_allgather, str_dtype_to_binding, torch_dtype_to_str
from tensorrt_llm.functional import AllReduceStrategy
from tensorrt_llm.llmapi.llm_args import DeepSeekSparseAttentionConfig, KvCacheConfig
from tensorrt_llm.mapping import CpType, Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

__extra_import_path__ = [".."]
from _k31_utils import on_sm, pickle_by_value, run_per_rank  # noqa: E402

pickle_by_value(__name__)

_HIDDEN = 256
_HEADS = 32
_PAGE = 64
_TOPK = 2048
_INDEX_HEADS = 32
_INDEX_DIM = 128
_SENTINEL = 0xA5


@dataclass(frozen=True)
class _Scenario:
    cp_size: int = 1
    # "reference" (one GPU only), "prefill-chunks", "mixed", "writes-host" or "writes-device"; see the module docstring.
    mode: str = "reference"
    fp8_kv: bool = False
    # Global prompt lengths. One is shorter than the Top-K; the batch's longest prompt is above it, so the indexer
    # is not skipped for the batch.
    lengths: tuple = (300, 2113, 3071)
    decode_steps: int = 3


def _sparse_config(index_topk: int = _TOPK) -> DeepSeekSparseAttentionConfig:
    return DeepSeekSparseAttentionConfig(
        index_n_heads=_INDEX_HEADS, index_head_dim=_INDEX_DIM, index_topk=index_topk
    )


def _config(index_topk: int = _TOPK) -> KimiLinearConfig:
    config = KimiLinearConfig(
        vocab_size=128,
        hidden_size=_HIDDEN,
        intermediate_size=_HIDDEN,
        num_hidden_layers=1,
        attn_res_block_size=1,
        torch_dtype=torch.bfloat16,
        linear_attn_config={"kda_layers": [], "full_attn_layers": [1], "num_heads": _HEADS},
        num_attention_heads=_HEADS,
        num_key_value_heads=_HEADS,
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        rms_norm_eps=1e-6,
        mla_use_nope=True,
        mla_use_output_gate=True,
        max_position_embeddings=8192,
        dsa_config={
            "dsa_layers": [1],
            "index_topk": index_topk,
            "index_head_dim": _INDEX_DIM,
            "index_num_heads": _INDEX_HEADS,
            "index_rope_dim": 0,
            "index_k_norm_type": "layernorm",
            "index_topk_freq": 1,
            "index_skip_topk_offset": 1,
        },
    )
    config._attn_implementation = "eager"
    return config


class _Layer(nn.Module):
    """One decoder layer of the text model, as the target's weight loader sees it: an MLA layer."""

    is_kda = False
    is_moe = False

    def __init__(self, runtime: nn.Module):
        super().__init__()
        self.self_attn = runtime


class _OneLayerModel(nn.Module):
    """The text model holding one MLA layer, as the target's weight loader walks it (``llm.model.layers``)."""

    def __init__(self, runtime: nn.Module, model_config: ModelConfig, repurposed):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_Layer(runtime)])
        self.model_config = model_config
        self._repurposed_tp_mapping = repurposed


def _seeded(key: str, shape, dtype: torch.dtype) -> torch.Tensor:
    """A seeded checkpoint tensor. Matrices get 1/sqrt(fan-in) scale; norm weights stay near 1."""
    generator = torch.Generator().manual_seed(zlib.crc32(key.encode()))
    value = torch.randn(shape, generator=generator)
    if key.endswith("norm.weight"):
        value = 1 + 0.1 * value
    elif key.endswith("norm.bias"):
        value = 0.1 * value
    else:
        value = value / shape[-1] ** 0.5
    return value.to(dtype)


def _build(index_topk, mapping, fp8_kv):
    """The target's MLA layer (``K31MLARuntime``) on ``mapping``, its model config and its loader view."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_10x__default import (
        modeling as target,
    )

    config = _config(index_topk)
    model_config = ModelConfig(
        pretrained_config=config,
        mapping=mapping,
        quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8 if fp8_kv else None),
        sparse_attention_config=_sparse_config(index_topk),
        allreduce_strategy=AllReduceStrategy.NCCL,
        attn_backend="TRTLLM",
        # As the causal LM builds its layers: weights are created once the whole layer exists.
        skip_create_weights_in_init=True,
    )
    model_config.extra_attrs["kv_cache_dtype"] = "fp8" if fp8_kv else "auto"
    repurposed = None
    if mapping.has_cp_helix():
        # The causal LM's Helix mapping swap (helix.setup_helix_mappings): the MLA attends with the CP mapping,
        # everything else is built on CP ranks repurposed as TP ranks.
        repurposed = mapping.repurpose_helix_cp_to_tp()
        frozen = model_config._frozen
        model_config._frozen = False
        model_config.mapping = repurposed
        model_config._helix_mapping_with_cp = copy.deepcopy(mapping)
        model_config._frozen = frozen
    with torch.device("cuda"):
        runtime = target.K31MLARuntime(
            config,
            0,
            model_config,
            aux_stream_dict={AuxStreamType.Attention: torch.cuda.Stream()},
        )
        # DecoderModelForCausalLM.__post_init__: every module creates its weights.
        for _, module in runtime.named_modules():
            if callable(getattr(module, "create_weights", None)):
                module.create_weights()
    runtime.eval()
    assert runtime.mixer.mqa.indexer is not None, "the layer has no DSA indexer"
    return model_config, runtime, _OneLayerModel(runtime, model_config, repurposed)


def _checkpoint(config: KimiLinearConfig) -> dict:
    """Seeded checkpoint tensors of the MLA layer at the checkpoint's names and full shapes."""
    heads, hidden = config.num_attention_heads, config.hidden_size
    nope, rope, v_head = config.qk_nope_head_dim, config.qk_rope_head_dim, config.v_head_dim
    q_lora, kv_lora = config.q_lora_rank, config.kv_lora_rank
    shapes = {
        "q_a_proj.weight": (q_lora, hidden),
        "q_a_layernorm.weight": (q_lora,),
        "q_b_proj.weight": (heads * (nope + rope), q_lora),
        "kv_a_proj_with_mqa.weight": (kv_lora + rope, hidden),
        "kv_a_layernorm.weight": (kv_lora,),
        "kv_b_proj.weight": (heads * (nope + v_head), kv_lora),
        "g_proj.weight": (heads * v_head, hidden),
        "o_proj.weight": (hidden, heads * v_head),
        "indexer.wq_b.weight": (_INDEX_HEADS * _INDEX_DIM, q_lora),
        "indexer.wk.weight": (_INDEX_DIM, hidden),
        "indexer.k_norm.weight": (_INDEX_DIM,),
        "indexer.k_norm.bias": (_INDEX_DIM,),
        "indexer.weights_proj.weight": (_INDEX_HEADS, hidden),
    }
    prefix = "model.layers.0.self_attn."
    return {
        prefix + name: _seeded(prefix + name, shape, torch.bfloat16)
        for name, shape in shapes.items()
    }


def _load(model: _OneLayerModel, weights: dict) -> None:
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_10x__default import (
        weights as target_weights,
    )

    target_weights.load_text_model(model, weights)
    for module in model.model.layers[0].self_attn.modules():
        if callable(getattr(module, "post_load_weights", None)):
            module.post_load_weights()


def _backend(mapping):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_attention import (
        K31DSABackend,
    )

    if mapping.has_cp_helix():
        from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.helix import (
            K31HelixDSABackend,
        )

        return K31HelixDSABackend
    return K31DSABackend


class _K31DSACache(DSACacheManagerV2):
    """The engine's V2 DSA cache manager, flagged as the DSA cache the family's metadata reads.

    The target's ``KimiK3DSAHybridCacheManager`` mirrors this manager's DSA accessors and adds the KDA layers, which
    this one-layer test has none of.
    """

    provides_dsa_indexer_k_cache = True


def _make_cache(model_config, mapping, lengths, extra_tokens, fp8_kv):
    """A DSA KV cache (latent KV + indexer keys) holding ``lengths`` plus ``extra_tokens``.

    Under Helix the V2 ledger counts global tokens. Each request reserves ``cp_size`` times its global length, so
    every rank has a local page for every global page: a writer that does not map context tokens to owned pages then
    fails by content, not by writing outside the request's pages.
    """
    config = model_config.pretrained_config
    scale = mapping.cp_size if mapping.has_cp_helix() else 1
    tokens = [(length + extra_tokens) * scale for length in lengths]
    pages = sum(-(-count // _PAGE) for count in tokens)
    kv_dtype = torch.float8_e4m3fn if fp8_kv else torch.bfloat16
    manager = _K31DSACache(
        KvCacheConfig(
            # Room beyond the reservations for the manager's own scratch pages.
            max_tokens=2 * (pages * _PAGE + (sum(lengths) + _TOPK) * scale),
            enable_block_reuse=False,
            host_cache_size=0,
        ),
        tensorrt_llm.bindings.internal.batch_manager.CacheType.SELFKONLY,
        num_layers=1,
        num_kv_heads=1,
        head_dim=config.kv_lora_rank + config.qk_rope_head_dim,
        tokens_per_block=_PAGE,
        max_seq_len=max(tokens),
        max_batch_size=len(lengths),
        mapping=mapping,
        dtype=str_dtype_to_binding(torch_dtype_to_str(kv_dtype)),
        max_num_tokens=sum(lengths),
        model_config=model_config,
        sparse_attention_config=model_config.sparse_attention_config,
        pretrained_config=config,
    )
    requests = manager.add_dummy_requests(list(range(len(lengths))), tokens)
    assert requests is not None
    for request, length in zip(requests, lengths):
        request.state = LlmRequestState.GENERATION_IN_PROGRESS
        request.prompt_len = length
        request.py_prompt_len = length
    return manager


def _metadata(
    model_config,
    manager,
    mapping,
    query_lengths,
    cached,
    num_contexts,
    prompt_lens,
    helix_positions=None,
    helix_inactive=None,
    request_ids=None,
    features=None,
    refresh=True,
):
    batch = len(query_lengths)
    metadata = build_attention_metadata(
        model_config,
        max_batch_size=batch,
        max_num_tokens=sum(query_lengths),
        max_beam_width=1,
        attention_backend=_backend(mapping),
        attention_runtime_features=features or AttentionRuntimeFeatures(cache_reuse=False),
        kv_cache_manager=manager,
        mapping=mapping,
        cache_indirection=None,
    )
    metadata.seq_lens = torch.tensor(query_lengths, dtype=torch.int)
    metadata.request_ids = list(range(batch)) if request_ids is None else list(request_ids)
    metadata.num_contexts = num_contexts
    metadata.prompt_lens = list(prompt_lens)
    metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=list(cached))
    if num_contexts == 0:
        metadata.update_spec_dec_param(
            batch_size=batch,
            is_spec_decoding_enabled=False,
            is_spec_dec_tree=False,
            is_spec_dec_dynamic_tree=False,
            max_draft_len=0,
            max_total_draft_tokens=0,
        )
    if helix_positions is not None:
        metadata.update_helix_param(helix_positions, helix_inactive)
    metadata.prepare()
    if refresh:
        metadata.on_update_kv_lens()
    return metadata


def _pages(manager, metadata, page_counts):
    """Copies of each request's first ``page_counts`` latent-KV and indexer-key pages."""
    latent = manager.get_buffers(0)
    index_keys = manager.get_indexer_k_cache_buffers(0)
    result = []
    for request, count in enumerate(page_counts):
        blocks = metadata.kv_cache_block_offsets[0, request, 0, :count].long()
        index_pages = metadata.host_indexer_k_cache_block_offsets[request, :count].long()
        result.append(
            (latent[blocks].clone(), index_keys[index_pages.to(index_keys.device)].clone())
        )
    return result


def _helix_mapping(cp_size, rank):
    return Mapping(
        world_size=cp_size,
        rank=rank,
        tp_size=1,
        cp_size=cp_size,
        cp_config={"cp_type": CpType.HELIX, "use_nccl_for_alltoall": True},
        gpus_per_node=cp_size,
    )


def _num_pages(length):
    return -(-length // _PAGE)


def _owned_pages(length, cp_size, cp_rank):
    """Global page ids this rank owns for a request of ``length`` tokens."""
    return [page for page in range(_num_pages(length)) if page % cp_size == cp_rank]


def _owned_tokens(length, cp_size, cp_rank):
    return sum(min(_PAGE, length - page * _PAGE) for page in _owned_pages(length, cp_size, cp_rank))


def _on_all_ranks(check, *args, **kwargs):
    """Run ``check`` on this rank and agree on the result: every rank raises if the check fails on any rank, so no
    rank is left blocked in the next step's collectives."""
    try:
        check(*args, **kwargs)
        error = None
    except AssertionError as failure:
        error = f"rank {tensorrt_llm.mpi_rank()}: {failure}"
    errors = [error for error in mpi_allgather(error) if error is not None]
    if errors:
        raise AssertionError("\n".join(errors))


def _relative_l2(actual, expected):
    return (
        torch.linalg.vector_norm(actual.float() - expected.float())
        / torch.linalg.vector_norm(expected.float()).clamp_min(1e-8)
    ).item()


def _check_outputs(actual, expected, fp8_kv, what):
    actual, expected = actual.float(), expected.float()
    assert torch.isfinite(actual).all(), f"{what}: non-finite output"
    relative_l2 = _relative_l2(actual, expected)
    # Helix splits each decode row's softmax and V sums over the ranks, and its prefill runs FlashMLA where the
    # one-GPU layer runs TRTLLM-Gen. With an FP8 KV cache the attention also rounds differently per rank; FP8 KV
    # itself moves the output several percent from BF16 KV.
    limit, atol, rtol = (0.05, 0.1, 0.1) if fp8_kv else (0.02, 0.02, 0.05)
    assert relative_l2 < limit, f"{what}: relative L2 error {relative_l2}"
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol, msg=what)


def _dequantized_index_keys(page: torch.Tensor, valid: int):
    """The first ``valid`` keys of one indexer K-cache page ``[FP8 keys x 64 | FP32 scales x 64]``, dequantized, and
    their scales."""
    page = page.reshape(-1)
    keys = page[: valid * _INDEX_DIM].view(torch.float8_e4m3fn).float().view(valid, _INDEX_DIM)
    scales = page[_PAGE * _INDEX_DIM : _PAGE * _INDEX_DIM + valid * 4].view(torch.float32)
    return keys * scales[:, None], scales


def _check_pages(actual_pages, expected_pages, lengths, cp_size, cp_rank, what):
    """Each owned page holds the reference page's tokens: the latent KV byte for byte, the indexer keys within one
    FP8 step."""
    for request, length in enumerate(lengths):
        latent, index_keys = actual_pages[request]
        ref_latent, ref_index_keys = expected_pages[request]
        for local, page in enumerate(_owned_pages(length, cp_size, cp_rank)):
            valid = min(_PAGE, length - page * _PAGE)
            got = latent[local].reshape(_PAGE, -1)[:valid].view(torch.uint8)
            want = ref_latent[page].reshape(_PAGE, -1)[:valid].view(torch.uint8)
            assert torch.equal(got, want), (
                f"{what}: request {request} page {page}: latent KV differs in "
                f"{(got != want).any(dim=1).sum().item()} of {valid} tokens"
            )
            # The one-GPU layer projects the indexer keys with the family's DSA ops, the Helix layer with the
            # engine indexer's: a key value at an FP8 rounding boundary can round one FP8 step apart (3 of 344,064
            # values on CP2). A key in the wrong slot differs in most of its 128 values by far more.
            got_keys, _ = _dequantized_index_keys(index_keys[local], valid)
            want_keys, want_scales = _dequantized_index_keys(ref_index_keys[page], valid)
            torch.testing.assert_close(
                got_keys,
                want_keys,
                rtol=0.125,
                # One step of the smallest FP8 E4M3 values (2**-9) at the page's largest scale.
                atol=float(want_scales.max()) * 2**-9,
                msg=lambda message: f"{what}: request {request} page {page}: indexer keys: {message}",
            )


def _run_one_gpu(index_topk, fp8_kv, weights, hidden, lengths, steps):
    """Prefill then decode on one GPU without CP.

    Returns the prefill output, each decode step's output, and the request pages after the prefill and after the last
    decode step.
    """
    batch = len(lengths)
    single = Mapping(world_size=1, rank=0, tp_size=1)
    model_config, runtime, model = _build(index_topk, single, fp8_kv)
    _load(model, weights)
    cache = _make_cache(model_config, single, lengths, steps + 1, fp8_kv)
    attrs = {"mla_layers": {runtime.mixer.layer_idx_str: weakref.ref(runtime.mixer)}}
    try:
        metadata = _metadata(model_config, cache, single, lengths, [0] * batch, batch, lengths)
        attrs["attention_metadata"] = weakref.ref(metadata)
        prefill_input = torch.cat([h[:length] for h, length in zip(hidden, lengths)])
        with model_extra_attrs(attrs):
            prefill = runtime(prefill_input, metadata).clone()
        assert torch.isfinite(prefill.float()).all()
        prefill_pages = _pages(cache, metadata, [_num_pages(g) for g in lengths])
        decode = []
        current = list(lengths)
        for _ in range(steps):
            metadata = _metadata(model_config, cache, single, [1] * batch, current, 0, lengths)
            attrs["attention_metadata"] = weakref.ref(metadata)
            inputs = torch.stack([h[length] for h, length in zip(hidden, current)])
            with model_extra_attrs(attrs):
                decode.append(runtime(inputs, metadata).clone())
            current = [length + 1 for length in current]
        final_pages = _pages(cache, metadata, [_num_pages(g) for g in current])
    finally:
        cache.shutdown()
    return prefill, decode, prefill_pages, final_pages


def _check_dsa_layer(scenario: _Scenario) -> dict:
    """One rank's half of a scenario; runs inside an MPI pool worker, whose traceback the pool drops, so a failure
    carries it in its message."""
    try:
        if scenario.mode.startswith("writes"):
            return _check_owner_writes_on_rank(scenario)
        return _check_dsa_layer_on_rank(scenario)
    except Exception as error:
        raise AssertionError(f"rank {tensorrt_llm.mpi_rank()}: {traceback.format_exc()}") from error


@torch.no_grad()
def _check_owner_writes_on_rank(scenario: _Scenario) -> dict:
    """One context step's latent KV and indexer keys, written by the layer's backend and indexer: each rank keeps
    exactly the tokens of the pages it owns (page ``b`` on rank ``b % cp_size``), at its rank-local slots."""
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    cp_size = scenario.cp_size
    lengths = list(scenario.lengths)
    batch = len(lengths)
    mapping = _helix_mapping(cp_size, rank)
    helix_config, runtime, _ = _build(_TOPK, mapping, scenario.fp8_kv)
    mla = runtime.mixer
    cache = _make_cache(helix_config, mapping, lengths, 0, scenario.fp8_kv)
    try:
        latent_pool = cache.get_buffers(0)
        index_pool = cache.get_indexer_k_cache_buffers(0)
        latent_pool.view(torch.uint8).fill_(_SENTINEL)
        index_pool.view(torch.uint8).fill_(_SENTINEL)
        metadata = _metadata(
            helix_config,
            cache,
            mapping,
            lengths,
            [0] * batch,
            batch,
            lengths,
            helix_positions=[],
            helix_inactive=[],
            refresh=scenario.mode == "writes-device",
        )
        num_tokens = sum(lengths)
        generator = torch.Generator(device="cuda").manual_seed(99)

        def randn(*shape):
            return torch.randn(*shape, generator=generator, device="cuda")

        q = randn(num_tokens, mla.num_heads_tp * mla.qk_head_dim).bfloat16()
        latent = randn(num_tokens, mla.kv_lora_rank + mla.qk_rope_head_dim).bfloat16()
        k_fp8 = randn(num_tokens, _INDEX_DIM).to(torch.float8_e4m3fn)
        k_scale = randn(num_tokens, 1).abs() + 0.5
        # The backend's RoPE table is the identity (K3.1 is NoPE), so the cache keeps the latent as given.
        mla.mqa.mla_rope_append_paged_kv_assign_q(q, latent.clone(), metadata, is_generation=False)
        mla.mqa.indexer._update_k_cache(k_fp8, k_scale, metadata)
        torch.cuda.synchronize()

        stored = latent.to(latent_pool.dtype).view(torch.uint8)
        start = 0
        for request, length in enumerate(lengths):
            owned = _owned_pages(length, cp_size, rank)
            for local, page in enumerate(owned):
                valid = min(_PAGE, length - page * _PAGE)
                tokens = slice(start + page * _PAGE, start + page * _PAGE + valid)
                where = f"rank {rank} request {request} page {page}"
                block = metadata.kv_cache_block_offsets[0, request, 0, local].long()
                got = latent_pool[block].reshape(_PAGE, -1)[:valid].view(torch.uint8)
                assert torch.equal(got, stored[tokens]), (
                    f"{where}: latent KV is not the owned tokens"
                )
                index_page = int(metadata.host_indexer_k_cache_block_offsets[request, local])
                page_bytes = index_pool[index_page].reshape(-1)
                keys = k_fp8[tokens].view(torch.uint8).reshape(-1)
                assert torch.equal(page_bytes[: valid * _INDEX_DIM], keys), (
                    f"{where}: indexer keys are not the owned tokens"
                )
                scales = page_bytes[_PAGE * _INDEX_DIM : _PAGE * _INDEX_DIM + valid * 4]
                assert torch.equal(scales, k_scale[tokens].view(torch.uint8).reshape(-1)), (
                    f"{where}: indexer key scales differ"
                )
                # A partly owned page keeps its rows past the request's end untouched.
                tails = {
                    "latent KV": latent_pool[block].reshape(_PAGE, -1)[valid:].view(torch.uint8),
                    "indexer keys": page_bytes[valid * _INDEX_DIM : _PAGE * _INDEX_DIM],
                    "indexer key scales": page_bytes[
                        _PAGE * _INDEX_DIM + valid * 4 : _PAGE * (_INDEX_DIM + 4)
                    ],
                }
                for what, tail in tails.items():
                    assert bool((tail == _SENTINEL).all()), (
                        f"{where}: {what} written past the request's end"
                    )
            # The request's other local pages hold no token: another rank owns the rest.
            reserved = _num_pages(length * cp_size)
            blocks = metadata.kv_cache_block_offsets[0, request, 0, len(owned) : reserved].long()
            index_pages = metadata.host_indexer_k_cache_block_offsets[
                request, len(owned) : reserved
            ]
            index_pages = index_pages.long().to(index_pool.device)
            assert bool((latent_pool[blocks].view(torch.uint8) == _SENTINEL).all()), (
                f"rank {rank} request {request}: latent KV written past the owned pages"
            )
            assert bool((index_pool[index_pages].view(torch.uint8) == _SENTINEL).all()), (
                f"rank {rank} request {request}: indexer keys written past the owned pages"
            )
            start += length
    finally:
        cache.shutdown()
    return dict(rank=rank)


@torch.no_grad()
def _check_dsa_layer_on_rank(scenario: _Scenario) -> dict:
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    lengths = list(scenario.lengths)
    batch, steps = len(lengths), scenario.decode_steps
    # Seeded checkpoint weights, the same on every rank.
    weights = _checkpoint(_config())
    generator = torch.Generator(device="cuda").manual_seed(1234)
    hidden = [
        torch.randn(
            length + steps, _HIDDEN, dtype=torch.bfloat16, device="cuda", generator=generator
        )
        for length in lengths
    ]

    # Reference: the same layer on one GPU.
    ref_prefill, ref_decode, ref_prefill_pages, ref_final_pages = _run_one_gpu(
        _TOPK, scenario.fp8_kv, weights, hidden, lengths, steps
    )
    if scenario.mode == "reference":
        # Guard against a vacuous pass: the Top-K must change what the long requests attend to. A Top-K above every
        # length keeps all keys, which leaves a request no longer than _TOPK unchanged and moves the longer ones.
        _, all_keys_decode, _, _ = _run_one_gpu(
            4 * _TOPK, scenario.fp8_kv, weights, hidden, lengths, steps
        )
        for request, length in enumerate(lengths):
            difference = _relative_l2(ref_decode[0][request], all_keys_decode[0][request])
            if length <= _TOPK:
                assert difference < 1e-3, f"{length} tokens: Top-K changed a short request"
            else:
                assert difference > 0.05, f"{length} tokens: the Top-K selected every key"
        return dict(rank=rank)

    cp_size = scenario.cp_size
    cp_rank = rank
    mapping = _helix_mapping(cp_size, rank)
    helix_config, runtime, model = _build(_TOPK, mapping, scenario.fp8_kv)
    _load(model, weights)
    cache = _make_cache(helix_config, mapping, lengths, steps + 1, scenario.fp8_kv)
    attrs = {"mla_layers": {runtime.mixer.layer_idx_str: weakref.ref(runtime.mixer)}}

    def owned_page_counts(current):
        return [len(_owned_pages(length, cp_size, cp_rank)) for length in current]

    # Reference rows of each request's prefill.
    starts = [sum(lengths[:request]) for request in range(batch)]
    ref_prefill_rows = [ref_prefill[s : s + n] for s, n in zip(starts, lengths)]
    current = [0] * batch  # tokens of each request in the Helix cache so far

    def run_step(contexts, generations, what, chunk_ends=None, features=None):
        """One Helix step: prefill ``contexts`` from their cached length up to ``chunk_ends`` (default: the whole
        prompt) and decode one token of ``generations``."""
        ends = [lengths[r] for r in contexts] if chunk_ends is None else list(chunk_ends)
        request_ids = list(contexts) + list(generations)
        gen_positions = [current[r] for r in generations]
        metadata = _metadata(
            helix_config,
            cache,
            mapping,
            [end - current[r] for r, end in zip(contexts, ends)] + [1] * len(generations),
            # A context request's cached tokens are counted globally.
            [current[r] for r in contexts]
            + [_owned_tokens(g, cp_size, cp_rank) for g in gen_positions],
            len(contexts),
            [lengths[r] for r in request_ids],
            # The Helix buffers describe the generation rows only.
            helix_positions=gen_positions,
            helix_inactive=[(g // _PAGE) % cp_size != cp_rank for g in gen_positions],
            request_ids=request_ids,
            features=features,
        )
        attrs["attention_metadata"] = weakref.ref(metadata)
        inputs = [hidden[r][current[r] : end] for r, end in zip(contexts, ends)]
        inputs += [hidden[r][current[r] : current[r] + 1] for r in generations]
        expected = [ref_prefill_rows[r][current[r] : end] for r, end in zip(contexts, ends)]
        expected += [ref_decode[current[r] - lengths[r]][r : r + 1] for r in generations]
        with model_extra_attrs(attrs):
            out = runtime(torch.cat(inputs), metadata)
        _on_all_ranks(
            _check_outputs,
            out,
            torch.cat(expected),
            scenario.fp8_kv,
            f"CP{cp_size} rank {rank} {what}",
        )
        for r, end in zip(contexts, ends):
            current[r] = end
        for r in generations:
            current[r] += 1
        return metadata

    everyone = list(range(batch))
    packed_budget = dsa_indexer._INDEXER_PACKED_LOGITS_ELEM_BUDGET
    try:
        latent = cache.get_buffers(0)
        index_keys = cache.get_indexer_k_cache_buffers(0)
        latent.view(torch.uint8).fill_(_SENTINEL)
        index_keys.view(torch.uint8).fill_(_SENTINEL)
        decode_steps = steps
        if scenario.mode == "prefill-chunks":
            # Below the packed logits of any two requests, so the indexer runs one chunk per request; the third
            # starts at key 2413, where DeepGEMM would get a misaligned scale pointer from a view.
            dsa_indexer._INDEXER_PACKED_LOGITS_ELEM_BUDGET = 1 << 22
            features = AttentionRuntimeFeatures(
                chunked_prefill=True, cache_reuse=False, chunk_size=sum(lengths)
            )
            metadata = run_step(everyone, [], scenario.mode, features=features)
            starts = [chunk.k_token_start for chunk in metadata.indexer_prefill_chunks]
            assert any(start % 4 for start in starts), f"indexer chunks start at keys {starts}"
            # The prefill must keep exactly the owned tokens' latent KV and indexer keys.
            pages = _pages(cache, metadata, owned_page_counts(lengths))
            _on_all_ranks(
                _check_pages,
                pages,
                ref_prefill_pages,
                lengths,
                cp_size,
                cp_rank,
                f"CP{cp_size} rank {rank} prefill pages",
            )
        else:
            # Aggregated serving: the last prompt's prefill shares a step with the first decode tokens of the others.
            run_step(everyone[:-1], [], "prefill")
            run_step(everyone[-1:], everyone[:-1], "mixed prefill + decode")
            # The last prompt's first decode token catches it up with the others.
            run_step([], everyone[-1:], "mixed decode of the last prompt")
            decode_steps -= 1

        for step in range(decode_steps):
            metadata = run_step([], everyone, f"{scenario.mode} decode {step}")
        pages = _pages(cache, metadata, owned_page_counts(current))
        _on_all_ranks(
            _check_pages,
            pages,
            ref_final_pages,
            current,
            cp_size,
            cp_rank,
            f"CP{cp_size} rank {rank} {scenario.mode} pages after decode",
        )
    finally:
        dsa_indexer._INDEXER_PACKED_LOGITS_ELEM_BUDGET = packed_budget
        cache.shutdown()
    return dict(rank=rank)


@pytest.mark.threadleak(enabled=False)
@on_sm(103)
@pytest.mark.parametrize("mpi_pool_executor", [1], indirect=True)
def test_dsa_layer_reference(mpi_pool_executor):
    """The one-GPU reference runs, and its Top-K changes what the long requests attend to."""
    run_per_rank(mpi_pool_executor, _check_dsa_layer, _Scenario(), world=1)


def _check_helix(executor, cp_size, mode, fp8_kv):
    scenario = _Scenario(cp_size=cp_size, mode=mode, fp8_kv=fp8_kv)
    try:
        run_per_rank(executor, _check_dsa_layer, scenario, world=cp_size)
    except Exception:
        # A rank that fails can leave the others blocked in a collective, so the pool never shuts down and the
        # failure would not be reported: print it now.
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        raise


@pytest.mark.gpu2
@pytest.mark.threadleak(enabled=False)
@on_sm(103, gpus=2)
@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
@pytest.mark.parametrize("mode", ["writes-host", "writes-device"])
def test_dsa_helix_owner_writes_cp2(mpi_pool_executor, mode):
    _check_helix(mpi_pool_executor, 2, mode, False)


@pytest.mark.gpu2
@pytest.mark.threadleak(enabled=False)
@on_sm(103, gpus=2)
@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
@pytest.mark.parametrize("fp8_kv", [False, True], ids=["bf16-kv", "fp8-kv"])
def test_dsa_helix_layer_cp2(mpi_pool_executor, fp8_kv):
    """Aggregated serving: the last prompt's prefill shares a step with the others' first decode tokens."""
    _check_helix(mpi_pool_executor, 2, "mixed", fp8_kv)


@pytest.mark.gpu2
@pytest.mark.threadleak(enabled=False)
@on_sm(103, gpus=2)
@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_dsa_helix_layer_cp2_indexer_chunks(mpi_pool_executor):
    """Chunked prefill splits the indexer's context keys at an unaligned key."""
    _check_helix(mpi_pool_executor, 2, "prefill-chunks", True)
