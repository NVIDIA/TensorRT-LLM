# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Owner-only cache writes of the general target's Kimi K3.1 DSA MLA layer under Helix CP.

Under Helix every rank receives a context batch's tokens, but each token's latent KV and indexer key are stored only
on the rank that owns the token's KV page (page ``b`` on rank ``b % cp_size``). The layer's attention backend appends
a context batch's latent KV and its indexer writes the keys, with the slot mappings the host builds in ``prepare``
(``writes-host``) or the device rebuilds in ``on_update_kv_lens`` (``writes-device``). Each rank must store exactly the
tokens it owns, at their rank-local slots, and leave the rest of the request's pages untouched.

The layer is one MLA layer at reduced widths (32 heads, hidden 256) with K3.1's latent, head and indexer shapes.
"""

import copy
import sys
import traceback
from dataclasses import dataclass

import pytest
import torch
from torch import nn

import tensorrt_llm
from tensorrt_llm._torch.attention.backends.interface import AttentionRuntimeFeatures, KVCacheParams
from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2
from tensorrt_llm._torch.configs.kimi_linear import KimiLinearConfig
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.pyexecutor.engine.metadata import build_attention_metadata
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.utils import AuxStreamType
from tensorrt_llm._utils import str_dtype_to_binding, torch_dtype_to_str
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
    # "writes-host" or "writes-device"; see the module docstring.
    mode: str = "writes-host"
    fp8_kv: bool = False
    # Global prompt lengths; pages end inside and at the end of a request.
    lengths: tuple = (300, 2113, 3071)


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


def _check_dsa_layer(scenario: _Scenario) -> dict:
    """One rank's half of a scenario; runs inside an MPI pool worker, whose traceback the pool drops, so a failure
    carries it in its message."""
    try:
        return _check_owner_writes_on_rank(scenario)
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


_WRITES = ["writes-host", "writes-device"]


@pytest.mark.gpu2
@pytest.mark.threadleak(enabled=False)
@on_sm(103, gpus=2)
@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
@pytest.mark.parametrize("fp8_kv", [False, True], ids=["bf16-kv", "fp8-kv"])
@pytest.mark.parametrize("mode", _WRITES)
def test_dsa_helix_owner_writes_cp2(mpi_pool_executor, mode, fp8_kv):
    _check_helix(mpi_pool_executor, 2, mode, fp8_kv)


@pytest.mark.gpu4
@pytest.mark.threadleak(enabled=False)
@on_sm(103, gpus=4)
@pytest.mark.parametrize("mpi_pool_executor", [4], indirect=True)
@pytest.mark.parametrize("fp8_kv", [False, True], ids=["bf16-kv", "fp8-kv"])
@pytest.mark.parametrize("mode", _WRITES)
def test_dsa_helix_owner_writes_cp4(mpi_pool_executor, mode, fp8_kv):
    _check_helix(mpi_pool_executor, 4, mode, fp8_kv)
