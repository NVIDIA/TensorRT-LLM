# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU regression tests for fail-closed multimodal prefix reuse in KVCacheManagerV2.

Covers both 2-pool packed and 3-pool compact Step5CacheManager layouts:
  * Hashless multimodal spans (positions + lengths without multimodal_hashes, as
    forwarded by disaggregated serving proxies) never alias across requests while
    preserving reuse of pure-text prefix blocks strictly before the first image.
  * Multimodal payloads in ``py_multimodal_data`` without positions/hashes fail
    closed at token 0, while non-content keys (``mrope_config``) preserve text reuse.
  * Hashed multimodal items (matching vs differing SHA-256 hashes) reuse exact
    matching images and miss differing images at the image boundary.
  * Pure text-only requests preserve full prefix reuse.
  * Chunked prefill augmentation keys match full-sequence augmentation keys.
"""

from __future__ import annotations

import gc
import hashlib
import struct
from types import SimpleNamespace
from typing import Optional

import pytest
import torch
import transformers

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.models.step5.step5_preview_nvfp4__sm_103__unified.cache_manager import (
    Step5CacheManager,
)
from tensorrt_llm._torch.modeling_v2.models.step5.step5_preview_nvfp4__sm_103__unified.cache_params import (
    STEP5_COMPACT_KZ_ENV_VAR,
)
from tensorrt_llm._torch.modeling_v2.models.step5.step5_preview_nvfp4__sm_103__unified.modeling import (
    ModelingV2Step5PreviewNvfp4Sm103Unified,
)
from tensorrt_llm._torch.pyexecutor import _util
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState, SamplingConfig
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm.llmapi.llm_args import BlockReuseConfig, KvCacheConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Step5CacheManager allocates pools on GPU"
)

IM_PATCH_ID = 128010
TOKENS_PER_BLOCK = 32
SLIDING_WINDOW = 512


def _sha256_to_int32_list(payload: bytes) -> list[int]:
    return list(struct.unpack(">8i", hashlib.sha256(payload).digest()))


def _make_synthetic_step5_config() -> transformers.PretrainedConfig:
    return transformers.PretrainedConfig(
        model_type="step5",
        architectures=["Step5ForCausalLM"],
        num_hidden_layers=4,
        layer_types=[
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
        sliding_window=SLIDING_WINDOW,
        num_attention_heads=32,
        num_key_value_heads=4,
        head_dim=192,
        hidden_size=4096,
        vocab_size=151936,
        sparse_config={
            "enabled": True,
            "apply_to_layer_types": ["full_attention"],
            "proxy_dim": 256,
            "region_block_size": 8,
            "sparse_indexer_num_k_heads": 1,
        },
    )


def _build_cm(monkeypatch: pytest.MonkeyPatch, compact_kz: bool) -> Step5CacheManager:
    monkeypatch.setenv(STEP5_COMPACT_KZ_ENV_VAR, "1" if compact_kz else "0")
    pretrained = _make_synthetic_step5_config()
    mapping = Mapping(world_size=4, rank=0, tp_size=4, pp_size=1, enable_attention_dp=False)
    model_config = ModelConfig(
        pretrained_config=pretrained,
        mapping=mapping,
        quant_config=QuantConfig(quant_algo=QuantAlgo.NVFP4),
    )
    kv_cfg = KvCacheConfig(
        enable_block_reuse=True,
        max_gpu_total_bytes=256 * 1024 * 1024,
        host_cache_size=0,
        block_reuse_config=BlockReuseConfig(swa_endpoint_rewind_tokens=1024),
    )
    base_cls = _util.get_kv_cache_manager_cls(model_config, kv_cfg, model_declares_manager=True)
    cls = _util.model_declared_kv_cache_manager_cls(
        SimpleNamespace(runtime_hooks=ModelingV2Step5PreviewNvfp4Sm103Unified.runtime_hooks),
        base_cls,
    )
    assert cls is Step5CacheManager
    cm = _util._create_kv_cache_manager(
        None,
        cls,
        mapping,
        kv_cfg,
        tokens_per_block=TOKENS_PER_BLOCK,
        max_seq_len=4096,
        max_batch_size=8,
        spec_config=None,
        sparse_attention_config=None,
        max_num_tokens=1024,
        max_beam_width=1,
        kv_connector_manager=None,
        enable_kv_cache_stats=True,
        model_config=model_config,
        dtype=torch.bfloat16,
    )
    assert cm.is_compact_kz is compact_kz
    return cm


def _make_mm_request(
    req_id: int,
    tokens: list[int],
    *,
    positions: Optional[list[int]] = None,
    lengths: Optional[list[int]] = None,
    hashes: Optional[list[list[int]]] = None,
    mm_data: Optional[dict] = None,
    max_new_tokens: int = 4,
) -> LlmRequest:
    kwargs = {}
    if positions is not None:
        kwargs["multimodal_positions"] = positions
    if lengths is not None:
        kwargs["multimodal_lengths"] = lengths
    if hashes is not None:
        kwargs["multimodal_hashes"] = hashes
    if mm_data is not None:
        kwargs["py_multimodal_data"] = mm_data
    return LlmRequest(
        request_id=req_id,
        max_new_tokens=max_new_tokens,
        input_tokens=tokens,
        sampling_config=SamplingConfig(1),
        is_streaming=False,
        **kwargs,
    )


def _run_prefill_and_commit(
    cm: Step5CacheManager, req: LlmRequest, chunk_size: int = 64, decode_steps: int = 2
) -> int:
    cached_tokens: Optional[int] = None
    while req.context_remaining_length > 0:
        assert cm.prepare_context(req)
        if cached_tokens is None:
            cached_tokens = int(req.context_current_position)
        req.context_chunk_size = min(chunk_size, req.context_remaining_length)
        assert cm.resize_context(req, req.context_chunk_size)
        batch = ScheduledRequests()
        batch.append_context_request(req)
        cm.prepare_resources(batch)
        cm.commit_scheduled_kv_cache_stats(batch)
        req.move_to_next_context_chunk()
        cm.update_context_resources(batch)

    for step in range(decode_steps):
        batch = ScheduledRequests()
        if req.state != LlmRequestState.GENERATION_IN_PROGRESS:
            req.add_new_token(500, 0)
            req.state = LlmRequestState.GENERATION_IN_PROGRESS
        assert cm.try_allocate_generation(req)
        batch.append_generation_request(req)
        cm.prepare_resources(batch)
        req.add_new_token(501 + step, 0)
        cm.update_resources(batch)

    req.state = LlmRequestState.GENERATION_COMPLETE
    cm.free_resources(req)
    assert cached_tokens is not None
    return cached_tokens


@pytest.mark.parametrize("compact_kz", [False, True], ids=["2pool_packed", "3pool_compact"])
def test_multimodal_disagg_fail_closed(monkeypatch: pytest.MonkeyPatch, compact_kz: bool) -> None:
    """Hashless multimodal spans fail closed while preserving safe text and hashed MM reuse."""
    cm = _build_cm(monkeypatch, compact_kz=compact_kz)
    rid = 1
    try:
        sys_prefix = [100 + i for i in range(64)]
        im_span = [IM_PATCH_ID] * 96
        suffix = [2000 + i for i in range(28)]
        prompt_with_prefix = sys_prefix + im_span + suffix
        prompt_early_mm = [1, 2, 3, 4] + [IM_PATCH_ID] * 160 + [3000 + i for i in range(24)]

        # 1. Early-MM hashless (pos=4, len=160): only pure-text header [0..4) may reuse
        #    (0 in compact mode because reuse aligns to whole 32-token blocks).
        r_red = _make_mm_request(rid, prompt_early_mm, positions=[4], lengths=[160], hashes=None)
        rid += 1
        h_red = _run_prefill_and_commit(cm, r_red)
        r_blue = _make_mm_request(rid, prompt_early_mm, positions=[4], lengths=[160], hashes=None)
        rid += 1
        h_blue = _run_prefill_and_commit(cm, r_blue)
        assert h_red == 0
        expected_early = 0 if compact_kz else 4
        assert h_blue == expected_early, f"Hashless MM leaked past pos=4: {h_blue}"

        # 2. Hashless MM at pos=0: zero tokens reused.
        prompt_pos0 = [IM_PATCH_ID] * 160 + [3500 + i for i in range(28)]
        r0a = _make_mm_request(rid, prompt_pos0, positions=[0], lengths=[160], hashes=None)
        rid += 1
        _run_prefill_and_commit(cm, r0a)
        r0b = _make_mm_request(rid, prompt_pos0, positions=[0], lengths=[160], hashes=None)
        rid += 1
        assert _run_prefill_and_commit(cm, r0b) == 0

        # 3. Prefix-MM hashless: exact 64-token text prefix reused, 0 MM tokens reused.
        rp1 = _make_mm_request(rid, prompt_with_prefix, positions=[64], lengths=[96], hashes=None)
        rid += 1
        _run_prefill_and_commit(cm, rp1)
        rp2 = _make_mm_request(rid, prompt_with_prefix, positions=[64], lengths=[96], hashes=None)
        rid += 1
        assert _run_prefill_and_commit(cm, rp2) == 64

        # 4. Pure text-only control: full prefix reuse preserved (block-aligned in compact mode).
        text_prompt = [5000 + i for i in range(188)]
        rt1 = _make_mm_request(rid, text_prompt)
        rid += 1
        _run_prefill_and_commit(cm, rt1)
        rt2 = _make_mm_request(rid, text_prompt)
        rid += 1
        expected_text = 160 if compact_kz else 187
        assert _run_prefill_and_commit(cm, rt2) == expected_text

        # 5. Hashed multimodal (SHA-256): same image hits fully, different image stops at 64.
        hash_red = [_sha256_to_int32_list(b"RED_512x512_PNG_BYTES")]
        hash_blue = [_sha256_to_int32_list(b"BLUE_512x512_PNG_BYTES")]
        mm_hashed_prompt = [7000 + i for i in range(64)] + im_span + suffix
        rh1 = _make_mm_request(rid, mm_hashed_prompt, positions=[64], lengths=[96], hashes=hash_red)
        rid += 1
        assert _run_prefill_and_commit(cm, rh1) == 0
        rh2 = _make_mm_request(rid, mm_hashed_prompt, positions=[64], lengths=[96], hashes=hash_red)
        rid += 1
        assert _run_prefill_and_commit(cm, rh2) == expected_text
        rh3 = _make_mm_request(
            rid, mm_hashed_prompt, positions=[64], lengths=[96], hashes=hash_blue
        )
        rid += 1
        assert _run_prefill_and_commit(cm, rh3) == 64

        # 6. Chunked-prefill key consistency for hashless MM request.
        rc = _make_mm_request(rid, prompt_with_prefix, positions=[64], lengths=[96], hashes=None)
        rid += 1
        full_keys = list(cm._augment_tokens_for_block_reuse(prompt_with_prefix, rc, 0, 188))
        chunked_keys = (
            list(cm._augment_tokens_for_block_reuse(prompt_with_prefix, rc, 0, 64))
            + list(cm._augment_tokens_for_block_reuse(prompt_with_prefix, rc, 64, 128))
            + list(cm._augment_tokens_for_block_reuse(prompt_with_prefix, rc, 128, 188))
        )
        assert full_keys == chunked_keys

        # 7. py_multimodal_data without spans/hashes fails closed; mrope_config dummy stays reusable.
        p_mmdata = [9000 + i for i in range(128)]
        rm1 = _make_mm_request(rid, p_mmdata, mm_data={"image": {"pixel_values": torch.zeros(1)}})
        rid += 1
        _run_prefill_and_commit(cm, rm1)
        rm2 = _make_mm_request(rid, p_mmdata, mm_data={"image": {"pixel_values": torch.ones(1)}})
        rid += 1
        assert _run_prefill_and_commit(cm, rm2) == 0

        p_mrope = [9500 + i for i in range(128)]
        rmr1 = _make_mm_request(rid, p_mrope, mm_data={"mrope_config": {"dummy": True}})
        rid += 1
        _run_prefill_and_commit(cm, rmr1)
        rmr2 = _make_mm_request(rid, p_mrope, mm_data={"mrope_config": {"dummy": True}})
        rid += 1
        expected_mrope = 96 if compact_kz else 127
        assert _run_prefill_and_commit(cm, rmr2) == expected_mrope
    finally:
        cm.shutdown()
        del cm
        gc.collect()
        torch.cuda.empty_cache()


def test_executor_request_to_llm_request_disagg_mm_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GEN-only ExecutorRequest carrying spans only in disaggregated_params must fail closed."""
    from tensorrt_llm._torch.pyexecutor.llm_request import executor_request_to_llm_request
    from tensorrt_llm._torch.pyexecutor.request_inputs import ExecutorRequest, PythonRequestInputs
    from tensorrt_llm.bindings import executor as tllm_executor
    from tensorrt_llm.disaggregated_params import DisaggregatedParams

    prompt = [1, 2, 3, 4] + [IM_PATCH_ID] * 160 + [3000 + i for i in range(24)]

    def _convert(req_id: int) -> LlmRequest:
        raw = tllm_executor.Request(
            input_token_ids=prompt,
            max_tokens=4,
            streaming=False,
            type=tllm_executor.RequestType.REQUEST_TYPE_GENERATION_ONLY,
        )
        dp = DisaggregatedParams(
            request_type="generation_only",
            multimodal_positions=[4],
            multimodal_lengths=[160],
        )
        envelope = ExecutorRequest(raw, PythonRequestInputs(disaggregated_params=dp))
        return executor_request_to_llm_request(
            req_id=req_id,
            executor_request=envelope,
            child_req_ids=[],
            exclude_last_generation_logits=True,
        )

    r1 = _convert(1001)
    r2 = _convert(1002)
    assert r1.multimodal_positions == [4]
    assert r1.multimodal_lengths == [160]
    assert r1.multimodal_hashes is None

    cm = _build_cm(monkeypatch, compact_kz=True)
    try:
        keys1 = list(cm._augment_tokens_for_block_reuse(prompt, r1, 0, len(prompt)))
        keys2 = list(cm._augment_tokens_for_block_reuse(prompt, r2, 0, len(prompt)))
        assert keys1[:4] == keys2[:4]
        assert keys1[4:164] != keys2[4:164]

        # Belt-and-suspenders: even when LlmRequest carries no spans directly,
        # py_disaggregated_params spans still fail closed.
        dp_only = DisaggregatedParams(
            request_type="generation_only",
            multimodal_positions=[4],
            multimodal_lengths=[160],
        )
        r3 = _make_mm_request(1003, prompt, positions=None, lengths=None, hashes=None)
        r3.py_disaggregated_params = dp_only
        keys3 = list(cm._augment_tokens_for_block_reuse(prompt, r3, 0, len(prompt)))
        assert keys3[:4] == keys1[:4]
        assert keys3[4:164] != keys1[4:164]
    finally:
        cm.shutdown()
        del cm
        gc.collect()
        torch.cuda.empty_cache()
