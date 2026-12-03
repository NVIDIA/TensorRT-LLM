# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4 prefill with two GPU cache levels: the sparse MLA FMHA reads no row past the FP8 scratch.

The read gathers every selected compressed row of a prefill step into an FP8 scratch
(``Dsv4CacheLevelsBatch._gather_context_rows``) and hands it to the sparse MLA FMHA as its extra KV pool; the kernel
reads more rows than its indices name. Whether the rows behind a scratch that is too short are mapped is an
accident of the allocator (two prompts in one prefill step of DeepSeek-V4-Flash faulted once in many runs). Here
the product's scratch, with exactly its rows, is placed so that its last byte is the last mapped byte of a device
mapping: a read past it always faults. The forward (a real ``DeepseekV4CacheManager`` with two GPU levels, its
metadata, the attention layer and its kernel) runs in a child process, because a fault ends the CUDA context.
"""

import os
import subprocess
import sys

import pytest
import torch

from tensorrt_llm._utils import get_sm_version

CHILD = r'''
import ctypes
import os
import sys
from types import SimpleNamespace

import torch

from tensorrt_llm._torch.attention.backends.interface import (
    AttentionInputType,
    MLAParams,
    PositionalEmbeddingParams,
    RopeParams,
)
from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4 import (
    DeepseekV4CacheManager,
    DeepseekV4TrtllmAttention,
    DeepseekV4TrtllmAttentionMetadata,
)
from tensorrt_llm._torch.attention.backends.sparse.params import SparseBackendForwardArgs
from tensorrt_llm._torch.metadata import KVCacheParams
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods.layout import LevelLayout
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read import sparse_dsv4 as lm
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.records import CacheLevelsRecordCodecProvider
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor
from tensorrt_llm.bindings import DataType, SamplingConfig
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.functional import PositionEmbeddingType
from tensorrt_llm.llmapi.llm_args import DeepSeekV4SparseAttentionConfig, KvCacheConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization import QuantAlgo

lengths, layer_idx = [int(n) for n in sys.argv[1].split(",")], 2  # a ratio-128 layer
TOKENS, ROW, RATIOS, MAX_SEQ_LEN, BATCH = 128, 512, [1, 4, 128], 8192, len(lengths)
torch.manual_seed(7)


class Location(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class AllocationProp(ctypes.Structure):  # CUmemAllocationProp
    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("location", Location),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags", ctypes.c_ubyte * 8),
    ]


class AccessDesc(ctypes.Structure):  # CUmemAccessDesc
    _fields_ = [("location", Location), ("flags", ctypes.c_int)]


def mapped_range(size):
    """``size`` bytes (rounded up to the granularity) of device memory mapped at the start of a reserved address
    range twice that size: the bytes behind them are never mapped. Returns (address, size)."""
    lib, u64, size_t, ptr = ctypes.CDLL("libcuda.so.1"), ctypes.c_ulonglong, ctypes.c_size_t, ctypes.POINTER
    lib.cuMemGetAllocationGranularity.argtypes = [ptr(size_t), ptr(AllocationProp), ctypes.c_int]
    lib.cuMemAddressReserve.argtypes = [ptr(u64), size_t, size_t, u64, u64]
    lib.cuMemCreate.argtypes = [ptr(u64), size_t, ptr(AllocationProp), u64]
    lib.cuMemMap.argtypes = [u64, size_t, size_t, u64, u64]
    lib.cuMemSetAccess.argtypes = [u64, size_t, ptr(AccessDesc), size_t]
    here = Location(type=1, id=torch.cuda.current_device())  # CU_MEM_LOCATION_TYPE_DEVICE
    prop = AllocationProp(type=1, location=here)  # CU_MEM_ALLOCATION_TYPE_PINNED
    grain, address, handle = size_t(0), u64(0), u64(0)
    assert lib.cuMemGetAllocationGranularity(ctypes.byref(grain), ctypes.byref(prop), 0) == 0
    size = -(-size // grain.value) * grain.value
    assert lib.cuMemAddressReserve(ctypes.byref(address), 2 * size, grain.value, 0, 0) == 0
    assert lib.cuMemCreate(ctypes.byref(handle), size, ctypes.byref(prop), 0) == 0
    assert lib.cuMemMap(address.value, size, 0, handle.value, 0) == 0
    access = AccessDesc(location=here, flags=3)  # CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    assert lib.cuMemSetAccess(address.value, size, ctypes.byref(access), 1) == 0
    return address.value, size


product_scratch, guard = lm._alloc_scratch, []


def scratch_at_the_end_of_a_mapping(num_rows, device):
    """The product's scratch (its own number of rows), moved so that its last byte ends a device mapping."""
    scratch = product_scratch(num_rows, device)
    nbytes = scratch.numel() * scratch.element_size()
    if not guard:
        torch.cuda.current_stream().synchronize()
        guard.append(mapped_range(64 << 20))
    address, size = guard[0]
    assert nbytes <= size
    moved = convert_to_torch_tensor(TensorWrapper(address + size - nbytes, torch.uint8, [nbytes]))
    moved = moved.view(scratch.dtype).view(scratch.shape)
    moved.copy_(scratch)
    return moved


lm._alloc_scratch = scratch_at_the_end_of_a_mapping
sparse_config = DeepSeekV4SparseAttentionConfig(
    index_n_heads=64,
    index_head_dim=128,
    window_size=TOKENS,
    compress_ratios=RATIOS,
    index_topk=512,
    skip_indexer_for_short_seqs=False,
)
manager = DeepseekV4CacheManager(
    kv_cache_config=KvCacheConfig(
        max_tokens=4 * MAX_SEQ_LEN * BATCH,
        host_cache_size=0,
        enable_block_reuse=True,
        event_buffer_max_size=0,
        # A second GPU level that the first / last N policy fills (the layout the mixed-precision dtype runs).
        cache_levels=LevelLayout(
            mode="first_last_n",
            gpu_lo_fraction=0.5,
            policy={"name": "first_last_n", "first_n": TOKENS, "last_n": TOKENS},
        ),
    ),
    kv_cache_type=CacheType.SELFKONLY,
    num_layers=len(RATIOS),
    num_kv_heads=1,
    head_dim=ROW,
    tokens_per_block=TOKENS,
    max_seq_len=MAX_SEQ_LEN,
    max_batch_size=BATCH,
    max_input_len=MAX_SEQ_LEN,
    mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
    dtype=DataType.FP8,
    compressor_dtype=DataType.FLOAT,
    vocab_size=129280,
    max_num_tokens=sum(lengths) + BATCH,
    sparse_attn_config=sparse_config,
    cold_page_codec_provider=CacheLevelsRecordCodecProvider(),
)
assert isinstance(manager.cache_levels_reader, lm.Dsv4CacheLevelsRead)
for index, length in enumerate(lengths):
    tokens = [1000 * (index + 1) + token for token in range(length)]
    request = LlmRequest(
        request_id=index, max_new_tokens=4, input_tokens=tokens, sampling_config=SamplingConfig(), is_streaming=False
    )
    assert manager.prepare_context(request) and manager.resize_context(request, request.context_chunk_size)
rope_scaling = {"beta_fast": 32, "beta_slow": 1, "factor": 40.0, "mscale": 1.0, "mscale_all_dim": 1.0}
rope_scaling.update(original_max_position_embeddings=4096, type="yarn")
rope = SimpleNamespace(
    hidden_size=7168,
    num_attention_heads=128,
    rope_scaling=rope_scaling,
    max_position_embeddings=163840,
    rope_theta=10000.0,
    qk_rope_head_dim=64,
    model_type="deepseek_v3",
)
quant_config = QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8)
layer = DeepseekV4TrtllmAttention(
    layer_idx=layer_idx,
    num_heads=64,
    head_dim=ROW,
    num_kv_heads=1,
    q_scaling=1.0,
    quant_config=quant_config,
    pos_embd_params=PositionalEmbeddingParams(
        type=PositionEmbeddingType.yarn, rope=RopeParams.from_config(rope), is_neox=False
    ),
    mla_params=MLAParams(
        q_lora_rank=1536,
        kv_lora_rank=448,
        qk_rope_head_dim=64,
        qk_nope_head_dim=128,
        v_head_dim=512,
        rope_append=False,
        predicted_tokens_per_seq=1,
        hidden_size=7168,
    ),
    sparse_attention_config=sparse_config,
    skip_create_weights_in_init=True,
)
layer.update_quant_config(quant_config)
metadata = DeepseekV4TrtllmAttentionMetadata(
    seq_lens=torch.tensor(lengths, dtype=torch.int),
    request_ids=list(range(BATCH)),
    max_num_requests=BATCH,
    num_contexts=BATCH,
    prompt_lens=lengths,
    max_num_tokens=sum(lengths),
    kv_cache_manager=manager,
    kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0] * BATCH),
    mapping=Mapping(world_size=1, tp_size=1, rank=0),
    sparse_attention_config=sparse_config,
)
metadata.prepare()
assert isinstance(metadata.cache_levels, lm.Dsv4CacheLevelsBatch)
total = sum(lengths)
q = torch.empty([total, 64, ROW], dtype=torch.bfloat16, device="cuda").uniform_(-1, 1)
latent_cache = torch.empty([total, ROW], dtype=torch.bfloat16, device="cuda").uniform_(-1, 1)
print("FORWARD", flush=True)
layer.forward(
    q.view(total, -1).clone(),
    None,
    None,
    metadata,
    attention_input_type=AttentionInputType.context_only,
    latent_cache=latent_cache,
    q_pe=q[..., 448:].contiguous(),
    sparse_backend_args=SparseBackendForwardArgs(topk_indices=None),  # ratio 128: every compressed row
)
torch.cuda.synchronize()
print("FORWARD_DONE", flush=True)
os._exit(0)  # the result is the exit code; nothing of the manager needs an orderly shutdown here
'''


@pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() not in (100, 103),
    reason="the sparse MLA FMHA of DeepSeek-V4 needs SM100/103",
)
def test_prefill_fmha_reads_no_row_past_the_scratch():
    """Two prompts in one prefill step, the batch that faulted: the compressed rows of the second prompt are
    numbered behind the first one's, and the last query tokens of a ratio-128 layer select 57 rows, the last of
    them the scratch's last numbered row (without the scratch's pad behind that row the kernel faults here)."""
    env = dict(os.environ, CUDA_LAUNCH_BLOCKING="1")
    child = subprocess.run(
        [sys.executable, "-c", CHILD, "768,7323"],
        capture_output=True,
        text=True,
        timeout=900,
        env=env,
    )
    tail = (child.stdout[-1500:] + "\n" + child.stderr[-3000:]).strip()
    assert "FORWARD" in child.stdout, f"the child did not reach the forward:\n{tail}"
    assert child.returncode == 0 and "FORWARD_DONE" in child.stdout, (
        f"the FMHA read past the end of the scratch, or the forward failed:\n{tail}"
    )
