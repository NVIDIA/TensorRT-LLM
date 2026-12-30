# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest
from copy import deepcopy
from dataclasses import dataclass
from typing import Any
from unittest.mock import Mock, patch

import pytest
import torch
from _torch.helpers import create_mock_cuda_graph_runner
from parameterized import parameterized
from transformers import LlamaConfig
from transformers import LlamaForCausalLM as HFLlamaForCausalLM
from utils.llm_data import llm_models_root
from utils.util import default_dtype, getSMVersion

import tensorrt_llm
from tensorrt_llm._torch.attention.backends.utils import get_attention_backend
from tensorrt_llm._torch.metadata import KVCacheParams
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_llama import (
    Llama4ForConditionalGeneration, LlamaForCausalLM)
from tensorrt_llm._torch.models.modeling_speculative import \
    SpecDecOneEngineForCausalLM
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import KeyType
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    KVCacheManagerV2, _update_kv_cache_draft_token_location)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.speculative.interface import (SpecMetadata,
                                                       SpeculativeDecodingMode)
from tensorrt_llm._torch.speculative.spec_tree_manager import SpecTreeManager
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.inputs.multimodal import (MultimodalParams,
                                            MultimodalRuntimeData)
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig


@pytest.mark.cpu_only
def test_llama4_accepts_attached_embeddings_without_encoder() -> None:
    from _torch.pyexecutor.multimodal_utils import (bare_mm_model,
                                                    validate_mm_request)

    model = bare_mm_model(Llama4ForConditionalGeneration)
    validate_mm_request(model, {"multimodal_embedding": torch.ones(1, 2)})


@pytest.mark.cpu_only
@pytest.mark.parametrize("fp8_qdq,num_tokens,fused", [(False, 8, False),
                                                      (True, 8, True),
                                                      (True, 9, False)])
def test_llama4_min_latency_nope_scaling(fp8_qdq, num_tokens, fused):
    from unittest.mock import Mock

    from tensorrt_llm._torch.models.modeling_llama_min_latency import \
        Llama4MinLatencyAttention

    class CaptureQuery(Llama4MinLatencyAttention):

        def __init__(self):
            torch.nn.Module.__init__(self)
            self.enable_min_latency_qkv = True
            self.enable_fused_gemm_attn_scaling = True
            self.attn_temperature_tuning = True
            self.floor_scale = 8192.0
            self.attn_scale = 0.1
            self.qkv_proj = Mock(has_fp8_qdq=fp8_qdq, side_effect=lambda x: x)
            self.o_proj = lambda x, **kwargs: x

        def split_qkv(self, q, k, v):
            return q, k, v

        def convert_qkv(self, q, k, v):
            return q, k, v

        def forward_impl(self, q, **kwargs):
            return q

    layer = CaptureQuery()
    positions = torch.arange(8192, 8192 + num_tokens)
    hidden = torch.ones(num_tokens, 2, dtype=torch.bfloat16)
    query = layer._forward_nope(positions, hidden, attn_metadata=None)
    if fused:
        layer.qkv_proj.set_position_ids.assert_called_once_with(positions)
        torch.testing.assert_close(query, hidden)
    else:
        torch.testing.assert_close(query,
                                   layer._attention_scaling(hidden, positions))
        layer.qkv_proj.set_position_ids.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("attached", [False, True])
@pytest.mark.parametrize(
    "start,end,selected",
    [
        (2, 7, [1, 2, 3]),  # Cached prefix ends inside the image.
        (0, 5, [0, 1, 2]),  # Chunk ends inside the image.
        (6, 7, []),  # The entire image is cached.
    ])
def test_llama4_image_embeddings_in_prefill(attached, start, end, selected):
    from _torch.pyexecutor.multimodal_utils import bare_mm_model

    model = bare_mm_model(Llama4ForConditionalGeneration,
                          disable_mm_encoder=attached)
    model._mm_token_ids = torch.tensor([7], dtype=torch.int32)
    model.model = torch.nn.Module()
    model.model.embed_tokens = torch.nn.Embedding(8, 2)
    embeddings = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    if attached:
        data = {"multimodal_embedding": embeddings}
    else:
        model.mm_encoder = Mock()
        model.mm_encoder.forward.return_value = [embeddings]
        data = {"image": {}}

    # A tile separator splits the image into two runs of patch tokens.
    prompt = torch.tensor([1, 7, 7, 2, 7, 7, 3], dtype=torch.int32)
    runtime = MultimodalRuntimeData(start, end, (prompt == 7).cumsum(0))
    params = MultimodalParams(multimodal_data=data, multimodal_runtime=runtime)
    ids = prompt[start:end]
    with patch.object(SpecDecOneEngineForCausalLM, "forward") as decoder:
        model.forward(None, input_ids=ids, multimodal_params=[params])

    _, input_ids, _, inputs_embeds = decoder.call_args.args
    if selected:
        expected = model.model.embed_tokens(ids)
        expected[ids == 7] = embeddings[selected]
        torch.testing.assert_close(inputs_embeds, expected, rtol=0, atol=0)
    else:
        assert inputs_embeds is None
        assert torch.equal(input_ids, ids)


LLAMA_3_1_8B_CONFIG = {
    "architectures": ["LlamaForCausalLM"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": 128000,
    "eos_token_id": 128001,
    "hidden_act": "silu",
    "hidden_size": 4096,
    "initializer_range": 0.02,
    "intermediate_size": 14336,
    "max_position_embeddings": 131072,
    "mlp_bias": False,
    "model_type": "llama",
    "num_attention_heads": 32,
    "num_hidden_layers": 32,
    "num_key_value_heads": 8,
    "pretraining_tp": 1,
    "rms_norm_eps": 1e-05,
    "rope_scaling": {
        "factor": 8.0,
        "low_freq_factor": 1.0,
        "high_freq_factor": 4.0,
        "original_max_position_embeddings": 8192,
        "rope_type": "llama3"
    },
    "rope_theta": 500000.0,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.43.0.dev0",
    "use_cache": True,
    "vocab_size": 128256
}


@dataclass(repr=False)
class Scenario:
    backend: str
    use_cuda_graph: bool = False

    def __repr__(self) -> str:
        return f"backend:{self.backend.lower()}-use_cuda_graph:{self.use_cuda_graph}"


def reduce_llama_config(mem_for_full_model: int,
                        config_dict: dict[str, Any],
                        default_num_layers: int = 32):
    _, total_mem = torch.cuda.mem_get_info()
    # scale model down if gpu memory is low
    if total_mem < mem_for_full_model:
        model_fraction = total_mem / mem_for_full_model
        num_layers = int(config_dict["num_hidden_layers"] * model_fraction)
        num_layers = min(num_layers, default_num_layers)
        config_dict["num_hidden_layers"] = num_layers


class TestLlama(unittest.TestCase):

    @parameterized.expand([None, "FP8"])
    def test_llama_sanity(self, quant_algo):
        config_dict = deepcopy(LLAMA_3_1_8B_CONFIG)
        # 8B * sizeof(float16) plus some extra for activations
        mem_for_full_model = (2 + 1) * 8 * 2**(30)
        reduce_llama_config(mem_for_full_model, config_dict)
        if config_dict["num_hidden_layers"] <= 0:
            self.skipTest("Insufficient memory for a single Llama layer")
        llama_config = LlamaConfig.from_dict(config_dict)
        if quant_algo:
            quant_config = QuantConfig(quant_algo=quant_algo)
        else:
            quant_config = None
        if quant_algo == "FP8" and getSMVersion() < 89:
            self.skipTest("This test is not supported in pre-Ada architecture")

        dtype = llama_config.torch_dtype
        device = torch.device('cuda')

        with torch.device(device), default_dtype(dtype):
            model_config = ModelConfig(pretrained_config=llama_config,
                                       quant_config=quant_config)
            llama = LlamaForCausalLM(model_config).to(device)

        input_ids = torch.tensor([100, 200, 300, 100, 200, 100, 400, 500],
                                 dtype=torch.int,
                                 device=device)

        context_sequence_lengths = [3, 2, 1]
        sequence_lengths = context_sequence_lengths + [1, 1]
        past_seen_tokens = [0, 0, 0, 62, 75]
        request_ids = list(range(len(sequence_lengths)))
        token_nums = (torch.tensor(past_seen_tokens) +
                      torch.tensor(sequence_lengths)).tolist()
        prompt_lens = token_nums[:3] + past_seen_tokens[3:]

        num_blocks = 100
        tokens_per_block = 128
        head_dim = llama.config.hidden_size // llama.config.num_attention_heads
        num_layers = llama.config.num_hidden_layers
        num_kv_heads = llama.config.num_key_value_heads
        max_seq_len = num_blocks * tokens_per_block
        batch_size = len(context_sequence_lengths) + 2

        if dtype == torch.half:
            kv_cache_dtype = tensorrt_llm.bindings.DataType.HALF
        elif dtype == torch.bfloat16:
            kv_cache_dtype = tensorrt_llm.bindings.DataType.BF16
        else:
            raise ValueError("Invalid dtype")

        mapping = Mapping(world_size=1, tp_size=1, rank=0)
        kv_cache_config = KvCacheConfig(max_tokens=num_blocks *
                                        tokens_per_block)
        kv_cache_manager = KVCacheManagerV2(
            kv_cache_config,
            tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            tokens_per_block=tokens_per_block,
            max_seq_len=max_seq_len,
            max_batch_size=batch_size,
            mapping=mapping,
            dtype=kv_cache_dtype,
        )
        kv_cache_manager.add_dummy_requests(request_ids, token_nums)

        metadata_cls = get_attention_backend(model_config.attn_backend).Metadata
        attn_metadata = metadata_cls(
            seq_lens=torch.tensor(sequence_lengths, dtype=torch.int),
            num_contexts=len(context_sequence_lengths),
            kv_cache_params=KVCacheParams(
                use_cache=True,
                num_cached_tokens_per_seq=past_seen_tokens,
            ),
            kv_cache_manager=kv_cache_manager,
            request_ids=request_ids,
            prompt_lens=prompt_lens,
            max_num_requests=len(context_sequence_lengths) + 2,
            max_num_tokens=8192,
        )

        position_ids = []
        for i, tokens in enumerate(past_seen_tokens):
            seq_len = context_sequence_lengths[i] if i < len(
                context_sequence_lengths) else 1
            position_id = torch.arange(tokens,
                                       tokens + seq_len,
                                       device=input_ids.device)
            position_ids.append(position_id)

        position_ids = torch.cat(position_ids).unsqueeze(0)

        with torch.inference_mode():
            attn_metadata.prepare()
            logits = llama.forward(input_ids=input_ids,
                                   position_ids=position_ids,
                                   attn_metadata=attn_metadata)

        self.assertEqual(len(past_seen_tokens), logits.shape[0])

        with torch.inference_mode():
            attn_metadata.prepare()
            logits = llama.forward(input_ids=input_ids,
                                   position_ids=position_ids,
                                   attn_metadata=attn_metadata,
                                   return_context_logits=True)
        self.assertEqual(input_ids.shape, logits.shape[:-1])

        kv_cache_manager.shutdown()

    @parameterized.expand([
        Scenario(backend="VANILLA"),
        Scenario(backend="FLASHINFER"),
        Scenario(backend="FLASHINFER", use_cuda_graph=True),
        Scenario(backend="TRTLLM"),
        Scenario(backend="TRTLLM", use_cuda_graph=True),
    ], lambda testcase_func, param_num, param:
                          f"{testcase_func.__name__}[{param.args[0]}]")
    @torch.no_grad()
    def test_llama_allclose_to_hf(self, scenario: Scenario) -> None:
        """
        Compare output to HF
        """
        backend = scenario.backend
        metadata_cls = get_attention_backend(backend).Metadata

        torch.random.manual_seed(0)
        config_dict = deepcopy(LLAMA_3_1_8B_CONFIG)
        # 8B * sizeof(float16) plus some extra for activations
        # times 2, since we'll need 2 of these
        mem_for_full_model = (2 + 1) * 8 * 2**(30) * 4
        reduce_llama_config(mem_for_full_model, config_dict)
        if config_dict["num_hidden_layers"] <= 0:
            self.skipTest("Insufficient memory for a single Llama layer")
        llama_config = LlamaConfig.from_dict(config_dict)
        dtype = llama_config.torch_dtype
        device = torch.device('cuda')

        with torch.device(device), default_dtype(dtype):
            hf_llama = HFLlamaForCausalLM(llama_config).eval()

            model_config = ModelConfig(pretrained_config=llama_config,
                                       attn_backend=backend)

            llama = LlamaForCausalLM(model_config).to(dtype).to(device)
            llama.load_weights(hf_llama.state_dict())
            llama.post_load_weights()

        num_blocks = 1
        tokens_per_block = 128
        head_dim = llama.config.hidden_size // llama.config.num_attention_heads
        num_layers = llama.config.num_hidden_layers
        num_kv_heads = llama.config.num_key_value_heads
        max_seq_len = num_blocks * tokens_per_block
        batch_size = 1

        if dtype == torch.half:
            kv_cache_dtype = tensorrt_llm.bindings.DataType.HALF
        elif dtype == torch.bfloat16:
            kv_cache_dtype = tensorrt_llm.bindings.DataType.BF16
        else:
            raise ValueError("Invalid dtype")

        mapping = Mapping(world_size=1, tp_size=1, rank=0)
        kv_cache_config = KvCacheConfig(max_tokens=num_blocks *
                                        tokens_per_block)
        kv_cache_manager = KVCacheManagerV2(
            kv_cache_config,
            tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            tokens_per_block=tokens_per_block,
            max_seq_len=max_seq_len,
            max_batch_size=batch_size,
            mapping=mapping,
            dtype=kv_cache_dtype,
        )

        # context
        input_ids = torch.tensor([100, 200, 300, 100, 200, 100, 400, 500],
                                 dtype=torch.int,
                                 device=device)

        num_cached_tokens_per_seq = [0]
        request_ids = [1]
        token_nums = [input_ids.size(-1)]
        prompt_lens = [input_ids.size(-1)]
        kv_cache_manager.add_dummy_requests(request_ids, token_nums)

        attn_metadata = metadata_cls(
            seq_lens=torch.tensor([input_ids.size(-1)], dtype=torch.int),
            num_contexts=1,
            kv_cache_params=KVCacheParams(
                use_cache=True,
                num_cached_tokens_per_seq=num_cached_tokens_per_seq,
            ),
            max_num_requests=1,
            max_num_tokens=8192,
            kv_cache_manager=kv_cache_manager,
            request_ids=request_ids,
            prompt_lens=prompt_lens,
        )

        # Note: no CUDA graphs for prefill, the graph runner is built for
        # decoding only.
        position_ids = [torch.arange(0, input_ids.size(-1))]
        position_ids = torch.cat(position_ids).unsqueeze(0).cuda()
        with torch.inference_mode():
            attn_metadata.prepare()
            logits = llama.forward(input_ids=input_ids,
                                   position_ids=position_ids,
                                   attn_metadata=attn_metadata)
            ref = hf_llama.forward(input_ids=input_ids.unsqueeze(0),
                                   position_ids=position_ids,
                                   use_cache=True)

        torch.testing.assert_close(logits,
                                   ref.logits[:, -1].float(),
                                   atol=0.4,
                                   rtol=0.4)

        # gen
        gen_input_ids = torch.tensor([600], dtype=torch.int, device=device)

        num_cached_tokens_per_seq = [input_ids.size(-1)]

        attn_metadata = metadata_cls(
            seq_lens=torch.tensor([gen_input_ids.size(-1)], dtype=torch.int),
            num_contexts=0,
            kv_cache_params=KVCacheParams(
                use_cache=True,
                num_cached_tokens_per_seq=num_cached_tokens_per_seq,
            ),
            max_num_requests=1,
            max_num_tokens=8192,
            kv_cache_manager=kv_cache_manager,
            request_ids=request_ids,
            prompt_lens=prompt_lens,
        )

        gen_position_ids = [
            torch.arange(input_ids.size(-1),
                         input_ids.size(-1) + gen_input_ids.size(-1))
        ]
        gen_position_ids = torch.cat(gen_position_ids).unsqueeze(0).cuda()

        graph_runner = create_mock_cuda_graph_runner(
            1) if scenario.use_cuda_graph else None

        def run_forward(input_ids, position_ids, attn_metadata):
            attn_metadata.prepare()
            if not scenario.use_cuda_graph:
                return llama.forward(input_ids=input_ids,
                                     position_ids=position_ids,
                                     attn_metadata=attn_metadata)
            else:
                inputs = {
                    "input_ids": input_ids,
                    "position_ids": position_ids,
                    "attn_metadata": attn_metadata,
                }
                key = KeyType(batch_size=1, draft_len=0)
                graph_runner.capture(key,
                                     lambda inputs: llama.forward(**inputs),
                                     inputs)
                for _ in range(2):
                    # Run it twice. This helps us catch problems if buffers are accidentally reallocated
                    # in prepare().
                    attn_metadata.prepare()
                    logits = graph_runner.replay(key, inputs)
                return logits

        if scenario.use_cuda_graph:
            attn_metadata = attn_metadata.create_cuda_graph_metadata(1)

        with torch.inference_mode():
            logits = run_forward(input_ids=gen_input_ids,
                                 position_ids=gen_position_ids,
                                 attn_metadata=attn_metadata)
            ref = hf_llama.forward(input_ids=gen_input_ids.unsqueeze(0),
                                   position_ids=gen_position_ids,
                                   past_key_values=ref.past_key_values,
                                   use_cache=True)

        torch.testing.assert_close(logits,
                                   ref.logits[:, -1].float(),
                                   atol=0.4,
                                   rtol=0.4)
        if graph_runner is not None:
            graph_runner.clear()
        kv_cache_manager.shutdown()

    @torch.no_grad()
    def test_llama_verification_with_kv_cache_relocation(self) -> None:
        """
        Verify the output of the model with kv cache relocation
        """
        backend = "TRTLLM"
        metadata_cls = get_attention_backend(backend).Metadata

        config_dict = deepcopy(LLAMA_3_1_8B_CONFIG)

        llama_config = LlamaConfig.from_dict(config_dict)
        dtype = llama_config.torch_dtype
        device = torch.device('cuda')

        with torch.device(device), default_dtype(dtype):
            models_path = llm_models_root()
            model_dir = f"{models_path}/llama-3.1-model/Llama-3.1-8B-Instruct"

            hf_llama = HFLlamaForCausalLM.from_pretrained(
                model_dir,
                torch_dtype=torch.bfloat16,
                device_map="cuda",
            ).eval()

            model_config = ModelConfig(pretrained_config=llama_config,
                                       attn_backend=backend)

            llama = LlamaForCausalLM(model_config).to(dtype).to(device)
            llama.load_weights(hf_llama.state_dict())

        num_blocks = 2
        tokens_per_block = 32
        head_dim = llama.config.hidden_size // llama.config.num_attention_heads
        num_layers = llama.config.num_hidden_layers
        num_kv_heads = llama.config.num_key_value_heads
        num_heads_per_kv = llama.config.num_attention_heads // num_kv_heads
        max_seq_len = num_blocks * tokens_per_block
        batch_size = 1

        if dtype == torch.half:
            kv_cache_dtype = tensorrt_llm.bindings.DataType.HALF
        elif dtype == torch.bfloat16:
            kv_cache_dtype = tensorrt_llm.bindings.DataType.BF16
        else:
            raise ValueError("Invalid dtype")
        kv_cache_dtype_byte_size = 2

        mapping = Mapping(world_size=1, tp_size=1, rank=0)
        kv_cache_config = KvCacheConfig(max_tokens=num_blocks *
                                        tokens_per_block)
        kv_cache_manager = KVCacheManagerV2(
            kv_cache_config,
            tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            tokens_per_block=tokens_per_block,
            max_seq_len=max_seq_len,
            max_batch_size=batch_size,
            mapping=mapping,
            dtype=kv_cache_dtype,
        )

        # context
        input_ids = torch.tensor([
            128000, 32, 6369, 1990, 264, 22999, 1217, 323, 459, 21075, 11478,
            18328, 13, 578, 18328, 6835, 11190, 11, 11944, 11, 323, 48887,
            11503, 311, 279, 1217, 596, 4860, 13, 14194, 25, 22691, 36660, 3931,
            2891, 25
        ],
                                 dtype=torch.int,
                                 device=device)

        num_cached_tokens_per_seq = [0]
        request_ids = [900]
        token_nums = [input_ids.size(-1)]
        prompt_lens = [input_ids.size(-1)]
        requests = kv_cache_manager.add_dummy_requests(request_ids, token_nums)
        request = requests[0]

        attn_metadata = metadata_cls(
            seq_lens=torch.tensor([input_ids.size(-1)], dtype=torch.int),
            num_contexts=1,
            kv_cache_params=KVCacheParams(
                use_cache=True,
                num_cached_tokens_per_seq=num_cached_tokens_per_seq,
            ),
            max_num_requests=1,
            max_num_tokens=8192,
            kv_cache_manager=kv_cache_manager,
            request_ids=request_ids,
            prompt_lens=prompt_lens,
            max_num_heads_per_kv=num_heads_per_kv,
        )

        position_ids = [torch.arange(0, input_ids.size(-1))]
        position_ids = torch.cat(position_ids).unsqueeze(0).cuda()
        with torch.inference_mode():
            attn_metadata.prepare()
            logits = llama.forward(input_ids=input_ids,
                                   position_ids=position_ids,
                                   attn_metadata=attn_metadata)

        def run_forward(input_ids, position_ids, attn_metadata):
            return llama.forward(input_ids=input_ids,
                                 position_ids=position_ids,
                                 attn_metadata=attn_metadata,
                                 return_context_logits=True)

        # prepare for the first generation
        gen_input_ids_0 = torch.tensor([
            22691, 11, 0, 13, 15592, 323, 315, 12, 311, 362, 220, 32, 362, 426,
            330, 358, 362, 358, 358, 362, 32, 0, 13, 32, 6369
        ],
                                       dtype=torch.int,
                                       device=device)
        spec_decoding_position_offsets = torch.tensor([
            0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
            2, 3
        ],
                                                      dtype=torch.int,
                                                      device=device)
        spec_decoding_packed_mask = torch.tensor(
            [
                1, 3, 5, 9, 17, 33, 65, 129, 257, 513, 1025, 2051, 4099, 8195,
                16387, 32771, 65541, 131077, 262153, 524297, 1048593, 2097169,
                4194321, 8388641, 16842757
            ],
            dtype=torch.int,
            device=device).unsqueeze(0).unsqueeze(2)

        num_cached_tokens_per_seq = [input_ids.size(-1)]
        is_spec_decoding_enabled = True
        use_spec_decoding = True
        is_spec_dec_tree = True
        is_spec_dec_dynamic_tree = True
        max_total_draft_tokens = gen_input_ids_0.size(-1) - 1

        spec_tree_mgr = SpecTreeManager(
            max_num_requests=1,
            max_total_draft_tokens=max_total_draft_tokens,
            max_draft_len=max_total_draft_tokens,
            dynamic_tree_max_topK=10,
        )
        # Populate with test data
        spec_tree_mgr.spec_dec_position_offsets[:1, :].copy_(
            spec_decoding_position_offsets.unsqueeze(0))
        spec_tree_mgr.spec_dec_packed_mask[:1, :, :].copy_(
            spec_decoding_packed_mask)

        attn_metadata_gen_phase_0 = metadata_cls(
            seq_lens=torch.tensor([gen_input_ids_0.size(-1)], dtype=torch.int),
            num_contexts=0,
            kv_cache_params=KVCacheParams(
                use_cache=True,
                num_cached_tokens_per_seq=num_cached_tokens_per_seq,
            ),
            max_num_requests=1,
            max_num_tokens=8192,
            kv_cache_manager=kv_cache_manager,
            request_ids=request_ids,
            prompt_lens=prompt_lens,
            is_spec_decoding_enabled=is_spec_decoding_enabled,
            use_spec_decoding=use_spec_decoding,
            is_spec_dec_tree=is_spec_dec_tree,
            is_spec_dec_dynamic_tree=is_spec_dec_dynamic_tree,
            max_num_heads_per_kv=num_heads_per_kv,
        )
        cache = kv_cache_manager.kv_cache_map[request.py_request_id]
        assert cache.resize(input_ids.size(-1) + gen_input_ids_0.size(-1))
        attn_metadata_gen_phase_0.prepare()
        attn_metadata_gen_phase_0.update_spec_dec_param(
            batch_size=batch_size,
            is_spec_decoding_enabled=is_spec_decoding_enabled,
            is_spec_dec_dynamic_tree=is_spec_dec_dynamic_tree,
            is_spec_dec_tree=is_spec_dec_tree,
            max_draft_len=max_total_draft_tokens,
            max_total_draft_tokens=max_total_draft_tokens,
            spec_tree_manager=spec_tree_mgr,
        )

        gen_position_ids_0 = [
            torch.full((gen_input_ids_0.size(-1), ),
                       input_ids.size(-1),
                       dtype=torch.int64)
        ]
        gen_position_ids_0 = torch.cat(gen_position_ids_0).unsqueeze(0).cuda()

        with torch.inference_mode():
            gen_logits_0 = run_forward(input_ids=gen_input_ids_0,
                                       position_ids=gen_position_ids_0,
                                       attn_metadata=attn_metadata_gen_phase_0)

            request.py_num_accepted_draft_tokens = 1
            request.py_num_accepted_draft_tokens_indices = [1]
            request.py_rewind_len = gen_input_ids_0.size(
                -1) - request.py_num_accepted_draft_tokens - 1
            request.state = LlmRequestState.GENERATION_IN_PROGRESS
            scheduled_requests = ScheduledRequests()
            scheduled_requests.generation_requests = [request]
            kv_cache_manager.max_draft_len = gen_input_ids_0.size(-1) - 1
            _update_kv_cache_draft_token_location(kv_cache_manager,
                                                  scheduled_requests,
                                                  attn_metadata_gen_phase_0,
                                                  kv_cache_dtype_byte_size)
            if request.py_rewind_len > 0:
                assert cache.resize(cache.capacity - request.py_rewind_len)
        torch.cuda.synchronize()

        # prepare for the second generation
        gen_input_ids_1 = torch.tensor([2650, 649],
                                       dtype=torch.int,
                                       device=device)

        num_cached_tokens_per_seq_1 = [
            input_ids.size(-1) + request.py_num_accepted_draft_tokens + 1
        ]
        attn_metadata_gen_phase_0.seq_lens = torch.tensor(
            [gen_input_ids_1.size(-1)], dtype=torch.int)
        attn_metadata_gen_phase_0.kv_cache_params.num_cached_tokens_per_seq = num_cached_tokens_per_seq_1

        attn_metadata_gen_phase_0.spec_decoding_position_offsets = None
        attn_metadata_gen_phase_0.spec_decoding_packed_mask = None
        attn_metadata_gen_phase_0.spec_decoding_generation_lengths = None
        assert cache.resize(num_cached_tokens_per_seq_1[0] +
                            gen_input_ids_1.size(-1))
        attn_metadata_gen_phase_0.prepare()
        is_tree_phase1 = is_spec_dec_tree if get_sm_version() < 100 else False
        spec_tree_mgr_phase1 = None
        spec_metadata_phase1 = None
        if is_tree_phase1:
            max_draft_1 = gen_input_ids_1.size(-1) - 1
            spec_tree_mgr_phase1 = SpecTreeManager(
                max_num_requests=1,
                max_total_draft_tokens=max_draft_1,
                max_draft_len=max_draft_1,
                dynamic_tree_max_topK=10,
            )
            spec_metadata_phase1 = SpecMetadata(
                max_num_requests=1,
                max_draft_len=max_draft_1,
                max_total_draft_tokens=max_draft_1,
                spec_dec_mode=SpeculativeDecodingMode.EAGLE3_ONE_MODEL,
            )
        attn_metadata_gen_phase_0.update_spec_dec_param(
            batch_size=batch_size,
            is_spec_decoding_enabled=is_spec_decoding_enabled,
            is_spec_dec_tree=is_tree_phase1,
            is_spec_dec_dynamic_tree=is_tree_phase1,
            max_draft_len=gen_input_ids_1.size(-1) - 1,
            max_total_draft_tokens=gen_input_ids_1.size(-1) - 1,
            spec_metadata=spec_metadata_phase1,
            spec_tree_manager=spec_tree_mgr_phase1)

        gen_position_ids_1 = [
            torch.full(
                (gen_input_ids_1.size(-1), ),
                input_ids.size(-1) + request.py_num_accepted_draft_tokens + 1,
                dtype=torch.int64)
        ]
        gen_position_ids_1 = torch.cat(gen_position_ids_1).unsqueeze(0).cuda()

        with torch.inference_mode():
            gen_logits_1 = run_forward(input_ids=gen_input_ids_1,
                                       position_ids=gen_position_ids_1,
                                       attn_metadata=attn_metadata_gen_phase_0)

        torch.cuda.synchronize()

        # prepare for the reference generation
        gen_input_ids_ref = torch.tensor([22691, 0, 2650, 649],
                                         dtype=torch.int,
                                         device=device)
        num_cached_tokens_per_seq_ref = [input_ids.size(-1)]

        attn_metadata_ref = metadata_cls(
            seq_lens=torch.tensor([gen_input_ids_ref.size(-1)],
                                  dtype=torch.int),
            num_contexts=0,
            kv_cache_params=KVCacheParams(
                use_cache=True,
                num_cached_tokens_per_seq=num_cached_tokens_per_seq_ref,
            ),
            max_num_requests=1,
            max_num_tokens=8192,
            kv_cache_manager=kv_cache_manager,
            request_ids=request_ids,
            prompt_lens=prompt_lens,
            is_spec_decoding_enabled=is_spec_decoding_enabled,
            use_spec_decoding=use_spec_decoding,
            is_spec_dec_tree=is_spec_dec_tree,
            is_spec_dec_dynamic_tree=False,
            max_num_heads_per_kv=num_heads_per_kv,
        )

        attn_metadata_ref.spec_decoding_position_offsets = None
        attn_metadata_ref.spec_decoding_packed_mask = None
        attn_metadata_ref.spec_decoding_generation_lengths = None
        attn_metadata_ref.prepare()
        is_tree_ref = is_spec_dec_tree if get_sm_version() < 100 else False
        spec_tree_mgr_ref = None
        spec_metadata_ref = None
        if is_tree_ref:
            max_draft_ref = gen_input_ids_ref.size(-1) - 1
            spec_tree_mgr_ref = SpecTreeManager(
                max_num_requests=1,
                max_total_draft_tokens=max_draft_ref,
                max_draft_len=max_draft_ref,
                dynamic_tree_max_topK=10,
            )
            spec_metadata_ref = SpecMetadata(
                max_num_requests=1,
                max_draft_len=max_draft_ref,
                max_total_draft_tokens=max_draft_ref,
                spec_dec_mode=SpeculativeDecodingMode.EAGLE3_ONE_MODEL,
            )
        attn_metadata_ref.update_spec_dec_param(
            batch_size=batch_size,
            is_spec_decoding_enabled=is_spec_decoding_enabled,
            is_spec_dec_tree=is_tree_ref,
            is_spec_dec_dynamic_tree=is_tree_ref,
            max_draft_len=gen_input_ids_ref.size(-1) - 1,
            max_total_draft_tokens=gen_input_ids_ref.size(-1) - 1,
            spec_metadata=spec_metadata_ref,
            spec_tree_manager=spec_tree_mgr_ref)

        gen_position_ids_ref = [
            torch.full((gen_input_ids_ref.size(-1), ),
                       input_ids.size(-1),
                       dtype=torch.int64)
        ]
        gen_position_ids_ref = torch.cat(gen_position_ids_ref).unsqueeze(
            0).cuda()

        with torch.inference_mode():
            gen_logits_ref = run_forward(input_ids=gen_input_ids_ref,
                                         position_ids=gen_position_ids_ref,
                                         attn_metadata=attn_metadata_ref)

        torch.cuda.synchronize()
        torch.testing.assert_close(gen_logits_1[0, :],
                                   gen_logits_ref[2, :],
                                   atol=1.0,
                                   rtol=1.0)
        torch.testing.assert_close(gen_logits_1[1, :],
                                   gen_logits_ref[3, :],
                                   atol=1.0,
                                   rtol=1.0)

        token_id_ref = torch.argmax(gen_logits_ref[3, :], dim=-1)
        token_id_gen = torch.argmax(gen_logits_1[1, :], dim=-1)
        assert token_id_ref == token_id_gen, "Greedy sampling token id not match"

        kv_cache_manager.shutdown()
