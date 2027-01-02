# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CPU-only schema generation, validation, and documentation asset checks."""

import ast
import copy
import importlib.util
import json
import runpy
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import yaml
from jsonschema import Draft202012Validator
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, create_model

pytestmark = pytest.mark.cpu_only
_REPO_ROOT = Path(__file__).resolve().parents[3]
generator = SimpleNamespace(
    **runpy.run_path(str(_REPO_ROOT / "scripts/generate_trtllm_serve_schemas.py"))
)


@pytest.fixture(scope="module")
def schemas(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict]:
    from tensorrt_llm.version import __version__

    paths = generator.write_schemas(tmp_path_factory.mktemp("schemas"))
    result = {path.name: json.loads(path.read_text()) for path in paths}
    for name, schema in result.items():
        Draft202012Validator.check_schema(schema)
        assert schema["$id"].endswith(f"/{__version__}/_static/schemas/{name}")
        assert schema["title"].startswith(f"TensorRT-LLM {__version__} ")
    return result


def _turboquant_cold_pages(**options: object) -> dict:
    return {
        "kv_cache_compression_config": {
            "algorithm": "quantization_for_cold_page",
            "quant": "turboquant",
            **options,
        }
    }


def _nvfp4_cold_pages(**options: object) -> dict:
    return {"kv_cache_compression_config": {"algorithm": "quantization_for_cold_page", **options}}


# (config, valid) pairs that the runtime model accepts or rejects for its cross-field rule: the
# options of the format not selected.
_COLD_PAGE_FORMAT_CASES = [
    (_turboquant_cold_pages(turboquant_bits=3, turboquant_seed=7), True),
    (_turboquant_cold_pages(nvfp4_residual_dim=0), False),
    (_turboquant_cold_pages(scale_checkpoint_path="/ckpt"), False),
    (_nvfp4_cold_pages(quant="nvfp4", nvfp4_residual_dim=0, scale_checkpoint_path="/ckpt"), True),
    (_nvfp4_cold_pages(quant="nvfp4", turboquant_bits=4), False),
    (_nvfp4_cold_pages(turboquant_seed=1), False),  # quant defaults to nvfp4
]


@pytest.mark.parametrize(
    ("filename", "config", "valid"),
    [
        (generator.SERVE_SCHEMA, {}, True),
        (generator.SERVE_SCHEMA, {"executor_runtime_config": {"rank0_io_gate_ms": 12}}, True),
        (
            generator.DISAGG_SCHEMA,
            {
                "generation_servers": {
                    "executor_runtime_config": {
                        "stagger_stream_interval": True,
                        "stage_responses": True,
                        "rank0_io_gate_ms": 12,
                        "packed_postproc": True,
                    }
                }
            },
            True,
        ),
        (generator.SERVE_SCHEMA, {"executor_runtime_config": {"rank0_io_gate_ms": 31}}, False),
        (generator.SERVE_SCHEMA, {"executor_runtime_config": {"packed_postproc": "on"}}, False),
        (generator.SERVE_SCHEMA, {"max_batch_size": 8}, True),
        (generator.SERVE_SCHEMA, {"max_batch_szie": 8}, False),
        (generator.SERVE_SCHEMA, {"max_batch_size": "eight"}, False),
        (
            generator.SERVE_SCHEMA,
            {"kv_cache_config": {"mamba_state_config": {"kda_2fp4_replay": True}}},
            True,
        ),
        (
            generator.SERVE_SCHEMA,
            {"kv_cache_config": {"mamba_state_config": {"kda_2fp4_replai": True}}},
            False,
        ),
        (
            generator.SERVE_SCHEMA,
            {
                "kv_cache_config": {
                    "use_kv_cache_manager_v2": False,
                    "mamba_state_config": {"kda_2fp4_replay": True},
                }
            },
            False,
        ),
        (
            generator.SERVE_SCHEMA,
            {
                "kv_cache_config": {
                    "enable_kv_pool_rebalance": True,
                    "mamba_state_config": {"kda_2fp4_replay": True},
                }
            },
            False,
        ),
        (
            generator.DISAGG_SCHEMA,
            {
                "generation_servers": {
                    "kv_cache_config": {
                        "use_kv_cache_manager_v2": False,
                        "mamba_state_config": {"kda_2fp4_replay": True},
                    }
                }
            },
            False,
        ),
        (generator.SERVE_SCHEMA, {"kv_cache_config": {"disk_io_threads": -1}}, False),
        (generator.SERVE_SCHEMA, {"kv_cache_config": {"disk_io_threads": 257}}, False),
        (generator.SERVE_SCHEMA, {"kv_cache_config": {"disk_write_through": "yes"}}, False),
        (
            generator.SERVE_SCHEMA,
            {
                "kv_cache_config": {
                    "disk_cache_size": 1 << 30,
                    "disk_cache_path": "/tmp",
                    "disk_io_threads": 16,
                    "disk_keep_copy_after_restore": True,
                    "disk_write_through": True,
                }
            },
            True,
        ),
        (generator.SERVE_SCHEMA, {"moe_config": {"backend": "CUTLASS"}}, True),
        (
            generator.SERVE_SCHEMA,
            {"attention_dp_config": {"enable_cuda_graph_bucket_routing": True}},
            True,
        ),
        (
            generator.DISAGG_SCHEMA,
            {"attention_dp_config": {"enable_cuda_graph_bucket_routing": False}},
            True,
        ),
        (
            generator.SERVE_SCHEMA,
            {"attention_dp_config": {"enable_cuda_graph_bucket_routing": "yes"}},
            False,
        ),
        (generator.SERVE_SCHEMA, {"moe_config": {"backend_typo": "CUTLASS"}}, False),
        (generator.SERVE_SCHEMA, {"moe_config": {"backend": "not-a-backend"}}, False),
        (generator.SERVE_SCHEMA, {"moe_config": {"load_balancer": "eplb.yaml"}}, True),
        (generator.SERVE_SCHEMA, {"backend": "pytorch"}, True),
        (generator.SERVE_SCHEMA, {"backend": "_autodeploy"}, False),
        (
            generator.SERVE_SCHEMA,
            {"hf_revision": "main", "allow_request_chat_template": True},
            True,
        ),
        (
            generator.SERVE_SCHEMA,
            {"disagg_cluster": {"cluster_uri": "etcd://localhost:2379"}},
            True,
        ),
        (generator.SERVE_SCHEMA, {"disagg_cluster": {"cluster_name": "missing-uri"}}, False),
        (
            generator.SERVE_SCHEMA,
            {"disagg_cluster": {"cluster_uri": "etcd://localhost:2379", "cluster_nmae": "bad"}},
            False,
        ),
        (
            generator.SERVE_SCHEMA,
            {
                "disagg_cluster": {
                    "cluster_uri": "etcd://localhost:2379",
                    "user": "u",
                    "password": "p",
                    "ca_cert": "/ca.pem",
                    "cert_key": "/key.pem",
                    "cert_cert": "/cert.pem",
                    "record_auth_key": "secret",
                }
            },
            True,
        ),
        (generator.SERVE_SCHEMA, {"env_overrides": {"FLAG": 1, "OTHER": True}}, True),
        (generator.SERVE_SCHEMA, {"telemetry_config": {"disabled": True}}, True),
        (generator.SERVE_SCHEMA, {"multimodal_config": None}, True),
        (
            generator.SERVE_SCHEMA,
            {"multimodal_config": {"vision_gpu_normalize": True}},
            True,
        ),
        (
            generator.DISAGG_SCHEMA,
            {"multimodal_config": {"vision_gpu_normalize": False}},
            True,
        ),
        (
            generator.SERVE_SCHEMA,
            {"multimodal_config": {"vision_gpu_normalize": "invalid"}},
            False,
        ),
        (
            generator.SERVE_SCHEMA,
            {"multimodal_config": {"vision_gpu_normalize": 1}},
            False,
        ),
        (
            generator.DISAGG_SCHEMA,
            {"multimodal_config": {"vision_gpu_normalize": None}},
            False,
        ),
        (
            generator.SERVE_SCHEMA,
            {"multimodal_config": {"encoder_cuda_graph": {"vision": {"max_batch_size": 8}}}},
            True,
        ),
        (
            generator.SERVE_SCHEMA,
            {"multimodal_config": {"encoder_cuda_graph": {"vision": {"max_batch_size": 0}}}},
            False,
        ),
        (
            generator.DISAGG_SCHEMA,
            {
                "multimodal_config": {
                    "encoder_cuda_graph": {"audio": {"max_batch_size": 4, "max_num_tokens": 2048}}
                }
            },
            True,
        ),
        (
            generator.SERVE_SCHEMA,
            {"multimodal_config": {"encoder_cuda_graph": {"vision": {"buckets": [[256, 1]]}}}},
            True,
        ),
        (
            generator.SERVE_SCHEMA,
            {
                "multimodal_config": {
                    "encoder_cuda_graph": {"vision": {"max_batch_size": 8, "max_num_tokens": 0}}
                }
            },
            False,
        ),
        (
            generator.SERVE_SCHEMA,
            {"tensor_parallel_size": 2, "multimodal_config": {"encoder_data_parallel_size": 2}},
            True,
        ),
        (
            generator.SERVE_SCHEMA,
            {"multimodal_config": {"encoder_data_parallel_size": 0}},
            False,
        ),
        (generator.SERVE_SCHEMA, {"num_serve_frontends": 0}, False),
        (generator.SERVE_SCHEMA, {"cuda_graph_config": {}}, True),
        (generator.SERVE_SCHEMA, {"cuda_graph_config": {"batch_sizes": [1, 2, 4]}}, True),
        (
            generator.SERVE_SCHEMA,
            {"cuda_graph_config": {"mode": "encode", "multi_item_seq_lens": [[]]}},
            False,
        ),
        (
            generator.SERVE_SCHEMA,
            {
                "kv_cache_config": {
                    "dtype": "mixed_nvfp4_fp8",
                    "mixed_precision_first_n": 1,
                    "mixed_precision_last_n": 65,
                }
            },
            True,
        ),
        (
            generator.SERVE_SCHEMA,
            {
                "kv_cache_config": {
                    "dtype": "mixed_nvfp4_bfloat16",
                    "mixed_precision_first_n": 255,
                    "mixed_precision_last_n": 0,
                }
            },
            True,
        ),
        (generator.SERVE_SCHEMA, {"kv_cache_config": {"mixed_precision_first_n": -1}}, False),
        (generator.SERVE_SCHEMA, {"kv_cache_config": {"mixed_precision_last_n": -1}}, False),
        (generator.SERVE_SCHEMA, {"kv_cache_config": {"mixed_precision_config": {}}}, False),
        (generator.SERVE_SCHEMA, {"kv_cache_config": {"enable_mix_precision": "nvfp4"}}, False),
        (generator.SERVE_SCHEMA, {"checkpoint_loader": {}}, False),
        (generator.SERVE_SCHEMA, {"tokenizer": 42}, False),
        (generator.SERVE_SCHEMA, {"checkpoint_io_policy": "rank_striped_read_ahead"}, True),
        (generator.SERVE_SCHEMA, {"checkpoint_io_policy": "model_streamer"}, True),
        (generator.SERVE_SCHEMA, {"checkpoint_io_policy": "unknown"}, False),
        (
            generator.SERVE_SCHEMA,
            {"dwdp_config": {"num_experts_per_worker": 0, "num_prefetch_experts": 0}},
            True,
        ),
        (generator.SERVE_SCHEMA, {"dwdp_config": {"num_experts_per_worker": -1}}, False),
        (generator.SERVE_SCHEMA, {"dwdp_config": {"num_prefetch_experts": -1}}, False),
        (generator.SERVE_SCHEMA, {"gen_prompt_tail_tokens": 256}, True),
        (generator.SERVE_SCHEMA, {"gen_prompt_tail_tokens": 255}, False),
        (generator.DISAGG_SCHEMA, {"generation_servers": {"gen_prompt_tail_tokens": 255}}, False),
        (
            generator.SERVE_SCHEMA,
            {"prompt_token_cache_config": {"path": "/dev/shm/ptc", "max_bytes": 1 << 30}},
            True,
        ),
        (generator.SERVE_SCHEMA, {"prompt_token_cache_config": {"path": "/dev/shm/ptc"}}, False),
        (
            generator.SERVE_SCHEMA,
            {"prompt_token_cache_config": {"path": "/dev/shm/ptc", "max_bytes": 0}},
            False,
        ),
        (
            generator.SERVE_SCHEMA,
            {"attention_dp_config": {"kv_cache_routing_new_conv_placement": "least_prefill"}},
            True,
        ),
        (
            generator.SERVE_SCHEMA,
            {"attention_dp_config": {"kv_cache_routing_new_conv_placement": "least_cost"}},
            False,
        ),
        (
            generator.SERVE_SCHEMA,
            {
                "sparse_attention_config": {
                    "algorithm": "csa2",
                    "use_cute_dsl_paged_mqa_logits": True,
                }
            },
            True,
        ),
        # CSA2 takes its indexer geometry from the checkpoint and has no deterministic GVR Top-K.
        (
            generator.SERVE_SCHEMA,
            {"sparse_attention_config": {"algorithm": "csa2", "index_topk": 1024}},
            False,
        ),
        (
            generator.SERVE_SCHEMA,
            {"sparse_attention_config": {"algorithm": "csa2", "gvr_deterministic_topk": True}},
            False,
        ),
        (generator.SERVE_SCHEMA, _turboquant_cold_pages(turboquant_bits=2), True),
        # model_dump() writes the float field as 4.0.
        (generator.DISAGG_SCHEMA, _turboquant_cold_pages(turboquant_bits=4.0), True),
        (generator.SERVE_SCHEMA, _turboquant_cold_pages(turboquant_bits=2.5), True),
        (generator.SERVE_SCHEMA, _turboquant_cold_pages(turboquant_bits=3.75), False),
        (
            generator.DISAGG_SCHEMA,
            _turboquant_cold_pages(turboquant_bits=3, turboquant_seed=7),
            True,
        ),
        (generator.SERVE_SCHEMA, _turboquant_cold_pages(turboquant_bits=5), False),
        (generator.SERVE_SCHEMA, _turboquant_cold_pages(turboquant_bits="4"), False),
        (generator.SERVE_SCHEMA, _turboquant_cold_pages(turboquant_mode="prod"), False),
        (generator.SERVE_SCHEMA, _turboquant_cold_pages(turboquant_seed=-1), False),
        # Cross-field rules of ColdPageQuantizationCompressionConfig, in both serving schemas.
        *(
            (filename, config, valid)
            for filename in (generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA)
            for config, valid in _COLD_PAGE_FORMAT_CASES
        ),
        (generator.DISAGG_SCHEMA, {"backend": "pytorch"}, True),
        (generator.DISAGG_SCHEMA, {"backend": "_autodeploy"}, False),
        (
            generator.SERVE_SCHEMA,
            {
                "cache_transceiver_config": {
                    "nixl_progress_thread_delay_us": None,
                    "nixl_num_workers": None,
                    "enable_nixl_numa_affinity": False,
                }
            },
            True,
        ),
        (
            generator.SERVE_SCHEMA,
            {
                "cache_transceiver_config": {
                    "nixl_progress_thread_delay_us": 0,
                    "nixl_num_workers": 2,
                    "enable_nixl_numa_affinity": False,
                }
            },
            True,
        ),
        (
            generator.SERVE_SCHEMA,
            {"cache_transceiver_config": {"nixl_progress_thread_delay_us": -1}},
            False,
        ),
        (
            generator.SERVE_SCHEMA,
            {"cache_transceiver_config": {"nixl_progress_thread_delay_us": 2_147_483_648}},
            False,
        ),
        (
            generator.SERVE_SCHEMA,
            {"cache_transceiver_config": {"nixl_num_workers": 0}},
            False,
        ),
        (
            generator.SERVE_SCHEMA,
            {"cache_transceiver_config": {"nixl_num_workers": 257}},
            False,
        ),
        (
            generator.DISAGG_SCHEMA,
            {
                "context_servers": {
                    "cache_transceiver_config": {
                        "nixl_progress_thread_delay_us": 2000,
                        "nixl_num_workers": 4,
                        "enable_nixl_numa_affinity": True,
                    }
                }
            },
            True,
        ),
        (
            generator.DISAGG_SCHEMA,
            {
                "generation_servers": {
                    "cache_transceiver_config": {"nixl_num_workers": 0},
                }
            },
            False,
        ),
        (generator.DISAGG_SCHEMA, {"context_servers": {"urls": ["ctx:8001"]}}, True),
        (generator.DISAGG_SCHEMA, {"context_servers": {"num_instnces": 1}}, False),
        (generator.DISAGG_SCHEMA, {"context_servers": {"router": {"type": 42}}}, False),
        (
            generator.DISAGG_SCHEMA,
            {"generation_servers": {"router": {"type": "round_robin", "custom_arg": 1}}},
            True,
        ),
        (generator.DISAGG_SCHEMA, {"context_servers": {"env_overrides": {"FLAG": 1}}}, True),
        (
            generator.DISAGG_SCHEMA,
            {"context_servers": {"dwdp_config": {"dwdp_size": 12, "num_experts_per_worker": -1}}},
            False,
        ),
        (
            generator.DISAGG_SCHEMA,
            {
                "context_servers": {
                    "tensor_parallel_size": 2,
                    "multimodal_config": {"encoder_data_parallel_size": 2},
                }
            },
            True,
        ),
        (
            generator.DISAGG_SCHEMA,
            {"context_servers": {"moe_config": {"backend_typo": "CUTLASS"}}},
            False,
        ),
        (generator.DISAGG_SCHEMA, {"schedule_style": "invalid"}, False),
        (generator.DISAGG_SCHEMA, {"num_workers": 2, "server_keep_alive_timeout": 20}, True),
        (generator.DISAGG_SCHEMA, {"checkpoint_io_policy": "native"}, True),
        (
            generator.DISAGG_SCHEMA,
            {"context_servers": {"checkpoint_io_policy": "model_streamer"}},
            True,
        ),
        (generator.DISAGG_SCHEMA, {"context_servers": {"checkpoint_io_policy": "unknown"}}, False),
        (generator.SERVE_SCHEMA, {"watermark_config": {"key": 2**64 - 1}}, True),
        (
            generator.SERVE_SCHEMA,
            {"watermark_config": {"key": 0, "algorithm": "gumbel_dual_key", "context_width": 64}},
            True,
        ),
        (
            generator.SERVE_SCHEMA,
            {"watermark_config": {"key": 0, "algorithm": "gumbel_dual_key", "alpha": 0.5}},
            True,
        ),
        (generator.SERVE_SCHEMA, {"watermark_config": {"key": 0, "alpha": 1.5}}, False),
        (generator.SERVE_SCHEMA, {"watermark_config": {"key": -1}}, False),
        (generator.SERVE_SCHEMA, {"watermark_config": {"key": 2**64}}, False),
        (generator.SERVE_SCHEMA, {"watermark_config": {"key": 1, "context_width": 0}}, False),
        (generator.SERVE_SCHEMA, {"watermark_config": {"key": 1, "context_width": 65}}, False),
        (generator.SERVE_SCHEMA, {"watermark_config": {"key": 1, "algorithm": "synthid"}}, False),
        (generator.DISAGG_SCHEMA, {"context_servers": {"watermark_config": {"key": 7}}}, True),
        (generator.DISAGG_SCHEMA, {"context_servers": {"watermark_config": {"key": -1}}}, False),
        (
            generator.VISUAL_GEN_SCHEMA,
            {"parallel_config": {"ulysses_size": 2, "ulysses_head_plan": "1, rest"}},
            True,
        ),
        (
            generator.VISUAL_GEN_SCHEMA,
            {"parallel_config": {"ulysses_size": 2, "ulysses_head_plan": "rest"}},
            False,
        ),
        (
            generator.VISUAL_GEN_SCHEMA,
            {"parallel_config": {"ulysses_size": 2, "ulysses_head_plan": "0, rest"}},
            False,
        ),
        (
            generator.VISUAL_GEN_SCHEMA,
            {"parallel_config": {"ulysses_size": 2, "ulysses_head_plan": "rest,rest"}},
            False,
        ),
        (generator.VISUAL_GEN_SCHEMA, {"parallel_config": {"cfg_size": 1}}, True),
        (
            generator.VISUAL_GEN_SCHEMA,
            {"batching_config": {"max_batch_size": 4, "max_queue_delay_ms": 5}},
            True,
        ),
        (generator.VISUAL_GEN_SCHEMA, {"batching_config": {"max_batch_size": 0}}, False),
        (generator.VISUAL_GEN_SCHEMA, {"batching_config": {"max_batch_size": True}}, False),
        (generator.VISUAL_GEN_SCHEMA, {"batching_config": {"max_queue_delay_ms": -1}}, False),
        (
            generator.VISUAL_GEN_SCHEMA,
            {"batching_config": {"max_queue_delay_ms": 3_000_000_000}},
            False,
        ),
        (
            generator.VISUAL_GEN_SCHEMA,
            {"batching_config": {"max_queue_delay_ms": 2_147_483_647}},
            True,
        ),
        (generator.VISUAL_GEN_SCHEMA, {"batching_config": {"max_batch_szie": 4}}, False),
        (generator.VISUAL_GEN_SCHEMA, {"parallel_config": {"cfg_szie": 1}}, False),
        (generator.VISUAL_GEN_SCHEMA, {"parallel_config": {"cfg_size": 0}}, False),
        (generator.VISUAL_GEN_SCHEMA, {"parallel_config": {"text_encoder_tp_size": 1}}, True),
        (generator.VISUAL_GEN_SCHEMA, {"parallel_config": {"text_encoder_tp_size": 2}}, True),
        (generator.VISUAL_GEN_SCHEMA, {"parallel_config": {"text_encoder_tp_size": 0}}, False),
        (generator.VISUAL_GEN_SCHEMA, {"attention_config": {"backend": "not-a-backend"}}, False),
        # quant_attention_config: `algorithm` selects the config of that algorithm; a mapping
        # without it is a QuantAttentionConfig and takes none of the algorithm fields.
        (
            generator.VISUAL_GEN_SCHEMA,
            {
                "attention_config": {
                    "backend": "CUTEDSL",
                    "quant_attention_config": {"qk_dtype": "nvfp4", "v_dtype": "fp8"},
                }
            },
            True,
        ),
        (
            generator.VISUAL_GEN_SCHEMA,
            {
                "attention_config": {
                    "backend": "CUTEDSL",
                    "quant_attention_config": {
                        "algorithm": "default",
                        "qk_dtype": "mxfp8",
                        "v_scale_granularity": "per_channel",
                    },
                }
            },
            True,
        ),
        (
            generator.VISUAL_GEN_SCHEMA,
            {"attention_config": {"quant_attention_config": {"v_block_size": 0}}},
            False,
        ),
        (
            generator.VISUAL_GEN_SCHEMA,
            {
                "attention_config": {
                    "backend": "CUTEDSL",
                    "quant_attention_config": {
                        "algorithm": "deco_attention",
                        "v_dtype": "nvfp4",
                        "q_channels": 48,
                        "k_channels": 16,
                        "q_sample_rate": 0.01,
                    },
                }
            },
            True,
        ),
        (
            generator.VISUAL_GEN_SCHEMA,
            {"attention_config": {"quant_attention_config": {"algorithm": "deco_attention"}}},
            True,
        ),
        (
            generator.VISUAL_GEN_SCHEMA,
            {
                "attention_config": {
                    "backend": "TRTLLM",
                    "quant_attention_config": {
                        "algorithm": "vc_attention",
                        "qk_dtype": "fp8",
                        "repair_budget": 0.005,
                    },
                }
            },
            True,
        ),
        (
            generator.VISUAL_GEN_SCHEMA,
            {"attention_config": {"quant_attention_config": {"algorithm": "vc_attention"}}},
            True,
        ),
        (
            generator.VISUAL_GEN_SCHEMA,
            {
                "attention_config": {
                    "quant_attention_config": {"algorithm": "vc_attention", "v_block_size": 1}
                }
            },
            False,
        ),
        (
            generator.VISUAL_GEN_SCHEMA,
            {
                "attention_config": {
                    "quant_attention_config": {"algorithm": "deco_attention", "qk_dtype": "fp8"}
                }
            },
            False,
        ),
        (
            generator.VISUAL_GEN_SCHEMA,
            {
                "attention_config": {
                    "quant_attention_config": {"algorithm": "vc_attention", "v_dtype": "nvfp4"}
                }
            },
            False,
        ),
        (
            generator.VISUAL_GEN_SCHEMA,
            {
                "attention_config": {
                    "quant_attention_config": {"algorithm": "vc_attention", "repair_budget": 1.0}
                }
            },
            False,
        ),
        (
            generator.VISUAL_GEN_SCHEMA,
            {"attention_config": {"quant_attention_config": {"repair_budget": 0.005}}},
            False,
        ),
        (
            generator.VISUAL_GEN_SCHEMA,
            {
                "attention_config": {
                    "backend": "TRTLLM",
                    "quant_attention_config": {
                        "algorithm": "sage_attention",
                        "qk_dtype": "int8",
                        "q_block_size": 1,
                        "k_block_size": 16,
                        "smooth_k": True,
                    },
                }
            },
            True,
        ),
        (
            generator.VISUAL_GEN_SCHEMA,
            {"attention_config": {"quant_attention_config": {"algorithm": "sage_attention"}}},
            True,
        ),
        (
            generator.VISUAL_GEN_SCHEMA,
            {
                "attention_config": {
                    "quant_attention_config": {"algorithm": "sage_attention", "qk_dtype": "bf16"}
                }
            },
            False,
        ),
        (
            generator.VISUAL_GEN_SCHEMA,
            {
                "attention_config": {
                    "quant_attention_config": {"algorithm": "sage_attention", "q_block_size": 0}
                }
            },
            False,
        ),
        (
            generator.VISUAL_GEN_SCHEMA,
            {
                "attention_config": {
                    "quant_attention_config": {
                        "qk_dtype": "int8",
                        "q_block_size": 1,
                        "k_block_size": 16,
                    }
                }
            },
            False,
        ),
        (
            generator.VISUAL_GEN_SCHEMA,
            {
                "attention_config": {
                    "quant_attention_config": {"qk_dtype": "bf16", "smooth_v": True}
                }
            },
            False,
        ),
        (
            generator.VISUAL_GEN_SCHEMA,
            {"attention_config": {"quant_attention_config": {"algorithm": "mxfp8_attention"}}},
            False,
        ),
        (
            generator.VISUAL_GEN_SCHEMA,
            {
                "attention_config": {
                    "sparse_attention_config": {
                        "algorithm": "sol_attn",
                        "tau": 1.0,
                        "token_order": "native",
                    }
                }
            },
            True,
        ),
        (
            generator.VISUAL_GEN_SCHEMA,
            {
                "attention_config": {
                    "sparse_attention_config": {
                        "algorithm": "sol_attn",
                        "tau": 1.0,
                        "token_order": "morton",
                    }
                }
            },
            True,
        ),
        (
            generator.VISUAL_GEN_SCHEMA,
            {
                "attention_config": {
                    "sparse_attention_config": {
                        "algorithm": "sol_attn",
                        "tau": 1.0,
                        "token_order": "hilbert",
                    }
                }
            },
            True,
        ),
        (
            generator.VISUAL_GEN_SCHEMA,
            {
                "attention_config": {
                    "sparse_attention_config": {
                        "algorithm": "sol_attn",
                        "tau": 1.0,
                        "token_order": "peano",
                    }
                }
            },
            False,
        ),
        # Tagged unions: the tag is required even where the branch model defaults it.
        (
            generator.SERVE_SCHEMA,
            {
                "speculative_config": {
                    "decoding_type": "NGram",
                    "max_draft_len": 3,
                    "max_matching_ngram_size": 4,
                }
            },
            True,
        ),
        (
            generator.SERVE_SCHEMA,
            {"speculative_config": {"max_matching_ngram_size": 4, "is_keep_all": True}},
            False,
        ),
        (
            generator.SERVE_SCHEMA,
            {"sparse_attention_config": {"algorithm": "rocket", "kt_cache_dtype": "float8_e5m2"}},
            True,
        ),
        (
            generator.SERVE_SCHEMA,
            {"sparse_attention_config": {"kt_cache_dtype": "float8_e5m2"}},
            False,
        ),
        (
            generator.SERVE_SCHEMA,
            {
                "kv_cache_compression_config": {
                    "algorithm": "quantization_for_cold_page",
                    "skip_rope_quantization": True,
                }
            },
            True,
        ),
        (
            generator.SERVE_SCHEMA,
            {"kv_cache_compression_config": {"skip_rope_quantization": True}},
            False,
        ),
        (
            generator.VISUAL_GEN_SCHEMA,
            {"cache_config": {"cache_backend": "teacache", "teacache_thresh": 0.1}},
            True,
        ),
        (generator.VISUAL_GEN_SCHEMA, {"cache_config": {"teacache_thresh": 0.1}}, False),
        (
            generator.VISUAL_GEN_SCHEMA,
            {
                "attention_config": {
                    "backend": "TRTLLM",
                    "sparse_attention_config": {"algorithm": "vsa", "vsa_sparsity": 0.5},
                }
            },
            True,
        ),
        (
            generator.VISUAL_GEN_SCHEMA,
            {
                "attention_config": {
                    "backend": "TRTLLM",
                    "sparse_attention_config": {"vsa_sparsity": 0.5},
                }
            },
            False,
        ),
        (generator.VISUAL_GEN_SCHEMA, {"cache_config": {"cache_backend": "seacache"}}, True),
        (
            generator.VISUAL_GEN_SCHEMA,
            {
                "cache_config": {
                    "cache_backend": "seacache",
                    "threshold": 0.3,
                    "max_warmup_steps": 4,
                    "max_continuous_cached_steps": -1,
                }
            },
            True,
        ),
        (
            generator.VISUAL_GEN_SCHEMA,
            {"cache_config": {"cache_backend": "seacache", "threshold": 0}},
            False,
        ),
        (
            generator.VISUAL_GEN_SCHEMA,
            {"cache_config": {"cache_backend": "seacache", "threshold": -0.1}},
            False,
        ),
        (
            generator.VISUAL_GEN_SCHEMA,
            {"cache_config": {"cache_backend": "seacache", "max_continuous_cached_steps": -2}},
            False,
        ),
        (
            generator.VISUAL_GEN_SCHEMA,
            {"cache_config": {"cache_backend": "seacache", "max_warmup_steps": -1}},
            False,
        ),
        (
            generator.VISUAL_GEN_SCHEMA,
            {"cache_config": {"cache_backend": "seacache", "max_consecutive_cached_steps": 2}},
            False,
        ),
        (
            generator.VISUAL_GEN_SCHEMA,
            {"cache_config": {"cache_backend": "seacache", "thresh": 0.2}},
            False,
        ),
        (generator.VISUAL_GEN_SCHEMA, {"cache_config": {"cache_backend": "seacach"}}, False),
        (generator.VISUAL_GEN_SCHEMA, {"cache_config": {"threshold": 0.3}}, False),
    ],
)
def test_config_validation(
    schemas: dict[str, dict], filename: str, config: dict, valid: bool
) -> None:
    errors = list(Draft202012Validator(schemas[filename]).iter_errors(config))
    assert (not errors) == valid, [error.message for error in errors]


@pytest.mark.parametrize(
    ("parallel_config", "valid"),
    [
        ({}, True),
        ({"ulysses_head_plan": "auto"}, False),
        ({"ulysses_size": 2, "ulysses_head_plan": "auto"}, True),
        ({"ulysses_size": 2, "async_ulysses": True}, True),
        ({"async_ulysses": True}, False),
        ({"ulysses_size": 2, "async_ulysses": True, "ulysses_head_plan": "whole"}, False),
        ({"ulysses_size": 2, "async_ulysses": True, "ring_size": 2}, False),
    ],
)
def test_visual_gen_ulysses_mode_schema_matches_runtime(
    schemas: dict[str, dict], parallel_config: dict, valid: bool
) -> None:
    from tensorrt_llm.visual_gen.args import VisualGenArgs

    config = {"parallel_config": parallel_config}
    assert Draft202012Validator(schemas[generator.VISUAL_GEN_SCHEMA]).is_valid(config) is valid
    if valid:
        VisualGenArgs.model_validate(config)
    else:
        with pytest.raises(ValueError):
            VisualGenArgs.model_validate(config)


_DECO_FIELD_CASES = [
    ({"basis": "shared"}, True),
    ({"basis": "separate"}, True),
    ({"visual_weight": 0.7}, False),
    ({"min_sample_rows": 64}, False),
    ({"v_dtype": None}, False),
    ({"v_dtype": "fp8"}, True),
    ({"v_dtype": "auto"}, False),
    ({"q_sample_rate": True}, False),
    ({"k_channels": "16"}, False),
    ({"q_channels": 16, "k_channels": 112}, True),
    ({"q_channels": 40}, False),
    ({"q_channels": None, "k_channels": 64}, True),
    ({"qk_dtype": "mxfp8"}, True),
    ({"qk_dtype": "mxfp8", "q_channels": 16, "k_channels": 16}, True),
    ({"qk_dtype": "mxfp8", "q_channels": 32, "k_channels": 32}, True),
    ({"qk_smoothing": True}, False),
    ({"qk_smoothing": False}, False),
    ({"basis": "unknown"}, False),
    ({"qk_dtype": "mxfp8", "v_dtype": "nvfp4"}, False),
]


@pytest.mark.parametrize(
    ("attention_config", "valid", "yaml_text"),
    [
        (
            {
                "backend": "CUTEDSL",
                "quant_attention_config": {"algorithm": "deco_attention", **fields},
            },
            valid,
            None,
        )
        for fields, valid in _DECO_FIELD_CASES
    ]
    + [
        pytest.param(
            {"quant_attention_config": {"q_channels": 32}},
            False,
            None,
            id="channels_without_algorithm",
        ),
        pytest.param(
            {"quant_attention_config": {"deco_attention": True}},
            False,
            None,
            id="deco_flag_without_algorithm",
        ),
        # PyYAML reads an exponent without a dot as a string. safe_dump never writes such a literal.
        pytest.param(
            {
                "backend": "CUTEDSL",
                "quant_attention_config": {
                    "algorithm": "deco_attention",
                    "q_sample_rate": 5e-3,
                    "k_sample_rate": 1e-2,
                },
            },
            True,
            "attention_config:\n"
            "  backend: CUTEDSL\n"
            "  quant_attention_config:\n"
            "    algorithm: deco_attention\n"
            "    q_sample_rate: 5e-3\n"
            "    k_sample_rate: 1e-2\n",
            id="exponent_literals",
        ),
    ],
)
def test_visual_gen_deco_schema_matches_runtime(
    schemas: dict[str, dict],
    attention_config: dict,
    valid: bool,
    yaml_text: str | None,
    tmp_path: Path,
) -> None:
    from pydantic import ValidationError

    from tensorrt_llm.visual_gen.args import VisualGenArgs

    config = {"attention_config": attention_config}
    yaml_file = tmp_path / "config.yml"
    yaml_file.write_text(yaml_text or yaml.safe_dump(config))
    assert Draft202012Validator(schemas[generator.VISUAL_GEN_SCHEMA]).is_valid(config) is valid
    if valid:
        assert VisualGenArgs.from_yaml(yaml_file) == VisualGenArgs.model_validate(config)
    else:
        with pytest.raises(ValidationError):
            VisualGenArgs.from_yaml(yaml_file)
        with pytest.raises(ValidationError):
            VisualGenArgs.model_validate(config)


@pytest.mark.parametrize(
    "steps,valid",
    [
        ([], True),
        ([0, 19], True),
        ([-1], False),
        ([True], False),
        ([1.5], False),
        (["1"], False),
        ("0,1", False),
        (None, False),
    ],
)
@pytest.mark.parametrize("attention", [False, True])
def test_visual_gen_ignore_steps_schema(schemas, steps, valid, attention):
    config = (
        {
            "attention_config": {
                "backend": "CUTEDSL",
                "quant_attention_config": {"ignore_steps": steps},
            }
        }
        if attention
        else {"quant_config": {"quant_algo": "NVFP4", "dynamic": True, "ignore_steps": steps}}
    )
    errors = list(Draft202012Validator(schemas[generator.VISUAL_GEN_SCHEMA]).iter_errors(config))
    assert (not errors) == valid, [error.message for error in errors]


@pytest.mark.parametrize(
    "linear_ignore,attention_ignore,linear_steps,attention_steps,ignore_field",
    [
        (["blocks.0.*"], [], [0], [], "ignore"),
        (["blocks.0.*"], [], [], [0], "exclude_modules"),
        ([], ["blocks.0.attn1"], [0], [], "ignore"),
        ([], ["blocks.0.attn1"], [], [0], "ignore"),
        (["blocks.0.*"], ["blocks.1.attn1"], [], [], "ignore"),
        ([], [], [0], [1], "ignore"),
        ("blocks.0", [], [], [], "ignore"),
        ("blocks.0", [], [0], [], "ignore"),
        ("blocks.0", [], [], [], "exclude_modules"),
        ("blocks.0", [], [0], [], "exclude_modules"),
    ],
)
def test_visual_gen_block_and_step_modes_are_globally_exclusive(
    schemas, linear_ignore, attention_ignore, linear_steps, attention_steps, ignore_field
):
    config = {
        "quant_config": {
            "quant_algo": "NVFP4",
            ignore_field: linear_ignore,
            "ignore_steps": linear_steps,
        },
        "attention_config": {
            "backend": "FLASHINFER",
            "quant_attention_config": {
                "qk_dtype": "nvfp4",
                "v_dtype": "fp8",
                "ignore": attention_ignore,
                "ignore_steps": attention_steps,
            },
        },
    }
    valid = not ((linear_ignore or attention_ignore) and (linear_steps or attention_steps))
    errors = list(Draft202012Validator(schemas[generator.VISUAL_GEN_SCHEMA]).iter_errors(config))
    assert (not errors) == valid, [error.message for error in errors]


def test_visual_gen_attention_steps_allow_static_linear_weights_and_lora(schemas):
    config = {
        "quant_config": {"quant_algo": "FP8", "dynamic": False},
        "runtime_lora_config": {"path": "adapter.safetensors"},
        "attention_config": {
            "backend": "FLASHINFER",
            "quant_attention_config": {
                "qk_dtype": "nvfp4",
                "v_dtype": "fp8",
                "ignore_steps": [0, 1],
            },
        },
    }
    assert Draft202012Validator(schemas[generator.VISUAL_GEN_SCHEMA]).is_valid(config)


@pytest.mark.parametrize("steps,valid", [([], True), ([0], False)])
@pytest.mark.parametrize("attention", [False, True])
def test_visual_gen_quant_ignore_cache_combinations(schemas, steps, valid, attention):
    config = {
        "cache_config": {"cache_backend": "teacache"},
        "quant_config": {"quant_algo": "NVFP4", "ignore_steps": steps},
    }
    if attention:
        config.pop("quant_config")
        config["attention_config"] = {
            "backend": "CUTEDSL",
            "quant_attention_config": {"ignore_steps": steps},
        }
    errors = list(Draft202012Validator(schemas[generator.VISUAL_GEN_SCHEMA]).iter_errors(config))
    assert (not errors) == valid, [error.message for error in errors]


@pytest.mark.parametrize(
    "quant,lora,valid",
    [
        ({"quant_algo": "NVFP4", "ignore_steps": []}, True, True),
        ({"quant_algo": "NVFP4", "ignore_steps": [0]}, True, False),
        ({"quant_algo": "NVFP4", "ignore_steps": [0]}, False, True),
        ({"quant_algo": "NVFP4", "dynamic": False, "ignore_steps": [0]}, False, False),
        ({"quant_algo": "NVFP4", "dynamic": True, "ignore_steps": [0]}, False, True),
        ({"quant_algo": "W4A16_AWQ", "dynamic": True, "ignore_steps": [0]}, False, True),
        (
            {
                "quant_algo": "FP8",
                "dynamic": False,
                "config_groups": {"group_0": {"weights": {"dynamic": True}}},
                "ignore_steps": [0],
            },
            False,
            True,
        ),
        ({"ignore_steps": [0]}, False, False),
        ({"quant_algo": None, "ignore_steps": [0]}, False, False),
        ({"quant_algo": "", "ignore_steps": [0]}, False, False),
        ({"quant_algo": 1, "ignore_steps": [0]}, False, False),
    ],
)
def test_visual_gen_linear_steps_require_quant_and_reject_lora(schemas, quant, lora, valid):
    config = {"quant_config": quant}
    if lora:
        config["runtime_lora_config"] = {"path": "adapter.safetensors"}
    errors = list(Draft202012Validator(schemas[generator.VISUAL_GEN_SCHEMA]).iter_errors(config))
    assert (not errors) == valid, [error.message for error in errors]


@pytest.mark.parametrize(
    ("group_config", "steps", "valid"),
    [
        pytest.param({}, [], True, id="no-step-exclusion"),
        pytest.param({}, [0], False, id="missing-weights"),
        pytest.param({"weights": {}}, [0], False, id="missing-dynamic"),
        pytest.param({"weights": {"dynamic": False}}, [0], False, id="static-weights"),
        pytest.param({"weights": {"dynamic": True}}, [0], True, id="dynamic-weights"),
    ],
)
def test_visual_gen_grouped_linear_steps_require_dynamic_weights(
    schemas: dict[str, dict], group_config: dict, steps: list[int], valid: bool
) -> None:
    config = {
        "quant_config": {
            "quant_algo": "FP8",
            "dynamic": True,
            "config_groups": {"group_0": group_config},
            "ignore_steps": steps,
        }
    }
    errors = list(Draft202012Validator(schemas[generator.VISUAL_GEN_SCHEMA]).iter_errors(config))
    assert (not errors) == valid, [error.message for error in errors]


@pytest.mark.parametrize(("config", "valid"), _COLD_PAGE_FORMAT_CASES)
def test_cold_page_format_rules_match_runtime(config: dict, valid: bool) -> None:
    from pydantic import ValidationError

    from tensorrt_llm.llmapi.llm_args import ColdPageQuantizationCompressionConfig

    try:
        ColdPageQuantizationCompressionConfig(**config["kv_cache_compression_config"])
    except ValidationError:
        assert not valid
    else:
        assert valid


def _tagged_unions(node: object):
    if isinstance(node, dict):
        if "discriminator" in node:
            yield node
        for value in node.values():
            yield from _tagged_unions(value)
    elif isinstance(node, list):
        for value in node:
            yield from _tagged_unions(value)


def test_tagged_union_branches_require_their_tag(schemas: dict[str, dict]) -> None:
    unions = [union for schema in schemas.values() for union in _tagged_unions(schema)]
    assert unions, "No tagged unions found; update this test."
    for union in unions:
        tag = union["discriminator"]["propertyName"]
        for branch in union["oneOf"]:
            assert tag in branch.get("required", []), (tag, branch)


def test_aliased_union_tag_is_required() -> None:
    from typing import Annotated, Literal, Union

    class First(BaseModel):
        model_config = ConfigDict(extra="forbid")
        kind: Literal["first"] = Field("first", alias="type")
        size: int = 1

    class Second(BaseModel):
        model_config = ConfigDict(extra="forbid")
        kind: Literal["second"] = Field("second", alias="type")
        rate: float = 1.0

    schema = generator._schema_for(Annotated[Union[First, Second], Field(discriminator="kind")])
    assert all(branch["required"] == ["type"] for branch in schema["oneOf"])
    validator = Draft202012Validator(schema)
    assert not list(validator.iter_errors({"type": "first", "size": 2}))
    assert list(validator.iter_errors({"size": 2}))


@pytest.mark.parametrize(
    ("owner", "field", "value"),
    [
        ("TorchLlmArgs", "speculative_config", {"max_matching_ngram_size": 4, "is_keep_all": True}),
        ("TorchLlmArgs", "sparse_attention_config", {"kt_cache_dtype": "float8_e5m2"}),
        ("TorchLlmArgs", "kv_cache_compression_config", {"skip_rope_quantization": True}),
        ("VisualGenArgs", "cache_config", {"teacache_thresh": 0.1}),
        ("AttentionConfig", "sparse_attention_config", {"vsa_sparsity": 0.5}),
    ],
)
def test_runtime_rejects_untagged_union_values(owner: str, field: str, value: dict) -> None:
    from pydantic import TypeAdapter, ValidationError

    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
    from tensorrt_llm.visual_gen.args import AttentionConfig, VisualGenArgs

    model = {
        "TorchLlmArgs": TorchLlmArgs,
        "VisualGenArgs": VisualGenArgs,
        "AttentionConfig": AttentionConfig,
    }[owner]
    with pytest.raises(ValidationError) as excinfo:
        TypeAdapter(model.model_fields[field].annotation).validate_python(value)
    assert "union_tag_not_found" in {error["type"] for error in excinfo.value.errors()}


@pytest.mark.parametrize("filename", [generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA])
@pytest.mark.parametrize(
    ("preemption", "valid"),
    [
        ({}, True),
        ({"tpot_budget": 0.1}, True),
        ({"target_output_tps": 40}, True),
        ({"tpot_budget": None, "target_output_tps": 40}, True),
        ({"tpot_budget": 0.1, "target_output_tps": None}, True),
        ({"tpot_budget": None, "target_output_tps": None}, True),
        ({"tpot_budget": 0}, False),
        ({"tpot_budget": -0.1}, False),
        ({"tpot_budget": 1}, False),
        ({"target_output_tps": 0}, False),
        ({"target_output_tps": -1}, False),
        ({"tpot_budget": 0.1, "target_output_tps": 40}, False),
        ({"policy": "wait"}, False),
    ],
)
def test_gen_preemption_fields(
    schemas: dict[str, dict], filename: str, preemption: dict, valid: bool
) -> None:
    config = {"scheduler_config": {"gen_preemption": preemption}}
    errors = list(Draft202012Validator(schemas[filename]).iter_errors(config))
    assert (not errors) == valid, [error.message for error in errors]


@pytest.mark.parametrize("filename", [generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA])
@pytest.mark.parametrize("field", ["transfer_timeout_sec", "control_grace_sec"])
@pytest.mark.parametrize(("value", "valid"), [(0.5, True), (0.0, False), (-1.0, False)])
def test_connector_timeout_constraints(
    schemas: dict[str, dict], filename: str, field: str, value: float, valid: bool
) -> None:
    config = {"kv_connector_config": {"connector": "lmcache", field: value}}
    if filename == generator.DISAGG_SCHEMA:
        config = {"context_servers": config}
    errors = list(Draft202012Validator(schemas[filename]).iter_errors(config))
    assert (not errors) == valid, [error.message for error in errors]


@pytest.mark.parametrize("filename", [generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA])
def test_memory_monitor_config_matches_runtime(schemas: dict[str, dict], filename: str) -> None:
    from pydantic import ValidationError

    from tensorrt_llm.llmapi import MemoryMonitorConfig

    cases = [
        ({"mode": "full", "ranks": [0, 3], "periodic_report_interval_s": 30}, True),
        ({"mode": "full", "record_stacks": True, "report_dir": "/tmp/reports"}, True),
        ({"oom_report_interval_s": 0}, True),
        ({"oom_snapshot": False}, False),
        ({"oom_report_interval_s": 7 * 24 * 3600}, True),
        ({"mode": "on"}, False),
        ({"mode": 2}, False),
        ({"ranks": []}, False),
        ({"ranks": [-1]}, False),
        ({"periodic_report_interval_s": 0.5}, False),
        ({"periodic_report_interval_s": 1e10}, False),
        ({"oom_report_interval_s": -1}, False),
        ({"oom_report_interval_s": 7 * 24 * 3600 + 1}, False),
        ({"report_dir": ""}, False),
        ({"interval": 5}, False),
        ({"periodic_report_interval": 30}, False),
    ]
    # As a trtllm-serve --config file is read: yaml.safe_load turns unquoted
    # off/on into booleans and .inf into an infinite float.
    for text, valid in [
        ("mode: off", True),
        ("mode: on", True),
        ("mode: 0", True),
        ("mode: 1", True),
        ("mode: '1'", True),
        ("mode: full", True),
        ("oom_report_interval_s: .inf", False),
        ("periodic_report_interval_s: .inf", False),
    ]:
        cases.append((yaml.safe_load(text), valid))
    for value, valid in cases:
        config = {"memory_monitor_config": value}
        if filename == generator.DISAGG_SCHEMA:
            config = {"context_servers": config}
        errors = list(Draft202012Validator(schemas[filename]).iter_errors(config))
        assert (not errors) == valid, (value, [error.message for error in errors])
        try:
            MemoryMonitorConfig(**value)
            runtime_valid = True
        except ValidationError:
            runtime_valid = False
        assert runtime_valid == valid, value


@pytest.mark.parametrize("filename", [generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA])
@pytest.mark.parametrize("section", ["block_reuse_config", "mamba_state_config"])
@pytest.mark.parametrize(("value", "valid"), [(True, True), (False, True), ("invalid", False)])
def test_branch_snapshot_field_types(
    schemas: dict[str, dict], filename: str, section: str, value: bool | str, valid: bool
) -> None:
    config = {"kv_cache_config": {section: {"enable_branch_snapshot": value}}}
    errors = list(Draft202012Validator(schemas[filename]).iter_errors(config))
    assert (not errors) == valid, [error.message for error in errors]


@pytest.mark.parametrize("filename", [generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA])
@pytest.mark.parametrize(
    ("value", "valid"),
    [
        (None, True),
        (0, True),
        (-1, True),
        (4096, True),
        (-2, False),
        ("4096", False),
        (1.5, False),
    ],
)
def test_dspark_context_recompute_tail_type(
    schemas: dict[str, dict], filename: str, value: object, valid: bool
) -> None:
    config = {
        "speculative_config": {
            "decoding_type": "DSpark",
            "max_draft_len": 7,
            "speculative_model": "/path/to/drafter",
            "context_recompute_tail": value,
        }
    }
    if filename == generator.DISAGG_SCHEMA:
        config = {"generation_servers": config}
    errors = list(Draft202012Validator(schemas[filename]).iter_errors(config))
    assert (not errors) == valid, [error.message for error in errors]


@pytest.mark.parametrize("filename", [generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA])
@pytest.mark.parametrize(
    "decoding",
    [
        {"decoding_type": "MTP", "num_nextn_predict_layers": 1},
        {"decoding_type": "Eagle3", "max_draft_len": 3, "speculative_model": "/path/to/eagle3"},
        {"decoding_type": "DSpark", "max_draft_len": 7, "speculative_model": "/path/to/drafter"},
    ],
    ids=["MTP", "Eagle3", "DSpark"],
)
@pytest.mark.parametrize(
    ("field", "value", "valid"),
    [
        ("rejection_sample_method", "standard", True),
        ("rejection_sample_method", "block", True),
        ("rejection_sample_method", "blocks", False),
        ("rejection_sample_method", "Block", False),
    ],
)
def test_rejection_sampling_option_values(
    schemas: dict[str, dict],
    filename: str,
    decoding: dict,
    field: str,
    value: object,
    valid: bool,
) -> None:
    config = {"speculative_config": {**decoding, "use_rejection_sampling": True, field: value}}
    if filename == generator.DISAGG_SCHEMA:
        config = {"generation_servers": config}
    errors = list(Draft202012Validator(schemas[filename]).iter_errors(config))
    assert (not errors) == valid, [error.message for error in errors]


@pytest.mark.parametrize("filename", [generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA])
@pytest.mark.parametrize(("value", "valid"), [(True, True), (False, True), ("yes", False)])
def test_dspark_ancestral_draft_sampling_values(
    schemas: dict[str, dict], filename: str, value: bool | str, valid: bool
) -> None:
    config = {
        "speculative_config": {
            "decoding_type": "DSpark",
            "max_draft_len": 7,
            "speculative_model": "/path/to/drafter",
            "use_rejection_sampling": True,
            "use_ancestral_draft_sampling": value,
        }
    }
    if filename == generator.DISAGG_SCHEMA:
        config = {"generation_servers": config}
    errors = list(Draft202012Validator(schemas[filename]).iter_errors(config))
    assert (not errors) == valid, [error.message for error in errors]


@pytest.mark.parametrize("filename", [generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA])
@pytest.mark.parametrize(("value", "valid"), [(True, True), (False, True), ("invalid", False)])
def test_dspark_device_reranking_field(
    schemas: dict[str, dict], filename: str, value: bool | str, valid: bool
) -> None:
    field = schemas[filename]["$defs"]["DSparkDecodingConfig"]["properties"][
        "enable_fused_confidence_scheduler"
    ]
    assert field["default"] is True
    config = {
        "speculative_config": {
            "decoding_type": "DSpark",
            "max_draft_len": 5,
            "enable_fused_confidence_scheduler": value,
        }
    }
    errors = list(Draft202012Validator(schemas[filename]).iter_errors(config))
    assert (not errors) == valid, [error.message for error in errors]


_WARMUP_PLACEMENT = {"start_step": 0, "interval_steps": 4000}


@pytest.mark.parametrize(
    ("load_balancer", "valid"),
    [
        ({"num_slots": 288}, True),
        ({"mode": "standard", "num_slots": 288, "layer_updates_per_iter": 1}, True),
        # A negative count is neither static nor online EPLB.
        ({"num_slots": 288, "layer_updates_per_iter": -1}, False),
        ({"mode": "per_layer_dynamic", "num_slots": 320, "auxiliary_sms": 4}, True),
        (
            {"mode": "per_layer_dynamic", "num_slots": 320, "helper_slot_mode": "shared_banks"},
            True,
        ),
        # A mapping without mode is standard EPLB, which has no auxiliary_sms.
        ({"num_slots": 320, "auxiliary_sms": 4}, False),
        ({"mode": "per_layer_dynamic"}, False),
        ({"mode": "per_layer_dynamic", "num_slots": 320, "layer_updates_per_iter": 1}, False),
        ({"mode": "per_layer_dynamic", "num_slots": 320, "auxiliary_sms": 9}, False),
        ({"mode": "per_layer_dynamic", "num_slots": 320, "helper_slot_mode": "private"}, False),
        (
            {
                "mode": "per_layer_dynamic",
                "num_slots": 320,
                "helper_slot_mode": "shared_banks",
                "planner": "halo_r",
            },
            True,
        ),
        (
            {
                "mode": "per_layer_dynamic",
                "num_slots": 320,
                "auxiliary_sms": 1,
                "helper_slot_mode": "shared_banks",
                "planner": "halo_r",
            },
            False,
        ),
        (
            {
                "mode": "per_layer_dynamic",
                "num_slots": 320,
                "auxiliary_sms": 16,
                "helper_slot_mode": "shared_banks",
                "planner": "halo_r",
            },
            True,
        ),
        (
            {
                "mode": "per_layer_dynamic",
                "num_slots": 320,
                "auxiliary_sms": 17,
                "helper_slot_mode": "shared_banks",
                "planner": "halo_r",
            },
            False,
        ),
        (
            {
                "mode": "per_layer_dynamic",
                "num_slots": 320,
                "planner": "halo_q",
                "auxiliary_sms": 9,
            },
            False,
        ),
        # HALO-R keeps per-layer helper slots resident too, which is the default.
        ({"mode": "per_layer_dynamic", "num_slots": 320, "planner": "halo_r"}, True),
        (
            {
                "mode": "per_layer_dynamic",
                "num_slots": 320,
                "helper_slot_mode": "per_layer_resident",
                "planner": "halo_r",
            },
            True,
        ),
        ({"mode": "per_layer_dynamic", "num_slots": 320, "planner": "halo_m"}, False),
        # The planner is a per-layer dynamic field; standard EPLB rejects it.
        ({"num_slots": 320, "planner": "halo_r"}, False),
        ({"mode": "dynamic", "num_slots": 320}, False),
        ({"num_slots": 288, "warmup_placement": _WARMUP_PLACEMENT}, True),
        (
            {
                "num_slots": 384,
                "layer_updates_per_iter": 0,
                "warmup_placement": {
                    **_WARMUP_PLACEMENT,
                    "max_migrations": 100000,
                    "min_rows": 1 << 20,
                    "min_pos": 2,
                    "planner": "cost",
                    "cost_min_batch_size_per_rank": 512,
                    "decay": 0.5,
                    "min_round_gain": 0.5,
                    "count_every_steps": 4,
                    "step_ema": 0.5,
                    "drift_alpha": 0.4,
                },
            },
            True,
        ),
        ({"num_slots": 288, "warmup_placement": {"interval_steps": 4000}}, False),
        ({"num_slots": 288, "warmup_placement": {**_WARMUP_PLACEMENT, "interval_steps": 0}}, False),
        *[
            (
                {
                    "num_slots": 288,
                    "warmup_placement": {**_WARMUP_PLACEMENT, **options},
                },
                valid,
            )
            for options, valid in [
                ({"cost_min_batch_size_per_rank": None}, True),
                ({"cost_min_batch_size_per_rank": 512}, False),
                ({"planner": "lpt", "cost_min_batch_size_per_rank": 512}, False),
                ({"planner": "cost", "cost_min_batch_size_per_rank": True}, False),
                ({"planner": "cost", "cost_min_batch_size_per_rank": False}, False),
                ({"planner": "cost", "cost_min_batch_size_per_rank": "512"}, False),
                ({"planner": "cost", "cost_min_batch_size_per_rank": 512.5}, False),
                ({"planner": "cost", "cost_min_batch_size_per_rank": -1}, False),
                ({"planner": "cost", "cost_min_batch_size_per_rank": 1}, True),
                ({"planner": "cost", "cost_min_batch_size_per_rank": 0}, False),
                ({"planner": "cost", "cost_min_batch_size_per_rank": 2**31 - 1}, True),
                ({"planner": "cost", "cost_min_batch_size_per_rank": 2**31}, False),
                ({"planner": "cost", "cost_min_batch_size_per_rank": 10**400}, False),
            ]
        ],
        ({"num_slots": 288, "warmup_placement": {**_WARMUP_PLACEMENT, "decay": 0}}, False),
        ({"num_slots": 288, "warmup_placement": {**_WARMUP_PLACEMENT, "step_ema": 1.0}}, False),
        ({"num_slots": 288, "warmup_placement": {**_WARMUP_PLACEMENT, "step_ema": -0.1}}, False),
        ({"num_slots": 288, "warmup_placement": {**_WARMUP_PLACEMENT, "drift_alpha": -0.1}}, False),
        (
            {
                "num_slots": 288,
                "warmup_placement": {**_WARMUP_PLACEMENT, "max_moved_fraction": 1.5},
            },
            False,
        ),
        ({"num_slots": 288, "warmup_placement": {**_WARMUP_PLACEMENT, "planner": "greedy"}}, False),
        (
            {"mode": "per_layer_dynamic", "num_slots": 320, "warmup_placement": _WARMUP_PLACEMENT},
            False,
        ),
        ({"mode": "adaptive", "num_slots": 512}, True),
        ({"mode": "adaptive"}, False),
        ({"mode": "adaptive", "num_slots": 512, "auxiliary_sms": 4}, False),
        ({"mode": "adaptive", "num_slots": 0}, False),
        # The calibration's settings are internal, not fields.
        ({"mode": "adaptive", "num_slots": 512, "calibration_designs": 128}, False),
        # The switches as yaml.safe_load reads them unquoted: ``balance: on``/``off`` -> True/False,
        # ``time_model: off`` -> False; ``time_model: on`` (True) names no time model.
        ({"mode": "adaptive", "num_slots": 512, "balance": True}, True),
        ({"mode": "adaptive", "num_slots": 512, "balance": False}, True),
        ({"mode": "adaptive", "num_slots": 512, "time_model": False}, True),
        ({"mode": "adaptive", "num_slots": 512, "time_model": True}, False),
    ],
)
def test_load_balancer_schema_matches_runtime(
    schemas: dict[str, dict], load_balancer: dict, valid: bool
) -> None:
    from tensorrt_llm.llmapi.llm_args import MoeConfig

    moe = {"moe_config": {"load_balancer": load_balancer}}
    # The serving schema, and the disaggregated one, whose server sections take the same options.
    for schema, config in (
        (generator.SERVE_SCHEMA, moe),
        (generator.DISAGG_SCHEMA, {"generation_servers": moe}),
    ):
        errors = list(Draft202012Validator(schemas[schema]).iter_errors(config))
        assert (not errors) == valid, (schema, [error.message for error in errors])
    if valid:
        MoeConfig(load_balancer=load_balancer)
    else:
        with pytest.raises(ValueError):
            MoeConfig(load_balancer=load_balancer)


def test_warmup_cost_minimum_rejects_integral_float() -> None:
    from tensorrt_llm.llmapi.llm_args import MoeWarmupPlacementConfig

    # JSON Schema treats 512.0 as an integer. The runtime requires an integer input.
    with pytest.raises(ValueError, match="cost_min_batch_size_per_rank"):
        MoeWarmupPlacementConfig.model_validate(
            {**_WARMUP_PLACEMENT, "planner": "cost", "cost_min_batch_size_per_rank": 512.0}
        )


@pytest.mark.parametrize(
    ("moe_config", "valid"),
    [
        (
            {"backend": "MEGAMOE_CUTEDSL", "load_balancer": {"mode": "adaptive", "num_slots": 512}},
            True,
        ),
        ({"backend": "AUTO", "load_balancer": {"mode": "adaptive", "num_slots": 512}}, True),
        ({"load_balancer": {"mode": "adaptive", "num_slots": 512}}, True),
        ({"backend": "CUTLASS", "load_balancer": {"mode": "adaptive", "num_slots": 512}}, False),
        ({"backend": "TRTLLM", "load_balancer": {"mode": "adaptive", "num_slots": 512}}, False),
        ({"backend": "CUTLASS"}, True),
    ],
)
def test_adaptive_load_balancer_backend_schema_matches_runtime(
    schemas: dict[str, dict], moe_config: dict, valid: bool
) -> None:
    """An inline adaptive balancer needs MEGAMOE_CUTEDSL, or AUTO, which selects it."""
    from tensorrt_llm.llmapi.llm_args import MoeConfig

    for filename in (generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA):
        validator = Draft202012Validator(schemas[filename])
        errors = list(validator.iter_errors({"moe_config": moe_config}))
        assert (not errors) == valid, (filename, [error.message for error in errors])
    if valid:
        MoeConfig(**moe_config)
    else:
        with pytest.raises(ValueError, match="MEGAMOE_CUTEDSL"):
            MoeConfig(**moe_config)


@pytest.mark.parametrize("filename", [generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA])
@pytest.mark.parametrize("planner", ["halo_q", "halo_r"])
def test_load_balancer_schema_defaults_match_runtime(
    schemas: dict[str, dict], filename: str, planner: str
) -> None:
    """An editor completes the defaults that the runtime resolves for each planner."""
    from tensorrt_llm.llmapi.llm_args import MoePerLayerDynamicLoadBalancerConfig

    definition = schemas[filename]["$defs"][MoePerLayerDynamicLoadBalancerConfig.__name__]
    runtime = MoePerLayerDynamicLoadBalancerConfig(num_slots=320, planner=planner)
    for field in ("auxiliary_sms", "helper_slot_mode"):
        default = definition["properties"][field]["default"]
        if planner == "halo_r":
            default = definition["then"]["properties"][field]["default"]
        assert default == getattr(runtime, field), field


@pytest.mark.parametrize(
    ("config", "valid"),
    [
        ({"output_length_prediction": {}}, True),
        ({"output_length_prediction": {"predictor": "ridge"}}, True),
        ({"output_length_prediction": {"predictor": "ridge_gbm"}}, True),
        ({"output_length_prediction": None, "schedule_style": "generation_first"}, True),
        ({"output_length_prediction": {}, "schedule_style": "context_first"}, True),
        ({"output_length_prediction": {"predictor": "ema"}}, False),
        ({"output_length_prediction": {"unknown": 1}}, False),
        ({"output_length_prediction": {}, "schedule_style": "generation_first"}, False),
        (
            {
                "output_length_prediction": {},
                "generation_servers": {
                    "router": {
                        "type": "load_balancing",
                        "max_requests_per_server": 1,
                        "queue_order": "priority",
                    }
                },
            },
            True,
        ),
        (
            {
                "output_length_prediction": {},
                "generation_servers": {
                    "router": {
                        "type": "load_balancing",
                        "max_requests_per_server": 1,
                        "max_queue_wait_s": 30,
                        "queue_order": "shortest_previous_turn",
                    }
                },
            },
            False,
        ),
    ],
)
def test_output_length_prediction_schema_matches_runtime(
    schemas: dict[str, dict], config: dict, valid: bool
) -> None:
    from tensorrt_llm.llmapi.disagg_utils import extract_disagg_cfg

    errors = list(Draft202012Validator(schemas[generator.DISAGG_SCHEMA]).iter_errors(config))
    assert (not errors) == valid, [error.message for error in errors]
    if valid:
        extract_disagg_cfg(**config)
    else:
        with pytest.raises(ValueError):
            extract_disagg_cfg(**config)


@pytest.mark.parametrize("filename", [generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA])
@pytest.mark.parametrize(
    ("settings", "valid"),
    [
        ({"serve_graceful_shutdown_timeout_s": 30}, True),
        ({"serve_graceful_shutdown_timeout_s": None}, True),
        ({"serve_graceful_shutdown_timeout_s": 0}, False),
        ({"serve_graceful_shutdown_timeout_s": 1.5}, False),
    ],
)
def test_graceful_shutdown_timeout(
    schemas: dict[str, dict], filename: str, settings: dict, valid: bool
) -> None:
    """The graceful shutdown timeout, at the top level or under context_servers."""
    config = settings if filename == generator.SERVE_SCHEMA else {"context_servers": settings}
    errors = list(Draft202012Validator(schemas[filename]).iter_errors(config))
    assert (not errors) == valid, [error.message for error in errors]


@pytest.mark.parametrize("filename", [generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA])
@pytest.mark.parametrize(
    ("dwdp_config", "valid"),
    [
        ({"enable_dense": True, "dwdp_size": 16}, True),
        ({"enable_dense": False}, True),
        ({"enable_dense": "always"}, False),
        ({"enable_dense_dwdp": True}, False),
        ({"enable_experts": False, "enable_dense": True}, True),
        ({"enable_experts": "no"}, False),
        ({"copy_mode": "gather"}, True),
        ({"copy_mode": "per_slice"}, True),
        ({"copy_mode": None}, True),
        ({"copy_mode": "fast"}, False),
        ({"copy_mode": "gather", "gather_kernel": "tma"}, True),
        ({"copy_mode": "gather", "gather_kernel": "register"}, True),
        ({"copy_mode": "gather", "gather_kernel": "fast"}, False),
    ],
)
def test_dense_dwdp_setting(
    schemas: dict[str, dict], filename: str, dwdp_config: dict, valid: bool
) -> None:
    """enable_experts, enable_dense, copy_mode and gather_kernel, also under context_servers."""
    config = {"dwdp_config": dwdp_config}
    if filename == generator.DISAGG_SCHEMA:
        config = {"context_servers": config}
    errors = list(Draft202012Validator(schemas[filename]).iter_errors(config))
    assert (not errors) == valid, [error.message for error in errors]


_DENSE_ONLY = {"enable_experts": False, "enable_dense": True}


@pytest.mark.parametrize(
    ("dwdp_config", "error"),
    [
        ({}, None),
        ({"enable_dense": True}, None),
        ({"enable_experts": True, "enable_dense": False}, None),
        (_DENSE_ONLY, None),
        ({**_DENSE_ONLY, "dwdp_size": 1, "contention_opt": False}, None),
        ({**_DENSE_ONLY, "copy_mode": "gather"}, None),
        ({"enable_experts": False}, "nothing to distribute"),
        ({"enable_experts": False, "enable_dense": False}, "nothing to distribute"),
        ({**_DENSE_ONLY, "dwdp_size": 4}, "configure expert DWDP"),
        ({**_DENSE_ONLY, "num_groups": 2}, "configure expert DWDP"),
        (
            {**_DENSE_ONLY, "num_experts_per_worker": 1, "num_prefetch_experts": 1},
            "configure expert DWDP",
        ),
        ({**_DENSE_ONLY, "contention_opt": True}, "configure expert DWDP"),
        ({**_DENSE_ONLY, "num_prefetch_slots": 3}, "configure expert DWDP"),
        ({"contention_opt": True}, None),
        ({"contention_opt": True, "copy_mode": None}, None),
        ({"contention_opt": True, "copy_mode": "batched"}, None),
        ({"contention_opt": True, "copy_mode": "gather"}, "selects batched copies"),
        ({"contention_opt": True, "copy_mode": "per_slice"}, "selects batched copies"),
        ({"contention_opt": False, "copy_mode": "gather"}, None),
        ({"copy_mode": "gather", "gather_kernel": "tma"}, None),
        ({"copy_mode": "gather", "gather_kernel": None}, None),
        ({**_DENSE_ONLY, "copy_mode": "gather", "gather_kernel": "register"}, None),
        ({"gather_kernel": "tma"}, "gather_kernel selects the kernel"),
        ({"copy_mode": None, "gather_kernel": "tma"}, "gather_kernel selects the kernel"),
        ({"copy_mode": "batched", "gather_kernel": "register"}, "gather_kernel selects the kernel"),
    ],
)
def test_dwdp_modes_match_runtime(
    schemas: dict[str, dict], dwdp_config: dict[str, object], error: str | None
) -> None:
    """Both schemas accept a DwdpConfig mode combination exactly when DwdpConfig does."""
    from tensorrt_llm.llmapi.llm_args import DwdpConfig

    if error is None:
        DwdpConfig(**dwdp_config)
    else:
        with pytest.raises(ValueError, match=error):
            DwdpConfig(**dwdp_config)

    config = {"dwdp_config": dwdp_config}
    for filename in (generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA):
        validator = Draft202012Validator(schemas[filename])
        assert validator.is_valid(config) == (error is None), filename
        if filename == generator.DISAGG_SCHEMA:
            for section in ("context_servers", "generation_servers"):
                assert validator.is_valid({section: config}) == (error is None), section


_GIB = 1 << 30


@pytest.mark.parametrize(
    ("section", "config", "valid"),
    [
        # RemoteCacheConfig
        *(
            ("kv_cache_config", {"remote_cache_config": {"directory": "d", **remote}}, valid)
            for remote, valid in (
                ({"level": {"size": _GIB}}, True),
                ({"donor": {"size": _GIB}}, True),
                ({"donor": {"size": _GIB, "ranks": None}}, True),
                ({"donor": {"size": _GIB, "ranks": [0, 2, 4, 6]}}, True),
                ({"donor": {"size": _GIB, "ranks": []}}, False),
                ({"donor": {"size": _GIB, "ranks": [1, 1]}}, False),
                ({"donor": {"size": _GIB, "ranks": [-1]}}, False),
                ({"donor": {"size": _GIB, "ranks": [True]}}, False),
                ({}, False),
                ({"donor": {"size": 1}}, False),
                ({"level": {"size": 0}}, False),
                ({"cache_size": _GIB}, False),
                ({"level": {"size": 1, "expected": {"num_donors": 2}}}, False),
                ({"level": {"size": 1, "expected": {"num_donors": 2, "claim_size": _GIB}}}, True),
                (
                    {"level": {"size": 1}, "transport": {"kind": "nixl", "transfer_timeout_s": 5}},
                    True,
                ),
                (
                    {
                        "level": {"size": 1},
                        "transport": {"kind": "fabric", "transfer_timeout_s": 5},
                    },
                    False,
                ),
                (
                    {"level": {"size": 1}, "transport": {"kind": "fabric", "ucx_devices": "m:1"}},
                    False,
                ),
                (
                    {
                        "donor": {"size": _GIB},
                        "transport": {"kind": "nixl", "donor_reserve_size": 0},
                    },
                    False,
                ),
                (
                    {
                        "donor": {"size": _GIB},
                        "transport": {"kind": "fabric", "donor_reserve_size": 0},
                    },
                    True,
                ),
                ({"donor": {"size": _GIB}, "transport": {"kind": "rdma"}}, False),
            )
        ),
        # KvCacheConfig
        (
            "kv_cache_config",
            {
                "remote_cache_config": {"directory": "d", "level": {"size": 1}},
                "disk_cache_size": 1,
                "disk_cache_path": str(_REPO_ROOT),
            },
            False,
        ),
        (
            "kv_cache_config",
            {
                "remote_cache_config": {"directory": "d", "donor": {"size": _GIB}},
                "disk_cache_size": 1,
                "disk_cache_path": str(_REPO_ROOT),
            },
            True,
        ),
        (
            "kv_cache_config",
            {
                "remote_cache_config": {"directory": "d", "level": {"size": 1}},
                "use_kv_cache_manager_v2": False,
            },
            False,
        ),
        (
            "kv_cache_config",
            {
                "remote_cache_config": {"directory": "d", "level": {"size": 1}},
                "enable_kv_pool_rebalance": True,
            },
            False,
        ),
        (
            "kv_cache_config",
            {
                "remote_cache_config": {"directory": "d", "donor": {"size": _GIB}},
                "enable_kv_pool_rebalance": True,
            },
            True,
        ),
        *(
            (
                "kv_cache_config",
                {
                    "remote_cache_config": {
                        "directory": "d",
                        "level": {"size": 1},
                        "transport": {"kind": "nixl", "ucx_devices": devices},
                    }
                },
                valid,
            )
            for devices, valid in (
                ("mlx5_0", True),
                ("mlx5_0:1, mlx5_{GPU}", True),
                ("mlx5_0:", True),
                ("mlx5_0:2", False),
                ("mlx5_0::1", False),
                ("mlx5_0,,mlx5_1", False),
                (":1", False),
                ("", False),
            )
        ),
        ("kv_cache_config", {"defer_generation_only_release": True}, True),
        (
            "kv_cache_config",
            {"defer_generation_only_release": True, "use_kv_cache_manager_v2": False},
            False,
        ),
        ("kv_cache_config", {"disagg_gen_prealloc_tokens": 0}, True),
        ("kv_cache_config", {"disagg_gen_prealloc_tokens": 96}, True),
        ("kv_cache_config", {"disagg_gen_prealloc_tokens": -1}, False),
        ("kv_cache_config", {"disagg_gen_prealloc_tokens": True}, False),
        (
            "kv_cache_config",
            {"disagg_gen_prealloc_tokens": 96, "use_kv_cache_manager_v2": False},
            False,
        ),
        # BlockReuseConfig
        (
            "kv_cache_config",
            {"block_reuse_config": {"policy": "per_conversation", "drop_extended_turns": True}},
            True,
        ),
        (
            "kv_cache_config",
            {"block_reuse_config": {"policy": "per_request", "drop_extended_turns": False}},
            True,
        ),
        ("kv_cache_config", {"block_reuse_config": {"drop_extended_turns": False}}, True),
        ("kv_cache_config", {"block_reuse_config": {"drop_extended_turns": True}}, False),
        (
            "kv_cache_config",
            {"block_reuse_config": {"policy": "per_request", "drop_extended_turns": True}},
            False,
        ),
        # AttentionDpConfig
        (
            "attention_dp_config",
            {
                "kv_cache_routing_conversation_affinity": True,
                "kv_cache_routing_new_conv_placement": "least_prefill",
                "kv_cache_routing_cached_token_weight": 0.01,
                "kv_cache_routing_cached_token_threshold": 24576,
            },
            True,
        ),
        ("attention_dp_config", {"kv_cache_routing_cached_token_weight": -0.1}, False),
        ("attention_dp_config", {"kv_cache_routing_cached_token_weight": 1.01}, False),
        ("attention_dp_config", {"kv_cache_routing_cached_token_threshold": -1}, False),
        (
            "attention_dp_config",
            {
                "kv_cache_routing_conversation_affinity": True,
                "kv_cache_routing_home_wait_rounds": 4,
            },
            True,
        ),
        ("attention_dp_config", {"kv_cache_routing_home_wait_rounds": 4}, False),
        (
            "attention_dp_config",
            {
                "kv_cache_routing_conversation_affinity": True,
                "kv_cache_routing_home_wait_rounds": 4,
                "kv_cache_routing_strict_conversation_affinity": True,
            },
            False,
        ),
        ("attention_dp_config", {"enable_work_aware_routing": True}, True),
        (
            "attention_dp_config",
            {"enable_work_aware_routing": True, "enable_kv_cache_aware_routing": False},
            True,
        ),
        (
            "attention_dp_config",
            {"enable_work_aware_routing": False, "kv_cache_routing_conversation_affinity": True},
            True,
        ),
        *(
            ("attention_dp_config", {"enable_work_aware_routing": True, other: True}, False)
            for other in (
                "enable_kv_cache_aware_routing",
                "kv_cache_routing_conversation_affinity",
                "enable_kv_balanced_admission",
            )
        ),
        # SchedulerConfig
        ("scheduler_config", {"context_demote_uncached_tokens": None}, True),
        (
            "scheduler_config",
            {"context_demote_uncached_tokens": 0, "context_demote_max_iters": 0},
            True,
        ),
        (
            "scheduler_config",
            {"context_demote_uncached_tokens": 24576, "context_demote_max_iters": 24},
            True,
        ),
        ("scheduler_config", {"context_demote_uncached_tokens": -1}, False),
        ("scheduler_config", {"context_demote_max_iters": -1}, False),
        (
            "scheduler_config",
            {"waiting_queue_policy": "priority", "waiting_queue_max_wait_s": 30},
            True,
        ),
        (
            "scheduler_config",
            {"waiting_queue_policy": "priority", "waiting_queue_max_wait_s": None},
            True,
        ),
        ("scheduler_config", {"waiting_queue_max_wait_s": None}, True),
        ("scheduler_config", {"waiting_queue_max_wait_s": 30}, False),
        (
            "scheduler_config",
            {"waiting_queue_policy": "fcfs", "waiting_queue_max_wait_s": 60},
            False,
        ),
        ("scheduler_config", {"context_chunk_cap": None}, True),
        (
            "scheduler_config",
            {"context_chunk_cap": {"max_tokens_per_request": 16384}},
            True,
        ),
        (
            "scheduler_config",
            {
                "context_chunk_cap": {
                    "max_tokens_per_request": 16384,
                    "min_waiting_requests": 0,
                }
            },
            True,
        ),
        (
            "scheduler_config",
            {"context_chunk_cap": {"max_tokens_per_request": 0}},
            False,
        ),
        (
            "scheduler_config",
            {
                "context_chunk_cap": {
                    "max_tokens_per_request": 16384,
                    "min_waiting_requests": -1,
                }
            },
            False,
        ),
        (
            "scheduler_config",
            {"context_chunk_cap": {"min_waiting_requests": 12}},
            False,
        ),
        (
            "scheduler_config",
            {
                "context_chunk_cap": {
                    "max_tokens_per_request": 16384,
                    "unknown_field": 1,
                }
            },
            False,
        ),
    ],
)
def test_cross_field_rules_match_runtime(
    schemas: dict[str, dict], section: str, config: dict, valid: bool
) -> None:
    """Both schemas accept remote cache, attention-DP routing and waiting-queue options exactly when the models do."""
    from tensorrt_llm.llmapi.llm_args import AttentionDpConfig, KvCacheConfig, SchedulerConfig

    model = {
        "kv_cache_config": KvCacheConfig,
        "attention_dp_config": AttentionDpConfig,
        "scheduler_config": SchedulerConfig,
    }[section]
    if valid:
        model(**config)
    else:
        with pytest.raises(ValueError):
            model(**config)

    for filename in (generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA):
        validator = Draft202012Validator(schemas[filename])
        assert validator.is_valid({section: config}) == valid, filename
        if filename == generator.DISAGG_SCHEMA:
            assert validator.is_valid({"generation_servers": {section: config}}) == valid


@pytest.mark.parametrize(
    "fields, valid",
    [
        ({"host_tier_chain": True, "exclusive_pool": True}, True),
        ({"exclusive_pool": False}, True),
        ({"exclusive_pool": True}, False),
        ({"host_tier_chain": False, "exclusive_pool": True}, False),
        ({"host_tier_chain": True, "exclusive_pool": True, "exclusive_delete_delay_s": 20}, True),
        ({"host_tier_chain": True, "exclusive_pool": True, "exclusive_delete_delay_s": 0}, False),
        ({"host_tier_chain": True, "exclusive_pool": True, "exclusive_delete_delay_s": -1}, False),
    ],
)
def test_mooncake_chain_options_need_the_chain(
    schemas: dict[str, dict], fields: dict, valid: bool
) -> None:
    from tensorrt_llm.llmapi.llm_args import MooncakeStoreConfig

    block = {"pool": "127.0.0.1:50051", "model_key": "model", **fields}
    if valid:
        MooncakeStoreConfig(**block)
    else:
        with pytest.raises(ValueError):
            MooncakeStoreConfig(**block)

    config = {"kv_connector_config": {"connector": "mooncake-store", "mooncake_store": block}}
    for filename in (generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA):
        validator = Draft202012Validator(schemas[filename])
        assert validator.is_valid(config) == valid, filename
        if filename == generator.DISAGG_SCHEMA:
            assert validator.is_valid({"generation_servers": config}) == valid


_DONOR_LATE_AUTO = {
    "host_budget_per_gpu": "256GiB",
    "store_per_gpu": "192GiB",
    "process_peak_per_gpu": "24GiB",
    "head_process_peak_per_gpu": "61GiB",
}


@pytest.mark.parametrize(
    ("config", "valid"),
    [
        ({"late_size_per_node": "auto", "late_auto": _DONOR_LATE_AUTO}, True),
        ({"late_size_per_node": "64GiB"}, True),
        ({"startup_size_per_node": "64GiB", "numa_nodes": [0, 1]}, True),
        ({"late_size_per_node": "auto"}, False),
        ({"late_size_per_node": "64GiB", "late_auto": _DONOR_LATE_AUTO}, False),
        ({"late_auto": _DONOR_LATE_AUTO}, False),
        ({"startup_size_per_node": "64GiB", "numa_nodes": []}, False),
        ({"startup_size_per_node": "64GiB", "numa_nodes": [0, 0]}, False),
        ({"startup_size_per_node": "64GiB", "protocol": "tcp"}, False),
        ({"startup_size_per_node": "64GiB", "protocol": "nvlink"}, True),
        ({"startup_size_per_node": "64GiB", "master_timeout": 0.5}, True),
        ({"startup_size_per_node": "64GiB", "master_timeout": 0}, False),
        ({"startup_size_per_node": "64GiB", "master_timeout": -1}, False),
        ({"startup_size_per_node": "64GiB", "local_buffer_size": 0}, False),
        ({"startup_size_per_node": -1}, False),
        ({"hbm_lend_size_per_gpu": "16GiB"}, True),
        ({"startup_size_per_node": "64GiB", "hbm_lend_size_per_gpu": 0}, True),
        ({"hbm_lend_size_per_gpu": -1}, False),
        ({"hbm_lend_size_per_gpu": "16GiB", "hbm_lend_bridge_path": "/opt/bridge.so"}, True),
        # Some amount is lent: a zero GPU lend is fine beside a host one.
        ({"late_size_per_node": "64GiB", "hbm_lend_size_per_gpu": 0}, True),
        ({"hbm_lend_size_per_gpu": 0}, False),
        ({"startup_size_per_node": "0GiB"}, False),
        ({}, False),
        # String sizes are a magnitude with a binary unit, as parse_size reads them.
        ({"hbm_lend_size_per_gpu": "16GB"}, False),
        ({"hbm_lend_size_per_gpu": "auto"}, False),
        ({"hbm_lend_size_per_gpu": "-1"}, False),
        ({"startup_size_per_node": "0.5GiB"}, True),
        ({"hbm_lend_size_per_gpu": "16GiB", "hbm_lend_bridge_path": 5}, False),
        (
            {"late_size_per_node": "auto", "late_auto": {**_DONOR_LATE_AUTO, "granularity": 0}},
            False,
        ),
        (
            {"late_size_per_node": "auto", "late_auto": {**_DONOR_LATE_AUTO, "head_hosts": []}},
            False,
        ),
        (
            {"late_size_per_node": "auto", "late_auto": {**_DONOR_LATE_AUTO, "head_hosts": [" "]}},
            False,
        ),
        (
            {"late_size_per_node": "auto", "late_auto": {**_DONOR_LATE_AUTO, "head_hosts": ["h"]}},
            True,
        ),
    ],
)
def test_store_host_donor_rules_match_runtime(
    schemas: dict[str, dict], config: dict, valid: bool
) -> None:
    """Both schemas accept a store_host_donor section exactly when the model does."""
    from tensorrt_llm.llmapi.llm_args import StoreHostDonorConfig

    if valid:
        StoreHostDonorConfig(**config)
    else:
        with pytest.raises(ValueError):
            StoreHostDonorConfig(**config)

    for filename in (generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA):
        validator = Draft202012Validator(schemas[filename])
        assert validator.is_valid({"store_host_donor": config}) == valid, filename
        if filename == generator.DISAGG_SCHEMA:
            assert validator.is_valid({"generation_servers": {"store_host_donor": config}}) == valid


@pytest.mark.parametrize(
    ("config", "valid"),
    [
        ({"kv_cache_config": {"defer_generation_only_release": True}}, True),
        (
            {
                "kv_cache_config": {"defer_generation_only_release": True},
                "disable_overlap_scheduler": False,
                "pipeline_parallel_size": 1,
            },
            True,
        ),
        (
            {
                "kv_cache_config": {"defer_generation_only_release": True},
                "disable_overlap_scheduler": True,
            },
            False,
        ),
        (
            {
                "kv_cache_config": {"defer_generation_only_release": True},
                "pipeline_parallel_size": 2,
            },
            False,
        ),
        (
            {
                "kv_cache_config": {"defer_generation_only_release": False},
                "disable_overlap_scheduler": True,
            },
            True,
        ),
        ({"disable_overlap_scheduler": True, "pipeline_parallel_size": 2}, True),
    ],
)
def test_deferred_release_launch_rule_matches_runtime(
    schemas: dict[str, dict], config: dict, valid: bool
) -> None:
    """Both schemas accept defer_generation_only_release with the overlap loop exactly when TorchLlmArgs does."""
    from types import SimpleNamespace

    from tensorrt_llm.llmapi.llm_args import KvCacheConfig, TorchLlmArgs

    kv_cache_config = config.get("kv_cache_config") or {}
    args = SimpleNamespace(
        kv_cache_config=KvCacheConfig(**kv_cache_config),
        disable_overlap_scheduler=config.get("disable_overlap_scheduler", False),
        pipeline_parallel_size=config.get("pipeline_parallel_size", 1),
    )
    if valid:
        TorchLlmArgs.validate_defer_generation_only_release(args)
    else:
        with pytest.raises(ValueError, match="defer_generation_only_release"):
            TorchLlmArgs.validate_defer_generation_only_release(args)

    for filename in (generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA):
        validator = Draft202012Validator(schemas[filename])
        assert validator.is_valid(config) == valid, filename
        if filename == generator.DISAGG_SCHEMA:
            for section in ("context_servers", "generation_servers"):
                assert validator.is_valid({section: config}) == valid, section


_COMPARES_TWO_SIZES = "runtime-only: the rule compares two sizes"


@pytest.mark.parametrize(
    ("config", "runtime_only"),
    [
        ({"tensor_parallel_size": 2, "multimodal_config": {"encoder_data_parallel_size": 2}}, None),
        (
            {"pipeline_parallel_size": 2, "multimodal_config": {"encoder_data_parallel_size": 1}},
            None,
        ),
        (
            {"context_parallel_size": 2, "multimodal_config": {"encoder_data_parallel_size": 1}},
            None,
        ),
        (
            {
                "pipeline_parallel_size": 2,
                "multimodal_config": {"encoder_data_parallel_size": None},
            },
            None,
        ),
        ({"orchestrator_type": "ray", "multimodal_config": {}}, None),
        (
            {"orchestrator_type": "ray", "multimodal_config": {"encoder_data_parallel_size": None}},
            None,
        ),
        (
            {
                "orchestrator_type": "ray",
                "tensor_parallel_size": 2,
                "multimodal_config": {"encoder_data_parallel_size": 1},
            },
            None,
        ),
        (
            {
                "orchestrator_type": "ray",
                "tensor_parallel_size": 2,
                "multimodal_config": {"encoder_data_parallel_size": 2},
            },
            None,
        ),
        (
            {
                "orchestrator_type": "ray",
                "tensor_parallel_size": 4,
                "multimodal_config": {"encoder_data_parallel_size": 2},
            },
            _COMPARES_TWO_SIZES,
        ),
        (
            {
                "tensor_parallel_size": 2,
                "enable_attention_dp": True,
                "mm_encoder_only": True,
                "multimodal_config": {"encoder_data_parallel_size": 2},
            },
            None,
        ),
        (
            {
                "tensor_parallel_size": 2,
                "enable_attention_dp": False,
                "mm_encoder_only": True,
                "multimodal_config": {"encoder_data_parallel_size": 2},
            },
            None,
        ),
        ({"mm_encoder_only": True, "multimodal_config": {"encoder_data_parallel_size": 1}}, None),
        (
            {
                "tensor_parallel_size": 2,
                "enable_attention_dp": False,
                "multimodal_config": {
                    "encoder_data_parallel_size": 2,
                    "encoder_cuda_graph": {"image": {"max_batch_size": 1}},
                },
            },
            None,
        ),
        (
            {
                "tensor_parallel_size": 2,
                "enable_attention_dp": False,
                "disable_mm_encoder": True,
                "multimodal_config": {
                    "encoder_data_parallel_size": 2,
                    "encoder_side_stream_max_ahead": 1,
                },
            },
            None,
        ),
        (
            {"tensor_parallel_size": 3, "multimodal_config": {"encoder_data_parallel_size": 2}},
            _COMPARES_TWO_SIZES,
        ),
        (
            {
                "tensor_parallel_size": 2,
                "enable_attention_dp": True,
                "multimodal_config": {
                    "encoder_data_parallel_size": 1,
                    "encoder_side_stream_max_ahead": 1,
                },
            },
            None,
        ),
    ],
)
def test_encoder_parallel_launch_rules_match_runtime(
    schemas: dict[str, dict], config: dict, runtime_only: str | None
) -> None:
    """Both schemas reject an encoder parallel config as TorchLlmArgs does, where they can tell."""
    from tensorrt_llm.llmapi.llm_args import MultimodalConfig, TorchLlmArgs

    args = SimpleNamespace(
        multimodal_config=MultimodalConfig(**config["multimodal_config"]),
        tensor_parallel_size=config.get("tensor_parallel_size", 1),
        pipeline_parallel_size=config.get("pipeline_parallel_size", 1),
        context_parallel_size=config.get("context_parallel_size", 1),
        orchestrator_type=config.get("orchestrator_type"),
        enable_attention_dp=config.get("enable_attention_dp", False),
        mm_encoder_only=config.get("mm_encoder_only", False),
    )
    try:
        TorchLlmArgs._validate_encoder_data_parallel(args)
    except ValueError:
        valid = False
    else:
        valid = True
    schema_valid = _schema_verdict(valid, runtime_only)

    for filename in (generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA):
        validator = Draft202012Validator(schemas[filename])
        assert validator.is_valid(config) == schema_valid, filename
        if filename == generator.DISAGG_SCHEMA:
            for section in ("context_servers", "generation_servers"):
                assert validator.is_valid({section: config}) == schema_valid, section


_PROMPT_TAIL = {
    "gen_prompt_tail_tokens": 8192,
    "kv_cache_config": {"enable_block_reuse": False},
    "cache_transceiver_config": {"backend": "NIXL", "transceiver_runtime": "PYTHON"},
}
_GVR_EMISSION = {
    "algorithm": "csa2",
    "enable_heuristic_topk": True,
    "use_self_sampling_topk": False,
    "use_gvr_emission": True,
}


@pytest.mark.parametrize(
    ("config", "error"),
    [
        (_PROMPT_TAIL, None),
        # KV cache manager V2 never replays a prefill on a disaggregated server.
        (
            {**_PROMPT_TAIL, "scheduler_config": {"capacity_scheduler_policy": "MAX_UTILIZATION"}},
            None,
        ),
        ({**_PROMPT_TAIL, "kv_cache_config": {}}, "KV cache block reuse"),
        (
            {
                **_PROMPT_TAIL,
                "cache_transceiver_config": {"backend": "NIXL", "transceiver_runtime": "CPP"},
            },
            "transceiver runtime other than PYTHON",
        ),
        (
            {
                **_PROMPT_TAIL,
                "kv_cache_config": {"enable_block_reuse": False, "use_kv_cache_manager_v2": False},
                "scheduler_config": {"capacity_scheduler_policy": "MAX_UTILIZATION"},
            },
            "KV cache manager V1",
        ),
        ({**_PROMPT_TAIL, "speculative_config": {"decoding_type": "AUTO"}}, "AUTO drafters"),
        (
            {"sparse_attention_config": {**_GVR_EMISSION, "use_cute_dsl_paged_mqa_logits": True}},
            None,
        ),
        ({"sparse_attention_config": _GVR_EMISSION}, "use_cute_dsl_paged_mqa_logits=True"),
        (
            {
                "moe_config": {
                    "load_balancer": {
                        "num_slots": 288,
                        "layer_updates_per_iter": 1,
                        "warmup_placement": _WARMUP_PLACEMENT,
                    }
                }
            },
            "needs layer_updates_per_iter 0",
        ),
    ],
)
def test_cross_field_rules_reject_at_config_time(
    schemas: dict[str, dict], tmp_path: Path, config: dict, error: str | None
) -> None:
    """The schema checks each field alone; the runtime config also rejects these combinations."""
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

    Draft202012Validator(schemas[generator.SERVE_SCHEMA]).validate(config)
    if error is None:
        TorchLlmArgs(model=tmp_path, gpus_per_node=1, **config)
    else:
        with pytest.raises(ValueError, match=error):
            TorchLlmArgs(model=tmp_path, gpus_per_node=1, **config)


@pytest.mark.parametrize(
    ("backend", "valid"),
    [
        ("VANILLA", True),
        ("TRTLLM", True),
        ("FLASHINFER", True),
        ("vanilla", True),
        ("fLaShInFeR", True),
        ("VANILLA\n", False),
        ("SDPA", False),
        ("FLASH_ATTENTION_2", False),
        ("unknown", False),
        (None, False),
        (1, False),
    ],
)
def test_encoder_attention_backend_schema(
    schemas: dict[str, dict], backend: object, valid: bool
) -> None:
    config = {"multimodal_config": {"encoder_attention_backend": {"vision": backend}}}
    errors = list(Draft202012Validator(schemas[generator.SERVE_SCHEMA]).iter_errors(config))
    assert (not errors) == valid, [error.message for error in errors]


@pytest.mark.parametrize(
    ("options", "helper_slot_mode", "valid"),
    [
        ({"enable_attention_dp": True}, "per_layer_resident", True),
        ({}, "per_layer_resident", True),  # --enable_attention_dp may come from the CLI.
        ({"prefill_cuda_graph_backend": "disabled"}, "shared_banks", True),
        ({"prefill_cuda_graph_backend": "piecewise"}, "per_layer_resident", False),
        (
            {
                "prefill_cuda_graph_backend": None,
                "torch_compile_config": {"enable_piecewise_cuda_graph": True},
            },
            "per_layer_resident",
            False,
        ),
        # --set prefill_capture_num_tokens=[8192] may supply the bucket.
        ({"prefill_capture_num_tokens": None}, "per_layer_resident", True),
        ({"prefill_capture_num_tokens": [4096, 8192]}, "per_layer_resident", False),
        ({"enable_attention_dp": False}, "per_layer_resident", False),
        ({"enable_attention_dp": True}, "shared_banks", True),
    ],
)
def test_per_layer_dynamic_eplb_prefill_schema(
    schemas: dict[str, dict], options: dict, helper_slot_mode: str, valid: bool
) -> None:
    load_balancer = {
        "mode": "per_layer_dynamic",
        "num_slots": 320,
        "helper_slot_mode": helper_slot_mode,
    }
    config = {
        "moe_config": {"load_balancer": load_balancer},
        "prefill_cuda_graph_backend": "breakable",
        "prefill_capture_num_tokens": [8192],
        **options,
    }
    config = {name: value for name, value in config.items() if value is not None}
    errors = list(Draft202012Validator(schemas[generator.SERVE_SCHEMA]).iter_errors(config))
    assert (not errors) == valid, [error.message for error in errors]


@pytest.mark.parametrize(("planner", "valid"), [("halo_r", True), ("halo_q", False), (None, False)])
def test_per_layer_dynamic_eplb_breakable_bucket_applies_to_parent_graph_planners(
    schemas: dict[str, dict], planner: str | None, valid: bool
) -> None:
    """Only a planner that joins the parent MoE graph needs the 8192 bucket and attention DP."""
    load_balancer = {"mode": "per_layer_dynamic", "num_slots": 320}
    if planner is not None:
        load_balancer["planner"] = planner
    config = {
        "moe_config": {"load_balancer": load_balancer},
        "prefill_cuda_graph_backend": "breakable",
        "prefill_capture_num_tokens": [4096],
        "enable_attention_dp": False,
    }
    errors = list(Draft202012Validator(schemas[generator.SERVE_SCHEMA]).iter_errors(config))
    assert (not errors) == valid, [error.message for error in errors]


@pytest.mark.parametrize("filename", [generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA])
@pytest.mark.parametrize("value,valid", [(None, True), (1, True), (0, False), (1.5, False)])
def test_dflash_spec_dec_variant_schema(schemas, filename, value, valid) -> None:
    config = {"speculative_config": {"decoding_type": "DFlash", "spec_dec_variant": value}}
    if filename == generator.DISAGG_SCHEMA:
        config = {"context_servers": config}
    errors = list(Draft202012Validator(schemas[filename]).iter_errors(config))
    assert (not errors) == valid, [error.message for error in errors]


@pytest.mark.parametrize("filename", [generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA])
@pytest.mark.parametrize(
    "field,value,valid",
    [
        ("context_kv_only", False, True),
        ("context_kv_only", True, True),
        ("context_kv_only", "invalid", False),
        ("context_kv_dtype", "auto", True),
        ("context_kv_dtype", "fp8", False),
    ],
)
def test_dspark_context_kv_schema(
    schemas: dict[str, dict], filename: str, field: str, value: bool | str, valid: bool
) -> None:
    config = {"speculative_config": {"decoding_type": "DSpark", "max_draft_len": 7, field: value}}
    if filename == generator.DISAGG_SCHEMA:
        config = {"context_servers": config}
    errors = list(Draft202012Validator(schemas[filename]).iter_errors(config))
    assert (not errors) == valid, [error.message for error in errors]


def _assert_serving_fields_in_schema(source: str, function_name: str, properties: dict) -> None:
    """Check literal top-level config accesses, without tracing aliases or dynamic keys."""
    function = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == function_name
    )
    config_names = {"llm_args", "llm_args_dict", "llm_args_extra_dict", "raw_llm_args_extra_dict"}
    helpers = {"_pop_bool_config_option"}
    fields = set()
    for node in ast.walk(function):
        mapping = key = None
        if isinstance(node, ast.Call) and node.args:
            if isinstance(node.func, ast.Attribute) and node.func.attr in {
                "get",
                "pop",
                "setdefault",
            }:
                mapping, key = node.func.value, node.args[0]
            elif isinstance(node.func, ast.Name) and node.func.id in helpers and len(node.args) > 1:
                mapping, key = node.args[:2]
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
            mapping, key = node.value, node.slice
        if (
            isinstance(mapping, ast.Name)
            and mapping.id in config_names
            and isinstance(key, ast.Constant)
            and isinstance(key.value, str)
        ):
            fields.add(key.value)
    assert fields, f"No recognized config accesses in {function_name}; update the coverage guard."
    missing = fields - properties.keys()
    assert not missing, (
        f"Serving YAML fields missing from schema in {function_name}: {sorted(missing)}. "
        "Update generate_serve_schema() and regenerate the schemas."
    )


@pytest.mark.parametrize(
    ("filename", "function_name"),
    [
        ("tensorrt_llm/commands/serve.py", "serve"),
        ("tensorrt_llm/llmapi/llm_args.py", "update_llm_args_with_extra_dict"),
    ],
)
def test_serving_yaml_fields_have_schema(
    schemas: dict[str, dict], filename: str, function_name: str
) -> None:
    _assert_serving_fields_in_schema(
        (_REPO_ROOT / filename).read_text(encoding="utf-8"),
        function_name,
        schemas[generator.SERVE_SCHEMA]["properties"],
    )


@pytest.mark.parametrize(
    "access",
    [
        'raw_llm_args_extra_dict.get("new_serving_option")',
        'llm_args_extra_dict.pop("new_serving_option", None)',
        'llm_args_dict.setdefault("new_serving_option", False)',
        'llm_args["new_serving_option"]',
        '_pop_bool_config_option(llm_args_extra_dict, "new_serving_option")',
        'validate_internal_request_auth_key(llm_args_extra_dict.pop("new_serving_option", None))',
    ],
)
def test_serving_field_guard_detects_new_fields(access: str) -> None:
    source = f"def serve():\n    def _serve_llm():\n        {access}\n"
    with pytest.raises(AssertionError, match="Serving YAML fields missing.*new_serving_option"):
        _assert_serving_fields_in_schema(source, "serve", {})
    _assert_serving_fields_in_schema(source, "serve", {"new_serving_option": {}})


def test_serving_field_guard_ignores_unrelated_and_nested_keys() -> None:
    source = """
def serve():
    request.get("not_a_config_field")
    _pop_bool_config_option(other_mapping, "not_a_config_field")
    llm_args.get(dynamic_key)
    llm_args["internal_only_field"] = True
    llm_args["kv_cache_config"]["nested_field"]
"""
    _assert_serving_fields_in_schema(source, "serve", {"kv_cache_config": {}})


def test_serving_field_guard_rejects_empty_scan() -> None:
    with pytest.raises(AssertionError, match="No recognized config accesses"):
        _assert_serving_fields_in_schema("def serve(): pass", "serve", {})


def _assert_model_fields_in_schema(model: type[BaseModel], properties: dict) -> None:
    """Guard top-level model input names, including validation aliases."""
    expected = set()
    for name, field in model.model_fields.items():
        alias = field.validation_alias or name
        aliases = alias if isinstance(alias, AliasChoices) else AliasChoices(alias)
        expected.update(path[0] for path in aliases.convert_to_aliases())
        if model.model_config.get("validate_by_name", model.model_config.get("populate_by_name")):
            expected.add(name)
    missing = expected - properties.keys()
    assert not missing, f"Model fields/aliases missing from schema: {sorted(missing)}"


def test_llm_model_fields_have_schema(schemas: dict[str, dict]) -> None:
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

    disagg = schemas[generator.DISAGG_SCHEMA]
    for schema in (
        schemas[generator.SERVE_SCHEMA],
        disagg,
        disagg["$defs"]["DisaggServerBlock"],
    ):
        _assert_model_fields_in_schema(TorchLlmArgs, schema["properties"])


@pytest.mark.parametrize("filename", [generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA])
@pytest.mark.parametrize(
    ("config_name", "algorithm"),
    [("DeepSeekSparseAttentionConfig", "dsa"), ("DeepSeekV4SparseAttentionConfig", "deepseek_v4")],
)
@pytest.mark.parametrize("enabled", [None, False, True])
def test_sparse_offload_indexer_default(
    schemas: dict[str, dict], filename: str, config_name: str, algorithm: str, enabled: bool | None
) -> None:
    from tensorrt_llm.llmapi.llm_args import (
        DeepSeekSparseAttentionConfig,
        DeepSeekV4SparseAttentionConfig,
    )

    config_cls = {
        "dsa": DeepSeekSparseAttentionConfig,
        "deepseek_v4": DeepSeekV4SparseAttentionConfig,
    }[algorithm]
    sparse_config: dict[str, str | bool] = {"algorithm": algorithm}
    if enabled is not None:
        sparse_config["enable_kv_cache_offload"] = enabled
    schema = schemas[filename]
    definition = schema["$defs"][config_name]
    field = "use_cute_dsl_paged_mqa_logits"
    assert definition["properties"][field]["default"] is True
    assert config_cls.model_validate(sparse_config).use_cute_dsl_paged_mqa_logits is True
    validator = Draft202012Validator(schema)
    assert validator.is_valid({"sparse_attention_config": sparse_config})
    for value in (False, True):
        explicit = {**sparse_config, field: value}
        assert validator.is_valid({"sparse_attention_config": explicit})
        assert config_cls.model_validate(explicit).use_cute_dsl_paged_mqa_logits is value
    for invalid in (None, "invalid", 2):
        assert not validator.is_valid(
            {"sparse_attention_config": {**sparse_config, field: invalid}}
        )


@pytest.mark.parametrize("filename", [generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA])
@pytest.mark.parametrize(
    "values,valid",
    [
        ({}, True),
        ({"enable_kv_cache_offload": False}, True),
        ({"enable_kv_cache_offload": True}, False),
        ({"implementation": "msa", "enable_kv_cache_offload": True}, True),
        (
            {
                "implementation": "msa",
                "enable_kv_cache_offload": True,
                "kv_cache_offload_config": {"gpu_cache_factor": 1.0, "host_history_size": 1 << 30},
            },
            True,
        ),
        (
            {
                "implementation": "msa",
                "enable_kv_cache_offload": True,
                "sparse_disable_index_value": False,
            },
            False,
        ),
        (
            {"implementation": "msa", "enable_kv_cache_offload": True, "sparse_topk_blocks": 16},
            True,
        ),
        (
            {"implementation": "msa", "enable_kv_cache_offload": True, "sparse_topk_blocks": 8},
            False,
        ),
        (
            {"implementation": "msa", "enable_kv_cache_offload": True, "sparse_topk_blocks": 0},
            False,
        ),
        (
            {"implementation": "msa", "enable_kv_cache_offload": True, "sparse_block_size": 64},
            False,
        ),
        (
            {
                "implementation": "msa",
                "enable_kv_cache_offload": True,
                "kv_cache_offload_config": {"gpu_cache_factor": 0.5},
            },
            False,
        ),
        (
            {"implementation": "msa", "kv_cache_offload_config": {"host_history_size": 1 << 30}},
            False,
        ),
        ({"enable_kv_cache_offload": None}, False),
        ({"enable_kv_cache_offload": "invalid"}, False),
    ],
)
def test_minimax_m3_offload_schema_matches_validation(
    schemas: dict[str, dict], filename: str, values: dict, valid: bool
) -> None:
    from tensorrt_llm.llmapi.llm_args import MiniMaxM3SparseAttentionConfig

    sparse = {"algorithm": "minimax_m3", **values}
    assert (
        Draft202012Validator(schemas[filename]).is_valid({"sparse_attention_config": sparse})
        == valid
    )
    if valid:
        config = MiniMaxM3SparseAttentionConfig.model_validate(sparse)
        assert (config.get_kv_cache_offload_config() is not None) == bool(
            values.get("enable_kv_cache_offload")
        )
    else:
        with pytest.raises(ValueError):
            MiniMaxM3SparseAttentionConfig.model_validate(sparse)


@pytest.mark.parametrize("filename", [generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA])
@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"max_draft_len": 3}, None),
        ({"num_nextn_predict_layers": 3}, None),
        ({"max_draft_len": 3, "num_nextn_predict_layers": 0}, None),
        ({"max_draft_len": 0}, "max_draft_len must be > 0"),
        ({"num_nextn_predict_layers": 0}, "max_draft_len must be > 0"),
        ({"max_draft_len": 3, "use_mtp_vanilla": True}, "Sparse KV cache offload"),
        ({"max_draft_len": 3, "draft_len_schedule": {1: 3, 2: 1}}, "Sparse KV cache offload"),
    ],
)
def test_sparse_offload_linear_mtp_launch(schemas, filename, options, error):
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

    launch = {
        "sparse_attention_config": {"algorithm": "dsa", "enable_kv_cache_offload": True},
        "speculative_config": {"decoding_type": "MTP", **options},
    }
    # The YAML mapping uses strings for keys in JSON Schema.
    schema_input = json.loads(json.dumps(launch))
    validator = Draft202012Validator(schemas[filename])
    assert validator.is_valid(schema_input) == (error is None)
    if filename == generator.DISAGG_SCHEMA:
        assert validator.is_valid({"generation_servers": schema_input}) == (error is None)
    if error is None:
        args = TorchLlmArgs(model="/tmp/dummy_model", skip_tokenizer_init=True, **launch)
        assert args.speculative_config.max_draft_len == 3
    else:
        with pytest.raises(ValueError, match=error):
            TorchLlmArgs(model="/tmp/dummy_model", skip_tokenizer_init=True, **launch)


@pytest.mark.parametrize("filename", [generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA])
@pytest.mark.parametrize(
    ("factor", "draft", "valid"),
    [(0.8, 1, True), (0.1, 6, True), (0.8, None, False), (1.0, None, True), (0.0, 1, False)],
)
def test_sparse_offload_fractional_factor(schemas, filename, factor, draft, valid):
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

    launch = {
        "sparse_attention_config": {
            "algorithm": "dsa",
            "enable_kv_cache_offload": True,
            "kv_cache_offload_config": {"gpu_cache_factor": factor},
        },
    }
    launch["speculative_config"] = (
        {"decoding_type": "MTP", "max_draft_len": draft} if draft is not None else None
    )
    validator = Draft202012Validator(schemas[filename])
    assert validator.is_valid(launch) == valid
    if filename == generator.DISAGG_SCHEMA:
        assert validator.is_valid({"generation_servers": launch}) == valid
        if valid and draft is not None:
            assert validator.is_valid(
                {
                    "speculative_config": launch["speculative_config"],
                    "generation_servers": {
                        "sparse_attention_config": launch["sparse_attention_config"]
                    },
                }
            )
    if valid:
        TorchLlmArgs(model="/tmp/dummy_model", skip_tokenizer_init=True, **launch)
    else:
        with pytest.raises(ValueError, match="gpu_cache_factor"):
            TorchLlmArgs(model="/tmp/dummy_model", skip_tokenizer_init=True, **launch)


@pytest.mark.parametrize("filename", [generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA])
@pytest.mark.parametrize(
    "config_name", ["DeepSeekSparseAttentionConfig", "DeepSeekV4SparseAttentionConfig"]
)
@pytest.mark.parametrize("enabled", [None, False, True])
@pytest.mark.parametrize(
    "sizing",
    [
        {},
        {"gpu_cache_factor": None},
        {"gpu_cache_factor": 2.0},
        {"gpu_cache_factor": 3.0},
        {"host_history_size": 1 << 30},
    ],
)
def test_shared_sparse_offload_sizing_rule(
    schemas: dict[str, dict],
    filename: str,
    config_name: str,
    enabled: bool | None,
    sizing: dict,
) -> None:
    from tensorrt_llm.llmapi import llm_args

    config_cls = getattr(llm_args, config_name)
    values = {"kv_cache_offload_config": sizing}
    if enabled is not None:
        values["enable_kv_cache_offload"] = enabled
    valid = sizing in ({}, {"gpu_cache_factor": None}, {"gpu_cache_factor": 2.0}) or enabled is True
    schema = {"$ref": f"#/$defs/{config_name}", "$defs": schemas[filename]["$defs"]}
    assert Draft202012Validator(schema).is_valid(values) == valid
    if valid:
        assert (config_cls(**values).get_kv_cache_offload_config() is not None) == bool(enabled)
    else:
        with pytest.raises(ValueError, match="requires enable_kv_cache_offload"):
            config_cls(**values)


def test_model_field_guard_detects_missing_fields_and_aliases() -> None:
    class Config(BaseModel):
        plain: int
        renamed: int = Field(alias="external")
        choice: int | None = Field(default=None, validation_alias=AliasChoices("new", "old"))

    properties = generator._schema_for(Config)["properties"]
    _assert_model_fields_in_schema(Config, properties)
    for name in ("plain", "external", "new", "old"):
        incomplete = {key: value for key, value in properties.items() if key != name}
        with pytest.raises(AssertionError, match=f"missing from schema.*{name}"):
            _assert_model_fields_in_schema(Config, incomplete)


def test_input_schemas_come_from_runtime_validators(schemas: dict[str, dict]) -> None:
    from tensorrt_llm.llmapi.llm_args import BaseLlmArgs, MultimodalConfig, TorchLlmArgs

    model_schema = generator._schema_for(TorchLlmArgs)
    for name in ("env_overrides", "multimodal_config", "cuda_graph_config"):
        assert (
            schemas[generator.SERVE_SCHEMA]["properties"][name] == model_schema["properties"][name]
        )
    assert BaseLlmArgs.coerce_env_overrides_to_str({"FLAG": 1, "OTHER": True}) == {
        "FLAG": "1",
        "OTHER": "True",
    }
    assert isinstance(TorchLlmArgs.init_multimodal_config(None), MultimodalConfig)


@pytest.mark.parametrize(
    ("graph", "mode"),
    [
        ({}, "decode"),
        ({"num_tokens": [8]}, "encode"),
        ({"batch_sizes": [1, 2]}, "decode"),
        ({"batch_sizes": [1, 2], "multi_item_seq_lens": None}, "decode"),
        ({"sampling_variants": ["greedy"], "multi_item_seq_lens": None}, "decode"),
        ({"mode": "encode", "multi_item_seq_lens": None}, "encode"),
        (
            {
                "extra_model_inputs": [
                    {"name": "bias", "shape": ["batch_size"], "dtype": "float32"}
                ],
                "multi_item_seq_lens": None,
            },
            "encode",
        ),
    ],
)
def test_inferred_cuda_graph_mode(
    schemas: dict[str, dict], tmp_path: Path, graph: dict, mode: str
) -> None:
    from tensorrt_llm.llmapi.llm_args import DecodeCudaGraphConfig, TorchLlmArgs

    values = {"cuda_graph_config": copy.deepcopy(graph)}
    if "sampling_variants" in graph:
        values["speculative_config"] = {"decoding_type": "AUTO", "max_draft_len": 3}
    for filename in (generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA):
        Draft202012Validator(schemas[filename]).validate(values)
    config = TorchLlmArgs(model=tmp_path, gpus_per_node=1, **values).cuda_graph_config
    assert config is not None
    assert config.mode == mode
    assert values["cuda_graph_config"] == graph
    if "batch_sizes" in graph:
        assert config.batch_sizes == graph["batch_sizes"]
    if "sampling_variants" in graph:
        assert isinstance(config, DecodeCudaGraphConfig)
        assert config.sampling_variants == graph["sampling_variants"]


@pytest.mark.parametrize(
    ("encode_only", "graph"),
    [
        (False, {"mode": "decode", "multi_item_seq_lens": None}),
        (True, {"sampling_variants": None, "multi_item_seq_lens": None}),
    ],
)
def test_null_layouts_preserve_strict_graph_modes(
    schemas: dict[str, dict], tmp_path: Path, encode_only: bool, graph: dict
) -> None:
    from pydantic import ValidationError

    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

    values = {"encode_only": encode_only, "cuda_graph_config": graph}
    for filename in (generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA):
        assert not Draft202012Validator(schemas[filename]).is_valid(values), filename
    with pytest.raises(ValidationError, match="extra_forbidden"):
        TorchLlmArgs(model=tmp_path, gpus_per_node=1, **values)


@pytest.mark.parametrize(
    ("section", "role"), [("context_servers", "ctx"), ("generation_servers", "gen")]
)
@pytest.mark.parametrize("encode_only", [True, False])
@pytest.mark.parametrize("graph_at_root", [True, False])
def test_disagg_inherited_graph_mode(
    schemas: dict[str, dict],
    tmp_path: Path,
    section: str,
    role: str,
    encode_only: bool,
    graph_at_root: bool,
) -> None:
    from pydantic import ValidationError

    from tensorrt_llm.llmapi.disagg_utils import extract_disagg_cfg
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

    graph = {"multi_item_seq_lens": None, "sampling_variants": None}
    if graph_at_root:
        values = {"cuda_graph_config": graph, section: {"encode_only": encode_only}}
    else:
        values = {"encode_only": encode_only, section: {"cuda_graph_config": graph}}
    validator = Draft202012Validator(schemas[generator.DISAGG_SCHEMA])
    assert validator.is_valid(values) is not encode_only

    workers = extract_disagg_cfg(**copy.deepcopy(values)).server_configs
    args = next(worker.other_args for worker in workers if worker.type == role)
    if encode_only:
        with pytest.raises(ValidationError, match="sampling_variants"):
            TorchLlmArgs(model=tmp_path, gpus_per_node=1, **args)
    else:
        config = TorchLlmArgs(model=tmp_path, gpus_per_node=1, **args).cuda_graph_config
        assert config is not None and config.mode == "decode"


@pytest.mark.parametrize(
    ("section", "remaining"), [("context_servers", "gen"), ("generation_servers", "ctx")]
)
def test_disagg_disabled_encoder_role(
    schemas: dict[str, dict], tmp_path: Path, section: str, remaining: str
) -> None:
    from tensorrt_llm.llmapi.disagg_utils import extract_disagg_cfg
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

    graph = {"multi_item_seq_lens": None, "sampling_variants": None}
    values = {"cuda_graph_config": graph, section: {"num_instances": 0, "encode_only": True}}
    validator = Draft202012Validator(schemas[generator.DISAGG_SCHEMA])
    validator.validate(values)
    (worker,) = extract_disagg_cfg(**copy.deepcopy(values)).server_configs
    assert worker.type == remaining
    args = TorchLlmArgs(model=tmp_path, gpus_per_node=1, **worker.other_args)
    assert args.cuda_graph_config is not None and args.cuda_graph_config.mode == "decode"
    assert not validator.is_valid({**values, section: {"num_instances": 1, "encode_only": True}})


@pytest.mark.parametrize("root", [True, False])
@pytest.mark.parametrize("instances", [0, 1])
def test_disagg_conflicting_encode_only(
    schemas: dict[str, dict], root: bool, instances: int
) -> None:
    from tensorrt_llm.llmapi.disagg_utils import extract_disagg_cfg

    values = {
        "encode_only": root,
        "context_servers": {"num_instances": instances, "encode_only": not root},
    }
    assert not Draft202012Validator(schemas[generator.DISAGG_SCHEMA]).is_valid(values)
    with pytest.raises(ValueError, match="Parameter encode_only"):
        extract_disagg_cfg(**values)


def test_disagg_encoder_graph_scope(schemas: dict[str, dict]) -> None:
    validator = Draft202012Validator(schemas[generator.DISAGG_SCHEMA])
    graph = {"multi_item_seq_lens": None, "sampling_variants": None}
    validator.validate({"cuda_graph_config": graph, "context_servers": None})
    disabled = {"num_instances": 0, "cuda_graph_config": graph}
    validator.validate({"encode_only": True, "context_servers": disabled})
    validator.validate({"context_servers": {**disabled, "encode_only": True}})
    validator.validate(
        {
            "context_servers": {"encode_only": True},
            "generation_servers": {"cuda_graph_config": graph},
        }
    )


@pytest.mark.parametrize(
    ("layouts", "valid"),
    [
        ([[65535, 4]], True),
        (None, True),
        ([], False),
        ([[]], False),
        ([[3]], False),
        ([[65536]], False),
    ],
)
def test_multi_item_cuda_graph_schema_matches_runtime(
    schemas: dict[str, dict], tmp_path: Path, layouts: list[list[int]] | None, valid: bool
) -> None:
    from pydantic import ValidationError

    from tensorrt_llm.llmapi.llm_args import EncodeCudaGraphConfig, TorchLlmArgs

    values = {
        "encode_only": True,
        "cuda_graph_config": {"multi_item_seq_lens": copy.deepcopy(layouts)},
    }
    for filename in (generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA):
        assert Draft202012Validator(schemas[filename]).is_valid(values) == valid, filename
    if not valid:
        with pytest.raises(ValidationError, match="multi_item_seq_lens"):
            TorchLlmArgs(model=tmp_path, gpus_per_node=1, **values)
        return
    config = TorchLlmArgs(model=tmp_path, gpus_per_node=1, **values).cuda_graph_config
    assert isinstance(config, EncodeCudaGraphConfig)
    assert config.multi_item_seq_lens == layouts


def test_yaml_aliases_are_shared(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm.llmapi import llm_args

    monkeypatch.setitem(llm_args.SERVE_CONFIG_ALIASES, "test_revision", "revision")
    properties = generator.generate_serve_schema()["properties"]
    for alias in ("hf_revision", "test_revision"):
        assert properties[alias] == properties["revision"]
        assert llm_args.update_llm_args_with_extra_dict({}, {alias: "branch"}) == {
            "revision": "branch"
        }
        assert llm_args.update_llm_args_with_extra_dict(
            {}, {alias: "branch", "revision": "canonical"}
        ) == {"revision": "canonical"}


@pytest.mark.parametrize(
    ("config_name", "field", "cli_value", "yaml_value"),
    [
        ("kv_cache_config", "dtype", "fp8", "auto"),
        ("multimodal_config", "video_pruning_rate", 0.4, 0.6),
    ],
)
def test_flat_aliases_drive_runtime_and_schema(
    monkeypatch: pytest.MonkeyPatch,
    config_name: str,
    field: str,
    cli_value: object,
    yaml_value: object,
) -> None:
    from tensorrt_llm.llmapi import llm_args

    monkeypatch.setitem(llm_args.SERVE_CLI_CONFIG_FIELDS[config_name], "test_alias", field)
    config = llm_args.build_cli_config(config_name, test_alias=cli_value)
    assert getattr(config, field) == cli_value
    for explicit, expected in (({"test_alias"}, cli_value), (set(), yaml_value)):
        merged = llm_args.update_llm_args_with_extra_dict(
            {config_name: config}, {config_name: {field: yaml_value}}, explicit_cli_keys=explicit
        )
        assert getattr(merged[config_name], field) == expected
    schema = generator.generate_disagg_schema()
    expected = generator._schema_for(type(config))["properties"][field]
    assert schema["properties"]["test_alias"] == expected
    assert schema["$defs"]["DisaggServerBlock"]["properties"]["test_alias"] == expected


@pytest.mark.parametrize(
    ("name", "definition", "field", "valid_values", "invalid_values"),
    [
        (
            "free_gpu_memory_fraction",
            "KvCacheConfig",
            "free_gpu_memory_fraction",
            (None, 0, 0.5, 1),
            (-0.1, 1.1, "bad"),
        ),
        ("kv_cache_dtype", "KvCacheConfig", "dtype", ("auto", "fp8"), (None, 42)),
        (
            "video_pruning_rate",
            "MultimodalConfig",
            "video_pruning_rate",
            (None, 0, 0.5),
            (-0.1, 1, "bad"),
        ),
    ],
)
def test_disagg_flat_fields_reuse_nested_schemas(
    schemas: dict[str, dict],
    name: str,
    definition: str,
    field: str,
    valid_values: tuple,
    invalid_values: tuple,
) -> None:
    schema = schemas[generator.DISAGG_SCHEMA]
    expected = schemas[generator.SERVE_SCHEMA]["$defs"][definition]["properties"][field]
    assert schema["properties"][name] == expected
    assert schema["$defs"]["DisaggServerBlock"]["properties"][name] == expected
    validator = Draft202012Validator(schema)
    for section in (None, "context_servers", "generation_servers"):
        for valid, values in ((True, valid_values), (False, invalid_values)):
            for value in values:
                config = {name: value}
                if section is not None:
                    config = {section: config}
                assert validator.is_valid(config) == valid, config


@pytest.mark.parametrize(
    "value", [None, "example-key", " ", "", 123, False, [], {"key": "secret"}, b"secret"]
)
def test_auth_key_schema_matches_runtime(schemas: dict[str, dict], value: object) -> None:
    from tensorrt_llm.llmapi.disagg_utils import validate_internal_request_auth_key

    valid = value is None or isinstance(value, str) and bool(value)
    if valid:
        assert validate_internal_request_auth_key(value) == value
    else:
        with pytest.raises(ValueError) as error:
            validate_internal_request_auth_key(value)
        assert str(error.value) == "internal_request_auth_key must be a non-empty string"
        assert error.value.__suppress_context__

    config = {"internal_request_auth_key": value}
    for filename in (generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA):
        validator = Draft202012Validator(schemas[filename])
        assert validator.is_valid(config) == valid
        if filename == generator.DISAGG_SCHEMA:
            for section in ("context_servers", "generation_servers"):
                assert validator.is_valid({section: config}) == valid


@pytest.mark.parametrize(
    "name", ["user", "password", "ca_cert", "cert_key", "cert_cert", "record_auth_key"]
)
@pytest.mark.parametrize("value", [None, "example", " ", "", 123, False, ["x"]])
def test_disagg_cluster_etcd_settings_schema_matches_runtime(
    schemas: dict[str, dict], name: str, value: object
) -> None:
    from tensorrt_llm.llmapi.disagg_utils import DisaggClusterConfig

    valid = value is None or isinstance(value, str) and bool(value)
    if not valid:
        with pytest.raises(ValueError) as error:
            DisaggClusterConfig("etcd://localhost:2379", **{name: value})
        assert str(error.value) == f"disagg_cluster {name} must be a non-empty string"

    config = {"disagg_cluster": {"cluster_uri": "etcd://localhost:2379", name: value}}
    for filename in (generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA):
        assert Draft202012Validator(schemas[filename]).is_valid(config) == valid


# Tactic rules a schema cannot express. A row carrying one is refused by the
# runtime and accepted by the schema.
_NO_ID_COMBINES_THEM = "runtime-only: no implementation id combines these segments"
_NO_MATCH_CONSUMES_THE_PLANS = "runtime-only: no match consumes per-layer dynamic EPLB plans"
_PER_LAYER_DYNAMIC = {"mode": "per_layer_dynamic", "num_slots": 72}


def _schema_verdict(runtime_valid: bool, runtime_only: str | None) -> bool:
    if runtime_only is None:
        return runtime_valid
    assert not runtime_valid, f"the runtime accepts a row marked {runtime_only!r}"
    return True


@pytest.mark.parametrize(
    ("moe_config", "runtime_only"),
    [
        ({"tactic": "Grouped_GEMM.NVFP4"}, None),
        ({"tactic": " cutlass "}, None),
        # str.strip() removes U+001C and U+0085 and keeps U+FEFF; a \s pattern does the opposite.
        ({"tactic": "\x1ccutlass\x85"}, None),
        ({"tactic": "\ufeffcutlass"}, None),
        ({"tactic": "*.cutlass.*.nvfp4"}, None),
        ({"tactic": "nosuchprovider"}, None),
        ({"tactic": "cutlas"}, None),
        ({"tactic": "Auto"}, None),
        ({"tactic": "*"}, None),
        ({"tactic": " *.*.*.* "}, None),
        ({"tactic": None}, None),
        ({"tactic": ""}, None),
        ({"tactic": "cutlass."}, None),
        ({"tactic": "cut-lass"}, None),
        ({"tactic": "_cutlass"}, None),
        ({"tactic": "cutlass\n.nvfp4"}, None),
        ({"tactic": "a.b.c.d.e"}, None),
        ({"tactic": "cutlass.mega_moe"}, _NO_ID_COMBINES_THEM),
        ({"tactic": "nvfp4.fp8"}, _NO_ID_COMBINES_THEM),
        ({"tactic": "mega_moe", "load_balancer": _PER_LAYER_DYNAMIC}, None),
        ({"tactic": "cutlass", "load_balancer": _PER_LAYER_DYNAMIC}, _NO_MATCH_CONSUMES_THE_PLANS),
        ({"backend": "AUTO", "tactic": "cutlass"}, None),
        ({"backend": "CUTLASS", "tactic": "cutlass"}, None),
        ({"backend": "CUTLASS", "tactic": None}, None),
    ],
)
def test_moe_tactic_schema_matches_runtime(
    schemas: dict[str, dict], moe_config: dict, runtime_only: str | None
) -> None:
    from pydantic import ValidationError

    from tensorrt_llm.llmapi.llm_args import MoeConfig

    try:
        MoeConfig(**moe_config)
    except ValidationError:
        valid = False
    else:
        valid = True
    schema_valid = _schema_verdict(valid, runtime_only)

    config = {"moe_config": moe_config}
    for filename in (generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA):
        validator = Draft202012Validator(schemas[filename])
        assert validator.is_valid(config) == schema_valid
        if filename == generator.DISAGG_SCHEMA:
            for section in ("context_servers", "generation_servers"):
                assert validator.is_valid({section: config}) == schema_valid


@pytest.mark.parametrize("decoding_type", ["MTP", "NGram"])
@pytest.mark.parametrize(
    ("moe_selection", "runtime_only"),
    [
        ({"moe_tactic": "Grouped_GEMM.NVFP4"}, None),
        ({"moe_tactic": " cutlass "}, None),
        ({"moe_tactic": "cutlas"}, None),
        ({"moe_tactic": "*"}, None),
        ({"moe_tactic": None}, None),
        ({"moe_tactic": "cutlass."}, None),
        ({"moe_tactic": "a.b.c.d.e"}, None),
        ({"moe_tactic": "cutlass.mega_moe"}, _NO_ID_COMBINES_THEM),
        ({"moe_backend": None, "moe_tactic": "cutlass"}, None),
        ({"moe_backend": "AUTO", "moe_tactic": "cutlass"}, None),
        ({"moe_backend": "CUTLASS", "moe_tactic": "cutlass"}, None),
        ({"moe_backend": "CUTLASS", "moe_tactic": None}, None),
    ],
)
def test_draft_moe_tactic_schema_matches_runtime(
    schemas: dict[str, dict], decoding_type: str, moe_selection: dict, runtime_only: str | None
) -> None:
    from pydantic import TypeAdapter, ValidationError

    from tensorrt_llm.llmapi.llm_args import SpeculativeConfig

    speculative_config = {"decoding_type": decoding_type, "max_draft_len": 1, **moe_selection}
    try:
        TypeAdapter(SpeculativeConfig).validate_python(speculative_config)
    except ValidationError:
        valid = False
    else:
        valid = True
    schema_valid = _schema_verdict(valid, runtime_only)

    config = {"speculative_config": speculative_config}
    for filename in (generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA):
        validator = Draft202012Validator(schemas[filename])
        assert validator.is_valid(config) == schema_valid


def test_disagg_router_default_is_derived(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm.llmapi import disagg_utils

    @dataclass
    class UpdatedRouterConfig(disagg_utils.RouterConfig):
        type: str = "updated_default"

    monkeypatch.setattr(disagg_utils, "RouterConfig", UpdatedRouterConfig)
    schema = generator.generate_disagg_schema()
    router_type = schema["$defs"]["DisaggServerBlock"]["properties"]["router"]["properties"]["type"]
    assert router_type["default"] == UpdatedRouterConfig().type
    for config in ({}, {"router": {}}):
        assert disagg_utils.extract_router_config(config).type == router_type["default"]
    assert disagg_utils.extract_router_config({"router": {"type": "explicit"}}).type == "explicit"


_LB = "load_balancing"


@pytest.mark.parametrize(
    ("section", "router", "valid"),
    [
        ("generation_servers", {"type": _LB, "max_requests_per_server": 64}, True),
        (
            "generation_servers",
            {"type": _LB, "max_requests_per_server": 1, "max_queue_wait_s": 30},
            True,
        ),
        ("generation_servers", {"type": "Load_Balancing", "max_requests_per_server": 2}, True),
        (
            "generation_servers",
            {"type": _LB, "max_requests_per_server": 2, "use_tokens": False},
            True,
        ),
        (
            "generation_servers",
            {"type": "round_robin", "max_requests_per_server": None, "max_queue_wait_s": None},
            True,
        ),
        ("generation_servers", {"type": _LB, "max_requests_per_server": 0}, False),
        ("generation_servers", {"type": _LB, "max_requests_per_server": 1.5}, False),
        ("generation_servers", {"type": _LB, "max_requests_per_server": True}, False),
        ("generation_servers", {"type": _LB, "max_requests_per_server": "4"}, False),
        ("generation_servers", {"type": "round_robin", "max_requests_per_server": 4}, False),
        ("generation_servers", {"max_requests_per_server": 4}, False),
        (
            "generation_servers",
            {"type": _LB, "max_requests_per_server": 4, "use_tokens": True},
            False,
        ),
        ("generation_servers", {"type": _LB, "max_queue_wait_s": 30}, False),
        (
            "generation_servers",
            {"type": _LB, "max_requests_per_server": 4, "max_queue_wait_s": 0},
            False,
        ),
        (
            "generation_servers",
            {"type": _LB, "max_requests_per_server": 4, "max_queue_wait_s": -1},
            False,
        ),
        ("context_servers", {"type": _LB, "max_requests_per_server": None}, True),
        ("context_servers", {"type": _LB, "max_requests_per_server": 64}, False),
        ("context_servers", {"type": _LB, "max_queue_wait_s": 30}, False),
        (
            "context_servers",
            {"type": "conversation", "active_kv_ttl_s": 30.5, "active_kv_inflight_weight": 0},
            True,
        ),
        ("generation_servers", {"type": "Conversation", "active_kv_inflight_weight": 0}, True),
        ("context_servers", {"active_kv_ttl_s": 10}, False),
        ("generation_servers", {"type": "round_robin", "active_kv_ttl_s": 0}, False),
        ("generation_servers", {"type": _LB, "active_kv_inflight_weight": 0.25}, False),
        ("generation_servers", {"type": "conversation", "active_kv_ttl_s": -1}, False),
        ("context_servers", {"type": "conversation", "active_kv_ttl_s": True}, False),
        ("generation_servers", {"type": "conversation", "active_kv_inflight_weight": -1}, False),
        ("context_servers", {"type": "conversation", "args": {"active_kv_ttl_s": 60}}, False),
        (
            "generation_servers",
            {
                "type": _LB,
                "max_requests_per_server": 1,
                "max_queue_wait_s": 30,
                "queue_order": "shortest_previous_turn",
            },
            True,
        ),
        (
            "generation_servers",
            {"type": _LB, "max_requests_per_server": 2, "queue_order": "priority"},
            True,
        ),
        ("generation_servers", {"type": "round_robin", "queue_order": None}, True),
        (
            "generation_servers",
            {"type": _LB, "max_requests_per_server": 2, "queue_order": "fifo"},
            False,
        ),
        (
            "generation_servers",
            {"type": _LB, "max_requests_per_server": 2, "queue_order": "SHORTEST_PREVIOUS_TURN"},
            False,
        ),
        ("generation_servers", {"type": _LB, "queue_order": "shortest_previous_turn"}, False),
        (
            "generation_servers",
            {"type": _LB, "max_requests_per_server": 1, "queue_order": "shortest_previous_turn"},
            False,
        ),
        (
            "generation_servers",
            {
                "type": _LB,
                "max_requests_per_server": 2,
                "max_queue_wait_s": 30,
                "queue_order": "Shortest_Previous_Turn",
            },
            True,
        ),
        (
            "generation_servers",
            {
                "type": _LB,
                "max_requests_per_server": 2,
                "max_queue_wait_s": True,
                "queue_order": "shortest_previous_turn",
            },
            False,
        ),
        ("generation_servers", {"type": _LB, "queue_order": "PRIORITY"}, True),
        ("generation_servers", {"type": "round_robin", "queue_order": "priority"}, True),
        (
            "generation_servers",
            {
                "type": "round_robin",
                "max_requests_per_server": 1,
                "max_queue_wait_s": 30,
                "queue_order": "shortest_previous_turn",
            },
            False,
        ),
        (
            "generation_servers",
            {"type": _LB, "max_requests_per_server": 1, "queue_order": 5},
            False,
        ),
        (
            "generation_servers",
            {"type": _LB, "max_requests_per_server": 1, "queue_order": ""},
            False,
        ),
        (
            "generation_servers",
            {"type": _LB, "max_requests_per_server": 1, "queue_order": ["priority"]},
            False,
        ),
        (
            "generation_servers",
            {"type": _LB, "max_requests_per_server": 1, "queue_order": "priority\n"},
            False,
        ),
        ("context_servers", {"type": _LB, "queue_order": "priority"}, True),
        ("context_servers", {"type": _LB, "queue_order": None}, True),
        ("context_servers", {"type": _LB, "queue_order": "shortest_previous_turn"}, False),
        # A null option is unset, also for a router that takes neither option.
        (
            "context_servers",
            {"type": "conversation", "queue_order": None, "max_queue_wait_s": None},
            True,
        ),
        (
            "generation_servers",
            {"type": "conversation", "queue_order": None, "max_queue_wait_s": None},
            True,
        ),
    ],
)
def test_pooled_router_keys_match_runtime(
    schemas: dict[str, dict], section: str, router: dict, valid: bool
) -> None:
    """The disaggregated schema and router startup accept the same router options."""
    from tensorrt_llm.llmapi.disagg_utils import extract_disagg_cfg
    from tensorrt_llm.serve.router import create_router

    def start() -> None:
        config = extract_disagg_cfg(**{section: {"router": copy.deepcopy(router)}})
        for router_config in (config.ctx_router_config, config.gen_router_config):
            create_router(router_config, ["s"])

    if valid:
        start()
    else:
        with pytest.raises((ValueError, TypeError)):
            start()
    validator = Draft202012Validator(schemas[generator.DISAGG_SCHEMA])
    assert validator.is_valid({section: {"router": router}}) == valid


@pytest.mark.parametrize("section", ["context_servers", "generation_servers"])
def test_a_router_plugin_keeps_its_queue_options(schemas: dict[str, dict], section: str) -> None:
    """A custom router plugin gets queue_order and a null option as written, and the schema accepts them."""
    from tensorrt_llm.llmapi.disagg_utils import extract_disagg_cfg

    router = {"type": "my_pkg.mod:MyRouter", "queue_order": "fifo", "max_queue_wait_s": None}
    config = extract_disagg_cfg(**{section: {"router": copy.deepcopy(router)}})
    role = config.ctx_router_config if section == "context_servers" else config.gen_router_config
    assert role.args == {"queue_order": "fifo", "max_queue_wait_s": None}
    assert Draft202012Validator(schemas[generator.DISAGG_SCHEMA]).is_valid(
        {section: {"router": router}}
    )


def test_disagg_node_id_matches_runtime(schemas: dict[str, dict]) -> None:
    from tensorrt_llm.disaggregated_params import DISAGG_NODE_ID_BITS
    from tensorrt_llm.llmapi.disagg_utils import extract_disagg_cfg

    validator = Draft202012Validator(schemas[generator.DISAGG_SCHEMA])
    maximum = (1 << DISAGG_NODE_ID_BITS) - 1
    for value in (None, 0, maximum):
        validator.validate({"node_id": value})
        config = extract_disagg_cfg(node_id=value)
        if value is None:
            assert isinstance(config.node_id, int) and not isinstance(config.node_id, bool)
            assert 0 <= config.node_id <= maximum
        else:
            assert config.node_id == value
    for value in (-1, maximum + 1):
        assert not validator.is_valid({"node_id": value})
        with pytest.raises(ValueError, match="node_id must be in range"):
            extract_disagg_cfg(node_id=value)


@pytest.mark.parametrize(
    ("partition", "valid"),
    [
        ({}, True),
        ({"num_experts_per_worker": 0, "num_prefetch_experts": 0}, True),
        ({"num_experts_per_worker": 1, "num_prefetch_experts": 1}, True),
        ({"num_experts_per_worker": 2, "num_prefetch_experts": 1}, True),
        ({"num_experts_per_worker": 1}, False),
        ({"num_prefetch_experts": 1}, False),
        ({"num_experts_per_worker": 0, "num_prefetch_experts": 1}, False),
        ({"num_experts_per_worker": 1, "num_prefetch_experts": 0}, False),
    ],
)
def test_dwdp_expert_partition_matches_runtime(
    schemas: dict[str, dict], partition: dict[str, int], valid: bool
) -> None:
    from tensorrt_llm.llmapi.llm_args import DwdpConfig

    if valid:
        DwdpConfig(**partition)
    else:
        with pytest.raises(ValueError, match="set both"):
            DwdpConfig(**partition)

    config = {"dwdp_config": partition}
    for filename in (generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA):
        validator = Draft202012Validator(schemas[filename])
        assert validator.is_valid(config) == valid, filename
        if filename == generator.DISAGG_SCHEMA:
            for section in ("context_servers", "generation_servers"):
                assert validator.is_valid({section: config}) == valid, section


def test_runtime_only_union_does_not_disable_validation() -> None:
    class RuntimeObject:
        pass

    class Config(BaseModel):
        model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")
        tokenizer: str | RuntimeObject | None = None
        count: int = Field(1, json_schema_extra={"type": "Python int"})

    original = copy.deepcopy(Config.model_fields["count"].json_schema_extra)
    schema = generator._schema_for(Config)
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    validator.validate({"tokenizer": "name", "count": 2})
    validator.validate({"tokenizer": None})
    for value in (1, [], {}, True):
        assert not validator.is_valid({"tokenizer": value})
    assert not validator.is_valid({"count": "two"})
    assert Config.model_fields["count"].json_schema_extra == original


@pytest.mark.parametrize("nullable", [False, True])
@pytest.mark.parametrize("union", [False, True])
def test_runtime_only_fields_are_preserved(nullable: bool, union: bool) -> None:
    class RuntimeObject:
        pass

    class OtherRuntimeObject:
        pass

    annotation = RuntimeObject | OtherRuntimeObject if union else RuntimeObject
    if nullable:
        annotation = annotation | None
    config_model = create_model(
        "Config",
        __config__=ConfigDict(arbitrary_types_allowed=True, extra="forbid"),
        hook=(annotation, Field(alias="external_hook")),
    )
    value = None if nullable else RuntimeObject()
    assert vars(config_model(external_hook=value))["hook"] is value
    schema = generator._schema_for(config_model)
    Draft202012Validator.check_schema(schema)
    _assert_model_fields_in_schema(config_model, schema["properties"])
    assert schema["required"] == ["external_hook"]
    validator = Draft202012Validator(schema)
    assert not validator.is_valid({})
    for value in (None, "name", 1, True, [], {}):
        assert validator.is_valid({"external_hook": value}) == (nullable and value is None)


@pytest.mark.parametrize("decoding_type", ["Eagle", "Eagle3"])
def test_eagle_yaml_draft_length(schemas: dict[str, dict], decoding_type: str) -> None:
    from pydantic import TypeAdapter, ValidationError

    from tensorrt_llm.llmapi.llm_args import SpeculativeConfig

    config = yaml.safe_load(f"""
speculative_config:
  decoding_type: {decoding_type}
  speculative_model: /path/to/draft
  max_draft_len: 8
""")
    adapter = TypeAdapter(SpeculativeConfig)
    parsed = adapter.validate_python(config["speculative_config"])
    assert parsed.max_draft_len == 8
    assert parsed.max_total_draft_tokens == 8
    assert adapter.validate_json(parsed.model_dump_json()).max_draft_len == 8

    validators = [
        Draft202012Validator(schemas[generator.SERVE_SCHEMA]),
        Draft202012Validator(schemas[generator.DISAGG_SCHEMA]),
    ]
    for validator in validators:
        validator.validate(config)
    for section in ("context_servers", "generation_servers"):
        validators[1].validate({section: config})

    for retired_value in (None, 8):
        invalid = copy.deepcopy(config)
        invalid["speculative_config"]["num_eagle_layers"] = retired_value
        invalid = yaml.safe_load(yaml.safe_dump(invalid))
        with pytest.raises(ValidationError, match="num_eagle_layers"):
            adapter.validate_python(invalid["speculative_config"])
        for validator in validators:
            assert not validator.is_valid(invalid)
        for section in ("context_servers", "generation_servers"):
            assert not validators[1].is_valid({section: invalid})


def test_nested_validation_alias(schemas: dict[str, dict]) -> None:
    config = {"speculative_config": {"decoding_type": "Eagle3", "speculative_model_dir": "model"}}
    Draft202012Validator(schemas[generator.SERVE_SCHEMA]).validate(config)


@pytest.mark.parametrize(
    ("filename", "directory", "pattern"),
    [
        (generator.SERVE_SCHEMA, "examples/configs/curated", "*.yaml"),
        (generator.SERVE_SCHEMA, "examples/serve/checkpoint", "resident-tp1.yaml"),
        (generator.SERVE_SCHEMA, "examples/configs/database", "**/*.yaml"),
        (generator.DISAGG_SCHEMA, "examples/disaggregated", "**/disagg_config.yaml"),
        (generator.VISUAL_GEN_SCHEMA, "examples/visual_gen/configs", "*.yaml"),
    ],
)
def test_existing_configs(
    schemas: dict[str, dict], filename: str, directory: str, pattern: str
) -> None:
    validator = Draft202012Validator(schemas[filename])
    # curated/eplb contains load-balancer sidecars, not standalone serving configs.
    paths = sorted((_REPO_ROOT / directory).glob(pattern))
    assert paths
    failures = []
    for path in paths:
        if path.name == "lookup.yaml":
            continue
        config = yaml.safe_load(path.read_text()) or {}
        errors = list(validator.iter_errors(config))
        if errors:
            failures.append(
                (str(path.relative_to(_REPO_ROOT)), [error.message for error in errors])
            )
    assert not failures, failures


@pytest.fixture
def docs_extension() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "trtllm_schema_assets", _REPO_ROOT / "docs/source/_ext/trtllm_schema_assets.py"
    )
    assert spec is not None and spec.loader is not None
    extension = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(extension)
    return extension


@pytest.mark.parametrize(
    ("builder_format", "failed"), [("html", False), ("html", True), ("latex", False)]
)
def test_docs_publishes_only_after_successful_html_build(
    tmp_path: Path,
    docs_extension: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    builder_format: str,
    failed: bool,
) -> None:
    monkeypatch.setitem(sys.modules, "tensorrt_llm", None)
    monkeypatch.setitem(sys.modules, "tensorrt_llm.version", None)
    app = SimpleNamespace(
        builder=SimpleNamespace(format=builder_format),
        outdir=tmp_path,
    )
    docs_extension._write_schema_assets(app, RuntimeError("failed") if failed else None)
    output_dir = tmp_path / "_static/schemas"
    if builder_format == "html" and not failed:
        expected = {
            name: (_REPO_ROOT / "tensorrt_llm/schemas" / name).read_bytes()
            for name in (
                generator.SERVE_SCHEMA,
                generator.DISAGG_SCHEMA,
                generator.VISUAL_GEN_SCHEMA,
            )
        }
        assert {path.name: path.read_bytes() for path in output_dir.iterdir()} == expected
    else:
        assert not output_dir.exists()


def test_docs_rejects_missing_snapshots(
    tmp_path: Path, docs_extension: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(docs_extension, "_SCHEMA_DIR", tmp_path / "missing")
    app = SimpleNamespace(builder=SimpleNamespace(format="html"), outdir=tmp_path)
    with pytest.raises(FileNotFoundError, match=generator.SERVE_SCHEMA):
        docs_extension._write_schema_assets(app, None)


def test_generation_is_deterministic(tmp_path: Path, schemas: dict[str, dict]) -> None:
    paths = generator.write_schemas(tmp_path)
    assert {path.name: json.loads(path.read_text()) for path in paths} == schemas


def test_checked_in_schemas_are_current() -> None:
    generator.write_schemas(_REPO_ROOT / "tensorrt_llm/schemas", check=True)


@pytest.mark.parametrize("change", ["modified", "missing", "version"])
def test_check_detects_stale_files_without_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    for name in ("generate_serve_schema", "generate_disagg_schema", "generate_visual_gen_schema"):
        monkeypatch.setitem(generator.write_schemas.__globals__, name, lambda: {"type": "object"})
    paths = generator.write_schemas(tmp_path)
    generator.write_schemas(tmp_path, check=True)
    if change == "missing":
        paths[0].unlink()
    elif change == "modified":
        paths[0].write_text("{}\n", encoding="utf-8")
    else:
        version = generator._source_version() + ".post1"
        monkeypatch.setitem(generator.write_schemas.__globals__, "_source_version", lambda: version)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    with pytest.raises(ValueError, match="Missing or stale configuration schemas"):
        generator.write_schemas(tmp_path, check=True)
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before
    generator.write_schemas(tmp_path)
    generator.write_schemas(tmp_path, check=True)


def test_version_metadata_sync_needs_no_project_dependencies(tmp_path: Path) -> None:
    schema_dir = tmp_path / "schemas"
    schema_dir.mkdir()
    for filename, command in generator._SCHEMA_COMMANDS.items():
        (schema_dir / filename).write_text(
            json.dumps(
                {
                    "$comment": "preserve this metadata",
                    "$id": f"https://example.invalid/old/{filename}",
                    "title": f"TensorRT-LLM old {command}",
                    "sentinel": {"preserved": True},
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

    command = [
        sys.executable,
        "-S",
        str(_REPO_ROOT / "scripts/generate_trtllm_serve_schemas.py"),
        "--sync-version",
        "--output-dir",
        str(schema_dir),
    ]
    before_sync = {path.name: path.read_bytes() for path in schema_dir.iterdir()}
    result = subprocess.run(command + ["--check"], capture_output=True, text=True, timeout=60)
    assert result.returncode != 0
    assert "Missing or stale configuration schemas" in result.stderr
    assert {path.name: path.read_bytes() for path in schema_dir.iterdir()} == before_sync

    subprocess.run(command, check=True, capture_output=True, text=True, timeout=60)
    version = generator._source_version()
    before_check = {}
    for filename, expected_command in generator._SCHEMA_COMMANDS.items():
        path = schema_dir / filename
        schema = json.loads(path.read_text(encoding="utf-8"))
        assert schema["$id"] == f"{generator._DOCS_URL}/{version}/_static/schemas/{filename}"
        assert schema["title"] == f"TensorRT-LLM {version} {expected_command}"
        assert schema["$comment"] == "preserve this metadata"
        assert schema["sentinel"] == {"preserved": True}
        before_check[filename] = path.read_bytes()

    subprocess.run(command + ["--check"], check=True, capture_output=True, text=True, timeout=60)
    assert {path.name: path.read_bytes() for path in schema_dir.iterdir()} == before_check


@pytest.mark.parametrize(("indent", "sort_keys"), [(None, True), (2, False)])
def test_version_metadata_sync_preserves_current_file_formatting(
    tmp_path: Path, indent: int | None, sort_keys: bool
) -> None:
    """Current metadata must pass checks and updates without reformatting JSON."""
    version = generator._source_version()
    for filename, command in generator._SCHEMA_COMMANDS.items():
        schema = {
            "type": "object",
            "title": f"TensorRT-LLM {version} {command}",
            "$id": f"{generator._DOCS_URL}/{version}/_static/schemas/{filename}",
        }
        (tmp_path / filename).write_text(
            json.dumps(schema, indent=indent, sort_keys=sort_keys) + "\n", encoding="utf-8"
        )
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    for check in (True, False):
        generator.sync_schema_version_metadata(tmp_path, check=check)
        assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


@pytest.mark.parametrize("change", ["missing", "malformed"])
def test_version_metadata_sync_validates_all_files_before_writing(
    tmp_path: Path, change: str
) -> None:
    """A bad final snapshot must not leave preceding snapshots modified."""
    paths = [tmp_path / filename for filename in generator._SCHEMA_COMMANDS]
    for path in paths:
        path.write_text('{"type": "object", "title": "old"}\n', encoding="utf-8")
    if change == "missing":
        paths[-1].unlink()
        error = ValueError
    else:
        paths[-1].write_text("{\n", encoding="utf-8")
        error = json.JSONDecodeError
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    with pytest.raises(error):
        generator.sync_schema_version_metadata(tmp_path)

    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


_EXPERT_LAUNCH = {"dwdp_config": {"dwdp_size": 16}, "cuda_graph_config": None}
_ATTACHED_LAUNCH = {
    "dwdp_config": {"dwdp_size": 16, "enable_dense": True},
    "cuda_graph_config": None,
    "disable_overlap_scheduler": True,
}
_STANDALONE_LAUNCH = {
    "dwdp_config": _DENSE_ONLY,
    "cuda_graph_config": None,
    "tensor_parallel_size": 4,
    "enable_attention_dp": True,
}
_ULYSSES_STANDALONE_LAUNCH = {
    "dwdp_config": _DENSE_ONLY,
    "cuda_graph_config": None,
    "tensor_parallel_size": 1,
    "context_parallel_size": 8,
    "cp_config": {"cp_type": "ULYSSES"},
    "enable_attention_dp": False,
}


@pytest.mark.parametrize(
    ("launch", "error"),
    [
        (_EXPERT_LAUNCH, None),
        ({**_EXPERT_LAUNCH, "dwdp_config": {"dwdp_size": 1}}, "dwdp_size > 1"),
        ({**_EXPERT_LAUNCH, "cuda_graph_config": {}}, "does not support CUDA graphs"),
        ({**_EXPERT_LAUNCH, "pipeline_parallel_size": 2}, "pipeline and context parallelism"),
        (_ATTACHED_LAUNCH, None),
        (
            {**_ATTACHED_LAUNCH, "tensor_parallel_size": 2, "enable_attention_dp": True},
            "with tensor",
        ),
        ({**_ATTACHED_LAUNCH, "disable_overlap_scheduler": False}, "disable_overlap_scheduler"),
        ({**_ATTACHED_LAUNCH, "torch_compile_config": {}}, "torch_compile_config=None"),
        ({**_ATTACHED_LAUNCH, "sleep_config": {}}, "sleep_config=None"),
        ({**_ATTACHED_LAUNCH, "enable_locality_domains": True}, "enable_locality_domains"),
        (_STANDALONE_LAUNCH, None),
        ({**_STANDALONE_LAUNCH, "tensor_parallel_size": 1}, "tensor_parallel_size=1"),
        ({**_STANDALONE_LAUNCH, "enable_attention_dp": False}, "enable_attention_dp=False"),
        ({**_STANDALONE_LAUNCH, "cuda_graph_config": {}}, "cuda_graph_config=None"),
        ({**_STANDALONE_LAUNCH, "lora_config": {}}, "lora_config=None"),
        ({**_STANDALONE_LAUNCH, "pipeline_parallel_size": 2}, "pipeline_parallel_size=1"),
        (_ULYSSES_STANDALONE_LAUNCH, None),
        ({**_ULYSSES_STANDALONE_LAUNCH, "cp_config": {}}, None),
        (
            {**_ULYSSES_STANDALONE_LAUNCH, "enable_attention_dp": True},
            "enable_attention_dp=False with Ulysses",
        ),
        (
            {**_ULYSSES_STANDALONE_LAUNCH, "tensor_parallel_size": 2},
            "tensor_parallel_size=1 with Ulysses",
        ),
        (
            {**_ULYSSES_STANDALONE_LAUNCH, "cp_config": {"cp_type": "HELIX"}},
            "cp_config.cp_type=ULYSSES",
        ),
        (
            {**_ULYSSES_STANDALONE_LAUNCH, "cp_config": None},
            "cp_config.cp_type",
        ),
        (
            {
                **_ULYSSES_STANDALONE_LAUNCH,
                "speculative_config": {
                    "decoding_type": "DSpark",
                    "max_draft_len": 4,
                    "speculative_model": "/tmp/dummy_draft",
                    "context_kv_only": True,
                },
            },
            None,
        ),
        (
            {
                **_ULYSSES_STANDALONE_LAUNCH,
                "speculative_config": {
                    "decoding_type": "DSpark",
                    "max_draft_len": 4,
                    "speculative_model": "/tmp/dummy_draft",
                    "context_kv_only": False,
                },
            },
            "context_kv_only",
        ),
        (
            {
                **_ULYSSES_STANDALONE_LAUNCH,
                "speculative_config": {
                    "decoding_type": "DSpark",
                    "max_draft_len": 4,
                    "speculative_model": "/tmp/dummy_draft",
                },
            },
            "context_kv_only",
        ),
        (
            {
                **_ULYSSES_STANDALONE_LAUNCH,
                "speculative_config": {
                    "decoding_type": "DFlash",
                    "max_draft_len": 4,
                    "speculative_model": "/tmp/dummy_draft",
                },
            },
            "speculative_config=None or a DSpark drafter",
        ),
        (
            {
                **_ULYSSES_STANDALONE_LAUNCH,
                "speculative_config": {
                    "decoding_type": "MTP",
                    "num_nextn_predict_layers": 1,
                },
            },
            "speculative_config=None or a DSpark drafter",
        ),
        (
            {**_STANDALONE_LAUNCH, "context_parallel_size": 0},
            "context_parallel_size >= 1",
        ),
    ],
)
def test_dwdp_launch_rules_match_runtime(
    schemas: dict[str, dict], launch: dict[str, object], error: str | None
) -> None:
    """Both schemas refuse the values TorchLlmArgs.validate_dwdp_launch() refuses.

    They refuse them at the top level and in each server block of a disaggregated configuration.
    """
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

    if error is None:
        TorchLlmArgs(model="/tmp/dummy_model", skip_tokenizer_init=True, **launch)
    else:
        with pytest.raises(ValueError, match=error):
            TorchLlmArgs(model="/tmp/dummy_model", skip_tokenizer_init=True, **launch)

    for filename in (generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA):
        validator = Draft202012Validator(schemas[filename])
        assert validator.is_valid(launch) == (error is None), filename
        if filename == generator.DISAGG_SCHEMA:
            for section in ("context_servers", "generation_servers"):
                assert validator.is_valid({section: launch}) == (error is None), section


@pytest.mark.parametrize(
    "launch",
    [
        {"dwdp_config": {"dwdp_size": 16}},
        {"dwdp_config": {"dwdp_size": 16, "enable_dense": True}},
        {"dwdp_config": _DENSE_ONLY},
    ],
    ids=["expert", "attached", "standalone"],
)
def test_dwdp_launch_rules_leave_unset_fields_to_runtime(
    schemas: dict[str, dict], launch: dict[str, object]
) -> None:
    """The schemas accept a launch that leaves out a field the DWDP rules constrain.

    The field may come from the command line or, in a disaggregated configuration, from the top
    level, so runtime validation decides.
    """
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

    with pytest.raises(ValueError, match="DWDP"):
        TorchLlmArgs(model="/tmp/dummy_model", skip_tokenizer_init=True, **launch)
    for filename in (generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA):
        assert Draft202012Validator(schemas[filename]).is_valid(launch), filename


def test_disagg_dwdp_accepts_inherited_ulysses_cp_layout(schemas: dict[str, dict]) -> None:
    """A disagg worker inheriting top-level Ulysses CP is not rejected by the attention-DP rule."""
    validator = Draft202012Validator(schemas[generator.DISAGG_SCHEMA])
    disagg_ulysses = {
        "context_parallel_size": 8,
        "cp_config": {"cp_type": "ULYSSES"},
        "context_servers": {
            "dwdp_config": _DENSE_ONLY,
            "cuda_graph_config": None,
            "tensor_parallel_size": 1,
            "enable_attention_dp": False,
        },
    }
    assert validator.is_valid(disagg_ulysses)
    assert not validator.is_valid(
        {
            **disagg_ulysses,
            "context_servers": {
                **disagg_ulysses["context_servers"],
                "context_parallel_size": 1,
            },
        }
    )


@pytest.mark.parametrize("filename", [generator.SERVE_SCHEMA, generator.DISAGG_SCHEMA])
def test_engram_fabric_sharing(schemas: dict[str, dict], filename: str) -> None:
    from pydantic import ValidationError

    from tensorrt_llm.llmapi.llm_args import EngramRuntimeConfig

    validator = Draft202012Validator(schemas[filename])
    base = {"directory": "/shared/run"}
    assert not validator.is_valid({"engram_config": base})
    with pytest.raises(ValidationError):
        EngramRuntimeConfig.model_validate(base)
    for overrides, valid in [
        ({"role": "gen_export"}, True),
        ({}, True),
        ({"discovery_timeout_s": 0}, True),
        ({"role": "ctx_import"}, True),
        ({"role": "both"}, False),
        ({"directory": "relative"}, False),
        ({"directory": "/shared/../run"}, False),
        ({"directory": "/shared//run"}, False),
        ({"directory": "/shared/$USER"}, False),
        ({"directory": "/shared/.private/run-42/"}, True),
        ({"discovery_timeout_s": -1}, False),
        ({"discovery_timeout_s": float("inf")}, False),
        ({"discovery_timeout_s": 3600}, True),
        ({"discovery_timeout_s": 3601}, False),
        ({"replicas": 0}, False),
        ({"num_export_shards": 4}, True),
        ({"export_tp": 2}, False),
        ({"num_export_shards": False}, False),
        ({"num_export_shards": 0}, False),
        ({"typo": True}, False),
    ]:
        value = {**base, **overrides}
        settings = {"fabric_sharing": value}
        config = {"engram_config": settings}
        if filename == generator.DISAGG_SCHEMA:
            section = (
                "generation_servers" if value.get("role") == "gen_export" else "context_servers"
            )
            config = {section: config}
        assert validator.is_valid(config) == valid, value
        if valid:
            runtime = EngramRuntimeConfig.model_validate(settings)
            assert runtime.fabric_sharing is not None
            assert runtime.fabric_sharing.role == value.get("role")
        else:
            with pytest.raises(ValidationError):
                EngramRuntimeConfig.model_validate(settings)
