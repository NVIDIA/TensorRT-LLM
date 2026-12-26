# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import faulthandler
import os
import pathlib
import subprocess
import sys
import unittest
from types import SimpleNamespace
from typing import NamedTuple, Tuple
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

import tensorrt_llm
import tensorrt_llm.bindings
from tensorrt_llm._torch.peft.lora.config import LoraConfig
from tensorrt_llm._torch.peft.lora.manager import LoraModelConfig
from tensorrt_llm._torch.peft.lora.ownership import DecoderLoraOwner
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import \
    KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.resource_manager import (
    KVCacheManager, PeftCacheManager, ResourceManager, ResourceManagerType,
    _get_minimum_blocks_per_window, _merge_kv_cache_pool_pointers,
    _warn_if_unsupported_v1_kv_cache_event_hash_algo,
    scan_kv_buffer_for_invalid_values)
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._utils import binding_to_str_dtype
from tensorrt_llm.bindings import LayerType
from tensorrt_llm.bindings import ModelConfig as ModelConfigCpp
from tensorrt_llm.bindings import executor as tllm
from tensorrt_llm.bindings.internal.batch_manager import (
    LinearCacheType, PeftTaskNotCachedException)
from tensorrt_llm.bindings.internal.testing import \
    simulate_prefill_completion_only_use_for_testing
from tensorrt_llm.llmapi.llm_args import KvCacheConfig, PeftCacheConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_hash import (KV_CACHE_HASH_ALGO_AUTO,
                                                KV_CACHE_HASH_ALGO_V1,
                                                KV_CACHE_HASH_ALGO_V2)
from tensorrt_llm.sampling_params import SamplingParams

DataType = tensorrt_llm.bindings.DataType
LoraModule = tensorrt_llm.bindings.LoraModule
LoraModuleType = tensorrt_llm.bindings.LoraModuleType
current_dir = pathlib.Path(__file__).parent.resolve()
root_dir = current_dir.parent.parent.parent.parent


def _text_lora_model_config(model_config: ModelConfigCpp) -> LoraModelConfig:
    return LoraModelConfig(
        lora_target_modules=[],
        trtllm_modules_to_hf_modules={},
        hidden_size=model_config.hidden_size,
        dtype=binding_to_str_dtype(model_config.data_type),
        owner=DecoderLoraOwner(),
    )


def test_v1_kv_cache_event_hash_algo_warning_for_non_v1():
    with patch("tensorrt_llm._torch.pyexecutor.resource_manager.logger.warning"
               ) as warning:
        _warn_if_unsupported_v1_kv_cache_event_hash_algo(KV_CACHE_HASH_ALGO_V2)

    warning.assert_called_once()
    assert KV_CACHE_HASH_ALGO_V1 in warning.call_args.args[0]
    assert KV_CACHE_HASH_ALGO_V2 in warning.call_args.args[0]


def test_v1_kv_cache_event_hash_algo_no_warning_for_v1():
    with patch("tensorrt_llm._torch.pyexecutor.resource_manager.logger.warning"
               ) as warning:
        _warn_if_unsupported_v1_kv_cache_event_hash_algo(KV_CACHE_HASH_ALGO_V1)

    warning.assert_not_called()


def test_v1_kv_cache_event_hash_algo_no_warning_for_auto():
    with patch("tensorrt_llm._torch.pyexecutor.resource_manager.logger.warning"
               ) as warning:
        _warn_if_unsupported_v1_kv_cache_event_hash_algo(
            KV_CACHE_HASH_ALGO_AUTO)

    warning.assert_not_called()


def test_minimum_blocks_per_window_aligns_attention_pool_capacity() -> None:
    recurrent_window = LinearCacheType.RECURRENT_STATES.value
    local_blocks = {
        64: (8, 4),
        128: (7, 3),
        recurrent_window: (20, 0),
    }
    rank_blocks = [
        local_blocks,
        {
            64: (5, 2),
            128: (6, 1),
        },
        {
            64: (6, 3),
            128: (9, 2),
            recurrent_window: (18, 0),
        },
    ]

    assert _get_minimum_blocks_per_window(
        local_blocks,
        rank_blocks,
        [{64, 128}, {64, 128}, {64, 128}],
    ) == {
        64: (5, 2),
        128: (6, 1),
        recurrent_window: (18, 0),
    }


def test_minimum_blocks_per_window_rejects_asymmetric_hosted_windows() -> None:
    recurrent_window = LinearCacheType.RECURRENT_STATES.value
    # Linear-attention sizing emits a positive placeholder key even when the
    # rank only hosts recurrent-state layers. The hosted-window set, not the
    # sizing keys, must expose the PP asymmetry.
    with pytest.raises(RuntimeError, match="Asymmetrical pipeline parallelism"):
        _get_minimum_blocks_per_window(
            {
                128: (8, 4),
                recurrent_window: (20, 0),
            },
            [
                {
                    128: (8, 4),
                    recurrent_window: (20, 0),
                },
                {
                    128: (5, 2)
                },
            ],
            [set(), {128}],
        )


def test_v1_window_resolution_and_grouping_use_local_layer_order() -> None:
    manager = object.__new__(KVCacheManager)
    manager.pp_layers = [3, 5]
    manager.num_local_layers = 2
    config = KvCacheConfig(max_attention_window=[64, 128, 512])

    manager.max_attention_window_vec = manager._resolve_max_attention_window_vec(
        config,
        max_seq_len=256,
    )

    assert manager.max_attention_window_vec == [64, 256]
    assert config.max_attention_window == [64, 128, 512]
    assert manager._get_window_size_to_layers() == {
        64: [0],
        256: [1],
    }


class TestMergeKVCachePoolPointers(unittest.TestCase):

    def test_mixed_half_nvfp4_pools_align_scale_rows(self):
        data_pointers = torch.tensor([[11, 12], [21, 22]])
        scale_pointers = torch.tensor([[31, 32]])
        layer_to_pool_mapping = torch.tensor([[0, 0], [1, 0]])

        merged = _merge_kv_cache_pool_pointers(
            data_pointers,
            scale_pointers,
            layer_to_pool_mapping,
            [DataType.HALF, DataType.NVFP4],
        )

        expected = torch.tensor([
            [[11, 0], [12, 0]],
            [[21, 31], [22, 32]],
        ])
        self.assertEqual(merged.shape, (2, 2, 2))
        self.assertTrue(torch.equal(merged, expected))

    def test_shared_nvfp4_pool_consumes_one_scale_row(self):
        data_pointers = torch.tensor([[11, 12], [21, 22]])
        scale_pointers = torch.tensor([[31, 32]])
        layer_to_pool_mapping = torch.tensor([[0, 0], [0, 0], [1, 0]])

        merged = _merge_kv_cache_pool_pointers(
            data_pointers,
            scale_pointers,
            layer_to_pool_mapping,
            [DataType.NVFP4, DataType.NVFP4, DataType.HALF],
        )

        expected = torch.tensor([
            [[11, 31], [12, 32]],
            [[21, 0], [22, 0]],
        ])
        self.assertTrue(torch.equal(merged, expected))

    def test_physical_pool_ids_map_to_compact_data_rows(self):
        data_pointers = torch.tensor([[11, 12], [21, 22]])
        scale_pointers = torch.tensor([[31, 32]])
        layer_to_pool_mapping = torch.tensor([[0, 0], [2, 0]])

        merged = _merge_kv_cache_pool_pointers(
            data_pointers,
            scale_pointers,
            layer_to_pool_mapping,
            [DataType.NVFP4, DataType.HALF],
        )

        expected = torch.tensor([
            [[11, 31], [12, 32]],
            [[21, 0], [22, 0]],
        ])
        self.assertTrue(torch.equal(merged, expected))


class TestKVCacheManagerPoolPointers(unittest.TestCase):

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_default_nvfp4_pool_configuration_merges_scale_pointers(self):
        manager = KVCacheManager(
            kv_cache_config=KvCacheConfig(max_tokens=64),
            kv_cache_type=tensorrt_llm.bindings.internal.batch_manager.
            CacheType.SELF,
            num_layers=1,
            num_kv_heads=1,
            head_dim=128,
            tokens_per_block=32,
            max_seq_len=64,
            max_batch_size=1,
            mapping=Mapping(),
            dtype=DataType.NVFP4,
        )
        try:
            data_pointers = manager.impl.get_block_pool_pointers()
            scale_pointers = manager.impl.get_block_scale_pool_pointers()

            self.assertEqual(manager.pool_configurations, [])
            self.assertEqual(
                [(config.window_size, config.dtype)
                 for config in manager.impl.pool_configurations],
                [(64, DataType.NVFP4)],
            )
            self.assertTrue(
                torch.equal(manager.kv_cache_pool_pointers[..., 0],
                            data_pointers))
            self.assertTrue(
                torch.equal(manager.kv_cache_pool_pointers[..., 1],
                            scale_pointers))
        finally:
            manager.shutdown()


class TestResourceManager(unittest.TestCase):
    CPP_RESOURCES_DIR = os.path.join(str(root_dir), "cpp", "tests", "resources")
    CPP_DATA_DIR = os.path.join(CPP_RESOURCES_DIR, "data")
    LORA_TEST_WEIGHTS_TP1 = "lora-test-weights-tp1"
    TP1_WEIGHTS_PATH = os.path.join(CPP_DATA_DIR, LORA_TEST_WEIGHTS_TP1,
                                    "source.npy")
    TP1_CONFIG_PATH = os.path.join(CPP_DATA_DIR, LORA_TEST_WEIGHTS_TP1,
                                   "config.npy")

    @classmethod
    def setUpClass(cls):
        """
        Setup the lora test data resources
        """
        cpp_script_dir = os.path.join(cls.CPP_RESOURCES_DIR, "scripts")

        # No reason to run this script for each test.
        # TODO: move this to a fixture that runs once.
        generate_lora_data_args_tp1 = [
            sys.executable,
            f"{cpp_script_dir}/generate_test_lora_weights.py",
            f"--out-dir={cls.CPP_DATA_DIR}/{cls.LORA_TEST_WEIGHTS_TP1}",
            "--tp-size=1",
        ]

        subprocess.check_call(generate_lora_data_args_tp1,
                              cwd=root_dir,
                              shell=False,
                              env=None,
                              timeout=100)

    class MockModelConfig:
        """
        Mock model config for testing purposes. Using values defined in peftCacheManagerTest.cpp
        """

        layer_types: list[LayerType]

        def __init__(self):
            self.vocab_size = 0
            self.num_hidden_layers = 2
            self.num_attention_layers = 2
            self.num_rnn_layers = 0
            self.num_attention_heads = 1
            self.hidden_size = 16
            self.data_type = DataType.HALF

        @property
        def num_kv_heads_per_layer(self):
            return [self.num_attention_heads] * self.num_attention_layers

        @property
        def head_size(self):
            return self.hidden_size // self.num_attention_heads

    class MockPeftCacheManagerConfig:
        """
        Mock PeftCacheManagerConfig that mirrors the C++ test configuration.
        C++ code used:
        """

        def __init__(self):
            self.num_host_module_layer = 2 * 8 * 128
            self.num_device_module_layer = 2 * 8 * 92
            self.max_pages_per_block_host = 8
            self.max_pages_per_block_device = 8
            self.max_adapter_size = 64
            self.put_thread_count = 1
            self.ensure_thread_count = 1
            self.optimal_adapter_size = 8

    def setUp(self):
        mock_config = self.MockModelConfig()
        self.model_config = ModelConfigCpp(
            vocab_size=mock_config.vocab_size,
            num_layers=mock_config.num_hidden_layers,
            num_attention_layers=mock_config.num_attention_layers,
            num_rnn_layers=mock_config.num_rnn_layers,
            num_heads=mock_config.num_attention_heads,
            hidden_size=mock_config.hidden_size,
            data_type=mock_config.data_type)
        self._set_lora_modules()
        self.model_config.use_lora_plugin = True
        self.model_config.max_lora_rank = 64
        self.max_lora_rank = 64
        self.max_cpu_loras = 4
        self.max_loras = 4
        self.num_lora_modules = (mock_config.num_hidden_layers *
                                 len(self.model_config.lora_modules))

    def _set_lora_modules(self):
        lora_modules = [
            LoraModule(module_type=LoraModuleType.ATTN_QKV,
                       in_dim=16,
                       out_dim=3 * 16,
                       in_dim_first=False,
                       out_dim_first=True,
                       in_tp_split_dim=-1,
                       out_tp_split_dim=0),
            LoraModule(module_type=LoraModuleType.ATTN_Q,
                       in_dim=16,
                       out_dim=16,
                       in_dim_first=False,
                       out_dim_first=True,
                       in_tp_split_dim=-1,
                       out_tp_split_dim=0),
            LoraModule(module_type=LoraModuleType.ATTN_K,
                       in_dim=16,
                       out_dim=16,
                       in_dim_first=False,
                       out_dim_first=True,
                       in_tp_split_dim=-1,
                       out_tp_split_dim=0),
            LoraModule(module_type=LoraModuleType.ATTN_V,
                       in_dim=16,
                       out_dim=16,
                       in_dim_first=False,
                       out_dim_first=True,
                       in_tp_split_dim=-1,
                       out_tp_split_dim=0),
            LoraModule(module_type=LoraModuleType.ATTN_DENSE,
                       in_dim=16,
                       out_dim=16,
                       in_dim_first=False,
                       out_dim_first=True,
                       in_tp_split_dim=1,
                       out_tp_split_dim=-1),
            LoraModule(module_type=LoraModuleType.MLP_H_TO_4H,
                       in_dim=16,
                       out_dim=32,
                       in_dim_first=False,
                       out_dim_first=True,
                       in_tp_split_dim=-1,
                       out_tp_split_dim=0),
            LoraModule(module_type=LoraModuleType.MLP_4H_TO_H,
                       in_dim=32,
                       out_dim=16,
                       in_dim_first=False,
                       out_dim_first=True,
                       in_tp_split_dim=1,
                       out_tp_split_dim=-1),
            LoraModule(module_type=LoraModuleType.MLP_GATE,
                       in_dim=16,
                       out_dim=32,
                       in_dim_first=False,
                       out_dim_first=True,
                       in_tp_split_dim=-1,
                       out_tp_split_dim=0),
            LoraModule(module_type=LoraModuleType.CROSS_ATTN_QKV,
                       in_dim=16,
                       out_dim=3 * 16,
                       in_dim_first=False,
                       out_dim_first=True,
                       in_tp_split_dim=-1,
                       out_tp_split_dim=0),
            LoraModule(module_type=LoraModuleType.CROSS_ATTN_Q,
                       in_dim=16,
                       out_dim=16,
                       in_dim_first=False,
                       out_dim_first=True,
                       in_tp_split_dim=-1,
                       out_tp_split_dim=0),
            LoraModule(module_type=LoraModuleType.CROSS_ATTN_K,
                       in_dim=16,
                       out_dim=16,
                       in_dim_first=False,
                       out_dim_first=True,
                       in_tp_split_dim=-1,
                       out_tp_split_dim=0),
            LoraModule(module_type=LoraModuleType.CROSS_ATTN_V,
                       in_dim=16,
                       out_dim=16,
                       in_dim_first=False,
                       out_dim_first=True,
                       in_tp_split_dim=-1,
                       out_tp_split_dim=0),
            LoraModule(module_type=LoraModuleType.CROSS_ATTN_DENSE,
                       in_dim=16,
                       out_dim=16,
                       in_dim_first=False,
                       out_dim_first=True,
                       in_tp_split_dim=1,
                       out_tp_split_dim=-1),
        ]

        self.model_config.lora_modules = lora_modules

    def create_peft_cache_config(self) -> PeftCacheConfig:
        # Use the exact same values from C++ test

        mock_config = self.MockPeftCacheManagerConfig()

        # Create the PeftCacheConfig with parameter names that match the expected API
        peft_cache_config = tllm.PeftCacheConfig(
            num_host_module_layer=mock_config.num_host_module_layer,
            num_device_module_layer=mock_config.num_device_module_layer,
            optimal_adapter_size=mock_config.optimal_adapter_size,
            max_pages_per_block_host=mock_config.max_pages_per_block_host,
            max_adapter_size=mock_config.max_adapter_size,
            num_put_workers=mock_config.put_thread_count,
            num_ensure_workers=mock_config.ensure_thread_count,
        )

        return PeftCacheConfig.from_pybind(peft_cache_config)

    def _create_request(self,
                        request_id,
                        task_id=None,
                        lora_weights=None,
                        lora_config=None,
                        max_new_tokens=1):
        """Create a properly structured LlmRequest with optional task_id."""
        sampling_params = tensorrt_llm.sampling_params.SamplingParams()
        sampling_config = tensorrt_llm.bindings.SamplingConfig(
            sampling_params._get_sampling_config())

        # Convert NumPy arrays to PyTorch tensors if they are provided
        if lora_weights is not None:
            lora_weights = torch.from_numpy(lora_weights)

        if lora_config is not None:
            lora_config = torch.from_numpy(lora_config)

        input_tokens = [i + 1 for i in range(max_new_tokens)]
        request = LlmRequest(
            request_id=request_id,
            max_new_tokens=max_new_tokens,
            input_tokens=input_tokens,
            sampling_config=sampling_config,
            is_streaming=False,
            lora_task_id=task_id,
            lora_weights=lora_weights,
            lora_config=lora_config,
        )

        return request

    def get_lora_data(self):
        """Create mock LoRA weights and config.

        Returns:
            tuple: (weights tensor, config tensor).
        """
        lora_weights = np.load(self.TP1_WEIGHTS_PATH).astype(np.float16)
        lora_config = np.load(self.TP1_CONFIG_PATH)
        return lora_weights, lora_config

    def test_successful_mocked_peft_cache_manager_initialization(self):
        peft_cache_config = self.create_peft_cache_config()

        peft_cache_manager = PeftCacheManager(
            peft_cache_config=peft_cache_config,
            lora_config=LoraConfig(),
            model_config=self.model_config,
            lora_model_config=_text_lora_model_config(self.model_config),
        )

        self.assertTrue(peft_cache_manager.impl.enabled)
        self.assertGreaterEqual(peft_cache_manager.impl.max_host_pages, 1)
        self.assertGreaterEqual(peft_cache_manager.impl.max_device_pages, 1)

    def test_initial_fp8_data_type_configures_cache(self):
        if (not torch.cuda.is_available()
                or torch.cuda.get_device_capability() != (9, 0)):
            self.skipTest("Requires SM90 FP8 support")
        peft_cache_manager = PeftCacheManager(
            peft_cache_config=self.create_peft_cache_config(),
            lora_config=LoraConfig(),
            model_config=self.model_config,
            lora_model_config=_text_lora_model_config(self.model_config),
            initial_data_type=torch.float8_e4m3fn,
        )

        self.assertEqual(peft_cache_manager.data_type, torch.float8_e4m3fn)

    def test_add_request_peft_empty_weights_config(self):
        """Test adding a request with empty LoRA task."""
        peft_cache_config = self.create_peft_cache_config()

        peft_cache_manager = PeftCacheManager(
            peft_cache_config=peft_cache_config,
            lora_config=LoraConfig(),
            model_config=self.model_config,
            lora_model_config=_text_lora_model_config(self.model_config),
        )

        request_id = 0
        task_id = 1
        request = self._create_request(request_id=request_id, task_id=task_id)

        with self.assertRaises(PeftTaskNotCachedException):
            print("Adding request without LoRA task ID")
            peft_cache_manager.add_request_peft(request)

    def test_add_request_peft_empty_batch(self):
        """Test adding a request with empty batch."""
        peft_cache_config = self.create_peft_cache_config()

        peft_cache_manager = PeftCacheManager(
            peft_cache_config=peft_cache_config,
            lora_config=LoraConfig(),
            model_config=self.model_config,
            lora_model_config=_text_lora_model_config(self.model_config),
        )

        empty_context = []
        empty_generation = []
        expected_empty_table = peft_cache_manager.ensure_batch(
            empty_context, empty_generation)
        self.assertEqual(expected_empty_table, {})

    def test_add_request_peft(self):
        """Test adding a request with properly configured LoRA weights and config."""
        peft_cache_config = self.create_peft_cache_config()

        peft_cache_manager = PeftCacheManager(
            peft_cache_config=peft_cache_config,
            lora_config=LoraConfig(),
            model_config=self.model_config,
            lora_model_config=_text_lora_model_config(self.model_config),
        )

        request_id = 3
        task_id = 1
        weights, config = self.get_lora_data()
        lora_request = self._create_request(request_id=request_id,
                                            task_id=task_id,
                                            lora_weights=weights,
                                            lora_config=config)

        peft_cache_manager.add_request_peft(lora_request)

        context_batch = []
        context_batch.append(lora_request)
        generation_batch = []

        result = peft_cache_manager.ensure_batch(context_batch,
                                                 generation_batch)

        self.assertIsNotNone(result)
        self.assertIn(request_id, result)

        peft_table = result[request_id]

        self.assertEqual(len(peft_table), self.num_lora_modules)

    def test_put_get(self):
        """Test adding a request with properly configured LoRA weights and config."""
        peft_cache_config = self.create_peft_cache_config()

        peft_cache_manager = PeftCacheManager(
            peft_cache_config=peft_cache_config,
            lora_config=LoraConfig(),
            model_config=self.model_config,
            lora_model_config=_text_lora_model_config(self.model_config),
        )

        request_id = 0
        task_id = 1234
        weights, config = self.get_lora_data()
        lora_request = self._create_request(
            request_id=request_id,
            task_id=task_id,
            lora_weights=weights,
            lora_config=config,
            max_new_tokens=4,
        )

        peft_cache_manager.add_request_peft(lora_request)

        context_batch = []
        context_batch.append(lora_request)
        generation_batch = []

        result = peft_cache_manager.ensure_batch(context_batch,
                                                 generation_batch)

        self.assertIsNotNone(result)
        self.assertIn(request_id, result)

        peft_table = result[request_id]

        expected_values = [
            # Format: (pageId, slotIdx, inSize, outSize, moduleId, layerId, adapterSize, numSlots)
            (0, 0, 128, 384, 0, 0, 8, 16),
            (0, 16, 128, 384, 0, 1, 8, 16),
            (0, 32, 64, 64, 1, 0, 4, 4),
            (0, 36, 64, 64, 1, 1, 4, 4),
            (0, 40, 64, 64, 2, 0, 4, 4),
            (0, 44, 64, 64, 2, 1, 4, 4),
            (0, 48, 64, 64, 3, 0, 4, 4),
            (0, 52, 64, 64, 3, 1, 4, 4),
            (0, 56, 128, 128, 4, 0, 8, 8),
            (0, 64, 128, 128, 4, 1, 8, 8),
            (0, 72, 128, 256, 5, 0, 8, 12),
            (0, 84, 128, 256, 5, 1, 8, 12),
            (0, 96, 256, 128, 6, 0, 8, 12),
            (0, 108, 256, 128, 6, 1, 8, 12),
            (0, 120, 128, 256, 7, 0, 8, 12),
            (0, 132, 128, 256, 7, 1, 8, 12),
            (0, 144, 128, 384, 8, 0, 8, 16),
            (0, 160, 128, 384, 8, 1, 8, 16),
            (0, 176, 64, 64, 9, 0, 4, 4),
            (0, 180, 64, 64, 9, 1, 4, 4),
            (0, 184, 64, 64, 10, 0, 4, 4),
            (0, 188, 64, 64, 10, 1, 4, 4),
            (0, 192, 64, 64, 11, 0, 4, 4),
            (0, 196, 64, 64, 11, 1, 4, 4),
            (0, 200, 128, 128, 12, 0, 8, 8),
            (0, 208, 128, 128, 12, 1, 8, 8),
        ]

        # Verify number of entries matches expected
        self.assertEqual(len(peft_table), len(expected_values))

        for i, entry in enumerate(peft_table):
            self.assertEqual(entry.page_id, expected_values[i][0])
            self.assertEqual(entry.slot_idx, expected_values[i][1])
            self.assertEqual(entry.in_size, expected_values[i][2])
            self.assertEqual(entry.out_size, expected_values[i][3])
            self.assertEqual(entry.module_id, expected_values[i][4])
            self.assertEqual(entry.layer_id, expected_values[i][5])
            self.assertEqual(entry.adapter_size, expected_values[i][6])
            self.assertEqual(entry.num_slots, expected_values[i][7])

    def test_peft_cache_manager_teardown_without_ensure_batch(self) -> None:
        """Destroy PeftCacheManager under the GIL with active put workers."""
        peft_cache_config = self.create_peft_cache_config()
        weights, config = self.get_lora_data()
        teardown_cycles = 16
        watchdog_timeout_s = 120

        # Use a C-thread watchdog because pytest-timeout's thread mode
        # needs the GIL.
        faulthandler.dump_traceback_later(watchdog_timeout_s, exit=True)
        try:
            for i in range(teardown_cycles):
                peft_cache_manager = PeftCacheManager(
                    peft_cache_config=peft_cache_config,
                    lora_config=LoraConfig(),
                    model_config=self.model_config,
                    lora_model_config=_text_lora_model_config(
                        self.model_config),
                )
                lora_request = self._create_request(
                    request_id=i,
                    task_id=i + 1,
                    lora_weights=weights.copy(),
                    lora_config=config.copy(),
                )
                peft_cache_manager.add_request_peft(lora_request)
                # Drop Python's reference so the queued put task holds the
                # last handle.
                del lora_request
                peft_cache_manager.shutdown()
                del peft_cache_manager
        finally:
            faulthandler.cancel_dump_traceback_later()

    def test_adjust_window_sizes_for_vswa(self):
        window_size_to_layers = {
            100: [0, 1, 2, 3],
            200: [4, 5, 6],
            7000: [7, 8],
        }
        max_attention_window_vec = [100] * 4 + [200] * 3 + [7000] * 2

        model_config = self.MockModelConfig()
        model_config.num_attention_heads = 2
        model_config.hidden_size = 2
        model_config.data_type = DataType.HALF

        total_layers = [
            i for layers in window_size_to_layers.values() for i in layers
        ]

        model_config.num_hidden_layers = len(total_layers)
        model_config.num_attention_layers = len(total_layers)
        model_config.layer_types = [LayerType.ATTENTION
                                    ] * model_config.num_attention_layers

        kv_factor = 2
        cache_bytes_per_token_per_layer = 32

        # Define test cases:
        #    (memory_bytes, expected_window_sizes, max_tokens, description)
        #    If max_tokens is None, then it will use the default value of KvCacheConfig.
        test_cases = [
            (
                # Case 1: Limited memory - windows get clamped
                cache_bytes_per_token_per_layer * (100 * 4 + 130 * 5) + 4,
                {
                    100: [0, 1, 2, 3],
                    130: [4, 5, 6, 7, 8],
                },
                [100] * 4 + [130] * 5,
                None,
                "limited_memory_clamped_windows"),
            (
                # Case 2: Less limited memory - the largest window get clamped
                cache_bytes_per_token_per_layer *
                (100 * 4 + 200 * 3 + 1017 * 2) + 4,
                {
                    100: [0, 1, 2, 3],
                    200: [4, 5, 6],
                    1017: [7, 8],
                },
                [100] * 4 + [200] * 3 + [1017] * 2,
                None,
                "less_limited_memory_clamped_windows"),
            (
                # Case 3: Sufficient memory - no clamping needed
                cache_bytes_per_token_per_layer *
                (100 * 4 + 200 * 3 + 7000 * 2) + 9402,
                {
                    100: [0, 1, 2, 3],
                    200: [4, 5, 6],
                    7000: [7, 8],
                },
                [100] * 4 + [200] * 3 + [7000] * 2,
                None,
                "sufficient_memory_no_clamping"),
            (
                # Case 4: Very limited memory - all windows get small values
                cache_bytes_per_token_per_layer * (51 * 9) + 1,
                {
                    51: [0, 1, 2, 3, 4, 5, 6, 7, 8],
                },
                [51] * 9,
                None,
                "very_limited_memory_all_clamped"),
            (
                # Case 5: Less limited memory but max_tokens is given.
                # memory is enough for 1017 tokens, it will be clamped by max_tokens=134.
                cache_bytes_per_token_per_layer * (100 * 4 + 134 * 5) + 4,
                {
                    100: [0, 1, 2, 3],
                    134: [4, 5, 6, 7, 8],
                },
                [100] * 4 + [134] * 5,
                134,
                "less_limited_memory_but_clamped_by_max_tokens"),
        ]

        for memory_bytes, expected_window_sizes, expected_max_attention_window_vec, max_tokens, description in test_cases:
            with self.subTest(case=description, memory_bytes=memory_bytes):
                kv_cache_config_params = {
                    "max_attention_window": max_attention_window_vec,
                    "free_gpu_memory_fraction": 1.0,
                    "host_cache_size": 0,
                    "max_gpu_total_bytes": memory_bytes,
                }
                kv_cache_config = TestResourceManager._create_kv_cache_config_for_kv_cache_manager(
                    kv_cache_config_params)
                mapping = Mapping(world_size=1, tp_size=1, pp_size=1)

                manager = KVCacheManager(
                    kv_cache_config=kv_cache_config,
                    kv_cache_type=tensorrt_llm.bindings.internal.batch_manager.
                    CacheType.SELF,
                    num_layers=model_config.num_attention_layers,
                    num_kv_heads=8,
                    head_dim=model_config.head_size,
                    tokens_per_block=32,
                    max_seq_len=max(max_attention_window_vec),
                    max_batch_size=1,
                    mapping=mapping,
                    dtype=model_config.data_type,
                    model_config=model_config,
                    max_beam_width=1,
                )

                adjusted, adjusted_max_attention_window_vec = manager.adjust_window_sizes_for_vswa(
                    window_size_to_layers=window_size_to_layers,
                    max_attention_window_vec=max_attention_window_vec,
                    model_config=model_config,
                    kv_cache_config=kv_cache_config,
                    pool_memory_bytes=memory_bytes,
                    kv_factor=kv_factor,
                    dtype=model_config.data_type,
                    is_cross_attention=False,
                )

                self.assertEqual(
                    adjusted, expected_window_sizes,
                    f"Test case '{description}' failed.\n"
                    f"Memory bytes: {memory_bytes}\n"
                    f"Actual: {adjusted}\n"
                    f"Expected: {expected_window_sizes}")
                self.assertEqual(
                    adjusted_max_attention_window_vec,
                    expected_max_attention_window_vec,
                    f"Test case '{description}' failed.\n"
                    f"Memory bytes: {memory_bytes}\n"
                    f"Actual: {adjusted_max_attention_window_vec}\n"
                    f"Expected: {expected_max_attention_window_vec}")

    @staticmethod
    def _create_model_config_for_kv_cache_manager() -> ModelConfigCpp:
        """
        Create a simple model config for KVCacheManager test.
        """

        model_config_params = {
            "vocab_size": 0,
            "num_layers": 4,
            "num_attention_layers": 4,
            "num_rnn_layers": 0,
            "num_heads": 64,
            "hidden_size": 64,
            "data_type": DataType.HALF
        }
        num_kv_heads = 8

        model_config = ModelConfigCpp(**model_config_params)
        model_config.layer_types = [LayerType.ATTENTION
                                    ] * model_config.num_attention_layers()
        model_config.set_num_kv_heads(num_kv_heads)

        return model_config

    @staticmethod
    def _create_kv_cache_config_for_kv_cache_manager(
            params: dict) -> KvCacheConfig:
        """
        Create a KV cache config for KVCacheManager test.
        """
        return KvCacheConfig(**params)

    def test_calculate_max_num_blocks_for_vswa(self):
        # Construct a minimal mapping (single-rank, no TP/PP)
        mapping = Mapping(world_size=1, tp_size=1, pp_size=1)

        # Construct model config
        model_config = TestResourceManager._create_model_config_for_kv_cache_manager(
        )

        # Construct KV cache config
        free_gpu_memory_fraction = 0.1
        max_attention_window = [64, 128]
        max_gpu_total_bytes = 32 * 1024 * 1024  # 32MB
        enable_block_reuse = False
        host_cache_size = 32 * 1024 * 1024  # 32MB

        # mock values for torch.cuda.mem_get_info to return a fixed value
        fixed_free_mem = 128 * 1024 * 1024  # 128MB
        fixed_total_mem = 256 * 1024 * 1024  # 256MB

        class MemTestCase(NamedTuple):
            case_name: str
            kv_cache_config_params: dict
            expected_memory_bytes: Tuple[
                int,
                int]  # (primary_pool_memory_bytes, secondary_pool_memory_bytes)

        test_cases = [
            # Case 1:
            # max_gpu_total_bytes is set, even if free_gpu_memory_fraction is set, we will use max_gpu_total_bytes
            # host_cache_size is set, we will use host_cache_size
            MemTestCase(
                case_name="max_gpu_total_bytes is set, host_cache_size is set",
                kv_cache_config_params={
                    "max_attention_window": max_attention_window,
                    "free_gpu_memory_fraction": free_gpu_memory_fraction,
                    "max_gpu_total_bytes": max_gpu_total_bytes,
                    "enable_block_reuse": enable_block_reuse,
                    "host_cache_size": host_cache_size,
                },
                expected_memory_bytes=(max_gpu_total_bytes, host_cache_size),
            ),

            # Case 2:
            # max_gpu_total_bytes is not set, we will use free_gpu_memory_fraction
            # host_cache_size is not set, we will use 0
            MemTestCase(
                case_name=
                "max_gpu_total_bytes is not set, host_cache_size is not set",
                kv_cache_config_params={
                    "max_attention_window": max_attention_window,
                    "free_gpu_memory_fraction": free_gpu_memory_fraction,
                    "enable_block_reuse": enable_block_reuse,
                },
                expected_memory_bytes=(int(fixed_free_mem *
                                           free_gpu_memory_fraction), 0),
            ),
        ]

        tokens_per_block = 32
        model_config.tokens_per_block = tokens_per_block
        max_seq_len = max(max_attention_window)
        max_batch_size = 1
        max_beam_width = 1

        for case_name, kv_cache_config_params, expected_memory_bytes in test_cases:
            with self.subTest(case=case_name):
                kv_cache_config = TestResourceManager._create_kv_cache_config_for_kv_cache_manager(
                    kv_cache_config_params)
                with patch('torch.cuda.mem_get_info',
                           return_value=(fixed_free_mem, fixed_total_mem)):
                    # Create a real KVCacheManager, it will run calculate_max_num_blocks_for_vswa in __init__
                    manager = KVCacheManager(
                        kv_cache_config=kv_cache_config,
                        kv_cache_type=tensorrt_llm.bindings.internal.
                        batch_manager.CacheType.SELF,
                        num_layers=model_config.num_attention_layers(),
                        num_kv_heads=model_config.num_kv_heads(
                            0
                        ),  # NOTE: assume same number of kv heads for all layers
                        head_dim=model_config.head_size,
                        tokens_per_block=tokens_per_block,
                        max_seq_len=max_seq_len,
                        max_batch_size=max_batch_size,
                        mapping=mapping,
                        dtype=model_config.data_type,
                        model_config=model_config,
                        max_beam_width=max_beam_width,
                    )
                    try:
                        expected_primary, expected_secondary = expected_memory_bytes
                        self.assertEqual(
                            manager._primary_pool_memory_bytes,
                            expected_primary,
                            f"Test case '{case_name}' failed.\n"
                            f"Expected primary pool memory bytes: {expected_primary}\n"
                            f"Actual primary pool memory bytes: {manager._primary_pool_memory_bytes}"
                        )
                        self.assertEqual(
                            manager._secondary_pool_memory_bytes,
                            expected_secondary,
                            f"Test case '{case_name}' failed.\n"
                            f"Expected secondary pool memory bytes: {expected_secondary}\n"
                            f"Actual secondary pool memory bytes: {manager._secondary_pool_memory_bytes}"
                        )
                    except Exception as e:
                        self.fail(f"Test case '{case_name}' failed: {e}")
                    finally:
                        manager.shutdown()

    @staticmethod
    def create_llm_request(id, input_tokens, new_tokens=1):
        sampling_params = SamplingParams()
        req = LlmRequest(request_id=id,
                         max_new_tokens=new_tokens,
                         input_tokens=input_tokens,
                         sampling_config=tensorrt_llm.bindings.SamplingConfig(
                             sampling_params._get_sampling_config()),
                         is_streaming=False)
        return req

    def test_kv_cache_reset_reuse_state(self):

        global_kvcache_config = KvCacheConfig(free_gpu_memory_fraction=0.4,
                                              event_buffer_max_size=1024,
                                              enable_block_reuse=True,
                                              max_tokens=256)

        kv_cache_manager = KVCacheManager(
            kv_cache_config=global_kvcache_config,
            kv_cache_type=tensorrt_llm.bindings.internal.batch_manager.
            CacheType.SELF,
            num_layers=2,
            num_kv_heads=2,
            head_dim=128,
            tokens_per_block=64,
            max_seq_len=1024,
            max_batch_size=1,
            mapping=Mapping(),
        )

        # First request: Add sequence and store blocks for reuse
        req1 = self.create_llm_request(0, [1, 2, 3, 4, 5])
        kv_cache_manager.impl.add_sequence_batch(
            [(req1.py_request_id, req1.prompt_len, 1)], [req1])

        stats_initial = kv_cache_manager.get_kv_cache_stats()
        initial_reused_blocks = stats_initial.reused_blocks

        simulate_prefill_completion_only_use_for_testing(req1)
        kv_cache_manager.free_resources(req1)

        # Second request with same tokens - should reuse blocks from the reuse tree
        req2 = self.create_llm_request(1, [1, 2, 3, 4, 5])
        kv_cache_manager.impl.add_sequence_batch(
            [(req2.py_request_id, req2.prompt_len, 1)], [req2])

        stats_after_reuse = kv_cache_manager.get_kv_cache_stats()
        self.assertGreater(
            stats_after_reuse.reused_blocks, initial_reused_blocks,
            f"Second request should reuse blocks. "
            f"reused_blocks before: {initial_reused_blocks}, after: {stats_after_reuse.reused_blocks}"
        )

        simulate_prefill_completion_only_use_for_testing(req2)
        kv_cache_manager.free_resources(req2)

        # Reset reuse state
        kv_cache_manager.reset_reuse_state()
        stats_after_reset = kv_cache_manager.get_kv_cache_stats()
        reused_blocks_after_reset = stats_after_reset.reused_blocks

        # Third request with same tokens - should NOT reuse blocks after reset
        req3 = self.create_llm_request(2, [1, 2, 3, 4, 5])
        kv_cache_manager.impl.add_sequence_batch(
            [(req3.py_request_id, req3.prompt_len, 1)], [req3])

        stats_after_third = kv_cache_manager.get_kv_cache_stats()
        self.assertEqual(
            stats_after_third.reused_blocks, reused_blocks_after_reset,
            f"Third request should NOT reuse blocks after reset. "
            f"reused_blocks after reset: {reused_blocks_after_reset}, after third request: {stats_after_third.reused_blocks}"
        )
        simulate_prefill_completion_only_use_for_testing(req3)
        kv_cache_manager.free_resources(req3)

    def test_free_resources_poisoned_request_skips_reuse_store(self):
        """A py_kv_reuse_poisoned release must not publish reuse blocks.

        A context request that failed before completing its first chunk has
        written no KV, but releaseBlocks' legacy fallback stores blocks for
        requests still at context position 0. The poisoned release must
        store nothing, while an untagged position-0 release keeps the legacy
        fallback behavior. Runs against the real remove_sequence binding,
        pinning the call signature free_resources uses.
        """
        kv_cache_manager = KVCacheManager(
            kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=0.4,
                                          enable_block_reuse=True,
                                          max_tokens=256),
            kv_cache_type=tensorrt_llm.bindings.internal.batch_manager.
            CacheType.SELF,
            num_layers=2,
            num_kv_heads=2,
            head_dim=128,
            tokens_per_block=64,
            max_seq_len=1024,
            max_batch_size=1,
            mapping=Mapping(),
        )
        try:
            tokens = [1, 2, 3, 4, 5]
            initial_reused = kv_cache_manager.get_kv_cache_stats().reused_blocks

            # Failed first-chunk prefill: still at context position 0.
            req1 = self.create_llm_request(0, tokens)
            kv_cache_manager.impl.add_sequence_batch(
                [(req1.py_request_id, req1.prompt_len, 1)], [req1])
            req1.py_kv_reuse_poisoned = True
            kv_cache_manager.free_resources(req1)

            req2 = self.create_llm_request(1, tokens)
            kv_cache_manager.impl.add_sequence_batch(
                [(req2.py_request_id, req2.prompt_len, 1)], [req2])
            stats = kv_cache_manager.get_kv_cache_stats()
            self.assertEqual(
                stats.reused_blocks, initial_reused,
                "A poisoned (failed first-chunk) release must not publish "
                "its unwritten blocks for reuse")

            # Control: an untagged position-0 release keeps the legacy
            # fallback, which stores the prompt's blocks for reuse.
            kv_cache_manager.free_resources(req2)
            req3 = self.create_llm_request(2, tokens)
            kv_cache_manager.impl.add_sequence_batch(
                [(req3.py_request_id, req3.prompt_len, 1)], [req3])
            stats = kv_cache_manager.get_kv_cache_stats()
            self.assertGreater(
                stats.reused_blocks, initial_reused,
                "An untagged position-0 release must keep the legacy "
                "fallback store")
            kv_cache_manager.free_resources(req3)
        finally:
            kv_cache_manager.shutdown()

    def test_batch_cache_indices_honor_requested_blocks_for_beam0(self):
        """V1 returns and truncates only beam 0's cache indices."""
        kv_cache_manager = KVCacheManager(
            kv_cache_config=KvCacheConfig(max_tokens=256,
                                          enable_block_reuse=False),
            kv_cache_type=tensorrt_llm.bindings.internal.batch_manager.
            CacheType.SELF,
            num_layers=2,
            num_kv_heads=2,
            head_dim=128,
            tokens_per_block=8,
            max_seq_len=64,
            max_batch_size=1,
            max_beam_width=2,
            mapping=Mapping(),
        )
        try:
            request_id = 7
            kv_cache_manager.add_dummy_requests([request_id], [64],
                                                max_beam_width=2)

            full_indices = kv_cache_manager.get_batch_cache_indices(
                [request_id])
            requested_blocks = 4
            truncated_indices = kv_cache_manager.get_batch_cache_indices(
                [request_id],
                num_blocks_per_seq=[requested_blocks],
            )

            self.assertGreater(len(full_indices[0]), requested_blocks)
            self.assertEqual(truncated_indices,
                             [full_indices[0][:requested_blocks]])
        finally:
            kv_cache_manager.shutdown()

    @staticmethod
    def _create_beam_search_kv_cache_manager(max_beam_width: int,
                                             max_batch_size: int = 1):
        # 32 blocks of 8 tokens.
        return KVCacheManager(
            kv_cache_config=KvCacheConfig(max_tokens=256,
                                          enable_block_reuse=False),
            kv_cache_type=tensorrt_llm.bindings.internal.batch_manager.
            CacheType.SELF,
            num_layers=2,
            num_kv_heads=2,
            head_dim=128,
            tokens_per_block=8,
            max_seq_len=256,
            max_batch_size=max_batch_size,
            max_beam_width=max_beam_width,
            mapping=Mapping(),
        )

    def test_dummy_request_block_count_matches_beam_search_allocation(self):
        """Prompt-covered blocks are shared among beams; the partial last
        block is allocated once per beam."""
        beam_width = 4
        kv_cache_manager = self._create_beam_search_kv_cache_manager(beam_width)
        try:
            total_free = kv_cache_manager.get_num_free_blocks()
            for request_id, token_num in enumerate([1, 8, 9, 100, 128]):
                requests = kv_cache_manager.add_dummy_requests(
                    [request_id], [token_num],
                    is_gen=True,
                    max_beam_width=beam_width)
                self.assertIsNotNone(requests)
                used_blocks = (total_free -
                               kv_cache_manager.get_num_free_blocks())
                self.assertEqual(
                    used_blocks,
                    kv_cache_manager._get_num_blocks_for_dummy_request(
                        token_num, 0, beam_width), f"token_num={token_num}")
                kv_cache_manager.free_resources(requests[0])
        finally:
            kv_cache_manager.shutdown()

    def test_get_num_available_tokens_accounts_for_beam_width(self):
        """Every length up to the reported capacity must fit with beam
        search, including lengths that are not block aligned."""
        beam_width = 4
        kv_cache_manager = self._create_beam_search_kv_cache_manager(beam_width)
        try:
            self.assertEqual(kv_cache_manager.get_num_free_blocks(), 32)
            self.assertEqual(
                kv_cache_manager.get_num_available_tokens(
                    token_num_upper_bound=1024), 256)
            capacity = kv_cache_manager.get_num_available_tokens(
                token_num_upper_bound=1024, max_beam_width=beam_width)
            # 32 free blocks minus one per-beam tail block for each beam.
            self.assertEqual(capacity, (32 - beam_width + 1) * 8 - 1)
            for token_num in range(1, capacity + 1):
                requests = kv_cache_manager.add_dummy_requests(
                    [0], [token_num], is_gen=True, max_beam_width=beam_width)
                self.assertIsNotNone(requests, f"token_num={token_num}")
                kv_cache_manager.free_resources(requests[0])
            self.assertEqual(kv_cache_manager.get_num_free_blocks(), 32)
        finally:
            kv_cache_manager.shutdown()

    def test_add_dummy_requests_beam_search_returns_none_when_pool_too_small(
            self):
        """Dummy requests that cannot fit with beam search are skipped
        instead of failing inside the block manager, and nothing leaks."""
        beam_width = 4
        kv_cache_manager = self._create_beam_search_kv_cache_manager(
            beam_width, max_batch_size=16)
        try:
            total_free = kv_cache_manager.get_num_free_blocks()
            # 31 shared blocks plus one tail block per beam: 35 > 32.
            self.assertIsNone(
                kv_cache_manager.add_dummy_requests([0], [255],
                                                    is_gen=True,
                                                    max_beam_width=beam_width))
            # One per-beam block per request: 9 * 4 = 36 > 32.
            self.assertIsNone(
                kv_cache_manager.add_dummy_requests(list(range(9)),
                                                    is_gen=True,
                                                    max_beam_width=beam_width))
            self.assertEqual(kv_cache_manager.get_num_free_blocks(), total_free)
            # 8 * 4 = 32 blocks fits exactly.
            requests = kv_cache_manager.add_dummy_requests(
                list(range(8)), is_gen=True, max_beam_width=beam_width)
            self.assertIsNotNone(requests)
            self.assertEqual(kv_cache_manager.get_num_free_blocks(), 0)
            for request in requests:
                kv_cache_manager.free_resources(request)
            self.assertEqual(kv_cache_manager.get_num_free_blocks(), total_free)
        finally:
            kv_cache_manager.shutdown()

    def test_beam_search_dummy_requests_with_draft_tokens(self):
        """Draft tokens appended to a beam-search dummy request are allocated
        once per beam; capacity and the fit check must account for them."""
        beam_width = 4
        num_draft_tokens = 3
        kv_cache_manager = self._create_beam_search_kv_cache_manager(beam_width)
        try:
            total_free = kv_cache_manager.get_num_free_blocks()
            self.assertEqual(total_free, 32)
            for request_id, token_num in enumerate([1, 5, 6, 8, 100]):
                requests = kv_cache_manager.add_dummy_requests(
                    [request_id], [token_num],
                    is_gen=True,
                    max_num_draft_tokens=num_draft_tokens,
                    max_beam_width=beam_width)
                self.assertIsNotNone(requests)
                used_blocks = (total_free -
                               kv_cache_manager.get_num_free_blocks())
                self.assertEqual(
                    used_blocks,
                    kv_cache_manager._get_num_blocks_for_dummy_request(
                        token_num, num_draft_tokens, beam_width),
                    f"token_num={token_num}")
                kv_cache_manager.free_resources(requests[0])

            capacity = kv_cache_manager.get_num_available_tokens(
                token_num_upper_bound=1024,
                max_num_draft_tokens=num_draft_tokens,
                max_beam_width=beam_width)
            # The worst-case tail (7 prompt tokens + 3 draft tokens) takes two
            # blocks per beam: 32 - 2 * 4 = 24 blocks remain for shared ones.
            self.assertEqual(capacity, (24 + 1) * 8 - 1)
            for token_num in range(1, capacity + 1):
                requests = kv_cache_manager.add_dummy_requests(
                    [0], [token_num],
                    is_gen=True,
                    max_num_draft_tokens=num_draft_tokens,
                    max_beam_width=beam_width)
                self.assertIsNotNone(requests, f"token_num={token_num}")
                kv_cache_manager.free_resources(requests[0])

            # 28 shared blocks plus two tail blocks per beam: 36 > 32.
            self.assertIsNone(
                kv_cache_manager.add_dummy_requests(
                    [0], [230],
                    is_gen=True,
                    max_num_draft_tokens=num_draft_tokens,
                    max_beam_width=beam_width))
            self.assertEqual(kv_cache_manager.get_num_free_blocks(), total_free)
        finally:
            kv_cache_manager.shutdown()

    def test_add_dummy_requests_failure_frees_partial_allocation(self):
        """A partial add_dummy_requests failure must free every block it
        allocated (TRTLLM-14903): leaked blocks on the minimal pool built for
        cache-size estimation starve the estimation requests and hang startup.
        """
        kv_cache_manager = KVCacheManager(
            kv_cache_config=KvCacheConfig(max_tokens=256,
                                          enable_block_reuse=False),
            kv_cache_type=tensorrt_llm.bindings.internal.batch_manager.
            CacheType.SELF,
            num_layers=2,
            num_kv_heads=2,
            head_dim=128,
            tokens_per_block=64,
            max_seq_len=1024,
            max_batch_size=2,
            mapping=Mapping(),
        )
        try:
            total_free = kv_cache_manager.get_num_free_blocks()
            self.assertEqual(total_free, 4)
            # Both sequences fit in one block each, but the per-request draft
            # add_token loop needs two more blocks per request: request 0
            # drains the pool and request 1's first add_token raises, after
            # three of the four blocks were already allocated.
            with self.assertRaises(Exception):
                kv_cache_manager.add_dummy_requests([0, 1],
                                                    token_nums=[64, 64],
                                                    is_gen=True,
                                                    max_num_draft_tokens=128)
            self.assertEqual(kv_cache_manager._preprepared_dummy_request_ids,
                             set())
            self.assertEqual(kv_cache_manager.get_num_free_blocks(), total_free)
            # The freed pool must serve follow-up allocations.
            requests = kv_cache_manager.add_dummy_requests([2], token_nums=[64])
            self.assertIsNotNone(requests)
            kv_cache_manager.free_resources(requests[0])
            self.assertEqual(kv_cache_manager.get_num_free_blocks(), total_free)
        finally:
            kv_cache_manager.shutdown()

    def test_kv_cache_manager_with_execution_stream(self):
        """
        Test that KVCacheManager uses the provided execution_stream.
        """
        # Create a dedicated execution stream
        execution_stream = torch.cuda.Stream()

        kv_cache_config = KvCacheConfig(
            free_gpu_memory_fraction=0.1,
            max_tokens=256,
        )

        # Create KVCacheManager with the execution stream
        kv_cache_manager = KVCacheManager(
            kv_cache_config=kv_cache_config,
            kv_cache_type=tensorrt_llm.bindings.internal.batch_manager.
            CacheType.SELF,
            num_layers=2,
            num_kv_heads=2,
            head_dim=128,
            tokens_per_block=64,
            max_seq_len=1024,
            max_batch_size=1,
            mapping=Mapping(),
            execution_stream=execution_stream,
        )

        # Verify the KVCacheManager uses the provided execution stream
        # The internal stream should be the same as the execution stream we provided
        self.assertEqual(
            kv_cache_manager._stream.cuda_stream, execution_stream.cuda_stream,
            "KVCacheManager should use the provided execution_stream")

        kv_cache_manager.shutdown()

    def test_kv_cache_manager_without_execution_stream(self):
        """Test that KVCacheManager creates its own stream when no execution_stream is provided.

        This verifies backward compatibility.
        """
        kv_cache_config = KvCacheConfig(
            free_gpu_memory_fraction=0.1,
            max_tokens=256,
        )

        # Create KVCacheManager without providing an execution stream
        kv_cache_manager = KVCacheManager(
            kv_cache_config=kv_cache_config,
            kv_cache_type=tensorrt_llm.bindings.internal.batch_manager.
            CacheType.SELF,
            num_layers=2,
            num_kv_heads=2,
            head_dim=128,
            tokens_per_block=64,
            max_seq_len=1024,
            max_batch_size=1,
            mapping=Mapping(),
        )

        # Verify the KVCacheManager creates its own stream
        self.assertIsNotNone(
            kv_cache_manager._stream,
            "KVCacheManager should create its own stream when none is provided")

        # The stream should not be the default stream (0)
        self.assertNotEqual(kv_cache_manager._stream.cuda_stream, 0,
                            "KVCacheManager should not use the default stream")

        kv_cache_manager.shutdown()

    def test_peft_cache_manager_with_execution_stream(self):
        """Test that PeftCacheManager uses the provided execution_stream.
        """
        peft_cache_config = self.create_peft_cache_config()
        execution_stream = torch.cuda.Stream()

        # Create PeftCacheManager with execution_stream
        peft_cache_manager = PeftCacheManager(
            peft_cache_config=peft_cache_config,
            lora_config=LoraConfig(),
            model_config=self.model_config,
            lora_model_config=_text_lora_model_config(self.model_config),
            execution_stream=execution_stream,
        )

        # The PeftCacheManager should be created successfully with the provided stream
        self.assertTrue(peft_cache_manager.impl.enabled)

    def _reload_ckpt_source(self, server_ckpt_source, request_ckpt_source):
        """Return the ckpt_source add_request_peft reloads an adapter with."""
        peft_cache_manager = PeftCacheManager(
            peft_cache_config=self.create_peft_cache_config(),
            lora_config=LoraConfig(lora_ckpt_source=server_ckpt_source),
            model_config=self.model_config,
            lora_model_config=_text_lora_model_config(self.model_config),
        )
        peft_cache_manager.impl = MagicMock()
        peft_cache_manager.impl.is_task_cached.return_value = False
        lora_manager = MagicMock()
        lora_manager.cpp_lora_weights = {7: torch.zeros(1)}
        lora_manager.cpp_lora_config = {7: torch.zeros(1)}
        peft_cache_manager._lora_manager = lora_manager

        request = self._create_request(request_id=0, task_id=7)
        request.py_lora_path = "/path/to/adapter"
        request.py_lora_ckpt_source = request_ckpt_source
        peft_cache_manager.add_request_peft(request)

        lora_manager.load_from_ckpt.assert_called_once()
        return lora_manager.load_from_ckpt.call_args.kwargs["ckpt_source"]

    def test_add_request_peft_reloads_with_request_ckpt_source(self):
        """The engine-side reload uses the format the request was admitted with."""
        self.assertEqual(self._reload_ckpt_source("nemo", "hf"), "hf")
        self.assertEqual(self._reload_ckpt_source("hf", "nemo"), "nemo")

    def test_add_request_peft_reload_defaults_to_config_ckpt_source(self):
        """Without a per-request format, the reload uses the LoRA config's."""
        self.assertEqual(self._reload_ckpt_source("nemo", None), "nemo")
        self.assertEqual(self._reload_ckpt_source("hf", None), "hf")


@pytest.mark.cpu_only
class TestKVCacheManagerConnectorReporting(unittest.TestCase):
    """Which allocations the V1 manager reports to an attached connector."""

    @staticmethod
    def _make_manager(connector) -> KVCacheManager:
        manager = KVCacheManager.__new__(KVCacheManager)
        manager.mapping = Mapping()
        manager.impl = MagicMock()
        manager.is_draft = False
        manager.num_extra_kv_tokens = 0
        manager.kv_cache_type = tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF
        manager.kv_connector_manager = connector
        manager._kv_reserve_draft_tokens = 0
        manager._preprepared_dummy_request_ids = set()
        manager.get_cache_indices = MagicMock(return_value=[4, 5])
        return manager

    @staticmethod
    def _context_batch() -> ScheduledRequests:
        request = SimpleNamespace(py_request_id=1,
                                  prompt_len=64,
                                  py_beam_width=1,
                                  py_draft_tokens=[],
                                  is_first_context_chunk=True,
                                  is_last_context_chunk=True)
        batch = ScheduledRequests()
        batch.context_requests_last_chunk = [request]
        return batch

    def test_a_fresh_allocation_is_reported(self):
        connector = MagicMock(capacity_only=False)
        connector.should_add_sequence.return_value = True
        manager = self._make_manager(connector)

        manager.prepare_resources(self._context_batch())

        connector.update_state_after_alloc.assert_called_once()
        self.assertEqual(connector.update_state_after_alloc.call_args.args[1],
                         [4, 5])

    def test_a_capacity_only_connector_is_told_of_no_allocation(self):
        """It cannot reach these blocks, so gathering indices is wasted."""
        connector = MagicMock(capacity_only=True)
        connector.should_add_sequence.return_value = True
        manager = self._make_manager(connector)

        manager.prepare_resources(self._context_batch())

        manager.get_cache_indices.assert_not_called()
        connector.update_state_after_alloc.assert_not_called()


@pytest.mark.cpu_only
class TestKVCacheManagerPrepreparedDummies(unittest.TestCase):

    @staticmethod
    def _make_manager(is_draft: bool = False) -> KVCacheManager:
        manager = KVCacheManager.__new__(KVCacheManager)
        manager.mapping = Mapping()
        manager.impl = MagicMock()
        manager.impl.get_kv_cache_stats.return_value = SimpleNamespace(
            free_num_blocks=8)
        manager.is_linear_attention = False
        manager.is_vswa = False
        manager.num_extra_kv_tokens = 0
        manager.kv_cache_type = tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF
        manager.is_draft = is_draft
        manager.kv_connector_manager = None
        manager._kv_reserve_draft_tokens = 0
        manager._preprepared_dummy_request_ids = set()
        return manager

    @staticmethod
    def _context_batch(request: LlmRequest) -> ScheduledRequests:
        batch = ScheduledRequests()
        batch.context_requests_last_chunk = [request]
        return batch

    def test_context_dummy_is_registered_once_and_id_can_be_reused(self):
        manager = self._make_manager()

        requests = manager.add_dummy_requests([0], token_nums=[64])
        self.assertIsNotNone(requests)
        request = requests[0]
        self.assertEqual(manager._preprepared_dummy_request_ids, {0})
        self.assertEqual(manager.impl.add_sequence_batch.call_count, 1)

        manager.prepare_resources(self._context_batch(request))

        self.assertEqual(manager.impl.add_sequence_batch.call_count, 1)

        manager.free_resources(request)
        self.assertEqual(manager._preprepared_dummy_request_ids, set())

        manager.add_dummy_requests([0], token_nums=[64])
        self.assertEqual(manager.impl.add_sequence_batch.call_count, 2)

    def test_preprepared_dummy_ownership_is_manager_local(self):
        target_manager = self._make_manager()
        draft_manager = self._make_manager(is_draft=True)
        other_manager = self._make_manager()

        requests = target_manager.add_dummy_requests(
            [0],
            token_nums=[64],
            draft_kv_cache_manager=draft_manager,
        )
        self.assertIsNotNone(requests)
        request = requests[0]
        self.assertEqual(target_manager._preprepared_dummy_request_ids, {0})
        self.assertEqual(draft_manager._preprepared_dummy_request_ids, {0})
        self.assertEqual(other_manager._preprepared_dummy_request_ids, set())

        target_manager.prepare_resources(self._context_batch(request))
        draft_manager.prepare_resources(self._context_batch(request))
        other_manager.prepare_resources(self._context_batch(request))

        self.assertEqual(target_manager.impl.add_sequence_batch.call_count, 1)
        self.assertEqual(draft_manager.impl.add_sequence_batch.call_count, 1)
        self.assertEqual(other_manager.impl.add_sequence_batch.call_count, 1)


@pytest.mark.cpu_only
def test_v1_deprecation_warning_is_emitted_once(
        monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm.logger import logger

    impl = MagicMock()
    impl.get_block_pool_pointers.return_value = torch.empty(0)
    impl.get_block_scale_pool_pointers.return_value = torch.empty(0)
    impl.get_layer_to_pool_mapping.return_value = [0]
    impl.num_pools = 1
    impl.max_blocks_per_seq = 1
    constructor = MagicMock(return_value=impl)
    emitted = MagicMock()
    monkeypatch.setattr(logger, "_appeared_keys", set())
    monkeypatch.setattr(logger, "log", emitted)
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.resource_manager.KVCacheManagerCpp",
        constructor)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (1 << 30, 2 << 30))

    for _ in range(2):
        manager = KVCacheManager(
            kv_cache_config=KvCacheConfig(max_tokens=64,
                                          use_kv_cache_manager_v2=False),
            kv_cache_type=tensorrt_llm.bindings.internal.batch_manager.
            CacheType.SELF,
            num_layers=1,
            num_kv_heads=1,
            head_dim=128,
            tokens_per_block=32,
            max_seq_len=64,
            max_batch_size=1,
            mapping=Mapping(),
            execution_stream=SimpleNamespace(cuda_stream=0),
        )
        manager.shutdown()

    warnings = [
        call for call in emitted.call_args_list
        if call.args[0] == logger.WARNING
        and "KV cache manager V1 (KVCacheManager) is deprecated" in call.args[1]
    ]
    assert len(warnings) == 1
    assert constructor.call_count == 2


@pytest.mark.cpu_only
class TestKVCacheManagerConfigForwarding(unittest.TestCase):

    def test_secondary_offload_min_priority_forwarded_to_cpp_manager(self):
        """Regression guard: preserve explicit priority 0 when building C++ kwargs."""
        for config_type in (KvCacheConfig, tllm.KvCacheConfig):
            with self.subTest(config_type=config_type):
                self._check_offload_priority_forwarding(config_type)

    def _check_offload_priority_forwarding(self, config_type):
        kv_cache_config = config_type(max_tokens=64,
                                      secondary_offload_min_priority=0)

        mock_impl = MagicMock()
        mock_impl.get_block_pool_pointers.return_value = torch.empty(0)
        mock_impl.get_block_scale_pool_pointers.return_value = torch.empty(0)
        mock_impl.get_layer_to_pool_mapping.return_value = [0]
        mock_impl.num_pools = 1
        mock_impl.max_blocks_per_seq = 1

        class MockStream:
            cuda_stream = 0

        with patch(
                "tensorrt_llm._torch.pyexecutor.resource_manager.KVCacheManagerCpp",
                return_value=mock_impl) as mock_cpp_manager:
            with patch("torch.cuda.mem_get_info",
                       return_value=(1 << 30, 2 << 30)):
                kv_cache_manager = KVCacheManager(
                    kv_cache_config=kv_cache_config,
                    kv_cache_type=tensorrt_llm.bindings.internal.batch_manager.
                    CacheType.SELF,
                    num_layers=1,
                    num_kv_heads=1,
                    head_dim=128,
                    tokens_per_block=32,
                    max_seq_len=64,
                    max_batch_size=1,
                    mapping=Mapping(),
                    execution_stream=MockStream(),
                )

        try:
            mock_cpp_manager.assert_called_once()
            self.assertEqual(
                mock_cpp_manager.call_args.
                kwargs["secondary_offload_min_priority"], 0)
        finally:
            kv_cache_manager.shutdown()


class TestResolveWindowSize(unittest.TestCase):

    @staticmethod
    def _make_manager(max_attention_window_vec, is_vswa):
        mgr = KVCacheManager.__new__(KVCacheManager)
        mgr.max_attention_window_vec = max_attention_window_vec
        mgr.is_vswa = is_vswa
        return mgr

    def test_uniform_multi_layer_vector_does_not_raise(self):
        mgr = self._make_manager([4096, 4096, 4096], is_vswa=False)
        self.assertEqual(mgr._resolve_window_size(None), 4096)

    def test_genuine_vswa_requires_window_size(self):
        mgr = self._make_manager([4096, 8192], is_vswa=True)
        with self.assertRaises(ValueError):
            mgr._resolve_window_size(None)
        self.assertEqual(mgr._resolve_window_size(8192), 8192)


class TestRequestBudget(unittest.TestCase):
    """Unit tests for the beam-aware KV block budget estimation and the
    request admission budget check."""

    TOKENS_PER_BLOCK = 8

    class _OptedInKVCacheManager(KVCacheManager):
        """A subclass that has checked its cost model against the dense one."""

        def kv_block_budget_applies(self):
            return True

    @classmethod
    def _make_kv_cache_manager(cls, manager_cls=KVCacheManager):
        # Build a bare KVCacheManager without touching the GPU (mirrors
        # TestResolveWindowSize) so we can exercise the pure block math.
        mgr = manager_cls.__new__(manager_cls)
        mgr.tokens_per_block = cls.TOKENS_PER_BLOCK
        mgr.kv_cache_type = tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF
        mgr.is_vswa = False
        mgr.is_linear_attention = False
        mgr.num_extra_kv_tokens = 0
        mgr.max_total_draft_tokens = 0
        mgr._kv_reserve_draft_tokens = 0
        mgr.max_seq_len = 4096
        mgr.max_attention_window_vec = [mgr.max_seq_len]
        mgr.blocks_in_primary_pool = 32
        mgr.blocks_in_secondary_pool = 100
        return mgr

    @staticmethod
    def _make_request(prompt_len,
                      max_new_tokens,
                      beam_width,
                      encoder_output_len=None):
        sampling_params = SamplingParams(n=beam_width,
                                         best_of=beam_width,
                                         use_beam_search=beam_width > 1)
        return LlmRequest(
            request_id=1,
            max_new_tokens=max_new_tokens,
            input_tokens=list(range(prompt_len)),
            sampling_config=tensorrt_llm.bindings.SamplingConfig(
                sampling_params._get_sampling_config()),
            is_streaming=False,
            encoder_output_len=encoder_output_len,
        )

    def test_num_blocks_beam_one_matches_needed_resource(self):
        """For beam_width=1 the beam-aware estimate must equal the historical
        beam-unaware get_needed_resource_to_completion value."""
        mgr = self._make_kv_cache_manager()
        for prompt_len, max_new_tokens in [(20, 5), (16, 1), (1, 100), (8, 8)]:
            req = self._make_request(prompt_len, max_new_tokens, beam_width=1)
            self.assertEqual(
                mgr._num_blocks_to_completion(req.orig_prompt_len,
                                              req.max_new_tokens,
                                              req.py_beam_width),
                mgr.get_needed_resource_to_completion(req))

    def test_num_blocks_shares_prompt_across_beams(self):
        """Only the partial-last-prompt block and generated tokens scale with
        beam width; full prompt blocks are shared."""
        mgr = self._make_kv_cache_manager()
        # prompt_len=20, tpb=8 -> 2 full shared blocks, 4 leftover prompt tokens.
        # max_new_tokens=5 -> per-beam tokens = 4 + 5 = 9 -> ceil(9/8) = 2 blocks.
        req = self._make_request(prompt_len=20, max_new_tokens=5, beam_width=4)
        # shared(2) + per_beam(2) * beam(4) = 10
        self.assertEqual(
            mgr._num_blocks_to_completion(req.orig_prompt_len,
                                          req.max_new_tokens,
                                          req.py_beam_width), 10)

        # Beam width only multiplies the per-beam portion, not the shared prompt.
        req1 = self._make_request(prompt_len=20, max_new_tokens=5, beam_width=1)
        self.assertEqual(
            mgr._num_blocks_to_completion(req1.orig_prompt_len,
                                          req1.max_new_tokens,
                                          req1.py_beam_width), 4)

    def test_num_blocks_block_aligned_prompt(self):
        """A block-aligned prompt contributes no per-beam partial block."""
        mgr = self._make_kv_cache_manager()
        # prompt_len=16 (2 full blocks, 0 leftover), max_new_tokens=1.
        # per-beam tokens = 0 + 1 = 1 -> ceil(1/8) = 1 block per beam.
        req = self._make_request(prompt_len=16, max_new_tokens=1, beam_width=3)
        # shared(2) + per_beam(1) * beam(3) = 5
        self.assertEqual(
            mgr._num_blocks_to_completion(req.orig_prompt_len,
                                          req.max_new_tokens,
                                          req.py_beam_width), 5)

    def test_available_tokens_cross_uses_beam_aware_bound(self):
        """CROSS shares prompt blocks but allocates appended tokens per beam,
        so its capacity must use the same conservative beam-aware bound."""
        mgr = self._make_kv_cache_manager()
        mgr.kv_cache_type = (
            tensorrt_llm.bindings.internal.batch_manager.CacheType.CROSS)
        mgr.get_num_free_blocks = lambda: 12

        # tpb=8, appended=2, beam=4 -> 2 worst-case blocks per beam,
        # 12 - 4 * 2 = 4 shared blocks, capacity=(4 + 1) * 8 - 1.
        self.assertEqual(
            mgr.get_num_available_tokens(token_num_upper_bound=1000,
                                         max_num_draft_tokens=2,
                                         max_beam_width=4), 39)
        # Beam width one keeps the historical single-sequence bound.
        self.assertEqual(
            mgr.get_num_available_tokens(token_num_upper_bound=1000,
                                         max_num_draft_tokens=2,
                                         max_beam_width=1), 94)

    def test_container_returns_v1_primary_pool_budget(self):
        mgr = self._make_kv_cache_manager()
        resource_manager = ResourceManager(
            {ResourceManagerType.KV_CACHE_MANAGER: mgr})

        req = self._make_request(prompt_len=20, max_new_tokens=5, beam_width=4)
        self.assertEqual(
            resource_manager.get_request_kv_block_budgets(req),
            [(ResourceManagerType.KV_CACHE_MANAGER, 10,
              mgr.blocks_in_primary_pool)],
        )

    def test_container_no_kv_cache_manager_is_explicit_noop(self):
        resource_manager = ResourceManager({})
        req = self._make_request(prompt_len=20, max_new_tokens=5, beam_width=4)
        self.assertEqual(resource_manager.get_request_kv_block_budgets(req), [])

    def test_v2_manager_does_not_run_v1_budget_check(self):
        mgr = KVCacheManagerV2.__new__(KVCacheManagerV2)
        resource_manager = ResourceManager(
            {ResourceManagerType.KV_CACHE_MANAGER: mgr})
        req = self._make_request(prompt_len=20, max_new_tokens=5, beam_width=1)

        self.assertEqual(resource_manager.get_request_kv_block_budgets(req), [])

    def test_subclass_manager_opts_out_by_default(self):
        """Sparse/compressed KV and mamba hybrid subclasses hold a different
        amount of KV per token, so they must not inherit the dense estimate."""

        class _SubclassedKVCacheManager(KVCacheManager):
            pass

        mgr = self._make_kv_cache_manager(_SubclassedKVCacheManager)
        resource_manager = ResourceManager(
            {ResourceManagerType.KV_CACHE_MANAGER: mgr})
        req = self._make_request(prompt_len=20, max_new_tokens=5, beam_width=4)

        self.assertEqual(resource_manager.get_request_kv_block_budgets(req), [])

    def test_subclass_manager_can_opt_in(self):
        """A subclass whose cost model matches opts in by declaring the budget
        applies, which routes it through the dense estimate."""

        mgr = self._make_kv_cache_manager(self._OptedInKVCacheManager)
        resource_manager = ResourceManager(
            {ResourceManagerType.KV_CACHE_MANAGER: mgr})
        req = self._make_request(prompt_len=20, max_new_tokens=5, beam_width=4)

        self.assertEqual(
            resource_manager.get_request_kv_block_budgets(req),
            [(ResourceManagerType.KV_CACHE_MANAGER, 10,
              mgr.blocks_in_primary_pool)],
        )

    def test_windowed_v1_manager_does_not_use_single_pool_budget(self):
        mgr = self._make_kv_cache_manager()
        mgr.max_attention_window_vec = [128]
        resource_manager = ResourceManager(
            {ResourceManagerType.KV_CACHE_MANAGER: mgr})
        req = self._make_request(prompt_len=200, max_new_tokens=5, beam_width=4)

        self.assertEqual(resource_manager.get_request_kv_block_budgets(req), [])

    def test_validate_request_budget_rejects_oversized_request(self):
        """_validate_request_budget raises for a request that can never fit and
        passes for one that fits."""
        mgr = self._make_kv_cache_manager()
        mgr.blocks_in_primary_pool = 8
        resource_manager = ResourceManager(
            {ResourceManagerType.KV_CACHE_MANAGER: mgr})
        executor = PyExecutor.__new__(PyExecutor)
        executor.resource_manager = resource_manager

        # shared(25) + per_beam(1) * beam(4) exceeds primary capacity.
        req = self._make_request(prompt_len=200, max_new_tokens=5, beam_width=4)
        with self.assertRaisesRegex(
                ValueError, "KV_CACHE_MANAGER requires 29 KV cache blocks.*"
                "capacity of 8"):
            executor._validate_request_budget(req)

        # shared(2) + per_beam(2) * beam(2) = 6, so it fits.
        req = self._make_request(prompt_len=20, max_new_tokens=5, beam_width=2)
        executor._validate_request_budget(req)

    def test_validate_request_budget_checks_draft_manager(self):
        mgr = self._make_kv_cache_manager()
        mgr.blocks_in_primary_pool = 8
        resource_manager = ResourceManager(
            {ResourceManagerType.DRAFT_KV_CACHE_MANAGER: mgr})
        executor = PyExecutor.__new__(PyExecutor)
        executor.resource_manager = resource_manager

        oversized = self._make_request(prompt_len=200,
                                       max_new_tokens=5,
                                       beam_width=4)
        with self.assertRaisesRegex(
                ValueError,
                "DRAFT_KV_CACHE_MANAGER requires 29 KV cache blocks"):
            executor._validate_request_budget(oversized)

        fitting = self._make_request(prompt_len=20,
                                     max_new_tokens=5,
                                     beam_width=2)
        executor._validate_request_budget(fitting)

    @staticmethod
    def _make_budget_executor(resource_manager,
                              max_num_tokens=64,
                              encoder_max_num_tokens=64):
        executor = PyExecutor.__new__(PyExecutor)
        executor.resource_manager = resource_manager
        executor.model_engine = SimpleNamespace(
            max_num_tokens=max_num_tokens,
            encoder_max_num_tokens=encoder_max_num_tokens)
        return executor

    def test_validate_request_budget_checks_cross_manager(self):
        mgr = self._make_kv_cache_manager()
        mgr.kv_cache_type = tensorrt_llm.bindings.internal.batch_manager.CacheType.CROSS
        mgr.blocks_in_primary_pool = 2
        resource_manager = ResourceManager(
            {ResourceManagerType.CROSS_KV_CACHE_MANAGER: mgr})
        executor = self._make_budget_executor(resource_manager)

        oversized = self._make_request(prompt_len=20,
                                       max_new_tokens=5,
                                       beam_width=1,
                                       encoder_output_len=17)
        with self.assertRaisesRegex(
                ValueError,
                "CROSS_KV_CACHE_MANAGER requires 3 KV cache blocks"):
            executor._validate_request_budget(oversized)

        fitting = self._make_request(prompt_len=20,
                                     max_new_tokens=5,
                                     beam_width=1,
                                     encoder_output_len=16)
        executor._validate_request_budget(fitting)

    def test_validate_request_budget_rejects_encoder_input_above_max_num_tokens(
            self):
        """An encoder input runs whole in one iteration, so one longer than
        max_num_tokens can never be scheduled. A decoder prompt can be chunked,
        so its length is not held to max_num_tokens here."""
        executor = self._make_budget_executor(ResourceManager({}),
                                              max_num_tokens=16,
                                              encoder_max_num_tokens=16)

        oversized = self._make_request(prompt_len=1,
                                       max_new_tokens=5,
                                       beam_width=1,
                                       encoder_output_len=17)
        with self.assertRaisesRegex(
                ValueError,
                r"encoder tokens \(17\) exceeds the limit value \(16\)"):
            executor._validate_request_budget(oversized)

        fitting = self._make_request(prompt_len=1,
                                     max_new_tokens=5,
                                     beam_width=1,
                                     encoder_output_len=16)
        executor._validate_request_budget(fitting)

        decoder_only = self._make_request(prompt_len=200,
                                          max_new_tokens=5,
                                          beam_width=1)
        executor._validate_request_budget(decoder_only)

    def test_validate_request_budget_uses_smaller_encoder_token_limit(self):
        executor = self._make_budget_executor(ResourceManager({}),
                                              max_num_tokens=64,
                                              encoder_max_num_tokens=16)

        oversized = self._make_request(prompt_len=1,
                                       max_new_tokens=5,
                                       beam_width=1,
                                       encoder_output_len=17)
        with self.assertRaisesRegex(
                ValueError,
                r"encoder tokens \(17\) exceeds the limit value \(16\)"):
            executor._validate_request_budget(oversized)

    def test_validate_request_budget_rejects_encoder_output_above_cross_seq_len(
            self):
        """The encoder output must fit one sequence of the cross KV cache."""
        mgr = self._make_kv_cache_manager()
        mgr.kv_cache_type = tensorrt_llm.bindings.internal.batch_manager.CacheType.CROSS
        mgr.max_seq_len = 16
        resource_manager = ResourceManager(
            {ResourceManagerType.CROSS_KV_CACHE_MANAGER: mgr})
        executor = self._make_budget_executor(resource_manager,
                                              max_num_tokens=64,
                                              encoder_max_num_tokens=64)

        oversized = self._make_request(prompt_len=1,
                                       max_new_tokens=5,
                                       beam_width=1,
                                       encoder_output_len=17)
        with self.assertRaisesRegex(
                ValueError,
                r"encoder tokens \(17\) exceeds the limit value \(16\).*"
                r"cross KV cache max_seq_len=16"):
            executor._validate_request_budget(oversized)

        fitting = self._make_request(prompt_len=1,
                                     max_new_tokens=5,
                                     beam_width=1,
                                     encoder_output_len=16)
        executor._validate_request_budget(fitting)

    def test_unchecked_pools_reported_exactly_when_budget_is_skipped(self):
        """get_unchecked_kv_block_budget_pools must agree with which managers
        actually produce a budget -- the startup warning names pools from it,
        so a disagreement would either warn about a checked pool or stay
        silent about an unchecked one."""

        class _SubclassedKVCacheManager(KVCacheManager):
            pass

        windowed = self._make_kv_cache_manager()
        windowed.max_attention_window_vec = [128]
        cases = [
            ("dense base manager", self._make_kv_cache_manager(), True),
            ("subclass opting in",
             self._make_kv_cache_manager(self._OptedInKVCacheManager), True),
            ("subclass opting out",
             self._make_kv_cache_manager(_SubclassedKVCacheManager), False),
            ("sliding window", windowed, False),
            ("V2 manager", KVCacheManagerV2.__new__(KVCacheManagerV2), False),
        ]
        for name, mgr, is_checked in cases:
            with self.subTest(manager=name):
                self._assert_unchecked_matches_budget(mgr, is_checked)

    def _assert_unchecked_matches_budget(self, mgr, is_checked):
        resource_manager = ResourceManager(
            {ResourceManagerType.KV_CACHE_MANAGER: mgr})
        req = self._make_request(prompt_len=20, max_new_tokens=5, beam_width=4)

        unchecked = resource_manager.get_unchecked_kv_block_budget_pools()
        has_budget = bool(resource_manager.get_request_kv_block_budgets(req))
        self.assertEqual(has_budget, is_checked)
        self.assertEqual(
            unchecked,
            [] if is_checked else [ResourceManagerType.KV_CACHE_MANAGER])

    def test_startup_warns_when_beam_search_runs_unchecked(self):
        """Beam search against a pool that opts out of the budget check gets a
        warning naming it, since such a request stalls rather than failing."""

        class _SubclassedKVCacheManager(KVCacheManager):
            pass

        executor = PyExecutor.__new__(PyExecutor)
        executor.resource_manager = ResourceManager({
            ResourceManagerType.KV_CACHE_MANAGER:
            self._make_kv_cache_manager(_SubclassedKVCacheManager)
        })

        executor.max_beam_width = 4
        with patch("tensorrt_llm._torch.pyexecutor.py_executor.logger"
                   ) as mock_logger:
            executor._warn_if_kv_block_budget_unchecked()
        mock_logger.warning_once.assert_called_once()
        message = mock_logger.warning_once.call_args.args[0]
        self.assertIn("max_beam_width=4", message)
        self.assertIn("KV_CACHE_MANAGER", message)

        # Greedy and single-beam requests cannot outgrow the pool by beam
        # width, so the warning would be noise.
        executor.max_beam_width = 1
        with patch("tensorrt_llm._torch.pyexecutor.py_executor.logger"
                   ) as mock_logger:
            executor._warn_if_kv_block_budget_unchecked()
        mock_logger.warning_once.assert_not_called()

    def test_startup_silent_when_every_pool_is_checked(self):
        executor = PyExecutor.__new__(PyExecutor)
        executor.resource_manager = ResourceManager({
            ResourceManagerType.KV_CACHE_MANAGER:
            self._make_kv_cache_manager()
        })
        executor.max_beam_width = 4

        with patch("tensorrt_llm._torch.pyexecutor.py_executor.logger"
                   ) as mock_logger:
            executor._warn_if_kv_block_budget_unchecked()
        mock_logger.warning_once.assert_not_called()


def _scan(buffer: torch.Tensor) -> Tuple[bool, bool]:
    has_invalid_values = torch.tensor([False],
                                      dtype=torch.bool,
                                      device=buffer.device)
    skipped = scan_kv_buffer_for_invalid_values(buffer, has_invalid_values)
    return bool(has_invalid_values), skipped


@pytest.mark.parametrize("dtype",
                         [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_scan_kv_buffer_finds_invalid_value_in_any_slice(
        monkeypatch, dtype, value):
    # Three rows per slice, so the buffer spans several slices and a short
    # last one.
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.resource_manager."
        "_INVALID_VALUE_SCAN_ELEMS", 3 * 4 * 8)
    pool = torch.zeros(10, 2, 4, 8, dtype=dtype, device="cuda")
    assert _scan(pool) == (False, False)
    for row in (0, 5, 9):
        pool.zero_()
        pool[row, 1, 3, 7] = value
        # A per-layer view of a shared pool is strided along dim 0.
        assert _scan(pool[:, 1]) == (True, False), f"row {row}"
        assert _scan(pool[:, 0]) == (False, False), f"row {row}"


def test_scan_kv_buffer_keeps_checking_after_unsupported_check(monkeypatch):
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.resource_manager."
        "_INVALID_VALUE_SCAN_ELEMS", 2 * 16)

    def unsupported_isinf(buffer):
        raise NotImplementedError

    # Exercise unsupported checks independently of the installed Torch version.
    monkeypatch.setattr(torch, "isinf", unsupported_isinf)
    buffer = torch.zeros(9, 16, dtype=torch.float8_e4m3fn, device="cuda")
    assert _scan(buffer) == (False, True)
    buffer[8, 15] = float("nan")
    assert _scan(buffer) == (True, True)


def test_scan_kv_buffer_accepts_empty_buffer():
    assert _scan(torch.zeros(0, 8, device="cuda")) == (False, False)


if __name__ == "__main__":
    unittest.main()
