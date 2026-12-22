# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import collections
import os
import unittest
from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from mpi4py import MPI
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.moe.fused_moe.moe_load_balancer import (
    HostMoeTensorSharer, MoeLoadBalancer, MoeLoadBalancerIterContext,
    SingleLayerMoeLoadBalancer, _tensor_to_weight, get_moe_load_balancer,
    maybe_create_moe_load_balancer, moe_load_balancer_add_single_layer,
    moe_load_balancer_mode)
from tensorrt_llm._torch.moe.fused_moe.quantization import \
    W4A16NVFP4CutlassFusedMoEMethod
from tensorrt_llm.llmapi.llm_args import (MoeLoadBalancerConfig,
                                          MoePerLayerDynamicLoadBalancerConfig)
from tensorrt_llm.mapping import Mapping


class TestMoeLoadBalancer(unittest.TestCase):
    """
    Test cases for the MoeLoadBalancer class.
    """

    def setUp(self):
        os.environ["TLLM_HOST_ACCESSIBLE_ALLOW_MANAGED_FALLBACK"] = "1"

    @patch('tensorrt_llm.bindings.internal.runtime.MoeLoadBalancer')
    def test_moe_load_balancer_init(self, mock_load_balancer_impl):
        """Test initialization of MoeLoadBalancer."""

        torch.cuda.set_device(0)

        # Setup
        ep_rank = 0
        ep_size = 4
        layer_updates_per_iter = 2

        # Exercise
        balancer = MoeLoadBalancer(ep_rank, ep_size, layer_updates_per_iter)

        # Verify
        mock_load_balancer_impl.assert_called_once_with(ep_rank, ep_size,
                                                        layer_updates_per_iter)
        self.assertEqual(balancer.ep_rank, ep_rank)
        self.assertEqual(balancer.ep_size, ep_size)
        self.assertEqual(balancer.layer_updates_per_iter,
                         layer_updates_per_iter)
        self.assertEqual(balancer.load_balancer_impl,
                         mock_load_balancer_impl.return_value)
        self.assertIsNone(balancer._previous_balancer)

    @patch('tensorrt_llm.bindings.internal.runtime.MoeLoadBalancer')
    def test_moe_load_balancer_add_layer(self, mock_load_balancer_impl):
        """Test adding a layer to MoeLoadBalancer."""

        torch.cuda.set_device(0)

        # Setup
        ep_rank = 0
        ep_size = 4
        layer_updates_per_iter = 2
        expert_count = 8
        top_k = 2
        slot_count_per_rank = 4

        mock_single_layer = MagicMock()
        mock_load_balancer_impl.return_value.add_layer.return_value = mock_single_layer

        # Exercise
        balancer = MoeLoadBalancer(ep_rank, ep_size, layer_updates_per_iter)
        result = balancer.add_layer(expert_count, top_k, slot_count_per_rank)

        # Verify
        mock_load_balancer_impl.return_value.add_layer.assert_called_once_with(
            expert_count, top_k, slot_count_per_rank)
        self.assertIsInstance(result, SingleLayerMoeLoadBalancer)
        self.assertEqual(result.single_layer_load_balancer_impl,
                         mock_single_layer)

    @patch('tensorrt_llm.bindings.internal.runtime.MoeLoadBalancer')
    def test_nested_context_managers(self, mock_load_balancer_impl):
        """Test nested MoeLoadBalancer context managers."""

        torch.cuda.set_device(0)

        # Setup
        outer_balancer = MoeLoadBalancer(0, 4, 2)
        inner_balancer = MoeLoadBalancer(1, 4, 2)

        # Exercise & Verify
        self.assertIsNone(get_moe_load_balancer())
        with outer_balancer as active_balancer:
            self.assertIs(active_balancer, outer_balancer)
            self.assertEqual(get_moe_load_balancer(), outer_balancer)

            with inner_balancer:
                self.assertEqual(get_moe_load_balancer(), inner_balancer)

            # After exiting inner context
            self.assertEqual(get_moe_load_balancer(), outer_balancer)

        # After exiting outer context
        self.assertIsNone(get_moe_load_balancer())

    @patch('tensorrt_llm.bindings.internal.runtime.MoeLoadBalancer')
    def test_moe_load_balancer_add_single_layer_with_context(
            self, mock_load_balancer_impl):
        """Test moe_load_balancer_add_single_layer with active context."""

        torch.cuda.set_device(0)

        # Setup
        ep_rank = 0
        ep_size = 4
        layer_updates_per_iter = 2
        expert_count = 8
        top_k = 2
        slot_count_per_rank = 4

        mock_single_layer = MagicMock()
        mock_load_balancer_impl.return_value.add_layer.return_value = mock_single_layer

        # Exercise
        with MoeLoadBalancer(ep_rank, ep_size, layer_updates_per_iter):
            result = moe_load_balancer_add_single_layer(expert_count, top_k,
                                                        slot_count_per_rank)

        # Verify
        mock_load_balancer_impl.return_value.add_layer.assert_called_once_with(
            expert_count, top_k, slot_count_per_rank)
        self.assertIsInstance(result, SingleLayerMoeLoadBalancer)
        self.assertEqual(result.single_layer_load_balancer_impl,
                         mock_single_layer)

    def test_moe_load_balancer_add_single_layer_without_context(self):
        """Test moe_load_balancer_add_single_layer without active context."""

        torch.cuda.set_device(0)

        # Exercise
        result = moe_load_balancer_add_single_layer(8, 2, 4)

        # Verify
        self.assertIsNone(result)

    @patch('tensorrt_llm.bindings.internal.runtime.MoeLoadBalancer')
    def test_kimi_k25_creates_moe_load_balancer(self, mock_load_balancer_impl):
        """Kimi-K2.5 wraps a DeepSeek MoE text model and must setup EPLB."""

        mapping = Mapping(world_size=4, rank=0, tp_size=4, moe_ep_size=4)
        pretrained_config = PretrainedConfig()
        pretrained_config.architectures = ['KimiK25ForConditionalGeneration']
        model_config = ModelConfig(pretrained_config=pretrained_config,
                                   mapping=mapping,
                                   moe_load_balancer=MoeLoadBalancerConfig(
                                       num_slots=416, layer_updates_per_iter=2))

        with maybe_create_moe_load_balancer(model_config, mapping) as balancer:
            self.assertIsInstance(balancer, MoeLoadBalancer)
            self.assertEqual(model_config.moe_load_balancer.num_local_slots,
                             104)
            self.assertEqual(get_moe_load_balancer(), balancer)

        mock_load_balancer_impl.assert_called_once_with(0, 4, 2)

    @patch('tensorrt_llm.bindings.internal.runtime.MoeLoadBalancer')
    def test_exception_in_context(self, mock_load_balancer_impl):
        """Test handling of exceptions inside the context manager."""

        torch.cuda.set_device(0)

        # Setup
        class TestException(Exception):
            pass

        # Exercise & Verify
        try:
            with MoeLoadBalancer(0, 4, 2) as balancer:
                self.assertEqual(get_moe_load_balancer(), balancer)
                raise TestException("Test exception")
        except TestException:
            # Exception should be propagated
            pass
        else:
            self.fail("Expected TestException to be raised")

        # Verify the global state is cleaned up
        self.assertIsNone(get_moe_load_balancer())

    @patch('tensorrt_llm.bindings.internal.runtime.MoeLoadBalancer')
    def test_single_layer_moe_load_balancer_methods(self,
                                                    mock_load_balancer_impl):
        """Test methods of SingleLayerMoeLoadBalancer."""

        torch.cuda.set_device(0)

        # Setup
        mock_single_layer_impl = MagicMock()
        layer = SingleLayerMoeLoadBalancer(mock_single_layer_impl,
                                           MPI.COMM_WORLD,
                                           expert_count=4)

        # Mock out torch.ops.trtllm functions
        with patch('torch.ops.trtllm.moe_load_balance_wait_gpu_stage') as mock_wait, \
             patch('torch.ops.trtllm.moe_load_balance_set_cpu_stage') as mock_set_cpu, \
             patch('torch.ops.trtllm.moe_load_balance_statistic') as mock_statistic, \
             patch('torch.ops.trtllm.moe_load_balance_routing') as mock_route:

            # Exercise - test each method
            # add_weight_slot
            mock_weight = MagicMock()
            layer._add_weight_slot(1, "weight1", mock_weight)
            mock_single_layer_impl.add_single_weight_slot.assert_called_once_with(
                1, "weight1", mock_weight)

            # add_host_weight
            mock_host_weight = MagicMock()
            layer._add_host_weight(2, "weight2", mock_host_weight)
            mock_single_layer_impl.add_single_host_weight.assert_called_once_with(
                2, "weight2", mock_host_weight)

            # set_initial_weight_assignments
            initial_assignments = [0, 1, 2, 3]
            layer.set_initial_weight_assignments(initial_assignments)
            mock_single_layer_impl.set_initial_weight_assignments.assert_called_once_with(
                initial_assignments)

            # wait_for_gpu_stage
            mock_wait.return_value = torch.tensor([1])
            layer.start_wait_gpu_stage()
            layer.done_wait_gpu_stage()
            result = layer.statistic_flag_tensor
            mock_wait.assert_called_once_with(
                mock_single_layer_impl.get_pointer())
            self.assertEqual(result, mock_wait.return_value)

            # statistic
            mock_expert_ids = torch.tensor([[0, 1], [2, 3]])
            mock_enabled = torch.tensor([1])
            layer.statistic_flag_tensor = mock_enabled
            layer.update_statistic_with_global_ids(mock_expert_ids, True, False)
            mock_statistic.assert_called_once_with(
                mock_expert_ids, mock_enabled,
                mock_single_layer_impl.get_pointer(), True, False)

            # route
            mock_selected_experts = torch.tensor([[0, 1], [2, 3]])
            mock_route.return_value = torch.tensor([[0, 1], [2, 3]])
            result = layer.route(mock_selected_experts)
            assert torch.equal(result, mock_route.return_value)

            # set_cpu_stage
            layer.start_set_cpu_stage()
            layer.done_set_cpu_stage()
            mock_set_cpu.assert_called_once_with(
                mock_single_layer_impl.get_pointer())

    @patch('tensorrt_llm.bindings.internal.runtime.MoeLoadBalancer')
    def test_moe_load_balancer_lifecycle_methods(self, mock_load_balancer_impl):
        """Test lifecycle methods of MoeLoadBalancer."""

        torch.cuda.set_device(0)

        # Setup
        balancer = MoeLoadBalancer(0, 4, 2)

        # Exercise - test each method
        # finalize_model
        balancer.finalize_model()
        mock_load_balancer_impl.return_value.finalize_model.assert_called_once()

        # set_warm_up_iter_count
        balancer.set_warm_up_iter_count(10)
        mock_load_balancer_impl.return_value.set_warm_up_iter_count.assert_called_once_with(
            10)

        # reconfigure_mask_only
        balancer.reconfigure_mask_only([2])
        mock_load_balancer_impl.return_value.reconfigure_mask_only.assert_called_once_with(
            [2])

        balancer.set_iter_info(True, True)

        with MoeLoadBalancerIterContext(balancer):
            mock_load_balancer_impl.return_value.start_iter.assert_called_once_with(
                0, True, True)

        mock_load_balancer_impl.return_value.end_iter.assert_called_once_with(0)

        # shutdown
        balancer.shutdown()
        mock_load_balancer_impl.return_value.shutdown.assert_called_once()

    @patch('tensorrt_llm.bindings.internal.runtime.MoeLoadBalancer')
    def test_reconfigure_mask_only_rejects_active_iteration(
            self, mock_load_balancer_impl):
        """Test mask-only reconfigure is rejected during an active iteration."""

        torch.cuda.set_device(0)

        balancer = MoeLoadBalancer(0, 4, 2)
        balancer.in_iter = True

        with self.assertRaisesRegex(RuntimeError, "iteration is active"):
            balancer.reconfigure_mask_only([2])

        mock_load_balancer_impl.return_value.reconfigure_mask_only.assert_not_called(
        )

    def test_real_statistic_kernel(self):
        """Test the real statistic kernel functionality."""

        torch.cuda.set_device(0)

        # Setup parameters
        ep_rank = 0
        ep_size = 2  # Small number of ranks for testing
        expert_count = 4
        top_k = 2
        slots_per_rank = 2  # Each rank has 2 slots, total 4 slots for 4 experts

        # Create a real MoeLoadBalancer
        balancer = MoeLoadBalancer(ep_rank, ep_size, 1)

        balancer.set_use_gpu_memcpy(True)

        # Add a layer with initial weight assignments
        # Each slot is assigned to exactly one expert initially
        layer = balancer.add_layer(expert_count, top_k, slots_per_rank)
        initial_assignments = [0, 1, 2, 3]  # Expert i is assigned to slot i
        layer.set_initial_weight_assignments(initial_assignments)

        # Finalize the model
        balancer.finalize_model()

        # enable statistic, disable weight update
        balancer.set_iter_info(True, False)

        # Create sample token data - each token selects 2 experts
        # 4 tokens, each selecting 2 experts
        gathered_raw_expert_ids = torch.tensor(
            [
                [0, 1],  # Token 0 selects experts 0 and 1
                [1, 2],  # Token 1 selects experts 1 and 2
                [2, 3],  # Token 2 selects experts 2 and 3
                [0, 3]  # Token 3 selects experts 0 and 3
            ],
            dtype=torch.int32,
            device="cuda")

        try:
            with MoeLoadBalancerIterContext(balancer):
                # Wait for GPU stage and get enabled flag
                layer.start_wait_gpu_stage()
                layer.done_wait_gpu_stage()

                # Run statistic - just test it runs without error
                layer.update_statistic_with_global_ids(gathered_raw_expert_ids,
                                                       True, True)

                # Set CPU stage to signal completion
                layer.start_set_cpu_stage()
                layer.done_set_cpu_stage()

            # Test passed if we got here without exceptions
            self.assertTrue(True, "Statistic kernel ran successfully")

            # A rank without tokens counts nothing.
            with MoeLoadBalancerIterContext(balancer):
                layer.start_wait_gpu_stage()
                layer.done_wait_gpu_stage()
                layer.update_local_statistic(gathered_raw_expert_ids[:0], True,
                                             True)
                local_statistic = layer.get_local_statistic_tensor()
                layer.start_set_cpu_stage()
                layer.done_set_cpu_stage()
            torch.cuda.synchronize()
            self.assertEqual(local_statistic.tolist(), [0] * expert_count)

        except Exception as e:
            self.fail(f"Statistic kernel test failed with exception: {e}")
        finally:
            # Clean up
            balancer.shutdown()

    def test_real_hierarchical_statistic_update_2d_rank_sum(self):
        """Verify moe_hierarchical_statistic_update sums all rank rows and formats shape errors."""
        torch.cuda.set_device(0)

        ep_rank = 0
        ep_size = 2
        expert_count = 4
        top_k = 2
        slots_per_rank = 3  # 6 total slots = 4 experts + 2 redundant slots

        balancer = MoeLoadBalancer(ep_rank, ep_size, 1)
        balancer.set_use_gpu_memcpy(True)
        layer = balancer.add_layer(expert_count, top_k, slots_per_rank)
        layer.set_initial_weight_assignments([0, 1, 2, 3, 0, 1])
        balancer.finalize_model()

        dummy_ids = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
        # Row 0 favors expert 0 (100), row 1 favors expert 3 (300).
        # Summing both rows gives expert 3 both redundant slots (3 replicas vs 1 for expert 0).
        gathered_stats = torch.tensor([[100, 0, 0, 0], [0, 0, 0, 300]],
                                      dtype=torch.int32,
                                      device="cuda")
        bad_stats = torch.zeros((ep_size, expert_count + 1),
                                dtype=torch.int32,
                                device="cuda")

        try:
            balancer.set_iter_info(True, True)
            with MoeLoadBalancerIterContext(balancer):
                layer.start_wait_gpu_stage()
                layer.done_wait_gpu_stage()
                with self.assertRaisesRegex(
                        RuntimeError,
                        r"\[4\] or \[num_ranks, 4\], got \[2, 5\]"):
                    torch.ops.trtllm.moe_hierarchical_statistic_update(
                        bad_stats, layer.statistic_flag_tensor,
                        layer.single_layer_load_balancer_ptr)
                layer.update_local_statistic(dummy_ids, True, True)
                layer.get_local_statistic_tensor()
                layer.update_statistic_with_gathered_statistic(gathered_stats)
                layer.start_set_cpu_stage()
                layer.done_set_cpu_stage()

            # Next iteration's GPU-stage wait guarantees iter 0's placement update finished.
            balancer.set_iter_info(True, False)
            with MoeLoadBalancerIterContext(balancer):
                layer.start_wait_gpu_stage()
                layer.done_wait_gpu_stage()
                layer.start_set_cpu_stage()
                layer.done_set_cpu_stage()
            torch.cuda.synchronize()

            assignments = layer.single_layer_load_balancer_impl.get_old_rank_expert_ids(
            )
            counts = collections.Counter(expert_id for rank_slots in assignments
                                         for expert_id in rank_slots)
            self.assertEqual(counts[3], 3)
            self.assertEqual(counts[0], 1)
            self.assertEqual(counts[1], 1)
            self.assertEqual(counts[2], 1)
        finally:
            balancer.shutdown()

    def test_real_routing_kernel(self):
        """Test the real routing kernel functionality and verify results."""

        torch.cuda.set_device(0)

        # Setup parameters
        ep_rank = 0
        ep_size = 2
        expert_count = 4
        top_k = 2
        slots_per_rank = 2  # Total 4 slots (2 slots per rank)

        # Create a real MoeLoadBalancer
        balancer = MoeLoadBalancer(ep_rank, ep_size, 1)

        balancer.set_use_gpu_memcpy(True)

        # Add a layer with known initial weight assignments
        layer = balancer.add_layer(expert_count, top_k, slots_per_rank)

        # Set initial assignments: expert i is on slot i
        initial_assignments = [0, 1, 2, 3]
        layer.set_initial_weight_assignments(initial_assignments)

        # Finalize the model
        balancer.finalize_model()

        # enable statistic, disable weight update
        balancer.set_iter_info(True, False)

        # Create sample token data - tokens selecting different experts
        token_selected_experts = torch.tensor(
            [
                [0, 1],  # Token 0 selects experts 0 and 1
                [1, 2],  # Token 1 selects experts 1 and 2
                [2, 3],  # Token 2 selects experts 2 and 3
                [0, 3]  # Token 3 selects experts 0 and 3
            ],
            dtype=torch.int32,
            device="cuda")

        try:
            with MoeLoadBalancerIterContext(balancer):
                # Wait for GPU stage
                layer.start_wait_gpu_stage()
                layer.done_wait_gpu_stage()

                # Run routing
                routed_slots = layer.route(token_selected_experts)

                # Set CPU stage
                layer.start_set_cpu_stage()
                layer.done_set_cpu_stage()

            # Verify results - with our initial assignment, expert i should map to slot i
            expected_slots = torch.tensor(
                [
                    [0, 1],  # Experts 0,1 -> Slots 0,1
                    [1, 2],  # Experts 1,2 -> Slots 1,2
                    [2, 3],  # Experts 2,3 -> Slots 2,3
                    [0, 3]  # Experts 0,3 -> Slots 0,3
                ],
                dtype=torch.int32,
                device="cuda")

            self.assertTrue(
                torch.all(torch.eq(routed_slots, expected_slots)),
                f"Routing results don't match expected slots.\nExpected: {expected_slots}\nGot: {routed_slots}"
            )

            # A rank without tokens routes an empty batch.
            with MoeLoadBalancerIterContext(balancer):
                layer.start_wait_gpu_stage()
                layer.done_wait_gpu_stage()
                empty_slots = layer.route(token_selected_experts[:0])
                layer.start_set_cpu_stage()
                layer.done_set_cpu_stage()
            torch.cuda.synchronize()
            self.assertEqual(tuple(empty_slots.shape), (0, top_k))

        except Exception as e:
            self.fail(f"Routing kernel test failed with exception: {e}")
        finally:
            # Clean up
            balancer.shutdown()


@pytest.fixture
def mock_runtime() -> Iterator[MagicMock]:
    shared_comm = MagicMock()
    shared_comm.Get_rank.return_value = 1
    shared_comm.Get_size.return_value = 4
    with (
            patch("tensorrt_llm.bindings.internal.runtime.MoeLoadBalancer") as
            runtime,
            patch.object(
                MoeLoadBalancer,
                "_setup_mpi_comm",
                lambda self: setattr(self, "shared_mpi_comm", shared_comm),
            ),
    ):
        yield runtime


_EP4 = dict(world_size=4, rank=1, tp_size=4, moe_ep_size=4)

# (architecture, mapping kwargs, load-balancer config, mode the engine runs)
_MODE_CASES = [
    pytest.param("DeepseekV3ForCausalLM",
                 _EP4,
                 MoeLoadBalancerConfig(num_slots=288),
                 "static",
                 id="static"),
    pytest.param("DeepseekV3ForCausalLM",
                 _EP4,
                 MoeLoadBalancerConfig(num_slots=288, layer_updates_per_iter=2),
                 "online",
                 id="online"),
    pytest.param("DeepseekV3ForCausalLM",
                 _EP4,
                 MoePerLayerDynamicLoadBalancerConfig(num_slots=288),
                 "per_layer_dynamic",
                 id="per-layer-dynamic"),
    pytest.param("DeepseekV3ForCausalLM",
                 _EP4,
                 None,
                 None,
                 id="no-load-balancer-config"),
    pytest.param("DeepseekV3ForCausalLM",
                 dict(world_size=4,
                      rank=1,
                      tp_size=4,
                      moe_tp_size=4,
                      moe_ep_size=1),
                 MoeLoadBalancerConfig(num_slots=256),
                 None,
                 id="one-ep-rank"),
    pytest.param("LlamaForCausalLM",
                 _EP4,
                 MoeLoadBalancerConfig(num_slots=288),
                 None,
                 id="architecture-not-balanced"),
]


def _balancer_model_config(arch, mapping, load_balancer):
    pretrained_config = PretrainedConfig()
    pretrained_config.architectures = [arch]
    return ModelConfig(pretrained_config=pretrained_config,
                       mapping=mapping,
                       moe_load_balancer=load_balancer)


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch, mapping_kwargs, load_balancer, expected",
                         _MODE_CASES)
def test_moe_load_balancer_mode(arch, mapping_kwargs, load_balancer,
                                expected) -> None:
    mapping = Mapping(**mapping_kwargs)
    model_config = _balancer_model_config(arch, mapping, load_balancer)

    assert moe_load_balancer_mode(model_config, mapping) == expected
    assert moe_load_balancer_mode(model_config, None) is None


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch, mapping_kwargs, load_balancer, expected",
                         _MODE_CASES)
def test_maybe_create_moe_load_balancer_follows_the_mode(
        arch, mapping_kwargs, load_balancer, expected,
        mock_runtime: MagicMock) -> None:
    """Exercise the loader through model construction, before it allocates CUDA weights."""
    from tensorrt_llm._torch.modeling_v2.eplb.eplb import EplbLayers, EplbSlots
    from tensorrt_llm._torch.moe.core import eplb, moe_load_balancer
    from tensorrt_llm._torch.moe.fused_moe import per_layer_dynamic_eplb
    from tensorrt_llm._torch.pyexecutor import model_loader

    mapping = Mapping(**mapping_kwargs)
    model_config = _balancer_model_config(arch, mapping, load_balancer)
    loader = model_loader.ModelLoader(
        llm_args=SimpleNamespace(load_format=model_loader.LoadFormat.DUMMY),
        mapping=mapping,
        spec_config=None,
        sparse_attention_config=None,
        max_num_tokens=1,
        max_seq_len=1,
    )
    dynamic = per_layer_dynamic_eplb.PerLayerDynamicMoeLoadBalancer

    class ConstructionComplete(Exception):
        pass

    def build(config: ModelConfig) -> None:
        balancer = get_moe_load_balancer()
        assert eplb.get_moe_load_balancer() is balancer
        assert moe_load_balancer.get_moe_load_balancer() is balancer
        if expected is None:
            assert balancer is None
            raise ConstructionComplete
        assert balancer is not None
        assert config.moe_load_balancer is not None
        try:
            if expected == "per_layer_dynamic":
                assert isinstance(balancer, dynamic)
                handles = [
                    moe_load_balancer_add_single_layer(
                        256, 8, config.moe_load_balancer.num_local_slots)
                    for _ in range(2)
                ]
            else:
                assert isinstance(balancer, MoeLoadBalancer)
                layers = EplbLayers()
                for index in (3, 4):
                    slots = EplbSlots.from_config(config.moe_load_balancer,
                                                  index, 256,
                                                  mapping.moe_ep_size,
                                                  mapping.moe_ep_rank)
                    layers.register(slots, top_k=8)
                handles = [layer.balancer_layer for layer in layers]
                assert handles[0].aux_stream is handles[1].aux_stream
                assert (handles[0].aux_stream
                        is not None) == (expected == "online")
            assert balancer.is_static_routing() == (expected == "static")
            assert handles[0] is not handles[1]
            assert balancer.single_layer_load_balancers == handles
        finally:
            balancer.shutdown()
        raise ConstructionComplete

    with (
            patch.object(loader,
                         "_load_and_validate_config",
                         return_value=model_config),
            patch.object(model_loader.memory_init,
                         "create_model_with_meta_tensors",
                         side_effect=build),
            patch.object(per_layer_dynamic_eplb,
                         "PerLayerDynamicMoeLoadBalancer",
                         wraps=dynamic) as create_dynamic,
            patch.object(torch.cuda, "Stream") as stream,
            patch.object(torch.cuda, "Event"),
            pytest.raises(ConstructionComplete),
    ):
        loader.load("", MagicMock())

    assert create_dynamic.call_count == int(expected == "per_layer_dynamic")
    assert stream.call_count == int(expected == "online")
    if expected in ("static", "online"):
        mock_runtime.assert_called_once_with(
            mapping.moe_ep_rank, mapping.moe_ep_size,
            load_balancer.layer_updates_per_iter)
        assert mock_runtime.return_value.add_layer.call_count == 2
    else:
        mock_runtime.assert_not_called()
    assert get_moe_load_balancer() is None


@pytest.mark.cpu_only
def test_eplb_imports_share_the_active_manager_and_types(
        mock_runtime: MagicMock) -> None:
    from tensorrt_llm._torch.moe.core import eplb, moe_load_balancer
    from tensorrt_llm._torch.moe.core.eplb import context, standard
    from tensorrt_llm._torch.moe.fused_moe import moe_load_balancer as legacy

    for module in (moe_load_balancer, legacy):
        assert module._current_moe_load_balancer is context._current_moe_load_balancer
        assert module.BaseMoeLoadBalancer is eplb.BaseMoeLoadBalancer
        assert module.MoeLayerLoadBalancer is eplb.MoeLayerLoadBalancer
        assert module.MoeLoadBalancerIterContext is eplb.MoeLoadBalancerIterContext
        assert module.get_moe_load_balancer is eplb.get_moe_load_balancer
        assert module.MoeLoadBalancer is standard.MoeLoadBalancer
        assert module.SingleLayerMoeLoadBalancer is standard.SingleLayerMoeLoadBalancer
        assert module.HostMoeTensorSharer is standard.HostMoeTensorSharer
    assert legacy.moe_model_arch_list is moe_load_balancer.moe_model_arch_list
    with standard.MoeLoadBalancer(0, 4, 0) as outer:
        try:
            with outer.unbalanced_layer():
                assert legacy.get_moe_load_balancer() is None
            assert legacy.get_moe_load_balancer() is outer
        finally:
            outer.shutdown()


@pytest.mark.cpu_only
def test_negative_update_budget_is_rejected_before_allocation(
        mock_runtime: MagicMock) -> None:
    with pytest.raises(ValueError, match="layer_updates_per_iter"):
        MoeLoadBalancerConfig(num_slots=288, layer_updates_per_iter=-1)
    with pytest.raises(ValueError, match="layer_updates_per_iter"):
        MoeLoadBalancer(0, 4, -1)
    mapping = Mapping(**_EP4)
    invalid = SimpleNamespace(mode="standard", layer_updates_per_iter=-1)
    config = SimpleNamespace(mapping=mapping,
                             moe_load_balancer=invalid,
                             pretrained_config=SimpleNamespace(
                                 architectures=["DeepseekV3ForCausalLM"]))
    with pytest.raises(ValueError, match="layer_updates_per_iter"):
        maybe_create_moe_load_balancer(config, mapping)
    mock_runtime.assert_not_called()


@pytest.mark.cpu_only
def test_native_balancer_rejects_negative_budget_before_cuda() -> None:
    import tensorrt_llm.bindings.internal.runtime as runtime

    with pytest.raises(RuntimeError, match="layer_updates_per_iter"):
        runtime.MoeLoadBalancer(0, 4, -1)


@pytest.mark.cpu_only
def test_dynamic_eplb_refuses_unsupported_architecture(
        mock_runtime: MagicMock) -> None:
    mapping = Mapping(**_EP4)
    config = _balancer_model_config(
        "LlamaForCausalLM", mapping,
        MoePerLayerDynamicLoadBalancerConfig(num_slots=288))
    with pytest.raises(ValueError, match="does not support model architecture"):
        maybe_create_moe_load_balancer(config, mapping)
    mock_runtime.assert_not_called()


@pytest.mark.cpu_only
def test_shutdown_stops_cpp_before_closing_host_weights(
        mock_runtime: MagicMock) -> None:
    """The C++ load balancer shuts down before the host weights its updates read are closed."""
    balancer = MoeLoadBalancer(ep_rank=0, ep_size=4, layer_updates_per_iter=2)
    # Every rank reports that it is safe to shut down.
    balancer.shared_mpi_comm.allgather.return_value = [True]
    layer = MagicMock(spec=SingleLayerMoeLoadBalancer)
    balancer.single_layer_load_balancers.append(layer)
    order = []
    mock_runtime.return_value.shutdown.side_effect = lambda: order.append(
        "C++ shutdown")
    layer.py_pre_shutdown_cleanup.side_effect = lambda: order.append(
        "host weights closed")

    assert balancer.shutdown()
    assert order == ["C++ shutdown", "host weights closed"]


class TestTensorToWeight(unittest.TestCase):
    """_tensor_to_weight describes a tensor as a (height, width, pitch) copy."""

    def test_2d_contiguous(self):
        t = torch.zeros(6, 10, dtype=torch.bfloat16)
        mw = _tensor_to_weight(t)
        self.assertEqual((mw.height, mw.width, mw.pitch), (6, 20, 20))
        self.assertEqual(mw.weight_ptr, t.data_ptr())

    def test_2d_row_strided_keeps_pitch(self):
        t = torch.zeros(6, 16, dtype=torch.bfloat16)[:, :10]
        mw = _tensor_to_weight(t)
        self.assertEqual((mw.height, mw.width, mw.pitch), (6, 20, 32))

    def test_3d_contiguous_collapses_leading_dims(self):
        # TRTLLM-Gen BlockMajorK expert weight: [K / block_k, Mn, block_k].
        t = torch.zeros(4, 8, 64, dtype=torch.bfloat16)
        mw = _tensor_to_weight(t)
        self.assertEqual((mw.height, mw.width, mw.pitch), (32, 128, 128))
        self.assertEqual(mw.weight_ptr, t.data_ptr())

    def test_3d_non_contiguous_rejected(self):
        t = torch.zeros(8, 4, 64, dtype=torch.bfloat16).permute(1, 0, 2)
        self.assertFalse(t.is_contiguous())
        with self.assertRaises(AssertionError):
            _tensor_to_weight(t)


@pytest.mark.parametrize("capturing", [False, True], ids=["eager", "graph"])
def test_statistic_allreduce_event_orders_changed_data_on_replay(
        monkeypatch: pytest.MonkeyPatch, capturing: bool) -> None:
    """wait_for_statistic_allreduce orders the consumer after this replay's auxiliary-stream
    result, eager and in a CUDA graph."""
    from tensorrt_llm._torch.moe.fused_moe.moe_load_balancer import EventType

    if not torch.cuda.is_available():
        pytest.skip("requires real CUDA streams and events")
    main, aux = torch.cuda.Stream(), torch.cuda.Stream()
    source = torch.zeros(4, dtype=torch.int32, device="cuda")
    observed = torch.empty_like(source)
    layer = SingleLayerMoeLoadBalancer.__new__(SingleLayerMoeLoadBalancer)
    layer.func_called_count = collections.defaultdict(int)
    layer.func_called_count["done_wait_gpu_stage"] = 1
    layer.updates_enabled = True
    layer.aux_stream = aux
    layer.local_statistic_tensor = torch.empty_like(source)
    layer.statistic_flag_tensor = torch.empty_like(source)
    layer.single_layer_load_balancer_ptr = 0
    layer.event_dict = {EventType.Main: torch.cuda.Event()}
    layer.statistic_allreduce_event = torch.cuda.Event()
    monkeypatch.setattr(
        "tensorrt_llm._torch.moe.core.eplb.standard.layer.do_multi_stream",
        lambda: True)
    # Replace only statistic/distributed endpoints; stream/event ordering is real.
    monkeypatch.setattr(torch.ops.trtllm,
                        "moe_hierarchical_statistic_local_device",
                        lambda ids, local, *args: local.copy_(ids))
    monkeypatch.setattr(torch.ops.trtllm, "moe_hierarchical_statistic_update",
                        lambda reduced, result, ptr: result.copy_(reduced))

    def allreduce(local: torch.Tensor) -> torch.Tensor:
        # Make an unordered consumer run before the auxiliary result is written.
        torch.cuda._sleep(1_000_000)
        return local * 2

    def forward() -> None:
        layer.update_statistic_with_local_ids(source, True, True, allreduce)
        layer.wait_for_statistic_allreduce()
        observed.copy_(layer.statistic_flag_tensor)
        # Close the capture fork after the consumer, even if its wait regresses.
        main.wait_stream(aux)

    main.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(main):
        forward()
    main.synchronize()
    graph = torch.cuda.CUDAGraph()
    if capturing:
        with torch.cuda.graph(graph, stream=main):
            forward()
    for value in (3, 17):
        with torch.cuda.stream(main):
            source.fill_(value)
            layer.statistic_flag_tensor.fill_(-1)
            if capturing:
                graph.replay()
            else:
                forward()
        main.synchronize()
        assert torch.equal(observed, torch.full_like(observed, 2 * value))


@pytest.mark.cpu_only
class TestHostMoeTensorSharer(unittest.TestCase):
    r"""Test host tensor sharing for 2D and 3D expert weights.

    CPU CI runs these tests with one MPI rank. To check that each rank can
    read the other rank's tensors, run this class on one host from the repo root:

        mpirun -np 2 python -m pytest -q \
            tests/unittest/_torch/moe/features/test_moe_load_balancer.py::TestHostMoeTensorSharer
    """

    def setUp(self):
        comm = MPI.COMM_WORLD
        # Expert ownership is local to ranks sharing memory on the same node.
        self.shared_comm = comm.Split_type(split_type=MPI.COMM_TYPE_SHARED)
        self.addCleanup(self.shared_comm.Free)
        self.local_rank = self.shared_comm.Get_rank()
        self.local_size = self.shared_comm.Get_size()

        # Use the largest node so every rank makes the same skip decision.
        max_ranks = 8
        if comm.allreduce(self.local_size, op=MPI.MAX) > max_ranks:
            self.skipTest(
                f"This test supports up to {max_ranks} MPI processes per node")

    def verify_tensor_data(self, tensor_data, expert_id, tensor_shape):
        """Verify tensor data matches the expected pattern for the given expert ID.

        Args:
            tensor_data: The tensor data to verify
            expert_id: The expert ID for which the data was generated
            tensor_shape: Expected shape of the tensor

        Returns:
            (bool, str): Tuple containing (success, error_message)
        """
        try:
            # Verify tensor shape
            if tensor_data.shape != tensor_shape:
                return False, f"Expert {expert_id}'s tensor has incorrect shape: {tensor_data.shape}, expected: {tensor_shape}"

            # Create expected data based on the pattern
            expected_data = np.ones(tensor_shape, dtype=np.float32)
            for i in range(tensor_shape[0]):
                for j in range(tensor_shape[1]):
                    expected_data[i, j] = expert_id * 1000 + i * 100 + j

            # Convert tensor data to numpy for comparison if needed
            numpy_tensor = tensor_data
            if isinstance(tensor_data, torch.Tensor):
                numpy_tensor = tensor_data.cpu().numpy()

            # Check if the data matches the expected pattern
            np.testing.assert_allclose(
                numpy_tensor,
                expected_data,
                rtol=1e-5,
                atol=1e-5,
                err_msg=
                f"Expert {expert_id}'s tensor data does not match expected values"
            )
            return True, ""
        except Exception as e:
            return False, str(e)

    def generate_tensor_data(self, expert_id, tensor_shape):
        """Generate tensor data for the given expert ID and shape.

        This function generates deterministic data based on expert ID and position indices.
        It follows the same pattern used when creating tensors for sharing.

        Args:
            expert_id: The expert ID for which to generate data
            tensor_shape: Shape of the tensor to generate

        Returns:
            torch.Tensor: Generated tensor
        """
        tensor_data = torch.ones(tensor_shape, dtype=torch.float32)
        for i in range(tensor_shape[0]):
            for j in range(tensor_shape[1]):
                tensor_data[i, j] = expert_id * 1000 + i * 100 + j
        return tensor_data

    def test_host_tensor_sharing_basic(self):
        """Basic test for host tensor sharing"""
        # Get MPI communication information
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        shared_comm = self.shared_comm
        layer_id = 0

        # Test tensor parameters
        experts_per_rank = 2  # Each rank is responsible for 2 consecutive experts
        expert_count = self.local_size * experts_per_rank
        tensor_shape = (16, 32)  # Use 2D tensor for testing

        # Initialize HostMoeTensorSharer
        sharer = HostMoeTensorSharer(layer_id, expert_count, shared_comm)

        # Set shared memory base name
        shared_memory_base_name = "test_host_sharer"
        sharer.set_shared_memory_base_name(shared_memory_base_name)

        # Calculate the range of experts this rank is responsible for
        start_expert_id = self.local_rank * experts_per_rank
        end_expert_id = start_expert_id + experts_per_rank
        my_expert_ids = list(range(start_expert_id, end_expert_id))

        # Dictionary to store all retrieved tensors
        all_tensors = {}

        # Create and share tensors for experts assigned to this rank
        for expert_id in my_expert_ids:
            # Generate deterministic data using our helper function
            tensor_data = self.generate_tensor_data(expert_id, tensor_shape)

            # Share host tensor
            sharer.share_host_tensor_with_shape(expert_id, "weight",
                                                tensor_data)

        # Pre-register tensor shapes for experts handled by other ranks
        for expert_id in range(expert_count):
            if expert_id not in my_expert_ids:
                sharer.pre_register_host_tensor_with_shape(
                    expert_id, "weight", torch.float32, tensor_shape)

        sharer.finalize_layer_weights()

        # Ensure all processes of this node have created and registered their
        # tensors
        shared_comm.Barrier()

        # Define callback function to retrieve all tensors
        def tensor_callback(expert_id, tensor_name, tensor_data):
            key = (expert_id, tensor_name)
            all_tensors[key] = tensor_data
            return True  # Continue processing

        # Finalize host tensor sharing with the callback
        sharer.finalize_host_tensor_sharing(tensor_callback)

        # Ensure finalization is complete on every process of this node
        shared_comm.Barrier()

        # Verify all expected tensors were retrieved
        expected_tensor_count = expert_count  # One tensor per expert
        self.assertEqual(
            len(all_tensors), expected_tensor_count,
            f"Expected {expected_tensor_count} tensors, but got {len(all_tensors)}"
        )

        # Track verification failures
        verification_failures = []

        # Check if all expert tensors are correctly shared and stored in all_tensors
        for expert_id in range(expert_count):
            key = (expert_id, "weight")

            # Verify tensor is in the collected tensors dictionary
            self.assertIn(
                key, all_tensors,
                f"Expert {expert_id}'s tensor was not retrieved by callback")

            # Get tensor data from our collected dictionary
            tensor_data = all_tensors[key]
            self.assertIsNotNone(
                tensor_data, f"Retrieved tensor for expert {expert_id} is None")

            # Every rank verifies every tensor's data
            success, error_message = self.verify_tensor_data(
                tensor_data, expert_id, tensor_shape)

            if not success:
                verification_failures.append(
                    f"Rank {rank} verification failure for expert {expert_id}: {error_message}"
                )
                print(
                    f"Rank {rank}: Failed to verify expert {expert_id}'s data: {error_message}"
                )
            else:
                print(
                    f"Rank {rank}: Successfully verified expert {expert_id}'s data"
                )

        # Ensure all ranks see all verification results
        # Gather verification failures from all ranks
        all_failures = comm.allgather(verification_failures)

        # Flatten the list of lists
        all_failures = [
            failure for failure_list in all_failures for failure in failure_list
        ]

        # If there are any failures, display them and fail the test
        if all_failures:
            failure_message = "\n".join(all_failures)
            self.fail(f"Tensor verification failed:\n{failure_message}")

        # Final sync point to ensure all verifications are complete
        comm.Barrier()
        print(
            f"Rank {rank}: All expert data verification completed successfully")

        sharer.pre_shutdown_cleanup()

        # Synchronize before cleanup
        comm.Barrier()

    def test_host_tensor_sharing_3d(self):
        """Share 3D expert tensors, e.g. TRTLLM-Gen BlockMajorK weights."""
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        shared_comm = self.shared_comm

        experts_per_rank = 2
        expert_count = self.local_size * experts_per_rank
        tensor_shape = (4, 8, 64)  # [K / block_k, Mn, block_k]
        numel = 4 * 8 * 64

        def expert_tensor(expert_id):
            return (torch.arange(numel, dtype=torch.float32) +
                    expert_id * numel).reshape(tensor_shape)

        sharer = HostMoeTensorSharer(0, expert_count, shared_comm)
        sharer.set_shared_memory_base_name("test_host_sharer_3d")

        my_expert_ids = range(self.local_rank * experts_per_rank,
                              (self.local_rank + 1) * experts_per_rank)
        for expert_id in range(expert_count):
            if expert_id in my_expert_ids:
                sharer.share_host_tensor_with_shape(expert_id, "weight",
                                                    expert_tensor(expert_id))
            else:
                sharer.pre_register_host_tensor_with_shape(
                    expert_id, "weight", torch.float32,
                    torch.Size(tensor_shape))

        sharer.finalize_layer_weights()
        shared_comm.Barrier()

        received = {}

        def tensor_callback(expert_id, tensor_name, tensor_data):
            received[(expert_id, tensor_name)] = tensor_data
            return True

        sharer.finalize_host_tensor_sharing(tensor_callback)
        shared_comm.Barrier()

        failures = []
        for expert_id in range(expert_count):
            t = received.get((expert_id, "weight"))
            if t is None:
                failures.append(f"rank {rank}: expert {expert_id} missing")
            elif tuple(t.shape) != tensor_shape:
                failures.append(
                    f"rank {rank}: expert {expert_id} shape {tuple(t.shape)}")
            elif not torch.equal(t.cpu(), expert_tensor(expert_id)):
                failures.append(f"rank {rank}: expert {expert_id} data differs")
        all_failures = [f for fs in comm.allgather(failures) for f in fs]
        if all_failures:
            self.fail("\n".join(all_failures))

        comm.Barrier()
        sharer.pre_shutdown_cleanup()
        comm.Barrier()


@pytest.mark.cpu_only
@pytest.mark.parametrize("gated", [False, True], ids=["relu2", "swiglu"])
@pytest.mark.parametrize("streamed", [False, True],
                         ids=["whole_checkpoint", "streamed"])
def test_w4a16_eplb_migrates_linear_block_scales(gated: bool,
                                                 streamed: bool) -> None:
    """Host expert scales must have the layout consumed by resident-slot dequantization."""
    method = W4A16NVFP4CutlassFusedMoEMethod()
    method.block_scales_vec_size = 4
    module = torch.nn.Module()
    module.tp_size = 1
    module.tp_rank = 0
    module.initial_local_expert_ids = [2, 0]
    module.layer_load_balancer = SimpleNamespace(
        get_load_expert_ids=lambda: [0, 1, 2, 3])
    fc1_rows = 256 if gated else 128
    module.w3_w1_weight_scale = torch.nn.Parameter(torch.zeros(
        2, fc1_rows, 4, dtype=torch.int32),
                                                   requires_grad=False)
    module.w2_weight_scale = torch.nn.Parameter(torch.zeros(2,
                                                            256,
                                                            2,
                                                            dtype=torch.int32),
                                                requires_grad=False)
    module.local_shared_w3_w1_scale_tensors = torch.zeros(4,
                                                          fc1_rows,
                                                          4,
                                                          dtype=torch.int32)
    module.local_shared_w2_scale_tensors = torch.zeros(4,
                                                       256,
                                                       2,
                                                       dtype=torch.int32)
    module.fc31_input_scale = torch.nn.Parameter(torch.ones(()),
                                                 requires_grad=False)
    module.fc2_input_scale = torch.nn.Parameter(torch.ones(()),
                                                requires_grad=False)
    module.fc31_alpha = torch.nn.Parameter(torch.zeros(2), requires_grad=False)
    module.fc2_alpha = torch.nn.Parameter(torch.zeros(2), requires_grad=False)
    module.tmp_raw_input_scales = {
        i: {
            name: torch.tensor(1.0)
            for name in ("w1", "w3", "w2")
        }
        for i in range(4)
    }
    global_scales = {
        i: {
            "w1": torch.tensor(i + 1.0),
            "w3": torch.tensor(i + 1.0),
            "w2": torch.tensor(i + 2.0)
        }
        for i in range(4)
    }
    module.tmp_weight_scale_2 = {
        slot: global_scales[expert]
        for slot, expert in enumerate(module.initial_local_expert_ids)
    }
    module.tmp_shared_weight_scale_2 = global_scales
    registered = {}
    module.register_all_parameter_slot_and_to_fix_weight_fns = registered.update

    def scales(rows: int, columns: int, offset: int) -> torch.Tensor:
        return ((torch.arange(rows * columns).reshape(rows, columns) + offset) %
                13 + 1).to(torch.float8_e4m3fn)

    source_scales = [(scales(128, 16,
                             i), scales(128, 16, i + 2) if gated else None,
                      scales(256, 8, i + 4)) for i in range(4)]
    expected_fc1 = [(torch.cat([w3, w1]) if gated else w1).view(torch.int32)
                    for w1, w3, _ in source_scales]
    expected_fc2 = [w2.view(torch.int32) for _, _, w2 in source_scales]
    for expert_ids, fc1, fc2 in (
        (module.initial_local_expert_ids, module.w3_w1_weight_scale,
         module.w2_weight_scale),
        (
            list(range(4)),
            module.local_shared_w3_w1_scale_tensors,
            module.local_shared_w2_scale_tensors,
        ),
    ):
        for slot, expert in enumerate(expert_ids):
            w1, w3, w2 = source_scales[expert]
            method.load_expert_w3_w1_weight_scale_nvfp4(module,
                                                        w1,
                                                        w3,
                                                        fc1[slot],
                                                        expert_idx=slot)
            method.load_expert_w2_weight_scale_nvfp4(module, w2, fc2[slot])
            if streamed and fc1 is module.w3_w1_weight_scale:
                method.finalize_streamed_expert(module, slot)

    method.process_weights_after_loading(module)

    for slot, expert in enumerate(module.initial_local_expert_ids):
        assert torch.equal(module.w3_w1_weight_scale[slot],
                           expected_fc1[expert])
        assert torch.equal(module.w2_weight_scale[slot], expected_fc2[expert])
    for expert in range(4):
        assert torch.equal(registered["w3_w1_weight_scale"][expert],
                           expected_fc1[expert])
        assert torch.equal(registered["w2_weight_scale"][expert],
                           expected_fc2[expert])

    # Replace a resident expert with one that was only present in host storage.
    for name, values in registered.items():
        getattr(module, name).data[0].copy_(values[3])
    assert torch.equal(module.w3_w1_weight_scale[0], expected_fc1[3])
    assert torch.equal(module.w2_weight_scale[0], expected_fc2[3])
    assert module.fc31_alpha[0].item() == 4.0
    assert module.fc2_alpha[0].item() == 5.0


if __name__ == '__main__':
    unittest.main()
