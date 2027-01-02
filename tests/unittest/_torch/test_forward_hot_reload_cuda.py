# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real CUDA capture/replay and DSpark in-place reset tests for forward hot reload."""

import hashlib
import importlib.util
import sys
import unittest
import weakref
from collections import deque
from pathlib import Path

try:
    import torch
except ModuleNotFoundError:
    torch = None

ROOT = Path(__file__).resolve().parents[3]


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA PyTorch required")
class CudaReloadTests(unittest.TestCase):
    def test_install_and_restore_recapture_a_real_graph_on_the_same_weights(self):
        path = ROOT / "tensorrt_llm/_torch/_experimental/forward_hot_reload.py"
        spec = importlib.util.spec_from_file_location("cuda_reload_runtime", path)
        runtime = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = runtime
        self.addCleanup(sys.modules.pop, spec.name, None)
        spec.loader.exec_module(runtime)

        class Core(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(8, device="cuda"), requires_grad=False)

            def forward(self, x):
                return x * self.weight

        class Adapter:
            def __init__(self, core):
                self.core = core
                self.input = torch.full((8,), 2.0, device="cuda")
                self.graph = self.output = None

            def check_supported(self):
                pass

            def retire_graphs(self):
                torch.cuda.synchronize()
                self.graph = self.output = None

            def reset_state(self):
                pass  # this core has no request-owned state

            def warmup_and_capture(self):
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self.core(self.input)
                torch.cuda.current_stream().wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.output = self.core(self.input)

            def replay(self):
                self.graph.replay()
                return self.output.clone()

        core = Core()
        weight = core.weight.data_ptr()
        adapter = Adapter(core)
        session = runtime.ForwardHotReload(adapter)
        adapter.warmup_and_capture()
        torch.testing.assert_close(adapter.replay(), adapter.input)
        for index in range(1, 4):
            source = f"def forward(core, x):\n    return x * core.weight + {index}\n".encode()
            session.prepare(source, hashlib.sha256(source).hexdigest())
            session.install()
            session.publish_ready()
            torch.testing.assert_close(adapter.replay(), adapter.input + index)
            session.prepare_restore()
            session.install()
            session.publish_ready()
            torch.testing.assert_close(adapter.replay(), adapter.input)
            self.assertEqual(core.weight.data_ptr(), weight)
        # Close with an active candidate, rather than restoring first.
        source = b"def forward(core, x):\n    return x * core.weight + 13\n"
        candidate = session.prepare(source, hashlib.sha256(source).hexdigest())
        session.install()
        session.publish_ready()
        torch.testing.assert_close(adapter.replay(), adapter.input + 13)
        session.close()
        self.assertNotIn(candidate.module_name, sys.modules)
        self.assertIsNone(adapter.graph)
        torch.testing.assert_close(core(adapter.input), adapter.input)

    def test_v2_keep_cache_preserves_prefix_and_zeroes_retired_dummy_page(self):
        """Real GPU KVCacheManagerV2 keep-cache test: retired dummy page is recorded by
        free_resources and selectively zeroed while a committed prefix retains full-block reuse
        and its page contents."""
        import tensorrt_llm.bindings
        from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
        from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, SamplingConfig
        from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
        from tensorrt_llm.llmapi.llm_args import KvCacheConfig
        from tensorrt_llm.mapping import Mapping

        tokens_per_block = 16
        mgr = KVCacheManagerV2(
            kv_cache_config=KvCacheConfig(max_tokens=1024, enable_block_reuse=True),
            kv_cache_type=tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
            num_layers=1,
            num_kv_heads=2,
            head_dim=16,
            tokens_per_block=tokens_per_block,
            max_seq_len=128,
            max_batch_size=4,
            mapping=Mapping(world_size=1, tp_size=1, rank=0),
            dtype=tensorrt_llm.bindings.DataType.HALF,
            vocab_size=256,
        )
        self.addCleanup(mgr.shutdown)

        # 1. Allocate a prefix of tokens_per_block + 1 tokens through the production scheduling path.
        prompt = list(range(10, 10 + tokens_per_block + 1))
        prefix_req = LlmRequest(
            request_id=1,
            max_new_tokens=4,
            input_tokens=list(prompt),
            sampling_config=SamplingConfig(1),
            is_streaming=False,
        )
        self.assertTrue(mgr.prepare_context(prefix_req))
        self.assertTrue(mgr.resize_context(prefix_req, prefix_req.context_remaining_length))
        batch = ScheduledRequests()
        batch.append_context_request(prefix_req)
        mgr.prepare_resources(batch)
        prefix_req.move_to_next_context_chunk()
        mgr.update_context_resources(batch)

        # 2. While mapped, write a distinct value into its first page, then free it.
        buf = mgr.get_buffers(0)
        self.assertIsNotNone(buf)
        prefix_page = mgr.get_batch_cache_indices([prefix_req.py_request_id])[0][0]
        buf[prefix_page].fill_(3.5)
        torch.cuda.synchronize()
        mgr.free_resources(prefix_req)
        probe_before = LlmRequest(
            request_id=2,
            max_new_tokens=4,
            input_tokens=list(prompt),
            sampling_config=SamplingConfig(1),
            is_streaming=False,
        )
        self.assertEqual(mgr.probe_context_reuse(probe_before), tokens_per_block)

        # 3. Allocate a padding dummy and fill its page with a distinct non-zero sentinel.
        dummies = mgr.add_dummy_requests([9001], [tokens_per_block])
        self.assertIsNotNone(dummies)
        dummy_req = dummies[0]
        dummy_page = mgr.get_batch_cache_indices([dummy_req.py_request_id])[0][0]
        self.assertNotEqual(dummy_page, prefix_page)
        buf[dummy_page].fill_(77.0)
        torch.cuda.synchronize()

        # 4. Production keep-cache order: begin scope, retire (free) dummy so free_resources
        # records its page, then arm and finish selective scrubbing with no allocations between.
        mgr.begin_forward_hot_reload_keep_cache()
        mgr.free_resources(dummy_req)
        mgr.arm_forward_hot_reload_keep_cache(None)
        report = mgr.end_forward_hot_reload_keep_cache()
        torch.cuda.synchronize()

        # 5. Assert exact selective scrub and intact full-block prefix reuse.
        self.assertEqual(report["zeroed_pages"], 1)
        self.assertEqual(float(buf[dummy_page].float().abs().max().item()), 0.0)
        repeat_req = LlmRequest(
            request_id=3,
            max_new_tokens=4,
            input_tokens=list(prompt),
            sampling_config=SamplingConfig(1),
            is_streaming=False,
        )
        self.assertEqual(mgr.probe_context_reuse(repeat_req), tokens_per_block)
        prefix_vals = buf[prefix_page].float()
        torch.testing.assert_close(prefix_vals, torch.full_like(prefix_vals, 3.5))

    def test_dspark_worker_reset_clears_windows_in_place_for_graph_replay(self):
        from tensorrt_llm._torch.speculative import dspark
        from tensorrt_llm._torch.speculative.dspark_verify import DSparkVerifyPlanner

        slots = 4
        worker = object.__new__(dspark.DSv4DSparkWorker)
        worker._prep_fork = ("fork",)
        worker._fused_target_tokens = torch.ones((2,), dtype=torch.int32, device="cuda")
        draft_next_drained = []

        class _DraftModel:
            def take_next_new_tokens(self):
                draft_next_drained.append(True)

        draft_model = _DraftModel()
        worker._draft_model_ref = weakref.ref(draft_model)
        worker._win_inited = True
        worker._scratch_slot = slots
        with torch.inference_mode():
            worker._kv_windows = torch.full((slots + 1, 2, 8, 16), 3.0, device="cuda")
            worker._ctx_len = torch.full((slots + 1,), 7, dtype=torch.long, device="cuda")
            worker._valid_len = torch.full((slots + 1,), 5, dtype=torch.long, device="cuda")
            worker._position_initialized = torch.ones(slots + 1, dtype=torch.bool, device="cuda")
            worker._batch_to_slot = torch.arange(slots, dtype=torch.long, device="cuda")
            worker._confidence_logits = torch.zeros((slots + 2, 5), device="cuda")
            worker._confidence_stamp = torch.full((slots + 2,), 9, dtype=torch.int32, device="cuda")
        worker._req_to_slot = {101: 0, 102: 3}
        worker._free_slots = deque([1, 2])
        worker._host_batch_to_slot = [0, 3]
        planner = object.__new__(DSparkVerifyPlanner)
        planner._snapshot_valid = planner._prev_valid = True
        worker.verify_planner = planner
        pointers = [
            worker._kv_windows.data_ptr(),
            worker._ctx_len.data_ptr(),
            worker._valid_len.data_ptr(),
            worker._batch_to_slot.data_ptr(),
            worker._confidence_logits.data_ptr(),
            worker._confidence_stamp.data_ptr(),
        ]
        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode():
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                worker._kv_windows[worker._batch_to_slot].sum()
            torch.cuda.current_stream().wait_stream(stream)
            with torch.cuda.graph(graph):
                output = worker._kv_windows[worker._batch_to_slot].sum() + worker._ctx_len.sum()
            worker.reset_forward_hot_reload_state()
            graph.replay()
        torch.cuda.synchronize()
        # The captured graph reads the cleared state at the same live addresses.
        live_pointers = [
            worker._kv_windows.data_ptr(),
            worker._ctx_len.data_ptr(),
            worker._valid_len.data_ptr(),
            worker._batch_to_slot.data_ptr(),
            worker._confidence_logits.data_ptr(),
            worker._confidence_stamp.data_ptr(),
        ]
        self.assertEqual(pointers, live_pointers)
        self.assertEqual(float(output), 0.0)
        self.assertEqual((worker._req_to_slot, list(worker._free_slots)), ({}, list(range(slots))))
        self.assertTrue(bool((worker._batch_to_slot == slots).all()))
        self.assertFalse(bool(worker._valid_len.any()))
        self.assertFalse(bool(worker._position_initialized.any()))
        self.assertTrue(bool((worker._confidence_logits == dspark._NEUTRAL_CONFIDENCE_LOGIT).all()))
        self.assertFalse(bool(worker._confidence_stamp.any()))
        self.assertIsNone(worker._fused_target_tokens)
        self.assertEqual(draft_next_drained, [True])
        self.assertEqual((planner._snapshot_valid, planner._prev_valid), (False, False))
        # Workers with managed draft pages have _kv_windows = None and must still reset cleanly.
        worker._kv_windows = None
        with torch.inference_mode():
            worker._valid_len.fill_(3)
            worker._position_initialized.fill_(True)
            worker.reset_forward_hot_reload_state()
        self.assertFalse(bool(worker._valid_len.any()))
        self.assertFalse(bool(worker._position_initialized.any()))

    def test_dspark_v41_worker_reset_clears_managed_draft_state(self):
        from tensorrt_llm._torch.speculative import dspark, dspark_v41

        invalidated = []
        slots = 4
        v41 = object.__new__(dspark_v41.DSv41DSparkWorker)
        v41._prep_fork = ("fork",)
        v41._fused_target_tokens = torch.ones((2,), dtype=torch.int32, device="cuda")
        v41._win_inited = True
        v41._scratch_slot = slots
        v41._kv_windows = None
        v41._req_to_slot = {1: 0}
        v41._free_slots = deque([1, 2, 3])
        v41._host_batch_to_slot = [0]
        v41.verify_planner = None
        v41._draft_page_versions = {1: 2}
        v41._draft_page_indices = {1: 3}
        v41._draft_prepared_batch = object()
        v41._managed_residency = {1: True}
        v41._chunking_ids = {1}
        v41._private_context_history = {1: []}
        v41._table_slots = object()
        with torch.inference_mode():
            v41._batch_to_slot = torch.arange(slots, dtype=torch.long, device="cuda")
            v41._ctx_len = torch.full((slots + 1,), 7, dtype=torch.long, device="cuda")
            v41._valid_len = torch.full((slots + 1,), 5, dtype=torch.long, device="cuda")
            v41._position_initialized = torch.ones(slots + 1, dtype=torch.bool, device="cuda")
            v41._confidence_logits = torch.zeros((slots + 2, 5), device="cuda")
            v41._confidence_stamp = torch.full((slots + 2,), 9, dtype=torch.int32, device="cuda")
            v41._draft_table_storage = torch.full((4, 2), 7, dtype=torch.int32, device="cuda")
            v41._draft_capacities = torch.full((4,), 5, dtype=torch.long, device="cuda")
            table_ptr = v41._draft_table_storage.data_ptr()
            cap_ptr = v41._draft_capacities.data_ptr()
            v41._slot_upload = type("U", (), {"invalidate": lambda self: invalidated.append("s")})()
            v41._capacity_upload = type(
                "U", (), {"invalidate": lambda self: invalidated.append("c")}
            )()
            v41.reset_forward_hot_reload_state()
        self.assertEqual(
            (v41._draft_table_storage.data_ptr(), v41._draft_capacities.data_ptr()),
            (table_ptr, cap_ptr),
        )
        self.assertTrue(bool((v41._draft_table_storage == dspark_v41.BAD_PAGE_INDEX).all()))
        self.assertFalse(bool(v41._draft_capacities.any()))
        self.assertIsNone(v41._fused_target_tokens)
        self.assertFalse(bool(v41._valid_len.any()))
        self.assertFalse(bool(v41._position_initialized.any()))
        self.assertTrue(bool((v41._confidence_logits == dspark._NEUTRAL_CONFIDENCE_LOGIT).all()))
        self.assertEqual(invalidated, ["s", "c"])
        self.assertEqual(
            (
                v41._draft_page_versions,
                v41._draft_page_indices,
                v41._draft_prepared_batch,
                v41._managed_residency,
                v41._chunking_ids,
                v41._private_context_history,
                v41._table_slots,
            ),
            ({}, {}, None, {}, set(), {}, None),
        )


if __name__ == "__main__":
    unittest.main()
