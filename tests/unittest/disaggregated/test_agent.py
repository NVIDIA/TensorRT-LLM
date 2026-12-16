# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
from dataclasses import dataclass, field
from unittest import TestCase
from unittest.mock import Mock, patch

import pytest
import torch

# Force a deterministic UCX/NIXL config regardless of what the cluster/CI
# injects; see test_kv_transfer.py for the full rationale.
os.environ["UCX_TLS"] = "^ib,gdr_copy"
os.environ["TRTLLM_NIXL_NUM_THREADS"] = "1"

from tensorrt_llm import logger
from tensorrt_llm._torch.disaggregation.base.agent import (
    MemoryDescs,
    MemoryType,
    RegMemoryDescs,
    TransferOp,
    TransferRequest,
    TransferStatus,
)
from tensorrt_llm._torch.disaggregation.nixl.agent import NixlTransferAgent

try:
    from tensorrt_llm._torch.disaggregation.nixl._agent_cpp import (
        BindingsNixlTransferAgent,
        BindingsNixlTransferStatus,
    )
    from tensorrt_llm.tensorrt_llm_transfer_agent_binding import TransferState

    _HAS_CPP_NIXL_BINDING = True
except Exception:  # pragma: no cover - binding unavailable in some envs
    _HAS_CPP_NIXL_BINDING = False

_AGENT_CPP_MODULE = "tensorrt_llm._torch.disaggregation.nixl._agent_cpp"
_AGENT_PY_MODULE = "tensorrt_llm._torch.disaggregation.nixl._agent_py"


@pytest.mark.cpu_only
class TestTransferStatus(TestCase):
    def test_mock_transfer_status(self):
        mock_transfer_status = Mock(spec=TransferStatus)
        mock_transfer_status.is_completed.return_value = True
        self.assertTrue(mock_transfer_status.is_completed())
        mock_transfer_status.is_completed.assert_called_once()
        mock_transfer_status.wait.return_value = True
        timeout_values = [None, 1000, 5000]
        for timeout in timeout_values:
            with self.subTest(timeout=timeout):
                result = mock_transfer_status.wait(timeout_ms=timeout)
                self.assertTrue(result)
                mock_transfer_status.wait.assert_called_with(timeout_ms=timeout)


@pytest.mark.cpu_only
def test_python_agent_accepts_topology_without_forwarding_it_to_nixl():
    agent_py = pytest.importorskip(_AGENT_PY_MODULE, exc_type=ImportError)
    with (
        patch.object(agent_py, "nixl_agent_config") as agent_config,
        patch.object(agent_py, "nixl_agent") as nixl_agent,
    ):
        agent_py.NixlTransferAgent(
            "testAgent", use_prog_thread=False, num_threads=3, rank=2, world_size=4
        )

    agent_config.assert_called_once_with(enable_prog_thread=False, backends=["UCX"], num_threads=3)
    nixl_agent.assert_called_once_with("testAgent", agent_config.return_value)


@pytest.mark.cpu_only
def test_python_agent_ignores_direct_peer_copy_with_one_warning():
    from tensorrt_llm.llmapi.llm_args import DirectPeerCopyConfig

    agent_py = pytest.importorskip(_AGENT_PY_MODULE, exc_type=ImportError)
    with (
        patch.object(agent_py, "nixl_agent_config") as agent_config,
        patch.object(agent_py, "nixl_agent"),
        patch.object(agent_py.logger, "warning_once") as warning_once,
    ):
        agent = agent_py.NixlTransferAgent(
            "testAgent", direct_peer_copy=DirectPeerCopyConfig(enable=True)
        )
        agent_py.NixlTransferAgent("off", direct_peer_copy=None)

    warning_once.assert_called_once()
    assert "direct_peer_copy" in warning_once.call_args.args[0]
    assert agent.direct_peer_copy_enabled is False
    for call_args in agent_config.call_args_list:
        assert call_args.kwargs == dict(enable_prog_thread=True, backends=["UCX"], num_threads=1)


@pytest.mark.cpu_only
@pytest.mark.parametrize("outcome", [True, False, RuntimeError("metadata lookup failed")])
def test_python_check_remote_descs(
    outcome: bool | RuntimeError,
) -> None:
    agent_py = pytest.importorskip(_AGENT_PY_MODULE, exc_type=ImportError)
    with patch.object(agent_py, "nixl_agent_config"), patch.object(agent_py, "nixl_agent"):
        agent = agent_py.NixlTransferAgent("testAgent")
    backend = agent.agent
    memory_descs = Mock(descs=[(1024, 64, 0)], type="VRAM")
    converted = backend.get_xfer_descs.return_value
    if isinstance(outcome, Exception):
        backend.check_remote_metadata.side_effect = outcome
    else:
        backend.check_remote_metadata.return_value = outcome

    if isinstance(outcome, Exception):
        with pytest.raises(RuntimeError):
            agent.check_remote_descs("peer", memory_descs)
    else:
        assert agent.check_remote_descs("peer", memory_descs) is outcome
    backend.get_xfer_descs.assert_called_once_with(memory_descs.descs, "VRAM")
    backend.check_remote_metadata.assert_called_once_with("peer", converted)
    backend.initialize_xfer.assert_not_called()
    backend.transfer.assert_not_called()


@pytest.mark.cpu_only
def test_python_check_remote_descs_rejects_failed_conversion() -> None:
    agent_py = pytest.importorskip(_AGENT_PY_MODULE, exc_type=ImportError)
    with patch.object(agent_py, "nixl_agent_config"), patch.object(agent_py, "nixl_agent"):
        agent = agent_py.NixlTransferAgent("testAgent")
    agent.agent.get_xfer_descs.return_value = None
    with pytest.raises(RuntimeError, match="returned None"):
        agent.check_remote_descs("peer", Mock(descs=[(1024, 64, 0)], type="VRAM"))
    agent.agent.check_remote_metadata.assert_not_called()


def _convert_to_memory_descs(reg_descs: RegMemoryDescs) -> MemoryDescs:
    tuples = [(ptr, size, device_id) for (ptr, size, device_id, _) in reg_descs.descs]

    def _convert_memory_type(py_type: str) -> MemoryType:
        """Convert Python memory type string to C++ MemoryType."""
        type_map = {
            "DRAM": MemoryType.DRAM,
            "VRAM": MemoryType.VRAM,
            "GPU": MemoryType.VRAM,
            "BLK": MemoryType.BLK,
            "OBJ": MemoryType.OBJ,
            "FILE": MemoryType.FILE,
        }
        return type_map.get(py_type.upper(), MemoryType.VRAM)

    return MemoryDescs(_convert_memory_type(reg_descs.type), tuples)


@dataclass
class MemoryManager:
    allocated_memory: list[torch.Tensor] = field(default_factory=list)

    def allocate_memory(
        self, size: int, name: str, memory_type: str = "VRAM", device_id: int = 0
    ) -> RegMemoryDescs:
        # `memory_type` is the string used by RegMemoryDescs (see base/agent.py:81);
        # do not compare against `MemoryType.VRAM`, which is overridden to a C++ enum
        # when the C++ binding is available.
        device = torch.device(f"cuda:{device_id}" if memory_type == "VRAM" else "cpu")

        # Allocate memory block using torch.Tensor and track it
        block = torch.zeros(size, dtype=torch.uint8, device=device)
        self.allocated_memory.append(block)

        # Return RegMemoryDescs with position arguments
        memory_descs = RegMemoryDescs(
            type=memory_type, descs=[(block.data_ptr(), block.numel(), device_id, name)]
        )
        return memory_descs

    def clear_memory(self):
        """Clear all tracked memory blocks."""
        self.allocated_memory.clear()


@pytest.fixture
def memory_manager():
    return MemoryManager()


@pytest.fixture(params=[256, 512])
def memory_size(request):
    return request.param


@pytest.fixture(params=["DRAM", "VRAM"])
def memory_type(request):
    return request.param


@pytest.fixture
def alloc(memory_manager, memory_size, memory_type):
    """Allocate memory for source and destination, based on the memory_size and memory_type parameters."""
    assert memory_size > 0, "Memory size must be a positive integer."
    if memory_type == "VRAM" and not torch.cuda.is_available():
        pytest.skip("CUDA not available for VRAM transfer tests")
    src_descs = memory_manager.allocate_memory(
        size=memory_size, name="src_mem", memory_type=memory_type
    )
    dst_descs = memory_manager.allocate_memory(
        size=memory_size, name="dst_mem", memory_type=memory_type
    )
    return src_descs, dst_descs


@pytest.fixture
def transfer_agent_src():
    return NixlTransferAgent(name="src_agent")


@pytest.fixture
def transfer_agent_dst():
    return NixlTransferAgent(name="dst_agent")


def test_transfer_between_agents(
    transfer_agent_src,
    transfer_agent_dst,
    memory_manager,
    alloc,
    memory_size,
    memory_type,
):
    """End-to-end test of data transfer between two agents with parameterized memory sizes and types."""
    # Debug log the parameters being tested
    logger.info(f"Testing with memory_size={memory_size}, memory_type={memory_type}")

    # Unpack source and destination memory descriptions
    memory_descs_src, memory_descs_dst = alloc

    # Fill source memory with sequential data for validation
    src_data = memory_manager.allocated_memory[0]
    assert memory_size > 0, "Memory size must be positive."
    tensor = torch.arange(memory_size, dtype=torch.uint8) % 10
    src_data.copy_(tensor)

    # Register memory with source and destination agents
    transfer_agent_src.register_memory(memory_descs_src)
    transfer_agent_dst.register_memory(memory_descs_dst)

    src_agent_desc = transfer_agent_src.get_local_agent_desc()
    transfer_agent_dst.load_remote_agent("src_agent", src_agent_desc)

    dst_agent_desc = transfer_agent_dst.get_local_agent_desc()
    transfer_agent_src.load_remote_agent("dst_agent", dst_agent_desc)

    # Create and submit the transfer request
    transfer_request = TransferRequest(
        op=TransferOp.WRITE,
        src_descs=_convert_to_memory_descs(memory_descs_src),
        dst_descs=_convert_to_memory_descs(memory_descs_dst),
        remote_name="dst_agent",
        sync_message=None,
    )
    transfer_status = transfer_agent_src.submit_transfer_requests(transfer_request)
    assert transfer_status.wait(timeout_ms=5000), "Transfer did not complete within timeout."

    # Validate transfer completion
    assert transfer_status.is_completed(), "Transfer did not complete successfully."

    # Validate that the destination data matches the source data
    dst_data = memory_manager.allocated_memory[1]
    assert torch.equal(dst_data, src_data), "Destination data does not match source data."

    # Clean up by deregistering memory and clearing allocations
    transfer_agent_src.deregister_memory(memory_descs_src)
    transfer_agent_dst.deregister_memory(memory_descs_dst)
    memory_manager.clear_memory()

    transfer_agent_src.invalidate_remote_agent("dst_agent")
    transfer_agent_dst.invalidate_remote_agent("src_agent")


@pytest.mark.skipif(not _HAS_CPP_NIXL_BINDING, reason="nixl C++ transfer-agent binding unavailable")
class TestBindingsNixlTransferStatus(TestCase):
    """Cover BindingsNixlTransferStatus (#14137) with a mocked cpp_status.

    Verifies wait()/is_completed()/last_status()/last_status_str() without a
    GPU or a real NIXL agent.
    """

    def test_wait_success_returns_true(self):
        cpp = Mock()
        cpp.wait.return_value = TransferState.SUCCESS
        status = BindingsNixlTransferStatus(cpp, agent_name="testAgent")
        self.assertTrue(status.wait(timeout_ms=5000))
        cpp.wait.assert_called_once_with(5000)

    def test_wait_none_timeout_maps_to_minus_one(self):
        cpp = Mock()
        cpp.wait.return_value = TransferState.SUCCESS
        status = BindingsNixlTransferStatus(cpp, agent_name="a")
        self.assertTrue(status.wait())
        cpp.wait.assert_called_once_with(-1)

    def test_wait_failure_returns_false_and_logs(self):
        cpp = Mock()
        cpp.wait.return_value = TransferState.FAILURE
        status = BindingsNixlTransferStatus(cpp, agent_name="testAgent")
        with patch(f"{_AGENT_CPP_MODULE}.logger") as mlog:
            self.assertFalse(status.wait())
        mlog.error.assert_called_once()
        msg = mlog.error.call_args.args[0]
        self.assertIn("non-SUCCESS", msg)
        self.assertIn("testAgent", msg)

    def test_is_completed_passthrough(self):
        cpp = Mock()
        cpp.is_completed.return_value = True
        self.assertTrue(BindingsNixlTransferStatus(cpp).is_completed())

    def test_last_status_passthrough(self):
        cpp = Mock()
        cpp.get_last_status.return_value = 7
        cpp.get_last_status_str.return_value = "NIXL_ERR_INVALID_PARAM"
        status = BindingsNixlTransferStatus(cpp)
        self.assertEqual(status.last_status(), 7)
        self.assertEqual(status.last_status_str(), "NIXL_ERR_INVALID_PARAM")

    def test_last_status_unavailable_fallback(self):
        # cpp_status without get_last_status*/-> graceful sentinels, no raise.
        cpp = Mock(spec=["release"])
        status = BindingsNixlTransferStatus(cpp)
        self.assertEqual(status.last_status(), -1)
        self.assertEqual(status.last_status_str(), "<unavailable>")


@pytest.mark.cpu_only
@pytest.mark.skipif(not _HAS_CPP_NIXL_BINDING, reason="nixl C++ transfer-agent binding unavailable")
class TestBindingsNixlTransferStatusRelease(TestCase):
    """Dropping a status releases its request handle through the binding's release().

    The binding releases the GIL in release(); the C++ destructor that runs
    afterwards does not, so the handle must already be released by then.
    """

    def test_binding_exposes_release(self):
        from tensorrt_llm.tensorrt_llm_transfer_agent_binding import (
            TransferStatus as CppTransferStatus,
        )

        self.assertTrue(callable(getattr(CppTransferStatus, "release", None)))

    def test_release_passthrough(self):
        cpp = Mock()
        cpp.release.return_value = True
        status = BindingsNixlTransferStatus(cpp)
        self.assertTrue(status.release())
        cpp.release.assert_called_once_with()

    def test_dropping_status_releases_handle(self):
        cpp = Mock()
        status = BindingsNixlTransferStatus(cpp)
        cpp.release.assert_not_called()
        del status
        cpp.release.assert_called_once_with()

    def test_dropping_status_without_cpp_status_is_quiet(self):
        status = BindingsNixlTransferStatus.__new__(BindingsNixlTransferStatus)
        with patch("sys.unraisablehook") as unraisable:
            del status
        unraisable.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.skipif(not _HAS_CPP_NIXL_BINDING, reason="nixl C++ transfer-agent binding unavailable")
def test_direct_peer_copy_config_builds_the_real_binding_config():
    """The Python settings reach the real nanobind types, keyword by keyword."""
    from tensorrt_llm._torch.disaggregation.nixl._agent_cpp import _direct_peer_copy_config
    from tensorrt_llm.llmapi.llm_args import DirectPeerCopyConfig
    from tensorrt_llm.tensorrt_llm_transfer_agent_binding import (
        BaseAgentConfig,
        DirectPeerCopyMethod,
    )

    config = _direct_peer_copy_config(
        DirectPeerCopyConfig(
            enable=True, copy_method="sm_kernel", sm_kernel_max_ctas=6, idle_unmap_timeout_s=0
        )
    )
    assert config.enable is True
    assert config.copy_method == DirectPeerCopyMethod.SM_KERNEL
    assert config.copy_engine_min_bytes == 128 * 1024
    assert config.sm_kernel_max_ctas == 6
    assert config.idle_unmap_timeout_s == 0.0
    agent_config = BaseAgentConfig(name="ctx0", direct_peer_copy=config)
    assert agent_config.direct_peer_copy.copy_method == DirectPeerCopyMethod.SM_KERNEL
    assert agent_config.direct_peer_copy.sm_kernel_max_ctas == 6
    assert BaseAgentConfig(name="ctx0").direct_peer_copy.enable is False
    assert _direct_peer_copy_config(None).enable is False


@pytest.mark.skipif(not _HAS_CPP_NIXL_BINDING, reason="nixl C++ transfer-agent binding unavailable")
class TestBindingsNixlTransferAgentShutdown(TestCase):
    """Cover BindingsNixlTransferAgent.shutdown() (#14137) idempotency.

    shutdown() nulls _cpp_agent FIRST, so a second/re-entrant call is a no-op
    and submit-after-shutdown does not reach a torn-down agent. Tested via
    cls.__new__ + a mocked _cpp_agent to bypass the real-agent __init__.
    """

    @staticmethod
    def _agent_with_mock_cpp():
        agent = BindingsNixlTransferAgent.__new__(BindingsNixlTransferAgent)
        agent._cpp_agent = Mock()
        agent.name = "testAgent"
        return agent

    def test_shutdown_is_idempotent(self):
        agent = self._agent_with_mock_cpp()
        cpp = agent._cpp_agent
        agent.shutdown()
        agent.shutdown()  # _cpp_agent is None now -> early return, no double shutdown
        cpp.shutdown.assert_called_once()
        self.assertIsNone(agent._cpp_agent)

    def test_shutdown_without_init_is_noop(self):
        agent = BindingsNixlTransferAgent.__new__(BindingsNixlTransferAgent)  # never set _cpp_agent
        agent.shutdown()  # getattr(..., None) -> None -> return, must not raise

    def test_submit_after_shutdown_raises(self):
        agent = self._agent_with_mock_cpp()
        agent.shutdown()
        with self.assertRaises(Exception):
            agent.submit_transfer_requests(Mock())

    @pytest.mark.cpu_only
    @patch(f"{_AGENT_CPP_MODULE}.CppDirectPeerCopyConfig")
    @patch(f"{_AGENT_CPP_MODULE}.CppNixlTransferAgent")
    @patch(f"{_AGENT_CPP_MODULE}.BaseAgentConfig")
    def test_topology_is_forwarded_to_config(self, base_config, cpp_agent, direct_config):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TRTLLM_NIXL_NUM_WORKERS", None)
            BindingsNixlTransferAgent("testAgent", rank=2, world_size=4)

        base_config.assert_called_once_with(
            "testAgent",
            True,
            multi_thread=False,
            use_listen_thread=False,
            enable_telemetry=False,
            backend_params={"num_threads": "1"},
            rank=2,
            world_size=4,
            agent_buffer_size_mb=0,
            bounce_params={},
            progress_thread_delay_us=0,
            num_workers=0,
            enable_numa_affinity=False,
            numa_node=None,
            direct_peer_copy=direct_config.return_value,
        )
        # Without a direct_peer_copy config the agent gets the default (off) settings.
        direct_config.assert_called_once_with()
        cpp_agent.assert_called_once_with(base_config.return_value)

    @pytest.mark.cpu_only
    @patch(f"{_AGENT_CPP_MODULE}.CppDirectPeerCopyConfig")
    @patch(f"{_AGENT_CPP_MODULE}.CppNixlTransferAgent")
    @patch(f"{_AGENT_CPP_MODULE}.BaseAgentConfig")
    def test_nixl_tuning_and_worker_precedence_forwarded(
        self, base_config, cpp_agent, direct_config
    ):
        # Direct BindingsNixlTransferAgent num_workers keeps legacy raw plugin-total units and
        # overrides TRTLLM_NIXL_NUM_WORKERS; progress delay & NUMA flow cleanly.
        with patch.dict(
            os.environ,
            {"TRTLLM_NIXL_NUM_WORKERS": "8", "TRTLLM_NIXL_KVCACHE_BACKEND": "UCX"},
            clear=False,
        ):
            BindingsNixlTransferAgent(
                "tunedAgent",
                progress_thread_delay_us=2000,
                num_workers=3,
                enable_numa_affinity=True,
                numa_node=1,
            )

        base_config.assert_called_once_with(
            "tunedAgent",
            True,
            multi_thread=False,
            use_listen_thread=False,
            enable_telemetry=False,
            backend_params={"num_threads": "1"},
            rank=None,
            world_size=None,
            agent_buffer_size_mb=0,
            bounce_params={},
            progress_thread_delay_us=2000,
            num_workers=3,
            enable_numa_affinity=True,
            numa_node=1,
            direct_peer_copy=direct_config.return_value,
        )
        cpp_agent.assert_called_once_with(base_config.return_value)

        # Legacy direct callers passing num_workers="4" with num_threads=8 keep raw total=4.
        base_config.reset_mock()
        with patch.dict(os.environ, {"TRTLLM_NIXL_KVCACHE_BACKEND": "UCX"}, clear=False):
            os.environ.pop("TRTLLM_NIXL_NUM_WORKERS", None)
            for raw_workers in ("4", " 4 "):
                BindingsNixlTransferAgent(
                    "directStrWorkersAgent", num_threads=8, num_workers=raw_workers
                )
                self.assertEqual(base_config.call_args.kwargs["num_workers"], 4)

        # Fallback to valid TRTLLM_NIXL_NUM_WORKERS (raw plugin total) when num_workers is omitted.
        base_config.reset_mock()
        with patch.dict(os.environ, {"TRTLLM_NIXL_NUM_WORKERS": "4"}, clear=False):
            BindingsNixlTransferAgent("envAgent")
        self.assertEqual(base_config.call_args.kwargs["num_workers"], 4)

        # Invalid or out-of-range env values are ignored (falls back to 0 -> backend default).
        for bad_env in ("-1", "4294967296", "abc"):
            base_config.reset_mock()
            with patch.dict(os.environ, {"TRTLLM_NIXL_NUM_WORKERS": bad_env}, clear=False):
                BindingsNixlTransferAgent("badEnvAgent")
            self.assertEqual(base_config.call_args.kwargs["num_workers"], 0)

        for bad_delay in (-1, 1 << 31, True, 1.5):
            with self.assertRaises(ValueError):
                BindingsNixlTransferAgent("badDelay", progress_thread_delay_us=bad_delay)
        for bad_workers in (0, -2, 1 << 32, True, False, 0.5, 1.5, "0", "-1", "abc", "1.5", ""):
            with self.assertRaises(ValueError):
                BindingsNixlTransferAgent("badWorkers", num_workers=bad_workers)

    @pytest.mark.cpu_only
    @patch(f"{_AGENT_CPP_MODULE}.CppDirectPeerCopyConfig")
    @patch(f"{_AGENT_CPP_MODULE}.CppNixlTransferAgent")
    @patch(f"{_AGENT_CPP_MODULE}.BaseAgentConfig")
    def test_direct_peer_copy_is_forwarded_to_config(self, base_config, cpp_agent, direct_config):
        from tensorrt_llm._torch.disaggregation.native import transfer as transfer_mod
        from tensorrt_llm.llmapi.llm_args import DirectPeerCopyConfig
        from tensorrt_llm.tensorrt_llm_transfer_agent_binding import DirectPeerCopyMethod

        cpp_agent.normalize_backend.side_effect = lambda backend: "UCX"
        cases = [
            (
                DirectPeerCopyConfig(enable=True, copy_method="sm_kernel", sm_kernel_max_ctas=6),
                dict(
                    enable=True,
                    copy_method=DirectPeerCopyMethod.SM_KERNEL,
                    copy_engine_min_bytes=128 * 1024,
                    sm_kernel_max_ctas=6,
                    idle_unmap_timeout_s=300.0,
                ),
            ),
            (
                DirectPeerCopyConfig(
                    enable=True, copy_engine_min_bytes="1MiB", idle_unmap_timeout_s=0
                ),
                dict(
                    enable=True,
                    copy_method=DirectPeerCopyMethod.AUTO,
                    copy_engine_min_bytes=1 << 20,
                    # None selects the built-in CTA count.
                    sm_kernel_max_ctas=0,
                    idle_unmap_timeout_s=0.0,
                ),
            ),
            (
                DirectPeerCopyConfig(enable=True, copy_method="copy_engine"),
                dict(
                    enable=True,
                    copy_method=DirectPeerCopyMethod.COPY_ENGINE,
                    copy_engine_min_bytes=128 * 1024,
                    sm_kernel_max_ctas=0,
                    idle_unmap_timeout_s=300.0,
                ),
            ),
            # No settings: the feature stays off in the agent.
            (None, {}),
        ]
        with patch.object(transfer_mod, "NixlTransferAgent", BindingsNixlTransferAgent):
            for config, expected in cases:
                direct_config.reset_mock()
                transfer_mod._create_nixl_agent(
                    "ctx0", rank=0, world_size=1, direct_peer_copy=config
                )
                direct_config.assert_called_once_with(**expected)
                self.assertIs(
                    base_config.call_args.kwargs["direct_peer_copy"], direct_config.return_value
                )

    @pytest.mark.cpu_only
    def test_direct_peer_copy_accessors_forward_to_binding(self):
        agent = self._agent_with_mock_cpp()
        cpp = agent._cpp_agent
        cpp.direct_peer_copy_enabled = True
        cpp.direct_peer_copy_quiesce.return_value = False
        cpp.direct_peer_copy_peer_ready.return_value = True
        stats = {"sm_kernel_submits": 3, "fallbacks": {"peer_importing": 1}}
        cpp.direct_peer_copy_stats.return_value = stats

        self.assertTrue(agent.direct_peer_copy_enabled)
        self.assertFalse(agent.direct_peer_copy_quiesce(5000))
        cpp.direct_peer_copy_quiesce.assert_called_once_with(5000)
        self.assertTrue(agent.direct_peer_copy_peer_ready("gen0"))
        cpp.direct_peer_copy_peer_ready.assert_called_once_with("gen0")
        self.assertEqual(agent.direct_peer_copy_stats(), stats)
        agent.shutdown()
        # A shut-down agent copies nothing; callers may still ask.
        self.assertFalse(agent.direct_peer_copy_enabled)

    @pytest.mark.cpu_only
    @patch(f"{_AGENT_CPP_MODULE}.CppNixlTransferAgent")
    @patch(f"{_AGENT_CPP_MODULE}.BaseAgentConfig")
    def test_create_nixl_agent_backend_delay_and_shared_workers(self, base_config, cpp_agent):
        from tensorrt_llm._torch.disaggregation.native import transfer as transfer_mod

        cpp_agent.normalize_backend.side_effect = (
            lambda b: "LIBFABRIC" if b == "LIBFABRIC" else "UCX"
        )

        # Transceiver _create_nixl_agent converts nixl_num_workers (shared UCX workers) into
        # plugin total num_threads + num_workers (8 + 4 = 12), distinct from direct wrapper calls.
        with (
            patch.object(transfer_mod, "NixlTransferAgent", BindingsNixlTransferAgent),
            patch.dict(
                os.environ,
                {"TRTLLM_NIXL_KVCACHE_BACKEND": "UCX", "TRTLLM_NIXL_NUM_THREADS": "8"},
                clear=False,
            ),
        ):
            os.environ.pop("TRTLLM_NIXL_NUM_WORKERS", None)
            transfer_mod._create_nixl_agent("ucx_agent", rank=0, world_size=1, num_workers=4)
            self.assertEqual(base_config.call_args.kwargs["progress_thread_delay_us"], 2000)
            self.assertEqual(base_config.call_args.kwargs["num_workers"], 12)
            self.assertFalse(base_config.call_args.kwargs["enable_numa_affinity"])

        warnings: list[str] = []
        with (
            patch.object(transfer_mod, "NixlTransferAgent", BindingsNixlTransferAgent),
            patch.object(transfer_mod.logger, "warning", side_effect=warnings.append),
            patch.dict(
                os.environ,
                {"TRTLLM_NIXL_KVCACHE_BACKEND": "LIBFABRIC", "TRTLLM_NIXL_NUM_THREADS": "8"},
                clear=False,
            ),
        ):
            os.environ.pop("TRTLLM_NIXL_NUM_WORKERS", None)
            base_config.reset_mock()
            transfer_mod._create_nixl_agent("efa_default", rank=0, world_size=1)
            self.assertEqual(base_config.call_args.kwargs["progress_thread_delay_us"], 0)
            self.assertEqual(warnings, [])

            transfer_mod._create_nixl_agent(
                "efa_explicit", rank=0, world_size=1, progress_thread_delay_us=2000
            )
            self.assertEqual(base_config.call_args.kwargs["progress_thread_delay_us"], 2000)
            self.assertTrue(any("LIBFABRIC" in msg for msg in warnings))


if __name__ == "__main__":
    pytest.main()
