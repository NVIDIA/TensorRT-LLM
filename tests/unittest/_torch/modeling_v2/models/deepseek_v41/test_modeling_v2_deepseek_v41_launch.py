# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 multi-rank launch paths, timeouts and peer memory requirements."""

import re
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock

import pytest

__extra_import_path__ = [".", "~/tests/integration"]
import _v41_launch  # noqa: E402

pytestmark = pytest.mark.cpu_only

_HERE = Path(__file__).resolve().parent
_INNER_PYTEST_TIMEOUT_S = 2400  # tests/integration/defs/test_unittests.py


def _origin(path):
    return lambda name: NS(origin=str(path))


def test_an_installed_wheel_keeps_the_checkout_off_the_path(monkeypatch, tmp_path):
    monkeypatch.setenv("PYTHONPATH", "/somewhere")
    monkeypatch.setattr(
        _v41_launch.importlib.util,
        "find_spec",
        _origin(tmp_path / "site" / "tensorrt_llm" / "__init__.py"),
    )
    assert _v41_launch.rank_env("0,1")["PYTHONPATH"] == "/somewhere"


@pytest.mark.parametrize(
    "launcher, entry",
    [
        (
            "ops/moe/_cute_dsl_megamoe_nvfp4_op_matrix.py",
            "ops/moe/test_modeling_v2_cute_dsl_megamoe_nvfp4.py",
        ),
        ("ops/moe/_moe_a2a_op_matrix.py", "ops/moe/test_modeling_v2_moe_a2a.py"),
        ("ops/moe/_moe_a2a_vs_stock.py", "ops/moe/test_modeling_v2_moe_a2a_vs_stock.py"),
        (
            "_megamoe_target_layer_matrix.py",
            "flash_nvfp4__sm_103__dep/test_modeling_v2_dep_megamoe_target_layer.py",
        ),
        ("_megamoe_placement_invariance.py", None),
    ],
)
def test_deadlines_end_before_the_ci_timeouts(launcher, entry):
    deadline = _v41_launch.launcher_deadline(_HERE / launcher) + _v41_launch.GRACE_S
    assert deadline < _INNER_PYTEST_TIMEOUT_S
    if entry is None:
        return
    # the test-db entries that run it (TIMEOUT in minutes; anchor to the YAML item so --ignore=...
    # flags do not match)
    lists = (_v41_launch.REPO_ROOT / "tests/integration/test_lists/test-db").glob("*.yml")
    pattern = (
        r"(?m)^\s*-\s+unittest/_torch/modeling_v2/models/deepseek_v41/"
        rf"{re.escape(entry)} TIMEOUT \((\d+)\)"
    )
    minutes = [int(m) for p in lists for m in re.findall(pattern, p.read_text())]
    assert minutes and all(deadline < m * 60 for m in minutes), (launcher, minutes)


@pytest.mark.parametrize(
    "launcher, devices, extra_env",
    [
        ("ops/moe/_cute_dsl_megamoe_nvfp4_op_matrix.py", "0,1,2,3", {}),
        ("ops/moe/_moe_a2a_op_matrix.py", "0,1", {}),
        ("ops/moe/_moe_a2a_vs_stock.py", "0,1", {}),
        ("_megamoe_target_layer_matrix.py", "0,1,2,3", {"TARGET": "dep"}),
        ("_megamoe_placement_invariance.py", "0,1,2,3", {"TARGET": "dep"}),
    ],
)
def test_mpirun_launchers_allow_root_containers(monkeypatch, launcher, devices, extra_env):
    """CI containers run as root; every standalone mpirun launcher must pass --allow-run-as-root before Python."""
    import importlib.util
    import subprocess
    import sys

    import torch

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", devices)
    for key, value in extra_env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    seen = []

    class _Done:
        pid = 1

        def wait(self, timeout=None):
            return 0

    def fake_popen(cmd, *args, **kwargs):
        seen.append(list(cmd))
        return _Done()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    path = _HERE / launcher
    spec = importlib.util.spec_from_file_location(f"_launch_check_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    mod._spawn_ranks()
    assert len(seen) == 1, seen
    cmd = seen[0]
    assert cmd[0] == "mpirun", cmd
    assert "--allow-run-as-root" in cmd, f"{launcher} omits --allow-run-as-root: {cmd}"
    assert cmd.index("--allow-run-as-root") < cmd.index(sys.executable), cmd


def test_moe_a2a_worker_adds_modeling_v2_root_for_fp4_helpers():
    """`_add_moe_test_helper_paths` makes `_precision` and `_validating` importable in an isolated worker process."""
    import subprocess
    import sys

    launcher = _HERE / "ops/moe/_moe_a2a_op_matrix.py"
    code = (
        "import importlib.util, sys, types; "
        "t = types.ModuleType('torch'); t.Generator = t.Tensor = object; sys.modules['torch'] = t; "
        f"spec = importlib.util.spec_from_file_location('_m', {str(launcher)!r}); "
        "mod = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(mod); "
        "mod._add_moe_test_helper_paths(); "
        "assert importlib.util.find_spec('_precision') is not None; "
        "assert importlib.util.find_spec('_validating') is not None; "
        "assert importlib.util.find_spec('_fp4_moe_test_utils') is not None"
    )
    done = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize(
    "world,local,gpu,fabric,skip",
    [
        (8, 4, "NVIDIA B300 SXM6 AC", False, True),
        (32, 8, "NVIDIA B300 SXM6 AC", False, True),
        (8, 8, "NVIDIA B300 SXM6 AC", False, False),
        (8, 8, "NVIDIA B300 SXM6 AC", True, False),
        (8, 4, "NVIDIA GB300", True, False),
        (32, 4, "NVIDIA GB300", True, False),
    ],
)
@pytest.mark.parametrize("images", [False, True], ids=["gsm8k", "mmmu"])
def test_accuracy_worker_placement(monkeypatch, tmp_path, world, local, gpu, fabric, skip, images):
    monkeypatch.setenv("LLM_MODELS_ROOT", str(tmp_path))
    from defs.accuracy.modeling_v2.deepseek_v41 import _common

    from tensorrt_llm.executor import mpi_session, utils

    placement = [
        ((f"container-{rank}", f"host-{rank // local}"), gpu, fabric) for rank in range(world)
    ]
    session = Mock()
    session.submit_sync.return_value = placement
    create_session = Mock(return_value=session)
    monkeypatch.setattr(utils, "get_spawn_proxy_process_env", lambda: True)
    monkeypatch.setattr(mpi_session, "get_mpi_world_size", lambda: world)
    monkeypatch.setattr(utils, "create_mpi_comm_session", create_session)
    engine = MagicMock()
    monkeypatch.setattr(_common, "LLM", engine)

    gate = _common._DeepseekV41Gate()

    def run():
        if images:
            gate._mmmu(tensor_parallel_size=world)
        else:
            with gate._llm(tensor_parallel_size=world):
                pass

    if skip:
        with pytest.raises(pytest.skip.Exception, match="Cross-host HGX B300"):
            run()
        engine.assert_not_called()
    else:
        monkeypatch.setattr(_common, "MMMU", MagicMock(MAX_INPUT_LEN=4096, MAX_OUTPUT_LEN=64))
        run()
        kwargs = engine.call_args.kwargs
        assert kwargs["modeling_v2"] == "require"
        if images:
            assert kwargs["custom_tokenizer"] == "deepseek_v41"
            assert "disable_mm_encoder" not in kwargs
        else:
            assert kwargs["disable_mm_encoder"] is True
    create_session.assert_called_once_with(world)
    session.submit_sync.assert_called_once()


@pytest.mark.parametrize(
    "domains,skip,error",
    [
        pytest.param([(b"rack-a", 0)] * 8, False, None, id="same-domain"),
        pytest.param([(b"rack-a", 0)] * 4 + [(b"rack-b", 0)] * 4, True, None, id="different-uuid"),
        pytest.param(
            [(b"rack-a", 0)] * 4 + [(b"rack-a", 1)] * 4, True, None, id="different-clique"
        ),
        pytest.param(
            [(b"rack-a", 0)] * 7, False, "Expected 8 worker fabric domains, got 7", id="incomplete"
        ),
        pytest.param(
            RuntimeError("worker NVML query failed"),
            False,
            "worker NVML query failed",
            id="query-error",
        ),
    ],
)
def test_cross_host_b300_fabric_domains(monkeypatch, domains, skip, error):
    from defs.accuracy.modeling_v2._peer_memory import skip_unsupported_peer_placement

    from tensorrt_llm.executor import mpi_session, utils

    # Each host supports fabric handles, even when its NVLink domain is local.
    workers = [((host, host), "NVIDIA B300 SXM6 AC", True) for host in ("a", "b") for _ in range(4)]
    responses = iter((workers, domains))
    session = Mock()
    session.submit_sync.side_effect = lambda probe: next(responses)
    monkeypatch.setattr(utils, "get_spawn_proxy_process_env", lambda: True)
    monkeypatch.setattr(mpi_session, "get_mpi_world_size", lambda: 8)
    monkeypatch.setattr(utils, "create_mpi_comm_session", lambda world: session)
    if error is not None:
        with pytest.raises(RuntimeError, match=error):
            skip_unsupported_peer_placement(8, "DeepSeek-V4.1")
    elif skip:
        with pytest.raises(pytest.skip.Exception, match="NVLink domains"):
            skip_unsupported_peer_placement(8, "DeepSeek-V4.1")
    else:
        skip_unsupported_peer_placement(8, "DeepSeek-V4.1")


@pytest.mark.parametrize(
    "world,local,visible,fabric,reason",
    [
        (8, 8, 8, False, None),
        (8, 4, 8, False, "CUDA IPC"),
        (8, 4, 4, False, "fabric"),
        (32, 8, 8, False, "fabric"),
        (8, 4, 4, True, None),
        (32, 4, 4, True, None),
    ],
)
def test_peer_memory_uses_worker_hosts(monkeypatch, world, local, visible, fabric, reason):
    import torch
    from cuda.bindings import driver as cuda

    from tensorrt_llm._torch.distributed import peer_buffers
    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
    from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41 import limits

    monkeypatch.setattr(limits, "_no_mnnvl", lambda: False)
    mapping = NS(
        enable_attention_dp=True, gpus_per_node=visible, is_multi_node=lambda: world > visible
    )
    config = NS(mapping=mapping, moe_backend="TRTLLM")
    dist = Mock()
    dist.tp_allgather.side_effect = lambda value, **kw: [
        ((f"rank-{rank}", f"node-{rank // local}"), *value[1:]) for rank in range(world)
    ]
    monkeypatch.setattr(Distributed, "get", lambda mapping: dist)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(peer_buffers, "device_supports_fabric", lambda device: fabric)
    handles = cuda.CUmemAllocationHandleType
    allocation = NS(requestedHandleTypes=handles.CU_MEM_HANDLE_TYPE_FABRIC)
    monkeypatch.setattr(MnnvlMemory, "get_allocation_prop", lambda dev: allocation)

    if reason:
        with pytest.raises(NoTarget, match=reason):
            limits.require_peer_memory(config)
    else:
        limits.require_peer_memory(config)
    if world == local:
        # Attention TP can use CUDA IPC within one host without MNNVL.
        mapping.enable_attention_dp = False
        monkeypatch.setattr(limits, "_no_mnnvl", lambda: True)
        limits.require_peer_memory(config)
    if world > local and world <= visible:
        # Modeling V1 would try the same cross-host IPC open on the attention-TP path.
        mapping.enable_attention_dp = False
        with pytest.raises(RuntimeError, match="gpus_per_node=8"):
            limits.require_peer_memory(config)
    if mapping.is_multi_node():
        # Cross-host attention TP needs MNNVL even on a fabric-capable GPU.
        with monkeypatch.context() as mp:
            mp.setattr(mapping, "enable_attention_dp", False)
            mp.setattr(limits, "_no_mnnvl", lambda: True)
            with pytest.raises(NoTarget, match="MNNVL"):
                limits.require_peer_memory(config)
    if fabric:
        # On x86, the one-sided all-to-all uses POSIX FDs even on a fabric-capable GPU.
        allocation.requestedHandleTypes = handles.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
        with pytest.raises(NoTarget, match="POSIX"):
            limits.require_peer_memory(config)
        config.moe_backend = "MEGAMOE_CUTEDSL"
        limits.require_peer_memory(config)


def test_peer_memory_reports_remote_probe_failure(monkeypatch):
    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41 import limits

    monkeypatch.setattr(limits, "_no_mnnvl", lambda: False)
    # A peer query failed. All ranks must surface that error before considering a fallback.
    dist = Mock()
    dist.tp_allgather.return_value = [
        (("a", "host-a"), False, "no fabric", None, None),
        (("b", "host-b"), False, None, None, "CUDA error"),
    ]
    monkeypatch.setattr(Distributed, "get", lambda mapping: dist)
    mapping = NS(enable_attention_dp=True, gpus_per_node=2, is_multi_node=lambda: False)
    with pytest.raises(RuntimeError, match="rank 1.*CUDA error"):
        limits.require_peer_memory(NS(mapping=mapping))


@pytest.mark.parametrize(
    "target,world,attention_dp,moe_tp",
    [
        ("dep2", 2, True, 1),
        ("dep", 8, True, 1),
        ("tep8", 8, False, 4),
        ("default", 4, True, 1),
        ("default", 8, False, 1),
    ],
)
def test_mnnvl_probe_is_deferred_only_at_construction(
    monkeypatch, tmp_path, target, world, attention_dp, moe_tp
):
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41 import limits

    mapping = NS(
        world_size=world,
        tp_size=world,
        pp_size=1,
        cp_size=1,
        moe_tp_size=moe_tp,
        moe_ep_size=world // moe_tp,
        enable_attention_dp=attention_dp,
        gpus_per_node=4,
    )
    config = NS(
        mapping=mapping,
        pretrained_config=NS(_name_or_path=str(tmp_path), candidate_source_layer_id=2),
    )
    llm_args = NS(kv_cache_config=NS(tokens_per_block=limits.TOKENS_PER_BLOCK))
    refused = getattr(limits, f"{target}_refused")
    probe = Mock(return_value=True)
    monkeypatch.setattr(limits, "_no_mnnvl", probe)

    # Direct construction must let the affected worker enter the collective.
    assert not any("MNNVL" in reason for reason in refused(config))
    probe.assert_not_called()
    # Routing already agrees on refusals across ranks.
    assert any("MNNVL" in reason for reason in refused(config, llm_args))


@pytest.mark.parametrize("probe_error", [False, True])
def test_peer_memory_agrees_on_mnnvl_before_single_host_return(monkeypatch, probe_error):
    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41 import limits

    mapping = NS(enable_attention_dp=True, gpus_per_node=2, is_multi_node=lambda: False)
    config = NS(mapping=mapping)
    dist = Mock()
    monkeypatch.setattr(Distributed, "get", lambda mapping: dist)
    monkeypatch.setattr(limits, "_no_mnnvl", lambda: False)
    dist.tp_allgather.side_effect = lambda value, **kw: [value, value]
    limits.require_peer_memory(config)
    healthy = dist.tp_allgather.call_args.args[0]

    probe = Mock(return_value=True, side_effect=OSError("probe failed") if probe_error else None)
    monkeypatch.setattr(limits, "_no_mnnvl", probe)
    dist.tp_allgather.side_effect = lambda value, **kw: [healthy, value]
    exc, message = (RuntimeError, "probe failed") if probe_error else (NoTarget, "MNNVL")
    with pytest.raises(exc, match=rf"[Rr]ank 1.*{message}") as failure:
        limits.require_peer_memory(config)
    affected = dist.tp_allgather.call_args.args[0]

    # The healthy peer must see the same refusal, even when both GPUs are on one host.
    monkeypatch.setattr(limits, "_no_mnnvl", lambda: False)
    dist.tp_allgather.side_effect = lambda value, **kw: [value, affected]
    with pytest.raises(exc) as other:
        limits.require_peer_memory(config)
    assert str(other.value) == str(failure.value)
