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
"""Unit tests for the pool lifecycle `trtllm-serve` owns.

Three seams: the signal that ends `mooncake_master` or `mooncake_donor`, which
has to release what the command holds before the telemetry boundary reports
it; the provisioning a server is wrapped in, which has to leave an externally
managed pool in charge and hand its ranks the RDMA devices the deployment
pinned; and the donor's reading of the pool it lends to.

Runs without a Mooncake installation and without a GPU. The master process the
command holds is a context manager that records its own release, and the signal
under test arrives from the poll before the command's idle wait, the point at
which everything it holds is held. The Mooncake binding, where a test opens a
store, records the setup it was given.
"""

import contextlib
import json
import os
import signal
import sys
import threading
import time
import types
from types import SimpleNamespace

import click
import pytest

from tensorrt_llm._torch.pyexecutor.connectors import mooncake_store
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import donor as donor_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import ledger as ledger_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import master as master_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import validation as validation_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.config import CONFIG_PATH_ENV
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.ledger import (
    DONOR_ROLE,
    SegmentRecord,
    read_segments,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.master import provision_pool
from tensorrt_llm._torch.pyexecutor.store_host_donor import NODE_LOCK_DIR_ENV
from tensorrt_llm.commands import _telemetry
from tensorrt_llm.commands import mooncake as mooncake_commands
from tensorrt_llm.llmapi.llm_args import MooncakeStoreConfig
from tensorrt_llm.usage.config import UsageContext

pytestmark = pytest.mark.cpu_only

HANDLED_SIGNALS = [signal.SIGINT, signal.SIGTERM]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    """No ambient pool config: these tests set what they mean to test.

    A donor takes its node lock in a directory the deployment shares; here,
    one private to the test.
    """
    monkeypatch.delenv(CONFIG_PATH_ENV, raising=False)
    locks = tmp_path / "donor-locks"
    locks.mkdir(mode=0o700)
    monkeypatch.setenv(NODE_LOCK_DIR_ENV, str(locks))


@pytest.fixture(autouse=True)
def restore_signal_handlers():
    """The command installs handlers process-wide, so put pytest's back."""
    installed = {number: signal.getsignal(number) for number in HANDLED_SIGNALS}
    yield
    for number, handler in installed.items():
        signal.signal(number, handler)


@pytest.fixture(autouse=True)
def terminal_outcomes(monkeypatch):
    """Collect what the shared boundary reports, without a usage session.

    Autouse because a command reaching the real session would apply this
    process's opt-out for the rest of the run.
    """
    outcomes = []
    monkeypatch.setattr(
        _telemetry.usage, "report_exit", lambda outcome, **_kwargs: outcomes.append(outcome)
    )
    monkeypatch.setattr(_telemetry.usage, "apply_usage_session_config", lambda *a, **k: True)
    monkeypatch.setattr(_telemetry.usage, "set_lifecycle_phase", lambda *a, **k: None)
    monkeypatch.setattr(_telemetry.usage, "get_observed_signal", lambda: 0)
    monkeypatch.setattr(_telemetry.usage, "record_observed_signal", lambda *a, **k: None)
    return outcomes


class IdleMaster:
    """A master that stays alive, with a hook for the first time it is polled.

    The command idles between polls, so a test interrupts it from the poll that
    precedes one.
    """

    def __init__(self, address: str, log_path: str):
        self.address = address
        self.log_path = log_path
        self.on_poll = None
        self.process = SimpleNamespace(poll=self._poll)

    def _poll(self):
        if self.on_poll is not None:
            hook, self.on_poll = self.on_poll, None
            hook()
        # Alive, so the command idles rather than reporting a dead master.
        return None


class Resource:
    """Stands in for the master process the command holds.

    Records its release, so a test can tell a signal that unwound the command
    from one that ended it with the `finally` never reached.
    """

    def __init__(self, held):
        self.held = held
        self.released = False
        #: `None` until the resource is taken, which distinguishes a command
        #: that gave up beforehand from one that took it.
        self.taken_with = None
        self.taken_kwargs = None

    @contextlib.contextmanager
    def holding(self, *args, **kwargs):
        self.taken_with = args
        self.taken_kwargs = kwargs
        try:
            yield self.held
        finally:
            self.released = True


class CommandUnderTest:
    """One command, its stubbed resource, and the arguments that reach it."""

    def __init__(self, resource: Resource, args: list[str]):
        self.resource = resource
        self.args = args

    def run(self, *extra_args: str) -> None:
        group = _telemetry.TelemetryGroup(
            name="trtllm-serve",
            telemetry_usage_context=UsageContext.CLI_SERVE,
            telemetry_component="server",
            commands={
                "mooncake_master": mooncake_commands.mooncake_master,
                "mooncake_donor": mooncake_commands.mooncake_donor,
                "mooncake_pool_report": mooncake_commands.mooncake_pool_report,
            },
        )
        group.main(
            args=[*self.args, *extra_args],
            prog_name="trtllm-serve",
            standalone_mode=False,
        )


@pytest.fixture
def master(monkeypatch, tmp_path) -> CommandUnderTest:
    resource = Resource(
        IdleMaster(address="127.0.0.1:50051", log_path=str(tmp_path / "master.log"))
    )
    monkeypatch.setattr(mooncake_store, "running_master", resource.holding)
    return CommandUnderTest(resource, ["mooncake_master", "--run_dir", str(tmp_path)])


def signal_on_idle(command: CommandUnderTest, number: int, on_idle=None) -> None:
    """Deliver `number` to this process the first time the command idles.

    The handler runs at the next bytecode boundary in the main thread, so the
    command's own wait is what gives the interpreter one. `on_idle` runs just
    before, which is the only point at which the command's resources are all
    held, so anything released on the way out has to be observed from there.
    """

    def interrupt():
        if on_idle is not None:
            on_idle()
        os.kill(os.getpid(), number)

    command.resource.held.on_poll = interrupt


@pytest.mark.parametrize("number", HANDLED_SIGNALS)
def test_a_signal_is_reported_once_and_still_releases_what_was_held(
    terminal_outcomes, master, number
):
    """The signal reaches the boundary, and the resource is still given up.

    A command that returned normally instead would be reported as a clean exit
    before any model was loaded, and one whose handler took a lock would
    deadlock against the wait it interrupted and report nothing at all.
    """
    signal_on_idle(master, number)

    with pytest.raises(_telemetry.SignalExit) as stopped:
        master.run()

    assert stopped.value.signal_number == number
    assert master.resource.released

    assert len(terminal_outcomes) == 1
    outcome = terminal_outcomes[0]
    assert outcome.termination_kind == "signal"
    assert outcome.signal_number == number
    assert outcome.exit_code == 128 + number


def test_the_signal_is_reported_only_after_the_master_is_reaped(master):
    """Reporting from the handler would leave the child unreaped.

    The release is in a `finally`, so the exit has to come from after the
    context manager rather than from inside the handler that observed it.
    """
    released_when_signalled = []
    signal_on_idle(
        master,
        signal.SIGTERM,
        on_idle=lambda: released_when_signalled.append(master.resource.released),
    )

    with pytest.raises(_telemetry.SignalExit):
        master.run()

    assert released_when_signalled == [False]
    assert master.resource.released


def test_the_opt_out_the_group_documents_is_accepted(master):
    """Without the option Click rejects the flag as a usage error instead.

    One form is enough: both come from the same paired declaration.
    """
    signal_on_idle(master, signal.SIGTERM)

    with pytest.raises(_telemetry.SignalExit):
        master.run("--no-telemetry")

    assert master.resource.released


def test_the_master_options_reach_the_binary_after_the_environment(master):
    """Each option becomes its master flag; --master_arg comes last, so it wins."""
    signal_on_idle(master, signal.SIGTERM)

    with pytest.raises(_telemetry.SignalExit):
        master.run(
            "--eviction_high_watermark_ratio",
            "0.99",
            "--default_kv_lease_ttl",
            "60000",
            "--allocation_strategy",
            "random",
            "--master_arg=--eviction_ratio=0.01",
        )

    assert master.resource.taken_kwargs["extra_args"] == [
        "--eviction_high_watermark_ratio=0.99",
        "--tenant_eviction_high_watermark_ratio=0.99",
        "--default_kv_lease_ttl=60000",
        "--allocation_strategy=random",
        "--eviction_ratio=0.01",
    ]


@pytest.mark.parametrize(
    "option",
    [
        ("--eviction_high_watermark_ratio", "0"),
        ("--eviction_high_watermark_ratio", "1.5"),
        ("--eviction_high_watermark_ratio", "nan"),
        ("--default_kv_lease_ttl", "0"),
        ("--allocation_strategy", "unknown"),
    ],
)
def test_an_invalid_master_option_starts_no_master(master, option):
    with pytest.raises(click.UsageError):
        master.run(*option)
    assert master.resource.taken_with is None


def test_the_launched_master_gets_the_environment_flags_then_the_given_ones(monkeypatch, tmp_path):
    launched = []

    class Process:
        pid = 1

        def __init__(self, command, **_kwargs):
            launched.append(command)

        def poll(self):
            return None

    monkeypatch.setenv(
        master_module.MASTER_ARGS_ENV, "--eviction_ratio=0.02 --default_kv_lease_ttl=60000"
    )
    monkeypatch.setattr(master_module.shutil, "which", lambda binary: f"/opt/bin/{binary}")
    monkeypatch.setattr(master_module.subprocess, "Popen", Process)
    monkeypatch.setattr(master_module, "_wait_until_accepting", lambda *a, **k: 0.0)

    master_module._launch_master(str(tmp_path), extra_args=["--eviction_ratio=0.01"])

    (command,) = launched
    assert command[0] == "/opt/bin/mooncake_master"
    assert command[-3:] == [
        "--eviction_ratio=0.02",
        "--default_kv_lease_ttl=60000",
        "--eviction_ratio=0.01",
    ]


def test_an_old_master_gets_no_tenant_watermark(monkeypatch, tmp_path):
    args = ["--eviction_high_watermark_ratio=0.8", "--tenant_eviction_high_watermark_ratio=0.8"]
    old = "    -eviction_high_watermark_ratio (...) type: double default: 0.95\n"
    new = old + "    -tenant_eviction_high_watermark_ratio (...) type: double\n"
    assert master_module.supported_master_args("m", args, old) == args[:1]
    assert master_module.supported_master_args("m", args, new) == args
    # Help that cannot be read changes nothing.
    assert master_module.supported_master_args("m", args, "") == args

    # The launched argv of an old master (v0.3.7.post2 knows no tenant flag).
    launched = []

    class Process:
        pid = 1

        def __init__(self, command, **_kwargs):
            launched.append(command)

        def poll(self):
            return None

    monkeypatch.delenv(master_module.MASTER_ARGS_ENV, raising=False)
    monkeypatch.setattr(master_module.shutil, "which", lambda binary: f"/opt/bin/{binary}")
    monkeypatch.setattr(master_module.subprocess, "Popen", Process)
    monkeypatch.setattr(master_module, "_wait_until_accepting", lambda *a, **k: 0.0)
    monkeypatch.setattr(master_module, "_master_help", lambda binary: old)
    master_module._launch_master(str(tmp_path), extra_args=args)
    (command,) = launched
    assert command[-1] == "--eviction_high_watermark_ratio=0.8"
    assert not any("tenant" in arg for arg in command)
    # The binary is asked only when an optional flag is passed.
    monkeypatch.setattr(master_module, "_master_help", lambda binary: pytest.fail("asked"))
    assert master_module.supported_master_args("m", args[:1]) == args[:1]


def test_an_old_master_refuses_an_allocation_strategy_before_launch():
    # v0.3.7.post2 lists no --allocation_strategy and would exit on it.
    old = "    -eviction_high_watermark_ratio (...) type: double default: 0.95\n"
    new = old + "    -allocation_strategy (...) type: string\n"
    args = ["--allocation_strategy=random"]
    with pytest.raises(ValueError, match="has no --allocation_strategy"):
        master_module.supported_master_args("m", args, old)
    assert master_module.supported_master_args("m", args, new) == args
    assert master_module.supported_master_args("m", args, "") == args


@pytest.mark.parametrize(
    "flag",
    ["--port=1", "--rpc_port=1", "-metrics_port=1", "eviction_ratio=0.1", "--flagfile=f", "--v"],
)
def test_a_pass_through_flag_cannot_move_a_published_port_or_be_bare(monkeypatch, flag):
    monkeypatch.delenv(master_module.MASTER_ARGS_ENV, raising=False)
    with pytest.raises(ValueError):
        master_module.master_extra_args([flag])


def test_the_published_eviction_ratio_is_the_one_the_master_runs_with(monkeypatch, tmp_path):
    """The master takes the last --eviction_ratio, so the manifest must too."""
    monkeypatch.setenv(master_module.MASTER_ARGS_ENV, "--eviction_ratio=0.2")
    args = master_module.master_extra_args(["--default_kv_lease_ttl=60000"])
    assert master_module.effective_eviction_ratio(0.05, args) == 0.2
    args = master_module.master_extra_args(["--eviction_ratio=0.1"])
    assert master_module.effective_eviction_ratio(0.05, args) == 0.1
    assert master_module.effective_eviction_ratio(0.05, []) == 0.05
    # A ratio the manifest cannot state is refused (before any launch).
    for ratio in ("0x1p-4", "nan", "inf", "1e309"):
        with pytest.raises(ValueError, match="decimal number"):
            master_module.effective_eviction_ratio(0.05, [f"--eviction_ratio={ratio}"])
    # The manifest the running master publishes states that ratio.
    monkeypatch.setattr(
        master_module,
        "_launch_master",
        lambda _run_dir, **_kwargs: SimpleNamespace(address="10.0.0.7:50051", stop=lambda: None),
    )
    pool = tmp_path / "pool.json"
    with master_module.running_master(
        str(tmp_path / "run"),
        pool_file=str(pool),
        eviction_ratio=0.05,
        extra_args=["--eviction_ratio=0.1"],
    ):
        assert json.loads(pool.read_text())["eviction_ratio"] == 0.1


def test_a_signal_right_after_publication_still_removes_the_ready_file(monkeypatch, tmp_path):
    path = tmp_path / "ready"
    replace = os.replace

    def replace_then_signal(source, target):
        replace(source, target)
        raise _telemetry.SignalExit(signal.SIGTERM)

    monkeypatch.setattr(mooncake_commands.os, "replace", replace_then_signal)
    with pytest.raises(_telemetry.SignalExit):
        with mooncake_commands._announced(str(path), "host 1\n"):
            pass
    assert not path.exists()


def test_the_pool_report_accepts_the_same_opt_out(monkeypatch, tmp_path):
    """It sits in the same group, so it has to offer the same flag."""
    monkeypatch.setattr(mooncake_store, "format_pool_report", lambda *_args: "no segments")

    command = CommandUnderTest(Resource(None), ["mooncake_pool_report", "--run_dir", str(tmp_path)])
    command.run("--no-telemetry")


def test_an_inherited_config_is_left_in_charge(monkeypatch, tmp_path):
    """`MOONCAKE_CONFIG_PATH` names a pool the deployment provisioned itself.

    Nothing is rendered over it, and the settings its ranks then join as are
    restated by `settings.apply_effective_settings`.
    """
    inherited = tmp_path / "external.json"
    inherited.write_text(json.dumps({"master_server_address": "10.0.0.7:50051"}))
    monkeypatch.setenv(CONFIG_PATH_ENV, str(inherited))

    pool = MooncakeStoreConfig(pool="file:///shared/pool.json", model_key="our-checkpoint")
    with provision_pool(pool) as rendered:
        assert rendered is None
    assert os.environ[CONFIG_PATH_ENV] == str(inherited)


@pytest.fixture
def mooncake_binding(monkeypatch):
    """The Mooncake Python binding, replaced by one that records each store opened."""
    opened = []

    class DistributedStore:
        def __init__(self):
            self.setup_args = None
            self.closed = False
            opened.append(self)

        def setup(self, *args):
            self.setup_args = args
            return 0

        def close(self):
            self.closed = True

    package = types.ModuleType("mooncake")
    store_module = types.ModuleType("mooncake.store")
    vars(store_module)["MooncakeDistributedStore"] = DistributedStore
    vars(package)["store"] = store_module
    monkeypatch.setitem(sys.modules, "mooncake", package)
    monkeypatch.setitem(sys.modules, "mooncake.store", store_module)
    return opened


@pytest.fixture
def answering_master(monkeypatch):
    """A master already up, on a host where InfiniBand detection finds one device."""
    monkeypatch.setattr(master_module, "wait_for_master", lambda *_args, **_kwargs: 0.0)
    monkeypatch.setattr(master_module, "_highest_rate_ib_devices", lambda *_args: ["mlx5_4"])


@pytest.fixture
def ample_host_memory(monkeypatch):
    """A node with far more available memory than any donation here asks for."""
    monkeypatch.setattr(validation_module, "_available_host_memory", lambda: 1 << 50)
    monkeypatch.setattr(validation_module, "_cgroup_room", lambda: None)


@pytest.fixture
def pool_manifest(tmp_path, monkeypatch, answering_master):
    """A manifest naming a master that answers at once, as `mooncake_master` writes it."""
    monkeypatch.setattr(donor_module, "wait_for_master", lambda *_args, **_kwargs: 0.0)
    path = tmp_path / "pool.json"
    path.write_text(
        json.dumps(
            {
                "master_server_address": "10.0.0.7:50051",
                "metadata_server": "P2PHANDSHAKE",
                "protocol": "rdma",
                "namespace": "trtllm",
            }
        )
    )
    return path


def run_donor(monkeypatch, *args, on_idle=None):
    """Run `mooncake_donor` until its first idle wait, then stop it with SIGTERM.

    `on_idle` runs just before the signal, when everything the command holds
    is held.
    """

    def idle(_seconds):
        if on_idle is not None:
            on_idle()
        os.kill(os.getpid(), signal.SIGTERM)

    monkeypatch.setattr(time, "sleep", idle)
    with pytest.raises(_telemetry.SignalExit):
        CommandUnderTest(Resource(None), ["mooncake_donor", *args]).run()


def test_the_donor_lends_a_segment_to_the_pool_its_manifest_names(
    tmp_path, monkeypatch, pool_manifest, mooncake_binding, ample_host_memory
):
    ready = tmp_path / "donor.ready"
    # Left by a killed donor: gone before this one waits for the master.
    ready.write_text("10.0.0.9 1\n")
    seen = []
    monkeypatch.setattr(
        donor_module, "wait_for_master", lambda *_a, **_k: seen.append(ready.exists()) or 0.0
    )
    run_dir = tmp_path / "run" / "donor-gen0"
    held = []
    run_donor(
        monkeypatch,
        "--pool_file",
        str(pool_manifest),
        "--segment_size",
        "2GiB",
        "--device_name",
        "mlx5_0,mlx5_2",
        "--local_hostname",
        "10.0.0.9",
        "--ready_file",
        str(ready),
        "--run_dir",
        str(run_dir),
        on_idle=lambda: held.append((ready.read_text(), mooncake_binding[0].closed)),
    )

    (store,) = mooncake_binding
    assert store.setup_args == (
        "10.0.0.9",
        "P2PHANDSHAKE",
        2 * 1024**3,
        donor_module.DEFAULT_DONOR_LOCAL_BUFFER_SIZE,
        "rdma",
        "mlx5_0,mlx5_2",
        "10.0.0.7:50051",
    )
    # Announced while mounted, and neither left behind once stopped.
    assert seen == [False]
    assert held == [(f"10.0.0.9 {2 * 1024**3}\n", False)]
    assert store.closed
    assert not ready.exists()
    # Counted in the pool report as memory lent without traffic.
    (record,) = read_segments(str(tmp_path / "run"))
    assert (record.host, record.segment_size, record.role) == ("10.0.0.9", 2 * 1024**3, "donor")


def test_the_pool_report_counts_donors_apart_from_the_ranks():
    """A donor's larger segment neither counts as a rank nor breaks the ranks' uniformity."""
    ranks = [SegmentRecord("10.0.0.1", rank, 240 << 30, "both", "m") for rank in range(2)]
    donors = [SegmentRecord(f"10.0.0.{9 + i}", 0, 768 << 30, DONOR_ROLE, "") for i in range(2)]
    lines = ledger_module._capacity_lines(ranks + donors)
    assert "ranks         : 2 across 1 host(s)" in lines
    assert "donors        : 2 across 2 host(s)" in lines
    assert f"capacity      : {2 * 240 + 2 * 768:.1f} GiB" in lines
    assert "per rank      : 240.0 GiB, uniform" in lines
    # Donors alone leave no rank size to compare.
    assert not any(line.startswith("per rank") for line in ledger_module._capacity_lines(donors))


def test_the_donor_joins_a_bare_master_on_the_pool_defaults(
    monkeypatch, pool_manifest, mooncake_binding, ample_host_memory
):
    """Without a manifest the pool-wide settings are the defaults a server would take."""
    run_donor(
        monkeypatch,
        "--master_server_address",
        "10.0.0.7:50051",
        "--segment_size",
        str(1024**3),
        "--local_hostname",
        "10.0.0.9",
    )

    (store,) = mooncake_binding
    _host, metadata, segment, _buffer, protocol, devices, master = store.setup_args
    # The devices are detected, as a server's provisioning detects them.
    assert (metadata, segment, protocol, devices, master) == (
        "P2PHANDSHAKE",
        1024**3,
        "rdma",
        "mlx5_4",
        "10.0.0.7:50051",
    )
    assert store.closed


@pytest.mark.parametrize(
    "pool_args",
    [[], ["--pool_file", "pool.json", "--master_server_address", "10.0.0.7:50051"]],
)
def test_the_donor_needs_exactly_one_way_to_find_the_pool(mooncake_binding, pool_args):
    command = CommandUnderTest(
        Resource(None), ["mooncake_donor", "--segment_size", "1GiB", *pool_args]
    )
    with pytest.raises(click.UsageError, match="exactly one"):
        command.run()
    assert mooncake_binding == []


@pytest.mark.parametrize("size, complaint", [("2GB", "ambiguous"), ("0", "lends nothing")])
def test_the_donor_refuses_a_size_it_cannot_lend(mooncake_binding, size, complaint):
    command = CommandUnderTest(
        Resource(None),
        ["mooncake_donor", "--master_server_address", "10.0.0.7:50051", "--segment_size", size],
    )
    with pytest.raises(click.BadParameter, match=complaint):
        command.run()
    assert mooncake_binding == []


def test_the_donor_refuses_a_donation_the_node_cannot_back(
    tmp_path, monkeypatch, pool_manifest, mooncake_binding
):
    monkeypatch.setattr(validation_module, "_available_host_memory", lambda: 40 * 1024**3)
    monkeypatch.setattr(validation_module, "_cgroup_room", lambda: None)
    ready = tmp_path / "donor.ready"
    command = CommandUnderTest(
        Resource(None),
        [
            "mooncake_donor",
            "--pool_file",
            str(pool_manifest),
            "--segment_size",
            "64GiB",
            "--ready_file",
            str(ready),
        ],
    )
    with pytest.raises(ValueError, match="cannot back a 64.0 GiB donation"):
        command.run()
    # Refused before Mooncake allocated anything.
    assert mooncake_binding == []
    assert not ready.exists()


def test_the_donor_refuses_a_tcp_pool(
    monkeypatch, pool_manifest, mooncake_binding, ample_host_memory
):
    # A tcp segment is committed only when written, so no budget check could hold.
    manifest = json.loads(pool_manifest.read_text())
    pool_manifest.write_text(json.dumps(dict(manifest, protocol="tcp")))
    with pytest.raises(ValueError, match="rdma pool"):
        with donor_module.donate_segment(f"file://{pool_manifest}", 1024**3):
            pass
    assert mooncake_binding == []
    # Mooncake's discovery can also leave an rdma pool's segment on tcp.
    pool_manifest.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="--device_name"):
        with donor_module.donate_segment(
            f"file://{pool_manifest}", 1024**3, device_name="auto-discovery"
        ):
            pass
    for name in ("MC_MS_AUTO_DISC", "MC_FORCE_TCP"):
        with monkeypatch.context() as patch:
            patch.setenv(name, "1")
            with pytest.raises(ValueError, match=name):
                with donor_module.donate_segment(
                    f"file://{pool_manifest}", 1024**3, device_name="mlx5_0"
                ):
                    pass
    assert mooncake_binding == []


def test_the_donor_refuses_the_egm_store(pool_manifest, mooncake_binding, ample_host_memory):
    # Its RDMA segment would join a pool that speaks nvlink.
    manifest = json.loads(pool_manifest.read_text())
    pool_manifest.write_text(json.dumps(dict(manifest, protocol="nvlink")))
    with pytest.raises(ValueError, match="rdma pool"):
        with donor_module.donate_segment(f"file://{pool_manifest}", 1024**3):
            pass
    assert mooncake_binding == []


def test_the_donor_refuses_a_bare_master_whose_client_config_declares_nvlink(
    monkeypatch, tmp_path, pool_manifest, mooncake_binding, ample_host_memory
):
    # The bare address declares nothing, but the client config for the same
    # master says the pool speaks nvlink.
    address = json.loads(pool_manifest.read_text())["master_server_address"]
    client = tmp_path / "client.json"
    client.write_text(json.dumps({"master_server_address": address, "protocol": "nvlink"}))
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", str(client))
    with pytest.raises(ValueError, match="declares protocol 'nvlink'"):
        with donor_module.donate_segment(address, 1024**3):
            pass
    assert mooncake_binding == []


def test_a_donor_without_a_shared_lock_directory_is_refused(
    monkeypatch, pool_manifest, mooncake_binding, ample_host_memory
):
    # Donors in two containers with private /dev/shm would each lock their
    # own default file and count the same host memory: refused before setup.
    monkeypatch.delenv(NODE_LOCK_DIR_ENV)
    with pytest.raises(RuntimeError, match=NODE_LOCK_DIR_ENV):
        with donor_module.donate_segment(f"file://{pool_manifest}", 1024**3):
            pass
    command = CommandUnderTest(
        Resource(None),
        ["mooncake_donor", "--pool_file", str(pool_manifest), "--segment_size", "1GiB"],
    )
    with pytest.raises(click.UsageError, match=NODE_LOCK_DIR_ENV):
        command.run()
    assert mooncake_binding == []


def test_two_donors_on_a_node_never_count_the_same_room(
    tmp_path, monkeypatch, pool_manifest, mooncake_binding
):
    # Both donors open the lock in the directory the deployment shares
    # between them (clean_env), as two containers on one host would.
    gib = 1024**3
    available, room_checks = [100 * gib], []

    def read_available():
        room_checks.append(threading.current_thread().name)
        return available[0]

    monkeypatch.setattr(validation_module, "_available_host_memory", read_available)
    monkeypatch.setattr(validation_module, "_cgroup_room", lambda: None)
    second_attempted = threading.Event()

    def wait_for_master(*_args, **_kwargs):
        # Reached by each donor just before it takes the node lock.
        if threading.current_thread().name == "second":
            second_attempted.set()
        return 0.0

    monkeypatch.setattr(donor_module, "wait_for_master", wait_for_master)
    entered, release = threading.Event(), threading.Event()

    def setup(self, *args):
        self.setup_args = args
        entered.set()
        release.wait(30)
        # The registration pins the segment and the transfer buffer.
        available[0] -= args[2] + args[3]
        return 0

    def close(self):
        self.closed = True
        available[0] += self.setup_args[2] + self.setup_args[3]

    store_class = sys.modules["mooncake.store"].MooncakeDistributedStore
    monkeypatch.setattr(store_class, "setup", setup)
    monkeypatch.setattr(store_class, "close", close)
    outcome, second_done = {}, threading.Event()

    def donate(name):
        try:
            with donor_module.donate_segment(
                f"file://{pool_manifest}", 60 * gib, local_hostname="10.0.0.9"
            ):
                outcome[name] = "lent"
                # The first donation stays lent until the second attempt ends.
                if name == "first":
                    second_done.wait(30)
        except ValueError as error:
            outcome[name] = error
        finally:
            if name == "second":
                second_done.set()

    first = threading.Thread(target=donate, args=("first",), name="first", daemon=True)
    second = threading.Thread(target=donate, args=("second",), name="second", daemon=True)
    try:
        first.start()
        assert entered.wait(30)
        second.start()
        assert second_attempted.wait(30)
        # The second donor is at the lock while the first setup is paused:
        # it has neither checked the room nor opened a store.
        second.join(0.5)
        assert second.is_alive()
        assert room_checks == ["first"] and len(mooncake_binding) == 1
    finally:
        release.set()
        if second.ident is None:  # never started: do not hold the first donation
            second_done.set()
        first.join(30)
        second.join(30)
    # Rechecked while the first donation still holds its memory: the 40 GiB
    # left cannot back another 60 GiB.
    assert room_checks == ["first", "second"]
    assert outcome["first"] == "lent"
    assert "cannot back a 60.0 GiB donation" in str(outcome["second"])
    assert len(mooncake_binding) == 1


def test_a_failed_setup_lends_nothing(
    tmp_path, monkeypatch, pool_manifest, mooncake_binding, ample_host_memory
):
    store_class = sys.modules["mooncake.store"].MooncakeDistributedStore
    monkeypatch.setattr(store_class, "setup", lambda self, *args: -1)
    ready = tmp_path / "donor.ready"
    run_dir = tmp_path / "run" / "donor-gen0"
    command = CommandUnderTest(
        Resource(None),
        [
            "mooncake_donor",
            "--pool_file",
            str(pool_manifest),
            "--segment_size",
            "2GiB",
            "--ready_file",
            str(ready),
            "--run_dir",
            str(run_dir),
        ],
    )
    with pytest.raises(RuntimeError, match="setup failed with status -1"):
        command.run()
    (store,) = mooncake_binding
    assert store.closed
    assert not ready.exists()
    assert read_segments(str(tmp_path / "run")) == []


def test_a_container_limit_caps_the_donation_budget(monkeypatch):
    # Plenty free on the host, little left under the container's limit.
    monkeypatch.setattr(validation_module, "_available_host_memory", lambda: 900 * 1024**3)
    monkeypatch.setattr(validation_module, "_cgroup_room", lambda: 50 * 1024**3)
    with pytest.raises(ValueError, match="only 50.0 GiB is available"):
        validation_module.validate_donation_budget(64 * 1024**3, 64 * 1024**2)
    validation_module.validate_donation_budget(16 * 1024**3, 64 * 1024**2)


class RecordingLogger:
    def __init__(self):
        self.lines = []

    def warning(self, message):
        self.lines.append(("warning", message))

    def error(self, message):
        self.lines.append(("error", message))


def test_a_failed_close_is_not_reported_as_a_withdrawal(
    monkeypatch, pool_manifest, mooncake_binding, ample_host_memory
):
    store_class = sys.modules["mooncake.store"].MooncakeDistributedStore

    # The binding reports a failed close by its status, not by raising.
    monkeypatch.setattr(store_class, "close", lambda self: -1)
    log = RecordingLogger()
    monkeypatch.setattr(donor_module, "logger", log)
    with donor_module.donate_segment(f"file://{pool_manifest}", 1024**3, local_hostname="10.0.0.9"):
        pass
    assert not any("withdrew" in line for _, line in log.lines)
    assert any(level == "error" and "may still count" in line for level, line in log.lines)


def test_the_tightest_cgroup_room_wins(tmp_path):
    proc = tmp_path / "cgroup"
    proc.write_text("0::/job/step\n")
    root = tmp_path / "fs"
    gib = 1024**3
    # The step has the larger limit but the job, nearly full, has less room left.
    for rel, limit, current, file_pages, shmem in (
        ("job", 100 * gib, 90 * gib, 10 * gib, 0),
        ("job/step", 500 * gib, 20 * gib, 0, 0),
    ):
        directory = root / rel
        directory.mkdir(parents=True)
        (directory / "memory.max").write_text(f"{limit}\n")
        (directory / "memory.current").write_text(f"{current}\n")
        (directory / "memory.stat").write_text(f"file {file_pages}\nshmem {shmem}\n")
    # job: 100 - (90 - 10 + 0) = 20 GiB; step: 500 - 20 = 480 GiB.
    assert validation_module._cgroup_room(str(proc), str(root)) == 20 * gib
    (root / "job" / "memory.max").write_text("max\n")
    assert validation_module._cgroup_room(str(proc), str(root)) == 480 * gib
    # Without memory.stat no page cache is counted as reclaimable.
    step = root / "job" / "step"
    (step / "memory.stat").write_text(f"file {5 * gib}\nshmem 0\n")
    assert validation_module._cgroup_room(str(proc), str(root)) == 485 * gib
    (step / "memory.stat").unlink()
    assert validation_module._cgroup_room(str(proc), str(root)) == 480 * gib
    # A limit with unreadable usage still counts, as no room.
    (step / "memory.current").unlink()
    assert validation_module._cgroup_room(str(proc), str(root)) == 0
    assert validation_module._cgroup_room(str(tmp_path / "missing"), str(root)) is None


def test_the_donation_budget_keeps_the_reserve_and_counts_the_buffer():
    gib = 1024**3
    buffer = 64 * 1024**2
    available = 100 * gib
    exact = available - validation_module.NODE_BUDGET_RESERVE_BYTES - buffer
    validation_module.validate_donation_budget(exact, buffer, available_bytes=available)
    with pytest.raises(ValueError, match="cannot back"):
        validation_module.validate_donation_budget(exact + 1, buffer, available_bytes=available)
