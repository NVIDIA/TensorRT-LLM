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
"""The part of a Mooncake pool that is not any engine's to own.

A master runs per deployment rather than per engine, which is what lets several
servers share a pool and keeps the pool's own settings stated once. It
publishes them as a manifest that each server's
`kv_connector_config.mooncake_store.pool` names.

Capacity mostly needs no command: every rank that joins the pool lends the
memory its own config asks for. Servers that give it none (the store KV tier)
rely on `mooncake_provider`, which gives the pool host memory. `mooncake_donor`
is for a node whose servers run no connector, and so lend nothing on their own.
"""

import contextlib
import json
import os
import pathlib
import signal
import tempfile
import time
from typing import Iterator, Optional

import click

import tensorrt_llm.usage as usage
from tensorrt_llm.commands import _telemetry as _command_telemetry
from tensorrt_llm.logger import logger
from tensorrt_llm.usage.config import UsageContext

#: These commands sit in the telemetry-aware `trtllm-serve` group, so they offer
#: the same opt-out the group documents.
_telemetry_option = click.option(
    "--telemetry/--no-telemetry",
    default=True,
    help="Enable or disable anonymous usage telemetry collection.",
)


def _apply_cli_telemetry(telemetry: bool) -> None:
    """Honor --no-telemetry for a command that reads no config of its own.

    The group already applies the flag it finds in argv, so this matters only
    when the command is reached through its callback rather than through the
    CLI.
    """
    if telemetry:
        return
    usage.apply_usage_session_config(
        {"disabled": True},
        default_usage_context=UsageContext.CLI_SERVE.value,
        component="server",
        lifecycle_phase="config_validation",
    )


@contextlib.contextmanager
def _signal_handoff():
    """Turn SIGINT and SIGTERM into the exit the telemetry boundary expects.

    The master's reaping and the manifest's retraction sit in a `finally` that
    default SIGTERM handling would skip, leaving an address on disk for the
    next run to dial. `raise_signal_exit` unwinds those context managers and
    carries the signal number out to `trtllm-serve`, which reports the exit as
    a signal rather than as a clean one.

    It raises rather than recording because a handler shares its thread with
    whatever it interrupted and so can take no lock: setting a
    `threading.Event` or logging here deadlocks against the wait the signal
    interrupted. Wrap this around the resource so the log below follows the
    release.
    """
    for received in (signal.SIGINT, signal.SIGTERM):
        signal.signal(received, _command_telemetry.raise_signal_exit)
    try:
        yield
    except _command_telemetry.SignalExit as stopping:
        logger.info(f"mooncake-store: signal {stopping.signal_number} received, shut down")
        raise


@click.command("mooncake_master")
@click.option(
    "--rpc_port",
    type=int,
    default=50051,
    show_default=True,
    help="Port the store clients reach the master on.",
)
@click.option(
    "--metrics_port",
    type=int,
    default=9004,
    show_default=True,
    help="Prometheus port. Pool occupancy and eviction are read "
    "from here or from the master's log.",
)
@click.option(
    "--eviction_ratio",
    type=float,
    default=0.05,
    show_default=True,
    help="Fraction of the pool freed per eviction pass.",
)
@click.option(
    "--pool_file",
    type=str,
    default=None,
    help="File to publish the pool manifest to once the master "
    "answers. Servers name it as mooncake_store.pool: "
    "file://<path>, which is how they reach a master whose host "
    "the scheduler chose. Removed on exit so a stale address is "
    "never dialed. One is written to --run_dir regardless.",
)
@click.option(
    "--protocol",
    type=str,
    default="rdma",
    show_default=True,
    help="Transport every participant will use: 'rdma' or 'tcp'. "
    "Recorded in the manifest so the servers need not restate it. "
    "TCP is for bring-up only; it invalidates performance conclusions.",
)
@click.option(
    "--metadata_server",
    type=str,
    default="P2PHANDSHAKE",
    show_default=True,
    help="Mooncake metadata service, recorded in the manifest. "
    "P2PHANDSHAKE keeps a separate metadata process out of the deployment.",
)
@click.option(
    "--namespace",
    type=str,
    default="trtllm",
    show_default=True,
    help="Default key namespace for this pool, recorded in the manifest. A server may override it.",
)
@click.option(
    "--run_dir",
    type=str,
    default=None,
    help="Where to keep the master's log and a copy of the "
    "manifest. Defaults to a temporary directory.",
)
@click.option(
    "--binary",
    type=str,
    default="mooncake_master",
    show_default=True,
    help="The master executable to run, looked up on PATH. It "
    "ships with the Mooncake runtime that "
    "docker/common/install_mooncake.sh installs.",
)
@click.option(
    "--timeout",
    type=float,
    default=60.0,
    show_default=True,
    help="Seconds to wait for the master to accept connections before giving up on it.",
)
@click.option(
    "--heartbeat_seconds",
    type=int,
    default=300,
    show_default=True,
    help="Interval between liveness lines. 0 disables them.",
)
@click.option(
    "--eviction_high_watermark_ratio",
    type=click.FloatRange(0.0, 1.0, min_open=True),
    default=None,
    help="Fraction of the pool in use above which the master evicts. "
    "Defaults to the master's own (0.90 in Mooncake 0.3.13).",
)
@click.option(
    "--default_kv_lease_ttl",
    type=click.IntRange(min=1),
    default=None,
    help="Milliseconds a read leases an object for; the master neither "
    "evicts nor removes (without force) a leased object. Defaults to the "
    "master's own (10 s in Mooncake 0.3.13).",
)
@click.option(
    "--glog_v",
    type=click.IntRange(min=0),
    default=None,
    help="The master's log verbosity. Defaults to GLOG_v of the environment, "
    "else 0. 1 adds the per-RPC lines mooncake_pool_report's block "
    "placement table reads, and makes every put much slower.",
)
@_telemetry_option
def mooncake_master(
    rpc_port: int,
    metrics_port: int,
    eviction_ratio: float,
    pool_file: Optional[str],
    protocol: str,
    metadata_server: str,
    namespace: str,
    run_dir: Optional[str],
    binary: str,
    timeout: float,
    heartbeat_seconds: int,
    eviction_high_watermark_ratio: Optional[float],
    default_kv_lease_ttl: Optional[int],
    glog_v: Optional[int],
    telemetry: bool,
):
    """Own a Mooncake pool for as long as this command runs.

    Start this before the servers that join the pool. They wait for the
    manifest, so the order within a job is not delicate, but nothing can hold
    capacity or serve a lookup until this is up.
    """
    _apply_cli_telemetry(telemetry)

    # Imported lazily so other subcommands and --help do not pay for the
    # connector package.
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import running_master

    run_dir = run_dir or tempfile.mkdtemp(prefix="trtllm-mooncake-master-")
    if glog_v is None:
        inherited = os.environ.get("GLOG_v")
        try:
            glog_v = int(inherited) if inherited else 0
        except ValueError:
            raise click.BadParameter(
                f"GLOG_v={inherited!r} in the environment is not a number", param_hint="--glog_v"
            ) from None

    with (
        _signal_handoff(),
        running_master(
            run_dir,
            pool_file=pool_file,
            rpc_port=rpc_port,
            metrics_port=metrics_port,
            eviction_ratio=eviction_ratio,
            metadata_server=metadata_server,
            protocol=protocol,
            namespace=namespace,
            binary=binary,
            timeout=timeout,
            eviction_high_watermark_ratio=eviction_high_watermark_ratio,
            default_kv_lease_ttl_ms=default_kv_lease_ttl,
            glog_v=glog_v,
        ) as master,
    ):
        logger.warning(
            f"mooncake-store: this master owns the pool until this command "
            f"stops; address {master.address}, log {master.log_path}, metrics "
            f"http://{master.address.rsplit(':', 1)[0]}:{metrics_port}/metrics"
        )
        started = time.monotonic()
        announced = started
        while True:
            if (code := master.process.poll()) is not None:
                # The pool is gone once the master dies, and every client is
                # about to start failing.
                raise click.ClickException(
                    f"mooncake_master exited with code {code}. See {master.log_path}"
                )
            # The handler raises, so a signal ends this wait rather than resuming it.
            time.sleep(1.0)
            now = time.monotonic()
            # Distinguishes a dead master from a dead fabric.
            if heartbeat_seconds > 0 and now - announced >= heartbeat_seconds:
                announced = now
                logger.info(
                    f"mooncake-store: master at {master.address} alive after "
                    f"{(now - started) / 60:.0f}m"
                )


@click.command("mooncake_provider")
@click.option(
    "--config",
    type=str,
    required=True,
    help="The store config the pool's servers read; its 'mooncake' section "
    "names the master, the protocol and the RDMA devices.",
)
@click.option(
    "--segment_size",
    type=click.IntRange(min=1),
    required=True,
    help="Bytes of this process's host memory that hold the pool's objects.",
)
@click.option(
    "--ready_file",
    type=str,
    default=None,
    help="Written once the memory joined the pool, for job scripts that start servers after it: "
    'a JSON object {"segment_name": ..., "segment_ids": [...], "segment_bytes": ...}, where '
    "segment_name is what a server's preferred_segments names to place its objects here.",
)
@_telemetry_option
def mooncake_provider(config: str, segment_size: int, ready_file: Optional[str], telemetry: bool):
    """Give a Mooncake pool host memory for as long as this command runs.

    Start it after the master and before the servers that share KV cache
    through the pool. On SIGTERM or SIGINT it unmounts its memory gracefully
    and exits about 13 s later, ignoring a further SIGINT or SIGTERM: no new
    object lands in it, and servers read the old ones for a short grace, then
    miss them. So it may restart while servers read from it; a provider killed
    outright can end a server that was reading from it, about two minutes
    later.
    """
    _apply_cli_telemetry(telemetry)

    from tensorrt_llm._torch.pyexecutor.kv_cache.remote_host_tier import (
        LEND_GIB_ENV,
        lend_requested,
    )

    if lend_requested():
        # The remote host tier and a Mooncake store never run together; on one node, a lender's
        # memory and a provider's would also oversubscribe it.
        raise click.UsageError(
            f"{LEND_GIB_ENV} is set: this node lends host memory to the remote host tier, which "
            "cannot run together with a Mooncake store; unset it to provide memory to the pool"
        )

    from tensorrt_llm._torch.disaggregation.blob.mooncake_setup import (
        StoreSegment,
        load_store_config,
        open_sdk,
    )

    _, mooncake = load_store_config(config)
    with _signal_handoff():
        store = open_sdk(mooncake)
        segment = StoreSegment.mount(store, segment_size, mooncake.protocol)
        try:
            logger.warning(
                f"mooncake-store: providing {segment_size} bytes to the pool at "
                f"{mooncake.master_server_address} until this command stops"
            )
            if ready_file:
                _write_ready_file(
                    ready_file, store.get_hostname(), segment.segment_ids, segment_size
                )
            while True:
                # The handler raises, so a signal ends this wait rather than resuming it.
                time.sleep(1.0)
        finally:
            # Ending before the unmount ran its course would free the memory under readers' gets.
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            logger.warning(
                "mooncake-store: unmounting; exits in about 13 s and ignores SIGINT and SIGTERM "
                "meanwhile (SIGKILL ends it at once)"
            )
            segment.begin_unmount()
            segment.wait_until_freed()


def _write_ready_file(
    path: str, segment_name: str, segment_ids: list[str], segment_bytes: int
) -> None:
    """Writes the provider's ready file whole or not at all: a reader that sees it may parse it."""
    record = {
        "segment_name": segment_name,
        "segment_ids": list(segment_ids),
        "segment_bytes": segment_bytes,
    }
    staging = pathlib.Path(f"{path}.partial")
    staging.write_text(json.dumps(record) + "\n")
    os.replace(staging, path)


@contextlib.contextmanager
def _announced(path: Optional[str], content: str) -> Iterator[None]:
    """Hold `content` at `path` for the life of the context, if a path is given.

    Renamed into place so a launcher polling for it never reads half of it,
    and removed on the way out so it never announces capacity that is gone.
    """
    if not path:
        yield
        return
    staging = f"{path}.partial"
    with open(staging, "w") as handle:
        handle.write(content)
    os.replace(staging, path)
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            os.remove(path)


@click.command("mooncake_donor")
@click.option(
    "--pool_file",
    type=str,
    default=None,
    help="The pool manifest 'trtllm-serve mooncake_master --pool_file' "
    "publishes, as a path or file://<path>. The donor waits for it to "
    "appear, as a server does.",
)
@click.option(
    "--master_server_address",
    type=str,
    default=None,
    help="A master's host:port, for a pool with no manifest to read. "
    "Pool-wide settings then take their defaults: rdma, P2PHANDSHAKE. "
    "Give this or --pool_file, not both.",
)
@click.option(
    "--segment_size",
    type=str,
    required=True,
    help="Host memory to lend from this node, as a binary size ('768GiB') "
    "or a byte count. Ambiguous units such as 'GB' are refused.",
)
@click.option(
    "--device_name",
    type=str,
    default="",
    help="Comma-separated RDMA devices to register the segment on, as "
    "mooncake_store.device_name. Empty picks the fastest active "
    "InfiniBand devices, or leaves the choice to Mooncake when there "
    "are none.",
)
@click.option(
    "--local_hostname",
    type=str,
    default=None,
    help="Address to register the segment under. Defaults to the "
    "interface that routes to the master.",
)
@click.option(
    "--ready_file",
    type=str,
    default=None,
    help="File holding '<host> <bytes>' while the segment is mounted, "
    "for a launcher that must not let servers rely on the capacity "
    "before it exists. Removed on exit.",
)
@click.option(
    "--run_dir",
    type=str,
    default=None,
    help="Directory to record the segment in. One under the pool's run "
    "directory counts toward 'trtllm-serve mooncake_pool_report'.",
)
@click.option(
    "--timeout",
    type=float,
    default=60.0,
    show_default=True,
    help="Seconds to wait for the manifest and for the master to accept connections.",
)
@click.option(
    "--heartbeat_seconds",
    type=int,
    default=300,
    show_default=True,
    help="Interval between liveness lines. 0 disables them.",
)
@_telemetry_option
def mooncake_donor(
    pool_file: Optional[str],
    master_server_address: Optional[str],
    segment_size: str,
    device_name: str,
    local_hostname: Optional[str],
    ready_file: Optional[str],
    run_dir: Optional[str],
    timeout: float,
    heartbeat_seconds: int,
    telemetry: bool,
):
    """Lend this node's host memory to a Mooncake pool while this command runs.

    For a node whose servers run no KV connector, such as a disaggregated
    generation node: its memory joins the pool while its engines stay
    connector-free. Start it once the master is up.
    """
    _apply_cli_telemetry(telemetry)

    if (pool_file is None) == (master_server_address is None):
        raise click.UsageError(
            "Name the pool with exactly one of --pool_file and --master_server_address."
        )

    # Imported lazily so other subcommands and --help do not pay for the
    # connector package.
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import donate_segment
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.config import parse_size
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.master import POOL_FILE_SCHEME

    try:
        lending = parse_size(segment_size, strict_units=True)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--segment_size") from exc
    if lending <= 0:
        raise click.BadParameter(
            f"{segment_size!r} lends nothing; a donor exists to lend memory.",
            param_hint="--segment_size",
        )
    if pool_file is None:
        pool = master_server_address
    elif pool_file.startswith(POOL_FILE_SCHEME):
        pool = pool_file
    else:
        pool = f"{POOL_FILE_SCHEME}{pool_file}"

    with (
        _signal_handoff(),
        donate_segment(
            pool,
            lending,
            device_name=device_name,
            local_hostname=local_hostname,
            timeout=timeout,
            run_dir=run_dir,
        ) as segment,
        _announced(ready_file, f"{segment.host} {segment.segment_size}\n"),
    ):
        master = segment.manifest.master_server_address
        logger.warning(
            f"mooncake-store: this donor lends {segment.host}'s memory to the pool "
            f"at {master} until this command stops"
        )
        # Idle by design: a put or get here would make this node a traffic
        # client, which is what a donor exists to avoid.
        started = time.monotonic()
        announced = started
        while True:
            # The handler raises, so a signal ends this wait rather than resuming it.
            time.sleep(1.0)
            now = time.monotonic()
            if heartbeat_seconds > 0 and now - announced >= heartbeat_seconds:
                announced = now
                logger.info(
                    f"mooncake-store: {segment.host} still lending "
                    f"{segment.segment_size / (1 << 30):.1f} GiB to the pool at "
                    f"{master} after {(now - started) / 60:.0f}m"
                )


@click.command("mooncake_pool_report")
@click.option(
    "--run_dir",
    type=str,
    required=True,
    help="Directory holding the pool manifest and the segments/ "
    "records each participating rank wrote.",
)
@click.option(
    "--master_log",
    type=str,
    default=None,
    help="The master's log, for the block-placement table. "
    "Defaults to mooncake_master.log in --run_dir.",
)
@_telemetry_option
def mooncake_pool_report(run_dir: str, master_log: Optional[str], telemetry: bool):
    """Report the capacity a run's pool actually had, and where blocks landed.

    Safe to run after the job, since the records outlive the processes that
    wrote them.
    """
    _apply_cli_telemetry(telemetry)

    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import format_pool_report

    click.echo(format_pool_report(run_dir, master_log))
