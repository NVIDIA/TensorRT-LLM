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
"""Bring a server onto a Mooncake pool that something else already owns.

The connector needs two things that are not the engine's to produce: a
reachable `mooncake_master`, and a JSON client config named by
`MOONCAKE_CONFIG_PATH` that points every worker at it.

`running_master` is the first, reachable as `trtllm-serve mooncake_master`. It
runs per deployment rather than per engine, and publishes a manifest naming the
pool's address and the transport every participant has to agree on, so those
settings are stated once rather than restated in every worker config.

`provision_pool` is the second, inside each serving process. It reads the
manifest, adds what is this server's alone, and renders the client config,
exporting `MOONCAKE_CONFIG_PATH` for the ranks the LLM constructor spawns.
"""

import contextlib
import json
import math
import os
import shlex
import shutil
import socket
import subprocess  # nosec B404
import tempfile
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Mapping, Optional, Sequence

from tensorrt_llm.logger import logger

from ..registry import uses_connector
from .config import (
    CLIENT_CONFIG_NAME,
    CONFIG_PATH_ENV,
    DEFAULT_LOCAL_BUFFER_SIZE,
    DEFAULT_METADATA_SERVER,
    DEFAULT_NAMESPACE,
    RUN_DIR_OWNER_NAME,
    StoreRole,
    local_address,
    parse_size,
    split_address,
)

if TYPE_CHECKING:
    from tensorrt_llm.llmapi.llm_args import KvCacheConnectorConfig, MooncakeStoreConfig

__all__ = [
    "MASTER_ARGS_ENV",
    "POOL_MANIFEST_NAME",
    "PoolManifest",
    "claim_run_dir",
    "effective_eviction_ratio",
    "local_address",
    "master_extra_args",
    "maybe_provision_pool",
    "provision_pool",
    "resolve_device_name",
    "resolve_donor_devices",
    "resolve_pool",
    "running_master",
    "wait_for_master",
]

DEFAULT_MASTER_BINARY = "mooncake_master"
#: Seconds to wait for a master to publish its manifest and answer. Overridden
#: per server by `mooncake_store.master_timeout` and per master by `--timeout`.
DEFAULT_MASTER_TIMEOUT = 60.0
MASTER_LOG_NAME = "mooncake_master.log"
#: Name the pool manifest always takes in the run directory, so even a run that
#: asked for it nowhere else still records the pool it used.
POOL_MANIFEST_NAME = "pool.json"
#: Prefix that makes `pool` name a manifest file rather than a master address.
POOL_FILE_SCHEME = "file://"
#: Lines of the master's log to quote when startup fails. Its last words, a
#: port in use or a bad flag, are usually the whole diagnosis.
LOG_TAIL_LINES = 20
DEFAULT_MASTER_PORT = 50051
DEFAULT_MASTER_METRICS_PORT = 9004
DEFAULT_MASTER_EVICTION_RATIO = 0.05
#: Extra `mooncake_master` flags, split like a shell command line, for the
#: settings this launcher does not spell out: the eviction watermarks, the KV
#: lease TTL, the allocation strategy. They are passed after the launcher's
#: own `--eviction_ratio`, so a pass-through `--eviction_ratio` overrides it;
#: the launcher's other options are passed after these and win.
MASTER_ARGS_ENV = "TRTLLM_MOONCAKE_MASTER_ARGS"
#: Flags the launcher owns: the manifest it publishes states them, so a pass-
#: through that changed them (directly or from a file or the environment)
#: would send every server to the wrong place.
_RESERVED_MASTER_FLAGS = ("port", "rpc_port", "metrics_port", "flagfile", "fromenv", "tryfromenv")


def _log_tail(path: str, lines: int = LOG_TAIL_LINES) -> str:
    """The end of the master's log, ready to append to a failure message."""
    try:
        with open(path, errors="replace") as handle:
            tail = handle.read().splitlines()[-lines:]
    except OSError as exc:
        return f" Its log at {path} could not be read: {exc}."
    if not tail:
        return (
            f" Its log at {path} is empty, which usually means it failed "
            "before glog opened; check that the binary runs at all."
        )
    quoted = "\n  ".join(tail)
    return f" The last {len(tail)} lines of {path}:\n  {quoted}"


@dataclass(frozen=True)
class PoolManifest:
    """What every participant in one pool has to agree on.

    Published by the master that owns the pool and read by each server joining
    it. These are properties of the pool rather than of any engine in it.
    """

    master_server_address: str
    metadata_server: str = DEFAULT_METADATA_SERVER
    protocol: str = "rdma"
    namespace: str = DEFAULT_NAMESPACE
    #: Reported for a reader's benefit rather than used; the master owns them.
    metrics_port: Optional[int] = None
    eviction_ratio: Optional[float] = None
    #: Anything a newer master published that this reader does not know about,
    #: kept so a round trip through here does not drop it.
    extra: Dict[str, Any] = field(default_factory=dict)
    #: Whether the manifest named `protocol`; False when it was left to the default.
    protocol_declared: bool = True

    #: Fields spelled out above. Everything else in the file lands in `extra`.
    _KNOWN = (
        "master_server_address",
        "metadata_server",
        "protocol",
        "namespace",
        "metrics_port",
        "eviction_ratio",
    )

    def to_json(self) -> Dict[str, Any]:
        record: Dict[str, Any] = dict(self.extra)
        record.update(
            {
                "master_server_address": self.master_server_address,
                "metadata_server": self.metadata_server,
                "protocol": self.protocol,
                "namespace": self.namespace,
            }
        )
        if self.metrics_port is not None:
            record["metrics_port"] = self.metrics_port
        if self.eviction_ratio is not None:
            record["eviction_ratio"] = self.eviction_ratio
        return record

    @staticmethod
    def from_json(raw: Dict[str, Any], source: str = "<manifest>") -> "PoolManifest":
        address = str(raw.get("master_server_address", "")).strip()
        if not address:
            raise ValueError(
                f"The Mooncake pool manifest at {source} names no "
                "master_server_address, so there is no pool to join. It is "
                "written by 'trtllm-serve mooncake_master --pool_file'."
            )
        return PoolManifest(
            master_server_address=address,
            metadata_server=str(raw.get("metadata_server") or DEFAULT_METADATA_SERVER),
            protocol=str(raw.get("protocol", "rdma")),
            namespace=str(raw.get("namespace", DEFAULT_NAMESPACE)),
            metrics_port=raw.get("metrics_port"),
            eviction_ratio=raw.get("eviction_ratio"),
            extra={k: v for k, v in raw.items() if k not in PoolManifest._KNOWN},
            protocol_declared=bool(raw.get("protocol")),
        )

    def describe(self) -> str:
        return (
            f"master={self.master_server_address} protocol={self.protocol} "
            f"metadata={self.metadata_server} namespace={self.namespace}"
        )


def _wait_for_manifest(path: str, timeout: float) -> Dict[str, Any]:
    """Block until `path` holds a readable manifest, then return it.

    Nothing knows which host the scheduler will give the master when the worker
    configs are written, so the file is the rendezvous and waiting here doubles
    as waiting for the master to exist at all.

    The writer renames into place, so a half-written file cannot be observed.
    An empty or unparsable one is what a reader racing a slow filesystem sees,
    and counts as not there yet rather than as an error.
    """
    started = time.monotonic()
    deadline = started + timeout
    announced = started
    logger.warning(f"mooncake-store: reading the pool manifest from {path}")
    while True:
        raw: Optional[Any] = None
        try:
            with open(path) as handle:
                text = handle.read().strip()
            if text:
                raw = json.loads(text)
        except (FileNotFoundError, json.JSONDecodeError):
            raw = None
        if isinstance(raw, dict) and raw:
            logger.warning(
                f"mooncake-store: {path} describes the pool: {json.dumps(raw, sort_keys=True)}"
            )
            return raw
        now = time.monotonic()
        if now - announced >= 5.0:
            announced = now
            # Waiting on a master in another job is normal here, so say so
            # rather than letting the wait look like a hang.
            logger.warning(
                f"mooncake-store: no pool manifest at {path} yet "
                f"({now - started:.0f}s of {timeout:g}s); waiting for the "
                "master to start and publish it"
            )
        if now >= deadline:
            raise TimeoutError(
                f"No Mooncake pool manifest appeared at {path} within "
                f"{timeout:g}s. Start the pool's master with 'trtllm-serve "
                f"mooncake_master --pool_file {path}', or name a reachable "
                "host:port in pool. Raise mooncake_store.master_timeout if "
                "the master is only slow to start."
            )
        time.sleep(0.5)


def resolve_pool(pool: str, timeout: float = DEFAULT_MASTER_TIMEOUT) -> PoolManifest:
    """The pool `pool` names, waiting for its manifest if it names a file.

    Args:
        pool: Either `file://<path>` naming a manifest, or the bare `host:port`
            of a master. The second form is for joining a master run without
            this CLI; it carries no pool-wide settings, so those take defaults
            and the deployment has to keep them consistent itself.
        timeout: Seconds to wait for a manifest.
    """
    if not pool:
        raise ValueError(
            "mooncake_store.pool is required: name the manifest a master "
            "published, as file://<path>, or a master's host:port."
        )
    if not pool.startswith(POOL_FILE_SCHEME):
        logger.warning(
            f"mooncake-store: pool={pool!r} is a bare master address, so "
            "pool-wide settings take their defaults. Point pool at a "
            "file://<path> manifest to have the master state them instead."
        )
        return PoolManifest(master_server_address=pool, protocol_declared=False)

    path = pool[len(POOL_FILE_SCHEME) :]
    return PoolManifest.from_json(_wait_for_manifest(path, timeout), path)


def _wait_until_accepting(
    host: str,
    port: int,
    timeout: float,
    process: Optional[subprocess.Popen] = None,
    log_path: Optional[str] = None,
) -> float:
    """Block until the master accepts connections, and say how long it took.

    A worker that opens its store handle before the master is listening fails
    outright, so the wait is on the port rather than on a process existing.
    When the master is ours, its exit is checked first each pass, so a master
    that died is reported as such rather than as a timeout.
    """
    started = time.monotonic()
    deadline = started + timeout
    announced = started
    while True:
        if process is not None and (code := process.poll()) is not None:
            raise RuntimeError(
                f"mooncake_master exited with code {code} after "
                f"{time.monotonic() - started:.1f}s, before it accepted "
                f"connections on {host}:{port}."
                f"{_log_tail(log_path) if log_path else ''}"
            )
        try:
            with socket.create_connection((host, port), timeout=1.0):
                return time.monotonic() - started
        except OSError as exc:
            last_error = exc
        now = time.monotonic()
        if now >= deadline:
            raise TimeoutError(
                f"The Mooncake master at {host}:{port} did not accept "
                f"connections within {timeout:g}s ({last_error}). Raise the "
                "timeout if it is only slow to start."
                f"{_log_tail(log_path) if log_path else ''}"
            )
        if now - announced >= 5.0:
            announced = now
            logger.warning(
                f"mooncake-store: still waiting for the master at {host}:{port}"
                f" ({now - started:.0f}s of {timeout:g}s, {last_error})"
            )
        time.sleep(0.5)


#: Where the InfiniBand devices of a host are described.
IB_SYSFS_ROOT = "/sys/class/infiniband"


def _highest_rate_ib_devices(sysfs_root: Optional[str] = None) -> List[str]:
    """The active InfiniBand devices on the compute fabric, fastest first.

    A node's HCAs are not interchangeable. On GB300 six are exposed, of which
    four run at 800Gb/s while the rest share a PCI device with an Ethernet port
    and serve storage or management. Taking every device at the highest rate
    picks the compute fabric on any node type.
    """
    sysfs_root = sysfs_root or IB_SYSFS_ROOT
    rated: Dict[str, int] = {}
    try:
        devices = sorted(os.listdir(sysfs_root))
    except OSError:
        return []
    for device in devices:
        port = os.path.join(sysfs_root, device, "ports", "1")

        def attribute(name: str) -> str:
            try:
                with open(os.path.join(port, name)) as handle:
                    return handle.read().strip()
            except OSError:
                return ""

        if attribute("link_layer") != "InfiniBand":
            continue
        if "ACTIVE" not in attribute("state"):
            continue
        # "800 Gb/sec (4X XDR)"
        rate = attribute("rate").split()
        if not rate or not rate[0].isdigit():
            continue
        rated[device] = int(rate[0])

    if not rated:
        return []
    fastest = max(rated.values())
    return [device for device, rate in sorted(rated.items()) if rate == fastest]


#: Settings that can leave a Mooncake store on tcp only: device discovery even
#: when devices are named, and forced tcp.
TCP_ENVS = ("MC_MS_AUTO_DISC", "MC_FORCE_TCP")


def resolve_donor_devices(
    configured: Optional[str],
    setting: str,
    environ: Optional[Mapping[str, str]] = None,
    sysfs_root: Optional[str] = None,
) -> str:
    """The RDMA devices a donor registers on, with Mooncake's discovery kept off.

    A donated segment must be pinned when it is registered, or the room checks
    before it reserve nothing. Mooncake's discovery can fall back to tcp, which
    registers metadata only, so a donor names its devices: `configured`, or the
    fastest active InfiniBand devices when None, and refuses settings that
    force tcp. `setting` names the option to set in errors.
    """
    environ = os.environ if environ is None else environ
    for name in TCP_ENVS:
        if environ.get(name, "") not in ("", "0"):
            raise ValueError(
                f"mooncake-store: {name} can register a donated segment over tcp; "
                "unset it for the donor"
            )
    if configured is None:
        detected = _highest_rate_ib_devices(sysfs_root)
        if detected:
            logger.warning(
                f"mooncake-store: donating over the fastest active InfiniBand "
                f"devices on this host: {','.join(detected)}"
            )
        configured = ",".join(detected)
    devices = configured.strip()
    if not devices or devices == "auto-discovery":
        found = repr(devices) if devices else "no active InfiniBand device"
        raise ValueError(
            f"mooncake-store: a donor needs its RDMA devices named, but got {found}; "
            f"Mooncake's own discovery can register over tcp. Set {setting}."
        )
    return devices


def resolve_device_name(protocol: str, configured: str, sysfs_root: Optional[str] = None) -> str:
    """The RDMA devices to transfer over, detected if the config left it open.

    Which HCAs a node has is a property of the node rather than of the
    deployment, so detecting it keeps `protocol: rdma` portable across machine
    types. Setting `device_name` overrides the detection.
    """
    if configured or protocol != "rdma":
        return configured
    detected = _highest_rate_ib_devices(sysfs_root)
    if not detected:
        logger.warning(
            "mooncake-store: protocol is rdma but no active InfiniBand device "
            f"was found under {sysfs_root or IB_SYSFS_ROOT}, so device_name is "
            "left empty for Mooncake's own discovery. Set device_name to "
            "choose explicitly."
        )
        return ""
    joined = ",".join(detected)
    logger.warning(
        f"mooncake-store: transferring over the fastest active InfiniBand "
        f"devices on this host: {joined}"
    )
    return joined


def wait_for_master(
    master_address: str, timeout: float = DEFAULT_MASTER_TIMEOUT
) -> Optional[float]:
    """Block until the master at `master_address` accepts connections.

    Reaching a master that is not there otherwise fails deep inside
    `store.setup`, in every rank, after the model has loaded, as a bare status
    code. One socket beforehand turns that into a line naming the address.

    Returns how long it took, or `None` when the address is not in `host:port`
    form and cannot be checked.
    """
    endpoint = split_address(master_address)
    if endpoint is None:
        logger.warning(
            f"mooncake-store: cannot parse master_server_address="
            f"{master_address!r} as host:port, so its reachability is left "
            "for the workers to discover."
        )
        return None
    elapsed = _wait_until_accepting(*endpoint, timeout)
    logger.warning(f"mooncake-store: the master at {master_address} answered in {elapsed:.1f}s")
    return elapsed


def _client_config(
    pool: "MooncakeStoreConfig", manifest: PoolManifest, device_name: str
) -> Dict[str, Any]:
    """Render the Mooncake client config for this server.

    The schema is vLLM's, so one pool can serve both engines. Sizes are
    resolved to integers here rather than left as the suffixed strings a user
    may have typed, since the two parsers disagree about `GB`.
    """
    config: Dict[str, Any] = {
        # ---- the pool's, from the manifest ----
        "master_server_address": manifest.master_server_address,
        "metadata_server": manifest.metadata_server,
        "protocol": manifest.protocol,
        # Only when the pool named no protocol: a reader such as the store
        # host donor then knows `protocol` above is the default.
        **({} if manifest.protocol_declared else {"protocol_declared": False}),
        "namespace": manifest.namespace if pool.namespace is None else pool.namespace,
        # ---- this node's ----
        "device_name": device_name,
        # ---- this server's ----
        "model_key": pool.model_key,
        # Omitted unless pinned, so that each rank derives its own address
        # rather than taking this process's. The ranks of one server can sit
        # on different nodes.
        **({"local_hostname": pool.local_hostname} if pool.local_hostname else {}),
        "global_segment_size": parse_size(pool.segment_size, strict_units=True),
        "local_buffer_size": DEFAULT_LOCAL_BUFFER_SIZE,
        "role": StoreRole(pool.role).value,
        "transfer_batch_size": pool.transfer_batch_size,
        "stage_through_host": pool.stage_through_host,
        "staging_buffer_bytes": parse_size(pool.staging_buffer_bytes, strict_units=True),
        "async_load": pool.async_load,
        "async_load_workers": pool.async_load_workers,
        "egm_load_streams": pool.egm_load_streams,
        **(
            {"egm_direct_batch": pool.egm_direct_batch} if pool.egm_direct_batch is not None else {}
        ),
        "group_blocks": pool.group_blocks,
        "host_tier_chain": pool.host_tier_chain,
        "exclusive_pool": pool.exclusive_pool,
        "exclusive_delete_delay_s": pool.exclusive_delete_delay_s,
        # Omitted when off, which is what a reader that does not know the key
        # assumes too.
        **({"soft_pin_ttl_ms": pool.soft_pin_ttl_ms} if pool.soft_pin_ttl_ms is not None else {}),
        **({"stats_interval": pool.stats_interval} if pool.stats_interval is not None else {}),
    }
    return config


@dataclass
class LaunchedMaster:
    """A `mooncake_master` owned by this process."""

    process: subprocess.Popen
    address: str
    log_path: str

    def stop(self, timeout: float = 10.0) -> None:
        if self.process.poll() is not None:
            return
        self.process.terminate()
        try:
            self.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


def master_extra_args(extra_args: Sequence[str] = ()) -> List[str]:
    """The pass-through flags for `mooncake_master`: `$TRTLLM_MOONCAKE_MASTER_ARGS`, then `extra_args`.

    gflags keeps the last value of a repeated flag, so `extra_args` override the
    environment. Raises `ValueError` for a flag that is not `--name=value`
    (booleans are written `--flag=true` or `--flag=false`) or that names a
    setting the published manifest has to state.
    """
    args = shlex.split(os.environ.get(MASTER_ARGS_ENV, "")) + list(extra_args)
    for arg in args:
        if not arg.startswith("-") or "=" not in arg:
            raise ValueError(
                f"mooncake_master flag {arg!r} is not of the form --name=value "
                f"(write booleans as --flag=true); check {MASTER_ARGS_ENV} and the "
                "launcher's extra arguments"
            )
        name = arg.lstrip("-").split("=", 1)[0]
        if name in _RESERVED_MASTER_FLAGS:
            raise ValueError(
                f"mooncake_master flag {arg!r} sets a port the pool manifest "
                "publishes; use the launcher's own --rpc_port/--metrics_port"
            )
    return args


def effective_eviction_ratio(eviction_ratio: float, args: Sequence[str]) -> float:
    """The ratio a master started with `args` after `--eviction_ratio` runs with.

    The master takes the last value a flag is given, so a pass-through
    `--eviction_ratio` overrides the launcher's.
    """
    for arg in args:
        name, sep, value = arg.lstrip("-").partition("=")
        if name == "eviction_ratio" and sep:
            try:
                eviction_ratio = float(value)
                if not math.isfinite(eviction_ratio):
                    raise ValueError(value)
            except ValueError:
                raise ValueError(
                    f"mooncake_master flag {arg!r}: the eviction ratio must be a decimal "
                    "number the published manifest can state"
                ) from None
    return eviction_ratio


#: Master flags passed only when the binary knows them: older masters (such as
#: the v0.3.7.post2 that `docker/common/install_mooncake.sh` builds) exit on an
#: unknown flag.
OPTIONAL_MASTER_FLAGS = ("tenant_eviction_high_watermark_ratio",)
#: Flags such masters also lack but that change what the pool does, so one the
#: binary does not list stops the launch instead of being dropped.
REQUIRED_MASTER_FLAGS = ("allocation_strategy",)


def _master_help(binary: str) -> str:
    """The flag list ``binary --helpfull`` prints; empty when it cannot be read."""
    try:
        done = subprocess.run(  # nosec B603
            [binary, "--helpfull"], capture_output=True, timeout=30, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return (done.stdout + done.stderr).decode(errors="replace")


def supported_master_args(
    binary: str, args: Sequence[str], help_text: Optional[str] = None
) -> List[str]:
    """``args`` without the `OPTIONAL_MASTER_FLAGS` that ``binary`` does not list.

    A `REQUIRED_MASTER_FLAGS` entry the binary does not list raises ValueError.
    The binary is asked only when such a flag is present. A help text that
    cannot be read leaves the arguments as they are.
    """
    names = {arg.lstrip("-").split("=", 1)[0] for arg in args}
    if not names.intersection(OPTIONAL_MASTER_FLAGS + REQUIRED_MASTER_FLAGS):
        return list(args)
    text = _master_help(binary) if help_text is None else help_text
    if not text:
        return list(args)
    for name in names.intersection(REQUIRED_MASTER_FLAGS):
        if f"-{name}" not in text:
            raise ValueError(
                f"{binary} has no --{name}, so it would exit before the pool "
                f"starts. Use a newer Mooncake master, or drop --{name}."
            )
    kept = []
    for arg in args:
        name = arg.lstrip("-").split("=", 1)[0]
        if name in OPTIONAL_MASTER_FLAGS and f"-{name}" not in text:
            logger.warning(f"mooncake-store: {binary} has no --{name}; not passing {arg}")
            continue
        kept.append(arg)
    return kept


def _launch_master(
    run_dir: str,
    *,
    rpc_port: int = DEFAULT_MASTER_PORT,
    metrics_port: int = DEFAULT_MASTER_METRICS_PORT,
    eviction_ratio: float = DEFAULT_MASTER_EVICTION_RATIO,
    binary: str = DEFAULT_MASTER_BINARY,
    timeout: float = DEFAULT_MASTER_TIMEOUT,
    extra_args: Sequence[str] = (),
) -> LaunchedMaster:
    """Start a master on this host and wait for it to answer.

    `extra_args` and `$TRTLLM_MOONCAKE_MASTER_ARGS` are appended to the
    master's command line; see `master_extra_args`.
    """
    passed = master_extra_args(extra_args)
    resolved = shutil.which(binary)
    if resolved is None:
        raise FileNotFoundError(
            f"{binary!r} is not on PATH, so no Mooncake master can be started "
            "here. It comes from the Mooncake Python client, which "
            "`tensorrt-llm` pulls in as `mooncake-transfer-engine-cuda13`, so "
            "reinstall that package if this environment dropped it. Otherwise "
            "name the binary with --binary, or run the master elsewhere and "
            "point the servers' pool at the manifest it publishes."
        )

    passed = supported_master_args(resolved, passed)
    host = local_address()
    log_path = os.path.join(run_dir, MASTER_LOG_NAME)

    # glog writes to files under /tmp unless redirected, so without
    # GLOG_logtostderr the log opened below stays empty. GLOG_v=1 adds the
    # per-RPC lines showing segments registering and keys moving, which the
    # run's capacity report joins against.
    env = dict(os.environ, GLOG_logtostderr="1")
    env.setdefault("GLOG_v", "1")
    command = [
        resolved,
        f"--rpc_port={rpc_port}",
        f"--metrics_port={metrics_port}",
        f"--eviction_ratio={eviction_ratio}",
        *passed,
    ]

    logger.warning(f"mooncake-store: starting {' '.join(command)} on {host}")
    with open(log_path, "wb") as log_file:
        process = subprocess.Popen(  # nosec B603
            command, env=env, stdout=log_file, stderr=subprocess.STDOUT
        )
    master = LaunchedMaster(process=process, address=f"{host}:{rpc_port}", log_path=log_path)
    logger.warning(
        f"mooncake-store: master pid={process.pid} logging to {log_path} "
        f"(GLOG_v={env['GLOG_v']}); waiting for it to accept connections"
    )
    try:
        elapsed = _wait_until_accepting(host, rpc_port, timeout, process=process, log_path=log_path)
    except BaseException:
        master.stop()
        raise

    logger.warning(
        f"mooncake-store: master ready at {master.address} after {elapsed:.1f}s "
        f"(metrics http://{host}:{metrics_port}, log {log_path})"
    )
    return master


@contextlib.contextmanager
def _published_manifest(manifest: PoolManifest, paths: Sequence[str]) -> Iterator[None]:
    """Write `manifest` to every path for the life of the context.

    Each server names one of these paths as `file://<path>` in `pool`.
    Retracting on the way out matters as much as writing, since a manifest
    that outlives its master sends the next run's workers to a dead port.
    """
    record = json.dumps(manifest.to_json(), indent=2, sort_keys=True)
    for path in paths:
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        # Renamed into place so a reader never sees a partial manifest.
        staging = f"{path}.partial"
        with open(staging, "w") as handle:
            handle.write(f"{record}\n")
        os.replace(staging, path)
        logger.warning(
            f"mooncake-store: published the pool manifest to {path}: {manifest.describe()}"
        )
    try:
        yield
    finally:
        for path in paths:
            with contextlib.suppress(OSError):
                os.remove(path)
                logger.warning(f"mooncake-store: withdrew the pool manifest at {path}")


def _manifest_paths(run_dir: str, extra: Optional[str] = None) -> List[str]:
    """Where a master this process starts should publish its manifest.

    Always the run directory, plus wherever the deployment asked for.
    """
    paths = [os.path.join(run_dir, POOL_MANIFEST_NAME)]
    if extra and os.path.abspath(extra) not in {os.path.abspath(p) for p in paths}:
        paths.append(extra)
    return paths


@contextlib.contextmanager
def running_master(
    run_dir: str,
    *,
    pool_file: Optional[str] = None,
    rpc_port: int = DEFAULT_MASTER_PORT,
    metrics_port: int = DEFAULT_MASTER_METRICS_PORT,
    eviction_ratio: float = DEFAULT_MASTER_EVICTION_RATIO,
    metadata_server: str = DEFAULT_METADATA_SERVER,
    protocol: str = "rdma",
    namespace: str = DEFAULT_NAMESPACE,
    binary: str = DEFAULT_MASTER_BINARY,
    timeout: float = DEFAULT_MASTER_TIMEOUT,
    extra_args: Sequence[str] = (),
) -> Iterator[LaunchedMaster]:
    """Run a master, and publish the manifest describing the pool it owns.

    `pool_file` receives the manifest once the master answers, so servers can
    name a path instead of an address nobody knows until the scheduler has
    placed this process. One is written to `run_dir` either way.
    """
    os.makedirs(run_dir, exist_ok=True)
    # Checked before launch, so a ratio the manifest cannot state starts nothing.
    published_ratio = effective_eviction_ratio(eviction_ratio, master_extra_args(extra_args))
    master = _launch_master(
        run_dir,
        rpc_port=rpc_port,
        metrics_port=metrics_port,
        eviction_ratio=eviction_ratio,
        binary=binary,
        timeout=timeout,
        extra_args=extra_args,
    )
    manifest = PoolManifest(
        master_server_address=master.address,
        metadata_server=metadata_server,
        protocol=protocol,
        namespace=namespace,
        metrics_port=metrics_port,
        eviction_ratio=published_ratio,
    )
    try:
        with _published_manifest(manifest, _manifest_paths(run_dir, pool_file)):
            yield master
    finally:
        master.stop()
        logger.warning(f"mooncake-store: master at {master.address} stopped")


def _log_contribution(segment_size: int, role: str, run_dir: str) -> None:
    """State the capacity arithmetic while the numbers are still in hand.

    Capacity is a sum over processes that no process can see, so each one
    reports its own term and the node total it implies. A pool that came up an
    order of magnitude small is then visible at bringup rather than inferred
    afterwards. The whole sum lands in the run's report; see `ledger.py`.
    """
    from tensorrt_llm._utils import local_mpi_size

    if segment_size <= 0:
        logger.warning(
            "mooncake-store: this server lends no host memory to the pool, so "
            "its pages live in capacity its peers hold and leave when those "
            "peers do."
        )
        return

    gib = segment_size / (1 << 30)
    try:
        ranks_here = max(1, local_mpi_size())
    except Exception:  # noqa: BLE001 - reporting only; never fail bring-up here
        ranks_here = 1
    logger.warning(
        f"mooncake-store: each of this server's ranks contributes {gib:.1f} GiB "
        f"({segment_size} bytes) as role={role}; with {ranks_here} rank(s) on "
        f"this node that is {ranks_here * gib:.1f} GiB of its host memory. "
        f"Pool capacity is the sum over every participating rank, reported in "
        f"{os.path.join(run_dir, 'segments')}."
    )


def _claim_is_live(owner: Dict[str, Any], host: str) -> bool:
    """Whether the server that wrote `owner` could still be running.

    Only a claim from this host can be checked, a pid meaning nothing on
    another one. Anything unestablished counts as live, so an unclear answer
    leaves the directory with whoever holds it.
    """
    if owner.get("host") != host:
        return True
    pid = owner.get("pid")
    if not isinstance(pid, int) or pid <= 0:
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        # Alive but not ours to signal, or unknowable from here.
        return True
    return True


def _write_claim(path: str, claim: Dict[str, Any]) -> None:
    """Replace the claim at `path` atomically, so it is never read half-written."""
    staging = f"{path}.claim.{claim['pid']}"
    with open(staging, "w") as handle:
        json.dump(claim, handle)
    os.replace(staging, path)


def _release_run_dir(run_dir: str) -> None:
    """Drop this process's claim so the directory can be used again.

    A claim that outlives its server is read by the next start as another
    server's. Only a claim naming this process is removed, so a directory
    taken over in the meantime is left to whoever holds it.
    """
    path = os.path.join(run_dir, RUN_DIR_OWNER_NAME)
    try:
        with open(path) as handle:
            owner = json.load(handle)
    except (OSError, ValueError):
        return
    if owner.get("pid") == os.getpid() and owner.get("host") == socket.gethostname():
        with contextlib.suppress(OSError):
            os.unlink(path)


def claim_run_dir(run_dir: str, role: str) -> None:
    """Record that this server owns `run_dir`, or name the one that already does.

    Two servers sharing a run directory write different client configs to the
    same path, since each names its own role and its own node's RDMA devices.
    The last writer wins for both, leaving a server transferring over another
    node's HCAs or lending under another's role, with nothing in either log to
    say so.

    Raises:
        ValueError: if another server already claimed this directory.
    """
    claim = {"host": socket.gethostname(), "pid": os.getpid(), "role": role}
    path = os.path.join(run_dir, RUN_DIR_OWNER_NAME)
    try:
        # O_EXCL so the winner is decided by the filesystem and not by who
        # happens to read before the other writes.
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        pass
    except OSError as exc:
        # Not fatal: the config write that follows reports an unwritable
        # directory more precisely.
        logger.warning(f"mooncake-store: could not claim {run_dir}: {exc}")
        return
    else:
        with os.fdopen(fd, "w") as handle:
            json.dump(claim, handle)
        return

    try:
        with open(path) as handle:
            owner = json.load(handle)
    except (OSError, ValueError) as exc:
        logger.warning(
            f"mooncake-store: {path} exists but could not be read ({exc}), so "
            "this server cannot tell whether another one is using "
            f"{run_dir}; continuing."
        )
        return

    # Re-entry within one process is not a conflict.
    if owner.get("pid") == claim["pid"] and owner.get("host") == claim["host"]:
        return

    # A claim from this host whose process is gone was left by a server killed
    # before it could release the directory. Refusing it would make every
    # restart against a configured run_dir need a manual delete first.
    if not _claim_is_live(owner, claim["host"]):
        logger.warning(
            f"mooncake-store: {run_dir} was claimed by pid {owner.get('pid')} "
            f"on this host as role={owner.get('role')}, which is no longer "
            "running, so this server is taking the directory over."
        )
        _write_claim(path, claim)
        return

    raise ValueError(
        f"mooncake-store: run directory {run_dir} is already used by the "
        f"server at {owner.get('host')} pid {owner.get('pid')} as "
        f"role={owner.get('role')}, and this one is on {claim['host']} as "
        f"role={claim['role']}. The rendered client config names the writing "
        "server's role and its node's RDMA devices, so sharing a run "
        "directory overwrites one server's config with another's. Give each "
        "server its own mooncake_store.run_dir; they join the same pool "
        "through mooncake_store.pool regardless."
    )


@contextlib.contextmanager
def provision_pool(
    pool: "MooncakeStoreConfig", run_dir: Optional[str] = None
) -> Iterator[Optional[str]]:
    """Join the pool `pool` names and point this process's ranks at it.

    Yields the path of the client config written, or `None` when an inherited
    `MOONCAKE_CONFIG_PATH` was left in charge.

    Args:
        pool: A `MooncakeStoreConfig`.
        run_dir: Where to write the client config and the segment records.
            Defaults to `pool.run_dir`, else a temporary directory that is
            removed on exit.
    """
    inherited = os.getenv(CONFIG_PATH_ENV)
    if inherited:
        # What the ranks join as instead is restated onto the block by
        # `settings.apply_effective_settings`.
        logger.warning(
            f"mooncake-store: {CONFIG_PATH_ENV}={inherited} is already set, so "
            "kv_connector_config.mooncake_store is ignored and the pool it "
            "names is used as is."
        )
        yield None
        return

    run_dir = run_dir or pool.run_dir
    keep_run_dir = bool(run_dir)
    run_dir = run_dir or tempfile.mkdtemp(prefix="trtllm-mooncake-")
    os.makedirs(run_dir, exist_ok=True)
    if keep_run_dir:
        logger.warning(f"mooncake-store: joining the pool, run directory {run_dir}")
    else:
        logger.warning(
            f"mooncake-store: joining the pool with run directory {run_dir}, "
            "which is removed at shutdown along with this run's segment "
            "records; set mooncake_store.run_dir to keep them, which ranks an "
            "external launcher started also need in order to find this config"
        )

    timeout = float(pool.master_timeout)
    exported = False
    try:
        manifest = resolve_pool(pool.pool, timeout)
        # Before any rank opens a handle, so an absent master is reported as
        # such rather than as the status code store.setup returns for every
        # kind of failure.
        wait_for_master(manifest.master_server_address, timeout)
        logger.warning(f"mooncake-store: joining the pool at {manifest.describe()}")

        config_path = os.path.join(run_dir, CLIENT_CONFIG_NAME)
        config = _client_config(pool, manifest, resolve_device_name(manifest.protocol, ""))
        claim_run_dir(run_dir, config["role"])
        # Renamed into place so a rank never reads half a config. The staging
        # name carries this process's pid so two writers, where a claim is
        # stale or bypassed, cannot delete each other's staging file.
        staging = f"{config_path}.partial.{os.getpid()}"
        try:
            with open(staging, "w") as handle:
                json.dump(config, handle, indent=2)
            os.replace(staging, config_path)
        except OSError:
            with contextlib.suppress(OSError):
                os.unlink(staging)
            raise
        # Inherited by the ranks the LLM constructor spawns. Ranks an external
        # launcher started read the config out of the run directory instead;
        # see provisioned_config_path.
        os.environ[CONFIG_PATH_ENV] = config_path
        exported = True
        logger.warning(
            f"mooncake-store: {CONFIG_PATH_ENV}={config_path} "
            f"({json.dumps(config, sort_keys=True)})"
        )
        _log_contribution(config["global_segment_size"], config["role"], run_dir)
        yield config_path
    finally:
        if exported:
            os.environ.pop(CONFIG_PATH_ENV, None)
        if keep_run_dir:
            _release_run_dir(run_dir)
        else:
            shutil.rmtree(run_dir, ignore_errors=True)


@contextlib.contextmanager
def maybe_provision_pool(
    kv_connector_config: Optional["KvCacheConnectorConfig"],
) -> Iterator[None]:
    """Provision the pool if this deployment asked the server to.

    A no-op for every other connector, and for a `mooncake-store` config that
    left `mooncake_store` unset, which is told about its pool through
    `MOONCAKE_CONFIG_PATH` instead.
    """
    if not uses_connector(kv_connector_config, "mooncake-store"):
        yield
        return
    pool = kv_connector_config.mooncake_store
    if pool is None:
        yield
        return
    with provision_pool(pool):
        yield
