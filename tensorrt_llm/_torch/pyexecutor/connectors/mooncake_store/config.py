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
"""Configuration for the Mooncake store KV cache connector.

Read from the JSON file named by `MOONCAKE_CONFIG_PATH`, the same file and
environment variable the vLLM Mooncake store connector uses, so one deployment
can point both engines at the same pool.

Pool-wide settings come from the manifest its master publishes; what stays per
server is the traffic it drives and the memory it lends. `master.provision_pool`
merges the two into the file this reads back.
"""

import dataclasses
import json
import math
import os
import re
import socket
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Dict, Literal, Mapping, Optional, Tuple

if TYPE_CHECKING:
    from tensorrt_llm.llmapi.llm_args import MooncakeStoreConfig, TorchLlmArgs

__all__ = [
    "CLIENT_CONFIG_NAME",
    "CONFIG_PATH_ENV",
    "DEFAULT_EXCLUSIVE_DELETE_DELAY_S",
    "DEFAULT_STAGING_BUFFER_BYTES",
    "MooncakeStoreConnectorConfig",
    "SEGMENTS_DIR_NAME",
    "StoreRole",
    "local_address",
    "local_reuse_backoff",
    "parse_size",
    "pool_config",
    "provisioned_config_path",
    "split_address",
]

#: Mooncake's own variable for the client config path, read by the vLLM
#: connector too. `master.provision_pool` exports it for the ranks the LLM
#: constructor spawns.
CONFIG_PATH_ENV = "MOONCAKE_CONFIG_PATH"
#: Name the rendered client config takes in the run directory.
CLIENT_CONFIG_NAME = "mooncake.json"
#: Records which server rendered the client config in a run directory; see
#: `master.claim_run_dir`.
RUN_DIR_OWNER_NAME = "owner.json"
#: Subdirectory of the run directory where each rank records the segment it
#: mounted; see `ledger.py`.
SEGMENTS_DIR_NAME = "segments"

DEFAULT_GLOBAL_SEGMENT_SIZE = 3355443200
#: Per-process Mooncake transfer buffer, not pool capacity. Written into the
#: rendered config so a vLLM reader of the same file sees the same value.
DEFAULT_LOCAL_BUFFER_SIZE = 1073741824
#: Pinned host memory per transfer direction under `stage_through_host`. Must
#: equal `parse_size` of the `MooncakeStoreConfig.staging_buffer_bytes` default,
#: so a client config without the key stages exactly what an unset field asks.
DEFAULT_STAGING_BUFFER_BYTES = 1 << 30
#: Seconds from a load to the removal of its pool copy under `exclusive_pool`:
#: past the master's default 10 s read lease, which refuses an earlier removal.
#: Must equal the `MooncakeStoreConfig.exclusive_delete_delay_s` default.
DEFAULT_EXCLUSIVE_DELETE_DELAY_S = 12.0
DEFAULT_NAMESPACE = "trtllm"
#: Mooncake's peer-to-peer handshake, which keeps a separate metadata process
#: out of the deployment. An empty connstring is not a form `store.setup`
#: accepts, so this is the only sensible fallback.
DEFAULT_METADATA_SERVER = "P2PHANDSHAKE"

#: Suffixes this parser reads as powers of 1000. vLLM's Mooncake config parser
#: reads the same spellings as powers of 1024, so `strict_units` rejects them
#: in a file both engines may open.
_DECIMAL_UNITS = {
    "k": 1000,
    "kb": 1000,
    "m": 1000**2,
    "mb": 1000**2,
    "g": 1000**3,
    "gb": 1000**3,
    "t": 1000**4,
    "tb": 1000**4,
}
_BINARY_UNITS = {
    "": 1,
    "b": 1,
    "kib": 1024,
    "mib": 1024**2,
    "gib": 1024**3,
    "tib": 1024**4,
}
_SIZE_UNITS = {**_BINARY_UNITS, **_DECIMAL_UNITS}
#: The binary spelling to recommend for each rejected decimal one.
_BINARY_SPELLING = {
    "k": "KiB",
    "kb": "KiB",
    "m": "MiB",
    "mb": "MiB",
    "g": "GiB",
    "gb": "GiB",
    "t": "TiB",
    "tb": "TiB",
}
_SIZE_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z]*)\s*$")

#: Stands in for "somewhere off this host" when there is no peer to route to.
#: RFC 5737 reserves it for documentation, so it names no real destination.
#: That costs nothing: connecting a datagram socket consults the routing table
#: without sending a packet.
_ROUTE_PROBE_ENDPOINT = ("192.0.2.1", 9)


def split_address(address: str) -> Optional[Tuple[str, int]]:
    """Split `host:port`, or return `None` if it is not in that form."""
    host, separator, port = address.rpartition(":")
    if not separator or not port.isdigit():
        return None
    return host.strip("[]"), int(port)


def local_address(peer: Optional[str] = None) -> str:
    """This host's address as something else on the pool's network reaches it.

    Every segment is registered under this address and the pool manifest names
    the master by it, so peers dial whatever comes back here. That rules out
    `gethostbyname(gethostname())`, which answers `127.0.1.1` on a host whose
    `/etc/hosts` maps its own name to loopback, as Ubuntu's default does. Such
    an answer leaves a multi-node pool unreachable while a single-node run
    keeps working.

    Args:
        peer: `host:port` of something this address has to be reachable from,
            usually the master. The route to it names the interface to report.
            The master itself has no peer to measure against and passes
            nothing, which falls back to the route off this host.

    Returns:
        A dotted-quad address, or the hostname lookup when there is no route
        at all. A deployment whose address cannot be derived this way pins it
        with `mooncake_store.local_hostname`.
    """
    endpoints = []
    if peer:
        endpoint = split_address(peer)
        if endpoint is not None:
            endpoints.append(endpoint)
    endpoints.append(_ROUTE_PROBE_ENDPOINT)
    for endpoint in endpoints:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                probe.connect(endpoint)
                address = probe.getsockname()[0]
        except OSError:
            # No route to it, or it is not an IPv4 address: try the next.
            continue
        if address and not address.startswith("127."):
            return address
    try:
        return socket.gethostbyname(socket.gethostname())
    except OSError:
        return "127.0.0.1"


class StoreRole(Enum):
    """Which directions of traffic this engine is allowed to drive.

    Traffic is separate from capacity: every role mounts the segment its config
    asks for, and the role says only what the engine then does with the pool.

    A disaggregated deployment typically runs context servers as `both` and
    generation servers as `capacity`: generated tokens are rarely a reused
    prefix, and prompt KV reaches decode over the cache transceiver rather than
    through the pool, so decode-side traffic would cost bandwidth for no hits.
    """

    PRODUCER = "producer"
    CONSUMER = "consumer"
    BOTH = "both"
    #: Mounts a segment and transfers nothing.
    CAPACITY = "capacity"

    @property
    def loads(self) -> bool:
        """Whether this role reads previously stored KV back onto the GPU."""
        return self in (StoreRole.CONSUMER, StoreRole.BOTH)

    @property
    def saves(self) -> bool:
        """Whether this role writes newly computed KV into the store."""
        return self in (StoreRole.PRODUCER, StoreRole.BOTH)

    @property
    def transfers(self) -> bool:
        """Whether this role moves KV at all.

        False only for `CAPACITY`, which short-circuits every transfer path
        including KV registration.
        """
        return self.loads or self.saves


def parse_size(value: Any, *, strict_units: bool = False) -> int:
    """Accept either a byte count or a suffixed string such as `"4GiB"`.

    Args:
        value: A byte count, or a magnitude with a unit suffix.
        strict_units: Reject `GB`/`MB`/`KB`/`TB` and their one-letter forms.
            Set this wherever the value comes from, or goes into, a file the
            vLLM connector may also read, since it scales those suffixes by
            1024 rather than 1000.

    Returns:
        The size in bytes.
    """
    if isinstance(value, bool):
        raise ValueError(f"expected a size, got {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    match = _SIZE_RE.match(str(value))
    if match is None:
        raise ValueError(f"cannot parse size {value!r}")
    magnitude, unit = match.groups()
    normalized = unit.lower()
    if strict_units and normalized in _DECIMAL_UNITS:
        raise ValueError(
            f"size {value!r} uses the ambiguous unit {unit!r}, which this "
            f"parser reads as a power of 1000 and vLLM's Mooncake parser reads "
            f"as a power of 1024. Write "
            f"{magnitude}{_BINARY_SPELLING[normalized]} for the binary size, "
            f"or a plain byte count; both mean the same thing to either engine."
        )
    scale = _SIZE_UNITS.get(normalized)
    if scale is None:
        raise ValueError(f"unknown size unit {unit!r} in {value!r}")
    return int(float(magnitude) * scale)


def _json_bool(raw: Dict[str, Any], name: str, default: bool, path: str) -> bool:
    """A JSON boolean setting, refusing anything else.

    `bool("false")` is True, so coercing a quoted value would silently turn on
    what the file meant to turn off.
    """
    value = raw.get(name, default)
    if not isinstance(value, bool):
        raise ValueError(f"{name}={value!r} in {path} must be true or false")
    return value


def _json_int(
    raw: Dict[str, Any], name: str, default: Optional[int], path: str, *, optional: bool = False
) -> Optional[int]:
    """A JSON integer setting, refusing anything else.

    `int(true)` is 1 and `int(2.7)` is 2, so coercing would silently turn
    `soft_pin_ttl_ms: true` into a 1 ms TTL. A missing or null optional
    setting stays None.
    """
    value = raw.get(name, default)
    if value is None and optional:
        return None
    # `bool` is a subclass of `int`, so test the exact type.
    if type(value) is not int:
        raise ValueError(f"{name}={value!r} in {path} must be a JSON integer")
    return value


def _json_number(raw: Dict[str, Any], name: str, path: str) -> Optional[float]:
    """An optional JSON number setting (integer or float, never a boolean)."""
    value = raw.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name}={value!r} in {path} must be a JSON number")
    return float(value)


def pool_config(llm_args: "TorchLlmArgs") -> Optional["MooncakeStoreConfig"]:
    """The `mooncake_store` block of `llm_args`, if the deployment set one.

    Every rank parses the same worker config, so this is how a rank reaches
    settings the process that rendered the client config could not pass it.
    """
    connector = llm_args.kv_connector_config
    return connector.mooncake_store if connector is not None else None


def local_reuse_backoff(llm_args: "TorchLlmArgs") -> Literal["off", "align"]:
    """How a local prefix match is handled ahead of the pool under a one-model draft.

    See `MooncakeStoreConfig.local_reuse_backoff`. It is an engine setting read
    from `llm_args` on every rank, not part of the rendered client config, so a
    deployment that inherits `MOONCAKE_CONFIG_PATH` without a `mooncake_store`
    block gets the field's default.

    Args:
        llm_args: The engine arguments every rank parses.

    Returns:
        `"off"` to drop the draft's reuse-match backoff, or `"align"` to keep it
        and align local matches down to a block boundary.
    """
    pool = pool_config(llm_args)
    return pool.local_reuse_backoff if pool is not None else "off"


def provisioned_config_path(run_dir: Optional[str]) -> Optional[str]:
    """The client config a server rendered into `run_dir`, if there is one.

    Ranks an external launcher started were already running when
    `provision_pool` exported `MOONCAKE_CONFIG_PATH`, so they read the config
    back from the run directory instead. That needs the config to have named
    the directory, since it otherwise defaults to a per-process temporary one.
    """
    if not run_dir:
        return None
    path = os.path.join(run_dir, CLIENT_CONFIG_NAME)
    return path if os.path.exists(path) else None


@dataclass(frozen=True)
class MooncakeStoreConnectorConfig:
    """Everything needed to open a store handle and name keys in it."""

    master_server_address: str
    metadata_server: str = DEFAULT_METADATA_SERVER
    protocol: str = "rdma"
    device_name: str = ""
    global_segment_size: int = DEFAULT_GLOBAL_SEGMENT_SIZE
    local_buffer_size: int = DEFAULT_LOCAL_BUFFER_SIZE
    local_hostname: Optional[str] = None
    tenant_id: Optional[str] = None
    role: StoreRole = StoreRole.BOTH
    #: Key namespace for the pool. Two deployments that should not share cache
    #: set different values; bump it after any change to page layout or
    #: contents.
    namespace: str = DEFAULT_NAMESPACE
    #: Checkpoint identity the keys are namespaced by; see
    #: :meth:`resolve_model_key`.
    model_key: Optional[str] = None
    #: How many page keys go into one store call. Bounds the size of a single
    #: RPC without bounding how much a request may transfer.
    transfer_batch_size: int = 64
    #: Pass pages through a pinned host buffer instead of registering the KV
    #: pools with Mooncake. Costs a copy each way, but works without GPUDirect
    #: RDMA, which registering device memory requires.
    stage_through_host: bool = False
    #: Pinned host memory per transfer direction under `stage_through_host`.
    #: It bounds how many pages one store call stages, not how large a page may
    #: be. With `async_load` the load direction's share is split evenly across
    #: the load workers.
    staging_buffer_bytes: int = DEFAULT_STAGING_BUFFER_BYTES
    #: Load a prefix the pool serves on background threads while the request
    #: waits outside the batch, instead of inside the executor iteration.
    #: Ignored unless the role reads the pool.
    async_load: bool = False
    #: Background load threads per rank when `async_load` is set, each with its
    #: own CUDA stream and, under `stage_through_host`, an equal share of
    #: `staging_buffer_bytes`.
    async_load_workers: int = 1
    #: Copy threads one asynchronous load over EGM is spread over. Mooncake
    #: issues a caller's NVLink copies on that thread's own stream, and one
    #: stream does not reach the link's bandwidth.
    egm_load_streams: int = 2
    #: Pages per store call on the load threads over EGM, or `None` for
    #: `transfer_batch_size`.
    egm_direct_batch: Optional[int] = None
    #: Soft-pin every page this server writes for this many milliseconds, or
    #: `None` to leave pages unpinned. Mooncake's first eviction pass refills a
    #: shortfall in shard order rather than by age, which punches holes into
    #: prefixes still in use; soft-pinned pages are evicted only by the second,
    #: age-ordered pass. Must not exceed the master's `--max_kv_soft_pin_ttl`,
    #: or the master refuses every put.
    soft_pin_ttl_ms: Optional[int] = None
    #: Put every page of a block, across layer groups and attention shards,
    #: into one eviction group, so the master evicts a block whole.
    group_blocks: bool = False
    #: Seconds between each rank's prefix-hole and load statistics lines, or
    #: `None` to count nothing.
    stats_interval: Optional[float] = None
    #: Put the pool behind the KV cache manager's host tier, which then writes
    #: to the pool only what it drops; see `chain.py`. Ignored unless the role
    #: writes.
    host_tier_chain: bool = False
    #: With `host_tier_chain`, remove the pool copy of a block a synchronous
    #: load brought into GPU pages, so each block lives in one tier; see
    #: `chain.py`. An asynchronous load keeps its pool copies.
    exclusive_pool: bool = False
    #: Seconds from such a load to the first try at removing the pool copy. A
    #: removal the master's read lease still covers is refused and retried, so
    #: this should outlast the lease.
    exclusive_delete_delay_s: float = DEFAULT_EXCLUSIVE_DELETE_DELAY_S

    def __post_init__(self) -> None:
        """Reject settings that would fail later, inside a transfer."""
        if not self.master_server_address:
            raise ValueError("master_server_address is required")
        if self.local_buffer_size <= 0:
            raise ValueError("local_buffer_size must be > 0")
        if self.global_segment_size < 0:
            raise ValueError("global_segment_size must be >= 0")
        if self.transfer_batch_size <= 0:
            raise ValueError("transfer_batch_size must be > 0")
        if self.staging_buffer_bytes <= 0:
            raise ValueError("staging_buffer_bytes must be > 0")
        if self.async_load_workers < 1:
            raise ValueError("async_load_workers must be >= 1")
        if self.egm_load_streams < 1:
            raise ValueError("egm_load_streams must be >= 1")
        if self.egm_direct_batch is not None and self.egm_direct_batch <= 0:
            raise ValueError("egm_direct_batch must be > 0, or absent for transfer_batch_size")
        if self.soft_pin_ttl_ms is not None and self.soft_pin_ttl_ms <= 0:
            raise ValueError(
                f"soft_pin_ttl_ms must be > 0, or absent to leave pages unpinned; "
                f"got {self.soft_pin_ttl_ms}"
            )
        if self.stats_interval is not None and not 0 < self.stats_interval < math.inf:
            raise ValueError(
                f"stats_interval must be a finite number of seconds > 0, or absent "
                f"to count nothing; got {self.stats_interval}"
            )
        if self.exclusive_pool and not self.host_tier_chain:
            raise ValueError("exclusive_pool needs host_tier_chain: true")
        if not 0 < self.exclusive_delete_delay_s < math.inf:
            raise ValueError(
                f"exclusive_delete_delay_s must be a finite number of seconds > 0; "
                f"got {self.exclusive_delete_delay_s}"
            )

    @property
    def capacity_only(self) -> bool:
        """Whether this rank lends memory without transferring any KV."""
        return not self.role.transfers

    @staticmethod
    def from_file(
        path: str, pool: Optional["MooncakeStoreConfig"] = None
    ) -> "MooncakeStoreConnectorConfig":
        """Read the topology from a vLLM-compatible Mooncake JSON config.

        Args:
            path: The client config.
            pool: The server's `mooncake_store` block, if it has one. A chain
                setting the config leaves out takes the block's value, so a
                config rendered by a launcher that predates the chain keys
                does not turn off a host tier the block asked for. A value the
                config states wins.
        """
        with open(path) as handle:
            raw = json.load(handle)
        role = str(raw.get("role", StoreRole.BOTH.value)).strip().lower()
        try:
            parsed_role = StoreRole(role)
        except ValueError as exc:
            known = ", ".join(member.value for member in StoreRole)
            raise ValueError(f"role={role!r} in {path} is not one of: {known}") from exc
        delete_delay_s = _json_number(raw, "exclusive_delete_delay_s", path)
        if delete_delay_s is None and pool is not None:
            delete_delay_s = getattr(pool, "exclusive_delete_delay_s", None)

        def chain_flag(name: str) -> bool:
            default = bool(getattr(pool, name, False)) if pool is not None else False
            return _json_bool(raw, name, default, path)

        return MooncakeStoreConnectorConfig(
            master_server_address=raw.get("master_server_address", ""),
            metadata_server=raw.get("metadata_server") or DEFAULT_METADATA_SERVER,
            protocol=raw.get("protocol", "rdma"),
            device_name=raw.get("device_name", ""),
            global_segment_size=parse_size(
                raw.get("global_segment_size", DEFAULT_GLOBAL_SEGMENT_SIZE), strict_units=True
            ),
            local_buffer_size=parse_size(
                raw.get("local_buffer_size", DEFAULT_LOCAL_BUFFER_SIZE), strict_units=True
            ),
            local_hostname=raw.get("local_hostname") or None,
            tenant_id=raw.get("tenant_id") or None,
            role=parsed_role,
            namespace=str(raw.get("namespace", DEFAULT_NAMESPACE)),
            model_key=raw.get("model_key") or None,
            transfer_batch_size=int(raw.get("transfer_batch_size", 64)),
            stage_through_host=_json_bool(raw, "stage_through_host", False, path),
            # A config provisioned for vLLM carries none of the staging,
            # asynchronous-load and chain settings below, and gets synchronous
            # loads through 1 GiB of staging. The chain settings it leaves out
            # come from the server's mooncake_store block, if any.
            staging_buffer_bytes=parse_size(
                raw.get("staging_buffer_bytes", DEFAULT_STAGING_BUFFER_BYTES), strict_units=True
            ),
            async_load=_json_bool(raw, "async_load", False, path),
            async_load_workers=_json_int(raw, "async_load_workers", 1, path),
            egm_load_streams=_json_int(raw, "egm_load_streams", 2, path),
            egm_direct_batch=_json_int(raw, "egm_direct_batch", None, path, optional=True),
            soft_pin_ttl_ms=_json_int(raw, "soft_pin_ttl_ms", None, path, optional=True),
            group_blocks=_json_bool(raw, "group_blocks", False, path),
            stats_interval=_json_number(raw, "stats_interval", path),
            host_tier_chain=chain_flag("host_tier_chain"),
            exclusive_pool=chain_flag("exclusive_pool"),
            exclusive_delete_delay_s=(
                DEFAULT_EXCLUSIVE_DELETE_DELAY_S if delete_delay_s is None else delete_delay_s
            ),
        )

    @staticmethod
    def resolve(llm_args: "TorchLlmArgs") -> "MooncakeStoreConnectorConfig":
        """The client config this rank should open, read from wherever it is.

        An inherited `MOONCAKE_CONFIG_PATH` wins, since it names a pool the
        deployment provisioned itself. Otherwise the config is the one this
        server rendered into `mooncake_store.run_dir`.
        """
        pool = pool_config(llm_args)
        run_dir = pool.run_dir if pool is not None else None
        path = os.getenv(CONFIG_PATH_ENV) or provisioned_config_path(run_dir)
        if not path:
            raise ValueError(
                f"The mooncake-store connector needs {CONFIG_PATH_ENV} set to a "
                "Mooncake JSON config (metadata_server, master_server_address, "
                "protocol, device_name, global_segment_size, local_buffer_size), "
                "or kv_connector_config.mooncake_store set so the server renders "
                "one. Set mooncake_store.run_dir as well if this rank was "
                "started by the launcher rather than spawned by the server, "
                "since it cannot inherit the path."
            )
        return MooncakeStoreConnectorConfig.from_file(path, pool)

    def with_store_transport(
        self, rank: int, environ: Optional[Mapping[str, str]] = None
    ) -> Tuple["MooncakeStoreConnectorConfig", int]:
        """This config as the store's transport needs it, and the store bytes
        this rank stands for.

        On an NVLink pool (``protocol: nvlink``) the connector mounts no
        segment of its own (the store host donor provides those bytes as EGM,
        see `store_host_donor.adopt_store_segment`) and copies pages between
        EGM and the KV pool directly, with no staging. Every changed key is
        logged. Otherwise the config comes back unchanged, unless the store
        host donor lends over NVLink: a store with mixed protocols places pages
        where readers cannot reach them.
        """
        from tensorrt_llm.logger import logger

        from ...store_host_donor import EGM_PROTOCOL, EGM_TAG, active_donor, latch_egm_environment

        if self.protocol != EGM_PROTOCOL:
            donor = active_donor()
            if donor is not None and donor.egm:
                raise ValueError(
                    f"store_host_donor lends over {EGM_PROTOCOL} but the Mooncake config "
                    f"names protocol {self.protocol!r}; set protocol {EGM_PROTOCOL!r} in both"
                )
            return self, self.global_segment_size
        donor = active_donor()
        if donor is not None and not donor.egm:
            raise ValueError(
                f"The Mooncake config names protocol {EGM_PROTOCOL!r} but store_host_donor "
                f"lends over {donor.protocol!r}; set protocol {EGM_PROTOCOL!r} in both"
            )
        if self.tenant_id:
            raise ValueError(
                f"An {EGM_PROTOCOL} pool is served from store host donor clients, "
                "which carry no tenant_id; drop tenant_id"
            )
        latched = latch_egm_environment(None if environ is None else dict(environ))
        overrides = {
            "device_name": "",
            # Zero keeps Mooncake off its CPU memcpy path, which a GPU page
            # cannot take.
            "global_segment_size": 0,
            "stage_through_host": False,
        }
        changed = {
            key: [getattr(self, key), value]
            for key, value in overrides.items()
            if getattr(self, key) != value
        }
        record = {
            "role": "connector",
            "rank": rank,
            "store_bytes": self.global_segment_size,
            "changed": changed,
            "env": latched,
        }
        logger.warning(f"{EGM_TAG}_ENGAGED {json.dumps(record, sort_keys=True)}")
        return dataclasses.replace(self, **overrides), self.global_segment_size

    def resolve_model_key(self, model: Any) -> str:
        """The model identity to namespace keys by.

        Deliberately has no default. Deriving one from the model path would let
        two checkpoints that share a directory name, such as `org-a/model` and
        `org-b/model`, agree on a namespace while disagreeing on what the pages
        mean, and each would read the other's KV as its own.
        """
        if self.model_key:
            return self.model_key
        raise ValueError(
            f"The mooncake-store connector needs a model key to namespace its "
            f"pool keys by, and there is no safe default: set the model_key "
            f"field of the Mooncake JSON config. Give it a value that "
            f"separates this checkpoint from any other an engine sharing the "
            f"pool might load, rather than one derived from {model!r}."
        )
