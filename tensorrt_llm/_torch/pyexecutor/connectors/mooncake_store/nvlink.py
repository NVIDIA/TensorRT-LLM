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
"""A Mooncake store pool whose every participant speaks NVLink.

On a Grace system the GPUs reach host memory through NVLink-C2C and the NVLink
fabric when that memory is allocated as EGM (extended GPU memory: a
``cuMemCreate`` allocation on a host NUMA node). A pool whose segments are all
EGM therefore needs no RDMA at all: the store host donor provides the segments
(``store_host_donor.protocol: nvlink``), and the ``mooncake-store`` connector
copies pages between them and the KV cache over NVLink, with the KV pool as a
plain local pointer and nothing registered (a client config with
``protocol: nvlink``).

Every client of such a pool installs only Mooncake's classic NVLink transport,
which this module fixes in the process environment Mooncake reads before the
first client is set up.
"""

import os
import threading
from typing import Any, Dict, MutableMapping, Optional

from tensorrt_llm.logger import logger

__all__ = [
    "NVLINK_PROTOCOL",
    "egm_setup_config",
    "latch_nvlink_environment",
    "note_nvlink_client",
    "require_egm_store_pool",
]

NVLINK_PROTOCOL = "nvlink"
LOG_TAG = "MOONCAKE_NVLINK"

#: Mooncake's process environment for the classic NVLink transport: no
#: transport auto-discovery (it would install RDMA as well), the classic
#: transfer engine rather than TENT or TEv1, no parallel memory registration,
#: and the C++ store backend.
_ENV_SET = {
    "MC_MS_AUTO_DISC": "0",
    "MC_USE_TENT": "0",
    "MC_USE_TEV1": "0",
    "MC_ENABLE_PARALLEL_REG_MR": "0",
    "MOONCAKE_STORE_BACKEND": "cpp",
}
#: Variables that select another NVLink path (IPC, multi-node NVLink, device
#: affinity, transport filters), dropped so every client takes the same one.
_ENV_POP = (
    "MC_USE_NVLINK_IPC",
    "MC_FORCE_MNNVL",
    "MC_INTRANODE_NVLINK",
    "MC_TE_FILTERS",
    "MC_ENABLE_DEST_DEVICE_AFFINITY",
)

_STATE = {"clients": 0}
_STATE_LOCK = threading.Lock()


def note_nvlink_client() -> None:
    """Record that this process set up a Mooncake client under the NVLink environment."""
    with _STATE_LOCK:
        _STATE["clients"] += 1


def latch_nvlink_environment(environ: Optional[MutableMapping[str, str]] = None) -> Dict[str, Any]:
    """Fix the process environment the NVLink transport needs. Idempotent.

    Mooncake reads it when a client is set up, so it must be in place before
    the first client of the process. Returns what it changed.

    Raises:
        RuntimeError: When a change is needed after this process already set
            up a client under it, since that client kept the old values.
    """
    environ = os.environ if environ is None else environ
    changed = {
        name: [environ.get(name), value]
        for name, value in _ENV_SET.items()
        if environ.get(name) != value
    }
    popped = [name for name in _ENV_POP if name in environ]
    with _STATE_LOCK:
        if (changed or popped) and _STATE["clients"] > 0:
            raise RuntimeError(
                f"{LOG_TAG}: the Mooncake environment changed ({sorted(changed) + popped}) after "
                "a client was set up; it must be fixed before the first client"
            )
        for name, value in _ENV_SET.items():
            environ[name] = value
        for name in popped:
            environ.pop(name, None)
    if changed or popped:
        logger.info(f"{LOG_TAG}: set {changed}, removed {popped}")
    return {"set": changed, "popped": popped}


def require_egm_store_pool(store_type: Any = None) -> None:
    """Raise unless the Mooncake binding can allocate EGM segments.

    The dictionary form of ``setup`` ignores keys it does not know, so only
    its documentation tells a wheel with the EGM store pool from one without.
    """
    if store_type is None:
        try:
            from mooncake.store import MooncakeDistributedStore as store_type
        except ImportError as error:
            raise RuntimeError(
                f"{LOG_TAG}: an nvlink pool needs the Mooncake Python bindings "
                "(mooncake-transfer-engine-cuda13)"
            ) from error
    doc = getattr(getattr(store_type, "setup", None), "__doc__", None) or ""
    missing = [key for key in ("enable_egm_store_pool", "egm_numa_nodes") if key not in doc]
    if missing:
        raise RuntimeError(
            f"{LOG_TAG}: this Mooncake wheel cannot allocate EGM segments (setup lacks "
            f"{missing}); an nvlink pool has no RDMA fallback"
        )


def egm_setup_config(
    *, hostname: str, master: str, metadata_server: str, size: int, numa_node: int
) -> Dict[str, str]:
    """The dictionary ``setup`` takes for a client that provides one EGM segment.

    ``egm_numa_nodes`` names the host NUMA node explicitly: Mooncake's
    ``auto`` would follow the visible GPUs instead. The client transfers
    nothing itself, so it has no transfer buffer.
    """
    return {
        "local_hostname": hostname,
        "metadata_server": metadata_server,
        "master_server_addr": master,
        "protocol": NVLINK_PROTOCOL,
        "rdma_devices": "",
        "global_segment_size": str(size),
        "local_buffer_size": "0",
        "enable_egm_store_pool": "true",
        "egm_numa_nodes": str(numa_node),
    }
