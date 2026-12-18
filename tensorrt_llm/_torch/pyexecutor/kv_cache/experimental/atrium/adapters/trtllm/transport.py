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
"""How a rank reaches a source (or a destination) of KV bytes: one table, (source kind, relation to the reader) ->
path. Every transport decision of the rank asks ``transport`` (stores.py ``_transport``: the classification of a
location or arena of its READY, then this table): its landings, a generation rank's prefix landing, its moves'
reads and writes, the export epoch's word reads, an attention-TP context member's plan check, the NIC warm-up, the
owner-boot handles. A new source kind or topology fills its row here, and tests/adapters/trtllm/test_transport.py
(the conformance matrix) fails until it does.

Source kinds (``KINDS``):

- ``OWN_GPU``: this rank's own GPU pools;
- ``CTX_GPU``: another GPU location whose role is not generation: its pools have a FABRIC export, imported over
  NVLink inside one NVLink fabric domain. A readable attention-TP instance's location is classified by its role as a
  whole (its landing's label, its members' export epoch words);
- ``GEN_GPU``: a generation GPU's pools: registered with its NIC agent, read by GPUDirect RDMA, never over its NVLink
  (its decode steps would pay);
- ``INSTANCE_GPU``: a readable attention-TP instance's pages, read member by member from each member's HBM (head
  slices, gathered into whole pages: gather.py);
- ``OWN_ARENA``: this process's own host arena;
- ``FABRIC_ARENA``: another process's host arena, with its FABRIC export;
- ``GANG_ARENA``: an attention-TP instance's host domain (its members' arenas; no export of its own). Its row answers
  for the domain as a whole (its landing's label, its members' export epoch words); its pages are read from each
  member's arena, a FABRIC_ARENA (gather.py);
- ``HOSTD_ARENA``: a host daemon's arena: anonymous memory registered with the NICs only, without a fabric export (or
  one it lends that this rank has not mapped);
- ``SHARED_ARENA``: a host daemon's arena of the reader's node that it lends (a memfd) and that this rank mapped
  read-only and registered with CUDA (hostdshared.py, TRTLLM_ATRIUM_HOSTD_SHARED=1): read over C2C. A source kind
  only: as a destination (a write) it is a ``HOSTD_ARENA`` (stores.py ``_source``, ``write``), and in any other
  relation its row is that one's.

Relations of the source to the reader (``RELATIONS``), in the order the rank tells them apart:

- ``SAME_GPU``: the reader's own GPU;
- ``NODE_GPU``: another GPU of the reader's node;
- ``NODE_HOST``: the host memory of the reader's node (whatever its fabric domain says: a node whose EGM is off,
  ``host_fabric`` False, has a ``host:<node>`` domain of its own, and its own GPUs still reach it over C2C);
- ``FABRIC``: another node of the reader's NVLink fabric domain;
- ``FABRIC_GEN``: a generation node's host, another node of that domain (the fabric path to it crosses that node's
  GPUs, so the configuration chooses: ``gen_host_path``);
- ``OTHER_DOMAIN``: another NVLink fabric domain (a ``host:<node>`` domain included): only the NICs join them.

Paths (``PATHS``): ``LOCAL``, a copy on the reader's own GPU (no mapping, no NIC); ``CE``, the copy engines through
a mapping (the own arena; C2C to its node's host; a FABRIC import over NVLink); ``NIC``, a one-sided NIC transfer
(GPUDirect RDMA for GPU memory; the backend stripes one over both rails where both sides have a second agent) whose
peer is never this process's own agent (NIXL refuses that); ``REFUSE``, no path (a cell the topology never makes: a
caller that meets it fails that transfer). ``GEN_HOST_PATH`` in a cell: ``gen_host_path`` decides ("nic": NIC,
"fabric": CE)."""

__all__ = ["KINDS", "RELATIONS", "PATHS", "TABLE", "transport", "label"]

OWN_GPU, CTX_GPU, GEN_GPU, INSTANCE_GPU = "own_gpu", "ctx_gpu", "gen_gpu", "instance_gpu"
OWN_ARENA, FABRIC_ARENA, GANG_ARENA, HOSTD_ARENA = "own_arena", "fabric_arena", "gang_arena", "hostd_arena"
SHARED_ARENA = "shared_arena"
KINDS = (OWN_GPU, CTX_GPU, GEN_GPU, INSTANCE_GPU, OWN_ARENA, FABRIC_ARENA, GANG_ARENA, HOSTD_ARENA, SHARED_ARENA)
GPUS = frozenset((OWN_GPU, CTX_GPU, GEN_GPU, INSTANCE_GPU))

SAME_GPU, NODE_GPU, NODE_HOST, FABRIC, FABRIC_GEN, OTHER_DOMAIN = (
    "same_gpu", "node_gpu", "node_host", "fabric", "fabric_gen", "other_domain")
RELATIONS = (SAME_GPU, NODE_GPU, NODE_HOST, FABRIC, FABRIC_GEN, OTHER_DOMAIN)

LOCAL, CE, NIC, REFUSE = "local", "ce", "nic", "refuse"
PATHS = (LOCAL, CE, NIC, REFUSE)
GEN_HOST_PATH = "gen_host_path"

#: (kind, relation) -> path: every cell of KINDS x RELATIONS, each row in the order of RELATIONS
TABLE = {(k, r): p for k, row in (
    #               SAME_GPU  NODE_GPU  NODE_HOST  FABRIC  FABRIC_GEN     OTHER_DOMAIN
    (OWN_GPU,      (LOCAL,    REFUSE,   REFUSE,    REFUSE, REFUSE,        REFUSE)),
    (CTX_GPU,      (REFUSE,   CE,       REFUSE,    CE,     REFUSE,        NIC)),
    (GEN_GPU,      (REFUSE,   NIC,      REFUSE,    NIC,    REFUSE,        NIC)),
    (INSTANCE_GPU, (REFUSE,   NIC,      REFUSE,    NIC,    REFUSE,        NIC)),
    (OWN_ARENA,    (REFUSE,   REFUSE,   CE,        REFUSE, REFUSE,        REFUSE)),
    (FABRIC_ARENA, (REFUSE,   REFUSE,   CE,        CE,     GEN_HOST_PATH, NIC)),
    (GANG_ARENA,   (REFUSE,   REFUSE,   CE,        CE,     NIC,           NIC)),
    (HOSTD_ARENA,  (REFUSE,   REFUSE,   NIC,       NIC,    NIC,           NIC)),
    (SHARED_ARENA, (REFUSE,   REFUSE,   CE,        NIC,    NIC,           NIC)),
) for r, p in zip(RELATIONS, row)}


def transport(kind: str, relation: str, gen_host_path: str = "nic") -> str:
    """The path a reader takes to a source of ``kind`` in ``relation`` to it (``gen_host_path``: the rank's
    configuration, "nic" or "fabric")."""
    p = TABLE[(kind, relation)]
    if p == GEN_HOST_PATH:
        return NIC if gen_host_path == "nic" else CE
    return p


def label(kind: str, relation: str, path: str, role: str = "?") -> str:
    """The rank's name of that path (its counters load_bytes_<name>, move_bytes_<name>; rankstate._MX_PATH): one that
    starts with "nic" goes over the NIC. ``role``: a GPU source's location role."""
    if kind == OWN_GPU:
        return "self"
    if kind == OWN_ARENA:
        return "host_own"
    if kind in GPUS:
        if kind == GEN_GPU:
            return "nic_gpu_gen"
        if relation == OTHER_DOMAIN:
            return "nic_gpu_remote"
        return f"gpu_{role}_{'node' if relation == NODE_GPU else 'remote'}"
    if relation == NODE_HOST:
        return "nic_host_node" if path == NIC else "host_node"
    if relation == OTHER_DOMAIN:
        return "nic_host_remote"
    if path == NIC:
        return "nic_host_gen"
    return "host_gen_fabric" if relation == FABRIC_GEN else "host_remote"
