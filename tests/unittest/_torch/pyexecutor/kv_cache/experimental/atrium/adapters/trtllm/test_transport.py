# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The transport table (atrium/adapters/trtllm/transport.py) as a conformance matrix. Every (source kind, relation)
cell has its expected path here, written down apart from the table: the test fails when the table has a cell the
matrix does not, or the other way round, so a new source kind or topology fills its row in both. Each cell a topology
can make is also built, for a context reader and for a generation reader: a rank's READY state in which that source
exists, classified by the rank (stores._source) and asked through every wrapper its callers use (_transport,
_needs_nic, _via_nic, _gpu_via_nic, _path). A lent host daemon arena this rank mapped (SHARED_ARENA) is a source kind only:
as a destination (a write) the same arena is a HOSTD_ARENA, which every cell's write check asserts."""
import itertools
import types

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import transport as T
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.stores import Stores

L, C, N, X = T.LOCAL, T.CE, T.NIC, T.REFUSE
#: a cell that gen_host_path decides: {gen_host_path: path}
BY_GEN_HOST_PATH = {"nic": N, "fabric": C}

#: the expected path of every cell (X: no path, a cell the topology never makes)
EXPECTED = {
    (T.OWN_GPU, T.SAME_GPU): L,
    (T.OWN_GPU, T.NODE_GPU): X,
    (T.OWN_GPU, T.NODE_HOST): X,
    (T.OWN_GPU, T.FABRIC): X,
    (T.OWN_GPU, T.FABRIC_GEN): X,
    (T.OWN_GPU, T.OTHER_DOMAIN): X,
    (T.CTX_GPU, T.SAME_GPU): X,
    (T.CTX_GPU, T.NODE_GPU): C,  # (FABRIC import of its pools, NVLink)
    (T.CTX_GPU, T.NODE_HOST): X,
    (T.CTX_GPU, T.FABRIC): C,
    (T.CTX_GPU, T.FABRIC_GEN): X,
    (T.CTX_GPU, T.OTHER_DOMAIN): N,  # (GPUDirect RDMA: no fabric handle imports across domains)
    (T.GEN_GPU, T.SAME_GPU): X,
    (T.GEN_GPU, T.NODE_GPU): N,  # (never over a generation GPU's NVLink)
    (T.GEN_GPU, T.NODE_HOST): X,
    (T.GEN_GPU, T.FABRIC): N,
    (T.GEN_GPU, T.FABRIC_GEN): X,
    (T.GEN_GPU, T.OTHER_DOMAIN): N,
    (T.INSTANCE_GPU, T.SAME_GPU): X,
    (T.INSTANCE_GPU, T.NODE_GPU): N,  # (each member's HBM, gathered)
    (T.INSTANCE_GPU, T.NODE_HOST): X,
    (T.INSTANCE_GPU, T.FABRIC): N,
    (T.INSTANCE_GPU, T.FABRIC_GEN): X,
    (T.INSTANCE_GPU, T.OTHER_DOMAIN): N,
    (T.OWN_ARENA, T.SAME_GPU): X,
    (T.OWN_ARENA, T.NODE_GPU): X,
    (T.OWN_ARENA, T.NODE_HOST): C,
    (T.OWN_ARENA, T.FABRIC): X,
    (T.OWN_ARENA, T.FABRIC_GEN): X,
    (T.OWN_ARENA, T.OTHER_DOMAIN): X,
    (T.FABRIC_ARENA, T.SAME_GPU): X,
    (T.FABRIC_ARENA, T.NODE_GPU): X,
    (T.FABRIC_ARENA, T.NODE_HOST): C,  # (C2C, a host:<node> domain of its own node included)
    (T.FABRIC_ARENA, T.FABRIC): C,
    (T.FABRIC_ARENA, T.FABRIC_GEN): BY_GEN_HOST_PATH,
    (T.FABRIC_ARENA, T.OTHER_DOMAIN): N,
    (T.GANG_ARENA, T.SAME_GPU): X,
    (T.GANG_ARENA, T.NODE_GPU): X,
    (T.GANG_ARENA, T.NODE_HOST): C,
    (T.GANG_ARENA, T.FABRIC): C,
    (T.GANG_ARENA, T.FABRIC_GEN): N,  # (no export of its own: whatever gen_host_path says)
    (T.GANG_ARENA, T.OTHER_DOMAIN): N,
    (T.HOSTD_ARENA, T.SAME_GPU): X,
    (T.HOSTD_ARENA, T.NODE_GPU): X,
    (T.HOSTD_ARENA, T.NODE_HOST): N,  # (no fabric export, on the reader's own node too: the daemon's NIC agent)
    (T.HOSTD_ARENA, T.FABRIC): N,
    (T.HOSTD_ARENA, T.FABRIC_GEN): N,
    (T.HOSTD_ARENA, T.OTHER_DOMAIN): N,
    (T.SHARED_ARENA, T.SAME_GPU): X,
    (T.SHARED_ARENA, T.NODE_GPU): X,
    (T.SHARED_ARENA, T.NODE_HOST): C,  # (its mapping, registered with CUDA: C2C, as the rank's own arena)
    (T.SHARED_ARENA, T.FABRIC): N,  # (every other relation as HOSTD_ARENA's: a rank maps its own node's only)
    (T.SHARED_ARENA, T.FABRIC_GEN): N,
    (T.SHARED_ARENA, T.OTHER_DOMAIN): N,
}


def expected(cell, gen_host_path):
    p = EXPECTED[cell]
    return p[gen_host_path] if isinstance(p, dict) else p


def test_the_matrix_and_the_table_have_every_cell_and_only_those():
    cells = set(itertools.product(T.KINDS, T.RELATIONS))
    assert set(EXPECTED) == cells, sorted(cells ^ set(EXPECTED))
    assert set(T.TABLE) == cells, sorted(cells ^ set(T.TABLE))
    assert {p for c in cells for g in BY_GEN_HOST_PATH for p in [T.transport(*c, gen_host_path=g)]} <= set(T.PATHS)


@pytest.mark.parametrize("gen_host_path", sorted(BY_GEN_HOST_PATH))
@pytest.mark.parametrize("cell", sorted(EXPECTED), ids="-".join)
def test_every_cell_takes_its_path(cell, gen_host_path):
    assert T.transport(*cell, gen_host_path=gen_host_path) == expected(cell, gen_host_path)


# ------------------------------------------------------------------------------------- the cells a rank builds
#: the reader: location 0 on node 0 of NVLink fabric domain "A"; node 1 a ctx node, node 2 a generation node, both of
#: "A"; node 5 of domain "B"; node 7 of "A" whose EGM is off (its host: a "host:7" domain of its own)
LOCS = {
    1: ("ctx", 0, "A"), 2: ("ctx", 1, "A"), 3: ("ctx", 5, "B"),
    4: ("gen", 0, "A"), 5: ("gen", 2, "A"), 6: ("gen", 5, "B"),
}
#: arena index -> (kind of arena, node, its domain)
ARENAS = {
    0: ("own", 0, "A"),
    1: ("fabric", 0, "A"), 2: ("fabric", 1, "A"), 3: ("fabric", 2, "A"), 4: ("fabric", 5, "B"),
    5: ("fabric", 7, "host:7"), 6: ("fabric", 0, "host:0"),
    10: ("gang", 0, "A"), 11: ("gang", 1, "A"), 12: ("gang", 2, "A"), 13: ("gang", 5, "B"),
    20: ("hostd", 0, "A"), 21: ("hostd", 1, "A"), 22: ("hostd", 2, "A"), 23: ("hostd", 5, "B"),
    24: ("hostd", 7, "host:7"),
    # (host daemon arenas the reader maps: its own node's, and, as a defence of the table only, others a reader never
    # maps)
    30: ("shared", 0, "A"), 31: ("shared", 1, "A"), 32: ("shared", 2, "A"), 33: ("shared", 5, "B"),
    34: ("shared", 0, "host:0"),
}
#: (kind, relation) -> the sources (location, arena) of that cell in the reader's state
BUILT = {
    (T.OWN_GPU, T.SAME_GPU): [(0, None)],
    (T.CTX_GPU, T.NODE_GPU): [(1, None)], (T.CTX_GPU, T.FABRIC): [(2, None)], (T.CTX_GPU, T.OTHER_DOMAIN): [(3, None)],
    (T.GEN_GPU, T.NODE_GPU): [(4, None)], (T.GEN_GPU, T.FABRIC): [(5, None)], (T.GEN_GPU, T.OTHER_DOMAIN): [(6, None)],
    (T.OWN_ARENA, T.NODE_HOST): [(100, 0)],
    (T.FABRIC_ARENA, T.NODE_HOST): [(100, 1), (100, 6)], (T.FABRIC_ARENA, T.FABRIC): [(101, 2)],
    (T.FABRIC_ARENA, T.FABRIC_GEN): [(102, 3)], (T.FABRIC_ARENA, T.OTHER_DOMAIN): [(105, 4), (107, 5)],
    (T.GANG_ARENA, T.NODE_HOST): [(100, 10)], (T.GANG_ARENA, T.FABRIC): [(101, 11)],
    (T.GANG_ARENA, T.FABRIC_GEN): [(102, 12)], (T.GANG_ARENA, T.OTHER_DOMAIN): [(105, 13)],
    (T.HOSTD_ARENA, T.NODE_HOST): [(100, 20)], (T.HOSTD_ARENA, T.FABRIC): [(101, 21)],
    (T.HOSTD_ARENA, T.FABRIC_GEN): [(102, 22)], (T.HOSTD_ARENA, T.OTHER_DOMAIN): [(105, 23), (107, 24)],
    (T.SHARED_ARENA, T.NODE_HOST): [(100, 30), (100, 34)], (T.SHARED_ARENA, T.FABRIC): [(101, 31)],
    (T.SHARED_ARENA, T.FABRIC_GEN): [(102, 32)], (T.SHARED_ARENA, T.OTHER_DOMAIN): [(105, 33)],
}


class Mapped:
    """The reader's mappings of lent host daemon arenas (hostdshared.SharedArenas, as stores.py asks it)."""

    def __init__(self, idx):
        self.idx = set(idx)

    def mapped(self, i):
        return i in self.idx


class Reader(Stores):
    """A rank's READY state (stores.py reads nothing else to choose a path)."""

    def __init__(self, role, gen_host_path):
        self.role, self.loc, self.node, self.own_arena = role, 0, 0, 0
        self.cfg = types.SimpleNamespace(gen_host_path=gen_host_path)
        self.locs = {0: {"id": 0, "role": role, "node": 0, "fabric": "A"}}
        self.locs.update({i: {"id": i, "role": r, "node": n, "fabric": f} for i, (r, n, f) in LOCS.items()})
        self.host_locs = {100 + n: n for n in (0, 1, 2, 5, 7)}
        self.gen_nodes = {2, 5} | ({0} if role == "gen" else set())
        self.arenas = {}
        for i, (kind, node, fabric) in ARENAS.items():
            a = {"idx": i, "node": node, "fabric": fabric, "owner": f"{kind}-{i}", "nic": b"nic-%d" % i}
            if kind in ("own", "fabric"):
                a["blob"] = b"blob-%d" % i
            elif kind == "gang":
                a["blob"], a["gang"] = None, [i + 100]
            self.arenas[i] = a
        self.hshared = Mapped(i for i, (kind, _, _) in ARENAS.items() if kind == "shared")


def test_every_cell_a_rank_can_meet_is_built_here():
    """Every cell with a path is built for the readers below, but a readable instance's (its location is classified
    by its role as a whole; its pages' reads, member by member, are gather.py's)."""
    want = {c for c in EXPECTED if EXPECTED[c] != X and c[0] != T.INSTANCE_GPU}
    assert set(BUILT) == want, sorted(set(BUILT) ^ want)


@pytest.mark.parametrize("gen_host_path", sorted(BY_GEN_HOST_PATH))
@pytest.mark.parametrize("role", ["ctx", "gen"])
def test_a_reader_classifies_each_source_into_its_cell_and_takes_its_path(role, gen_host_path):
    r = Reader(role, gen_host_path)
    for cell, sources in sorted(BUILT.items()):
        path = expected(cell, gen_host_path)
        for src_loc, arena in sources:
            what = (role, gen_host_path, cell, src_loc, arena)
            assert r._source(src_loc, arena) == cell, what
            assert r._transport(src_loc, arena) == path, what
            assert r._needs_nic(src_loc, arena) == (path == N), what
            if arena is not None:
                assert r._via_nic(arena) == (path == N), what
                # (written, an arena is never a SHARED_ARENA: its mapping is read-only)
                kind, rel = r._source(src_loc, arena, write=True)
                wcell = (T.HOSTD_ARENA if cell[0] == T.SHARED_ARENA else cell[0], rel)
                assert (kind, rel) == wcell and rel == cell[1], what
                assert r._via_nic(arena, write=True) == (expected(wcell, gen_host_path) == N), what
                assert r._path(src_loc, arena, write=True).startswith("nic") == (expected(wcell, gen_host_path) == N)
            else:
                assert r._gpu_via_nic(src_loc) == (path == N), what
            assert r._path(src_loc, arena).startswith("nic") == (path == N), what
