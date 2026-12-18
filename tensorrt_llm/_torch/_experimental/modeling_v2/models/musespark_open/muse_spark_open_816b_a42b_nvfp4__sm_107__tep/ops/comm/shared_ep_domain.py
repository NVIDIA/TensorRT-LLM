# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The shared expert-parallel domain (``shared_ep``): the ``G * d`` ranks of ``d`` attention groups of ``G`` ranks each
(``G`` 4, 8 or 16: TEP4 / TEP8 / TEP16 groups), as the one communicator the ``shared_ep_*`` ops allocate their fabric
buffers over.

Domain rank ``G * g + r`` is rank ``r`` of group ``g``. Two forms behind one interface (``Get_rank``, ``Get_size``,
``Barrier``, ``mcast_buffer``):

* an MPI communicator holding every group (one MPI world: the op tests, or a launcher that splits ``COMM_WORLD``);
* a rendezvous across separate TEP8 servers, one MPI world each (the ``d`` decode workers of a disaggregated
  deployment): domain rank 0 hosts a TCP store and publishes its address in a file of a shared directory, every rank
  joins a Gloo process group over it, and the multicast allocations exchange their fabric handles through that group
  (the same ``McastGPUBuffer`` constructor the Ray path uses). The ranks must share one NVLink domain (one rack, one
  job: the fabric handles import through the job's IMEX channel).
"""

from __future__ import annotations

import os
import socket
import time
from datetime import timedelta
from typing import Optional

import torch

#: The attention group's size when the caller names none (TEP8 groups).
GROUP = 8
#: The attention group sizes the ``shared_ep_*`` ops serve.
GROUP_SIZES = (4, 8, 16)
_ADDR_FILE = "shared_ep_store.addr"


def _host_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
    except OSError:
        return socket.gethostbyname(socket.gethostname())


class SharedEpDomain:
    """One rank's view of the domain. ``comm``: an mpi4py communicator of the whole domain (group-major rank order);
    or, without it, the rendezvous: ``directory`` (shared by every rank, fresh per deployment), ``groups``, this
    rank's ``group`` and ``group_rank``. ``group_size``: the ranks of one attention group (``GROUP_SIZES``).
    Construction is collective over the domain."""

    def __init__(
        self,
        comm=None,
        *,
        directory: Optional[str] = None,
        groups: Optional[int] = None,
        group: Optional[int] = None,
        group_rank: Optional[int] = None,
        timeout_s: float = 1800.0,
        group_size: int = GROUP,
    ):
        assert group_size in GROUP_SIZES, f"shared_ep: attention groups of {group_size} ranks"
        _mcast_guard.probe()  # MUSESPARK_OPEN_MCAST_GUARD: fail fast on a rack whose multicast capacity is exhausted
        self.comm = comm
        self.pg = None
        self._store = None
        self.group_size = int(group_size)
        if comm is not None:
            self.rank, self.size = comm.Get_rank(), comm.Get_size()
            assert self.size % self.group_size == 0, (
                f"shared_ep: {self.size} ranks in groups of {group_size}"
            )
            return
        assert directory and groups and group is not None and group_rank is not None
        self.size = int(groups) * self.group_size
        self.rank = int(group) * self.group_size + int(group_rank)
        import torch.distributed as dist

        timeout = timedelta(seconds=timeout_s)
        path = os.path.join(directory, _ADDR_FILE)
        if self.rank == 0:
            store = dist.TCPStore(_host_ip(), 0, self.size, True, timeout, wait_for_workers=False)
            tmp = f"{path}.{os.getpid()}.tmp"
            with open(tmp, "w") as f:
                f.write(f"{_host_ip()}:{store.port}\n")
            os.replace(tmp, path)
        else:
            t0 = time.monotonic()
            while not os.path.exists(path):
                if time.monotonic() - t0 > timeout_s:
                    raise TimeoutError(
                        f"shared_ep domain: no store address in {path} after {timeout_s:.0f} s"
                    )
                time.sleep(0.5)
            host, port = open(path).read().split()[0].rsplit(":", 1)
            store = dist.TCPStore(host, int(port), self.size, False, timeout)
        self._store = store
        self.pg = _gloo_group(dist.PrefixStore("shared_ep", store), self.rank, self.size, timeout)
        self.Barrier()

    def Get_rank(self) -> int:  # noqa: N802 - mpi4py's names: the ops take either form
        return self.rank

    def Get_size(self) -> int:  # noqa: N802
        return self.size

    def Barrier(self) -> None:  # noqa: N802
        if self.comm is not None:
            self.comm.Barrier()
        else:
            self.pg.barrier().wait()

    def mcast_buffer(self, nbytes: int):
        """A fabric multicast allocation of ``nbytes`` on every domain rank (``McastGPUBuffer``)."""
        return mcast_buffer(self, nbytes)

    def allgather(self, obj):
        """Every rank's ``obj`` (picklable), in domain rank order (collective)."""
        if self.comm is not None:
            return self.comm.allgather(obj)
        import pickle  # nosec B403 - only loads payloads this job's own ranks wrote to its TCPStore

        self._seq = getattr(self, "_seq", 0) + 1
        key = f"shared_ep/ag{self._seq}"
        self._store.set(f"{key}/{self.rank}", pickle.dumps(obj))
        return [
            pickle.loads(self._store.get(f"{key}/{r}"))  # nosec B301 - written by this job's ranks
            for r in range(self.size)
        ]


def _gloo_group(store, rank: int, size: int, timeout):
    """A ``torch.distributed.ProcessGroup`` with a Gloo backend over ``store`` (as ``new_group`` builds one), not
    registered as the default group: ``McastGPUBuffer`` takes a ``ProcessGroup``, not a bare backend."""
    import torch.distributed as dist

    backend = dist.ProcessGroupGloo(store, rank, size, timeout)
    pg = dist.ProcessGroup(store, rank, size)
    kind = dist.ProcessGroup.BackendType.GLOO
    pg._set_default_backend(kind)
    pg._register_backend(torch.device("cpu"), kind, backend)
    return pg


def as_domain(comm, group_size: int = GROUP) -> SharedEpDomain:
    """``comm`` as a domain: itself, or an mpi4py communicator wrapped (groups of ``group_size`` ranks)."""
    return comm if isinstance(comm, SharedEpDomain) else SharedEpDomain(comm, group_size=group_size)


def group_size_of(comm, default: int = GROUP) -> int:
    """The attention group size of ``comm``: a domain's own, else ``default`` (an mpi4py communicator carries none)."""
    return int(getattr(comm, "group_size", default))


def mcast_buffer(comm, nbytes: int):
    """A fabric multicast allocation of ``nbytes`` over ``comm`` (an mpi4py communicator or a ``SharedEpDomain``),
    collective over it; ``get_uc_buffer`` / ``get_mc_buffer`` give the per-rank and multicast views."""
    from tensorrt_llm._torch.distributed.ops import _make_mnnvl_mcast_buffer
    from tensorrt_llm.mapping import Mapping

    if isinstance(comm, SharedEpDomain) and comm.comm is not None:
        comm = comm.comm
    rank, size = comm.Get_rank(), comm.Get_size()
    if isinstance(comm, SharedEpDomain):
        from tensorrt_llm._utils import torch_pybind11_abi
        from tensorrt_llm.bindings.internal.runtime import McastGPUBuffer

        buf = McastGPUBuffer(
            int(nbytes),
            size,
            rank,
            torch.cuda.current_device(),
            True,
            process_group=comm.pg,
            pybind11_abi=torch_pybind11_abi(),
        )
        _mcast_guard.note("shared_ep", 1)
        return buf
    m = Mapping(world_size=size, rank=rank, gpus_per_node=4, tp_size=size)
    return _make_mnnvl_mcast_buffer(comm, int(nbytes), m, True)


class SparseMcast:
    """Fabric multicast objects for a sparse one-shot over the domain, every member bound (an object with an unbound
    member falls to a fraction of the store bandwidth):

    * per group ``g``: its 8 ranks, ``8 * slab`` bytes (slab ``r`` = rank ``r``'s stores);
    * per source set (``sources`` consecutive ranks of one group) and other group ``g``: the set and the 8 ranks of
      ``g``, ``sources * slab`` bytes (slab ``i`` = the set's ``i``-th rank's stores; the set's own copies are never
      read: a source receives its set's stores, ``(sources - 1)`` partners' cross-group egress of ingress).

    Objects per rank: ``1 + (d - 1) + 8 (d - 1) / sources`` (DP4: 28 / 16 / 10 at ``sources`` 1 / 2 / 4); the multicast
    objects a GPU can bind are limited. ``mc_dst[g]``: where this rank stores for group
    ``g`` (multicast address of its own slab); ``rx_src[q]``: this rank's local copy of source ``q``'s slab for its own
    group. ``close()`` releases everything (after every rank's last use). Collective over the domain."""

    def __init__(self, comm, slab_bytes: int, sources: int = 2, group_size: int = 0):
        from cuda.bindings import driver as cu

        self.cu = cu

        def chk(r):
            if int(r[0]) != 0:
                raise RuntimeError(f"SparseMcast: CUDA error {r[0]!r}")
            return r[1] if len(r) == 2 else None

        self._chk = chk
        rank, size = comm.Get_rank(), comm.Get_size()
        G = int(group_size) or group_size_of(comm, GROUP)
        assert G in GROUP_SIZES and size % G == 0 and G % sources == 0
        d = size // G
        g, gr = divmod(rank, G)
        S = int(sources)
        self.sources = S
        self.G = G
        dev = torch.cuda.current_device()
        self.dev = dev
        fab = cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
        prop = cu.CUmemAllocationProp()
        prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        prop.location.id = dev
        prop.requestedHandleTypes = fab
        mp = cu.CUmulticastObjectProp()
        mp.numDevices = G
        mp.size = int(slab_bytes)
        mp.handleTypes = fab
        gran = max(
            int(
                chk(
                    cu.cuMemGetAllocationGranularity(
                        prop, cu.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM
                    )
                )
            ),
            int(
                chk(
                    cu.cuMulticastGetGranularity(
                        mp, cu.CUmulticastGranularity_flags.CU_MULTICAST_GRANULARITY_RECOMMENDED
                    )
                )
            ),
        )
        self.slab = -(-int(slab_bytes) // gran) * gran
        self.gran = gran

        def create(ndev, nbytes):
            p = cu.CUmulticastObjectProp()
            p.numDevices = ndev
            p.size = nbytes
            p.handleTypes = fab
            h = chk(cu.cuMulticastCreate(p))
            return h, chk(cu.cuMemExportToShareableHandle(h, fab, 0)).data

        def nbytes_of(key):
            return G * self.slab if key[0] == "g" else S * self.slab

        qset = rank // S
        made, exports = {}, {}
        if gr == 0:
            made[("g", g)], exports[("g", g)] = create(G, G * self.slab)
        if rank % S == 0:
            for tg in range(d):
                if tg != g:
                    made[("x", qset, tg)], exports[("x", qset, tg)] = create(S + G, S * self.slab)
        every = {}
        for part in comm.allgather(exports):
            every.update(part)
        keys = [("g", g)] + [("x", qset, tg) for tg in range(d) if tg != g]
        keys += [("x", qs, g) for qs in range(size // S) if (qs * S) // G != g]
        self._h = {}
        for key in keys:
            h = made.get(key)
            if h is None:
                h = chk(cu.cuMemImportFromShareableHandle(every[key], fab))
            chk(cu.cuMulticastAddDevice(h, dev))
            self._h[key] = h
        comm.allgather(None)  # every device added before any binds
        acc = cu.CUmemAccessDesc()
        acc.location = prop.location
        acc.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        self._mem, self._local, self._mcva = {}, {}, {}
        for key in keys:
            nb = nbytes_of(key)
            mem = chk(cu.cuMemCreate(nb, prop, 0))
            chk(cu.cuMulticastBindMem(self._h[key], 0, mem, 0, nb, 0))
            self._mem[key] = mem
            if key[0] == "g" or key[2] == g:  # memory this rank reads (its group's slabs)
                va = int(chk(cu.cuMemAddressReserve(nb, gran, 0, 0)))
                chk(cu.cuMemMap(va, nb, 0, mem, 0))
                chk(cu.cuMemSetAccess(va, nb, [acc], 1))
                self._local[key] = (va, nb)
        comm.allgather(None)  # every member bound before any maps the multicast address or stores
        self.mc_dst = [0] * d
        for key in [("g", g)] + [("x", qset, tg) for tg in range(d) if tg != g]:
            nb = nbytes_of(key)
            va = int(chk(cu.cuMemAddressReserve(nb, gran, 0, 0)))
            chk(cu.cuMemMap(va, nb, 0, self._h[key], 0))
            chk(cu.cuMemSetAccess(va, nb, [acc], 1))
            self._mcva[key] = (va, nb)
            if key[0] == "g":
                self.mc_dst[g] = va + gr * self.slab
            else:
                self.mc_dst[key[2]] = va + (rank % S) * self.slab
        self.rx_src = [0] * size
        own_va = self._local[("g", g)][0]
        for q in range(size):
            if q // G == g:
                self.rx_src[q] = own_va + (q % G) * self.slab
            else:
                self.rx_src[q] = self._local[("x", q // S, g)][0] + (q % S) * self.slab
        self.locals = list(self._local.values())
        self.objects = len(keys)
        comm.allgather(None)
        _mcast_guard.note_sparse(self)

    def close(self) -> None:
        """Unmap, unbind and release (every rank, after every rank's last use)."""
        cu, chk = self.cu, self._chk
        for va, nb in list(self._mcva.values()) + list(self._local.values()):
            chk((cu.cuMemUnmap(va, nb)[0], None))
            chk((cu.cuMemAddressFree(va, nb)[0], None))
        for key, h in self._h.items():
            nb = self.slab * (self.G if key[0] == "g" else self.sources)
            chk((cu.cuMulticastUnbind(h, self.dev, 0, nb)[0], None))
            chk((cu.cuMemRelease(self._mem[key])[0], None))
            chk((cu.cuMemRelease(h)[0], None))
        self._mcva, self._local, self._h, self._mem = {}, {}, {}, {}


# The fabric multicast guard (count, fail-fast probe, release on exit); off unless
# MUSESPARK_OPEN_MCAST_GUARD=1
from . import mcast_guard as _mcast_guard  # noqa: E402

_mcast_guard.install()
