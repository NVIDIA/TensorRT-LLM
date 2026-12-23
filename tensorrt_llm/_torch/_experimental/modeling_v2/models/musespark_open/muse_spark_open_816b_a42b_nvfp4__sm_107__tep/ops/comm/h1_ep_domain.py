# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The shared expert-parallel domain (``shared_ep``): the ``G * d`` ranks of ``d`` attention groups of ``G`` ranks each,
as the one communicator the ``shared_ep_*`` ops and the H1 MoE allocate their fabric buffers over.

Domain rank ``G * g + r`` is rank ``r`` of group ``g``. The groups are separate servers (one MPI world each, the ``d``
decode workers of a deployment): domain rank 0 hosts a TCP store and publishes its address in a file of a shared
directory (fresh per deployment); every rank joins the store. Collectives are host-side and small (fabric handle
exchange, barriers): ``Get_rank``, ``Get_size``, ``Barrier``, ``allgather``. Fabric multicast allocations
(``mcast_buffer``) are built with the CUDA driver directly: the creator exports a fabric handle, every rank imports it,
adds its device, binds its own physical memory and maps both its unicast copy and the multicast address. The ranks
must share one NVLink domain (one rack, one job: the handles import through the job's IMEX channel).
"""

from __future__ import annotations

import os
import pickle  # nosec B403 - only loads payloads this job's own ranks wrote to its TCPStore
import socket
import time
from datetime import timedelta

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
    """One rank's view of the domain (construction is collective over the domain).

    ``directory``: shared by every rank, fresh per deployment; ``groups``: ``d``; ``group``: this server's group;
    ``group_rank``: this rank in its group; ``group_size``: ``G``.
    """

    def __init__(
        self,
        *,
        directory: str,
        groups: int,
        group: int,
        group_rank: int,
        timeout_s: float = 1800.0,
        group_size: int = GROUP,
    ):
        assert group_size in GROUP_SIZES, f"shared_ep: attention groups of {group_size} ranks"
        import torch.distributed as dist

        self.group_size = int(group_size)
        self.size = int(groups) * self.group_size
        self.rank = int(group) * self.group_size + int(group_rank)
        self._seq = 0
        timeout = timedelta(seconds=timeout_s)
        path = os.path.join(directory, _ADDR_FILE)
        if self.rank == 0:
            os.makedirs(directory, exist_ok=True)
            store = dist.TCPStore(_host_ip(), 0, None, True, timeout, wait_for_workers=False)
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
            store = dist.TCPStore(host, int(port), None, False, timeout)
        self._store = store
        self.Barrier()

    def Get_rank(self) -> int:  # noqa: N802 - mpi4py's names: the ops take either form
        return self.rank

    def Get_size(self) -> int:  # noqa: N802
        return self.size

    def allgather(self, obj):
        """Every rank's ``obj`` (picklable), in domain rank order (collective)."""
        self._seq += 1
        key = f"shared_ep/ag{self._seq}"
        self._store.set(f"{key}/{self.rank}", pickle.dumps(obj))
        out = [pickle.loads(self._store.get(f"{key}/{r}")) for r in range(self.size)]  # nosec B301
        return out

    def Barrier(self) -> None:  # noqa: N802
        self.allgather(None)

    def mcast_buffer(self, nbytes: int):
        return mcast_buffer(self, nbytes)


def group_size_of(comm, default: int = GROUP) -> int:
    """The attention group size of ``comm``: a domain's own, else ``default``."""
    return int(getattr(comm, "group_size", default))


def _chk(r):
    if int(r[0]) != 0:
        raise RuntimeError(f"shared_ep domain: CUDA driver error {r[0]!r}")
    return r[1] if len(r) == 2 else None


_TYPESTR = {
    torch.uint8: "|u1",
    torch.int8: "|i1",
    torch.int16: "<i2",
    torch.int32: "<i4",
    torch.int64: "<i8",
    torch.float32: "<f4",
}


def wrap_va(va: int, shape, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """A torch view of ``shape`` / ``dtype`` over the raw device address ``va`` (no ownership: the caller keeps the
    allocation alive)."""
    numel = 1
    for d in shape:
        numel *= int(d)
    base_dtype = torch.int16 if dtype == torch.bfloat16 else dtype

    class _Cai:
        pass

    a = _Cai()
    a.__cuda_array_interface__ = {
        "shape": (numel,),
        "typestr": _TYPESTR[base_dtype],
        "data": (int(va), False),
        "version": 3,
        "strides": None,
    }
    t = torch.as_tensor(a, device=device)
    if dtype == torch.bfloat16:
        t = t.view(torch.bfloat16)
    return t.reshape(tuple(int(d) for d in shape))


class DomainMcastBuffer:
    """A fabric multicast allocation over every domain rank: this rank's physical copy (``get_uc_buffer``) and the
    multicast address (``get_mc_buffer``; a store reaches every rank's copy). Collective construction."""

    def __init__(self, domain: SharedEpDomain, nbytes: int):
        from cuda.bindings import driver as cu

        rank, size = domain.Get_rank(), domain.Get_size()
        dev = torch.cuda.current_device()
        self.device = torch.device("cuda", dev)
        self.rank = rank
        fab = cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
        prop = cu.CUmemAllocationProp()
        prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        prop.location.id = dev
        prop.requestedHandleTypes = fab
        mp = cu.CUmulticastObjectProp()
        mp.numDevices = size
        mp.size = int(nbytes)
        mp.handleTypes = fab
        gran = max(
            int(
                _chk(
                    cu.cuMemGetAllocationGranularity(
                        prop, cu.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM
                    )
                )
            ),
            int(
                _chk(
                    cu.cuMulticastGetGranularity(
                        mp, cu.CUmulticastGranularity_flags.CU_MULTICAST_GRANULARITY_RECOMMENDED
                    )
                )
            ),
        )
        nb = -(-int(nbytes) // gran) * gran
        self.nbytes = nb
        export = None
        if rank == 0:
            mp.size = nb
            h = _chk(cu.cuMulticastCreate(mp))
            export = _chk(cu.cuMemExportToShareableHandle(h, fab, 0)).data
        exports = domain.allgather(export)
        if rank != 0:
            h = _chk(cu.cuMemImportFromShareableHandle(exports[0], fab))
        _chk((cu.cuMulticastAddDevice(h, dev)[0], None))
        domain.Barrier()  # every device added before any binds
        mem = _chk(cu.cuMemCreate(nb, prop, 0))
        _chk((cu.cuMulticastBindMem(h, 0, mem, 0, nb, 0)[0], None))
        acc = cu.CUmemAccessDesc()
        acc.location = prop.location
        acc.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        uc = int(_chk(cu.cuMemAddressReserve(nb, gran, 0, 0)))
        _chk((cu.cuMemMap(uc, nb, 0, mem, 0)[0], None))
        _chk((cu.cuMemSetAccess(uc, nb, [acc], 1)[0], None))
        domain.Barrier()  # every member bound before any maps the multicast address or stores
        mc = int(_chk(cu.cuMemAddressReserve(nb, gran, 0, 0)))
        _chk((cu.cuMemMap(mc, nb, 0, h, 0)[0], None))
        _chk((cu.cuMemSetAccess(mc, nb, [acc], 1)[0], None))
        self._h, self._mem, self.uc_va, self.mc_va = h, mem, uc, mc
        domain.Barrier()

    def get_uc_buffer(self, rank: int, shape, dtype: torch.dtype, offset: int = 0) -> torch.Tensor:
        assert rank == self.rank, "a domain multicast buffer maps only this rank's copy"
        return wrap_va(self.uc_va + int(offset), shape, dtype, self.device)

    def get_mc_buffer(self, shape, dtype: torch.dtype, offset: int = 0) -> torch.Tensor:
        return wrap_va(self.mc_va + int(offset), shape, dtype, self.device)


def mcast_buffer(comm, nbytes: int) -> DomainMcastBuffer:
    """A fabric multicast allocation of ``nbytes`` over the domain ``comm`` (collective)."""
    if not isinstance(comm, SharedEpDomain):
        raise TypeError(f"shared_ep mcast_buffer: a SharedEpDomain, got {type(comm).__name__}")
    return DomainMcastBuffer(comm, nbytes)


class GroupMcastArea:
    """(H1 / EP32) The group-multicast P-A'1K receive area of ``d`` attention groups (domain of ``d x G`` ranks, ``d``
    2 or 4).

    Objects: per group ``q`` its ``G`` ranks; per source rank ``s`` and every other group ``tg`` a ``G + 1``-device
    object {s} + ``tg``. Every receiver binds its ONE physical receive area into its group's object and into the
    ``(d - 1) G`` foreign-source objects of its group; a source binds one sink (never read) into its own ``d - 1``
    foreign objects. ``tab``: int64[d] device table of this rank's store addresses per group (its own group's object
    for its own group, its own foreign object for every other); ``uc_va``: the local address of its receive area.
    Collective construction."""

    def __init__(self, domain: SharedEpDomain, nbytes: int):
        from cuda.bindings import driver as cu

        rank, world = domain.Get_rank(), domain.Get_size()
        G = domain.group_size
        assert world % G == 0 and world // G in (2, 4), (
            "the group multicast MoE-out serves 2 or 4 attention groups"
        )
        ng = world // G
        self.groups = ng
        g = rank // G
        dev = torch.cuda.current_device()
        self.device = torch.device("cuda", dev)
        fab = cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
        prop = cu.CUmemAllocationProp()
        prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        prop.location.id = dev
        prop.requestedHandleTypes = fab
        mp = cu.CUmulticastObjectProp()
        mp.numDevices = G + 1
        mp.size = int(nbytes)
        mp.handleTypes = fab
        gran = max(
            int(
                _chk(
                    cu.cuMemGetAllocationGranularity(
                        prop, cu.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM
                    )
                )
            ),
            int(
                _chk(
                    cu.cuMulticastGetGranularity(
                        mp, cu.CUmulticastGranularity_flags.CU_MULTICAST_GRANULARITY_RECOMMENDED
                    )
                )
            ),
        )
        nb = -(-int(nbytes) // gran) * gran
        self.nb = nb

        def create(ndev):
            p = cu.CUmulticastObjectProp()
            p.numDevices = ndev
            p.size = nb
            p.handleTypes = fab
            h = _chk(cu.cuMulticastCreate(p))
            return h, _chk(cu.cuMemExportToShareableHandle(h, fab, 0)).data

        members = {("g", q): list(range(q * G, q * G + G)) for q in range(ng)}
        for s_ in range(world):
            for tg in range(ng):
                if tg != s_ // G:
                    members[("x", s_, tg)] = [s_] + list(range(tg * G, tg * G + G))
        mine = [k for k, m in members.items() if rank in m]
        made, exports = {}, {}
        for k in mine:
            if members[k][0] == rank:
                made[k], exports[k] = create(len(members[k]))
        every = {}
        for part in domain.allgather(exports):
            every.update(part)
        self.h = {}
        for k in mine:
            h = made.get(k)
            if h is None:
                h = _chk(cu.cuMemImportFromShareableHandle(every[k], fab))
            _chk((cu.cuMulticastAddDevice(h, dev)[0], None))
            self.h[k] = h
        domain.Barrier()
        acc = cu.CUmemAccessDesc()
        acc.location = prop.location
        acc.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        self.area = _chk(cu.cuMemCreate(nb, prop, 0))
        self.sink = None
        self.binds = 0
        for k in mine:
            receiver = rank // G == (k[1] if k[0] == "g" else k[2])
            if receiver:
                _chk((cu.cuMulticastBindMem(self.h[k], 0, self.area, 0, nb, 0)[0], None))
                self.binds += 1
            else:  # this rank's own foreign-group objects: its copies go to one sink nobody reads
                if self.sink is None:
                    self.sink = _chk(cu.cuMemCreate(nb, prop, 0))
                _chk((cu.cuMulticastBindMem(self.h[k], 0, self.sink, 0, nb, 0)[0], None))
        va = int(_chk(cu.cuMemAddressReserve(nb, gran, 0, 0)))
        _chk((cu.cuMemMap(va, nb, 0, self.area, 0)[0], None))
        _chk((cu.cuMemSetAccess(va, nb, [acc], 1)[0], None))
        self.uc_va = va
        domain.Barrier()
        tab = []
        for q in range(ng):
            k = ("g", q) if q == g else ("x", rank, q)
            mva = int(_chk(cu.cuMemAddressReserve(nb, gran, 0, 0)))
            _chk((cu.cuMemMap(mva, nb, 0, self.h[k], 0)[0], None))
            _chk((cu.cuMemSetAccess(mva, nb, [acc], 1)[0], None))
            tab.append(mva)
        self.tab = torch.tensor(tab, dtype=torch.int64, device=self.device)
        self.objects = len(mine)
        domain.Barrier()

    def area_words(self, words: int) -> torch.Tensor:
        """The receive area as int32 words (this rank's physical copy)."""
        return wrap_va(self.uc_va, (words,), torch.int32, self.device)
