# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-shot all-reduce through pinned host-memory mailboxes for a PCIe-only SM120 TP4 group.

Each rank writes 8-byte {bf16x2 data, sequence} words into its own slot of a host-registered
shared buffer and polls the other ranks' slots for the same sequence. The sum is taken in
rank order, so every rank obtains bitwise-identical results (not bit-identical to NCCL).

Scope: private to this ModelCore. It is verified only for TP4 on PCIe-only SM120 GPUs, so it is not a general
all-reduce strategy; the owners decide on a shared op.

The mailbox (:class:`HostMailbox`) is built once after weight loading with
:meth:`HostMailbox.create` and passed to every call of the op (:class:`HostMailboxAllReduce`).
The op picks the kernel by the input's row count against ``mailbox.max_tokens``, fixed at load:
up to that many rows the mailbox kernel runs, more rows run the mailbox's ``fallback`` (the
caller's NCCL sum). A peer that does not publish within the bounded poll (``_MAX_SPIN``) makes the kernel
``__trap()``: the CUDA context dies, the next synchronization on any stream raises, and the step fails
instead of the forward consuming a stale partial sum. A lost collective is fatal for the group, so there is
no flag to poll and no per-layer host synchronization: the check costs one predicted branch in the kernel.

Stale words: the sequence tag is 32 bits and restarts at 0 after 2**32 - 1 rounds, so a tag value comes back
once per cycle. A round of fewer rows leaves the upper words of its slot alone, and a round above ``max_tokens``
rows runs NCCL, so such a word keeps the tag of the round that last wrote it. A reader that reaches the same tag in
a later cycle would accept that old word as current. The kernel prevents this on the device, so it works under CUDA
graph capture and adds no host synchronization: in every round, CTA 0 of each rank overwrites one chunk of 512
words of its own slot with tag 0 (never a valid tag) when the chunk lies beyond the round's rows. The chunk
index follows the sequence number, so all words of all three slots are visited within 3 * ceil(words / 512) rounds
(240 for ``max_tokens=16``, hidden 5120). A word that a round writes anyway is current; every other word loses its
old tag long before the tag can repeat. Every rank must pass the same row count in the same round (already
required). A rank that is late for a round is covered by the bounded poll: after a timeout the kernel traps and
the context is lost, so no round runs on stale words after a timeout.
"""

import ctypes
import mmap
import os
import uuid
import weakref
from pathlib import Path
from typing import Callable, Optional, Sequence

import torch
from cuda.bindings import driver as cuda

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm.logger import logger

_CSRC = Path(__file__).resolve().parents[2] / "csrc"

_MAX_SPIN = 100_000_000


class HostMailboxError(RuntimeError):
    """The mailbox cannot be used. ``HostMailbox.create`` raises it on every rank of the group for the same
    startup failure (unsupported topology, SM count, build, shared file, mapping or registration), so a caller
    that falls back does so on all ranks."""


def _local_sm_count() -> int:
    return torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count


def _unregister(device: int, addr: int) -> None:
    """Release the host registration of the mailbox mapping. The device is synchronized first: a kernel that
    still polls the mailbox must not lose its mapping."""
    try:
        torch.cuda.synchronize(device)
    finally:
        err = cuda.cuMemHostUnregister(addr)[0]
        if err != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuMemHostUnregister failed: {err}")


def is_supported(mapping, enable_attention_dp: bool = False) -> Optional[str]:
    """Return None when the host all-reduce may be used, else the reason it may not."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        return "requires compute capability 12.0 (SM120)"
    if mapping.tp_size != 4 or mapping.pp_size != 1 or getattr(mapping, "cp_size", 1) != 1:
        return "requires TP4 with PP1/CP1"
    if mapping.world_size != 4:
        return "requires world_size == 4"
    if enable_attention_dp or getattr(mapping, "enable_attention_dp", False):
        return "not supported with attention data parallelism"
    if getattr(mapping, "node_rank", 0) != 0 or mapping.world_size > getattr(
        mapping, "gpus_per_node", mapping.world_size
    ):
        return "requires a single node"
    return None


class HostMailbox:
    """The pinned shared mailbox, counters and sizes of one TP group; calls are ordered on the current
    CUDA stream. Owned by the caller and passed to every :class:`HostMailboxAllReduce` call."""

    def __init__(self):
        raise TypeError("use HostMailbox.create(...)")

    @classmethod
    def create(
        cls,
        mapping,
        hidden_size: int,
        max_tokens: int,
        num_blocks: int,
        broadcast: Callable[[object], object],
        fallback: Callable[[torch.Tensor], torch.Tensor],
        enable_attention_dp: bool = False,
    ) -> "HostMailbox":
        """Build the mailbox; every TP rank must call this collectively after weights are loaded.

        ``broadcast(obj)`` returns rank 0's ``obj`` on every rank (the startup is ordered by ``broadcast`` and by
        the failure sum); ``fallback(x)`` is the TP sum the op runs for more than ``max_tokens`` rows and for
        the startup check. Raises :class:`HostMailboxError` when the topology is unsupported, and on every rank
        when ``num_blocks`` exceeds the SM count of any GPU in the group or the mailbox cannot be built, created,
        mapped or registered on any rank.
        """
        reason = is_supported(mapping, enable_attention_dp)
        if reason is not None:
            raise HostMailboxError(f"host all-reduce unavailable: {reason}")
        if hidden_size % 2 or max_tokens < 1 or num_blocks < 1:
            raise ValueError("invalid host all-reduce sizes")
        self = object.__new__(cls)
        self.fallback = fallback
        self._init(
            mapping, hidden_size, max_tokens, num_blocks, broadcast(uuid.uuid4().hex), broadcast
        )
        return self

    def _any_rank_failed(self, failed: bool) -> bool:
        """True when any rank of the group passes ``failed``: one TP sum of a flag (the group's own fallback)."""
        flag = torch.zeros(1, self.hidden, dtype=torch.bfloat16, device="cuda")
        flag[0, 0] = float(failed)
        return bool(self.fallback(flag)[0, 0].item() > 0)

    def _init(self, mapping, hidden_size, max_tokens, num_blocks, key, broadcast):
        from torch.utils.cpp_extension import load_inline

        self.rank = mapping.tp_rank
        self.world = mapping.tp_size
        self.hidden = hidden_size
        self.max_tokens = max_tokens
        self.blocks = num_blocks
        self._finalizer = None
        self._mm = None
        self._buf = None
        # The spinning kernel needs all its blocks resident: the group agrees before any rank builds, creates or
        # maps anything, so every rank raises the same reason and none waits in a collective its peers skipped.
        sms = _local_sm_count()
        if self._any_rank_failed(num_blocks > sms):
            raise HostMailboxError(
                f"host all-reduce unavailable: num_blocks={num_blocks} exceeds the SM count of a GPU in "
                f"the group (this GPU: {sms})"
            )
        # The extension is built per rank. A rank that cannot build it must not leave its peers waiting in the
        # startup broadcast: the group agrees on the build result before rank 0 creates the shared file.
        build_error = None
        try:
            self.mod = load_inline(
                f"v2_hostmail_ar_{self.rank}",
                cpp_sources=(_CSRC / "hostMailboxAllReduce.h").read_text(),
                cuda_sources=(_CSRC / "hostMailboxAllReduce.cu").read_text(),
                functions=["host_ar"],
                extra_cuda_cflags=["-O3", "-arch=sm_120"],
                build_directory=self._build_dir(),
                verbose=False,
            )
        except Exception as exc:  # reported to the group below
            build_error = exc
        if self._any_rank_failed(build_error is not None):
            if build_error is not None:
                raise HostMailboxError(
                    f"host all-reduce extension build failed: {type(build_error).__name__}: {build_error}"
                ) from build_error
            raise HostMailboxError("host all-reduce extension build failed on another rank")
        self.slot_stride = max_tokens * hidden_size // 2 * 8
        self.rank_stride = 3 * self.slot_stride
        total = self.rank_stride * self.world
        path = f"/dev/shm/trtllm_v2_hostmail_ar_{key}"  # nosec B108 - rank 0 creates it with O_EXCL and mode 0600
        # Startup is agreed by the group: rank 0 reports whether the file exists at its size (the broadcast is
        # also the barrier that orders the opens after the creation), and every rank reports whether it mapped
        # and registered it. A rank that fails makes every rank raise: no rank keeps a mailbox its peers lack.
        create_error = None
        if self.rank == 0:
            try:
                fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
                try:
                    os.ftruncate(fd, total)
                finally:
                    os.close(fd)
            except OSError as exc:
                create_error = f"{type(exc).__name__}: {exc}"
                self._unlink(path)
        create_error = broadcast(create_error)
        if create_error is not None:
            raise HostMailboxError(f"host all-reduce shared file was not created: {create_error}")
        local_error = None
        try:
            fd = os.open(path, os.O_RDWR)
            try:
                st = os.fstat(fd)
                if st.st_uid != os.getuid() or (st.st_mode & 0o077) or st.st_size != total:
                    raise RuntimeError("host all-reduce shared file has unexpected owner/mode/size")
                self._mm = mmap.mmap(fd, total)
            finally:
                os.close(fd)
            self._buf = (ctypes.c_char * total).from_buffer(self._mm)
            self.addr = ctypes.addressof(self._buf)
            # The driver API leaves no runtime "last error" for a later launch on this rank to raise.
            device = torch.cuda.current_device()
            err = cuda.cuMemHostRegister(
                self.addr,
                total,
                cuda.CU_MEMHOSTREGISTER_PORTABLE | cuda.CU_MEMHOSTREGISTER_DEVICEMAP,
            )[0]
            if err != cuda.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"cuMemHostRegister failed: {err}")
            # Unregisters when the mailbox is collected or closed, before the mapping is released.
            self._finalizer = weakref.finalize(self, _unregister, device, self.addr)
            self._finalizer.atexit = False
            self.ctr = torch.zeros(1, dtype=torch.int32, device="cuda")
            self.done = torch.zeros(1, dtype=torch.int32, device="cuda")
        except (
            Exception
        ) as exc:  # reported to the group below; KeyboardInterrupt and the like propagate
            local_error = exc
        try:
            try:
                group_failed = self._any_rank_failed(local_error is not None)
            finally:
                # Every rank has mapped the file (or failed) once the sum returns: the name is not needed any more.
                if self.rank == 0:
                    self._unlink(path)
        except BaseException:
            # The caller never receives this mailbox, so release the host registration here.
            self.close()
            raise
        if group_failed:
            self.close()
            if local_error is not None:
                raise HostMailboxError(
                    f"host all-reduce startup failed: {type(local_error).__name__}: {local_error}"
                ) from local_error
            raise HostMailboxError("host all-reduce startup failed on another rank")

    @staticmethod
    def _unlink(path: str) -> None:
        """Remove the shared file name. A failure is only a warning: it must not change the startup result that
        the group has agreed on (the mapping stays valid, only the name stays in /dev/shm)."""
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        except OSError as exc:
            logger.warning(f"host all-reduce could not remove {path}: {type(exc).__name__}: {exc}")

    @staticmethod
    def _build_dir() -> str:
        d = os.path.join(os.path.expanduser("~"), ".cache", "trtllm_v2_hostmail_ar_build")
        os.makedirs(d, mode=0o700, exist_ok=True)
        return d

    def close(self) -> None:
        """Unregister the host memory and unmap the file. Idempotent."""
        try:
            if getattr(self, "_finalizer", None) is not None:
                self._finalizer()
        finally:
            self._buf = None
            if getattr(self, "_mm", None) is not None:
                self._mm.close()
                self._mm = None


class HostMailboxAllReduce(OpWrapper):
    """Sum of ``x`` ``[rows, hidden]`` BF16 over the TP4 group, in rank order in fp32 with one BF16 rounding.

    ``mailbox`` is the caller's :class:`HostMailbox` for this group. Up to ``mailbox.max_tokens`` rows
    the mailbox kernel runs; more rows run ``mailbox.fallback``. Strided or misaligned input is copied
    first. Every rank gets bitwise-identical results; they are not bit-identical to NCCL.
    """

    ARCHS = frozenset({Arch.SM_120})

    CELLS: tuple[Cell, ...] = (
        Cell(why="decode, one token", spec=dict(rows=1)),
        Cell(why="MTP-3 verify of two requests, odd row count", spec=dict(rows=5)),
        Cell(why="the mailbox's last row (max_tokens=16)", spec=dict(rows=16)),
        Cell(why="one row past max_tokens runs the fallback", spec=dict(rows=17)),
    )

    note = """
    Metadata consumed: none.

    Preconditions: SM120, TP4 in one node (PP1, CP1, no attention DP), BF16 `x` of the mailbox's hidden
    size, every rank calling in the same order. Checked once by `is_supported` and `HostMailbox.create`.

    Numerics: fp32 sum in rank order, one BF16 rounding; NCCL's order differs, so results differ from it by
    at most a few bf16 ulps. A peer that misses the poll budget traps the kernel (the step fails; see the
    module docstring), so a returned result is always a complete sum.
    """

    def __call__(self, x: torch.Tensor, mailbox: HostMailbox) -> torch.Tensor:
        # The backend depends on the row count only, so all ranks choose the same collective whatever the layout
        # of their inputs is. The kernel reads packed rows through 4-byte words, and NCCL reads numel consecutive
        # elements: a strided view, or a view that starts 2 bytes past a 4-byte boundary, is copied first.
        # Packed and aligned input stays copy-free.
        if x.shape[0] > mailbox.max_tokens:
            return mailbox.fallback(x if x.is_contiguous() else x.contiguous())
        if not x.is_contiguous() or x.data_ptr() % 4:
            x = x.clone(memory_format=torch.contiguous_format)
        out = torch.empty_like(x)
        mailbox.mod.host_ar(
            x,
            out,
            mailbox.addr,
            mailbox.rank,
            mailbox.world,
            mailbox.slot_stride,
            mailbox.rank_stride,
            mailbox.ctr,
            mailbox.done,
            mailbox.blocks,
            _MAX_SPIN,
        )
        return out

    def reference(
        self, x: Sequence[torch.Tensor], mailbox: Optional[HostMailbox] = None
    ) -> torch.Tensor:
        """A collective: ``x`` is the group's inputs in rank order (this is not ``__call__``'s ``x``).
        Returns the fp32 rank-order sum rounded once to BF16. ``mailbox`` is ignored."""
        acc = x[0].float()
        for t in x[1:]:
            acc = acc + t.float()
        return acc.to(x[0].dtype)

    def is_valid(self, x: torch.Tensor, mailbox: HostMailbox) -> None:
        assert x.dtype == torch.bfloat16 and x.dim() == 2 and x.shape[1] == mailbox.hidden, (
            "x must be BF16 [rows, hidden] with the mailbox's hidden size"
        )


host_mailbox_allreduce = HostMailboxAllReduce()
