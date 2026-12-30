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
"""Stream and signal ordering for copy-engine collectives over a symmetric-memory pool."""

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager

import torch
import torch.distributed as dist

from tensorrt_llm.logger import logger

from .symm_mem_pool import DEFAULT_TIMEOUT_MS, SymmMemPool, probe_symmetric_memory


class CeTransportUnrecoverableError(RuntimeError):
    """The process group must be retired after an interrupted CE exchange."""


def _peer_atomics_error(member_ids: list[str], ranks: list[int] | None = None) -> str:
    """Check outgoing system-scope atomics to each member using this process's CUDA ordinals.

    ``ranks`` names the members in messages (group ranks); by default their list positions.
    """
    if not all(member_ids) or len(set(member_ids)) != len(member_ids):
        return "the group does not identify distinct CUDA devices"
    try:
        from cuda.bindings import runtime as cudart

        visible = {
            str(torch.cuda.get_device_properties(i).uuid): i
            for i in range(torch.cuda.device_count())
        }
        # The pool probe requires the target device to be this rank's current CUDA device.
        src = torch.cuda.current_device()
        for rank, uuid in zip(ranks if ranks is not None else range(len(member_ids)), member_ids):
            dst = visible.get(uuid)
            if dst is None:
                return f"rank {rank} GPU is not visible locally; CE requires single-node peer visibility"
            if src != dst:
                err, supported = cudart.cudaDeviceGetP2PAttribute(
                    cudart.cudaDeviceP2PAttr.cudaDevP2PAttrNativeAtomicSupported, src, dst
                )
                if int(err) != 0:
                    return f"cannot query native peer atomics for rank {rank}: {err}"
                if not supported:
                    return f"native peer atomics unavailable to rank {rank}"
    except (ImportError, AttributeError, RuntimeError, ValueError) as e:
        return f"cannot query native peer atomics: {e}"
    return ""


class CeTransport:
    """Order peer copies, readiness signals, and scratch reuse on a symmetric-memory pool.

    Use create() on all ranks of a single node with every peer GPU visible. Reserve the pool eagerly.
    The caller owns the payload layout
    and pairs each push with an expected (source, channel) at its destination. The last pool
    channel is reserved for completion. Ranks must enter boundaries and replay captured
    graphs in matching order, using a single ordered compute stream per rank. Keep the pool
    allocation alive at the same address until all graphs using it are retired.
    """

    @classmethod
    @torch.inference_mode(False)
    def create(
        cls,
        group: dist.ProcessGroup,
        device: torch.device,
        min_channels: int,
        *,
        timeout_ms: int = DEFAULT_TIMEOUT_MS,
    ) -> "CeTransport | None":
        """Create on group at the local CUDA device, returning None on collective rejection.

        min_channels includes the reserved completion channel.
        """
        ok, reason = probe_symmetric_memory(group, device, min_channels=min_channels)
        if ok:
            members = [""] * dist.get_world_size(group)
            try:
                uuid = str(torch.cuda.get_device_properties(device).uuid)
            except (AttributeError, RuntimeError):
                uuid = ""
            dist.all_gather_object(members, uuid, group=group)
            # The pool probes peer addressing. Publishing a flag also requires native atomics.
            error = (
                _peer_atomics_error(members)
                if min_channels >= 2
                else "at least one data channel and one completion channel are required"
            )
            transport = None
            if not error:
                try:
                    transport = cls(SymmMemPool(group, device, timeout_ms, probe_fused_waits=True))
                except RuntimeError as exc:
                    error = str(exc)
            jit_error = ""
            if transport is not None:
                try:
                    from ._wait_many import warm_wait_many

                    warm_wait_many(device, transport.pool.timeout_ms)
                except Exception as exc:  # noqa: BLE001 - agree on optional JIT setup before sends
                    jit_error = f"{type(exc).__name__}: {exc}"
            verdicts = [("", "")] * len(members)
            dist.all_gather_object(verdicts, (error, jit_error), group=group)
            reason = "; ".join(f"rank {r}: {err}" for r, (err, _) in enumerate(verdicts) if err)
            if not reason:
                assert transport is not None
                transport._fused_waits = not any(msg for _, msg in verdicts)
                if not transport._fused_waits:
                    logger.warning(
                        f"CE using native waits after fused wait setup failed: {verdicts}"
                    )
                return transport
        logger.warning(f"CE transport unavailable for {group.group_name} ({reason}).")
        return None

    def __init__(self, pool: SymmMemPool) -> None:
        """Bind the group's symmetric pool after collective checks in create()."""
        self.pool = pool
        self.peers = tuple(
            (pool.rank + step) % pool.world_size for step in range(1, pool.world_size)
        )
        self._streams = {
            peer: torch.cuda.Stream(device=pool.device, priority=-1) for peer in self.peers
        }
        self._expected: set[tuple[int, int]] | None = None
        self._sent: set[tuple[int, int]] = set()
        self._received: set[tuple[int, int]] = set()
        self._forked: set[int] = set()
        self._completed = 0
        self._unfinished = False
        self._launch_pending = False
        self._can_drain = True
        self._enabled = True
        self._fused_waits = False

    @property
    def fused_waits(self) -> bool:
        """Whether this pool allocation passed setup and the peer signal-word probe."""
        return self._fused_waits and self.pool.fused_wait_compatible

    @property
    def interrupted(self) -> bool:
        """Whether this rank has an unfinished boundary; recovery must be agreed by all ranks."""
        return self._unfinished

    @property
    def can_start_boundary(self) -> bool:
        """Whether this transport can begin another exchange without recovery."""
        return self._enabled and not self._unfinished and self._expected is None

    @property
    def _completion_channel(self) -> int:
        return self.pool.channels - 1

    def _join_copies(self) -> None:
        compute = torch.cuda.current_stream(self.pool.device)
        for peer in self._forked:
            compute.wait_stream(self._streams[peer])

    def _finish(self) -> None:
        self._join_copies()
        self._can_drain = False
        self.pool.barrier(self._completion_channel)

    @contextmanager
    def boundary(self, expected: Iterable[tuple[int, int]]) -> Iterator[None]:
        """Declare incoming flags. On normal exit, drain unread flags and fence scratch reuse."""
        if self._expected is not None:
            raise RuntimeError("A CE boundary is already active.")
        if not self._enabled or self._unfinished:
            raise RuntimeError("CE transport is closed or interrupted; coordinate recovery first.")
        if not self.pool.reserved or self.pool.channels < 2:
            raise RuntimeError("Reserve the pool with room for data and completion signals first.")
        incoming = set()
        for src, channel in expected:
            if (
                src not in self._streams
                or not 0 <= channel < self._completion_channel
                or (src, channel) in incoming
            ):
                raise ValueError(
                    f"Invalid or duplicate CE receive from {src} on channel {channel}."
                )
            incoming.add((src, channel))
        self._can_drain = not torch.cuda.is_current_stream_capturing()
        self._sent.clear()
        self._received.clear()
        self._forked.clear()
        self._expected = incoming
        self._unfinished = True
        try:
            yield
            self.wait_many(incoming)
            self._finish()
            self._completed += 1
            self._unfinished = False
        except BaseException:
            if torch.cuda.is_current_stream_capturing():
                self._join_copies()
            raise
        finally:
            self._expected = None

    @contextmanager
    def _record_launch(self) -> Iterator[None]:
        """Allow recovery only when the launch and its host bookkeeping both complete."""
        self._check_launch_status()
        self._launch_pending = True
        yield
        self._launch_pending = False

    def _check_launch_status(self) -> None:
        if self._launch_pending:
            raise RuntimeError("CE launch status is unknown; abort the boundary.")

    def push(
        self,
        channel: int,
        copy_to: Callable[[int], None],
        *,
        destinations: Iterable[int] | None = None,
        record_publication: bool = False,
    ) -> tuple[torch.cuda.Event, ...]:
        """Run copy_to(peer) and signal on each peer's stream after preceding compute.

        Keep each source alive and unmodified until its copies complete. For a temporary source,
        call src.record_stream(torch.cuda.current_stream()) inside copy_to. Reuse the source on
        the ordered compute stream only after normal boundary exit or successful collective eager
        recovery. When requested, return one event per destination recorded immediately after its
        signal.
        """
        if self._expected is None:
            raise RuntimeError("A CE push requires an active boundary.")
        if not 0 <= channel < self._completion_channel:
            raise ValueError(f"Invalid CE data channel {channel}.")
        self._check_launch_status()
        peers = self.peers if destinations is None else tuple(destinations)
        if len(set(peers)) != len(peers) or any(
            dst not in self._streams or (dst, channel) in self._sent for dst in peers
        ):
            raise ValueError(f"Invalid or duplicate CE destination on channel {channel}.")
        published = []
        ready = torch.cuda.current_stream(self.pool.device).record_event()
        for dst in peers:
            stream = self._streams[dst]
            stream.wait_event(ready)
            self._forked.add(dst)
            with torch.cuda.stream(stream):
                copy_to(dst)
                with self._record_launch():
                    self.pool.signal(dst, channel)
                    self._sent.add((dst, channel))
                if record_publication:
                    published.append(stream.record_event())
        return tuple(published)

    def wait_ready(self, src: int, channel: int) -> None:
        """Order subsequent compute after one sender's data. Each flag is consumed once."""
        pair = (src, channel)
        if self._expected is None:
            raise RuntimeError("A CE wait requires an active boundary.")
        if pair not in self._expected:
            raise ValueError(f"No CE receive from {src} on channel {channel} in this boundary.")
        if pair not in self._received:
            with self._record_launch():
                self.pool.wait(src, channel)
                self._received.add(pair)

    def wait_many(self, signals: Iterable[tuple[int, int]]) -> None:
        """Wait for every outstanding (source, channel), consuming each flag once.

        Multiple flags share one GPU kernel after eager warmup. A singleton, unavailable
        fused kernel, or an uncached flag set during capture uses native waits.
        """
        self._check_launch_status()
        signals = set(signals)
        if self._expected is None:
            raise RuntimeError("A CE wait requires an active boundary.")
        if not signals.issubset(self._expected):
            raise ValueError("CE waits must be declared in the active boundary.")
        outstanding = tuple(sorted(signals - self._received))
        if len(outstanding) > 1 and self.fused_waits:
            with self._record_launch():
                if self.pool.try_wait_many(outstanding):
                    self._received.update(outstanding)
                    return
        for src, channel in outstanding:
            self.wait_ready(src, channel)

    @torch.inference_mode(False)
    def recover(self, *, control_group: dist.ProcessGroup | None = None) -> bool:
        """Recover collectively after all ranks interrupt the same eager boundary on the host.

        Call only when every rank stopped before entering the completion fence and every
        enqueued data wait has a matching signal. If one rank enters the fence while another
        aborts, a pending device wait can also block this recovery collective. Mixed completion,
        an unmatched wait, or a lost peer requires restarting the group at its deadline.

        An optional CPU control group lets state agreement refuse mixed completion without
        waiting behind the interrupted CUDA work. Its members must match the pool's ranks.
        """
        if not self._enabled and control_group is None:
            return False
        if self._expected is not None or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Recover eagerly, outside the active CE boundary.")
        states = [None] * self.pool.world_size
        state = (
            self._completed,
            self._unfinished,
            self._can_drain and not self._launch_pending,
            self._sent,
            self._received,
            self._enabled,
        )
        dist.all_gather_object(
            states, state, group=self.pool.group if control_group is None else control_group
        )
        if not all(s[5] for s in states):
            self._enabled = False
            return False
        if not any(s[1] for s in states):
            return True
        if len({s[0] for s in states}) != 1 or not all(s[1] and s[2] for s in states):
            self._enabled = False
            return False

        sent = {
            (rank, dst, ch) for rank, peer_state in enumerate(states) for dst, ch in peer_state[3]
        }
        received = {
            (src, rank, ch) for rank, peer_state in enumerate(states) for src, ch in peer_state[4]
        }
        if received - sent:
            raise CeTransportUnrecoverableError(
                "A CE wait lacks a matching signal. Restart the process group."
            )
        self._can_drain = False  # An interrupted recovery cannot safely be retried.
        for src, dst, channel in sorted(sent - received):
            if dst == self.pool.rank:
                self.pool.wait(src, channel)
                self._received.add((src, channel))
        self._finish()
        self._unfinished = False
        return True

    def ready(self, *, control_group: dist.ProcessGroup | None = None) -> bool:
        """Compatibility alias for collective recover(). Every rank must participate."""
        return self.recover(control_group=control_group)

    def close(self) -> None:
        """Collectively release the pool after all captured graphs using it have been retired."""
        if self._expected is not None:
            raise RuntimeError("Cannot release the pool during a CE boundary.")
        self.pool.release()
        self._enabled = False
