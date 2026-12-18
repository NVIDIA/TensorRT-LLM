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
"""Self-diagnosing executor hangs (HANG_DUMP_ENV, default off; ctx and gen executors alike).

A thread of its own reads how long the executor's HangDetector has gone without a checkpoint (lock-free; None while it
is disarmed, e.g. while the loop waits for requests). Past HANG_DUMP_ENV seconds it writes, once per stall and before
anything aborts (the HangDetector's timeout, a MoE dispatch kernel's own timeout some 4 minutes into a stall):
  * every thread's Python stack (faulthandler, which takes no lock);
  * each registered provider's state (the landing gate's tickets, the loaders' last steps, queried streams and
    events), each run on a helper thread with a deadline: a provider stuck on a lock or in the CUDA driver costs its
    deadline and is reported stuck, which is itself the finding;
  * with HANG_DUMP_PYSPY_ENV naming a py-spy binary, `py-spy dump --native` of this process: every thread's native
    frames, i.e. where in the driver or a library each one waits. The process allows the attach up front (prctl
    PR_SET_PTRACER, needed under Yama ptrace_scope 1, where only ancestors may attach).
That thread needs the GIL. A thread stuck inside a native call that holds the GIL stops it, so a second, GIL-free
watchdog backs it up (``tick``, from the executor loop): faulthandler's C watchdog thread, armed for HANG_DUMP_ENV
seconds and re-armed at most every quarter of that (``tick`` itself is one clock read), writes every thread's Python
stack -- the stuck thread's innermost Python frame names the native call -- and repeats every HANG_DUMP_ENV seconds
while the stall lasts. The loop's waits for new requests are not stalls: ``pause_native`` / ``resume_native`` bracket
them.

Output: with HANG_DUMP_DIR_ENV naming a directory, each process writes its own files there, created up front,
``hang_dump_<host>_r<rank>_p<pid>.txt`` (the dumps above, and one line per long wait for requests) and
``hang_stacks_<host>_r<rank>_p<pid>.txt`` (the GIL-free watchdog: a line per re-arm, a stack block per firing), and
stderr gets only a one-line pointer from a thread of its own: a worker's stderr is a pipe that Slurm may forward minutes
late, or lose at the tear-down, once a node's output backs up. Without it, everything goes to stderr. All
through os.write, not through the logger, whose queue may be what is stuck. `dump` also runs synchronously on demand,
e.g. right before a deliberate abort.
"""

import faulthandler
import math
import os
import socket
import subprocess  # nosec B404
import threading
import time
from typing import Callable, List, Optional, Tuple

#: Seconds without an executor iteration before the dump (unset or 0: off). Keep it below the HangDetector timeout
#: and below the MoE dispatch timeout, so the dump comes while the hang is still in place.
HANG_DUMP_ENV = "TLLM_HANG_DUMP_S"
#: Path to a py-spy binary for the native stacks (optional).
HANG_DUMP_PYSPY_ENV = "TLLM_HANG_DUMP_PYSPY"
#: Directory for the per-process dump files (created if missing); unset: stderr.
HANG_DUMP_DIR_ENV = "TLLM_HANG_DUMP_DIR"
#: 0 turns the GIL-free watchdog off (default on whenever HANG_DUMP_ENV is).
HANG_DUMP_NATIVE_ENV = "TLLM_HANG_DUMP_NATIVE"
PROVIDER_DEADLINE_S = 5.0
PYSPY_DEADLINE_S = 90.0
_PR_SET_PTRACER = 0x59616D61
_PR_SET_PTRACER_ANY = 0xFFFFFFFFFFFFFFFF
_STDERR = 2


def _write(text: str, fd: int = _STDERR) -> None:
    data = text.encode(errors="replace")
    try:
        while data:
            data = data[os.write(fd, data) :]
    except OSError:
        pass


def _write_detached(text: str, fd: int = _STDERR) -> None:
    """``_write`` on a daemon thread of its own: a blocked pipe holds that thread, never the caller."""
    threading.Thread(target=_write, args=(text, fd), daemon=True, name="hang-dump-note").start()


def _stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def allow_ptrace() -> bool:
    """Let any process of this user attach to this one (Yama ptrace_scope 1 otherwise allows only ancestors)."""
    try:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        return libc.prctl(_PR_SET_PTRACER, ctypes.c_ulong(_PR_SET_PTRACER_ANY), 0, 0, 0) == 0
    except Exception:  # noqa: BLE001 - best effort; py-spy then reports the refusal itself
        return False


#: Set to 1 to let a profiler of this user attach to the serving process (trtllm-serve's HTTP server, which builds no
#: executor and so no HangDump) under Yama ptrace_scope 1. Default off; HANG_DUMP_PYSPY_ENV set also turns it on.
SERVE_ALLOW_PTRACE_ENV = "TLLM_SERVE_ALLOW_PTRACE"


def allow_ptrace_if_enabled(environ: Optional[dict] = None) -> Optional[bool]:
    """The serving process's counterpart of HangDump's prctl: only when SERVE_ALLOW_PTRACE_ENV is 1 or
    HANG_DUMP_PYSPY_ENV names a py-spy, call allow_ptrace() once. None when off (nothing called), else its result.
    Under scope 1 an outside py-spy of the same user is refused without it (measured: Permission
    Denied without the prctl, attached with it)."""
    env = os.environ if environ is None else environ
    if env.get(SERVE_ALLOW_PTRACE_ENV, "0").strip() != "1" and not env.get(HANG_DUMP_PYSPY_ENV):
        return None
    return allow_ptrace()


def run_with_deadline(fn: Callable[[], object], deadline_s: float) -> Tuple[bool, str]:
    """`fn()` on a helper thread: (True, its text) when it returned within `deadline_s`, else (False, why)."""
    box: List[str] = []

    def target():
        try:
            box.append(str(fn()))
        except BaseException as exc:  # noqa: BLE001 - reported
            box.append(f"raised {type(exc).__name__}: {exc}")

    thread = threading.Thread(target=target, daemon=True, name="hang-dump-provider")
    thread.start()
    thread.join(deadline_s)
    if thread.is_alive():
        return (
            False,
            f"still running after {deadline_s:g} s (waiting on a lock or in the CUDA driver)",
        )
    return True, box[0] if box else ""


def _open_append(path: str) -> int:
    return os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)


class HangDump:
    """One per executor; see the module docstring."""

    def __init__(
        self,
        rank: int,
        after_s: float,
        idle_s: Callable[[], Optional[float]],
        pyspy: Optional[str] = None,
        clock: Callable[[], float] = time.monotonic,
        start: bool = True,
        out_dir: Optional[str] = None,
        native: bool = False,
        progress: Optional[Callable[[], int]] = None,
    ):
        """`idle_s()`: seconds since the executor's last checkpoint, None while there is nothing to watch.
        `out_dir`: the directory for this process's files (None: stderr). `native`: the GIL-free watchdog
        (``tick``). `progress()`: the executor's iteration count, for the note on a long wait for requests."""
        self.rank = rank
        self.after_s = float(after_s)
        self.pyspy = pyspy
        self._idle_s = idle_s
        self._clock = clock
        self._progress = progress
        self._providers: List[Tuple[str, Callable[[], object]]] = []
        self._dumped_for: Optional[float] = None
        self.dumps = 0
        self.idle_notes = 0
        self._paused: Optional[Tuple[int, float]] = (
            None  # (iteration, first seen) of a wait for requests
        )
        self._noted_pause: Optional[Tuple[int, float]] = None
        self._stop = threading.Event()
        self.ptrace_allowed = allow_ptrace() if pyspy else False
        self.path: Optional[str] = None
        self.native_path: Optional[str] = None
        self._fd = _STDERR
        self._native_fd = _STDERR
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            stem = f"{socket.gethostname()}_r{rank}_p{os.getpid()}.txt"
            self.path = os.path.join(out_dir, f"hang_dump_{stem}")
            self._fd = _open_append(self.path)
            if native:
                self.native_path = os.path.join(out_dir, f"hang_stacks_{stem}")
                self._native_fd = _open_append(self.native_path)
        self.native = bool(native)
        #: The GIL-free watchdog: armed at this clock reading (-inf: not armed), re-armed `_rearm_s` later at most.
        self._armed_at = -math.inf
        self._rearm_s = max(0.05, self.after_s / 4.0)
        self._native_paused = False
        self.native_arms = 0
        self._thread: Optional[threading.Thread] = None
        if start:
            self._thread = threading.Thread(
                target=self._watch, daemon=True, name=f"hang-dump-{rank}"
            )
            self._thread.start()

    def add_provider(self, name: str, fn: Callable[[], object]) -> None:
        """`fn()` returns the text a dump prints under `name`; it may block (it gets a deadline)."""
        self._providers.append((name, fn))

    # ------------------------------------------------------------------ the GIL-free watchdog (executor thread)
    def tick(self) -> None:
        """Once per executor iteration: keep the GIL-free watchdog armed. One clock read unless a quarter of
        HANG_DUMP_ENV passed since the last arm; then faulthandler's watchdog is re-armed (a C thread of its own,
        tens of microseconds) for HANG_DUMP_ENV seconds, repeating. It therefore fires 0.75-1.0 x HANG_DUMP_ENV after
        the last iteration, and never while the loop keeps iterating."""
        if not self.native:
            return
        now = self._clock()
        if now - self._armed_at < self._rearm_s:
            return
        self._arm(now)

    def _arm(self, now: float) -> None:
        self._armed_at = now
        self._native_paused = False
        self.native_arms += 1
        it = self._progress() if self._progress is not None else -1
        _write(
            f"armed {_stamp()} rank {self.rank} iter {it}: stacks below if no iteration for {self.after_s:g} s\n",
            self._native_fd,
        )
        faulthandler.dump_traceback_later(
            self.after_s, repeat=True, file=self._native_fd, exit=False
        )

    def pause_native(self) -> None:
        """The loop waits for new requests (every rank idle): a wait, not a stall, so the watchdog is cancelled."""
        if self.native and self._armed_at != -math.inf:
            faulthandler.cancel_dump_traceback_later()
            self._armed_at = -math.inf
            self._native_paused = True

    def resume_native(self) -> None:
        """The wait for requests is over: armed again at once (the rest of this iteration is watched too)."""
        if self.native and self._native_paused:
            self._arm(self._clock())

    def stop_native(self) -> None:
        if self.native and self._armed_at != -math.inf:
            faulthandler.cancel_dump_traceback_later()
            self._armed_at = -math.inf

    # ------------------------------------------------------------------ the dump thread (needs the GIL)
    def check(self) -> bool:
        """One look at the executor; dumps once per stall. True when it dumped (the watch thread's step)."""
        idle = self._idle_s()
        if idle is None:
            self._note_pause()
            return False
        self._paused = None
        if idle < self.after_s:
            return False
        since = round(self._clock() - idle, 1)  # the stalled checkpoint: one dump per stall
        if self._dumped_for == since:
            return False
        self._dumped_for = since
        self.dump(f"no executor checkpoint for {idle:.0f} s")
        return True

    def _note_pause(self) -> None:
        """The HangDetector is paused: the loop waits for requests (or, briefly, in a request broadcast). Once the
        same iteration has waited HANG_DUMP_ENV seconds, one line says so -- the loop is idle, not hung: whatever holds
        the requests back is outside this executor loop -- followed, in the dump file, by every thread's stack, once per
        such wait (on rank 0 the threads that hand requests to the executor are in this process)."""
        if self._progress is None:
            return
        it, now = self._progress(), self._clock()
        if self._paused is None or self._paused[0] != it:
            self._paused = (it, now)
            return
        waited = now - self._paused[1]
        if waited < self.after_s or self._noted_pause == self._paused:
            return
        self._noted_pause = self._paused
        self.idle_notes += 1
        status = ""
        for name, fn in list(self._providers)[:1]:  # the executor's own line
            ok, text = run_with_deadline(fn, PROVIDER_DEADLINE_S)
            status = f"; {name}: {text}{'' if ok else ' (STUCK)'}"
        stacks = self.path is not None  # on stderr, the line alone
        tail = "; every thread's stack:" if stacks else ""
        _write(
            f"{_stamp()} rank {self.rank} pid {os.getpid()}: idle -- the executor loop has waited for requests for "
            f"{waited:.0f} s at iter {it} (HangDetector paused, not a stall){status}{tail}\n",
            self._fd,
        )
        if stacks:
            try:
                faulthandler.dump_traceback(file=self._fd, all_threads=True)
            except Exception as exc:  # noqa: BLE001
                _write(f"faulthandler failed: {exc}\n", self._fd)

    def _watch(self) -> None:
        tick = max(0.05, min(self.after_s / 4.0, 5.0))
        while not self._stop.wait(tick):
            self.check()

    def dump(self, reason: str) -> None:
        fd = self._fd
        _write(
            f"\n==== HANG DUMP rank {self.rank} pid {os.getpid()} at {_stamp()}: {reason} ====\n",
            fd,
        )
        try:
            faulthandler.dump_traceback(file=fd, all_threads=True)
        except Exception as exc:  # noqa: BLE001
            _write(f"faulthandler failed: {exc}\n", fd)
        for name, fn in list(self._providers):
            ok, text = run_with_deadline(fn, PROVIDER_DEADLINE_S)
            _write(f"---- {name}{'' if ok else ' (STUCK)'} ----\n{text}\n", fd)
        if self.pyspy:
            _write(self._pyspy_dump(), fd)
        _write(f"==== END HANG DUMP rank {self.rank} ====\n", fd)
        self.dumps += 1
        if self.path is not None:
            _write_detached(
                f"==== HANG DUMP rank {self.rank} pid {os.getpid()} at {_stamp()}: {reason}; written to "
                f"{self.path} (GIL-free stacks: {self.native_path}) ====\n"
            )

    def _pyspy_dump(self) -> str:
        """`py-spy dump --native`; where native unwinding is not supported (py-spy on aarch64) the same without it --
        every thread's Python frames, read from outside the process."""
        if not os.path.exists(self.pyspy):
            return f"---- py-spy: {self.pyspy} not found ----\n"
        text = ""
        for flags in (["--native"], []):
            label = " ".join(["py-spy dump"] + flags)
            try:
                out = subprocess.run(
                    [self.pyspy, "dump", *flags, "--pid", str(os.getpid())],
                    capture_output=True,
                    text=True,
                    timeout=PYSPY_DEADLINE_S,
                )
            except subprocess.TimeoutExpired:
                return text + f"---- {label}: no answer in {PYSPY_DEADLINE_S:g} s ----\n"
            except Exception as exc:  # noqa: BLE001
                return text + f"---- {label} failed: {type(exc).__name__}: {exc} ----\n"
            text += (
                f"---- {label} (rc {out.returncode}, attach allowed {self.ptrace_allowed}) ----\n"
                f"{out.stdout}{out.stderr}\n"
            )
            if out.returncode == 0 or "not supported" not in (out.stdout + out.stderr):
                return text
        return text

    def stop(self) -> None:
        self._stop.set()
        self.stop_native()


def from_env(
    rank: int, idle_s: Callable[[], Optional[float]], progress: Optional[Callable[[], int]] = None
) -> Optional[HangDump]:
    """The executor's dump thread when HANG_DUMP_ENV > 0, else None; GIL-free watchdog unless HANG_DUMP_NATIVE_ENV=0;
    files in HANG_DUMP_DIR_ENV when set."""
    after = float(os.environ.get(HANG_DUMP_ENV, "0") or 0)
    if after <= 0:
        return None
    native = os.environ.get(HANG_DUMP_NATIVE_ENV, "1").strip() != "0"
    return HangDump(
        rank,
        after,
        idle_s,
        pyspy=os.environ.get(HANG_DUMP_PYSPY_ENV) or None,
        out_dir=os.environ.get(HANG_DUMP_DIR_ENV, "").strip() or None,
        native=native,
        progress=progress,
    )
