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
"""Conversation key extraction, pinning router, and hot-reloaded routing policies."""

import asyncio
import collections
import glob
import hashlib
import importlib.util
import inspect
import itertools
import json
import os
import re
import threading
import time

from .protocol import LOG, header_value, in_thread

# Checked in order. A header wins because it is the only source a client can
# set deliberately; everything below is inferred from what clients already send.
_CONVERSATION_HEADERS = ("x-conversation-id", "x-session-id", "session-id", "thread-id")

# Where each API surface keeps its conversation identity. Measured against
# 2501 captured requests rather than guessed:
#   /v1/responses         prompt_cache_key, on 58% of them, one value per
#                         session and about 120 requests per value.
#   /v1/chat/completions  client_metadata.session_id -- nested, which is why a
#                         scan of top-level body keys finds nothing and makes
#                         this surface look unroutable.
# The order requests are asked for their identity. Each entry is one of
#   header:<name>       a request header
#   body:<a.b.c>        a body field, dotted for nesting
#   prefix              hash the opening of the conversation
# Configurable because a client that appears later should not need a code
# change to be routed, and because the right order is a property of the fleet's
# traffic rather than of the gateway.
DEFAULT_KEY_SOURCES = (
    "header:x-conversation-id",
    "header:x-session-id",
    "header:session-id",
    "header:thread-id",
    "body:prompt_cache_key",
    "body:previous_response_id",
    "body:conversation_id",
    "body:client_metadata.session_id",
    "body:client_metadata.thread_id",
    "body:metadata.session_id",
    "body:metadata.conversation_id",
    "prefix",
)

POLICIES = ("least_conversations", "least_inflight", "round_robin", "longest_lived")


class PolicyDir:
    """Custom routing policies, loaded from .py files in a directory.

    A directory rather than an HTTP endpoint, deliberately. A policy is code,
    and this gateway authenticates with a username that its own users file
    describes as guessable -- so taking code over HTTP would make "knows a
    colleague's name" enough to run anything on this node. Writing a file to
    the shared filesystem is a far higher bar, and it is the same bar the
    fleet directory already sets for registering a backend.

    A file defines `select(accepting)` and is named by the policy it provides:
    `prefill_aware.py` supplies `prefill_aware`. `accepting` maps job id to
    `(conversations, inflight, remaining_seconds)`; return one of its keys. A
    `select(accepting, pools)` with a second positional parameter is also
    handed `pools`, which maps job id to pool name ("default" for the
    gateway's own fleet), so a policy can treat the models it serves
    differently. It is empty on a gateway with a single pool.

    Custom policies run on the request path, so failure is contained rather
    than trusted away: anything that raises, returns a job that is not on
    offer, or takes the process down a path the built-ins would not is counted
    against the policy, and after `strikes` it is dropped and placement falls
    back to least_conversations. Editing the file clears the count -- the
    intended way to fix a policy is to fix it, not to restart the gateway.
    """

    strikes = 3

    def __init__(self, path, strikes=None):
        self.path = path
        self.policies = {}
        # Policies whose select() takes a second positional argument, the pool
        # of each backend. Decided once at load, not per call.
        self.wants_pools = set()
        self.mtimes = {}
        self.failures = collections.Counter()
        self.disabled = set()
        if strikes is not None:
            self.strikes = strikes

    def names(self):
        return tuple(sorted(n for n in self.policies if n not in self.disabled))

    def reload(self):
        """Pick up new, changed and deleted policy files. Never raises."""
        if not self.path:
            return
        try:
            paths = sorted(glob.glob(os.path.join(self.path, "*.py")))
        except OSError as exc:
            LOG.warning("policy dir unreadable: %s", exc)
            return
        seen = set()
        for path in paths:
            name = os.path.splitext(os.path.basename(path))[0]
            if name.startswith("_"):
                continue
            seen.add(name)
            try:
                mtime = os.path.getmtime(path)
            except OSError:
                continue
            if self.mtimes.get(name) == mtime:
                continue
            self.mtimes[name] = mtime
            # An edit is a retraction of the last verdict on this policy.
            self.failures.pop(name, None)
            self.disabled.discard(name)
            fn = self._load(path, name)
            if fn is None:
                self.policies.pop(name, None)
                self.wants_pools.discard(name)
                continue
            self.policies[name] = fn
            if takes_pools(fn):
                self.wants_pools.add(name)
            else:
                self.wants_pools.discard(name)
            LOG.info("routing policy loaded: %s (%s)", name, path)
        for name in [n for n in self.policies if n not in seen]:
            self.policies.pop(name, None)
            self.wants_pools.discard(name)
            self.mtimes.pop(name, None)
            self.failures.pop(name, None)
            self.disabled.discard(name)
            LOG.info("routing policy withdrawn: %s", name)

    def _load(self, path, name):
        """Import one file. A broken policy costs itself and nothing else."""
        if name in POLICIES:
            LOG.warning("policy %s shadows a built-in; ignoring %s", name, path)
            return None
        try:
            spec = importlib.util.spec_from_file_location("kfpolicy_" + name, path)
            if spec is None or spec.loader is None:
                raise ImportError("no loader for %s" % path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        except Exception as exc:  # noqa: BLE001 - arbitrary user code
            LOG.warning("policy %s failed to load: %s: %s", name, type(exc).__name__, exc)
            return None
        fn = getattr(module, "select", None)
        if not callable(fn):
            LOG.warning("policy %s defines no select(accepting); ignoring", name)
            return None
        return fn

    def run(self, name, accepting, pools=None):
        """Ask a custom policy to place a conversation, or return None.

        None means "the caller should use the built-in default" and is the
        answer for every way this can go wrong, so the request path has one
        branch instead of a taxonomy of failures. `pools` maps job id to pool
        and reaches only the policies that ask for it.
        """
        fn = self.policies.get(name)
        if fn is None or name in self.disabled:
            return None
        try:
            if name in self.wants_pools:
                picked = fn(dict(accepting), dict(pools or {}))
            else:
                picked = fn(dict(accepting))
        except Exception as exc:  # noqa: BLE001 - arbitrary user code
            return self._strike(name, "%s: %s" % (type(exc).__name__, exc))
        if picked not in accepting:
            return self._strike(name, "returned %r, which is not on offer" % (picked,))
        return picked

    def _strike(self, name, why):
        self.failures[name] += 1
        count = self.failures[name]
        if count >= self.strikes:
            self.disabled.add(name)
            LOG.error(
                "routing policy %s disabled after %d failures (%s); "
                "placement falls back to least_conversations until the "
                "file is edited",
                name,
                count,
                why,
            )
        else:
            LOG.warning("routing policy %s failed (%d/%d): %s", name, count, self.strikes, why)
        return None


def takes_pools(fn):
    """True when a policy's select() has room for a second positional argument."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    positional = 0
    for param in params:
        if param.kind == param.VAR_POSITIONAL:
            return True
        if param.kind in (param.POSITIONAL_ONLY, param.POSITIONAL_OR_KEYWORD):
            positional += 1
    return positional >= 2


def default_policy_dir(users_path):
    """`policies/` beside the users file, when it exists; otherwise None.

    The same derivation as pools.conf, and for the same reason: a handover
    successor runs with its predecessor's command line, so a gateway started
    without --policy-dir can only gain custom policies from a directory it
    finds by itself.
    """
    if not users_path:
        return None
    candidate = os.path.join(os.path.dirname(os.path.abspath(users_path)), "policies")
    return candidate if os.path.isdir(candidate) else None


SAFE_JOB_ID = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")


def registration_path(fleet_dir, job_id):
    """Where a backend's registration file goes, or None if the id is unsafe.

    The id becomes a filename, so it decides where this writes. `../../x` or an
    absolute path would put a file wherever the gateway can reach, and this is
    reachable by anyone the users file admits -- which that file says is anyone
    who can guess a colleague's name. The check is a whitelist because a
    blacklist of traversal spellings is a game nobody wins.
    """
    if not isinstance(job_id, str) or not SAFE_JOB_ID.match(job_id):
        return None
    path = os.path.join(fleet_dir, job_id + ".json")
    # Belt and braces: even a whitelist-passing id must not escape the dir.
    if os.path.dirname(os.path.abspath(path)) != os.path.abspath(fleet_dir):
        return None
    return path


def known_policies(router):
    """Built-ins plus whatever the policy directory currently offers."""
    custom = getattr(router, "policies", None)
    return tuple(POLICIES) + (custom.names() if custom is not None else ())


def conversation_prefix(payload):
    """Hashable bytes for the part of a conversation that does not change.

    A last resort, used only when a client sends no identity of its own. Agent
    turns replay the whole history, so the opening of that history is stable
    for the life of the session -- and it is also exactly the prefix whose KV
    cache the routing exists to reuse.

    Only the first two entries are hashed. Including more would fold in text
    that grows every turn, and the key would then change under the session it
    is supposed to pin.
    """
    parts = []
    instructions = payload.get("instructions")
    if isinstance(instructions, str) and instructions:
        parts.append(instructions)
    for field in ("input", "messages"):
        value = payload.get(field)
        if isinstance(value, str) and value:
            parts.append(value)
            break
        if isinstance(value, list) and value:
            try:
                parts.append(json.dumps(value[:2], sort_keys=True, separators=(",", ":")))
            except (TypeError, ValueError):
                pass
            break
    if not parts:
        return None
    return "\0".join(parts).encode("utf-8", "replace")


def dig(payload, path):
    """Follow a dotted path into a decoded body, returning a string or None."""
    node = payload
    for part in path.split("."):
        if not isinstance(node, dict):
            return None
        node = node.get(part)
    return node if isinstance(node, str) and node else None


def conversation_key(headers, body, sources=DEFAULT_KEY_SOURCES):
    """Identify the conversation a request belongs to, or None.

    Sources are tried in order and the first that answers wins, so the caller
    controls precedence without this function knowing which client is which.
    """
    payload = None
    decoded = False
    for source in sources:
        if source.startswith("header:"):
            value = header_value(headers, source[7:])
            if value and value.strip():
                return "hdr:" + value.strip()
            continue
        if not body:
            continue
        if not decoded:
            decoded = True
            try:
                payload = json.loads(body)
            except (ValueError, UnicodeDecodeError):
                payload = None
            if not isinstance(payload, dict):
                payload = None
        if payload is None:
            continue
        if source.startswith("body:"):
            path = source[5:]
            value = dig(payload, path)
            if value:
                return "%s:%s" % (path, value)
        elif source == "prefix":
            prefix = conversation_prefix(payload)
            if prefix:
                return "prefix:" + hashlib.sha256(prefix).hexdigest()[:32]
    return None


# The headers trtllm-serve's serve edge reads a conversation id from
# (tensorrt_llm/serve/conversation_id.py, CONVERSATION_ID_HEADERS), lower-case.
BACKEND_CONVERSATION_HEADERS = frozenset(
    (
        "x-claude-code-session-id",
        "x-claude-session-id",
        "x-session-id",
        "x-correlation-id",
        "x-session-affinity",
        "x-multi-turn-session-id",
    )
)


def with_backend_conversation(headers, conversation):
    """`headers`, plus an X-Session-Id carrying `conversation` when the backend has no other.

    The backend keeps a conversation's turns together only if it can name the
    conversation: its disaggregated router pins an id to one context server,
    and attention-DP conversation affinity pins it to one rank of that
    server, where its KV cache is. A client that names its conversation in a
    header or in the body (Codex's prompt_cache_key) gives the backend that id
    itself. A client that names none gives the gateway only a prefix key, and
    the backend nothing: each turn then lands on a round-robin rank and
    prefills the whole history again.

    In production on 2026-10-21, batch clients' opencode and n3 traffic sent no id in
    any of 3,200 sampled requests. The context side's KV hit rate fell from
    0.68 to 0.45 and the prefill queue p90 rose to 27 s at 120 requests in
    flight. So a prefix key goes to the backend as X-Session-Id, unless the
    client sent one of the backend's own conversation headers.

    Keys from any other source are left alone: the backend reads the same
    header or body field the gateway did.
    """
    if not conversation or not conversation.startswith("prefix:"):
        return headers
    for name, value in headers:
        if name.lower() in BACKEND_CONVERSATION_HEADERS and str(value).strip():
            return headers
    return list(headers) + [("X-Session-Id", conversation)]


class Router:
    """Pins a conversation to a backend and keeps it there.

    Affinity is not about correctness -- any healthy backend can answer any
    request. It is about the prefix KV cache: an agent turn resends the whole
    conversation, so a turn that lands where the previous one landed reuses
    that cache and one that does not pays to rebuild it.

    So a broken pin is a slowdown, never a wrong answer. That is what lets
    every failure here resolve by re-pinning rather than by refusing to serve.

    The exception is a gateway fronting several models, one per pool. A
    conversation that moves to another pool's backend continues on a
    different model: that model reads the first one's output as its own
    history and copies its habits, and the recorded trajectory mixes two
    models. So each conversation also remembers the pool it was first placed
    in (`families`), longer than its pin. With `pool_affinity` it is only
    ever re-placed inside that pool. When no backend of the pool is accepting
    because every one is within its new-conversation margin, the longest-lived
    of them continues the conversation (`last_resort`); when none is left at
    all, the request gets no backend rather than another model's.
    """

    # How long a conversation's pool is remembered after its last request.
    # Longer than the pin: a pin lapses after a quiet spell and is simply
    # rebuilt, but the conversation must come back to the same model even
    # after an agent's longest wait. Campaigns run for at most four hours.
    FAMILY_TTL = 6 * 3600.0

    def __init__(
        self,
        ttl,
        capacity,
        policy="least_conversations",
        state_path=None,
        key_sources=DEFAULT_KEY_SOURCES,
        pool_affinity=True,
        move_rate=0.0,
    ):
        self.ttl = ttl
        self.capacity = capacity
        self.policy = policy
        self.policies = None
        self.key_sources = list(key_sources)
        self.state_path = state_path
        self.pool_affinity = pool_affinity
        # Conversations per minute moved off a backend that is being replaced
        # (Fleet.retiring), ahead of --request-margin; 0 leaves them all to the
        # margin. A token bucket holding at most one move, so moves come evenly
        # spaced rather than in bursts.
        self.move_rate = move_rate
        self._move_tokens = 0.0
        self._move_last = None
        self.pins = collections.OrderedDict()  # key -> (job_id, last_seen)
        # key -> (pool, last_seen): the pool a conversation was first placed
        # in. Kept through unpin, which is the point: a pin is dropped when a
        # client gives up on a backend, and the retry must still find the
        # same model.
        self.families = collections.OrderedDict()
        # Placements refused because no backend of the conversation's pool
        # was accepting, and when that was last logged, per pool.
        self.family_waits = 0
        self._family_wait_logged = {}
        # Re-placements made on a backend of the pool that is near its end,
        # because none of the pool's backends was accepting, and when that was
        # last logged, per pool.
        self.last_resorts = 0
        self._last_resort_logged = {}
        # Set by hand and authoritative: never expired, never displaced by a
        # placement decision. Only a backend that has actually gone away can
        # override one, because the alternative is refusing to serve.
        self.manual = {}  # key -> job_id
        # Which backends are being copied elsewhere, job id -> [(host, port)].
        # Kept here, with the pins, because this file is the set of things a
        # successor has to inherit -- and a handover that silently ends a
        # running mirror experiment is a handover that did not keep its
        # promise. Found the hard way: the second live handover dropped a
        # mirror that had been running for an hour, with no message anywhere.
        self.mirrors = {}
        self.paused = set()  # job ids held out of new placement by hand
        self.hits = 0
        self.misses = 0
        self.rehomed = 0
        # Conversations moved off a backend that was still serving but about
        # to end; `rehomed` counts the ones whose backend was already gone.
        self.relocated = 0
        # Conversations moved off a backend being replaced before it was about
        # to end, at --handover-move-rate.
        self.paced = 0
        self.dirty = False
        self._rr = 0
        # Conversations per backend, maintained incrementally. Rebuilding it by
        # walking `pins` on every request made placement cost O(pins) rather
        # than O(backends), and `pins` is bounded by --sticky-capacity, not by
        # the fleet size: at the 20000 default that was 2.2 ms of the 3.7 ms a
        # request spent routing. Every mutation of `pins` must go through
        # _set_pin/_drop_pin so this stays in step.
        self._tally = collections.Counter()
        self._last_expire = 0.0
        # Writes are serialised and ordered, not just made atomic one at a
        # time. There are two writers inside one process now -- the periodic
        # save and flush_now -- and os.replace makes the loser of a race
        # invisible rather than obviously wrong. See write_snapshot.
        self._write_lock = threading.Lock()
        self._commit_lock = threading.Lock()
        self._commit_fenced = False
        self._snapshots = itertools.count(1)
        self._written_seq = 0
        self._pending_saves = 0
        self._saves_idle = None
        self._save_tasks = set()
        self._pause_tokens = {}

    # -- persistence ------------------------------------------------------
    def load(self):
        """Restore pins written by a previous process.

        Without this, restarting the gateway silently discards every pin, and
        each conversation in flight rebuilds a prefix cache it already had. On
        a fleet whose gateway lives inside a four-hour scheduler job, that is
        not a rare event.
        """
        if not self.state_path or not os.path.exists(self.state_path):
            return
        state = self._read_state()
        if state is None:
            return
        if not isinstance(state, dict):
            LOG.warning("ignoring router state %s: not an object", self.state_path)
            return
        now = time.time()
        restored = 0
        for key, value in (state.get("pins") or {}).items():
            try:
                job_id, last_seen = str(value[0]), float(value[1])
            except (TypeError, ValueError, IndexError):
                continue
            if now - last_seen <= self.ttl:
                self.pins[key] = (job_id, last_seen)
                restored += 1
        # Absent from a file written before conversations remembered their
        # pool, which is every predecessor in the first handover after the
        # upgrade; pinned conversations then learn their pool on their next
        # request (route()).
        for key, value in (state.get("families") or {}).items():
            try:
                pool, last_seen = str(value[0]), float(value[1])
            except (TypeError, ValueError, IndexError):
                continue
            if now - last_seen <= self.FAMILY_TTL:
                self.families[key] = (pool, last_seen)
        self.manual = {
            str(k): str(v) for k, v in (state.get("manual") or {}).items() if isinstance(v, str)
        }
        self.paused = {str(j) for j in (state.get("paused") or [])}
        restored_mirrors = {}
        for job, entry in (state.get("mirrors") or {}).items():
            # Two shapes on disk. A file written before mirrors went
            # multi-target holds ["host", port]; one written after holds
            # [["host", port], ...]. The predecessor in a live handover is by
            # definition running the older code, so the old shape is not a
            # legacy to migrate once -- it arrives at every upgrade.
            if isinstance(entry, (list, tuple)) and entry and isinstance(entry[0], (list, tuple)):
                candidates = entry
            else:
                candidates = [entry]
            targets = []
            for target in candidates:
                # A malformed entry drops that one target rather than the whole
                # restore: everything else in this file is still worth having.
                try:
                    host, port = str(target[0]), int(target[1])
                except (TypeError, ValueError, IndexError):
                    LOG.warning("ignoring unusable mirror entry for %s: %r", job, target)
                    continue
                if host and 0 < port < 65536 and (host, port) not in targets:
                    targets.append((host, port))
            if targets:
                restored_mirrors[str(job)] = targets
        self.mirrors = restored_mirrors
        if state.get("policy") in known_policies(self):
            self.policy = state["policy"]
        sources = state.get("key_sources")
        if isinstance(sources, list) and sources:
            self.key_sources = [str(x) for x in sources]
        # load() is the one path that fills `pins` without going through
        # _set_pin, and it runs after __init__, so the tally has to be rebuilt
        # here. Skipping this leaves every count at zero while the table is
        # full, and least_conversations then reads the whole fleet as idle and
        # piles every new conversation onto whichever job id sorts first.
        self._rebuild_tally()
        LOG.info(
            "router state restored: %d pins, %d manual, %d paused, policy=%s",
            restored,
            len(self.manual),
            len(self.paused),
            self.policy,
        )
        if self.families:
            LOG.info("router state restored: %d conversations' pools", len(self.families))

    def _read_state(self):
        """Decode the state file, or None if it cannot be read right now.

        The bytes are read in one go and parsed afterwards, rather than parsed
        off the handle, so what gets decoded is one consistent set of bytes
        however the file behaves while we are looking at it.

        Read twice before giving up, because the process most likely to call
        this is a handover successor loading while its predecessor is replacing
        this very path. os.replace is atomic, so the content is never half a
        table -- but on the shared filesystem the fleet dir lives on, a client
        holding a cached dentry for the inode that just got replaced gets
        ESTALE instead, which is indistinguishable here from a corrupt file.
        One collision is bad luck; two in a row is a real problem, and the
        caller degrades to an empty table either way rather than failing to
        start. No sleep between the attempts: this runs before the event loop
        does, and a startup stall is the one thing a handover cannot afford.
        """
        failure = None
        for _ in range(2):
            try:
                with open(self.state_path) as handle:
                    text = handle.read()
                if not text or text.isspace():
                    # Never produced by write_snapshot, which only ever renames
                    # a finished file into place -- so an empty one means
                    # something else truncated it, and restoring nothing is the
                    # right reading of it.
                    raise ValueError("file is empty")
                return json.loads(text)
            except (OSError, ValueError) as exc:
                failure = exc
        LOG.warning("ignoring unreadable router state %s: %s", self.state_path, failure)
        return None

    def snapshot(self, force=False):
        """Copy out the state to persist, or None if there is nothing to write.

        Every container here is copied rather than referenced, because the
        write runs on a thread and json.dump would otherwise iterate a table
        the request path is still inserting into. Cheap enough to stay on the
        event loop: at the 20000-pin default it is one dict comprehension.

        `force` is for flush_now. The question a handover asks is "is the file
        current", not "is it newer than the last one written", and those differ
        exactly when the table has not changed since the last periodic save --
        which is also when `dirty` would skip the write and leave the successor
        reading whatever happens to be on disk.
        """
        if not self.state_path or not (self.dirty or force):
            return None
        # Cleared at snapshot time, not after the write: this snapshot is what
        # the write will persist, so a mutation arriving while it is in flight
        # belongs to the next flush and has to re-dirty the table itself.
        self.dirty = False
        state = {
            # Popped by write_snapshot before the dump. It orders two writes
            # against each other inside this process and would mean nothing to
            # anyone reading the file back, so it does not belong on disk.
            "_seq": next(self._snapshots),
            "version": 1,
            "saved_at": time.time(),
            # Always the multi-target shape, [[host, port], ...]. load()
            # accepts both, so a successor on either version reads this.
            "mirrors": {job: [list(t) for t in targets] for job, targets in self.mirrors.items()},
            "policy": self.policy,
            "key_sources": list(self.key_sources),
            "manual": dict(self.manual),
            "paused": sorted(self.paused),
            "pins": {k: [j, t] for k, (j, t) in self.pins.items()},
        }
        if self.families:
            # Ignored by a predecessor's code, which reads only the keys it
            # knows. Left out when empty, as on any single-pool gateway.
            state["families"] = {k: [p, t] for k, (p, t) in self.families.items()}
        return state

    def _fsync_directory(self):
        """Make the rename durable as well as the bytes. Best effort.

        os.replace is atomic for a reader the instant it returns, but the
        directory entry it created only survives the node going down once the
        directory itself is synced. Best effort on purpose: the successor this
        is for reads through the page cache on the same node either way, and
        some shared filesystems refuse an fsync on a directory handle -- taking
        the flush down over that would cost the pins it exists to protect.
        """
        parent = os.path.dirname(self.state_path) or "."
        try:
            handle = os.open(parent, os.O_RDONLY)
        except OSError as exc:
            LOG.debug("could not open %s to fsync it: %s", parent, exc)
            return
        try:
            os.fsync(handle)
        except OSError as exc:
            LOG.debug("could not fsync %s: %s", parent, exc)
        finally:
            os.close(handle)

    def write_snapshot(self, state, fsync=False):
        """Write a snapshot out. Blocking, and safe to run on a thread.

        `fsync` is for handover step 2, where the successor is spawned as soon
        as this returns and so "written" has to mean on the disk rather than in
        this process's buffers. The periodic save leaves it off: an fsync per
        flush onto the shared filesystem costs more than what it protects,
        which is at most one interval of pins and a few re-homed conversations.
        """
        if not state:
            return
        seq = state.pop("_seq", 0)
        # One temp file per snapshot, not one per process. The pid was unique
        # enough while router_state_loop was the only writer; flush_now is a
        # second one in the same process, and two threads sharing a temp path
        # interleave their json.dump into it -- after which os.replace installs
        # the tear, atomically. That is the bug we already had to take back out
        # of the fleet-sync tool, for exactly this reason.
        tmp = "%s.tmp.%d.%d" % (self.state_path, os.getpid(), seq)
        try:
            # Serialised, and ordered. Exclusion alone is not enough: a
            # periodic write whose snapshot predates flush_now's must not be
            # allowed to land after it, or the successor boots from precisely
            # the stale table flush_now was called to get rid of.
            with self._write_lock:
                if seq and seq < self._written_seq:
                    return
                with open(tmp, "w") as handle:
                    json.dump(state, handle)
                    if fsync:
                        handle.flush()
                        os.fsync(handle.fileno())
                with self._commit_lock:
                    if self._commit_fenced:
                        if os.path.exists(tmp):
                            try:
                                os.unlink(tmp)
                            except OSError:
                                pass
                        return
                    os.replace(tmp, self.state_path)
                    self._written_seq = max(self._written_seq, seq)
                if fsync:
                    self._fsync_directory()
        except OSError as exc:
            # Losing the snapshot costs cache warmth on the next restart and
            # nothing else, so it must never take the gateway down with it.
            # Put the flag back, or an unlucky write leaves the on-disk copy
            # behind for as long as nothing else happens to dirty the table.
            LOG.warning("could not save router state: %s", exc)
            self.dirty = True
            if os.path.exists(tmp):
                try:
                    os.unlink(tmp)
                except OSError:
                    pass

    def save(self):
        self.write_snapshot(self.snapshot())

    async def write_snapshot_async(self, state, fsync=False):
        """Write a snapshot on a worker thread while tracking actual thread completion."""
        if state is None:
            return False
        self._pending_saves += 1
        if self._saves_idle is not None:
            self._saves_idle.clear()

        def _run():
            if fsync:
                self.write_snapshot(state, fsync=True)
            else:
                self.write_snapshot(state)

        _run.__name__ = "write_snapshot"
        write_task = asyncio.create_task(in_thread(_run))
        self._save_tasks.add(write_task)

        def _on_done(fut):
            self._save_tasks.discard(fut)
            if not fut.cancelled():
                exc = fut.exception()
                if exc is not None:
                    LOG.warning("background router state write failed: %s", exc)
            self._pending_saves -= 1
            if self._pending_saves == 0 and self._saves_idle is not None:
                self._saves_idle.set()

        write_task.add_done_callback(_on_done)
        await asyncio.shield(write_task)
        return True

    def fence_commits(self, timeout=None):
        """Prevent any late worker-thread snapshot from replacing state_path."""
        self._commit_fenced = True
        if timeout is None:
            with self._commit_lock:
                self._commit_fenced = True
            return True
        acquired = self._commit_lock.acquire(timeout=max(0.0, float(timeout)))
        if acquired:
            try:
                self._commit_fenced = True
            finally:
                self._commit_lock.release()
        return acquired

    async def wait_pending_saves(self, timeout=None):
        """Wait until every in-flight background snapshot write finishes (or timeout)."""
        deadline = None if timeout is None else time.monotonic() + max(0.0, float(timeout))
        while self._pending_saves > 0:
            if self._saves_idle is None:
                self._saves_idle = asyncio.Event()
            if deadline is None:
                await self._saves_idle.wait()
            else:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                try:
                    await asyncio.wait_for(self._saves_idle.wait(), remaining)
                except asyncio.TimeoutError:
                    return self._pending_saves == 0
        return True

    async def flush_now(self):
        """Persist the pin table right now, changed or not, and wait for it.

        Handover step 2, run before the successor is spawned. The successor's
        entire claim to cache affinity is that it boots from a current table,
        and the periodic save is up to thirty seconds behind -- which on an
        agent fleet is every conversation opened in that window, each of them
        arriving at the successor with a cache it will have to rebuild.
        Returns True if something was written.

        Awaitable rather than blocking because the caller is the request path:
        the handover POST is served by the same event loop that is relaying
        every in-flight stream. Snapshot on the loop, write on a thread, same
        split as router_state_loop -- the snapshot has to be taken here or the
        table changes under the thread. That does not buy a free flush: the
        json encode holds the GIL and still costs the loop what the periodic
        save has always cost it (6 ms at the 20000-pin default, measured). What
        it does buy is the half with no upper bound -- the write, the fsync and
        the replace onto a shared filesystem that can stall for seconds --
        happening somewhere other than under the streams being handed over.

        Deliberately not gated on the supervisor lock, unlike the periodic
        save: this runs at step 2, where the caller is still the holder, and a
        flush that quietly did nothing would hand the successor a stale table
        with nothing anywhere to say so.
        """
        state = self.snapshot(force=True)
        return await self.write_snapshot_async(state, fsync=True)

    # -- pin table bookkeeping --------------------------------------------
    # `pins` and `_tally` are one structure in two parts. These three are the
    # only places that write to it.
    def _rebuild_tally(self):
        self._tally = collections.Counter(job_id for job_id, _ in self.pins.values())

    def _set_pin(self, key, job_id, now):
        previous = self.pins.get(key)
        if previous is not None:
            self._tally[previous[0]] -= 1
        self.pins[key] = (job_id, now)
        self.pins.move_to_end(key)
        self._tally[job_id] += 1

    def _drop_pin(self, key):
        dropped = self.pins.pop(key, None)
        if dropped is not None:
            self._tally[dropped[0]] -= 1
        return dropped

    def _expire(self, now):
        """Reclaim pins the TTL has passed, at most once a second.

        This used to run per request, which made every request pay for the
        whole table. It can be amortised because it is only reclaiming memory:
        route() expires the one key it was asked about exactly, so a caller
        never observes a stale pin no matter how long this waits.
        """
        if now - self._last_expire < 1.0:
            return
        self._last_expire = now
        for key in [k for k, (_, seen) in self.pins.items() if now - seen > self.ttl]:
            self._drop_pin(key)
        for key in [k for k, (_, seen) in self.families.items() if now - seen > self.FAMILY_TTL]:
            del self.families[key]

    def _note_family(self, key, pool, now):
        """Remember (or refresh) the pool a conversation is served from."""
        if pool is None:
            return
        previous = self.families.get(key)
        self.families[key] = (pool, now)
        self.families.move_to_end(key)
        if previous is None or previous[0] != pool:
            self.dirty = True
        while len(self.families) > self.capacity:
            self.families.popitem(last=False)

    def _family_of(self, key, now):
        family = self.families.get(key)
        if family is None or now - family[1] > self.FAMILY_TTL:
            return None
        return family[0]

    def forget_pools(self, keep):
        """Forget the pool of every conversation placed in a pool not in `keep`.

        Returns a Counter of the forgotten conversations per pool.

        Pool affinity holds a conversation for its own pool while that pool has
        no backend. That is right while the pool is only between jobs. A pool
        this process does not serve at all -- one retired with drop_pools, or
        taken out of the pools file -- never gets a backend again, so its
        conversations would be held and then refused until FAMILY_TTL ran out.
        On 2026-10-21 that was every bare "ping" probe in production for hours: the
        probe's prefix key had last been placed on the retired model-b pool.
        Forgetting the pool lets such a conversation be placed like a new one;
        the model that wrote its history is gone either way.
        """
        keep = set(keep)
        gone = collections.Counter(pool for pool, _ in self.families.values() if pool not in keep)
        if gone:
            self.families = collections.OrderedDict(
                (key, value) for key, value in self.families.items() if value[0] in keep
            )
            self.dirty = True
        return gone

    def _trim(self):
        # Runs after the insert, not before it. Trimming first leaves room for
        # exactly one more and the table settles one over capacity forever.
        while len(self.pins) > self.capacity:
            key, (job_id, _) = self.pins.popitem(last=False)
            self._tally[job_id] -= 1

    def _take_move(self, now):
        """One paced move, if the --handover-move-rate bucket has one."""
        if self.move_rate <= 0:
            return False
        if self._move_last is None:
            self._move_last = now
        elapsed = max(0.0, now - self._move_last)
        self._move_last = now
        self._move_tokens = min(1.0, self._move_tokens + elapsed * self.move_rate / 60.0)
        if self._move_tokens < 1.0:
            return False
        self._move_tokens -= 1.0
        return True

    def _move_targets(self, key, job_id, accepting, pool_of, now, avoid):
        """Where a conversation pinned to `job_id` could move, without placing it.

        The same pool filter route() applies below, minus the backend itself and
        everything in `avoid`.
        """
        family = None
        if self.pool_affinity:
            family = self._family_of(key, now)
            if family is None:
                family = pool_of.get(job_id)
        return {
            j: v
            for j, v in accepting.items()
            if j != job_id and j not in avoid and (family is None or pool_of.get(j) == family)
        }

    def route(
        self,
        key,
        accepting,
        serving,
        now=None,
        pool_of=None,
        last_resort=None,
        expiring=(),
        retiring=(),
    ):
        """Return the job id to use, pinning the conversation on first sight.

        `accepting` are the backends taking new conversations; `serving` also
        includes those that are draining, because a conversation already pinned
        to one should stay there while it lasts rather than lose its cache to a
        handover it did not need.

        "While it lasts" is what `expiring` bounds: serving backends that will
        be gone before one more request could finish on them (see
        Fleet.expiring). A conversation pinned to one moves for its next
        request, if a backend of its pool that is not itself ending can take
        it. The pin was going to break regardless -- its backend is about to
        be reclaimed or reach its wall clock -- so moving early costs one cold
        prefill, the same one moving late would, and the request is not cut
        off partway. With nowhere better to go the pin stays: the backend it
        has is still the likeliest to finish the request.

        `retiring` (Fleet.retiring) are serving backends being replaced. A
        conversation pinned to one moves earlier, at most `move_rate` per
        minute across all of them, to a backend of its pool that is neither
        retiring nor ending. Its cold prefill on the successor is the same one
        it would pay at the margin, but spread out instead of arriving with
        every other conversation's at once.

        `pool_of` maps job id to pool. With it, a conversation that has been
        served before is re-placed only inside its pool (see the class
        docstring); without it, or with `pool_affinity` off, placement spans
        every pool.

        `last_resort` (job id -> (conversations, inflight, remaining seconds),
        see Fleet.last_resort) are the backends that may still continue a
        conversation of a pool none of whose backends is accepting.
        """
        now = time.time() if now is None else now
        self._expire(now)
        pool_of = pool_of or {}
        if key is None:
            return self.select(accepting, pool_of) if accepting else None
        # A hand-placed pin outranks everything, including the load picture --
        # that is the point of setting one. It still yields to a backend that
        # has actually gone away, because refusing to serve would be worse.
        manual = self.manual.get(key)
        if manual is not None:
            if manual in serving:
                self.hits += 1
                self._note_family(key, pool_of.get(manual), now)
                return manual
            LOG.warning("manual pin %s -> %s is not serving; falling back", key[:40], manual)
        pinned = self.pins.get(key)
        if pinned is not None and now - pinned[1] > self.ttl:
            # The amortised sweep in _expire may not have reached this key yet.
            # Expiring the one key we were asked about is O(1) and keeps the
            # observable behaviour identical to the old full scan per request.
            self._drop_pin(key)
            pinned = None
        leaving = None
        paced = False
        if pinned is not None:
            job_id = pinned[0]
            if job_id in serving and job_id not in expiring:
                # Its backend is being replaced (Fleet.retiring): move it now, a
                # few per minute, rather than with every other conversation
                # there at --request-margin. Only to a backend of its pool that
                # is not going away itself, and a move is spent only when there
                # is one.
                if not (
                    job_id in retiring
                    and self.move_rate > 0
                    and self._move_targets(
                        key, job_id, accepting, pool_of, now, set(expiring) | set(retiring)
                    )
                    and self._take_move(now)
                ):
                    self._set_pin(key, job_id, now)
                    self.hits += 1
                    self._note_family(key, pool_of.get(job_id), now)
                    return job_id
                leaving = job_id
                paced = True
            elif job_id in serving:
                # Still answering, but ending. Whether it moves depends on
                # what its pool can offer, which is known only below.
                leaving = job_id
            else:
                # The backend it was pinned to is gone. Re-pin rather than
                # fail: the conversation loses its cache, which is the whole
                # cost.
                self.rehomed += 1
                LOG.info("conversation %s lost backend %s; re-homing", key[:40], job_id)
        else:
            self.misses += 1
        family = None
        if self.pool_affinity:
            family = self._family_of(key, now)
            if family is None and pinned is not None:
                # Pinned before its pool was recorded -- every conversation
                # restored from a predecessor that did not record pools. Its
                # backend says which pool it belongs to, registered or not.
                family = pool_of.get(pinned[0])
        if family is not None:
            accepting = {j: v for j, v in accepting.items() if pool_of.get(j) == family}
        if leaving is not None:
            # Never onto another ending backend: the accepting set's last
            # resort, when everything is ageing out, can offer one, and
            # trading one ending backend for another buys a cold prefill and
            # nothing else. A paced move also skips backends being replaced,
            # which would only move it a second time.
            avoid = set(expiring) | (set(retiring) if paced else set())
            accepting = {j: v for j, v in accepting.items() if j != leaving and j not in avoid}
            if not accepting:
                # Nothing of the pool is accepting. One of its backends that is
                # only inside its new-conversation margin (Fleet.last_resort) and
                # is not itself ending still outlasts the one the pin has.
                ageing = {
                    j: v
                    for j, v in (last_resort or {}).items()
                    if family is not None
                    and pool_of.get(j) == family
                    and j != leaving
                    and j not in expiring
                }
                if ageing:
                    self.relocated += 1
                    LOG.info(
                        "conversation %s moved off %s, which ends before another request could "
                        "finish (onto the pool's last resort)",
                        key[:40],
                        leaving,
                    )
                    return self._place_last_resort(key, family, ageing, now)
                self._set_pin(key, leaving, now)
                self.hits += 1
                self._note_family(key, pool_of.get(leaving), now)
                return leaving
            if paced:
                self.paced += 1
                LOG.info(
                    "conversation %s moved off %s, which is being replaced (paced, %g/min)",
                    key[:40],
                    leaving,
                    self.move_rate,
                )
            else:
                self.relocated += 1
                LOG.info(
                    "conversation %s moved off %s, which ends before another request could finish",
                    key[:40],
                    leaving,
                )
        if family is not None and not accepting:
            # Fleet.last_resort leaves out draining backends, so the longest-lived
            # of these is one that is not ending whenever there is such a one.
            ageing = {j: v for j, v in (last_resort or {}).items() if pool_of.get(j) == family}
            if ageing:
                return self._place_last_resort(key, family, ageing, now)
            # Another pool's backend would continue this conversation on a
            # different model. No backend is the lesser harm: the client
            # retries, and the pool's backends come back.
            self.family_waits += 1
            # Every conversation of the pool retries while it is out, so
            # this is reported per pool at most every 30 s, with the count.
            if now - self._family_wait_logged.get(family, 0.0) >= 30.0:
                self._family_wait_logged[family] = now
                LOG.warning(
                    "no backend of pool %s is accepting; conversation %s and the pool's "
                    "others wait rather than move to another pool (%d held so far)",
                    family,
                    key[:40],
                    self.family_waits,
                )
            return None
        if not accepting:
            return None
        job_id = self.select(accepting, pool_of)
        self._set_pin(key, job_id, now)
        self._trim()
        self._note_family(key, pool_of.get(job_id), now)
        self.dirty = True
        return job_id

    def _place_last_resort(self, key, family, ageing, now):
        """Continue a conversation on the longest-lived of its pool's ageing backends.

        Every backend of the pool that is left is within its new-conversation
        margin, as when short jobs that started together near their end at
        once. Their successors pass their probes tens of minutes later, longer
        than a client keeps retrying, so waiting for them loses the turn.
        """
        job_id = max(ageing, key=lambda j: (self._stat(ageing[j], 2), j))
        self.last_resorts += 1
        # Reported per pool at most every 30 s, like the waits.
        if now - self._last_resort_logged.get(family, 0.0) >= 30.0:
            self._last_resort_logged[family] = now
            LOG.warning(
                "no backend of pool %s is accepting; conversation %s continues on %s, "
                "%.0f s from its end (%d such placements so far)",
                family,
                key[:40],
                job_id,
                self._stat(ageing[job_id], 2),
                self.last_resorts,
            )
        self._set_pin(key, job_id, now)
        self._trim()
        self._note_family(key, family, now)
        self.dirty = True
        return job_id

    @staticmethod
    def _stat(stats, index):
        return stats[index] if len(stats) > index else 0

    def select(self, accepting, pool_of=None):
        """Place a new conversation according to the current policy.

        `accepting` maps job id to (conversations, inflight, remaining_seconds).
        `pool_of` maps job id to pool; only a custom policy that asks for it
        sees it.

        least_conversations is the default because conversation count is what
        predicts future load: in-flight counts only what is happening this
        instant, and an agent spends most of a turn thinking rather than
        streaming, so a backend holding five idle sessions reads as empty.
        """
        jobs = sorted(accepting)
        custom = getattr(self, "policies", None)
        if custom is not None and self.policy not in POLICIES:
            picked = custom.run(self.policy, accepting, pool_of)
            if picked is not None:
                return picked
            # run() has already logged why. Fall through rather than fail the
            # placement: a bad policy should cost its own behaviour, not the
            # conversation that happened to arrive while it was loaded.
        if self.policy == "least_inflight":
            return min(
                jobs, key=lambda j: (self._stat(accepting[j], 1), self._stat(accepting[j], 0), j)
            )
        if self.policy == "round_robin":
            job = jobs[self._rr % len(jobs)]
            self._rr += 1
            return job
        if self.policy == "longest_lived":
            # Ties broken by load, so a fleet of equally long-lived backends
            # still balances instead of piling onto whichever sorts first.
            return max(
                jobs, key=lambda j: (self._stat(accepting[j], 2), -self._stat(accepting[j], 0))
            )
        return min(
            jobs, key=lambda j: (self._stat(accepting[j], 0), self._stat(accepting[j], 1), j)
        )

    # -- manual control ---------------------------------------------------
    def pin(self, key, job_id):
        self.manual[key] = job_id
        self._set_pin(key, job_id, time.time())
        self.dirty = True

    def unpin(self, key):
        removed = self.manual.pop(key, None)
        self._drop_pin(key)
        self.dirty = True
        return removed

    def counts(self, job_ids):
        # O(backends), not O(pins) -- see _tally in __init__.
        return {job_id: self._tally.get(job_id, 0) for job_id in job_ids}
