<!-- Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->

# Shared deadline and retirement arbitration

This internal package shares only deadline and retirement arbitration. Physical
operation ownership, the six sender states, backend-status polling, receive
cohorts, and `TransferNotSubmittedError` remain in `native/ownership.py`. Native
sessions still order publication, submit transfers, and translate protocol
evidence. This package introduces no KV owner, allocator, public backend API, or
supported configuration.

## Binding responsibilities

| Mechanism | Shared implementation | Integration responsibility |
| --- | --- | --- |
| Deadline arbitration | `RetirementDeadline` serializes exposure, evidence, transfer safety timeout, and grace expiry. | Bind all pieces of one session to the same controller; seal completion only after all expected pieces, including AUX, are accounted for. |
| Native containment | `RetirementWatchdog` latches a controller-wide fatal state, closes admission, and notifies containment once. | Preserve native's executor-fatal callback and keep sessions, manager loans, pools, and agents reachable. |
| Logical outcome | Remains with the integration, outside this package. | Commit failure/cancellation once; bind a metadata-only timeout callback. Late physical completion must not replace that outcome. |

`orchestration/cancellation.py` provides receive cancellation agreement without
owning resources or calling a backend. Each binding supplies one prior-failure
and access-ended vote per required participant. The first complete vote commits
`CANCELLED` or `FAILED`; later votes can permit retirement but cannot rewrite the
outcome. `PENDING` means agreement is not complete, and `NOT_HANDLED` means this
binding did not accept the request. None of these values alone authorizes reuse.

The coordinator exposes this semantic capability to the executor. Native still
collects the evidence, closes real owners and supplies its existing collective;
the executor alone applies the cancellation disposition to `LlmRequest.state`.
After successful closure, the receive owner writes the request's optional
cancellation outcome once for duplicate calls. It is not a second release vote.
Native qualification remains restricted to the existing BF16 context-first gate.
Another binding must demonstrate immutable participant identity, closed admission,
strong resource roots, access-end evidence and symmetric progress before enabling
the same capability. This helper does not qualify another layout or runtime.

Peer cancellation intent uses the existing receive-progress exchange. A wire
transfer ID identifies one vote per rank, not necessarily one local destination:
sampling candidates can share that ID while owning different KV pages. The
coordinator hands off each candidate's unpublished CUDA fences. Once ranks
observe cancellation for a wire, they stop admitting its waiting candidates,
even on a rank with no client abort. Unrelated requests can still run.
A rank can vote safe only after the session and **every** local candidate's
access have ended. A missing local record is not a safe vote. Handoff retries
do not reset the retirement deadline. Once safe, each enrolled candidate gets
the agreed outcome; a shared transfer failure is counted only once.
Qualified group retirement must reach executor failure cleanup on the same poll
across ranks; rank-local retry pacing must not delay an already-retired outcome.
Requests outside this binding retain the legacy rank-aligned cancellation path.

`timeout_s` is the mandatory transfer safety budget from first exposure, not the
overall inference-request deadline. The optional `grace_s` override controls the
non-resettable drain window; omitting it or passing `None` uses `timeout_s`, preserving
native timing. Both effective durations must be finite and positive. Logical delivery
does not stop the safety clock while physical claims remain; externally managed
deadlines require a separate binding contract and are not supported by this API.

Only the backend settles its physical operations and performs required peer
notifications, including native `FAILED_QUIESCED`. For the planned shared-runtime
binding, the holder reads `Attempt.quiesced()` for access-end evidence and
`Attempt.poll()` separately for the logical outcome. It must not poll raw transport
status or drive native ownership transitions. These are binding requirements, not
new APIs introduced by this package.

The arbiter neither polls a backend nor determines physical settlement. It retains
opaque claims; `RetirementDeadline.settle()` grants retirement permission after
safe evidence, but does not establish quiescence or complete backend I/O.
A backend error, elapsed time, logical failure, or empty report count is not
quiescence. The existing native fatal policy is unchanged: retirement at or after
fatal expiry remains prohibited even if DONE arrives later.

The watchdog reports two fatal kinds. `deadline` means an existing owner still
has unproven access at its fixed grace deadline. `ownership_handoff` means an
already-admitted accessor cannot enter bounded retirement tracking. For example,
an unpublished receive can still have a local CUDA writer when shutdown closes
watchdog admission. Retaining its request and fence prevents reuse, but the
unregistered record has no retirement clock; an unsafe TP vote alone cannot
bound that wait, especially if watchdog progress has stopped. The binding must
keep those roots and call `fail_closed()` rather than release them or wait
indefinitely. This does not make ordinary shutdown fatal: owners registered
before shutdown continue their existing drain. A separate local-wait alternative
would need its own bounded progress, root retention, and access-end contract.
Both fatal kinds preserve the first decision and notify containment only once.

Future bindings may use qualified lease isolation or binding/domain quarantine
instead of executor termination. The scope depends on the proven access boundary,
not host versus GPU memory alone. For example, host staging can retain affected
resources while independent work continues only when access is confined, associated
registrations and local copies remain protected, and retained resources stay bounded.
In these future nonfatal scopes, late `Attempt.quiesced()` evidence must permit
idempotent lease return once the lease's access claims are settled. Lease return
must not rewrite the committed logical outcome, reopen quarantined admission, or
bypass the lender's remaining local-copy and reuse checks.

In these qualified nonfatal scopes, a capacity-only admission pause may resume when
safe lease returns restore the holder's admission budget. A separate quarantine,
shutdown, or fatal gate must still block admission. Restored capacity does not reset
deadlines or revive failed or cancelled requests.

Only bindings that accept executor-fatal containment may register claims with the
current watchdog. A binding that must keep the executor running must keep its claims
off this watchdog. Its holder must separately qualify lease isolation, retention
limits, and evidence-driven late cleanup under the fixed deadline/grace policy;
keeping claims off this watchdog does not remove those safety obligations.
This extraction neither implements nor qualifies that nonfatal path. Changing only
the callback leaves the controller-wide fatal gate in place and cannot enable
continued admission or late retirement.

`RetirementWatchdog.has_unclosed_owners` is a non-raising snapshot of unclosed owners
or fatal retention, not access-end evidence or teardown permission. It does not close
admission or stop progress. Native `require_retired()` and `stop()` remain strict guards;
the query cannot replace their locked checks. Future shared shutdown orchestration may
clean up independent resources while retaining affected storage, registrations, owner
roots, and required progress; scoped shutdown is not implemented here.

The integration must couple evidence and strong resource roots. Merely constructing
an arbiter does not pin KV Manager pages, hold a registration, or acquire a
manager reference. `expose(*owners)` can retain multiple opaque claims atomically;
each claim requires its own access-end evidence before `settle()`. In particular,
native `resources_drained` includes the session predicate, so a separately exposed
loan cannot wait on that predicate to settle itself. Release/refcount operations
remain with the resource owner and must be idempotent.

Native retirement compatibility imports refer to these same arbitration classes;
native operation bookkeeping does not change wire messages, activation, or task
outcomes. The module-level tests cover opaque-claim arbitration and native owners
bound to it, not a production runtime adapter or a qualified shared-transfer profile.
The runtime integration must still agree its participant mapping, session boundary,
resource-root binding, backend evidence, and containment callback before adoption.
