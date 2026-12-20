.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Idle request notification for MPI executors
==========================================

Idle request notification is an **automatic, opt-out** host-CPU wait policy for non-pipelined
MPI worker groups. When the leader's request queue is empty, followers
wait on a notification instead of remaining inside the request-count MPI
collective. When new work arrives, the leader's notice carries its request
count (up to 2,097,150), so followers skip the count collective, and the
existing payload broadcast resumes. Sampling and the model computation are
unchanged.

Each follower is notified through the tier that matches where it runs.
Followers on the leader's node wait on one shared-memory futex, so a single
``FUTEX_WAKE`` system call wakes all of them, with no socket or interface
configuration. A native helper in ``libth_common.so`` drives that futex when it
loads: followers count themselves before they park, so a wake with no follower
parked makes no system call. Without the helper, pure Python drives it, and
every wake makes one ``FUTEX_WAKE`` call; a follower whose implementation
differs from the leader's waits on its own channel instead, as a follower on
another node does. MPI rank zero logs the implementation in use. Followers on
other nodes each wait on an
authenticated channel of their own, so a notice wakes one thread on the
follower: by default an RDMA queue pair whose completions interrupt a CPU the
follower may run on, where its thread sleeps, or else a TCP connection, also
through NIQL, in whose receive the thread waits.

Automatic selection enables it when every rank meets the prerequisites below;
otherwise the original wait remains in use. It does not promise an application
throughput gain or transparent recovery after a rank fails.

Configuration
-------------

Set these variables before creating the executor, and propagate them to every
participating MPI rank through the launcher's normal environment mechanism:

``TLLM_MPI_IDLE_NOTIFICATION``
    Unset or ``auto`` selects notification automatically when prerequisites
    are met. ``0`` on any participating MPI rank opts the entire group out.
    ``1`` is retained as an alias for ``auto``, not a force-on mode. Missing
    capabilities/configuration keep the original wait even with ``1``.
    Other values are rejected collectively. This is not a live toggle for an
    already running executor.

``TLLM_MPI_IDLE_NOTIFICATION_REMOTE``
    How followers on other nodes wait; the leader sends each notice from its
    own thread, and each follower's waiting thread waits on its own channel,
    where ``ZeroMqQueue`` first wakes an I/O thread on each side.

    * ``rdma``: an RDMA reliable-connected queue pair per follower (NIQL's
      ``niql_remote``, built into ``libth_common.so``). The follower's receive
      completions use the completion vector whose interrupt targets a CPU in
      its thread's affinity, and the thread sleeps on that vector's channel
      pinned to that CPU, regaining its affinity when it wakes. The NIC's
      interrupt then wakes it where it sleeps. A thread whose affinity no
      longer holds that CPU when it waits (pinned to another CPU after its
      channel opened) sleeps where it is instead, and the interrupt wakes it
      there.
    * ``tcp``: a TCP connection per follower through the same ``niql_remote``,
      on the IPv4 address of the card the rule gives the follower (see
      below); the follower's thread waits in NIQL's receive.
    * ``zmq``: ``ZeroMqQueue``.

    Unset or ``auto`` tries ``rdma``, then ``tcp``. Each rank's value can only
    narrow that choice, and ``zmq`` on any rank keeps ``ZeroMqQueue`` for every
    remote follower. Each remote follower takes a transport that it and the
    leader can set up: RDMA is tried first, then TCP, and where both are safe
    the measure below keeps the faster. RDMA and TCP followers can mix in one
    group; a follower that can set up neither puts the whole group on
    ``ZeroMqQueue``, the last resort, which needs every remote follower's
    socket address, bound outside a VRF (``ZeroMqQueue`` binds and connects
    by the main routing table), and a leader's path to it that setup does not
    refuse (see ``TLLM_MPI_IDLE_NOTIFICATION_FRONTEND_TCP``): a refused path
    is not a failed transport, and ``ZeroMqQueue`` does not take it either.
    Without both for each, the group keeps the original wait across nodes,
    and every rank logs why. MPI rank zero logs how many followers use each transport
    and the cards the leader sends from, then every follower's transport and
    why: an RDMA follower's card and tier, and for another transport why each
    earlier one failed for it. These group lines are at INFO, and so is any
    rank's line that says why something fell back; each rank's card line and
    socket address, and the leader's path to each follower, are at DEBUG.
    Other values are rejected collectively.

    RDMA needs, on a remote follower: libibverbs at runtime (it is loaded
    with ``dlopen``; in a container, its devices mapped in), ``RLIMIT_MEMLOCK``
    of at least 256 KiB, a fabric card, and a completion vector of that card
    whose interrupt targets one of the follower's allowed CPUs.

    A fabric card is an active RDMA port with fabric evidence: InfiniBand, a
    RoCE network device in a VRF, a card the job's device list names, or a
    GPU's nearest card behind a shared PCIe switch. The job's list is read
    where NCCL reads it: ``NCCL_IB_HCA`` from the environment, else from
    ``NCCL_CONF_FILE`` (or ``~/.nccl.conf``) and then ``/etc/nccl.conf``;
    else ``UCX_NET_DEVICES``, then ``NIXL_UCX_NET_DEVICES``, a UCX list only
    when it names an RDMA device here. NCCL's syntax applies, with ``^`` and
    ``=``. A list that includes no RDMA device on this host is ignored, with
    one warning, and the next source decides (NCCL itself would not use RDMA
    with it); a list of exclusions always applies.
    A card is never used when one of its network devices carries a default
    route, reaches the server of a mounted network file system, or is named
    in LNet's networks: that is the front end or storage, whatever a list
    says. A job's list only narrows the choice. A follower receives on its
    own GPU's card behind a shared PCIe switch, else on the first fabric card
    by name on its GPU's socket (NUMA node), else not on RDMA. A RoCE port
    needs a v2 GID on a network device with an address; that GID is the
    follower's address, so no map is needed. Nothing is chosen by host name.
    A RoCE port with none of this evidence is not used for RDMA, and the
    follower's line reads ``not-fabric: no fabric evidence found``; to use
    such ports for RDMA, list them in the job's device list, as NCCL and UCX
    jobs usually do already. The never rules still apply to listed ports. On
    a host with no device list and no fabric evidence on any card, NIQL may
    choose a RoCE port by elimination (its tier 3): an active RoCE v2 port
    with an IPv4 GID on the GPU's socket, with no storage use and no never
    rule, when every such port of the host has the same link rate, MTU and
    prefix length. RDMA never uses such a card; TCP does (below).
    The rule reads ``/sys`` and ``/proc`` only. Each rank logs its cards at
    setup, at DEBUG: for each, its tier or why it is not used (the rule that excluded
    it, and "listed by the job but excluded" when a list names such a card),
    its PCIe distance to the rank's GPU, its address and VRF, and the choice.

    The leader sends to each follower from its own card on that follower's
    rail: its card of the same name and link layer (an adapter of one name is
    cabled to the same rail on every host), else a fabric card of the same link
    layer in the same VRF. It never sends from another card, nor from one the
    never rules or a device list exclude, nor from one with more network
    device names than NIQL can check against the never rules. A leader that
    cannot read its cards sends RDMA from none of them, since it cannot check
    them; its remote followers then fall back as without RDMA. After the queue
    pairs connect, the leader sends each follower an authenticated hello and
    waits for its delivery; a follower whose path does not deliver uses TCP,
    and the others keep RDMA. Where RDMA and TCP are both safe for a pair, a
    measure at setup decides between them (see "The leader's send and the
    measure" below).

    TCP uses the same card. A remote follower's socket address is the IPv4
    address of the card the rule gives its own GPU: the address of its RoCE
    GID, or of its InfiniBand card's IPoIB interface. So each rank has its own
    address, and two ranks on one host whose GPUs sit on different sockets
    listen on their own sockets' cards. A card chosen by elimination serves
    TCP too, without the evidence RDMA needs: the leader's connection and
    hello at setup check each follower, with at most 2 s for each connection,
    10 s for the setup and 2 s for the hello. The leader connects to every
    follower before any follower takes its connection, and the setup's next
    collective tells every rank which connections failed, so a connection
    that fails costs the setup about its own time (a refusal at once, an
    unreachable follower its 2 s), not the 10 s bound. A follower they do not
    reach puts the group on ``ZeroMqQueue``, whose own hello must reach every
    follower within 2 s, else every rank keeps the original wait. When the
    hello arrives, the leader's connection must also be the only one that the
    follower's queue has accepted, and still open, so that the follower can tell
    its end apart (see Lifecycle and limits); with another connection accepted,
    or one ended, every rank keeps the original wait too, and the log names
    that reason. A follower
    for which the rule chooses no card has no socket address, and so cannot
    fall back to TCP, unless
    ``TLLM_MPI_IDLE_NOTIFICATION_FRONTEND_TCP=1`` allows the front end. The
    leader connects to each TCP follower from its own card on that follower's
    rail, matched as for RDMA: bound to that card's IPv4 address where only its
    VRF holds the address or the pair pins (below), else from the source
    address the main routing table picks. Each
    follower logs its socket address and where it came from: its card, its
    entry in ``TLLM_MPI_IDLE_NOTIFICATION_ADDRESSES``, or the front-end
    opt-in. The line is at DEBUG, or at INFO with each reason when something
    fell back: a map entry that was unusable or refused, or no card.

    A TCP connection bound only to its card's address leaves by whatever port
    the main routing table's first route for the peer names, and on a host
    whose two ports share one subnet (two planes of a rail) that can be the
    other port. So each end of a pair describes its card, and both ends take
    NIQL's verdict for the pair from the two descriptions. Every end asks for
    the pin, and a pair pins only when both ends ask, the kernel
    lets an unprivileged socket bind to the card's network device, the two
    card addresses share one subnet, each address sits on its card's device
    alone, the reverse-path filter keeps what arrives there (loose or off, or
    the card's route first), and no other local port may answer ARP for the
    card's address. A pinned pair opens both ends' TCP endpoints bound to
    their cards' devices; a card in a VRF is pinned by its VRF already, when
    its address bound there. NIQL keeps a plain listener beside the pinned
    one, and unless the pair is dialed strict (below), if the pinned connection
    fails at setup it connects the plain one. Both ends tell NIQL when the pair
    pins, so a pair with a VRF at one end only is bound by its VRF at that end
    and pinned to its card's device at the other. Each end logs the pair's
    outcome, as NIQL reports it, with NIQL's verdict: at DEBUG when pinned, at
    INFO when it stays unpinned for a reason.

``TLLM_MPI_IDLE_NOTIFICATION_RDMA_DEVICES``
    Optional. Comma-separated RDMA device names, in order of preference, that
    replace the fabric-card rule on that rank, for an operator who knows the
    fabric (as ``NCCL_IB_HCA`` names it for NCCL). The never rules still
    apply: a listed card that carries a default route, reaches a file system's
    server or is LNet's is logged as "listed but excluded" and not used. With
    no listed card left, that follower has no RDMA. Without a socket address
    it may still use (the front end's, with
    ``TLLM_MPI_IDLE_NOTIFICATION_FRONTEND_TCP=1``), the group keeps the
    original wait; with one, it uses TCP where
    ``TLLM_MPI_IDLE_NOTIFICATION_REMOTE`` allows TCP, else ``ZeroMqQueue``. A
    malformed value keeps the original wait.

    To see which card each GPU of a node would use, without starting a server,
    run ``python3 -m tensorrt_llm._torch.pyexecutor.remote_wake --probe`` on the
    node, with ``--devices "$TLLM_MPI_IDLE_NOTIFICATION_RDMA_DEVICES"`` where
    this variable is set: the probe does not read it, and without the list it
    shows the fabric-card rule's choice. It prints each GPU's line and one JSON
    record, and reads ``/sys`` and ``/proc`` only.

``TLLM_MPI_IDLE_NOTIFICATION_FRONTEND_TCP``
    Unset or ``0``: setup refuses a notice path that the checks below find to
    be a front-end, management or storage path. A TCP follower's address is
    its fabric card's (see
    ``TLLM_MPI_IDLE_NOTIFICATION_REMOTE``), and it is still refused when the
    network device that holds it meets one of the rules that keep RDMA off a
    card: it carries a default route, the server of a mounted network file
    system is reached through it, or LNet's networks name it. The leader
    likewise does not connect to a follower when its connection would leave
    from such a device: the one that holds the address the connection leaves
    from, which is the leader's own card's address when it binds inside that
    card's VRF, else the source address the kernel's route lookup gives for
    a TCP connection to the follower (policy routing included, a rule that
    selects by protocol too). Such a route can leave through another device
    than the one that holds its source address (a rule or a route's
    preferred source can name another device's address, and a VRF's table
    can route a connection bound inside it through another of the VRF's
    devices, so the leader looks that route up through the VRF, from the
    address the connection binds, which a rule that selects by source
    matches too): that device
    is judged by the same rules, and a refusal of either device refuses the
    connection. That first lookup carries no destination port,
    since the follower's socket has none yet, so a refusal there is not final
    (the leader logs it, and the follower still opens its listener): before it
    dials, the leader looks up the route again with the port the follower's
    listener took, so a rule that selects by port applies too, and that lookup
    decides. A kernel before Linux
    4.17 cannot look up a route by protocol and port; NIQL then answers as
    for a UDP socket connected to the follower, and the first such answer is
    logged. A plain connection after a pinned one fails at setup binds no source
    address outside a VRF, so it takes that route; inside a VRF it binds its
    address there, the source its screen judged. Where that route leaves from
    such a device but NIQL's verdict pins the pair, the leader judges the
    pinned route instead (the kernel's route from the address the pinned
    connection binds, its card's, through the pin's device or, where the
    leader's VRF pins its end, through the VRF) and
    serves the pair only while it stays pinned. So it does where only the
    route by the plain listener's port leaves from such a device, and the
    route by the pinned listener's port does not. It dials such a pair strict,
    so it never takes the plain path: if the pinned connection fails at
    setup, the connect fails and the pair gets no socket notices. The remote
    tier applies the same rules
    to a TCP channel's path as to an RDMA card (``niql_remote_path_rules``). An address
    they cannot judge is refused: an IPv6 address, or one that no local device
    holds and no route reaches. For an address that no local device holds, the
    rules take the device of the main routing table's longest matching route;
    policy rules and VRF tables are not read there.
    A follower without a fabric card, or whose card has no IPv4 address these
    rules accept, has no socket address. One with a fabric card still receives
    over RDMA where RDMA is allowed; otherwise, or when its RDMA path fails,
    the group keeps the original wait across nodes, and every rank logs why.
    ``1`` allows the front end, for
    hosts whose only path to the leader is the front end: such a follower then
    takes the address its host's routing table sends from to the leader's host
    (as the follower's host resolves the leader's host name), whose device may
    carry a default route and reach file servers, but must not be LNet's. A
    device that only reaches storage, or that LNet's networks name, stays
    refused. A follower whose card has an IPv4 address these rules accept keeps
    that address. Every rank takes the leader's value; other values are
    rejected collectively.

``TLLM_NODE_WAKE_LIBRARY`` and ``TLLM_REMOTE_WAKE_LIBRARY``
    For tests: the path of a library that exports the native node-wake helper,
    or NIQL's ``niql_remote`` functions, built separately. Unset uses
    ``tensorrt_llm/libs/libth_common.so``. A ``niql_remote`` library must be
    NIQL ABI 2.7 (1.0.0-rc8.32) or newer: the remote tier binds every function
    it calls when it loads the library, and a library that lacks one does not
    load.

``TLLM_MPI_IDLE_NOTIFICATION_ADDRESSES``
    Optional, and not needed: each remote follower's socket address is its
    fabric card's (see ``TLLM_MPI_IDLE_NOTIFICATION_REMOTE``). The map is an
    operator's override, a JSON object mapping short hostnames to locally
    assigned, peer-reachable IPv4 addresses; keys use the hostname before its
    first dot. A host's entry is one address for every rank on that host, and
    each rank uses it only when a card that the fabric-card rule admits for
    that rank's own GPU holds it: the card the rule chooses, or another fabric
    card on the GPU's socket. A RoCE card holds the addresses of its GIDs; an
    InfiniBand card holds its IPoIB interface's first IPv4 address, the one
    NIQL describes the card with, and not the interface's other addresses.
    The entry must also pass the same rules as any socket
    address (not loopback, unspecified or multicast; not on a front-end,
    management or storage path). Otherwise the rank refuses
    the entry, says why on its socket-address line, and uses its card's
    address; a malformed map is refused the same way. So an entry on one
    socket's card serves the ranks whose GPUs sit on that socket, and the
    other ranks use their own cards. On a RoCE card that has a GID for the
    rank's socket address, that GID is used. Only a remote follower without
    RDMA needs a socket address: a follower whose GPU has a fabric card
    receives over RDMA without one, so a missing or unusable address only
    rules out TCP and ``ZeroMqQueue`` for it.

For example, an operator who wants specific addresses can create a launcher
configuration file using the following **placeholder schema**, replacing all
placeholders with the current deployment information rather than copying
addresses from another machine:

.. code-block:: json

    {
      "<short-hostname-1>": "<locally-assigned-peer-reachable-IPv4-1>",
      "<short-hostname-2>": "<locally-assigned-peer-reachable-IPv4-2>"
    }

Then configure the existing MPI launch environment:

.. code-block:: bash

    export TLLM_MPI_IDLE_NOTIFICATION_ADDRESSES="$(cat /path/to/interface-map.json)"
    # TLLM_MPI_IDLE_NOTIFICATION may remain unset (the default is auto).
    # Launch with the interface map propagated to every MPI rank.

Do not put credentials or authentication keys in this map. The existing
``ZeroMqQueue`` creates authentication material and exchanges endpoints through
MPI bootstrap. It selects an available port; no fixed port is required in the
map. Successful local binding alone does not establish cross-host reachability
or firewall admission: the setup's connection does. For ``ZeroMqQueue`` that is
a hello the leader puts on each remote follower's queue at setup; a follower
that does not get it within the bound keeps every rank on the original wait.

A ``ZeroMqQueue`` follower's socket stays bound while its queue is open, and
ZeroMQ admits a new peer whenever the leader's connection is down. Once the
leader's connection has ended after setup, though, the follower ends its loop
with an error (see Lifecycle and limits), so a peer admitted then cannot keep
it waiting. Each
notification queue therefore sets two limits before it binds or connects: a
receive queue of one message, which holds the protocol's one outstanding
notice, and a frame size of the largest hello or notice. ZeroMQ disconnects a
peer that sends a larger frame. The frame limit bounds each frame, not a
multipart message, so a peer without the key that reaches a follower's listener
can grow its queue with one unending message; HMAC rejects a message only once
it is complete. ``ZeroMqQueue`` checks each frame's HMAC before it
unpickles it. A follower's queue is bound, and a bound ``ZeroMqQueue`` drops a
frame that fails the check, logs it and keeps waiting, so such a frame does not
end the follower's wait.

An address may be local only inside a VRF, as on hosts that put each rail's
RoCE virtual functions in a per-plane VRF: the main routing table has no route
to the peers. NIQL binds a socket whose address only VRF ports hold inside that
VRF before it binds the address, even where ``net.ipv4.ip_nonlocal_bind=1``
would let a plain bind succeed. A follower's TCP channel therefore listens
inside the VRF of the interface that carries its address, and the leader
connects to it from its own card on that rail, inside that card's VRF. No map
entry is needed for either. Each end names that card to NIQL (its device and
port), so NIQL binds in the VRF where that card holds the address, also where
another VRF holds the same address; an address in two VRFs that no card names
is not bound. Where NIQL cannot read that VRF, it binds plainly
only if ``ip_nonlocal_bind`` reads 0, and otherwise fails closed. A card
whose address's VRF NIQL could not read gives no socket address. A later
read could find a VRF whose route setup did not screen. An address
that a port outside every VRF holds binds plainly, as before, and the leader
then connects from the source address the main routing table picks, which the
rules above judge.

A TCP follower's endpoint listens on its socket address, on an available port,
only during setup. Its endpoint blob, which carries a random admission token,
and a random 32-byte message key reach the leader only through MPI bootstrap.
NIQL admits only the connection that presents the token, checking a few
pending connections at once with a time limit on each, then closes the
listener. Every notice is a fixed 48-byte record: the epoch, the ready bit, the
request count and an HMAC-SHA256 over them with that follower's key. The
follower checks the MAC in constant time before it reads the record; nothing is
deserialized.

An RDMA follower's queue-pair blob and message key likewise reach the leader
only through MPI bootstrap, and its notices carry the same MAC: a queue pair is
not an authenticated peer. The queue pairs grant no remote memory access, so a
peer can only send into the few receive buffers the follower posted.

The shared-memory segment for same-node followers is created by the leader
under ``/dev/shm`` with a random name, ``O_EXCL`` and mode ``0600``. Its name
and a random 64-bit nonce reach the followers only through MPI. A follower
attaches only to a regular file owned by its own user, with mode ``0600``, the
expected size and the matching nonce. The leader removes the name once its
node's followers have attached. Ranks that cannot attach, for example because
they do not share ``/dev/shm`` with the leader, wait on their own channels
instead, as followers on other nodes do.

To opt out on the next executor creation:

.. code-block:: bash

    export TLLM_MPI_IDLE_NOTIFICATION=0
    unset TLLM_MPI_IDLE_NOTIFICATION_ADDRESSES

The leader's send and the measure
---------------------------------

While the leader waits idle, it seals the notices for the likely request
counts ahead. It then wakes every remote follower and the same-node
followers in one call of NIQL's wake group in ``libth_common.so``: it posts
every RDMA follower's notice before it checks their completions, sends each
TCP follower's with one send that does not wait, then publishes the
same-node value. When the wake group cannot be created, the leader seals and
sends each follower's notice in turn, with the same send that does not wait.
Either way, the leader keeps the GIL through those sends, and a TCP frame the
kernel takes only in part, or not at all, is finished afterwards with the GIL
released. A live follower has at most one notice unread, so a frame still
unsent 10 seconds later fails the leader's loop instead of waiting on.
``ZeroMqQueue`` followers are unchanged. MPI rank zero logs the send in use.

A remote follower that RDMA serves, and whose pair NIQL's verdict finds safe
on TCP too (the same card pair, both addresses clear of the never rules),
also gets a TCP channel at setup. The leader then times the two against each
other for all such followers at once (NIQL's measure: wake round trips on the
two, interleaved, replies on the TCP connection's other direction), each
follower answers in the receive its waiting thread uses, and the follower
keeps the channel with the lower median; RDMA keeps a tie within NIQL's band.
The probes go far enough apart for each follower's CPUs to reach the idle
state they reach between real wakes: twice the deepest idle state's target
residency, from 1 ms to 100 ms, by NIQL's verdict for the pair. A measure
takes about 17 such gaps, once per job, and the leader logs its time at INFO.
The other channel closes. Each end logs the pair's line with both medians,
the transport chosen and why: at DEBUG, or at INFO when the measure gave no
verdict, in which case both channels close and the pair is set up again on
RDMA alone. A pair the measure does not reach (NIQL's verdict finds TCP not
safe for it, or its TCP channel fails at setup) keeps RDMA alone, and the
leader says why at INFO.

Supported modes
---------------

Idle notification supports a non-pipelined MPI TP/CP group with at least
two ranks, TP times CP equal to the MPI world, PP1 and ``MPI_THREAD_MULTIPLE``.
Optional KV-pool rebalance retains its existing pre-fetch executor-loop check;
it does not add an independent idle wake source or periodic notification timer.
Attention-DP and expert parallelism inside that MPI world need no separate
enable flag. Separate DP replicas automatically select the policy in each applicable
multi-rank executor; a one-rank executor has no followers to park. An external
router or Dynamo does not by itself enable this policy in backend workers.

Disaggregated prefill/decode and KV connectors are supported through a shared
quiescence vote before blocking. Every rank must have no live/waiting requests,
pending connector work (with a connector, that includes every tracked send or
save), receive sessions, cancelled receives that are still retiring, deferred
transfer responses or queued control/accumulated requests, and must not be
shutting down (a fatal error marks its own rank only). Without attention DP,
where each rank reads its own live and waiting requests and a fatal error
clears them on its own rank only, the leader opens the vote: its request-count
broadcast proposes to wait for a request only when it is idle itself, and
every rank then votes, whatever its own reading. One busy rank keeps
all ranks on the ordinary nonblocking executor loop, including its existing
transfer completion/error/timeout processing. Completed requests can still own
transfers, so an empty active-request list alone never establishes quiescence.
A context send that only the KV cache transceiver tracks does not keep the
group busy: as without notification, the leader's request fetch then waits no
longer than the transfer poll interval (``kv_transfer_poll_interval_ms``), the
followers park until it returns, and the next pass reaps the completed sends.
The vote is not added to the active-request path and adds no polling timer.

The built-in NGram drafter and its built-in NGram pool are supported: draft
preparation executes inline over scheduled generation requests. Standalone
Suffix Automaton (SA) is supported when the initialized selected model exposes
the built-in SA worker and its metadata refers to the executor's built-in SA
pool. SA executes inside model forward; its pending copies/masks are flushed
on the next forward, and its kernels use the existing current CUDA stream.
Retained completed-request pool contents are cached state, not a background
completion job. Both private and global SA pools retain their original policy.

SA with an additional drafter/draft engine, custom worker/pool, unreviewed
auxiliary state handlers, or missing/mismatched initialized metadata is not
admitted. Custom NGram subclasses/pools and other speculative implementations
are not supported by the current implementation; they are not fundamentally
incompatible with notification. Built-in vanilla MTP, EAGLE-style MTP and
dynamic-tree MTP are also admitted with their matching initialized worker and
metadata, also when a multimodal wrapper keeps the worker on its language model.
Their drafting/commit work runs inside model forward; retained hidden
states and SA-enhancement caches do not independently advance an empty executor.
There is no notification-specific limit on draft length or GPU count. Custom
MTP workers, additional draft engines/drafters, mismatched metadata and unreviewed
auxiliary state handlers remain rejected rather than assuming their progress
contract. Built-in DSpark is admitted in both of its forms, a draft embedded in
the target checkpoint and a standalone drafter, with the worker and metadata
that form selects and under the same conditions as MTP. It accepts, verifies
and drafts inside model forward, and its draft context is request state.
DSpark confidence scheduling, which carries policy state across iterations, its
cost profiler (``TLLM_DSPARK_PROFILE_COSTS``) and custom DSpark workers keep
the original wait. So do DSpark with SA enhancement and the V4.1 worker
(``DSv41DSparkWorker``), whose draft KV the CSA2 cache manager owns.

The existing batching wait is also supported. On an idle fetch whose queue does
not already hold what the fetch returns at once, the whole original queue
operation is deferred until followers are parked, so it still
starts exactly one batch deadline after the initial request/drain. A request
already queued when an idle executor resumes may take the idle notification
route; active traffic keeps its previous route. No additional batching knob,
deadline or queue polling loop is introduced.
Automatic selection retains the original request wait for these modes rather
than disabling model features or forcing an incompatible notification path:

* Ray or TorchDist, which do not use this MPI notification transport;
* pipeline parallelism, whose stage progress is not this one request broadcast;
* resource-governor activity, which has an independent control queue;
* speculative decoding outside the admitted request-bound built-in paths;
* executor sleep/wakeup, which has a separate wake/control lifecycle;
* Gen-admission timing/clock synchronization, which requires executor-loop ticks;
* resident checkpoint mode, whose process capture and restore do not carry this
  policy's channels;
* a model's own request broadcast (a ``RuntimeHooks.request_broadcaster_cls``
  that overrides ``RequestBroadcaster.broadcast``), which takes none of the idle
  hooks;
* a staged benchmark request schedule without attention DP, where one rank can
  reach the idle fetch before the others.

Synchronous multimodal item scheduling is retained only when the executor and
model engine agree on its enabled state and scheduler ownership. On MPI rank zero,
the selected policy is logged as active or inactive with a prerequisite reason.
Prerequisite failure is agreed across ranks before communicator creation.
Unexpected errors after activation are not silently converted into fallback.

Lifecycle and limits
--------------------

Startup validates the selected mode and interface on all ranks, sets up the
leader node's shared-memory segment, and duplicates the metadata communicator
before executor workers start. Each worker creates, uses and closes its own
notification channels. A completed loop waits, for at most one second, until
the notices the leader sent have reached each remote follower, since closing a
queue pair drops sends the NIC has not finished; a TCP channel's close does
not drop what was written, though it confirms nothing. In a group with RDMA or
``ZeroMqQueue`` followers, the ranks of a completed loop then meet before any of
them closes, for at most two seconds: a follower that closed its queue pair
while the leader's flush was still under way would fail that flush, and
``ZeroMqQueue`` confirms no delivery, while its close sends a queued notice
only within its bounded linger. If a rank does not arrive in time, the others
log it and close their queues as their own loops ended: a loop that completed
keeps the bounded linger, and only a loop that did not complete closes with
``LINGER=0``. Teardown never
frees the group's communicator: MPI defines that free as collective, and a
rank whose meeting timed out cannot know whether another rank saw it complete,
so no rank frees it alone. ``MPI_Finalize`` releases it with the process. If
the leader also could not confirm its last notices to a
remote follower, even with one more look after the meeting, that follower may
still be waiting for them; without the meeting, no ``ZeroMqQueue`` follower is
confirmed once the leader has put a notice on its queue after the last
quiescence vote. The leader's executor then fails as a crashed loop does, and
the rank-crash kill ends the world even when a client has received the error,
unless ``TLLM_RANK_CRASH_HARD_KILL_GRACE=-1`` disables it: launcher containment
then has to end it, as below. Every rank enters the quiescence vote only after
it took each notice sent before it, so a loop whose last notice on its queues
was followed by a vote, or that put none on them, left no ``ZeroMqQueue``
follower waiting for one: its missed meeting is only logged.
A failed loop closes at once. The ready path keeps
its existing count/payload behavior; active single-round broadcasting is not
routed through notification. No Python polling thread or periodic wake timer is
added. The leader closes its shared-memory segment when its executor loop ends.
The segment keeps the last notice, so a same-node follower that has not read it
yet, for example one that carries the shutdown request, still gets it; a
follower with nothing left to read gets an error instead of staying parked.

Cancellation and shutdown continue through the existing request queue. The
notification protocol must deliver their normal request-count/payload path;
it is not a separate request or cancellation transport. It retains the existing
launcher and rank-crash containment rather than recovering a failed MPI world.
A genuinely failed loop does not wait in collective cleanup before launcher
containment.

A follower parked on an RDMA queue pair is not told when its leader fails: the
queue pair reports nothing to a receiver whose peer has gone. A follower on
TCP or ``ZeroMqQueue`` sees the leader's connection close (for ``ZeroMqQueue``,
see below) and ends its loop with an error. Ending
the rest of the world is left, as for the original wait, to the executor's
rank-crash kill (``TLLM_RANK_CRASH_HARD_KILL_GRACE``), which aborts the MPI
world after an executor loop crashes, and otherwise to the launcher (for example
``mpirun``'s default teardown or Slurm's ``--kill-on-bad-exit``) and the
deployment's health checks. A crash's kill stands down once a client has
received the error, which a parked follower never sees. So when the leader's
send of a notice to remote followers fails, its loop fails as for unconfirmed
last notices (above): the kill then ends the world even when a client has
received the error. A same-node wake that fails after that notice went out
does the same: a failed loop closes the remote channels without confirming it.
Such a loop's teardown logs a close that fails, rather than raise it in place
of the loop's error.

ZeroMQ itself reconnects a lost connection in place of reporting it, so a
notice written to a ``ZeroMqQueue`` connection that then breaks would be lost,
with no error on either side, and the follower would wait for it forever. So a
``ZeroMqQueue`` follower watches its queue's socket with pyzmq's monitor
(``get_monitor_socket`` on the queue's ``socket``), which reports each
connection the socket accepts and each one that ends, by its file descriptor.
At the hello it records the leader's connection, which must be the only one the
socket has accepted by then, and still open: a hello names no connection, so
had the leader's connection ended after its hello, another peer's could be the
only one open. Only that connection's end ends the follower's loop: at once if
it is parked, else at its next wait, after any notice that came before that
end. Another peer that connects and leaves does not end it. A parked follower
waits in one poll on its queue and the monitor, without a timer, so nothing
wakes while the group is idle; frames still pass only through the queue's own
``poll`` and ``get``, and their HMAC check. Both ends of each ``ZeroMqQueue``
connection keep TCP keepalive on, with the TCP channel's timing: a probe after
60 s of silence, then six 10 s apart. So an idle connection whose peer or path
is gone ends within about two minutes; keepalive probes only an idle
connection, so one with a notice in flight ends instead when the kernel's
retransmissions of it run out (about 15 minutes with Linux's default
``tcp_retries2``). The cost is the TCP channel's: a drop of the leader's
connection after setup ends the follower's loop, and so the world, even when no
notice was in flight.

A parked follower does not delay that containment: the launcher's kill ends it
as it ends a follower in the original wait. In a two-node test under Slurm
with PMIx, which killed the leader or a follower while the other ranks were
parked, RDMA followers ended within a fraction of a second with
``--kill-on-bad-exit``. Without it, the step ended when Slurm's PMIx plugin
cancelled it after reporting the lost rank, and the parked followers ended
then, as the original wait's followers did.

These do not cover every way a leader can stop. RDMA followers then stay parked
until the deployment ends them when:

- the leader's node is lost, so no process there exits with an error and no
  rank-crash kill runs;
- the launcher leaves the other ranks running when one rank exits with an
  error or calls ``MPI_Abort``;
- the leader's executor loop fails and its process stays alive without the
  rank-crash kill (disabled with ``TLLM_RANK_CRASH_HARD_KILL_GRACE=-1``, or
  skipped because the error already reached the client), so nothing exits.

Followers do not probe the leader for liveness: the leader only sends, so it
posts no receive buffers that a probe could land in.

The default is auto, not unconditional global enablement.
