# NIQL: CPU wake-ups and queues that wait without polling

NIQL is a small C11 library for threads and processes that wait on each other. A waiting thread sleeps in the
kernel until there is work. A thread that publishes work makes a wake syscall only when someone is asleep.
This copy is `niql_remote` (`include/niql_remote.h`), which extends the same rule across nodes, with the parts of the
C library (`include/niql.h`) that it calls.
`VERSION` holds the library version; `NIQL_VERSION` names the snapshot a copy came from and the sha256 of every file
in it.

## Vendoring

This directory is NIQL's `remote` profile. NIQL is not published separately: engines vendor pinned, immutable
snapshots of it, whole or as a profile (a subset). `NIQL_VERSION` pins this copy's release: the tag, the version and
ABI, the snapshot's sha256s, and the sha256 of every file here, so a check against it finds a changed, missing or
extra file. NIQL's vendoring tool runs that check; an engine's own hooks may skip this directory. Do not edit these
files: changes go into NIQL and arrive with a new tag.
An engine may vendor the C files reformatted to its own clang-format style:
`NIQL_VERSION` then names the formatter and keeps each such file's snapshot sha256.

This copy holds these files:

- `VERSION`, `README.md` and `NIQL_VERSION` (written when the copy is made)
- `include/`: `niql.h`, `niql_remote.h`
- `src/`: `niql_internal.h`, `niql_remote_internal.h`, `niql_lib.c`, `niql_os.c`, `niql_remote.c`, `niql_remote_sys.c`, `niql_remote_verbs.c`, `niql_wake_word.h`, `niql_wake_group.c`, `niql_pair.c`, `niql_slice.c`

Only these sources are compiled. `include/niql.h` declares the whole C library, so a declaration whose source is not
listed here is not compiled in this copy.

## The wait rule

Every construct follows one rule:

| Side | Steps |
| --- | --- |
| Sleeper | check every source; announce (seq_cst RMW or store); snapshot the futex word (seq_cst load); re-check every source; park with the kernel comparing the word, so work that lands in between returns at once |
| Waker | publish; bump the word (seq_cst RMW); load the announcement (seq_cst); make a wake syscall only if a sleeper is announced |

Handshake words are seq_cst on both sides. On Arm that means `LDAR`/`STLR`/`LDADDAL`/`CASAL`, never `LDAPR`.

## Building

An engine links these sources into its own native module. Without make, they compile with:

```bash
cc -O2 -std=c11 -fPIC -fvisibility=hidden -pthread -I include -c src/*.c
```

- `-DNIQL_REMOTE_HAVE_VERBS=1` builds `niql_remote`'s VERBS backend where `infiniband/verbs.h` exists. Without it,
  `niql_remote` is TCP-only. Nothing links rdma-core: `niql_remote_domain_open` loads it with `dlopen` (`-ldl` on
  glibc older than 2.34). There is no UCX backend: transport bit 2 is an
  unknown transport (`-EINVAL`).
- `-DNIQL_STATS=0` drops the per-handle counters.
- Every exported function takes integers and pointers only, so ctypes can call it.
  `niql_abi()` stands in for the header's ABI constants.
- Linux is the target. A Darwin backend exists for tests only.

## ABI

- Major version 2. `niql_abi()` returns `(major << 16) | minor`. Within a major the header is
  append-only. Every option and result struct starts with `size` and only grows at its end. An option struct shorter
  than its type is `-EINVAL`. A result struct's `size` says how much room the caller has: the getters (`*_info_get`,
  `*_stats_get`, `niql_remote_domain_info`, `niql_timer_stats_get`) fill up to it and set it to the bytes filled;
  the calls that describe or decide need the whole struct (`niql_endpoint_describe`, `niql_pair_select`,
  `niql_slice_policy_from`, `niql_remote_egress_route`, `niql_remote_egress_route_from`; `niql_remote_topology` and
  `niql_remote_path_check` exactly
  their size), else `-EINVAL`. Each call's header comment says which.
- Results are `int32_t` unless the header says `int64_t`. A wait returns `NIQL_WOKEN` (0) or `NIQL_CHANGED` (1);
  other calls return 0 or the count their header names (a timer arm: the timers armed; a batch: the sends that
  failed). A negative errno is a failure.
- Deadlines are absolute `CLOCK_MONOTONIC` nanoseconds. `NIQL_NO_WAIT` checks once and never sleeps; `NIQL_FOREVER`
  has no deadline.
- Nothing on a hot path allocates. Setup calls may allocate and make syscalls.
- The library never prints. `niql_set_log_fn(fn, user, max_level)` installs a hook for its reports.
  It reports an RDMA library that did not load once per library.

## Park slices

Opt-in per call site and off by default. They keep a waiting CPU out of deep idle while work is in flight (a step, a
transfer, a notice already rung), so the wake-up does not pay a deep state's exit latency.

Under the `menu` cpuidle governor, a CPU whose next timer is due sooner than the deep state's target residency takes
a shallow state. The platform's residencies are in `/sys/devices/system/cpu/cpuN/cpuidle/stateM/residency`. ACPI
defines a state's minimum residency as the time after which it saves energy over any shallower state, so a deep stay
shorter than that saves none. A timer within the residency therefore costs no power for waits that end within it.
The event still wakes the waiter at once, and the waiting thread does not poll.

| Form | For | How |
| --- | --- | --- |
| A, deadline slice | waits that take a deadline: every NIQL wait, Python waits with a timeout | Each park's deadline is min(caller's deadline, now + slice, start + slice_for). A slice that expires with no event parks again; after slice_for, one plain park runs to the caller's deadline. No syscall is added. |
| B, timer | blocking calls without a deadline, such as a CUDA event synchronize or a blocking receive | Per-thread one-shot `CLOCK_MONOTONIC` timerfds, armed right before the call and disarmed right after it on every path. A timer that fires interrupts the CPU and wakes no thread. At most `NIQL_TIMER_MAX` (8) per thread. |

- C: `niql_slice_begin`, `niql_slice_next`, `niql_slice_repark` (Form A; the loop is in `include/niql.h`);
  `niql_timer_arm`, `niql_timer_arm_every`, `niql_timer_arm_at`, `niql_timer_disarm`, `niql_timer_armed`,
  `niql_timer_stats_get`, `niql_timer_release` (Form B).
- Switches: one per site, `<ENGINE>_<SITE>_WAIT_SLICE_MS`, an integer from 0 to 1000 read once at start-up; 0 is off,
  and anything else is an error. Each engine documents its sites and defaults.
- The off path is unchanged: no extra clock read, timer or syscall.

Bounds: `niql_slice_policy_from(residency_us, exit_us, &policy)` gives one policy for every slicing site, after
`niql_slice_policy policy = {.size = sizeof policy};` (a smaller size is -EINVAL). Where the deepest idle state's exit
costs something and a slice can avoid it (exit at least 100 us, residency R at least 8 ms), the bounds are fractions
of R: a read linger's cap 7R/8 and a step slice R/2. Elsewhere, or with no idle-state table, the fixed bounds stay
(35 and 20 ms; 8 linger slices); no bound is below 1 ms.
`niql_idle_deepest` reads the deepest state that a set of CPUs shares.

A site fits when the wait is on a latency path with work in flight, usually ends within the deep state's residency,
and has no near deadline. Signs on the waiting thread's CPU: the deep state's `above` counter climbs, and wake-to-run
takes much longer than the shallow state's exit latency. It does not fit idle waits between requests (the deep state
is right there), waits that usually outlast the residency (slicing through them is polling), or very short waits that
rarely reach the deep state.

## niql_remote: across nodes

A point-to-point small-message channel between processes on different nodes. The receiving thread sleeps on a kernel
object, and senders make no wake syscall:

- VERBS: an RC queue pair with inline sends; the receive completion queue uses the completion vector whose interrupt
  is on the receiver's CPU.
- TCP: the receiving thread reads its own socket. This is the fallback.

Every receive is check, arm, re-check, sleep, drain. The API: `niql_remote_domain_open` (probes sysfs and procfs,
needs no root, loads the libraries), `niql_remote_open`, `niql_remote_local_info` and `niql_remote_connect` (the blob
travels over the caller's own trusted channel; both sides pick the transport by one symmetric rule),
`niql_remote_send`, `niql_remote_recv`, `niql_remote_flush` (every earlier send has reached the peer on VERBS, or the
kernel on TCP), `niql_remote_arm` with `niql_remote_wait_fd` (for the caller's own poll),
`niql_remote_set_watch_fd` and `niql_remote_set_liveness` (liveness), `niql_remote_close_ordered`,
`niql_remote_info_get`, `niql_remote_stats_get`, and out-of-band helpers over a stream socket.

`niql_remote_send_batch` sends one message to each of N endpoints in one call, for a leader that
wakes many followers at once. It tries every endpoint and gives each its own result. On VERBS, the send-CQ poll of a
signaled post moves after the last post, so the span from the first post to the last holds no routine completion
polling; a send queue at its posting limit still polls before its post, as `niql_remote_send` does.

`niql_remote_topology` reads every GPU and RDMA port from sysfs and procfs, without root, and
ranks the ports for a caller (a GPU and a NUMA node). A port is a fabric card on positive evidence: InfiniBand, a RoCE
network device in a VRF, a port the job lists (`NCCL_IB_HCA` where NCCL reads it: the environment, else
`$NCCL_CONF_FILE` or `~/.nccl.conf`, then `/etc/nccl.conf`; else `UCX_NET_DEVICES`, then `NIXL_UCX_NET_DEVICES`, when
it names RDMA devices), or the GPU's nearest port behind a shared PCIe switch. An inclusion list that names no RDMA
device on the host (an image carrying another site's names) is ignored, with a warning, as if none (rc8.34.5; NCCL
itself would stay on sockets with it). A port is never used when one of its network devices carries a default
route, reaches the server of a mounted network file system, or is LNet's. Every next hop of a multipath route counts:
NIQL reads the kernel's route dump, since `/proc/net/route` names a route's first next hop only, and where that dump
cannot be read whole, a network device the rules did not mark is unchecked. A job's list only narrows the choice; a
list NIQL cannot hold whole (more than 64 names, or a name of 64 bytes or more) still applies: an exclusion list (`^`)
then takes no port as allowed, so none is chosen, and an inclusion list admits only the names it holds. An
operator's device list replaces the evidence, but not these rules. Its entries name a device, or one port as
`mlx5_0:2`. The choice is the GPU's switch card (tier 1), else
the first fabric card on its NUMA node by name; with no card, the reason is the nearest miss. A port whose state, or a
device whose ports, cannot be read stays as a card that is never chosen ("scan"), and so does a RoCE port one of whose
GIDs' netdevs has a master link that cannot be read (its VRF unknown; before rc8.34.8, read as none); it fails a
caller's choice, with "scan", only where it could have been that choice: a better tier, or the same tier earlier in
the order above (as if it could be read), a pairing it would have taken from the choice when that pairing is the
choice's only evidence, and for
an endpoint's description, a card its affinity tie-break could have taken, or a readable card there whose only evidence
is a pairing such a card would take. Other callers keep their cards; under the storage rule, such a card, or a readable
one whose network devices could not all be listed, where storage use may be its, leaves the storage check incomplete,
and every card it didn't mark unchecked. On a fleet whose RoCE ports show none of this evidence (no VRF, no job list,
no switch-paired GPU), rc8.34.5's tier 3 takes them by elimination, where the host was read whole (every list the
rules read, every card with its netdevs, every GPU and PCI function; no card past the cut): each ACTIVE RoCE v2 port
whose GID is an IPv4 address its netdev holds in the caller's network namespace (a pod that sees a host's ports holds
none of their addresses), with no never rule and no storage use (the storage rule's checks, below), qualifies when every
such port has the same link rate, MTU and prefix length (rails are built alike; a port that differs, or whose facts
cannot be read, may be a stray network's, and then none qualifies). The caller's choice is a qualifying port on its
NUMA node, "tier 3 (by elimination ...)" in the line; a refusal reads "chose none (not-fabric: no fabric evidence
found; by elimination: refused, ...)". A card by elimination is a team's alone (`niql_remote_team`), which proves each
peer's route; a pair's descriptor and `NIQL_REMOTE_F_FABRIC` take none. The residual risk is a storage network NIQL
sees no use of whose peers are routed alike; to choose the ports yourself, list them in `NCCL_IB_HCA` or
`UCX_NET_DEVICES`, which NCCL and UCX jobs usually set already; the never rules still apply to them.
`niql_remote_topology_describe` prints a caller's line with each card's evidence and exclusions. A receiving domain
opened with `NIQL_REMOTE_F_FABRIC` and `gpu_pci`, and no device, takes this choice and reports its tier in
`niql_remote_info`. Without the flag the pick is unchanged.

`niql_remote_path_rules` and `niql_remote_egress_addr` apply the same never rules to a caller's
own sockets, such as a TCP fallback or a control channel. `niql_remote_path_rules` names the network device an IPv4
address's path takes (the device that holds it, else the main routing table's longest match, a multipath route's first
next hop) and the rules it meets. An address held in two VRFs (rc8.34.5), or in one beside a holder whose VRF cannot be
read, has its path unchecked, as the TCP bind refuses it: NIQL can't tell which holder's path a socket takes.
That branch reads the main table only, so a caller judges a connection by the source address the kernel picks for it:
`niql_remote_egress_addr` (a connected UDP socket's local address, which follows policy routing), or the address it
binds inside a VRF. For a TCP connection, `niql_remote_egress_tcp` asks the kernel for the route with the protocol,
the port and, for a pinned end, the output device, so a rule that selects by any of them answers as it would for the
connection; a kernel that cannot take those attributes (before Linux 4.17) gets the UDP query's answer, and the
call returns 1 to say so. `niql_remote_egress_route` makes the same lookup and also names the network device the
route leaves through, which need not hold the source address; on such a kernel it asks for the route without those
attributes, and returns 1. `niql_remote_egress_route_from` (ABI 2.7) asks for the route of a socket bound to a source
address: the lookup carries that source, so the kernel's source rules (`ip rule from`, a VRF's) answer as they do for
the connection, and the kernel refuses a source that is not this host's (Linux: `-ENETUNREACH`, as for a route it
lacks). A connection takes its source port only at connect, after either lookup, so where an IPv4 policy rule
selects by source port (`ip rule ... sport`), both return `-EOPNOTSUPP` (rc8.34.10): the connection's route can
leave through another device. They return the rule dump's `-errno` where the rules cannot be read; a kernel
without IPv4 policy routing has no rules, so there they answer.
`niql_remote_netdev_rules` judges a network device by name as `niql_remote_path_rules`
judges the device it finds for an address, so a caller screens the output device too, even one that holds no
address. IPv4 only. With a sys_root (tests), the host's addresses come from `<sys_root>/niql-ifaddrs`.

`NIQL_REMOTE_RULE_STORAGE` is a second card rule, chosen per call (`rule` in the topology,
domain and path options). The default stays the evidence rule above. The storage rule judges each card by the storage use found on it, the same way for InfiniBand and
RoCE, instead of by positive evidence. Storage use excludes a card whatever a list says:

- the never rules above;
- an NFS mount over RDMA through it;
- an NVMe over Fabrics controller on RDMA (its source address, else the route to its target);
- an iSER connection or an SRP host on it;
- GPUDirect Storage's `rdma_dev_addr_list` (`cufile.json`) naming an address of it;
- GPFS's `verbsPorts` naming it;
- a storage client among the owners of the kernel's RDMA resource table, read over RDMA netlink without root;
- an address of it on the IPv4 network of a card with storage use.

Every other owner in the table is named infrastructure, the Slurm job's own process, or unclassified. An unclassified
owner is shown on its card and excludes it only while an RDMA-capable file system (GPFS, BeeGFS, WekaFS, DAOS, Ceph) is
mounted whose client shows on no card. A check that cannot run keeps the cards it concerns on TCP: an unreadable
`cufile.json`, or such a file system mounted while the resource table cannot be read whole. So does a device whose type
or target cannot be read for a reason other than its absence (an NVMe-oF controller's `transport` or `address`, an
iSCSI connection's link, SCSI host `proc_name` or address, a SCSI host's `local_ib_device`): the scan is incomplete, and
every card it didn't mark is unchecked. A card with no storage use
qualifies with InfiniBand or a RoCE v2 IPv4 address; tiers, lists and the choice are the evidence rule's. Each card
carries its reason and its unclassified owners, and `niql_remote_path_check` applies the same checks to a socket's
path. The options struct is this build's: a smaller one is refused (-EINVAL).

`niql_remote_measure_time` and `niql_remote_measure_answer_n` choose between a pair's endpoint and the
caller's own socket to the same peer by measurement at setup. Probes go out interleaved on each; the answering side
waits as it does in real use and replies on the socket, so the two medians differ by the two wakes. It waits on the
endpoint either in `niql_remote_recv` (`NIQL_REMOTE_MEASURE_WAIT_RECV`, one pair per call, pinned to the IRQ CPU when
the endpoint parks there) or as a caller's own poll loop (`NIQL_REMOTE_MEASURE_WAIT_POLL`: `niql_remote_arm`, poll on
`niql_remote_wait_fd`, then a receive that does not wait; never pinned; any number of pairs from one thread).
`niql_remote_measure_answer` is the first for one pair. The lower median wins, and the endpoint wins ties within
max(10 us, 10 % of the socket's round trip). The verdict reaches both sides on the socket, and
`niql_remote_measure_describe` prints both times, the tie band and its basis. One call times every pair of a leader at
once, and a dead peer ends only its own pair, at the deadline.

`niql_remote_measure_time2` and `niql_remote_measure_answer2` run the same measure with a NIQL TCP
endpoint as the second leg, for a pair that holds an RDMA endpoint and a TCP endpoint to the same peer and no socket of
its own, so the measure times the transport that will carry the frames. The start, the TCP endpoint's probes and the
verdict are ordinary messages on it, and the replies go back on its own connection, in the direction its role never
uses. The answering side waits on each endpoint in `niql_remote_recv`. After both calls return 0, nothing of the
measure is left on either endpoint, and the winner carries the engine's frames at once.

The pause between probes (`gap_ns`) decides which wake the measure ranks: it sets how deeply the answering side's CPUs
idle before each probe. Between real wakes they reach their deepest enabled idle state, so a probe must find them
there too. A cpuidle governor takes that state when it predicts the idle to outlast the state's target residency R,
and steady probes G apart lead it to predict about G. `niql_pair_select` gives each measured
pair the gap to use, `measure_gap_ns`: 2R, from the destination's descriptor. Twice R keeps the prediction above R
even when it falls short by half, as it can while the governor's history of shorter idles settles. The gap is at
least 1 ms (`NIQL_REMOTE_MEASURE_GAP_NS`, the default, which also serves a destination whose idle states NIQL cannot
read) and at most 100 ms (`NIQL_REMOTE_MEASURE_MAX_GAP_NS`), which keeps a call of 8 rounds under 2 s. A call that
times several pairs takes the largest of their gaps. At the 1 ms default the measure ranks the wakes from a shallow
idle state, which need not rank them as real gaps do.

`niql_remote_send_nowait` is the send a wake group call makes to each endpoint, for one endpoint at a time:
an inline VERBS post, or one `MSG_DONTWAIT` send of a whole TCP frame. A frame the kernel takes in part stays in the
endpoint for `niql_remote_send_complete`, and a frame not sent at all (`-EAGAIN`) goes by `niql_remote_send`, so a
caller that must not wait (holding the GIL, say) sends without waiting and finishes the rare rest where it may wait.
`niql_remote_send_by` is `niql_remote_send` with a deadline, for a caller that must have control back by a time:
a TCP frame with no room by then is `-ETIMEDOUT` with nothing of it written, or torn (a positive result, finished by
`niql_remote_send_complete`), and the endpoint stays usable.

`niql_remote_set_liveness` covers a VERBS receive with no control socket: while it sleeps for the idle gap,
NIQL sends the peer one flush marker, which the peer's NIQL discards. A dead peer fails it after the HCA's retries, even
one that acknowledged everything before it died, and the receive returns `-ECONNRESET`. A live peer's acknowledgement
doubles the gap, up to 30 s, and a stalled one (RNR) is never flagged. It needs an endpoint that sends and receives,
and a peer that posts a receive ring: a marker for a peer without one would meet RNR without end.
`niql_remote_close_ordered` closes such pairs in order, several at once: every goodbye is posted first, then
it waits for each peer's goodbye and each acknowledgement by one deadline, then destroys. Neither end's last send then
meets a queue pair the other already destroyed, and ranks that close shared pairs in different orders never wait on one
another. A goodbye ends the other end's receive with `-ECONNRESET`, as a TCP close does. A
one-directional pair (wake-only included) closes in order too, one way: the sender's goodbye follows its last send, and
the receiver waits for it before it destroys anything.

The wake group wakes every follower of a leader in one call, across tiers: the node tier's futex
words, in each engine's own layout (store or add, then a wake only while a waiter is announced, by the memory-order
contract in `niql_remote.h`), the remote tier's endpoints, and an engine's own
sockets. Nothing in a call waits (on Linux): a frame the kernel takes only in part is reported torn, and the caller
finishes it outside the call (`niql_remote_send_complete` for a NIQL TCP endpoint). Send and close serialize on the
group's lock. `NIQL_REMOTE_ROLE_WAKE` marks a one-directional pair whose
frames are hints: no liveness markers (the caller's own channel covers liveness), and a plain close is enough by
contract.

- Placement (default `NIQL_REMOTE_F_AFFINE_ONLY | NIQL_REMOTE_F_NUMA_ONLY`): the device on the receiver's NUMA node
  (on RoCE, the GID of `local_ip`), and the vector whose interrupt is on the receiver's CPU; otherwise TCP, with the
  reason. `NIQL_REMOTE_F_PARK_ON_IRQ_CPU` serves receivers not pinned to one CPU: it picks an affine vector in their
  affinity and pins the waiting thread there only while it sleeps. A thread whose mask no longer holds that CPU
  (narrowed after the domain opened) sleeps in place instead, and the interrupt wakes it by IPI (`parks_skipped`).
- Fallbacks are reported by reason (`niql_remote_reason_name`), and a dead peer returns `-ECONNRESET`.
- Traffic class (rc8.34.5): a queue pair's RoCE traffic class is `NCCL_IB_TC` (the environment, else NCCL's
  configuration files), else the port's configured default (the RDMA CM's `default_roce_tos`, else the device's `tc`
  setting; both read without privilege), else 0, so NIQL's RDMA lands in the class NCCL's does (Spectrum-X production
  sets a lossless, congestion-controlled one). Its service level is `NCCL_IB_SL` (0 to 15), else 0. The domain logs both
  and where the class came from.
- `niql_remote` moves bytes; it does not authenticate messages. Callers keep their own message MAC.
- One thread owns a domain and its endpoints at a time.

## The per-pair selector

One place decides how a source thread wakes or messages a destination thread:

1. Each endpoint describes itself once with `niql_endpoint_describe`. The descriptor holds its node, its process, its
   allowed CPUs and the packages, cores and NUMA nodes they span, and its idle-state table. It also holds its ISA and
   kernel capabilities, and its GPU's card under the card rule in force: that card's address, VRF, address screen and
   the CPUs its completion vectors interrupt.
2. The engine carries the descriptors over its own bootstrap, as bytes.
3. `niql_pair_select` is a pure function of two descriptors. It returns:
   - the pair's guaranteed tier;
   - the transports that pass every safety filter;
   - the static choice and the fallback order, and whether a measure should decide;
   - the destination's park CPU, memory-node advice and slice bounds;
   - the reasons.
4. Where it asks for a measure, `niql_remote_measure_time` and `_answer_n` (against the engine's socket) or
   `_time2` and `_answer2` (against a TCP endpoint) time the two transports, with the choice's
   `measure_gap_ns` between probes, and `niql_pair_settle` folds the verdict in.
5. `niql_pair_describe` gives one log line per pair.

The selector recommends; it never changes a thread's affinity or opens a connection. Tiers are guaranteed by
placement:

- T1: the same process: the same PID, start time and PID namespace, each known.
- T2: both allowed masks inside one physical core.
- T3: inside one package.
- T4: the same node otherwise.
- T6: another node with the same rack id.
- T7: another or an unknown rack.

The caller declares T0 (the same thread) and T5 (a GPU's completion). A remote pair uses RDMA only on two cards that
passed the card rule, and TCP only on the same cards, when both addresses pass the path screen: one verdict for both
transports. Without such cards the pair stays on the engine's stock path. TCP on the front end needs the operator's
opt-in. The destination's slice bounds are the slice policy's (`niql_slice_policy_from`, above), from the deepest
idle state that all its allowed CPUs share (`niql_idle_deepest`).

### The TCP pin

A TCP socket bound only to its card's address leaves by the port that the main table's first route for the
destination names. On a host with two ports in one subnet, the card's traffic can then leave by the other port. The
TCP pin also binds the socket to the card's netdev (`SO_BINDTODEVICE`).

That bind filters what the socket receives too, so both ends of a pair pin or neither does:

- **The decision:** `niql_pair_select` decides from both descriptors, the same way at both ends.
- **The facts:** each descriptor carries its card's socket facts (`niql_endpoint_desc.pin`).
- **The choice:** `niql_remote_topo_opts.pin`, read when an end describes itself. The pin is on by default
  (`NIQL_REMOTE_PIN_AUTO`); `NIQL_REMOTE_PIN_OFF` opts that end out, and the pair keeps plain sockets.
- **The gates:** a pair pins only when both ends ask and, at both ends:
    - the bind is allowed;
    - the address is on its netdev alone;
    - the two addresses share a subnet;
    - the reverse-path filter keeps what arrives on the card's port;
    - no other local port that hears the card's ARP can answer for the card's address. For InfiniBand NIQL reads
    the L2, the subnet prefix and partition key: a port on the card's L2 counts whatever its IP subnet, with or
    without an IPv4 address. Separate fabrics that share a subnet prefix (`fe80::` by default) count as one L2. A
    port whose L2 cannot be read (Ethernet, RoCE) counts when it holds an address in the card's subnet. A port does
    not answer under `arp_ignore` 1, 2 or 8, or, when the subnet's first route leaves by another port, under
    `arp_filter` or a strict reverse-path filter; a port with no IPv4 address then refuses under any nonzero
    reverse-path filter. That route is the one the policy rules (`ip rule`) give the card's address: a per-rail
    rule (`from <card> table N`) is judged by its table (rc8.34.7; before, the main table alone). A route with a TOS
    is none of those lookups' (they carry TOS 0), and a throw route passes the addresses it wins on to the next
    rule, as in the kernel, the main table's too: NIQL reads its TOS and route types from the kernel's route dump,
    as `/proc/net/route` shows neither (rc8.34.8; before, both decided their table's addresses). A bond's or a
    bridge's port is judged by its master, which takes its frames and answers in its place. Where a port whose L2
    cannot be read may answer, a port's answer hangs on addresses past the 256 that NIQL lists (on a host with
    more), a rule NIQL does not model can match, or the port that would refuse is in a VRF (its lookup is its
    VRF's table), the gate is unknown, and the pair does not pin.
- **Opening:** the engine opens both ends with `niql_remote_open_ep`, the choice's `bind_device` and
  `NIQL_REMOTE_EP_PIN`. A VRF card's bind is `""`, and the flag is what makes that end take part: as receiver, its
  listener in the VRF is its pinned one; as dialer, it tries the peer's pinned listener first.
- **The safety net:** a receiving end keeps its plain listener beside the pinned one, and a dialer tries the pinned
  one first. A pin that fails at setup leaves the pair connected unpinned, with the reason in
  `niql_remote_info.tcp_pin_why`. Where a screen refused the plain route, open the dialing end with
  `NIQL_REMOTE_EP_PIN_STRICT` as well: its connect then fails instead (the pinned dial's error, or `-ECONNREFUSED`
  when the peer offers no pinned listener), so nothing goes out by the refused route.
- **Engines' own sockets:** they pin through `niql_remote_pin_socket`, before the socket binds, connects or listens.
  A pinned pair pins the stream socket of its measure too (`src_bind`, `dst_bind`), so the measure times the
  pinned path. A VRF card's bind is `""`: its VRF pins it, but only if the socket really bound in that VRF. An
  engine counts that end as pinned only when its own socket's bind went into the VRF, never from the choice alone.
  From rc8.34 NIQL binds an address that only VRF ports hold inside its VRF first, whatever a plain bind would do
  (`ip_nonlocal_bind=1` lets that succeed), and a failed VRF bind fails the socket rather than leaving it on the main
  table. A VRF is a network device whose `IFLA_INFO_KIND` is `vrf` (a bond, bridge, team or Open vSwitch master is
  none): a port is in one when its master is one, and the VRF device itself, holding the address, is its own VRF. A
  labelled address (`eth0:1`) is its device's (`eth0`). A domain that names its card (`device` and `port`: the card
  its caller screened) binds in the VRF where that card holds the address, a VLAN's RoCE address included (the port's
  GID table names its netdev; rc8.34.7); where that card's lookup fails (its netdevs, a GID,
  a master or the address list cannot be read), the bind fails with a warning (rc8.34.7; before, the holders decided,
  and one in no VRF took the main table). So does an address that more than 64 netdevs hold, where one of the card's
  netdevs is not among those NIQL lists (rc8.34.8; before, the VRF of one listed). Without such a card, holders in
  two VRFs
  fail the bind (`-ENOTUNIQ`, with a warning) rather than take either; rc8.34 to rc8.34.4 took the first holder by
  name's. Where a holder's VRF cannot be read (its master link or sysfs directory, the kernel's answer for a kind, or the
  address list), the socket binds plainly only where `ip_nonlocal_bind` reads 0 and that bind succeeds, and inside
  the first holder's VRF or master NIQL could read where it fails with `EADDRNOTAVAIL`; otherwise it fails closed,
  with a warning. So with `ip_nonlocal_bind` 1 or unreadable, a holder lookup that fails fails every bind of the
  address that no `bind_device` pins, a way to lose the TCP tier: a receiver's plain listener, without which it does
  not receive over TCP (nor opens a pinned listener), and the dials of an end without a `bind_device`. The topology
  and `niql_endpoint_describe` read a card's VRF by the same kind; there a kind the kernel cannot give still counts as
  a VRF, as it did before.

## Known limits

- Park slices were checked against the `menu` governor's source; other governors are unverified. The timer covers
  the waiting thread's CPU only. The no-extra-power argument rests on the firmware's minimum residency being the true
  break-even.
- The storage rule's IPv4 route lookups read the main routing table only, so a storage target reached through a VRF
  table is missed (IPv6 lookups ask the kernel, whose rules pick the table; a multipath route marks each next hop's
  netdev from Linux 4.13 on, and before it the one the kernel names, and a nexthop group each member's from 5.3 on; a
  route on a nexthop object that cannot be read marks the one next hop the plain route query names, and the reasons of
  the cards and paths it marks say so, under either rule, as `niql_remote_topology_describe` prints them). An idle
  storage port with an address, on a network where no port shows storage use, looks clean. Kernel-owned resource-table
  entries show only from the host's PID namespace.
- LNet matched its `ip2nets` entries against the IPv4 addresses of its own network namespace when it started; NIQL
  matches them against those of its caller's namespace as they are now. An entry counts whatever its patterns on a
  host with more than 256 IPv4 addresses, and so does one with a pattern NIQL does not read (a number with a leading
  zero or in hex, which LNet's versions read differently).
