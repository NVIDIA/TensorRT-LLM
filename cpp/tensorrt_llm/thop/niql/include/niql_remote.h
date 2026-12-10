/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*
 * niql_remote.h -- cross-node CPU-to-CPU messages whose receiver sleeps on
 * the NIC's interrupt. Part of libniql, with its own ABI word
 * (NIQL_REMOTE_ABI); its additions also raise niql_abi() (niql.h).
 *
 * What it is. A point-to-point small-message channel between two processes on
 * different nodes. The receiving thread sleeps directly on a kernel object:
 *   - VERBS: an RC queue pair (SEND/RECV, inline sends). The receive CQ is on
 *     a completion channel whose completion vector is the one whose interrupt
 *     is affine to the receiver's CPU (read from sysfs, no root). The NIC's
 *     interrupt then lands on the CPU the receiver sleeps on: one CPU leaves
 *     idle per message instead of two, which shortens the one-way latency
 *     after idle gaps.
 *   - TCP: one TCP_NODELAY socket that the receiving thread reads itself (no
 *     I/O thread). The fallback whenever RDMA is unavailable.
 * Every receive follows the wait rule (niql.h): check; arm; re-check; sleep;
 * after a wake, drain. A completion that lands before the arm is found by the
 * re-check; one that lands after it fires the armed event, so the sleep
 * returns at once. Senders make no wake syscall: the NIC (or the peer's
 * kernel) wakes the receiver.
 *
 * Setup is out of band and caller-driven: each side opens its endpoint,
 * exports a small blob (niql_remote_local_info), sends it to the peer over a
 * channel the caller already trusts (an MPI bootstrap, an authenticated TCP
 * control socket), and passes the peer's blob to niql_remote_connect. Both
 * sides choose the transport with the same rule from the two blobs, so they
 * always agree. The blob holds the TCP fallback's admission token: treat it
 * as a secret, like an HMAC key (never log it).
 *
 * Fallback. VERBS is offered only if every probe passes: the library and a
 * device load, a port is ACTIVE, a RoCE v2 GID matches the given local IP (or
 * the port is InfiniBand), RLIMIT_MEMLOCK covers the registrations, and the
 * resources are created. NIQL_REMOTE_F_FABRIC picks a receiver's
 * device by niql_remote_topology()'s rule instead (fabric cards only). With
 * NIQL_REMOTE_F_AFFINE_ONLY (part of the default policy) the receiving side also needs a completion
 * vector whose IRQ is on its CPU. Any miss leaves TCP (when allowed); niql_remote_info says why.
 *
 * Authentication. niql_remote moves bytes; it does not authenticate messages.
 * RC delivery is reliable and ordered, but an RC queue pair is not an
 * authenticated peer, so callers keep their own message MAC (the TCP
 * fallback admits only the connector that presents the blob's token).
 *
 * Threads. A domain and its endpoints are owned by one thread at a time; the
 * caller serializes. One thread waits per domain.
 *
 * Status codes: 0 or a positive outcome on success, a negative errno on
 * failure. -ECONNRESET: the peer is gone or the connection failed (the
 * endpoint stays failed). -ETIMEDOUT: deadline. -EINTR: a signal; call again.
 */
#ifndef NIQL_REMOTE_H_
#define NIQL_REMOTE_H_

#include <stddef.h>
#include <stdint.h>

#include "niql.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NIQL_REMOTE_ABI 1

/* Transports (also bit masks in niql_remote_domain_opts.transports). */
#define NIQL_REMOTE_VERBS 1u
#define NIQL_REMOTE_TCP 4u
#define NIQL_REMOTE_ALL (NIQL_REMOTE_VERBS | NIQL_REMOTE_TCP)

/* Endpoint roles (bit mask). A SEND-only endpoint posts no receives. */
#define NIQL_REMOTE_ROLE_SEND 1u
#define NIQL_REMOTE_ROLE_RECV 2u
/* With exactly one of SEND (the writer) or RECV (the reader): a wake-only
 * endpoint, one end of a one-directional pair whose frames are wake hints (doorbells of at most
 * max_msg bytes), never data. Both ends of a pair must be wake-only, one writer and one reader
 * (niql_remote_connect refuses two of a kind with -EPROTO). It sends
 * no liveness markers and accepts none (niql_remote_set_liveness refuses it), so a writer needs no
 * receive ring: the caller's own channel covers liveness. A plain close (niql_remote_close) is
 * enough, at either end, in either order: a frame still in flight when an end closes may be lost,
 * and the contract makes that harmless (a hint; the data travels on the caller's channel). A writer
 * whose reader closed first sees its later sends fail (-ECONNRESET) once the HCA gives up; nothing
 * waits for that. niql_remote_close_ordered closes it in order, as any one-directional pair. */
#define NIQL_REMOTE_ROLE_WAKE 4u

/* Domain flags. */
#define NIQL_REMOTE_F_AFFINE_ONLY 1u /* receivers want VERBS only with an affine vector */
#define NIQL_REMOTE_F_NUMA_ONLY 2u /* ... and only with a device on the receiver's NUMA node */
/* For a receiver not pinned to one CPU (cpu -1 and a wider affinity): pick a
 * vector whose IRQ CPU is in the thread's allowed set (on the device's NUMA
 * node, spread by pid), and pin the waiting thread to that CPU only while it
 * sleeps, restoring its mask on wake: three sched_*affinity calls per sleep,
 * none on the fast path. Without it, the woken thread goes back to its
 * previous idle CPU by IPI, and two CPUs leave idle per message. A thread
 * whose mask no longer holds that CPU when it sleeps (narrowed after the
 * domain opened) is not moved there: it sleeps in place, the interrupt
 * wakes it by IPI, and parks_skipped counts it. */
#define NIQL_REMOTE_F_PARK_ON_IRQ_CPU 4u
/* With no opts.device, the device, port and GID are niql_remote_topology()'s choice for
 * opts.gpu_pci and the receiver's NUMA node: a fabric card (one that some GPU on the host has as
 * its nearest RDMA function behind a shared PCIe switch), the caller's GPU's card first, then
 * another fabric card on the caller's NUMA node. No fabric card leaves VERBS unoffered
 * (NIQL_REMOTE_R_NOT_FABRIC). opts.devices replaces the rule with an ordered list of names. */
#define NIQL_REMOTE_F_FABRIC 8u
#define NIQL_REMOTE_DEFAULT_FLAGS (NIQL_REMOTE_F_AFFINE_ONLY | NIQL_REMOTE_F_NUMA_ONLY)

/* Why a transport was not offered or not chosen (niql_remote_info.reason). */
enum {
    NIQL_REMOTE_R_OK = 0,
    NIQL_REMOTE_R_NOT_BUILT = 1, /* compiled without its headers */
    NIQL_REMOTE_R_DISABLED = 2, /* not in opts.transports */
    NIQL_REMOTE_R_LIBRARY = 3, /* dlopen/dlsym of libibverbs failed */
    NIQL_REMOTE_R_NO_DEVICE = 4, /* no RDMA device (or the named one is absent) */
    NIQL_REMOTE_R_NO_PORT = 5, /* no ACTIVE port */
    NIQL_REMOTE_R_NO_GID = 6, /* Ethernet port without a RoCE v2 GID for local_ip */
    NIQL_REMOTE_R_MEMLOCK = 7, /* RLIMIT_MEMLOCK below what the registrations need */
    NIQL_REMOTE_R_OPEN = 8, /* device open failed */
    NIQL_REMOTE_R_RESOURCES = 9, /* PD/CQ/QP/MR/channel creation failed (often memlock) */
    NIQL_REMOTE_R_NOT_AFFINE = 10, /* no completion vector's IRQ is on the receiver's CPU */
    NIQL_REMOTE_R_NOT_NUMA = 11, /* the device is not on the receiver's NUMA node */
    NIQL_REMOTE_R_PEER = 12, /* the peer does not offer or want it */
    NIQL_REMOTE_R_LINK = 13, /* link layers differ (InfiniBand vs Ethernet) */
    NIQL_REMOTE_R_NO_CPU = 15, /* receiver CPU unknown (not pinned to one CPU) */
    NIQL_REMOTE_R_SIZE = 16, /* max_msg above the device's inline limit */
    NIQL_REMOTE_R_NO_ADDRESS = 17, /* TCP receiver without a bind address */
    NIQL_REMOTE_R_NOT_FABRIC = 18, /* NIQL_REMOTE_F_FABRIC: no fabric card for this caller */
};

typedef struct niql_remote_domain niql_remote_domain;
typedef struct niql_remote niql_remote;

typedef struct niql_remote_domain_opts {
    uint32_t size; /* sizeof(niql_remote_domain_opts) */
    uint32_t transports; /* allowed mask; 0 = VERBS | TCP */
    uint32_t flags; /* NIQL_REMOTE_F_*; NIQL_REMOTE_DEFAULT_FLAGS when 0 and
                       flags_set == 0 */
    uint32_t flags_set; /* 1: use flags as given, even 0 */
    int32_t cpu; /* receiver CPU; -1: the calling thread's affinity if it
                    is one CPU (else, with PARK_ON_IRQ_CPU, a vector CPU
                    in its affinity; else NIQL_REMOTE_R_NO_CPU for
                    VERBS under AFFINE_ONLY) */
    int32_t comp_vector; /* -1: auto (affine to cpu, else 0); >= 0: forced */
    const char *device; /* RDMA device name; NULL: auto (NUMA-local first) */
    int32_t port; /* 0: first ACTIVE port */
    int32_t gid_index; /* -1: auto (RoCE v2 GID of local_ip; IB: 0) */
    const char *local_ip; /* this host's peer-reachable IPv4/IPv6: TCP bind
                             address and RoCE GID selector; NULL: TCP cannot
                             receive, and RoCE takes the first RoCE v2 IPv4 GID.
                             An address local only in a VRF (a plain bind fails
                             with EADDRNOTAVAIL and its interface has a master)
                             is bound inside that VRF (Linux) */
    uint32_t max_msg; /* largest message, bytes; 0 = 256 */
    uint32_t recv_depth; /* receives kept posted per RECV endpoint; 0 = 16 */
    uint32_t send_depth; /* send queue depth; 0 = 64 */
    int32_t rnr_retry; /* -1: 7 (retry forever); 0..6 for fault tests */
    int32_t ack_timeout; /* -1: 14 (about 67 ms per try); IB local ACK timeout */
    int32_t retry_cnt; /* -1: 7 */
    const char *verbs_lib; /* NULL: "libibverbs.so.1" (tests: a fake provider) */
    const char *sys_root; /* NULL: "" (tests: a fake /sys and /proc tree) */
    const char *gpu_pci; /* the caller's GPU as a PCI address ("0000:1b:00.0"; NVML's 8-digit
                            domain is accepted), for NIQL_REMOTE_F_FABRIC; NULL: unknown */
    /* NULL, or comma-separated RDMA device names: with NIQL_REMOTE_F_FABRIC the only candidates, in
     * this order (an operator's override of the rule). */
    const char *devices;
    /* The card rule NIQL_REMOTE_F_FABRIC applies, NIQL_REMOTE_RULE_*
     * (0: the library's default). */
    uint32_t rule;
    uint32_t reserved;
} niql_remote_domain_opts;

/* What was chosen and why (niql_remote_info) and how it ran (niql_remote_stats). */
typedef struct niql_remote_info {
    uint32_t size;
    int32_t transport; /* NIQL_REMOTE_VERBS or _TCP once connected, else 0 */
    int32_t connected; /* 1 connected, 0 not yet, -1 failed */
    int32_t failure; /* -errno that failed the endpoint, or 0 */
    int32_t verbs_reason; /* NIQL_REMOTE_R_* for VERBS on this side (0 = offered) */
    int32_t verbs_errno;
    int32_t tcp_reason;
    int32_t chosen_reason; /* why the chosen transport won (NIQL_REMOTE_R_PEER etc.) */
    char device[64];
    int32_t port;
    int32_t gid_index;
    int32_t link_layer; /* 1 InfiniBand, 2 Ethernet, 0 unknown */
    int32_t comp_vector;
    int32_t irq; /* the vector's IRQ number, -1 unknown */
    int32_t irq_cpu; /* the CPU that IRQ is affine to (single CPU), -1 */
    int32_t cpu; /* the receiver CPU used for the choice, -1 */
    int32_t affine; /* 1: irq_cpu == cpu */
    int32_t device_numa; /* -1 unknown */
    int32_t cpu_numa; /* -1 unknown */
    uint32_t max_inline;
    uint32_t max_msg;
    uint32_t mtu; /* IB MTU enum (1..5) */
    uint32_t memlock_kib; /* soft RLIMIT_MEMLOCK in KiB; UINT32_MAX = unlimited */
    int32_t park_cpu; /* PARK_ON_IRQ_CPU: the CPU sleeps are pinned to, else -1 */
    /* NIQL_REMOTE_F_FABRIC: the chosen card's tier (1 or 2), 0 none or without the flag. */
    int32_t fabric_tier;
    int32_t fabric_why; /* ... NIQL_REMOTE_X_* when no card was chosen */
    /* The TCP pin (niql_remote_open_ep's bind_device). */
    int32_t tcp_pin; /* 1: the TCP socket is bound to tcp_dev (its pin, or a VRF address's L3
                        master); 0: no pin was asked; -1: a pin was asked, and the pair took the
                        unpinned path (tcp_pin_why) */
    int32_t tcp_pin_why; /* NIQL_PAIR_PIN_* */
    char tcp_dev[32];
    /* rc8.26.3: a receiving TCP end's own listener ports (host order), as its blob offers them
     * (niql_remote_local_info): the plain listener, and the pinned one (a bind_device's own
     * listener, or a VRF end's plain one). 0 none: a sending end, no TCP, and once connected (the
     * listeners are closed then). For an engine that screens each route by its real port before
     * its peer dials. */
    uint32_t tcp_port;
    uint32_t tcp_pin_port;
} niql_remote_info;

typedef struct niql_remote_stats {
    uint32_t size;
    uint32_t reserved;
    uint64_t sends;
    uint64_t send_signaled; /* VERBS: signaled sends (selective signaling) */
    uint64_t send_reaped; /* VERBS: send completions reaped */
    uint64_t send_full; /* -EAGAIN: send queue full (or, by a deadline, -ETIMEDOUT) */
    uint64_t recvs;
    uint64_t waits; /* recv calls */
    uint64_t fast; /* a message was ready at the first check */
    uint64_t recheck_ready; /* armed, then the re-check found one: no sleep */
    uint64_t arms; /* ibv_req_notify_cq calls */
    uint64_t sleeps; /* blocking calls that could sleep (read/poll) */
    uint64_t events; /* completion events consumed */
    uint64_t spurious; /* woken, but no message (stale event) */
    uint64_t acks; /* ibv_ack_cq_events calls */
    uint64_t timeouts; /* -ETIMEDOUT returns */
    uint64_t timeouts_with_work; /* the deadline's final check found a message:
                                    a lost notification, recovered (must stay 0) */
    uint64_t interrupted; /* -EINTR returns */
    uint64_t hangups; /* watch fd or TCP peer hung up */
    uint64_t errors; /* completion errors and failed syscalls */
    uint64_t parks_pinned; /* PARK_ON_IRQ_CPU: sleeps moved to the IRQ CPU */
    uint64_t pin_errors; /* ... whose affinity change failed (slept unpinned) */
    uint64_t flushes; /* niql_remote_flush calls */
    uint64_t flush_markers; /* VERBS: markers posted by flushes (sender) */
    uint64_t markers; /* VERBS: flush markers received and discarded */
    uint64_t parks_skipped; /* PARK_ON_IRQ_CPU: sleeps left in place because the thread's mask no
                               longer holds the IRQ CPU (narrowed after the domain opened) */
    uint64_t live_probes; /* VERBS liveness: markers posted while a receive slept idle */
    uint64_t live_failures; /* ... the peer was gone: the receive failed with -ECONNRESET */
    uint64_t
        sends_torn; /* TCP: a send that wrote part of a frame and left NIQL the rest (a group
                       send's, or one cut by a deadline; niql_remote_send_complete finishes it) */
    uint64_t tails_completed; /* TCP: torn frames finished by niql_remote_send_complete */
} niql_remote_stats;

/* ------------------------------------------------------------------ setup */
/* Opts may be NULL (all defaults). Opening never fails for a missing RDMA
 * device or library: those leave VERBS unoffered, with the reason in
 * niql_remote_domain_info. It fails (-errno) only for invalid options or when
 * no allowed transport remains for any role. A device, local_ip, library path
 * or sys_root longer than its field fails with -ENAMETOOLONG. */
NIQL_API int32_t
niql_remote_domain_open(const niql_remote_domain_opts *opts, niql_remote_domain **out);
NIQL_API int32_t
niql_remote_domain_close(niql_remote_domain *d); /* endpoints first */
/* The domain's view before any endpoint: offered transports and reasons. */
NIQL_API int32_t
niql_remote_domain_info(const niql_remote_domain *d, niql_remote_info *out);
/* The transports this domain offers (mask). */
NIQL_API uint32_t
niql_remote_domain_offers(const niql_remote_domain *d);

/* Create an endpoint's local half: a VERBS QP in INIT with receives posted
 * (RECV role), a TCP listener (RECV role, local_ip set). */
NIQL_API int32_t
niql_remote_open(niql_remote_domain *d, uint32_t role, niql_remote **out);

/* niql_remote_ep_opts.flags */
#define NIQL_REMOTE_EP_PIN 0x1u /* the pair's tcp_pin is 1 */
/* rc8.26.3: this end, when it dials, never takes the plain listener: a pinned dial that fails, or
 * a peer that offers no pinned listener, fails the connect (the pinned dial's error, or
 * -ECONNREFUSED), so nothing goes out by a route the caller refused. For a pair whose plain route
 * a screen refused. Needs a pin to hold to: a bind_device, or NIQL_REMOTE_EP_PIN (-EINVAL else).
 * The ABI minor stays: a library without the flag refuses it (-EINVAL), as any flag. */
#define NIQL_REMOTE_EP_PIN_STRICT 0x2u

/* One endpoint's own options (niql_remote_open_ep). Versioned by size. */
typedef struct niql_remote_ep_opts {
    uint32_t size; /* sizeof(niql_remote_ep_opts) */
    uint32_t flags; /* NIQL_REMOTE_EP_*; 0 as before. Other bits: -EINVAL */
    /* The TCP pin: the netdev this endpoint's TCP sockets bind to (SO_BINDTODEVICE, through
     * niql_remote_pin_socket), as well as to the domain's local_ip: niql_pair_choice.src_bind on
     * the source's endpoint, .dst_bind on the destination's, when the pair's tcp_pin is 1. NULL or
     * "": none, as niql_remote_open. A receiving end opens its plain listener as before plus a
     * pinned one (its port goes in the blob); a dialing end tries the peer's pinned listener first,
     * within a short sub-deadline, then the plain one, binding no source address for it (it takes
     * the main table's route).
     *   A VRF card's bind is "" (its VRF master pins its sockets). With NIQL_REMOTE_EP_PIN and no
     * bind_device, a VRF end still takes part in the pin: as receiver, its listener, bound in the
     * VRF, is its pinned one too (its port goes in the blob as the pinned port); as dialer, it
     * tries the peer's pinned listener first, and its address bind pins the socket through the
     * VRF. An end with the flag whose address is not in a VRF has no pin to give: tcp_pin -1
     * (NIQL_PAIR_PIN_NO_BIND). So open both ends of a pair whose tcp_pin is 1 with the flag, and
     * each with its bind.
     *   A pin that fails at setup (EPERM, a peer without a pinned listener, a pinned connect that
     * does not complete) leaves the pair connected on the unpinned path: niql_remote_info.tcp_pin
     * -1 and its reason; with NIQL_REMOTE_EP_PIN_STRICT the dialing end's connect fails instead. A
     * VRF end's sockets are in its VRF either way, so where the other end's pin fails, only the VRF
     * end is pinned; each end's niql_remote_info.tcp_pin says how it connected. */
    const char *bind_device;
} niql_remote_ep_opts;

/* niql_remote_open with an endpoint's own options; opts NULL is niql_remote_open. -EINVAL for an
 * opts smaller than its first fields or a flag it does not know, -ENAMETOOLONG for a bind_device
 * that is not a netdev name. */
NIQL_API int32_t
niql_remote_open_ep(niql_remote_domain *d,
                    uint32_t role,
                    const niql_remote_ep_opts *opts,
                    niql_remote **out);
/* Bind a socket to a netdev (SO_BINDTODEVICE), the one place NIQL and the
 * engines' own sockets pin, so a pinned pair's sockets follow one rule. Call it before the socket
 * binds, connects or listens: the device then decides its route from the first packet, and an
 * accepted socket takes its listener's. Without privilege only on a socket not yet bound to a
 * device (Linux 5.7 and later). 0, or -errno: -EPERM, -ENODEV, -ENAMETOOLONG, -ENOTSUP off Linux.
 * A pair whose niql_pair_choice.tcp_pin is 1 pins its own sockets to the same pair's netdevs too:
 * the stream socket of a measure (src_bind at the source, dst_bind at the destination),
 * so the measure times the path the pinned TCP transport takes.
 * An end whose bind is "" (a VRF card) is pinned by its VRF only if its socket really bound
 * in that VRF. An engine that pins its own sockets counts such an end as pinned only when the
 * socket's own bind went into the VRF, never from the choice alone. A VRF address can still bind
 * plainly (ip_nonlocal_bind=1, say), and that socket is not pinned. NIQL's own endpoints count it
 * this way (niql_remote_info.tcp_pin). */
NIQL_API int32_t
niql_remote_pin_socket(int fd, const char *netdev);
/* The blob to hand to the peer. -ENOSPC if cap is too small (*len = needed). */
NIQL_API int32_t
niql_remote_local_info(const niql_remote *ep, void *buf, size_t cap, size_t *len);
/* Choose the transport from both blobs and connect. VERBS: RTR/RTS, at once.
 * TCP: the receiving side accepts until the deadline the one connection that
 * presents its token; the other side connects and presents it. The token crosses that connection
 * in clear: it keeps stray connectors out and authenticates nothing (see Authentication). The
 * dialing side's 0 means its token was sent; only the receiving side's result says it was
 * admitted. Both sides must call it; neither should send before both have returned 0 (compare
 * both results on the caller's channel; niql_remote_barrier_fd is a barrier on it). */
NIQL_API int32_t
niql_remote_connect(niql_remote *ep, const void *peer, size_t len, uint64_t deadline_ns);
NIQL_API int32_t
niql_remote_close(niql_remote *ep);
/* An ordered close of n endpoints at once (a rank closing its pairs together).
 * For each endpoint whose ends both send and receive (VERBS), a goodbye follows everything it sent;
 * every goodbye is posted before anything waits, so ranks that close shared pairs in different
 * orders never wait on one another. Then it waits, by one deadline_ns, until each peer's goodbye
 * has arrived and each goodbye was acknowledged (so everything sent before it too), and closes.
 * When both ends close this way, no send meets a queue pair the other end already destroyed (it
 * would fail only after the HCA's retries, as an error completion). What a peer sends meanwhile is
 * dropped: receive first what is still wanted. A goodbye that arrives while the other end receives
 * ends its receive with -ECONNRESET, the hang-up a TCP peer's close gives. A
 * one-directional VERBS pair (a role missing on either end; wake-only pairs too) closes in order
 * the same way, one way: the sending end posts its goodbye after its last send and waits for its
 * acknowledgement; the receiving end waits for that goodbye, then closes. TCP endpoints close
 * plainly (TCP hands queued bytes
 * to the kernel), with result 0. Every endpoint is freed, whatever happens; a NULL entry is
 * skipped. results (NULL: not reported) gets 0, or -ETIMEDOUT or -ECONNRESET for an exchange that
 * did not finish. Returns how many did not finish, or -EINVAL (eps NULL with n > 0, or an endpoint
 * listed twice; nothing is closed then). */
NIQL_API int32_t
niql_remote_close_ordered(niql_remote *const *eps,
                          uint32_t n,
                          uint64_t deadline_ns,
                          int32_t *results);

/* Optional liveness: while a receive sleeps, also watch fd for a hang-up
 * (POLLRDHUP/POLLHUP/POLLERR) and return -ECONNRESET on it. Typically the
 * caller's control socket to the peer process. -1 clears it. */
NIQL_API int32_t
niql_remote_set_watch_fd(niql_remote *ep, int fd);
/* Liveness without a control socket (VERBS): while niql_remote_recv on ep
 * sleeps idle_ns with no message, NIQL posts one signaled zero-length flush marker to the peer,
 * which discards it inside NIQL (its caller never sees it). A peer that is gone, even one that
 * acknowledged everything ep sent before it died, fails the marker after the HCA's retries (the
 * domain's ack_timeout and retry_cnt), and the receive returns -ECONNRESET (stats: live_failures).
 * The failure wakes the receive at once: the marker's send completion raises an event
 * on the receive's channel only when it fails, so a probe costs one wake. A live peer acknowledges
 * it, and markers follow at idle_ns, 2 idle_ns, 4 idle_ns, ... after the last message, the interval
 * doubling up to 30 s; a received message restarts at idle_ns. A live but stalled peer (its receive
 * ring full) only answers RNR, so the marker stays outstanding and nothing is flagged; at most one
 * is outstanding, and the receive checks it once per interval.
 *   Requires a connected endpoint that sends and receives (NIQL_REMOTE_ROLE_SEND | _RECV) whose
 * peer receives (the role in its blob has RECV, so it posts a receive ring): a marker sent to an
 * endpoint without a ring would be retransmitted on RNR without end. idle_ns 0 turns it off.
 * 0; -EINVAL (0 < idle_ns < 1 ms); -ENOTCONN; -EOPNOTSUPP: not VERBS (TCP sees the peer's
 * hang-up itself), or a pair that cannot
 * carry markers: a role missing on either end, or a wake-only endpoint, whose caller's own channel
 * covers liveness. A refusal for the pair logs a warning that says which. */
NIQL_API int32_t
niql_remote_set_liveness(niql_remote *ep, uint64_t idle_ns);

/* ------------------------------------------------------------------- data */
/* Send len <= max_msg bytes. VERBS never sleeps (-EAGAIN: the send queue is
 * full). TCP waits until the kernel takes the frame, after the rest of a torn
 * one; a caller that must not wait uses niql_remote_send_nowait, and one that must have control
 * back by a time, niql_remote_send_by. -EMSGSIZE;
 * -ECONNRESET: the connection failed; -EOPNOTSUPP, the endpoint untouched: no
 * SEND role, or a peer that posts no receives (a SEND-only peer: rc8.26.3). */
NIQL_API int32_t
niql_remote_send(niql_remote *ep, const void *buf, uint32_t len);
/* niql_remote_send by a deadline: a TCP endpoint waits for room in its socket buffer only until
 * deadline_ns (NIQL_NO_WAIT: one try; NIQL_FOREVER: niql_remote_send). 0 sent whole; -ETIMEDOUT,
 * nothing of this frame written by then (a torn frame still pending stays torn), the endpoint
 * usable; > 0, torn at the deadline: the bytes written, and the endpoint holds the rest, which
 * niql_remote_send_complete or the next send finishes before any other frame. VERBS never waits:
 * niql_remote_send. Otherwise niql_remote_send's results. On Darwin, a test backend, a full buffer
 * can still block it (as niql_remote_send_nowait). */
NIQL_API int64_t
niql_remote_send_by(niql_remote *ep, const void *buf, uint32_t len, uint64_t deadline_ns);
/* One send per endpoint, in one call: bufs[i] (lens[i]
 * bytes) on eps[i] for every i < n, in array order, each by the rules of
 * niql_remote_send. Every endpoint is tried whatever an earlier one returned,
 * and results[i] gets its result (0, -EAGAIN, -EMSGSIZE, -ECONNRESET,
 * -ENOTCONN, -EINVAL, -EOPNOTSUPP). An endpoint may appear more than once; its sends keep
 * array order. Waits no more than niql_remote_send does (on TCP, it can).
 *   - VERBS: a signaled post polls its send CQ after the last post rather
 *     than before its own, so the span from the first post to the last holds
 *     no completion polling (a queue that is full still polls before its post,
 *     as niql_remote_send does). A failed completion found by that poll fails
 *     the endpoint, and every send to it in the call reports the failure.
 *   - TCP: the same send as niql_remote_send.
 * Returns the number of sends that failed (0: all sent), or -EINVAL with
 * nothing sent when an array is NULL and n > 0. The endpoints are not
 * thread-safe: no other thread may use them during the call. */
NIQL_API int32_t
niql_remote_send_batch(niql_remote *const *eps,
                       const void *const *bufs,
                       const uint32_t *lens,
                       uint32_t n,
                       int32_t *results);
/* Receive one message into buf (cap >= max_msg recommended). Returns 0 with
 * *len set, or -ETIMEDOUT at the deadline (NIQL_NO_WAIT: check once), -EINTR,
 * -ECONNRESET, -EMSGSIZE (cap too small; the message is dropped). */
NIQL_API int32_t
niql_remote_recv(niql_remote *ep, void *buf, uint32_t cap, uint32_t *len, uint64_t deadline_ns);
/* Wait until every message this endpoint sent before the
 * call has reached the peer (VERBS) or the kernel (TCP), or the deadline;
 * then closing loses none of them. For a sender's teardown: a completed
 * exchange flushes, then closes (destroying a VERBS queue pair drops sends
 * the NIC has not finished).
 *   - VERBS: done when the newest send's completion arrives (RC completes
 *     in order). If that send was unsignaled, a signaled zero-length marker
 *     (SEND with immediate data) is posted behind it; the receiver discards
 *     markers and never returns them. Sleeps in steps (20 us doubling to
 *     1 ms) while it waits; nothing outstanding returns at once.
 *   - TCP: 0 once the kernel holds every byte (a torn frame is finished
 *     first); it does not wait for the peer. A plain close hands queued bytes
 *     to the kernel, which delivers them after the close (niql_remote never
 *     sets SO_LINGER 0).
 * 0, -ETIMEDOUT (nothing failed; the endpoint stays usable), -ECONNRESET
 * (an error completion: the peer is gone), -ENOTCONN. */
NIQL_API int32_t
niql_remote_flush(niql_remote *ep, uint64_t deadline_ns);
/* Finish the frame a send left torn on a TCP endpoint (a wake group's, niql_remote_send_nowait's
 * or niql_remote_send_by's, whose result was positive: part of the frame was written, NIQL holds
 * the rest). It waits, by
 * deadline_ns, until the kernel has taken the rest; call it outside any latency-critical path (in
 * Python, with the GIL released) and before any other frame on the endpoint. niql_remote_send,
 * niql_remote_send_by (by its deadline) and niql_remote_flush finish a torn frame first
 * themselves. 0 (nothing torn, or finished),
 * -ETIMEDOUT (the endpoint stays usable, the frame still torn), -ECONNRESET, -ENOTCONN. VERBS
 * never tears a frame: 0. */
NIQL_API int32_t
niql_remote_send_complete(niql_remote *ep, uint64_t deadline_ns);
/* For a caller's own poll loop with other sources: 1 = a message is ready
 * (do not sleep), 0 = armed
 * (sleep on niql_remote_wait_fd for POLLIN), <0 error.
 * After the caller's poll returns, call niql_remote_recv(..., NIQL_NO_WAIT). */
NIQL_API int32_t
niql_remote_arm(niql_remote *ep);
NIQL_API int
niql_remote_wait_fd(const niql_remote *ep);

NIQL_API int32_t
niql_remote_info_get(const niql_remote *ep, niql_remote_info *out);
NIQL_API int32_t
niql_remote_stats_get(const niql_remote *ep, niql_remote_stats *out);
NIQL_API const char *
niql_remote_transport_name(int32_t transport);
NIQL_API const char *
niql_remote_reason_name(int32_t reason);

/* ------------------------------------------------------------- topology
 * Which RDMA cards this host has, which of them are fabric cards, and which one a
 * caller (a GPU and a NUMA node) should receive on. Read from /sys and /proc only, without root and
 * without name lookups; the same rule NIQL_REMOTE_F_FABRIC applies.
 *
 * The rule. A card (an RDMA port) takes part only if its port is ACTIVE with an address (IB: GID 0;
 * Ethernet: a RoCE v2 GID on a netdev). It is never chosen when one of its netdevs carries a
 * default route, reaches a mounted network file system's server (the main table's route to each
 * Lustre NID and each NFS or CIFS addr=), or is one LNet's networks name: those are front-end,
 * management and storage paths, whatever any list says. A scan that can't hold every server (more
 * than 256 of them, or a mount table past 8 MiB) leaves each card it didn't mark unchecked
 * (NIQL_REMOTE_CF_UNCHECKED, NIQL_REMOTE_X_STORAGE_UNCHECKED), never clean. A card is a fabric card
 * when it also has fabric evidence: InfiniBand; a netdev enslaved to an L3 master (a VRF: a rail's
 * plane); the job's own list names it (NCCL_IB_HCA, NCCL's syntax with ^ and =; else
 * UCX_NET_DEVICES when it names an RDMA device); or it is some GPU's nearest card behind a shared
 * PCIe switch (PIX or PXB). A job list, when set, also narrows: a card it does not name is not
 * chosen. For the caller: tier 1 is its GPU's card behind a shared switch; tier 2 every other
 * fabric card on its NUMA node. The choice is the first of tier 1, else of tier 2, by name and
 * port. Nothing is chosen by host name or by a device or netdev name pattern. opts.devices, an
 * operator's ordered list, replaces the evidence and the tiers, but not the never rules.
 *
 * A second rule, NIQL_REMOTE_RULE_STORAGE, chosen per call (opts.rule), replaces the
 * evidence by the storage use found on each card, so that a plain RoCE port with no storage use
 * qualifies by itself, and it applies the same checks to InfiniBand. A card's netdevs are its PCI
 * function's (IPoIB on InfiniBand) and its GIDs' (RoCE, VLANs too). Storage use found on a card
 * excludes it, whatever any list says:
 *   - the evidence rule's never rules (a default route, a file server's route, LNet);
 *   - an NFS mount over RDMA (proto=rdma) through it; an NVMe over Fabrics controller on RDMA
 *     (its src_addr's netdev, else the route to its traddr); an iSER connection (the route to its
 *     target); an SRP host naming it; GPUDirect Storage (cufile.json, $CUFILE_ENV_PATH_JSON else
 *     /etc/cufile.json: an address of rdma_dev_addr_list on it); GPFS's verbsPorts naming it when
 *     mmfs.cfg can be read;
 *   - a storage client's RDMA resources on it, from the kernel's resource table (RDMA netlink,
 *     unprivileged): a kernel module (ko2iblnd, rpcrdma, nvme_rdma, ib_iser, ib_srp, rds_rdma and
 *     their targets) or a process (mmfsd, beegfs, weka, dfuse/daos, ceph) by name;
 *   - the storage-network guard: an address of it on the IPv4 network of a card with storage use.
 * Every other owner in the table has a class: named non-storage infrastructure (ib_core, mlx5_ib,
 * rdma_cm, ib_cm, ib_ipoib, ib_mad, ib_sa, doca_spcx_cc, opensm, ibacm), this Slurm job's own
 * processes (their cgroup names this process's job_<id>), or unclassified: shown in the card's
 * owners, not excluding it, except under the narrow rule: while an RDMA-capable file system (GPFS,
 * BeeGFS, WekaFS, DAOS, Ceph) is mounted and its client shows on no card, a card with an
 * unclassified owner keeps TCP. A check that cannot run keeps the cards it concerns on TCP
 * (NIQL_REMOTE_CF_UNCHECKED): GPUDirect Storage's cufile.json present but unreadable; such a file
 * system mounted while the resource table cannot be read whole (every card when the table cannot be
 * read at all, else the cards it does not show whole). A card without storage use qualifies when
 * its port is ACTIVE with InfiniBand, or with a RoCE v2 GID of an IPv4 address (or with the
 * evidence rule's evidence); tiers, lists and the choice are the evidence rule's. Names are never
 * evidence: no device or netdev name pattern counts either way. Each card's reason (and owners)
 * says what was found. Limits: the route lookup reads the main table only, so a storage target
 * reached through a VRF table is missed; an idle storage port that has an address, on a network
 * where no port shows storage use, looks clean; kernel-owned table entries show only from the
 * host's PID namespace. */
#define NIQL_REMOTE_RULE_DEFAULT 0u /* the library's default: NIQL_REMOTE_RULE_EVIDENCE */
#define NIQL_REMOTE_RULE_EVIDENCE 1u /* Fabric evidence and the never rules */
#define NIQL_REMOTE_RULE_STORAGE 2u /* Storage use per card */

#define NIQL_REMOTE_TOPO_GPUS 16
#define NIQL_REMOTE_TOPO_CARDS 256 /* eight 12-port functions and their VFs: ~104 */
#define NIQL_REMOTE_TOPO_GIDS 8

/* PCIe distance classes, as NCCL names them. */
enum {
    NIQL_REMOTE_DIST_UNKNOWN = 0,
    NIQL_REMOTE_DIST_PIX = 1, /* through at most one PCIe switch shared by both */
    NIQL_REMOTE_DIST_PXB = 2, /* through several switches, below one root port */
    NIQL_REMOTE_DIST_PHB = 3, /* through the root complex (one PCIe root) */
    NIQL_REMOTE_DIST_NODE = 4, /* different PCIe roots on one NUMA node */
    NIQL_REMOTE_DIST_SYS = 5, /* different NUMA nodes */
};

/* Why a card is not the caller's candidate (niql_remote_card.why, niql_remote_topo.why). */
enum {
    NIQL_REMOTE_X_OK = 0,
    NIQL_REMOTE_X_DOWN = 1, /* the port is not ACTIVE */
    NIQL_REMOTE_X_NO_ADDRESS = 2, /* Ethernet without a RoCE v2 GID on a netdev with an address */
    NIQL_REMOTE_X_NOT_FABRIC = 3, /* no evidence: IB, VRF, job list, GPU's switch */
    NIQL_REMOTE_X_OTHER_SOCKET = 4, /* a fabric card, on another NUMA node than the caller's */
    NIQL_REMOTE_X_NOT_LISTED = 5, /* opts.devices does not name it */
    NIQL_REMOTE_X_NO_CARD = 6, /* niql_remote_topo.why only: the host has no RDMA port */
    NIQL_REMOTE_X_DEFAULT_ROUTE = 7, /* never: a netdev of it carries a default route */
    NIQL_REMOTE_X_STORAGE = 8, /* never: a netdev of it reaches a mounted file system's server */
    NIQL_REMOTE_X_LNET = 9, /* never: a netdev of it is one of LNet's */
    NIQL_REMOTE_X_NOT_JOB_LISTED = 10, /* the job's list does not name it */
    /* NIQL_REMOTE_RULE_STORAGE (its reason says which): */
    NIQL_REMOTE_X_STORAGE_USE = 11, /* storage use found on it */
    NIQL_REMOTE_X_STORAGE_NETWORK = 12, /* an address of it on a storage card's IPv4 network */
    NIQL_REMOTE_X_STORAGE_UNCHECKED = 13, /* a storage check that concerns it could not run */
    NIQL_REMOTE_X_NOT_RULED_OUT = 14, /* the narrow rule: storage use not ruled out */
    NIQL_REMOTE_X_ALL_STORAGE = 15, /* niql_remote_topo.why only: every card on the caller's node
                                       that would qualify carries storage (why_text lists them) */
    NIQL_REMOTE_X_NAMES_FULL = 16, /* its netdevs (its function's and every GID's) are more than
                                      the rules' list holds (64), so they cannot clear it */
};

/* niql_remote_card.flags: the signals the rule read for a card. */
#define NIQL_REMOTE_CF_IB 0x01u /* evidence: InfiniBand */
#define NIQL_REMOTE_CF_L3MASTER 0x02u /* evidence: a netdev in an L3 master (a VRF) */
/* evidence: the job's list names it */
#define NIQL_REMOTE_CF_JOB_LISTED 0x04u
#define NIQL_REMOTE_CF_PAIRED 0x08u /* evidence: a GPU's nearest card behind a shared switch */
#define NIQL_REMOTE_CF_DEFAULT_ROUTE 0x10u /* never: a default route */
#define NIQL_REMOTE_CF_STORAGE 0x20u /* never: a route to a file system's server */
#define NIQL_REMOTE_CF_LNET 0x40u /* never: LNet's */
#define NIQL_REMOTE_CF_LISTED 0x80u /* opts.devices names it */
/* NIQL_REMOTE_RULE_STORAGE: storage use found on it (each excludes it). */
#define NIQL_REMOTE_CF_NFS_RDMA 0x100u /* an NFS mount over RDMA reaches its server through it */
#define NIQL_REMOTE_CF_NVMEOF 0x200u /* an NVMe over Fabrics controller on RDMA uses it */
#define NIQL_REMOTE_CF_ISER 0x400u /* an iSER connection uses it */
#define NIQL_REMOTE_CF_SRP 0x800u /* an SRP host names it */
#define NIQL_REMOTE_CF_GDS \
    0x1000u /* GPUDirect Storage's rdma_dev_addr_list holds an address of it */
#define NIQL_REMOTE_CF_RES_STORAGE 0x2000u /* a storage client owns RDMA resources on it */
#define NIQL_REMOTE_CF_GPFS_PORT 0x4000u /* GPFS's verbsPorts names it */
#define NIQL_REMOTE_CF_STORAGE_NET 0x8000u /* an address of it on a storage card's IPv4 network */
#define NIQL_REMOTE_CF_UNCHECKED 0x10000u /* a storage check that concerns it could not run */
#define NIQL_REMOTE_CF_NOT_RULED_OUT 0x20000u /* the narrow rule */
#define NIQL_REMOTE_CF_UNCLASSIFIED 0x40000u /* shown only: an RDMA owner no class names */
#define NIQL_REMOTE_CF_STORAGE_USE                                                                \
    (NIQL_REMOTE_CF_NFS_RDMA | NIQL_REMOTE_CF_NVMEOF | NIQL_REMOTE_CF_ISER | NIQL_REMOTE_CF_SRP | \
     NIQL_REMOTE_CF_GDS | NIQL_REMOTE_CF_RES_STORAGE | NIQL_REMOTE_CF_GPFS_PORT)

/* RDMA-capable file systems (niql_remote_topo.rdma_fs, .unattributed). */
#define NIQL_REMOTE_FS_GPFS 0x01u
#define NIQL_REMOTE_FS_BEEGFS 0x02u
#define NIQL_REMOTE_FS_WEKAFS 0x04u
#define NIQL_REMOTE_FS_DAOS 0x08u
#define NIQL_REMOTE_FS_CEPH 0x10u

typedef struct niql_remote_gid {
    int32_t index; /* in the port's GID table */
    int32_t type; /* 1 InfiniBand or RoCE v1, 2 RoCE v2 */
    uint8_t gid[16];
    char netdev[32]; /* the GID's netdev, "" for none */
    char master[32]; /* that netdev's L3 master (its VRF), "" for none (a bond or bridge: none) */
} niql_remote_gid;

typedef struct niql_remote_card {
    char device[64];
    char pci[32]; /* the PCI function, "" unknown */
    int32_t port;
    int32_t active; /* 1: ACTIVE */
    int32_t link_layer; /* 1 InfiniBand, 2 Ethernet, 0 unknown */
    int32_t rate_gbps; /* -1 unknown */
    int32_t numa; /* -1 unknown */
    int32_t gpu; /* the first GPU (index in gpus[]) whose card it is, -1 none */
    int32_t dist; /* to the caller's GPU, NIQL_REMOTE_DIST_* */
    int32_t fabric; /* 1: a fabric card (evidence, and no never rule), wherever its socket */
    int32_t tier; /* for the caller: 1 its GPU's card, 2 another fabric card on its node, 0 none */
    int32_t why; /* NIQL_REMOTE_X_* when tier is 0 */
    int32_t gid_index; /* the GID an endpoint on this card uses, -1 none (from every GID) */
    int32_t ngids; /* GIDs recorded (IB: index 0; Ethernet: RoCE v2 GIDs), at most 8: the first
                      ones, with gid_index's always among them */
    niql_remote_gid gids[NIQL_REMOTE_TOPO_GIDS];
    uint32_t flags; /* NIQL_REMOTE_CF_* */
    char netdevs[64]; /* its netdevs, comma-separated: its function's and every GID's, the whole
                         names that fit (the rules read them all: NIQL_REMOTE_X_NAMES_FULL) */
    /* NIQL_REMOTE_RULE_STORAGE only, "" otherwise. */
    char reason[160]; /* what was found, e.g. "storage (nvmeof nvme1 traddr=10.1.1.5)" or
                         "fabric (RoCE, no storage use)" */
    char owners[96]; /* its unclassified RDMA owners, "a, b, c (+N)" */
} niql_remote_card;

typedef struct niql_remote_gpu {
    char pci[32];
    int32_t numa;
    int32_t card; /* its card (index in cards[]): the first nearest usable card behind a shared
                     switch, -1 none */
    int32_t dist; /* its distance to its nearest usable card, NIQL_REMOTE_DIST_* */
} niql_remote_gpu;

typedef struct niql_remote_topo_opts {
    uint32_t size; /* sizeof(niql_remote_topo_opts) */
    int32_t cpu; /* the caller's CPU; -1: the calling thread's, if pinned to one */
    int32_t numa; /* the caller's NUMA node; -1: the CPU's, else the GPU's, else unknown */
    const char *gpu_pci; /* the caller's GPU (as niql_remote_domain_opts.gpu_pci), NULL unknown */
    const char *local_ip; /* prefer the RoCE v2 GID of this address (as domain opts), NULL none */
    const char *devices; /* as niql_remote_domain_opts.devices */
    const char *sys_root; /* NULL: "" (tests: a fake /sys and /proc tree) */
    /* The job's list, NCCL_IB_HCA's syntax; NULL: from the environment (NCCL_IB_HCA, else
     * UCX_NET_DEVICES when it names an RDMA device); "": none. A receiving domain reads the
     * environment. */
    const char *job_devices;
    /* NIQL_REMOTE_RULE_* (0: the library's default). */
    uint32_t rule;
    /* NIQL_REMOTE_PIN_* for niql_endpoint_describe's TCP pin facts (0: auto). */
    uint32_t pin;
} niql_remote_topo_opts;

/* The TCP pin. A TCP socket bound only to its card's address leaves by whatever
 * port the main table's first route for the destination names; a host with two ports in one
 * subnet (two planes of a rail) can send a card's traffic out of the other port. The pin binds the
 * socket to the card's netdev too (SO_BINDTODEVICE). SO_BINDTODEVICE also filters what the socket
 * receives, so both ends of a pair must pin or neither: niql_pair_select decides, from both ends'
 * descriptors (niql_endpoint_desc.pin), the same way at both ends. niql_remote_topo_opts.pin is
 * each end's choice, read when it describes itself: a pair pins only when both ends ask
 * (NIQL_REMOTE_PIN_AUTO, the default) and every gate holds at both; NIQL_REMOTE_PIN_OFF opts that
 * end out. A gate that fails, or a pin that fails at setup, leaves the pair on the plain path as
 * before. */
#define NIQL_REMOTE_PIN_DEFAULT 0u /* auto */
#define NIQL_REMOTE_PIN_OFF 1u
#define NIQL_REMOTE_PIN_AUTO 2u

typedef struct niql_remote_topo {
    uint32_t size; /* set by the caller: sizeof(niql_remote_topo) */
    int32_t numa; /* the caller's NUMA node that was used, -1 unknown */
    int32_t gpu; /* the caller's GPU in gpus[], -1 unknown or absent */
    int32_t choice; /* the chosen card in cards[], -1 none */
    int32_t why; /* choice -1: NIQL_REMOTE_X_* of the nearest miss; with a device list (the
                    operator's, else the job's) naming any card, among the cards it names */
    int32_t ngpus;
    int32_t ncards;
    int32_t truncated; /* 1: the host had more GPUs or cards than the arrays hold */
    niql_remote_gpu gpus[NIQL_REMOTE_TOPO_GPUS];
    niql_remote_card cards[NIQL_REMOTE_TOPO_CARDS];
    uint32_t rule; /* the rule applied: NIQL_REMOTE_RULE_EVIDENCE or _STORAGE */
    uint32_t rdma_fs; /* NIQL_REMOTE_RULE_STORAGE: RDMA-capable file systems mounted (_FS_*) */
    uint32_t unattributed; /* ... those whose client shows on no card */
    int32_t res; /* ... the kernel's RDMA resource table: 1 read, else -errno (unreadable) */
    int32_t unclassified; /* ... cards with an unclassified RDMA owner */
    int32_t reserved;
    /* why every card keeps TCP, "" none: under the storage rule a check that could not run;
     * under either rule, a storage scan that could not hold every file-system server */
    char inconclusive[160];
    char why_text[192]; /* ... choice -1: the reason in words, "" none */
} niql_remote_topo;

/* Fill *out (out->size: sizeof(niql_remote_topo)). 0, or -EINVAL
 * for bad arguments. A host without sysfs (or RDMA) gives ncards 0 and why NIQL_REMOTE_X_NO_CARD.
 */
NIQL_API int32_t
niql_remote_topology(const niql_remote_topo_opts *opts, niql_remote_topo *out);
/* One line for logs: the choice and why, then every card with its tier or reason, distance,
 * address and VRF (and with the storage rule, what was found). The length it needs, like
 * snprintf. */
NIQL_API int32_t
niql_remote_topology_describe(const niql_remote_topo *t, char *buf, size_t cap);
NIQL_API const char *
niql_remote_dist_name(int32_t dist);
NIQL_API const char *
niql_remote_why_name(int32_t why);

/* ------------------------------------------------- path rules and egress
 * For callers that put their own sockets on the network (a TCP fallback, a control channel): the
 * never rules of the path an IPv4 address takes, read as niql_remote_topology reads them for a
 * card's netdevs (NIQL_REMOTE_CF_DEFAULT_ROUTE, _STORAGE and _LNET, from the same /proc and /sys
 * files). The path is the netdev that holds the address on this host, else the netdev the main
 * routing table's longest matching route takes it through. That branch reads /proc/net/route
 * only, so it ignores policy rules (ip rule) and VRF tables: to judge where a connection to a peer
 * leaves, classify the source address the kernel picks for it (niql_remote_egress_addr), which
 * the holder branch then finds; a socket bound inside a VRF classifies its bound address. IPv4
 * only: callers treat an IPv6 address as unscreened, so refused. With a sys_root (tests: a fake
 * tree), the addresses this host holds come from <sys_root>/niql-ifaddrs ("name a.b.c.d" lines)
 * when that file exists, and otherwise from its interfaces. netdev (cap >= 16 bytes) gets the
 * device's name, *flags the rules it meets (0: none; NIQL_REMOTE_CF_UNCHECKED when the storage
 * scan could not hold every server and the path isn't among those it found). sys_root as
 * niql_remote_topo_opts (NULL:
 * ""). 0; -ENODEV when no device holds or routes the address; -EAFNOSUPPORT (IPv6); -EINVAL;
 * -ENOSPC when cap is too small; -ENOTSUP off Linux. It applies the library's default
 * rule (NIQL_REMOTE_RULE_DEFAULT): with the storage rule, *flags also holds the storage checks of
 * niql_remote_path_check. */
NIQL_API int32_t
niql_remote_path_rules(const char *sys_root,
                       const char *ipv4,
                       char *netdev,
                       size_t cap,
                       uint32_t *flags);

/* niql_remote_path_rules with a rule and its reason in words. With
 * NIQL_REMOTE_RULE_STORAGE the path's netdev also takes every storage check of the cards it belongs
 * to (as niql_remote_topology reads them), the storage signals that name the netdev itself, and the
 * storage-network guard, so a socket never leaves through a device the card rule excludes. A check
 * that could not run for the whole host (the topology's inconclusive) leaves every path unchecked,
 * on a card or off one. */
typedef struct niql_remote_path_opts {
    uint32_t size; /* sizeof(niql_remote_path_opts) */
    uint32_t rule; /* NIQL_REMOTE_RULE_* (0: the library's default) */
    const char *ipv4; /* the address to classify (as niql_remote_path_rules) */
    const char *sys_root; /* as niql_remote_topo_opts; NULL: "" */
} niql_remote_path_opts;

typedef struct niql_remote_path {
    uint32_t size; /* set by the caller: sizeof(niql_remote_path) */
    uint32_t rule; /* the rule applied */
    uint32_t flags; /* NIQL_REMOTE_CF_*: what the path meets, 0 none */
    int32_t why; /* NIQL_REMOTE_X_* of the first rule it meets, NIQL_REMOTE_X_OK none */
    char netdev[32]; /* the path's netdev */
    char card[64]; /* the first RDMA device ("dev:port") that lists the netdev, "" none */
    char reason[160]; /* what was found, "" none */
} niql_remote_path;

/* 0; or -ENODEV, -EAFNOSUPPORT, -EINVAL, -ENOTSUP as niql_remote_path_rules. */
NIQL_API int32_t
niql_remote_path_check(const niql_remote_path_opts *opts, niql_remote_path *out);
/* The IPv4 source address the kernel picks for a connection to peer_ipv4 (a connected UDP
 * socket's local address; nothing is sent), as text in src (cap >= 16). It follows policy routing.
 * 0; -EAFNOSUPPORT (IPv6); -EINVAL; -ENOSPC; -ENETUNREACH or another -errno when no route reaches
 * peer_ipv4. */
NIQL_API int32_t
niql_remote_egress_addr(const char *peer_ipv4, char *src, size_t cap);
/* The IPv4 source address the kernel picks for a TCP connection to peer_ipv4, as text in src
 * (cap >= 16): the route lookup carries the protocol (TCP), the destination port (port; 0: none)
 * and the output device (oif: the netdev a pinned end binds; NULL or "": none), so a policy rule
 * that selects by protocol, port or device answers as it would for the connection. It asks the
 * kernel (rtnetlink RTM_GETROUTE); nothing is sent to the peer.
 *   0: the TCP lookup answered. 1: the kernel cannot take the TCP route attributes, so src is
 * niql_remote_egress_addr's answer (a kernel before Linux 4.17 would ignore them and answer for any
 * protocol; one that takes NETLINK_GET_STRICT_CHK, 4.20 on, would refuse an attribute it does not
 * know, so NIQL checks for that first, then the release; the Darwin test backend always answers
 * so). -EAFNOSUPPORT (IPv6); -EINVAL; -ENOSPC; -ENODEV (oif is not a netdev); -ENETUNREACH or
 * another -errno when no route reaches peer_ipv4. */
NIQL_API int32_t
niql_remote_egress_tcp(const char *peer_ipv4,
                       uint16_t port,
                       const char *oif,
                       char *src,
                       size_t cap);

/* ------------------------------------------------- out-of-band helpers
 * For callers whose trusted channel is a connected stream socket: send our
 * blob and read the peer's (length-prefixed, both sides call it), and a
 * one-byte barrier. Both bounded by the deadline. They never change the fd's
 * flags (each call is MSG_DONTWAIT), but they own the stream's bytes: nothing
 * else may read or write the socket until the call returns. */
NIQL_API int32_t
niql_remote_exchange_fd(int fd,
                        const void *mine,
                        size_t mine_len,
                        void *peer,
                        size_t peer_cap,
                        size_t *peer_len,
                        uint64_t deadline_ns);
NIQL_API int32_t
niql_remote_barrier_fd(int fd, uint64_t deadline_ns);

/* ------------------------------------------------- a measured choice per pair
 * For a pair that holds both an endpoint (VERBS, say) and the caller's own connected stream socket
 * to the same peer, both safe by the rule: which of the two wakes the peer sooner, measured at
 * setup. The timing side owns the sending end of each pair (niql_remote_measure_time; one call
 * times every pair at once, from one thread); the answering side owns the receiving end
 * (niql_remote_measure_answer_n: one pair waiting as a receiving thread does, or any number of
 * pairs from one thread waiting as a caller's own poll loop does; niql_remote_measure_answer is the
 * first, for one pair). Both start it at the same point of their setup, over their own channel,
 * before either sends anything else on the endpoint or the socket. Where a channel carries wakes
 * both ways, time each direction: each side's call measures the wake of its peer's receiving end.
 *
 * What it times: wake round trips on each side, interleaved (endpoint, socket, endpoint, ...). A
 * probe goes out on the endpoint or the socket; the answering side, waiting as in real use (see
 * NIQL_REMOTE_MEASURE_WAIT_*; the socket always in poll), wakes, and replies on the socket, for
 * both. The reply path is common to both, so the difference between the medians is the
 * difference between the two wakes, and one-directional endpoints (a SEND end and a RECV end) work.
 * After each step's replies the timing side pauses gap_ns, so the receiver parks again before each
 * probe; the first round trip on each side is dropped (connection warm-up). The gap sets how deeply
 * the receiver's CPUs idle before each probe, and so which wake the measure ranks: it should let
 * them reach the idle state they reach between real wakes. A pair's
 * niql_pair_choice.measure_gap_ns is that gap, from the receiver's idle states; a call that times
 * several pairs takes the largest of theirs. The default, 1 ms (NIQL_REMOTE_MEASURE_GAP_NS), ranks
 * the wakes from a shallow idle state. The lower median wins; the endpoint wins ties, within
 * max(10 us, 10 % of the socket's median round trip): as the reply leg is
 * common, that is about 20 % of the one-way wake it judges, a margin that leans to the endpoint.
 * The timing side then sends the verdict on the socket, so both sides return the same choice; the
 * callers close the side that lost. About 2 * (rounds + 1) * (gap + RTT) per call: 20-30 ms at the
 * defaults, under 2 s at NIQL_REMOTE_MEASURE_MAX_GAP_NS.
 *
 * The socket's bytes during the call are NIQL's own 32-byte frames; the socket's flags are never
 * changed (each call is MSG_DONTWAIT); callers keep TCP_NODELAY on it, as for their wakes. After a
 * failed call (a status < 0) the stream's position is unknown: do not reuse the socket for framed
 * data. The endpoint's frames are ordinary messages (within max_msg); after a failed call, close
 * it too or drain it. Probes carry a random nonce, which every reply and the verdict must echo.
 *
 * After a call returns 0 on both sides, nothing of NIQL's is left on the socket or the endpoint, in
 * either direction: the timing side reads every reply before it sends the verdict, the verdict is
 * its last frame, and the answering side returns once it has read it. The winning transport (and
 * the socket) can carry the engine's own frames at once. A channel that carries wakes both ways
 * times each direction with two calls back to back on its SEND|RECV endpoint and socket: the sides
 * swap roles, each starting its second call after its first returned (each call has its own
 * nonce).
 *
 * Where the pair's niql_pair_choice.tcp_pin is 1, pin the socket before it connects or
 * listens (niql_remote_pin_socket, with src_bind or dst_bind), so it takes the pinned TCP path the
 * measure judges. NIQL does not pin the caller's socket itself. (Covered by test_remote's
 * pin_measure_socket.) */
#define NIQL_REMOTE_MEASURE_EP 1 /* the endpoint (niql_remote_measure.transport says which) */
#define NIQL_REMOTE_MEASURE_FD 2 /* the caller's socket */
#define NIQL_REMOTE_MEASURE_EP2 3 /* The TCP endpoint (niql_remote_measure_time2) */
#define NIQL_REMOTE_MEASURE_MAX_ROUNDS 64u
#define NIQL_REMOTE_MEASURE_GAP_NS 1000000ull /* gap_ns 0: 1 ms */
#define NIQL_REMOTE_MEASURE_MAX_GAP_NS 100000000ull /* The largest measure_gap_ns */
/* niql_remote_measure.leg: what the second leg was. */
#define NIQL_REMOTE_MEASURE_LEG_SOCKET 0u /* the caller's socket (niql_remote_measure_time) */
#define NIQL_REMOTE_MEASURE_LEG_TCP 1u /* a NIQL TCP endpoint (niql_remote_measure_time2) */

enum {
    NIQL_REMOTE_M_FASTER = 1, /* the choice's median is lower by more than the tie band */
    NIQL_REMOTE_M_TIE = 2, /* within the tie band: the endpoint */
    NIQL_REMOTE_M_FAILED = 3, /* no verdict (status) */
};

typedef struct niql_remote_measure_opts {
    uint32_t size; /* sizeof(niql_remote_measure_opts) */
    uint32_t rounds; /* round trips kept per side, at most NIQL_REMOTE_MEASURE_MAX_ROUNDS; 0: 8 */
    uint64_t gap_ns; /* the pause after each step's replies (a pair choice's measure_gap_ns); 0:
                        NIQL_REMOTE_MEASURE_GAP_NS */
    uint64_t deadline_ns; /* absolute CLOCK_MONOTONIC for the whole call, its sends included: an
                             endpoint that cannot take a frame by then (TCP: a reader that stalled,
                             its buffer full) fails with -ETIMEDOUT; NIQL_FOREVER: none */
} niql_remote_measure_opts;

typedef struct niql_remote_measure {
    uint32_t size; /* set by the caller: sizeof(niql_remote_measure) */
    int32_t status; /* 0, or this pair's -errno: no verdict (-ETIMEDOUT, -ECONNRESET, -EPROTO) */
    int32_t choice; /* NIQL_REMOTE_MEASURE_EP, _FD or _EP2; 0 without a verdict */
    int32_t why; /* NIQL_REMOTE_M_* */
    int32_t transport; /* the endpoint's transport: NIQL_REMOTE_VERBS or _TCP */
    int32_t failed; /* status < 0: whose probe or reply failed (_EP, _FD, _EP2); 0 neither */
    uint32_t rounds; /* round trips kept per side */
    uint32_t leg; /* NIQL_REMOTE_MEASURE_LEG_* (reserved and 0 before) */
    uint64_t ep_ns; /* the endpoint's median round trip */
    uint64_t fd_ns; /* the second leg's: the socket's, or the TCP endpoint's */
    uint64_t ep_min_ns, ep_max_ns, fd_min_ns, fd_max_ns; /* the timing side only */
    uint64_t elapsed_ns; /* the call, start to verdict */
} niql_remote_measure;

/* The timing side: n pairs (eps[i] connected with the SEND role, fds[i] its peer's socket), all at
 * once. out[i].size must be sizeof(niql_remote_measure). 0 when every pair has its verdict, else
 * the number of pairs without one (each pair's status says why); -EINVAL for bad arguments. When
 * the pair's tcp_pin is 1, fds[i] was pinned with niql_remote_pin_socket before it connected (a
 * listener's, before bind). */
NIQL_API int32_t
niql_remote_measure_time(niql_remote *const *eps,
                         const int *fds,
                         uint32_t n,
                         const niql_remote_measure_opts *opts,
                         niql_remote_measure *out);
/* How the answering side waits for an endpoint's probe (niql_remote_measure_answer_opts.wait):
 * - NIQL_REMOTE_MEASURE_WAIT_RECV: in niql_remote_recv, as a receiving thread does (with
 *   NIQL_REMOTE_F_PARK_ON_IRQ_CPU it sleeps pinned to the IRQ CPU). One pair per call.
 * - NIQL_REMOTE_MEASURE_WAIT_POLL: as a caller's own poll loop does: niql_remote_arm, then poll on
 *   niql_remote_wait_fd (and the sockets), then niql_remote_recv with NIQL_NO_WAIT. Never pinned.
 *   Any number of pairs from one thread. */
#define NIQL_REMOTE_MEASURE_WAIT_RECV 0u
#define NIQL_REMOTE_MEASURE_WAIT_POLL 1u

typedef struct niql_remote_measure_answer_opts {
    uint32_t size; /* sizeof(niql_remote_measure_answer_opts) */
    uint32_t wait; /* NIQL_REMOTE_MEASURE_WAIT_* */
    uint64_t deadline_ns; /* absolute CLOCK_MONOTONIC for the whole call; NIQL_FOREVER: none */
} niql_remote_measure_answer_opts;

/* The answering side of n pairs (eps[i] connected with the RECV role, fds[i] its socket), from one
 * thread, each pair on the schedule its timing side runs; n > 1 needs
 * NIQL_REMOTE_MEASURE_WAIT_POLL. out[i].size must be sizeof(niql_remote_measure). 0 when every pair
 * has its verdict, else the number of pairs without one (each pair's status says why); -EINVAL for
 * bad arguments. When the pair's tcp_pin is 1, fds[i] was pinned with niql_remote_pin_socket before
 * it connected (a listener's, before bind). */
NIQL_API int32_t
niql_remote_measure_answer_n(niql_remote *const *eps,
                             const int *fds,
                             uint32_t n,
                             const niql_remote_measure_answer_opts *opts,
                             niql_remote_measure *out);
/* The answering side of one pair, waiting in niql_remote_recv (NIQL_REMOTE_MEASURE_WAIT_RECV):
 * ep connected with the RECV role, fd the socket (pinned as for niql_remote_measure_answer_n). 0
 * with the verdict in *out, or -errno (out->status too). */
NIQL_API int32_t
niql_remote_measure_answer(niql_remote *ep, int fd, uint64_t deadline_ns, niql_remote_measure *out);
/* One line for logs, with the tie band and its basis: "verbs <A> us, socket <B> us (median of 8
 * round trips each, replies on the socket) -> verbs (faster by <B-A> us; tie band <T> us, 10 % of
 * the socket's round trip)". With a TCP endpoint as the second leg, "tcp" in place of
 * "socket": "verbs <A> us, tcp <B> us (median of 8 round trips each, replies on tcp) -> ...". The
 * length it needs, like snprintf. */
NIQL_API int32_t
niql_remote_measure_describe(const niql_remote_measure *m, char *buf, size_t cap);
/* The measure's rule as calls, so a caller that combines measures
 * (a channel that wakes both ways, say) keeps no copy of it.
 *   niql_remote_tie_band_ns: the tie band for a TCP (second-leg) figure tcp_ns:
 *     max(10 us, 10 % of tcp_ns).
 *   niql_remote_measure_choose: the verdict on two figures: NIQL_REMOTE_MEASURE_FD (TCP) only when
 *     ep_ns exceeds tcp_ns by more than the band, else NIQL_REMOTE_MEASURE_EP (the endpoint keeps
 *     ties). *why, if not NULL: NIQL_REMOTE_M_FASTER or NIQL_REMOTE_M_TIE, as in
 *     niql_remote_measure.why. The measure itself uses the same rule.
 *   niql_remote_two_way: one verdict for a channel that wakes both ways, from its two directions'
 *     figures. NIQL_REMOTE_TWO_WAY_WORSE ranks each transport by its worse direction (a round
 *     that waits for both wakes); NIQL_REMOTE_TWO_WAY_SUM by the sum, saturating (two wakes in
 *     turn). Then niql_remote_measure_choose. -EINVAL for another mode. */
#define NIQL_REMOTE_TWO_WAY_WORSE 0u
#define NIQL_REMOTE_TWO_WAY_SUM 1u
NIQL_API uint64_t
niql_remote_tie_band_ns(uint64_t tcp_ns);
NIQL_API int32_t
niql_remote_measure_choose(uint64_t ep_ns, uint64_t tcp_ns, int32_t *why);
NIQL_API int32_t
niql_remote_two_way(uint64_t ep_fwd_ns,
                    uint64_t tcp_fwd_ns,
                    uint64_t ep_back_ns,
                    uint64_t tcp_back_ns,
                    uint32_t mode,
                    int32_t *why);

/* The same measure with a NIQL TCP endpoint as its second leg, for a
 * pair that holds two endpoints to the same peer, an RDMA one (VERBS, say) and a TCP one, and no
 * socket of its own. The winner then carries the engine's frames, so the measure times exactly the
 * transport that will carry them.
 *
 * The protocol and the rule are as above: interleaved round trips (endpoint, TCP endpoint, ...),
 * the lower median wins, and the first endpoint keeps ties within max(10 us, 10 % of the TCP
 * endpoint's median round trip). What carries what:
 *   - The start, the TCP endpoint's probes and the verdict are ordinary messages on the TCP
 *     endpoint (within max_msg); the first endpoint's probes are ordinary messages on it.
 *   - Every reply goes back on the TCP endpoint's own connection, in the direction its role never
 *     uses (from the RECV end to the SEND end). Nothing else uses that direction, and the replies
 *     are common to both probes, so the medians differ by the two forward wakes alone.
 *   - The answering side waits for each probe in niql_remote_recv on that probe's endpoint, as its
 *     receiving thread does (parked as its domain parks).
 * After a call returns 0 on both sides, nothing of the measure is left on either endpoint, in
 * either direction, and the winner can carry the engine's frames at once; the caller closes the
 * loser. A pinned pair (niql_pair_choice.tcp_pin 1) opens its TCP endpoints with bind_device, so
 * the measure times the pinned path. After a failed call (a status < 0), neither endpoint's stream
 * position is known: the caller does not reuse either for framed data. Its out[] is as above,
 * with choice NIQL_REMOTE_MEASURE_EP or _EP2, failed _EP or _EP2, fd_ns and its bounds the TCP
 * endpoint's, and leg NIQL_REMOTE_MEASURE_LEG_TCP. */

/* The timing side: n pairs, all at once. eps[i] has the SEND role; tcp_eps[i], another endpoint to
 * the same peer, is a TCP endpoint with the SEND role alone, whose peer has the RECV role alone.
 * out[i].size must be sizeof(niql_remote_measure). 0 when every pair has its verdict, else the
 * number of pairs without one (each pair's status says why; an endpoint not connected is its
 * side's failure); -EINVAL for bad arguments, a connected tcp_eps[i] that is not TCP among them. */
NIQL_API int32_t
niql_remote_measure_time2(niql_remote *const *eps,
                          niql_remote *const *tcp_eps,
                          uint32_t n,
                          const niql_remote_measure_opts *opts,
                          niql_remote_measure *out);
/* The answering side of one pair: ep has the RECV role; tcp_ep, another endpoint to the same peer,
 * is a TCP endpoint with the RECV role alone, whose peer has the SEND role alone. 0 with the
 * verdict in *out, or -errno (out->status too); -EINVAL for bad arguments. */
NIQL_API int32_t
niql_remote_measure_answer2(niql_remote *ep,
                            niql_remote *tcp_ep,
                            uint64_t deadline_ns,
                            niql_remote_measure *out);

/* ============================================================== wake group
 * A leader's wake of every follower in one call, across tiers: the node tier's
 * futex words (in each engine's own layout, so engines keep their own waits) and the remote tier's
 * NIQL endpoints, plus an engine's own connected stream sockets. Setup is not the group's: which
 * transport, card and addresses a pair uses is decided when its endpoints are opened and connected
 * (niql_remote_topology's rule, niql_remote_path_rules' screen), and the group sends on them.
 *
 * Nothing in a group call waits (on Linux). VERBS posts never sleep (a full send queue is -EAGAIN);
 * TCP endpoints and sockets get one MSG_DONTWAIT send each, and a frame the kernel took only in
 * part is reported torn (a positive result) for the caller to finish outside the call; futex wakes
 * never block. The group's lock is held only by calls that never wait, so a contended call waits
 * for at most one of them. A socket's flags are never changed: they are shared with every dup of
 * it. On Linux MSG_DONTWAIT keeps each send from blocking whatever the flags; Darwin, a test
 * backend, ignores it on a blocking socket whose buffer is full, so give the group non-blocking
 * sockets there. A NIQL TCP endpoint's socket is blocking, so on Darwin its group send can block on
 * a full buffer.
 *
 * Threads: send and close serialize on the group's lock, so they may come from any
 * threads. While the group is open, nothing else may use its endpoints' send side. After
 * niql_wake_group_close returns, no group call touches the members (a later call returns -EPIPE),
 * and the caller may close the endpoints (niql_remote_close_ordered) and sockets. The group never
 * closes them. Free the group only once no thread is in a group call or can still start one.
 *
 * Node words. Publisher (a group call): store or add the value (seq_cst), then load the waiter
 * count (seq_cst); FUTEX_WAKE all only if it is not 0. A waiter must announce itself and re-check
 * in that order: increment the count (seq_cst), load the word (seq_cst), and FUTEX_WAIT on the
 * value it loaded only if that is still the old value; decrement after. Then either the waiter sees
 * the new value, or the publisher sees the waiter (tests/c/litmus_sb.c, variants wake-store and
 * wake-add).
 */
#define NIQL_WAKE_STORE 0x1u /* the word gets the value */
#define NIQL_WAKE_ADD 0x2u /* the value is added to the word (a sequence) */
#define NIQL_WAKE_PRIVATE 0x4u /* a process-private futex */

typedef struct niql_wake_word {
    uint32_t *word; /* the futex word: 4-byte aligned, shared or private memory */
    uint32_t *waiters; /* its count of announced waiters; NULL: always wake */
    uint32_t flags; /* NIQL_WAKE_STORE or NIQL_WAKE_ADD, optionally | NIQL_WAKE_PRIVATE */
    uint32_t reserved; /* 0 */
} niql_wake_word;

typedef struct niql_wake_group_opts {
    uint32_t size; /* sizeof(niql_wake_group_opts) */
    uint32_t flags; /* 0 */
    uint32_t n_eps, n_fds, n_words;
    uint32_t reserved; /* 0 */
    niql_remote *const *eps; /* connected endpoints with SEND, VERBS or TCP */
    const int *fds; /* the engine's own connected stream sockets */
    const niql_wake_word *words; /* node-tier words */
} niql_wake_group_opts;

typedef struct niql_wake_group niql_wake_group;

/* Copies the arrays; the endpoints, sockets and words must outlive the group. It holds no other
 * state: each niql_wake_group_send sends to every member. 0; -EINVAL (bad opts, an array NULL with
 * its count > 0, an endpoint listed twice, a word without exactly one of STORE and ADD, or with a
 * bit it does not know); -ENOTCONN (an endpoint not connected); -EOPNOTSUPP (an endpoint without
 * SEND, or whose peer posts no receives); -ENOMEM. */
NIQL_API int32_t
niql_wake_group_create(const niql_wake_group_opts *opts, niql_wake_group **out);
/* One endpoint's send that never waits, the send a wake group call
 * makes to each of its endpoints (below), for a caller that sends to one endpoint at a time and
 * must not wait in it (a thread that holds a lock, say). VERBS: an inline post; TCP: one
 * MSG_DONTWAIT send of the whole frame. Results, as the group's for an endpoint: 0 sent; > 0 torn
 * (TCP: bytes written; the endpoint keeps the rest, and niql_remote_send_complete sends it, while
 * every later frame waits behind it); -EAGAIN nothing sent (the VERBS send queue full, the socket
 * buffer full, or a torn frame still pending): send it with niql_remote_send, which may wait (or
 * niql_remote_send_by, until a deadline); or
 * niql_remote_send's errors (the endpoint failed: its failure; -ENOTCONN, -EMSGSIZE, -EINVAL).
 * -EOPNOTSUPP, the endpoint untouched: no SEND role, or a SEND-only peer. On Darwin a TCP
 * endpoint's blocking socket can still block it on a full buffer (see the wake group above). */
NIQL_API int64_t
niql_remote_send_nowait(niql_remote *ep, const void *buf, uint32_t len);
/* A wake with a payload, to every member, in this order:
 *   1. the endpoints: VERBS ones in one niql_remote_send_batch, then each TCP one with one
 *      MSG_DONTWAIT send (endpoint i gets bufs[i], lens[i], at most its peer's max_msg; each is
 *      niql_remote_send_nowait's send, with its results);
 *   2. the sockets: one MSG_DONTWAIT send each (socket j gets bufs[n_eps + j], lens[n_eps + j]);
 *   3. the words: value stored or added, then woken only if a waiter is announced.
 * The remote tier goes first: its wake has the longest path, so it overlaps the node tier's.
 * Every member is tried whatever an earlier one returned.
 * results (n_eps + n_fds + n_words entries, in that order; NULL: not reported):
 *   endpoint: 0 sent; > 0 torn (TCP: bytes written; niql_remote_send_complete sends the rest);
 *             -EAGAIN nothing sent (VERBS send queue full, socket buffer full, or a torn frame
 *             still pending): send it on your own path; or niql_remote_send's errors;
 *   socket:   0 sent whole; > 0 torn: bytes written, the caller writes the rest before any other
 *             frame on that socket; -EAGAIN nothing written; -errno;
 *   word:     1 woken, 0 no waiter announced, -errno.
 * Returns how many members did not take their frame whole (failed, torn or -EAGAIN), -EPIPE once
 * closed (nothing done), or -EINVAL (bufs or lens NULL with members to send to). */
NIQL_API int32_t
niql_wake_group_send(niql_wake_group *g,
                     const void *const *bufs,
                     const uint32_t *lens,
                     uint32_t value,
                     int64_t *results);
/* No group call runs after this returns: one in progress finishes first, later ones return
 * -EPIPE. The members are untouched (the caller closes them). 0. */
NIQL_API int32_t
niql_wake_group_close(niql_wake_group *g);
/* Closes the group if needed, then frees it, its lock included: no call may be in progress or start
 * afterwards (stop or join the threads that call it first). */
NIQL_API void
niql_wake_group_free(niql_wake_group *g);

/* ============================================================== per-pair selector
 * One place that decides how a source thread wakes or messages a
 * destination thread, from what each side knows about itself:
 *   1. Each endpoint describes itself once (niql_endpoint_describe): its node, process, allowed
 *      CPUs and the packages, cores and NUMA nodes they span, its idle-state table, its ISA and
 *      kernel capabilities, and its GPU's card under the rule in force, with that card's address,
 *      VRF, address screen and the CPUs its completion vectors interrupt.
 *   2. The engine carries the descriptors over its own bootstrap, as bytes. They hold no secret.
 *   3. niql_pair_select, a pure function of two descriptors and the caller's options, gives the
 *      pair's guaranteed tier, the transports that pass every safety filter, the static choice and
 *      the fallback order, whether a measure decides between two safe transports, the
 *      destination's park CPU, memory-node advice and slice bounds, and the reasons.
 *   4. Where it says to measure, the engine times the two transports (niql_remote_measure_time
 *      and _answer_n against its own socket, or niql_remote_measure_time2 and
 *      _answer2 against a TCP endpoint), with the choice's measure_gap_ns, and folds
 *      the verdict in (niql_pair_settle).
 *   5. niql_pair_describe gives the pair's one log line.
 * It recommends. It never changes a thread's affinity, opens a connection or sends anything; a
 * pair is proven only by the engine's own connect and hello.
 *
 * Tiers are guaranteed by placement, never by the CPU a thread happened to run on:
 *   T0 the same thread and T5 a GPU's completion: declared by the caller (niql_pair_opts.tier);
 *   T1 the same process (the same PID, start time and PID namespace, each known); T2 both allowed
 *   masks inside one physical core; T3 inside one package;
 *   T4 the same node otherwise; T6 another node with the same non-zero rack id; T7 another node in
 *   another or an unknown rack. Correctness never depends on a tier.
 *
 * Safety filters run before any choice. A remote pair may use RDMA only when both sides' cards
 * passed the card rule (niql_remote_topology) and share a link layer; TCP only on the same cards,
 * when both cards' addresses pass the path screen (niql_remote_path_check under the same rule):
 * one card verdict for both transports. Without such cards the pair stays on the engine's stock
 * path; TCP on the front end is a candidate only with the operator's opt-in
 * (NIQL_PAIR_F_FRONT_END), and the engine still screens that address.
 *
 * The engine opens its transport on the descriptor's card: niql_remote_domain_opts.device =
 * card.device, .port = card.port and .local_ip = card.ipv4 (RoCE then takes that address's GID),
 * not NIQL_REMOTE_F_FABRIC. The domain's own fabric pick knows no allowed CPUs, so it skips
 * describe's tie-break (card.tie_break 1 names a later card of the tier than that pick would);
 * opened this way, the domain reports no fabric tier or reason: they are the descriptor's card's.
 */
#define NIQL_PAIR_CPU_WORDS 16 /* CPU bitmaps: 1024 CPUs */

/* Tiers (niql_pair_choice.tier, niql_pair_opts.tier). */
enum {
    NIQL_PAIR_T0 = 0, /* the same thread (declared) */
    NIQL_PAIR_T1 = 1, /* the same process */
    NIQL_PAIR_T2 = 2, /* both allowed masks inside one physical core */
    NIQL_PAIR_T3 = 3, /* inside one package (socket) */
    NIQL_PAIR_T4 = 4, /* the same node, not inside one package */
    NIQL_PAIR_T5 = 5, /* a GPU's completion to a CPU thread (declared) */
    NIQL_PAIR_T6 = 6, /* another node, the same non-zero rack id */
    NIQL_PAIR_T7 = 7, /* another node, another or unknown rack */
};

/* Transports (niql_pair_choice.transport, .fallback; bits of .candidates). */
enum {
    NIQL_PAIR_STOCK = 0, /* the engine's own stock path, always the last fallback */
    NIQL_PAIR_LOCAL = 1, /* T1-T5: the tier's mechanism, chosen by data (the engine's or NIQL's) */
    NIQL_PAIR_RDMA = 2, /* NIQL endpoints on both sides' cards */
    NIQL_PAIR_TCP = 3, /* TCP on both sides' card addresses */
    NIQL_PAIR_FRONT_END = 4, /* TCP on the front end: only with NIQL_PAIR_F_FRONT_END */
    NIQL_PAIR_DIRECT = 5, /* T0: a direct call, no hand-off */
};

/* niql_endpoint_desc.caps: one table per process, filled once (niql_caps). */
#define NIQL_CAP_LSE 0x01u /* aarch64 single-instruction atomics (HWCAP_ATOMICS) */
#define NIQL_CAP_LRCPC 0x02u /* aarch64 RCpc loads (HWCAP_LRCPC) */
#define NIQL_CAP_WFXT 0x04u /* aarch64 WFET and WFIT (HWCAP2_WFXT) */
#define NIQL_CAP_FUTEX_WAITV 0x08u /* futex_waitv */
#define NIQL_CAP_BINDTODEVICE 0x10u /* SO_BINDTODEVICE without privilege (Linux 5.7 and later) */

/* The card an endpoint's GPU would use, summarized for the peer and the log. */
typedef struct niql_pair_card {
    char device[64]; /* "" none */
    char netdev[32]; /* the netdev that holds ipv4, "" none */
    char ipv4[16]; /* a socket's address on this card: IPoIB's, or the RoCE v2 GID's; "" none */
    char vrf[32]; /* that netdev's L3 master, "" none */
    int32_t port;
    int32_t tier; /* for the endpoint: 1 its GPU's card, 2 a card on its NUMA node, 0 none */
    int32_t why; /* tier 0: NIQL_REMOTE_X_* (the topology's) */
    int32_t link_layer; /* 1 InfiniBand, 2 Ethernet, 0 unknown */
    uint32_t rule; /* the card rule applied: NIQL_REMOTE_RULE_EVIDENCE or _STORAGE */
    uint32_t screen; /* NIQL_REMOTE_CF_* that ipv4's path meets under the rule, 0 clean */
    int32_t nvectors; /* completion vectors found; -errno when they could not be read */
    int32_t affine; /* 1: a vector's CPU is in the endpoint's allowed CPUs, 0 none, -1 unknown */
    int32_t tie_break; /* 1: chosen over an earlier card of its tier, for its affine vectors */
    /* The CPU an unpinned receiver of this endpoint
     * parks on (PARK_ON_IRQ_CPU), plus 1, by the domain's own rule with the described thread's
     * allowed CPUs and its process's pid; 0 none or unknown. */
    int32_t park_cpu_plus1;
    uint64_t vector_cpus[NIQL_PAIR_CPU_WORDS]; /* CPUs its completion vectors' IRQs target */
} niql_pair_card;

/* The card's socket facts, for the TCP pin (niql_remote_topo_opts.pin). Read at describe,
 * without privilege: interface addresses, /proc/net/route, /proc/sys/net/ipv4/conf and sysfs. */
typedef struct niql_pair_pin {
    uint32_t wanted; /* 1: the pin auto when this end described itself, 0 off */
    int32_t bind_ok; /* 1: SO_BINDTODEVICE on the card's netdev succeeded (a probe socket); 0 it
                        was refused (privilege, seccomp, no such device); -1 not tried */
    int32_t holders; /* interfaces holding the card's IPv4: 1 its netdev alone; 0 not its netdev;
                        2 or more ambiguous; -1 unknown */
    int32_t prefix_len; /* the address's prefix length on its netdev, -1 unknown */
    int32_t route_first; /* 1: the main table's first route for that subnet (lowest metric, then
                            the first listed, as the kernel takes it) leaves by the card's netdev;
                            0: another netdev's (route_dev); -1 no such route, or unknown */
    int32_t rp_filter; /* the netdev's effective reverse-path filter (the larger of conf/all and
                          its own): 0 off, 1 strict, 2 loose; -1 unknown */
    int32_t arp_ok; /* gate d. 1 holds: each other local port that holds an address in the
                       subnet sits on another L2 (InfiniBand: another subnet prefix) or has
                       effective arp_ignore 1 or more. 0 fails: one on the card's InfiniBand subnet
                       without it can answer ARP for the card's address (arp_dev). -1 unknown: one
                       whose L2 cannot be read (Ethernet, RoCE) has arp_ignore 0 or unreadable
                       (arp_dev), or the subnet is unknown. 0 wins over -1. */
    uint32_t reserved;
    char route_dev[32]; /* route_first 0: the netdev the subnet's first route leaves by */
    char arp_dev[32]; /* arp_ok 0: the port that can answer; -1: the first that may ("" none) */
} niql_pair_pin;

/* One endpoint as it describes itself. Versioned by size: niql_pair_select takes a descriptor of
 * at least its own size and reads only its own fields; a shorter one is refused (-EINVAL). */
typedef struct niql_endpoint_desc {
    uint32_t size; /* sizeof(niql_endpoint_desc) */
    uint32_t caps; /* NIQL_CAP_* */
    uint8_t node_id[32]; /* the boot id (16 B), then the IPC and network namespace inodes */
    uint64_t pid;
    uint64_t start_time; /* clock ticks since boot (the process's start time in /proc), 0 unknown */
    uint64_t allowed_cpus[NIQL_PAIR_CPU_WORDS]; /* the thread's affinity, inside its cpuset */
    uint64_t packages; /* the packages the allowed CPUs span (bit per id below 64) */
    uint64_t numa; /* the NUMA nodes they span */
    int32_t core; /* the physical core every allowed CPU lies in, -1 several or unknown */
    int32_t cpu_now; /* where the describing thread ran, -1 unknown */
    int32_t node_now;
    uint32_t idle_residency_us; /* the deepest idle state every allowed CPU has: its target
                                   residency (the smallest of theirs), 0 unknown */
    uint32_t idle_exit_us; /* ... its exit latency (the largest), 0 unknown */
    uint32_t pid_ns; /* its PID namespace (the inode of /proc/self/ns/pid), 0 unknown (rc8.25;
                        reserved and 0 before) */
    char host[64]; /* the short host name, for logs only */
    char gpu_pci[32]; /* the GPU it serves, "" none */
    uint8_t rack_id[16]; /* the caller's rack id (an NVLink clique, a topology segment), zeros
                            unknown */
    niql_pair_card card; /* its GPU's card under the rule in force */
    niql_pair_pin pin; /* the card's socket facts */
} niql_endpoint_desc;

/* Describe the calling thread's endpoint. opts as niql_remote_topology's (gpu_pci, devices,
 * job_devices, rule, sys_root; cpu and numa are ignored: the allowed CPUs decide). rack_id: 16
 * bytes from the caller, NULL unknown. Within a tier, a card whose completion vectors reach the
 * allowed CPUs comes before one whose vectors do not; then name order, as the topology's rule.
 * With a sys_root (tests: a fake tree), the allowed CPUs come from <sys_root>/niql-affinity (a CPU
 * list) when it exists, the host name from <sys_root>/niql-hostname and the capabilities from
 * <sys_root>/niql-caps (hex) when they exist. 0, or -EINVAL; a field that cannot be read is left
 * unknown. */
NIQL_API int32_t
niql_endpoint_describe(const niql_remote_topo_opts *opts,
                       const uint8_t *rack_id,
                       niql_endpoint_desc *out);

/* The slice bounds (niql_slice_policy, niql_slice_policy_from) are in niql.h. */

/* niql_pair_opts.flags */
#define NIQL_PAIR_F_FRONT_END 0x01u /* the operator's front-end TCP opt-in */
#define NIQL_PAIR_F_POLLS 0x02u /* the destination waits in its own poll loop: never pinned */
#define NIQL_PAIR_F_NO_MEASURE 0x04u /* the static order decides between safe transports */

/* niql_pair_opts.request: a strict request fails (-ENOENT) rather than bypass a filter. A strict
 * TCP request also takes the front end where NIQL_PAIR_F_FRONT_END allows it. An RDMA or TCP
 * request concerns a remote pair (T6, T7): a pair on one node keeps its local mechanism (T0: the
 * direct call). A STOCK request applies to every pair. */
#define NIQL_PAIR_REQ_AUTO 0u
#define NIQL_PAIR_REQ_RDMA 1u
#define NIQL_PAIR_REQ_TCP 2u
#define NIQL_PAIR_REQ_STOCK 3u

typedef struct niql_pair_opts {
    uint32_t size; /* sizeof(niql_pair_opts) */
    uint32_t flags; /* NIQL_PAIR_F_* */
    int32_t tier; /* -1: from the descriptors; NIQL_PAIR_T0 or _T5: declared */
    uint32_t request; /* NIQL_PAIR_REQ_* */
} niql_pair_opts;

typedef struct niql_pair_choice {
    uint32_t size; /* set by the caller: sizeof(niql_pair_choice) */
    int32_t tier; /* NIQL_PAIR_T* */
    int32_t transport; /* NIQL_PAIR_* */
    int32_t fallback; /* the next transport in the fallback order */
    uint32_t candidates; /* bit (1 << NIQL_PAIR_*) per transport that passed every filter */
    int32_t measure; /* 1: RDMA and TCP are both safe; time them, then niql_pair_settle */
    int32_t settled; /* 0 the static order, 1 a measure, -1 a measure without a verdict */
    int32_t park_cpu; /* RDMA: the destination's park CPU (a vector CPU in its mask), -1 none;
                         its descriptor's card.park_cpu_plus1 when set (the domain's own
                         pick), else the lowest vector CPU in its mask */
    int32_t mem_node; /* T2-T4: the node for a shared ring and its words, -1 first touch */
    int32_t same_rack; /* remote: 1 the same rack id, 0 another, -1 unknown */
    niql_slice_policy slices; /* the destination's bounds */
    niql_remote_measure measured; /* the verdict niql_pair_settle took, size 0 none */
    char src_host[64];
    char dst_host[64];
    niql_pair_card src_card;
    niql_pair_card dst_card;
    char excluded[256]; /* what the filters removed, and why, "" none */
    char reason[192]; /* why this transport */
    /* The TCP pin, for TCP on the cards (a candidate, or the
     * choice). Gates, at both ends: a, bind_ok; b, one subnet (each address inside the other's
     * prefix), the address on its netdev alone; c, rp_filter 0 or 2, or the card's route first for
     * its subnet (unknown counts as strict); d, arp_ok. A VRF card is pinned by its VRF already:
     * its end needs no bind_device, and counts as passing. */
    int32_t tcp_pin; /* 1 pinned: each end opens with its *_bind and NIQL_REMOTE_EP_PIN; 0 off (an
                        end's pin is off, or TCP on the cards is no candidate); -1 declined (why,
                        end) */
    int32_t tcp_pin_why; /* NIQL_PAIR_PIN_* */
    int32_t tcp_pin_end; /* the end the reason names: 1 the source, 2 the destination, 0 both */
    int32_t tcp_off_card; /* 1: unpinned, and an end's card netdev is not its subnet's first route,
                             so that end's TCP leaves by another port: worth an INFO line where
                             the pair's transport is TCP (after niql_pair_settle), not otherwise */
    char src_bind[32]; /* tcp_pin 1: the source's niql_remote_ep_opts.bind_device ("" a VRF card,
                          which takes part through NIQL_REMOTE_EP_PIN) */
    char dst_bind[32]; /* ... the destination's */
    char tcp_pin_note[192]; /* the verdict in words, for the pair line ("" none) */
    /* Where measure is 1, the gap_ns for the pair's measure
     * (niql_remote_measure_opts), so that the destination's CPUs idle before each probe as deeply
     * as between real wakes. Between real wakes they reach their deepest enabled idle state; a
     * cpuidle governor takes it when it predicts the idle to outlast the state's target residency
     * R, and steady probes G apart lead it to predict about G. So the gap is 2R (R the
     * destination's idle_residency_us): the prediction stays above R even when it falls short by
     * half, as it can while the governor's history of shorter idles settles. At least
     * NIQL_REMOTE_MEASURE_GAP_NS, also when R is unknown (no idle-state table: no deeper state to
     * reach, or none NIQL can read), and at most NIQL_REMOTE_MEASURE_MAX_GAP_NS, which keeps a call
     * of 8 rounds under 2 s. 0 where measure is 0. */
    uint64_t measure_gap_ns;
} niql_pair_choice;

/* Why a TCP pin was not taken (niql_pair_choice.tcp_pin_why, niql_remote_info.tcp_pin_why). */
enum {
    NIQL_PAIR_PIN_OK = 0, /* pinned */
    NIQL_PAIR_PIN_OFF = 1, /* the pin is off at that end (opts.pin) */
    NIQL_PAIR_PIN_NO_TCP = 2, /* TCP on the cards is no candidate for the pair */
    NIQL_PAIR_PIN_NO_BIND = 4, /* gate a: SO_BINDTODEVICE refused or not tried there */
    NIQL_PAIR_PIN_AMBIGUOUS = 5, /* the card's address is not on its netdev alone */
    NIQL_PAIR_PIN_SUBNET = 6, /* gate b: the two card addresses are not in one subnet */
    NIQL_PAIR_PIN_RP_FILTER =
        7, /* gate c: strict or unknown rp_filter, another port's route first */
    NIQL_PAIR_PIN_ARP = 8, /* gate d: another local port may answer ARP for the card's address */
    NIQL_PAIR_PIN_EPERM = 9, /* setup: the bind was refused after all (the endpoint fell back) */
    NIQL_PAIR_PIN_CONNECT = 10, /* setup: the pinned connect did not complete (fell back) */
    NIQL_PAIR_PIN_PEER = 11, /* setup: the peer took the unpinned path: a dialer found no pinned
                                listener; a receiver was dialed on its plain one */
};

NIQL_API const char *
niql_pair_pin_why_name(int32_t why);

/* Choose for the pair src -> dst (dst waits). Pure: reads only its arguments. 0; -ENOENT when a
 * strict request has no safe transport (transport is then NIQL_PAIR_STOCK and reason says why);
 * -EINVAL for bad arguments. */
NIQL_API int32_t
niql_pair_select(const niql_endpoint_desc *src,
                 const niql_endpoint_desc *dst,
                 const niql_pair_opts *opts,
                 niql_pair_choice *out);
/* Fold a measure's verdict into a choice that asked for one (choice->measure 1): the endpoint
 * (VERBS) is RDMA, the second leg (the caller's socket, or a TCP endpoint) TCP; the loser becomes
 * the fallback. A measure without a verdict keeps the static order (settled -1). 0; -EINVAL when
 * the choice asked for no measure or the endpoint was not VERBS. */
NIQL_API int32_t
niql_pair_settle(niql_pair_choice *choice, const niql_remote_measure *measured);
/* The pair's one log line: hosts, tier and rack, the transport and its card, address, VRF and park
 * CPU, how it was decided (with the measure's line), what the filters excluded, and the slice
 * bounds. The length it needs, like snprintf. */
NIQL_API int32_t
niql_pair_describe(const niql_pair_choice *choice, char *buf, size_t cap);
NIQL_API const char *
niql_pair_transport_name(int32_t transport);

/* The process's capability table (NIQL_CAP_*), filled once from the auxiliary vector and the
 * kernel, then only read. */
NIQL_API uint32_t
niql_caps(void);
/* The NUMA node that holds the page at addr (get_mempolicy with MPOL_F_NODE | MPOL_F_ADDR), to
 * read back where a shared ring or word landed: first touch is a preference, not a guarantee. The
 * node, or -errno (-ENOSYS off Linux; -EFAULT for an unmapped address). */
NIQL_API int32_t
niql_mem_node(const void *addr);
/* sizeof a public struct by name ("niql_remote_topo", "niql_pair_choice", ...), for bindings that
 * mirror it: allocate at least this. 0 for a name it does not know. */
NIQL_API size_t
niql_struct_size(const char *name);

#ifdef __cplusplus
}
#endif
#endif /* NIQL_REMOTE_H_ */
