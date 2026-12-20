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
 * niql_remote internals: the domain and endpoint structs, the blob, and the
 * backend entry points (niql_remote_verbs.c; TCP lives in niql_remote.c). The
 * VERBS backend is compiled in only when its headers exist
 * (NIQL_REMOTE_HAVE_VERBS) and loads libibverbs with dlopen at domain open, so
 * libniql never needs rdma-core at link or load time.
 */
#ifndef NIQL_REMOTE_INTERNAL_H_
#define NIQL_REMOTE_INTERNAL_H_

#include "niql_internal.h"
#include "niql_remote.h"

#include <errno.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>

#ifndef NIQL_REMOTE_HAVE_VERBS
#define NIQL_REMOTE_HAVE_VERBS 0
#endif

/* Test-only hook points of the receive wait (niql_test.h has the same
 * values): after the first check, after the arm, right before the sleep;
 * rc8.34.4: after a sleep that timed out at the caller's deadline, before the
 * last check. */
#define NIQL_HOOK_REMOTE_AFTER_CHECK 3
#define NIQL_HOOK_REMOTE_AFTER_ARM 4
#define NIQL_HOOK_REMOTE_BEFORE_SLEEP 5
#define NIQL_HOOK_REMOTE_AFTER_TIMEOUT 6

#define NIQLR_TOKEN_BYTES 32
#define NIQLR_MAX_MSG_LIMIT 65536u
#define NIQLR_MAX_VECTORS 1024
/* The immediate data of a flush marker (niql_remote_flush): a zero-length
 * SEND with immediate that receivers discard. Ordinary sends carry no
 * immediate data, so a marker cannot be mistaken for a message. */
#define NIQLR_FLUSH_IMM 0x31464351u /* "QCF1" */
/* The ordered close's goodbye (niql_remote_close_ordered); nothing follows it. */
#define NIQLR_BYE_IMM 0x31594351u /* "QCY1" */
#define NIQLR_ROLES (NIQL_REMOTE_ROLE_SEND | NIQL_REMOTE_ROLE_RECV | NIQL_REMOTE_ROLE_WAKE)

/* Probe result of one transport on one side. */
typedef struct niqlr_probe {
    int32_t reason; /* NIQL_REMOTE_R_* */
    int32_t err; /* errno detail, or 0 */
} niqlr_probe;

/* ---------------------------------------------------------------- the blob
 * Little-endian, fixed size. Every field is validated on decode; the blob
 * travels over the caller's trusted channel but is still parsed defensively.
 * Version 2: version 1's fields without the UCX ones. */
#define NIQLR_BLOB_MAGIC 0x31524351u /* "QCR1" */
#define NIQLR_BLOB_VERSION 2u
#define NIQLR_BLOB_HEADER 116u

typedef struct niqlr_blob {
    uint64_t id;
    uint32_t role, offers, wants, max_msg;
    /* VERBS */
    uint32_t qpn, psn;
    uint16_t lid;
    uint8_t link_layer, mtu, port, gid_valid;
    uint8_t gid[16];
    /* TCP (receiving side with a listener) */
    uint8_t family; /* 4, 6 or 0 (no listener) */
    uint16_t tcp_port;
    uint8_t addr[16];
    uint8_t token[NIQLR_TOKEN_BYTES];
    uint16_t pin_port; /* the pinned listener's port beside tcp_port, 0 none */
} niqlr_blob;

NIQL_HIDDEN size_t
niqlr_blob_size(const niqlr_blob *b);
NIQL_HIDDEN void
niqlr_blob_encode(const niqlr_blob *b, uint8_t *out);
NIQL_HIDDEN int
niqlr_blob_decode(const void *buf, size_t len, niqlr_blob *out);
/* The transport both sides pick from the two blobs (symmetric), 0 if none;
 * *why says why the better transports lost. */
NIQL_HIDDEN int
niqlr_choose(const niqlr_blob *a, const niqlr_blob *b, int *why);

/* ------------------------------------------------------------- the domain */
struct niqlr_verbs_dom;
struct niqlr_verbs_ep;

struct niql_remote_domain {
    niql_remote_domain_opts o; /* strings point into the buffers below */
    char device[64], local_ip[64], verbs_lib[256], sys_root[256];
    char gpu_pci[64], devices[512];
    int cpu; /* receiver CPU, -1 unknown */
    int cpu_numa; /* -1 unknown */
    int park_cpu; /* PARK_ON_IRQ_CPU: pin sleeps here, -1 none */
    uint32_t offers; /* transports this side can run (send or receive) */
    uint32_t wants; /* transports this side wants to receive on */
    niqlr_probe verbs, tcp;
    niql_remote_info info; /* the domain-level view */
    struct niqlr_verbs_dom *vd;
    int endpoints;
};

struct niql_remote {
    niql_remote_domain *d;
    uint32_t role;
    uint64_t id;
    uint32_t offers, wants; /* this endpoint's (may be narrower than the domain's) */
    uint32_t max_msg; /* this side's limit */
    uint32_t send_max; /* the peer's limit once connected */
    int transport; /* chosen, 0 before connect */
    int connected; /* 0, 1, -1 failed */
    int failure; /* -errno */
    int chosen_reason;
    int watch_fd;
    uint32_t peer_role; /* The peer's role, from its blob at connect */
    uint64_t live_idle, live_gap, live_next; /* Liveness (ns): idle_ns (0 off), the gap
                                                before the next marker, and when it is due */
    /* TCP: the rest of a frame a group send left torn, [whead, wlen) of wtail. */
    uint8_t *wtail;
    uint32_t whead, wlen;
    niql_remote_stats st;
    /* VERBS */
    struct niqlr_verbs_ep *ve;
    /* TCP */
    int lfd, fd;
    uint8_t family;
    uint16_t lport;
    uint8_t laddr[16];
    uint8_t token[NIQLR_TOKEN_BYTES];
    uint8_t *rbuf; /* stream reassembly: [rhead, rtail) unread */
    uint32_t rhead, rtail, rcap;
    /* The TCP pin (niql_remote_open_ep's bind_device, "" none); the pinned listener
     * beside the plain one (-1 none), and what the connection took (niql_remote_info.tcp_pin). */
    char bind_dev[32];
    int plfd;
    uint16_t plport;
    /* NIQL_REMOTE_EP_PIN without a bind_device: a VRF end that takes part in the pin; and, at a
     * receiver, its listener in the VRF is its pinned one (the blob's pinned port). */
    int pin_vrf, pin_on_plain;
    int32_t tcp_pin, tcp_pin_why;
    char tcp_dev[32];
    int pin_strict; /* NIQL_REMOTE_EP_PIN_STRICT: never dial the plain listener (rc8.26.3) */
    /* Liveness (rc8.30): when the schedule last restarted at its idle gap (a received message, or
     * niql_remote_set_liveness); a marker posted before it keeps that schedule when acknowledged */
    uint64_t live_restart;
};

/* An end that may send data: the SEND role here, and a peer that posts receives. A SEND-only peer
 * has none, so on VERBS a post would retry receiver-not-ready without end (rc8.26.3). */
static inline int
niqlr_sends(const niql_remote *ep) {
    return (ep->role & NIQL_REMOTE_ROLE_SEND) && (ep->peer_role & NIQL_REMOTE_ROLE_RECV);
}

/* rc8.34.4 (CodeRabbit on #21362, F5): one clause of a text built in buf (cap bytes) at *n, its
 * logical length: *n grows by what the whole clause takes, as snprintf counts it, while the write
 * stops at the buffer's end, NUL-terminated, and no pointer past buf + cap is formed (rc8.34.3's
 * appends formed buf + n after a cut clause). A NULL buf (cap 0) only counts. */
static inline void __attribute__((format(printf, 4, 5)))
niqlr_appendf(char *buf, size_t cap, size_t *n, const char *fmt, ...) {
    char *at = buf && *n < cap ? buf + *n : NULL;
    va_list ap;
    va_start(ap, fmt);
    const int w = vsnprintf(at, at ? cap - *n : 0, fmt, ap);
    va_end(ap);
    *n += w > 0 ? (size_t)w : 0;
}

/* ------------------------------------------------------- sysfs and procfs */
/* All paths are prefixed with the domain's sys_root (tests: a fake tree). */
NIQL_HIDDEN int
niqlr_sys_read(const char *root, const char *path, char *buf, size_t cap);
NIQL_HIDDEN int
niqlr_sys_cpu_numa(const char *root, int cpu);
NIQL_HIDDEN int
niqlr_sys_dev_numa(const char *root, const char *dev);
/* Every device name under /sys/class/infiniband, sorted, in *out (allocated, empty for an empty
 * class; NULL when the class is absent or on an error; the caller frees it): the count, 0 when the
 * class is absent, or -errno (-ENOMEM, or the listing's).
 * rc8.32: every device is listed; rc8.31 stopped at its caller's 256 (the team's LB, 64) in
 * directory order and said nothing, so a host with more (SR-IOV's virtual functions) could miss the
 * card it should choose. */
NIQL_HIDDEN int
niqlr_sys_devices(const char *root, char (**out)[64]);
/* Port state: 1 ACTIVE, 0 not, -errno (rc8.34's re-review, entry 100: -ENOMEM also where its link
 * layer could not be read for want of memory). *link: 1 IB, 2 Ethernet, 0 unknown. */
NIQL_HIDDEN int
niqlr_sys_port_active(const char *root, const char *dev, int port, int *link);
/* Number of ports listed under the device, or -errno. */
NIQL_HIDDEN int
niqlr_sys_ports(const char *root, const char *dev);

/* rc8.34: the errnos of a device's ports listing or a port's state read that mean "not there", the
 * same at every reader (the domain's pick, the topology, the team's far card): ENOENT and ENOTDIR
 * (no ports directory, a gap in the port numbers) and ENODEV (kernfs's answer for a device being
 * unregistered). Any other error is a failed scan. */
static inline int
niqlr_sys_absent(int r) {
    return r == -ENOENT || r == -ENOTDIR || r == -ENODEV;
}

/* RoCE v2 GID index whose IPv4-mapped (or IPv6) address equals local_ip; with
 * local_ip NULL, the first RoCE v2 IPv4 GID. -ENOENT when none. rc8.34.7 (#21362 CodeRabbit
 * 4986737122): where none matched, the first read that failed for a cause other than absence (a
 * GID, or the type of one that would have matched) is returned instead, -errno: the table was not
 * read whole, so "none" is unknown (rc8.34.6: -ENOENT). A match still wins. */
NIQL_HIDDEN int
niqlr_sys_find_gid(const char *root, const char *dev, int port, const char *local_ip);
/* Completion vector k -> (IRQ, single affine CPU or -1), from msi_irqs,
 * /sys/kernel/irq/N/actions ("mlx5_compK") and /proc/irq/N/effective_affinity_list
 * (or smp_affinity_list). Returns the highest k + 1 found, 0 when the names
 * are not recognized, or -errno. */
NIQL_HIDDEN int
niqlr_sys_vectors(const char *root, const char *dev, int *irq, int *cpu, int max);
/* The NUMA node shared by every CPU in the calling thread's affinity, or -1. */
NIQL_HIDDEN int
niqlr_sys_allowed_numa(const char *root);
/* Pick a vector whose IRQ CPU is in the calling thread's affinity and on
 * `numa` (-1: any), spread by pid. Returns the vector or -ENOENT; *cpu gets
 * its CPU. irq/cpus: niqlr_sys_vectors' tables of n entries. */
NIQL_HIDDEN int
niqlr_sys_park_vector(const char *root, const int *cpus, int n, int numa, int *cpu);
/* The one park rule, for the domain (above, with its thread's affinity and its pid) and for
 * niql_endpoint_describe (with the described thread's allowed CPUs and its process's pid): the
 * vectors whose CPU is in `allowed` (words x 64 bits) and on `numa` (-1: any), in vector order;
 * the (pid % count)-th. Returns the vector or -ENOENT; *cpu gets its CPU. */
NIQL_HIDDEN int
niqlr_sys_park_pick(const char *root,
                    const int *cpus,
                    int n,
                    int numa,
                    const uint64_t *allowed,
                    int words,
                    unsigned pid,
                    int *cpu);
/* The calling thread's single CPU (affinity of exactly one CPU), else -1. */
NIQL_HIDDEN int
niqlr_sys_pinned_cpu(void);
/* The VRF (on hosts that keep a rail's address in a per-plane VRF) of the netdevs that hold addr
 * (family 4 or 6), when every one of them is in a VRF: 0 with the first holder by name and its VRF;
 * -ENOTUNIQ (rc8.34.5, CodeRabbit 6405530601 O6) when two of them are in different VRFs, each read:
 * which one a caller screened is not the address's to say (rc8.34 took the first by name's), both
 * names ""; -ENOENT when none holds addr, or one in no VRF does (the main local table has the
 * address); else -errno, unknown: the holders could not be
 * listed (getifaddrs), a holder's VRF could not be read (its master link, its sysfs directory,
 * or the kernel's answer for a kind), or -E2BIG when more than 64 netdevs hold addr and every one
 * kept is in a VRF (rc8.34.2: one past them may be in none); -ENOTSUP off Linux. The holders are
 * the host's (with a sys_root, <root>/niql-ifaddrs when it exists), an IPv4 label naming its netdev
 * ("dev:label"); the master links are read under root. A holder's VRF is the holder itself when it
 * is a VRF device, else its master when that is one: a netdev whose IFLA_INFO_KIND is "vrf"
 * (rtnetlink). rc8.34: rc8.33 took any master link (a bond's, a bridge's) of the first holder that
 * had one; after rc8.34's review it tells an unreadable master from none, resolves labels and
 * addresses on the VRF device, and takes the kind from the kernel. rc8.34's re-review (entry 48):
 * an unknown answer also names, in ifname and master, the first holder by name whose VRF was read,
 * or whose master link was read with a kind the kernel could not give (both "" when none was):
 * where a bind may try once the main table proves not to have the address. -ENOENT leaves both "",
 * and a capacity of 0 is -EINVAL. */
NIQL_HIDDEN int
niqlr_sys_addr_master(const char *root,
                      int family,
                      const uint8_t addr[16],
                      char *ifname,
                      size_t ifcap,
                      char *master,
                      size_t mcap);
/* rc8.34.5 (CodeRabbit 6405530601 O6): the VRF where RDMA device dev's port (1 or more) holds IPv4
 * addr, read from that card as the pair's card address reads it (its function's netdevs of that
 * port, or the bond one is in; rc8.34.7, and the netdevs the port's GID table names for addr, a
 * VLAN's among them): 1 with the holder in ifname and its VRF in master; 0 the holder is
 * in no VRF; -ENOENT the card holds no such address (or port < 1); -ENOTUNIQ the card's holders
 * are in two VRFs (or one in none); -E2BIG more than 64 netdevs hold addr and one of the card's is
 * not among those listed (rc8.34.8); else -errno unknown (both names ""); -ENOTSUP off Linux. */
NIQL_HIDDEN int
niqlr_sys_card_vrf(const char *root,
                   const char *dev,
                   int port,
                   const uint8_t addr[16],
                   char *ifname,
                   size_t ifcap,
                   char *master,
                   size_t mcap);
/* net.ipv{4,6}.ip_nonlocal_bind under root (family 4 or 6): 0 off, 1 on, -1 unknown. Off, a plain
 * bind that succeeds proves its address is in the main local table (NIQL sets no IP_FREEBIND or
 * IP_TRANSPARENT). */
NIQL_HIDDEN int
niqlr_sys_nonlocal_bind(const char *root, int family);
/* niql_remote_topology's work (t->size already checked); numa: the caller's node or -1. 0,
 * -ENOMEM, or (rc8.32) the -errno of a listing of the GPUs or the RDMA devices that failed.
 * rc8.34 (review entry 30): a device's ports listing or a port's state that could not be read
 * keeps that card, why NIQL_REMOTE_X_SCAN, never chosen; t->why is NIQL_REMOTE_X_SCAN when such a
 * card could have been the caller's choice, and *scan_err (NULL: not wanted) its -errno, else 0.
 * rc8.34's re-review (entry 59): scan_tier (NULL: not wanted; NIQL_REMOTE_TOPO_CARDS entries) gets,
 * for each card that could not be read, the tier it would have had for the caller (1 or 2), else 0,
 * for the pair's affinity tie-break (niqlr_topology); entry 71: and for each readable card whose
 * only fabric evidence is a pairing such a card would take, its own tier. Entries 84 and 91:
 * *nomem (NULL: not wanted) 1 when there is no choice for a storage check the scan could not finish
 * (storage-unchecked) and out of memory was its only cause, else 0; *scan_err is ENOMEM only where
 * every card that could not be read and could have been the choice failed for want of memory (one
 * whose own facts ran out of memory is such a card: entry 93). describe_card and the fabric pick
 * read those as resources; any other answer stands. Off Linux: no GPUs, no cards. */
NIQL_HIDDEN int
niqlr_sys_topology(const char *root,
                   int numa,
                   const char *gpu_pci,
                   const char *local_ip,
                   const char *devices,
                   const char *job_devices,
                   uint32_t rule,
                   niql_remote_topo *t,
                   int *scan_err,
                   int8_t *scan_tier,
                   int *nomem);
/* niql_remote_topology's work with the options checked as it checks them, and scan_tier, scan_err
 * and nomem as niqlr_sys_topology's (NULL: not wanted): rc8.34's re-review (entries 59, 84 and 88),
 * for describe_card. */
NIQL_HIDDEN int
niqlr_topology(const niql_remote_topo_opts *opts,
               niql_remote_topo *out,
               int8_t *scan_tier,
               int *scan_err,
               int *nomem);
/* niql_remote_path_rules' work for an IPv4 address (network order): the netdev that holds
 * it (the first by name), else the main table's route for it; its never rules in out->flags.
 * Under NIQL_REMOTE_RULE_STORAGE, the storage checks too (niql_remote_path_check). 0,
 * -ENODEV, -ENOSPC (a netdev name longer than out->netdev), -ENOMEM, the address list's -errno,
 * or -ENOTSUP off Linux. */
NIQL_HIDDEN int
niqlr_sys_path_check(const char *root, uint32_t ip, uint32_t rule, niql_remote_path *out);
/* niql_remote_netdev_rules' work: the netdev named name, judged by the code niqlr_sys_path_check
 * judges the device it finds with, into out (netdev, flags, why, reason). A netdev is one the host
 * has: it holds an address (the same list), a main-table route leaves through it, or
 * <root>/sys/class/net holds a directory by its name (not a file beside them, as bonding_masters).
 * 0, -ENODEV (none such, or a name no netdev can have), -ENOMEM, the address list's -errno, or
 * -ENOTSUP off Linux. */
NIQL_HIDDEN int
niqlr_sys_netdev_check(const char *root, const char *name, uint32_t rule, niql_remote_path *out);
/* niql_remote_egress_tcp's and _route's lookup (and the team's route screen): the kernel's route
 * for a TCP connection to dst (network order), with port (host order; 0: none), out of oif (an
 * interface index; 0: any) and, for a socket bound to one, from its source from (network order; 0:
 * none, so its source rules (ip rule from) apply): its source address in *src (network order; from
 * itself when the kernel names no other) and, when out_oif, the interface it leaves on in *out_oif
 * (0 unnamed). 0; 1 when the kernel cannot take the TCP route attributes (before Linux 4.17, and
 * off Linux); -errno: the kernel's answer (-ENETUNREACH: no route; -EINVAL: from is not this
 * host's), -EADDRNOTAVAIL (a route without a source address), -EPROTO, or the socket's. */
NIQL_HIDDEN int
niqlr_sys_route_tcp(uint32_t dst,
                    uint16_t port,
                    int oif,
                    uint32_t from,
                    uint32_t *src,
                    int *out_oif);
/* niql_remote_egress_route's lookup where the kernel cannot take the TCP route attributes: its
 * route to dst (network order) for any protocol, an RTM_GETROUTE with the destination and, for a
 * pinned end, oif (an interface index; 0: any), as a socket bound to that device is routed (with no
 * oif, the route a connected UDP socket's source follows), and from a bound source from (network
 * order; 0: none; rc8.32, #21362 I2), as niqlr_sys_route_tcp asks: the source in *src and the
 * interface it leaves on in *out_oif (0 unnamed). 0; 1 off Linux (no route lookup); -errno as
 * niqlr_sys_route_tcp. */
NIQL_HIDDEN int
niqlr_sys_route_any(uint32_t dst, int oif, uint32_t from, uint32_t *src, int *out_oif);
/* rc8.34.10 (#21362 CodeRabbit 6431548744): whether an IPv4 policy rule selects by source port
 * (ip rule sport: a range, or a port under a mask), which a TCP connection takes only at
 * connect, after niql_remote_egress_route's lookup: 0 none; 1 one; -errno where the rules could
 * not be read (the kernel's RTM_GETRULE dump, or the test's stand-in, niql_test_set_rule_dump).
 * 0 where the kernel has no IPv4 policy routing (the dump's -EOPNOTSUPP or -EAFNOSUPPORT), and 0
 * off Linux. */
NIQL_HIDDEN int
niqlr_sys_sport_ruled(void);
/* rc8.34.5 (fabric ports, piece 3): whether dst is reached from src out of netdev oif by a route of
 * this host's own: the kernel's exact-match lookup (RTM_F_FIB_MATCH) through oif, a unicast route
 * that is not a default one. 0; -ENETUNREACH none; or -errno (it could not be asked: -ENOTSUP off
 * Linux). *len: the route's prefix length, -1 none. Tier 3's per-peer proof (niql_team). */
NIQL_HIDDEN int
niqlr_sys_route_own(uint32_t src, int oif, uint32_t dst, int *len);
/* A netdev's interface index (/sys/class/net/<netdev>/ifindex under root), -1 unreadable (and off
 * Linux). */
NIQL_HIDDEN long
niqlr_sys_netdev_index(const char *root, const char *netdev);
/* The netdev under root whose ifindex is ifx, into name (cap bytes): 0, -ENOENT, -ENOSPC, -EINVAL,
 * or -ENOTSUP off Linux. */
NIQL_HIDDEN int
niqlr_sys_netdev_by_index(const char *root, long ifx, char *name, size_t cap);
/* The first IPv4 address (text; cap >= INET_ADDRSTRLEN) that netdev holds, read as the
 * storage rule reads interfaces (with a sys_root, <root>/niql-ifaddrs when it exists) but with no
 * cap on how many it searches (rc8.34.2), and the netdev's L3 master (its VRF; "" none), read as
 * the topology reads a GID's (rc8.34's re-review, entry 103). 0; 1 (entry 107) where its VRF could
 * not be read (its master link, or its kind for want of memory): the address given, master ""
 * unknown; -ENOENT when a whole search found no IPv4 address on netdev; -errno when the addresses
 * could not be read (getifaddrs' or the stand-in file's), or -E2BIG when the stand-in file is
 * longer than its read and netdev is not in it (rc8.34.2: none is unknown then); -EINVAL, -ENOSPC
 * or -ENOMEM; -ENOTSUP off Linux. */
NIQL_HIDDEN int
niqlr_sys_netdev_ipv4(const char *root,
                      const char *netdev,
                      char *ipv4,
                      size_t cap,
                      char *master,
                      size_t mcap);
/* Whether netdev, one of a card function's netdevs, is the socket device of the card's port: 1 when
 * its port (dev_port, or dev_id where dev_port is 0 or unreadable) is port - 1 or unknown, it is no
 * child (an IPoIB pkey interface: its iflink is not its ifindex) and no switchdev representor (its
 * phys_port_name names a VF or SF); else 0 (0 off Linux); or (rc8.34's re-review, entry 103) -errno
 * where its master link could not be read, the bond it may be in unknown. upper (cap bytes) gets
 * the bond it is enslaved to (a master with bonding/), "" none: another master (a bridge, a VRF) is
 * not followed, the netdev keeps its own address. */
NIQL_HIDDEN int
niqlr_sys_port_netdev(const char *root, const char *netdev, int port, char *upper, size_t cap);
/* rc8.31 (#23525 16): the netdevs of RDMA device dev's function, read as the topology reads them
 * for the rules (<root>/sys/class/infiniband/<dev>/device/net), into names: their count, at most
 * max; -ENOSPC when it has more (or a name too long to hold), so the list is not whole; the
 * directory's -errno when it can't be read; -ENOTSUP off Linux. NIQLR_CARD_NETDEVS is the rules'
 * cap. */
#define NIQLR_CARD_NETDEVS 64
NIQL_HIDDEN int
niqlr_sys_card_netdevs(const char *root, const char *dev, char (*names)[32], int max);
/* rc8.34.5 (fabric ports): NCCL's value of variable name, as NCCL reads it (its initEnv): the
 * environment when it holds name (even empty); else the first "name=value" line of $NCCL_CONF_FILE
 * (when set and not empty) or else of
 * ~/.nccl.conf (the passwd entry's home), then of /etc/nccl.conf: NCCL sets each file's lines
 * without overwriting, in that order. A line's name is everything before its first '=', as written.
 * Under a sys_root the files are read there. The value (in buf, cut at cap - 1 bytes, unless it is
 * the environment's), or NULL: set nowhere. */
NIQL_HIDDEN const char *
niqlr_nccl_value(const char *root, const char *name, char *buf, size_t cap);
/* NIQL_REMOTE_RULE_DEFAULT resolved: NIQL_REMOTE_RULE_EVIDENCE; any other rule as given. */
NIQL_HIDDEN uint32_t
niqlr_rule(uint32_t rule);
/* rc8.32 (#23525 N6): the options niql_remote_domain_open takes for NULL ("all defaults"): size
 * set, zeros, and -1 where the default is -1 (cpu, comp_vector, gid_index, rnr_retry, ack_timeout,
 * retry_cnt). A caller's struct is taken as given: its zeros are choices. */
NIQL_HIDDEN void
niqlr_domain_defaults(niql_remote_domain_opts *o);
/* NIQL_REMOTE_PIN_DEFAULT resolved: NIQL_REMOTE_PIN_AUTO; any other value as given. */
NIQL_HIDDEN uint32_t
niqlr_pin(uint32_t pin);
/* The TCP pin's facts for a card whose netdev holds ipv4 (text): holders, prefix_len,
 * route_first and route_dev, rp_filter, arp_ok and arp_dev (wanted and bind_ok are the caller's).
 * Read as the storage rule reads interfaces (with a sys_root, <root>/niql-ifaddrs when it exists),
 * /proc/net/route, /proc/sys/net/ipv4/conf and /sys/class/net under root. A fact that cannot be
 * read stays -1 (unknown); off Linux all are -1. */
NIQL_HIDDEN void
niqlr_sys_pin_facts(const char *root, const char *netdev, const char *ipv4, niql_pair_pin *f);
/* An errno's name ("EACCES"; either sign), "error" for others. */
NIQL_HIDDEN const char *
niqlr_errno_name(int e);
/* Soft RLIMIT_MEMLOCK in KiB (UINT32_MAX unlimited). */
NIQL_HIDDEN uint32_t
niqlr_sys_memlock_kib(void);
NIQL_HIDDEN int
niqlr_random(void *buf, size_t n);
/* rc8.34.4 (CodeRabbit on #21362, F8, and its family): a socket that is close-on-exec from its
 * making (niql_remote.c): the library's every socket of its own, so a thread that forks and execs
 * meanwhile cannot hand one on. As socket(domain, type, 0): the fd, or -1 with errno. */
NIQL_HIDDEN int
niqlr_socket_cloexec(int domain, int type);

/* The CPU team's remote links (below): one end's facts for the other, carried in the team's
 * setup blobs, so defined in every build. */
typedef struct niqlr_rl_addr {
    uint32_t qpn, psn;
    uint16_t lid;
    uint8_t link_layer, mtu, port, gid_valid, pad[2];
    uint8_t gid[16];
} niqlr_rl_addr;

_Static_assert(sizeof(niqlr_rl_addr) == 32, "niqlr_rl_addr travels in setup blobs");
/* A message without bytes from the writer (the immediate names it). Each takes one of the
 * reader's receives, as a message does. */
#define NIQLR_RL_IMM_HELLO 0xfffffff0u /* setup: the link carries */
#define NIQLR_RL_IMM_BYE 0xfffffff1u /* the writer retired or closed: nothing follows */
#define NIQLR_RL_IMM_PING 0xfffffff2u /* T's probe: answer with a PONG */

/* A reader's frame to the writer. CREDIT, HELLO and PONG follow a receive the reader posted
 * again, so each returns one credit; DONE returns none. */
typedef struct niqlr_rl_frame {
    uint32_t kind; /* NIQLR_RL_* */
    uint32_t side; /* DONE: NIQL_TEAM_PROBE_SIDE_* of err */
    uint64_t seq; /* CREDIT: the message released; DONE: the probe's step; PONG: the ping's */
    uint64_t t_ns; /* DONE: when it had read; PONG: when it answered (the reader's clock) */
    uint64_t cpu_ns; /* DONE: its thread's CPU over the step */
    int32_t err; /* DONE: a positive errno, 0 none */
    uint32_t pad;
} niqlr_rl_frame;

_Static_assert(sizeof(niqlr_rl_frame) == 40, "niqlr_rl_frame is sent inline");
#define NIQLR_RL_CREDIT 1u
#define NIQLR_RL_DONE 2u
#define NIQLR_RL_HELLO 3u
#define NIQLR_RL_PONG 4u

/* The CPU team's TCP links (niql_team_tcp.c; rc8.27 draft): the RDMA links' protocol over one
 * stream socket per remote reader, for a team whose remote readers can't all run RDMA. A message's
 * frame is a 16-byte head (its length and immediate) and the writer's slot bytes; a control message
 * has length 0. A reader's frames (niqlr_rl_frame) go back on the same socket. The writer never
 * blocks on a socket: it queues each frame per link and kicks a progress thread, which writes what
 * each socket takes and parks on POLLOUT where one is full. A reader accepts the one connection
 * from the writer's address that presents its token and the team's id; the k-th message (control
 * ones too) lands in slot k mod slots. Linux only: -ENOTSUP elsewhere. */
typedef struct niqlr_tl_addr {
    uint32_t ip; /* IPv4, network order; 0 none */
    uint16_t port; /* a reader's listener, network order; 0 the writer's */
    uint16_t pad;
    uint8_t token[16]; /* a reader's: what its writer presents */
    uint64_t pad2;
} niqlr_tl_addr;

_Static_assert(sizeof(niqlr_tl_addr) == 32, "niqlr_tl_addr travels in setup blobs");
typedef struct niqlr_tcp_thub niqlr_tcp_thub; /* the writer's links and its progress thread */
typedef struct niqlr_tcp_tlink niqlr_tcp_tlink; /* a reader's link */
/* The IPv4 address of tcp_if, the engine's choice (network order), read as niqlr_sys_netdev_ipv4
 * reads it. 0, or -errno: -ENODEV (no tcp_if), -ENOENT (no IPv4 address), the lookup's when its
 * addresses could not be read (rc8.34.2), -ENOTSUP off Linux. */
NIQL_HIDDEN int
niqlr_tcp_team_addr(const char *sys_root, const char *tcp_if, uint32_t *ip);
/* The pair rule's card for a member pinned to cpu (-1 unknown): niql_endpoint_describe's card (the
 * card rule for that CPU's NUMA node, the tie-break by its vectors, the card's socket address and
 * that address's screen), for a caller that knows its CPU rather than its thread's affinity (the
 * remote team). 0, or -EINVAL, -ENOMEM; out->why says why there is no card, and *addr_err (NULL:
 * not asked) why it has no address: 0 it has one, -ENOENT none, -ENOTUNIQ several netdevs of its
 * port hold one. A port netdev's bond or VRF that could not be read leaves its address in place
 * (rc8.34's re-review, entry 107), as rc8.33 read it. */
NIQL_HIDDEN int
niqlr_pair_card(const char *sys_root, int32_t cpu, niql_pair_card *out, int *addr_err);
/* The pair's address screen: the NIQL_REMOTE_CF_* never and storage rules ipv4's path meets under
 * rule (UNCHECKED when it cannot be classified), 0 clean; netdev (cap bytes, NULL none) gets the
 * path's netdev ("" when there is none). */
NIQL_HIDDEN uint32_t
niqlr_pair_screen(const char *sys_root, uint32_t rule, const char *ipv4, char *netdev, size_t cap);
/* The writer: links sockets from ip (0: any source), a queue of depth frames per link, src the
 * writer's slots (a message's bytes are sent from them), and its progress thread, started here. 0
 * or -errno. */
NIQL_HIDDEN int
niqlr_tcp_thub_open(uint32_t ip,
                    const void *src,
                    size_t src_len,
                    uint32_t links,
                    uint32_t depth,
                    uint64_t team_id,
                    niqlr_tcp_thub **out);
NIQL_HIDDEN void
niqlr_tcp_thub_addr(const niqlr_tcp_thub *h, niqlr_tl_addr *out);
/* Connect link to its reader's listener by deadline_ns and present its token and the team's id. 0
 * or -errno. */
NIQL_HIDDEN int
niqlr_tcp_thub_connect(niqlr_tcp_thub *h,
                       uint32_t link,
                       const niqlr_tl_addr *peer,
                       uint64_t deadline_ns);
/* Queue one frame on link: len bytes from src + off with immediate imm, or none (a control
 * message); the progress thread writes it after the next kick. Never waits. 0; -ECONNRESET (for
 * data: any link has failed, so no publish goes out once one has; for a control message: this link
 * has); -EAGAIN (the queue is full); -EINVAL. */
NIQL_HIDDEN int
niqlr_tcp_thub_send(niqlr_tcp_thub *h, uint32_t link, size_t off, uint32_t len, uint32_t imm);
/* One eventfd write: the progress thread takes what was queued. 0 or -errno. */
NIQL_HIDDEN int
niqlr_tcp_thub_kick(niqlr_tcp_thub *h);
/* The next frame from any link, parked in poll until one arrives or deadline_ns (deadline_ns 0:
 * -EAGAIN when none). A failed link, on either side, ends the wait. 0 with *link and *f;
 * -ETIMEDOUT; -ECONNRESET (niqlr_tcp_thub_failed names the link). */
NIQL_HIDDEN int
niqlr_tcp_thub_frame(niqlr_tcp_thub *h, uint64_t deadline_ns, uint32_t *link, niqlr_rl_frame *f);
/* Until the progress thread has written every queued frame (a dead link's are dropped), or
 * deadline_ns: 0; -ECONNRESET (all written, and a link failed); -ETIMEDOUT. */
NIQL_HIDDEN int
niqlr_tcp_thub_drain(niqlr_tcp_thub *h, uint64_t deadline_ns);
/* The first link whose socket failed, -1 none. */
NIQL_HIDDEN int32_t
niqlr_tcp_thub_failed(const niqlr_tcp_thub *h);
/* The progress thread's wakes for a message, the frames a full socket held, and how long they
 * waited. */
NIQL_HIDDEN void
niqlr_tcp_thub_stats(const niqlr_tcp_thub *h,
                     uint64_t *handoffs,
                     uint64_t *stalls,
                     uint64_t *stall_ns);
/* The process's totals of those three, over every hub. */
NIQL_HIDDEN void
niqlr_tcp_totals(uint64_t *handoffs, uint64_t *stalls, uint64_t *stall_ns);
/* rc8.33, zero-copy. A frame of at least bytes goes by MSG_ZEROCOPY on each link whose socket took
 * SO_ZEROCOPY, until a completion of that link's comes back copied (0: none; set before the first
 * frame). */
NIQL_HIDDEN void
niqlr_tcp_thub_set_zc_from(niqlr_tcp_thub *h, uint64_t bytes);
/* The writer, before it fills a slot: on each live zero-copy link at most slots - 1 data frames
 * not yet released (written, and their zero-copy sends back from the kernel), so the slot's last
 * message no longer reaches its pages; parked on the hub's condition variable until deadline_ns
 * (absolute CLOCK_MONOTONIC). The team sends each message to every live link, so a link's data
 * frames follow its slots in turn. Returns at once on a hub without zero-copy (zc_from 0). 0,
 * -ETIMEDOUT or -EINVAL. Waits are counted. */
NIQL_HIDDEN int
niqlr_tcp_thub_zc_gate(niqlr_tcp_thub *h, uint32_t slots, uint64_t deadline_ns);
/* The zero-copy counts, in this order: frames and their bytes sent by MSG_ZEROCOPY, completions the
 * kernel copied, links turned to copying, sends ENOBUFS refused, the gate's waits and their ns. */
#define NIQLR_TCP_ZC_STATS 7u
NIQL_HIDDEN void
niqlr_tcp_thub_zc_stats(const niqlr_tcp_thub *h, uint64_t v[NIQLR_TCP_ZC_STATS]);
/* The process's totals of those, over every hub. */
NIQL_HIDDEN void
niqlr_tcp_zc_totals(uint64_t v[NIQLR_TCP_ZC_STATS]);
/* The links whose socket took SO_ZEROCOPY; *on (NULL: not asked), those still sending zero-copy. */
NIQL_HIDDEN uint32_t
niqlr_tcp_thub_zc_links(const niqlr_tcp_thub *h, uint32_t *on);
#if NIQL_TEST_HOOKS
/* rc8.33: link's head ring (its own mapping), NULL without one. */
NIQL_HIDDEN const void *
niqlr_tcp_thub_zc_ring(const niqlr_tcp_thub *h, uint32_t link);
/* A test's dead link: marked failed and its socket shut, as one that failed. */
NIQL_HIDDEN void
niqlr_tcp_thub_test_kill(niqlr_tcp_thub *h, uint32_t link);
/* The accept stream (niql_test_tcp_accept_stream): a new nonblocking socket with no peer for the
 * next accept to take, or -1 for a real accept (no stream, or one of its real-first accepts). */
NIQL_HIDDEN int
niqlr_test_accept_stream_fd(void);
#endif
/* A fork child's close of a hub: its descriptors and memory only, no shutdown or join. */
NIQL_HIDDEN void
niqlr_tcp_thub_forget(niqlr_tcp_thub *h);
/* The hub's progress thread runs on the writer's only allowed CPU (it waits for the writer). */
NIQL_HIDDEN int
niqlr_tcp_thub_shares_cpu(const niqlr_tcp_thub *h);
/* The hub's progress thread's id (its tid), once it runs: 0 before, without one, or off Linux. */
NIQL_HIDDEN int
niqlr_tcp_thub_tid(const niqlr_tcp_thub *h);
/* The process's count of links whose close ran out its bound with bytes unacked. */
NIQL_HIDDEN uint64_t
niqlr_tcp_close_overruns(void);
/* Closing, after BYE and drain: the thread stopped and joined, each socket shut for writing, and
 * until deadline_ns for each reader to shut its end too, or for all its socket was sent, the end
 * included, to be acked (what each sends meanwhile read and dropped), so the close resets no
 * reader that is still reading. The links still unacked at deadline_ns: counted in the process's
 * stats, and returned. */
NIQL_HIDDEN uint32_t
niqlr_tcp_thub_linger(niqlr_tcp_thub *h, uint64_t deadline_ns);
/* The thread stopped and joined, each socket shut down for writing, what it holds dropped, and
 * closed. */
NIQL_HIDDEN void
niqlr_tcp_thub_close(niqlr_tcp_thub *h);
/* A reader: a listener on ip (port 0) and its random token. 0 or -errno. */
NIQL_HIDDEN int
niqlr_tcp_tlink_open(uint32_t ip, uint64_t team_id, niqlr_tcp_tlink **out);
NIQL_HIDDEN void
niqlr_tcp_tlink_addr(const niqlr_tcp_tlink *l, niqlr_tl_addr *out);
/* The reader's n slots of stride bytes: the k-th message lands in slot k mod n. 0 or -EINVAL. */
NIQL_HIDDEN int
niqlr_tcp_tlink_slots(niqlr_tcp_tlink *l, void *slots, size_t stride, uint32_t n);
/* Accept, by deadline_ns, the one connection from writer's address that presents this reader's
 * token and the team's id (others are closed, and the wait goes on); the listener closes. 0,
 * -ETIMEDOUT or -errno. */
NIQL_HIDDEN int
niqlr_tcp_tlink_connect(niqlr_tcp_tlink *l, const niqlr_tl_addr *writer, uint64_t deadline_ns);
/* The next message, parked until it has landed whole or deadline_ns (a message in part stays in
 * part for the next call): 0 with its slot, length and immediate; -ETIMEDOUT; -ECONNRESET (the
 * writer closed or the socket failed: the link is dead); -EPROTO (a frame longer than a slot: dead
 * too). */
NIQL_HIDDEN int
niqlr_tcp_tlink_wait(niqlr_tcp_tlink *l,
                     uint64_t deadline_ns,
                     uint32_t *slot,
                     uint32_t *len,
                     uint32_t *imm);
/* Send one frame to the writer (room within 1 s). 0; -ECONNRESET (the link is dead, this reader
 * shut its end, or the writer shut its own: it is closing, and a frame after its close would reset
 * the connection, dropping what this reader hasn't read). */
NIQL_HIDDEN int
niqlr_tcp_tlink_frame(niqlr_tcp_tlink *l, const niqlr_rl_frame *f);
/* The writer said BYE or went: this reader's end shut (once), so the writer's close sees it. */
NIQL_HIDDEN void
niqlr_tcp_tlink_shutdown(niqlr_tcp_tlink *l);
NIQL_HIDDEN void
niqlr_tcp_tlink_close(niqlr_tcp_tlink *l);

/* ---------------------------------------------------------- backends
 * Return conventions: 0 or a positive value on success, -errno on failure.
 * poll: 1 = a message was copied out, 0 = none. */
#if NIQL_REMOTE_HAVE_VERBS
NIQL_HIDDEN void
niqlr_verbs_domain_open(niql_remote_domain *d);
NIQL_HIDDEN void
niqlr_verbs_domain_close(niql_remote_domain *d);
NIQL_HIDDEN int
niqlr_verbs_ep_open(niql_remote *ep);
NIQL_HIDDEN void
niqlr_verbs_blob(const niql_remote *ep, niqlr_blob *b);
NIQL_HIDDEN void
niqlr_verbs_ep_close(niql_remote *ep);
NIQL_HIDDEN int
niqlr_verbs_connect(niql_remote *ep, const niqlr_blob *mine, const niqlr_blob *peer);
/* defer (a batch): a signaled post leaves its send-CQ poll to
 * niqlr_verbs_reap_deferred instead of polling before the post. */
NIQL_HIDDEN int
niqlr_verbs_send(niql_remote *ep, const void *buf, uint32_t len, int defer);
/* The send-CQ poll a deferred signaled post left: 0 if none is due,
 * else the poll's result (0, -EIO, -ECONNRESET). */
NIQL_HIDDEN int
niqlr_verbs_reap_deferred(niql_remote *ep);
/* Wait for every earlier send's completion (posting a marker if the newest
 * send was unsignaled): 0, -ETIMEDOUT, -ECONNRESET. */
NIQL_HIDDEN int
niqlr_verbs_flush(niql_remote *ep, uint64_t deadline_ns);
/* One liveness step before a receive sleeps (niql_remote_set_liveness): reap the send
 * CQ (-ECONNRESET when the peer is gone), post a marker when one is due and the queue has room, and
 * set *wake to when the next step is due. */
NIQL_HIDDEN int
niqlr_verbs_live(niql_remote *ep, uint64_t now, uint64_t *wake);
/* The ordered close's exchange for n endpoints at once (each VERBS, sending and receiving,
 * its peer too): post every goodbye, then wait until each peer's goodbye arrived and each goodbye
 * was acknowledged. codes[i] gets 0, -ETIMEDOUT, -ECONNRESET or another -errno. */
NIQL_HIDDEN void
niqlr_verbs_bye_all(niql_remote *const *eps, uint32_t n, uint64_t deadline_ns, int32_t *codes);
/* buf == NULL: peek (a dequeued completion is kept for the next poll). */
NIQL_HIDDEN int
niqlr_verbs_poll(niql_remote *ep, void *buf, uint32_t cap, uint32_t *len);
NIQL_HIDDEN int
niqlr_verbs_arm(niql_remote *ep);
NIQL_HIDDEN int
niqlr_verbs_fd(const niql_remote *ep);
/* Consume one completion event (ibv_get_cq_event). On the blocking channel fd it blocks, so a
 * caller that must not block calls it only after a poll saw the fd readable; on a non-blocking fd
 * (the caller took the wait fd) it returns -EAGAIN when nothing is queued. An event
 * of the send CQ (on the channel: a failed liveness marker) is acknowledged and returns 0; the next
 * reap reports the failure. */
NIQL_HIDDEN int
niqlr_verbs_event(niql_remote *ep);
/* A queued event, consumed without blocking (only while an arm is out). */
NIQL_HIDDEN int
niqlr_verbs_drain_event(niql_remote *ep);
/* Make the channel fd non-blocking, once (niql_remote_wait_fd: the caller polls it); and
 * whether it is. */
NIQL_HIDDEN void
niqlr_verbs_polled(const niql_remote *ep);
NIQL_HIDDEN int
niqlr_verbs_nonblocking(const niql_remote *ep);
NIQL_HIDDEN void
niqlr_verbs_info(const niql_remote *ep, niql_remote_info *out);

/* The CPU team's LB (niql_team.c): two RC queue pairs of this process on the domain's card,
 * connected to each other (the card's loopback). The sends' CQ is polled; the receives' CQ is armed
 * on the domain's completion vector (the one whose interrupt goes to the domain's CPU when the card
 * has one). src and dst are registered LOCAL_WRITE on the domain's PD; SEND/RECV only, no remote
 * access. One copy at a time: the caller posts, then waits, parked, for its receive. */
typedef struct niqlr_verbs_loop niqlr_verbs_loop;
/* max_copy: the largest copy the caller will make. 0 (with a hello through the loopback done), or
 * -errno: -ENODEV (no VERBS on the domain), -EMSGSIZE (the port's largest message is smaller than
 * max_copy), -ENOMEM (memlock or a registration), -EIO and others from the device. */
NIQL_HIDDEN int
niqlr_verbs_loop_open(niql_remote_domain *d,
                      void *src,
                      size_t src_len,
                      void *dst,
                      size_t dst_len,
                      size_t max_copy,
                      uint64_t deadline_ns,
                      niqlr_verbs_loop **out);
/* Copy len bytes from src + src_off to dst + dst_off through the card: post the receive, then the
 * SEND, then park until the receive completes (check; arm; re-check; park on the channel; drain).
 * 0; -ETIMEDOUT (the copy may still land: close the loop before reusing dst); -ECONNRESET (an error
 * completion, or a dead loop's next copy); -EPROTO (a completion out of order; the loop is dead);
 * -EIO; -EINVAL; or a post's -errno. A refused receive post leaves the loop as it was; a refused
 * SEND post (its receive already posted, which cannot be taken back) leaves it dead: close it. */
NIQL_HIDDEN int
niqlr_verbs_loop_copy(niqlr_verbs_loop *lp,
                      size_t src_off,
                      size_t dst_off,
                      uint32_t len,
                      uint64_t deadline_ns);
NIQL_HIDDEN void
niqlr_verbs_loop_close(niqlr_verbs_loop *lp);

/* The CPU team's remote links (niql_team.c): RC queue pairs between the writer's card and each
 * remote reader's card, SEND/RECV only, every registration LOCAL_WRITE. Data goes from the writer
 * to a reader: one SEND with immediate per message, from the writer's slot (its header and
 * payload, one SGE) into the reader's own slot, where the reader keeps one receive posted per
 * slot. A message without bytes is a control message, named by its immediate
 * (NIQLR_RL_IMM_*). Frames (niqlr_rl_frame) go from a reader to the writer, inline, into the
 * receives the writer keeps posted per link. The writer's links share one send CQ and one frame
 * CQ, both on one completion channel and armed only while the writer waits; a reader's receive
 * CQ is on its channel, armed only while it waits, and its send CQ is polled. */
typedef struct niqlr_verbs_rhub niqlr_verbs_rhub; /* the writer's links */
typedef struct niqlr_verbs_rlink niqlr_verbs_rlink; /* a reader's link */
/* The writer: links queue pairs on d's card, sharing its CQs; src (the writer's slots) and the
 * frame receives registered on d's PD, depth frame receives per link (posted at connect).
 * max_send: the largest message (a slot's header and payload). 0 or -errno: -ENODEV (no VERBS
 * on d), -EMSGSIZE (the port's largest message is smaller than max_send), -ENOMEM (memlock or a
 * registration), -EIO and others from the device. */
NIQL_HIDDEN int
niqlr_verbs_rhub_open(niql_remote_domain *d,
                      void *src,
                      size_t src_len,
                      uint32_t links,
                      uint32_t depth,
                      size_t max_send,
                      niqlr_verbs_rhub **out);
NIQL_HIDDEN void
niqlr_verbs_rhub_addr(const niqlr_verbs_rhub *h, uint32_t link, niqlr_rl_addr *out);
/* Connect link to its reader's address and post its frame receives. 0 or -errno. */
NIQL_HIDDEN int
niqlr_verbs_rhub_connect(niqlr_verbs_rhub *h, uint32_t link, const niqlr_rl_addr *peer);
/* Post one SEND with immediate imm on link: len bytes from src + off, or none (a control
 * message). Signaled; send completions are reaped first, without waiting. 0; -ECONNRESET (an
 * error completion: for data, on any link, so no publish goes out once a link has failed; for a
 * control message, on this link, so a retiring writer's BYE still reaches the live ones;
 * niqlr_verbs_rhub_failed names the first); -EINVAL; or -errno from the post. */
NIQL_HIDDEN int
niqlr_verbs_rhub_send(niqlr_verbs_rhub *h, uint32_t link, size_t off, uint32_t len, uint32_t imm);
/* The next frame from any link, parked until one arrives or deadline_ns (NIQL's wait rule:
 * check; arm; re-check; park; drain). Only the frames' CQ is armed: the writer's own send
 * completions never wake it, and a failed send ends the wait all the same, since its link's error
 * state flushes the frame receives. 0 with *link and *f; -ETIMEDOUT; -ECONNRESET
 * (niqlr_verbs_rhub_failed names the link); -EPROTO (a frame of another size). With deadline_ns 0
 * it does not wait: -EAGAIN when there is none. */
NIQL_HIDDEN int
niqlr_verbs_rhub_frame(niqlr_verbs_rhub *h,
                       uint64_t deadline_ns,
                       uint32_t *link,
                       niqlr_rl_frame *f);
/* Until every posted send completed, a failed link's included (its error state completes them),
 * parked, or deadline_ns: 0; -ECONNRESET (all completed, and a link failed); -ETIMEDOUT. */
NIQL_HIDDEN int
niqlr_verbs_rhub_drain(niqlr_verbs_rhub *h, uint64_t deadline_ns);
/* The link of the first error completion, -1 none. */
NIQL_HIDDEN int32_t
niqlr_verbs_rhub_failed(const niqlr_verbs_rhub *h);
NIQL_HIDDEN void
niqlr_verbs_rhub_close(niqlr_verbs_rhub *h);
/* A reader: its queue pair on d's card, with room for up to max_slots receives (the slots come
 * later, with the writer's plan). 0 or -errno: -ENODEV (no VERBS on d), -EMSGSIZE (frames cannot
 * go inline), -EIO and others from the device. */
NIQL_HIDDEN int
niqlr_verbs_rlink_open(niql_remote_domain *d, uint32_t max_slots, niqlr_verbs_rlink **out);
NIQL_HIDDEN void
niqlr_verbs_rlink_addr(const niqlr_verbs_rlink *l, niqlr_rl_addr *out);
/* Register n slots of stride bytes at slots (LOCAL_WRITE) and post one receive per slot, in
 * order. 0 or -errno: -EMSGSIZE (the port's largest message is smaller than a slot), -ENOMEM
 * (memlock or the registration). */
NIQL_HIDDEN int
niqlr_verbs_rlink_slots(niqlr_verbs_rlink *l, void *slots, size_t stride, uint32_t n);
NIQL_HIDDEN int
niqlr_verbs_rlink_connect(niqlr_verbs_rlink *l, const niqlr_rl_addr *peer);
/* The next message, parked until it lands or deadline_ns: 0 with its slot, byte count and
 * immediate; -ETIMEDOUT; -ECONNRESET (an error completion: the link is dead). */
NIQL_HIDDEN int
niqlr_verbs_rlink_wait(niqlr_verbs_rlink *l,
                       uint64_t deadline_ns,
                       uint32_t *slot,
                       uint32_t *len,
                       uint32_t *imm);
/* Post slot's receive again. 0 or -errno. */
NIQL_HIDDEN int
niqlr_verbs_rlink_repost(niqlr_verbs_rlink *l, uint32_t slot);
/* Send one frame to the writer, inline. 0; -ECONNRESET (an earlier frame failed); -errno. */
NIQL_HIDDEN int
niqlr_verbs_rlink_frame(niqlr_verbs_rlink *l, const niqlr_rl_frame *f);
NIQL_HIDDEN void
niqlr_verbs_rlink_close(niqlr_verbs_rlink *l);
#endif

NIQL_HIDDEN void
niqlr_fail(niql_remote *ep, int err);
/* A group call's TCP send of one frame (a length word and len bytes) with MSG_DONTWAIT: 0
 * whole, > 0 torn (bytes written; the rest is kept in wtail), -EAGAIN nothing written (or an
 * earlier torn frame still pending), or -errno. */
NIQL_HIDDEN int64_t
niqlr_tcp_send_nowait(niql_remote *ep, const void *buf, uint32_t len);
/* One endpoint's frame that never waits, by niql_remote_send's checks and accounting:
 * niql_remote_send_nowait's send, and each endpoint's in a wake group call. VERBS: an inline post
 * (defer: its send-CQ poll left to niqlr_verbs_reap_deferred, as in a batch); TCP:
 * niqlr_tcp_send_nowait. 0 sent, > 0 torn (TCP), -EAGAIN nothing sent, or -errno (the endpoint
 * failed). */
NIQL_HIDDEN int64_t
niqlr_send_nowait(niql_remote *ep, const void *buf, uint32_t len, int defer);
/* Test builds: niql_test_set_memlock_floor_kib() overrides the VERBS memlock
 * floor (UINT32_MAX: the computed floor), for hosts whose limit is lower than
 * a fake provider needs. Shipped builds keep UINT32_MAX. */
NIQL_HIDDEN extern uint32_t niqlr_memlock_floor_override;

#endif /* NIQL_REMOTE_INTERNAL_H_ */
