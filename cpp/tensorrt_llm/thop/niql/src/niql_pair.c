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
 * niql_pair: the per-pair selector (niql_remote.h). Each endpoint describes itself once,
 * from /sys and /proc without root; a pure function of two descriptors then gives the pair's tier,
 * the transports that pass every filter, the static choice, whether to measure, the destination's
 * park CPU, memory-node advice and slice bounds. Nothing here opens a connection or sends.
 */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "niql_remote_internal.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__)
#include <sched.h>
#include <sys/auxv.h>
#include <sys/syscall.h>
#include <sys/utsname.h>
#endif

#define CPUS (NIQL_PAIR_CPU_WORDS * 64)

/* ------------------------------------------------------------ CPU bitmaps */
static void
bm_set(uint64_t *bm, int cpu) {
    if (cpu >= 0 && cpu < CPUS) {
        bm[cpu / 64] |= (uint64_t)1 << (cpu % 64);
    }
}

static int
bm_test(const uint64_t *bm, int cpu) {
    return cpu >= 0 && cpu < CPUS && (bm[cpu / 64] >> (cpu % 64)) & 1u;
}

static int
bm_any(const uint64_t *bm) {
    for (int w = 0; w < NIQL_PAIR_CPU_WORDS; ++w) {
        if (bm[w]) {
            return 1;
        }
    }
    return 0;
}

/* The lowest CPU in both, -1 none. */
static int
bm_first_and(const uint64_t *a, const uint64_t *b) {
    for (int w = 0; w < NIQL_PAIR_CPU_WORDS; ++w) {
        uint64_t x = a[w] & b[w];
        if (x) {
            return w * 64 + __builtin_ctzll(x);
        }
    }
    return -1;
}

/* A kernel CPU list ("0-3,8,10-11") into bm. The number of CPUs set, or -EINVAL. rc8.34.7
 * (#21362 CodeRabbit 4986737118): the list is read into a bitmap of its own and merged into bm only
 * once all of it reads, so a list that fails at a later token ("5,x") leaves bm as it was. Before,
 * its first ranges stayed set: a vector that failed was marked unknown, yet its CPUs still counted
 * as targets (the card's affine and vector_cpus). */
static int
cpulist_parse(const char *text, uint64_t *bm) {
    uint64_t list[NIQL_PAIR_CPU_WORDS] = {0};
    int n = 0;
    const char *p = text;
    while (*p) {
        while (*p == ',' || isspace((unsigned char)*p)) {
            ++p;
        }
        if (!*p) {
            break;
        }
        if (!isdigit((unsigned char)*p)) {
            return -EINVAL;
        }
        char *end;
        long a = strtol(p, &end, 10), b = a;
        p = end;
        if (*p == '-') {
            ++p;
            if (!isdigit((unsigned char)*p)) {
                return -EINVAL;
            }
            b = strtol(p, &end, 10);
            p = end;
        }
        if (b < a || a < 0) {
            return -EINVAL;
        }
        for (long c = a; c <= b && c < CPUS; ++c) {
            bm_set(list, (int)c);
        }
    }
    for (int c = 0; c < CPUS; ++c) {
        if (bm_test(list, c) && !bm_test(bm, c)) {
            bm_set(bm, c);
            ++n;
        }
    }
    return n;
}

static void
copy_str(char *dst, size_t cap, const char *src) {
    if (!cap) {
        return;
    }
    size_t len = src ? strnlen(src, cap - 1) : 0;
    if (len) {
        memcpy(dst, src, len);
    }
    dst[len] = 0;
}

static void __attribute__((format(printf, 3, 4)))
append(char *buf, size_t cap, const char *f, ...) {
    size_t len = strnlen(buf, cap);
    if (len + 1 >= cap) {
        return;
    }
    va_list ap;
    va_start(ap, f);
    vsnprintf(buf + len, cap - len, f, ap);
    va_end(ap);
}

/* --------------------------------------------------------- capabilities */
#if defined(__linux__)
#if defined(__aarch64__)
#ifndef HWCAP_ATOMICS
#define HWCAP_ATOMICS (1ul << 8)
#endif
#ifndef HWCAP_LRCPC
#define HWCAP_LRCPC (1ul << 15)
#endif
#ifndef HWCAP2_WFXT
#define HWCAP2_WFXT (1ul << 31)
#endif
#endif
#ifndef SYS_futex_waitv
#define SYS_futex_waitv 449
#endif
#endif

static pthread_once_t caps_once = PTHREAD_ONCE_INIT;
static uint32_t caps_value;

static void
caps_fill(void) {
    uint32_t c = 0;
#if defined(__linux__)
#if defined(__aarch64__)
    unsigned long h1 = getauxval(AT_HWCAP), h2 = getauxval(AT_HWCAP2);
    c |= (h1 & HWCAP_ATOMICS) ? NIQL_CAP_LSE : 0u;
    c |= (h1 & HWCAP_LRCPC) ? NIQL_CAP_LRCPC : 0u;
    c |= (h2 & HWCAP2_WFXT) ? NIQL_CAP_WFXT : 0u;
#endif
    /* An empty vector is EINVAL where the call exists; ENOSYS (or a filter's EPERM) where not. */
    errno = 0;
    if (syscall(SYS_futex_waitv, NULL, 0, 0, NULL, 0) < 0 && errno == EINVAL) {
        c |= NIQL_CAP_FUTEX_WAITV;
    }
    struct utsname u;
    int major = 0, minor = 0;
    if (uname(&u) == 0 && sscanf(u.release, "%d.%d", &major, &minor) == 2 &&
        (major > 5 || (major == 5 && minor >= 7))) {
        c |= NIQL_CAP_BINDTODEVICE;
    }
#endif
    caps_value = c;
}

uint32_t
niql_caps(void) {
    pthread_once(&caps_once, caps_fill);
    return caps_value;
}

/* ------------------------------------------------------- memory read-back */
#if defined(__linux__)
#ifndef MPOL_F_NODE
#define MPOL_F_NODE (1 << 0)
#endif
#ifndef MPOL_F_ADDR
#define MPOL_F_ADDR (1 << 1)
#endif
#endif

int32_t
niql_mem_node(const void *addr) {
#if defined(__linux__) && defined(SYS_get_mempolicy)
    int node = -1;
    if (syscall(
            SYS_get_mempolicy, &node, NULL, 0ul, addr, (unsigned long)(MPOL_F_NODE | MPOL_F_ADDR)) <
        0) {
        return -errno;
    }
    return node;
#else
    (void)addr;
    return -ENOSYS;
#endif
}

/* ------------------------------------------------------------ struct sizes */
size_t
niql_struct_size(const char *name) {
#define S(t) {#t, sizeof(t)}

    static const struct {
        const char *name;
        size_t size;
    } sizes[] = {
        S(niql_remote_domain_opts),
        S(niql_remote_info),
        S(niql_remote_stats),
        S(niql_remote_gid),
        S(niql_remote_card),
        S(niql_remote_gpu),
        S(niql_remote_topo_opts),
        S(niql_remote_topo),
        S(niql_remote_path_opts),
        S(niql_remote_path),
        S(niql_remote_egress),
        S(niql_remote_measure_opts),
        S(niql_remote_measure),
        S(niql_remote_measure_answer_opts),
        S(niql_wake_word),
        S(niql_wake_group_opts),
        S(niql_pair_card),
        S(niql_endpoint_desc),
        S(niql_slice_policy),
        S(niql_pair_opts),
        S(niql_pair_choice),
        S(niql_pair_pin),
        S(niql_remote_ep_opts),
        S(niql_remote_team_opts),
        S(niql_remote_team_info),
        S(niql_remote_team_stats),
        S(niql_remote_team_cell),
        S(niql_remote_team_verdict),
        S(niql_remote_team_probe_result),
    };

#undef S
    if (!name) {
        return 0;
    }
    for (size_t k = 0; k < sizeof sizes / sizeof sizes[0]; ++k) {
        if (!strcmp(sizes[k].name, name)) {
            return sizes[k].size;
        }
    }
    return 0;
}

/* --------------------------------------------------------------- describe */
/* "4f3a...-..." (hex digits, dashes ignored) into 16 bytes; 0 or -EINVAL. */
static int
parse_boot_id(const char *text, uint8_t out[16]) {
    int n = 0;
    for (const char *p = text; *p && n < 32; ++p) {
        if (*p == '-') {
            continue;
        }
        if (!isxdigit((unsigned char)*p)) {
            return -EINVAL;
        }
        int v = isdigit((unsigned char)*p) ? *p - '0' : (tolower((unsigned char)*p) - 'a' + 10);
        out[n / 2] = (uint8_t)(out[n / 2] | (n % 2 ? v : v << 4));
        ++n;
    }
    return n == 32 ? 0 : -EINVAL;
}

static void
put_u64(uint8_t *dst, uint64_t v) {
    for (int k = 0; k < 8; ++k) {
        dst[k] = (uint8_t)(v >> (8 * k));
    }
}

static uint64_t
ns_inode(const char *root, const char *ns) {
    char path[1024];
    struct stat st;
    if (snprintf(path, sizeof path, "%s/proc/self/ns/%s", root, ns) >= (int)sizeof path ||
        stat(path, &st) < 0) {
        return 0;
    }
    return (uint64_t)st.st_ino;
}

/* Field 22 of /proc/self/stat (starttime), 0 unknown. */
static uint64_t
start_time(const char *root) {
    char buf[1024];
    if (niqlr_sys_read(root, "/proc/self/stat", buf, sizeof buf) <= 0) {
        return 0;
    }
    const char *p = strrchr(buf, ')');
    if (!p) {
        return 0;
    }
    ++p;
    /* After the command: field 3 (state) onwards; starttime is the 20th of those. */
    for (int field = 3; field <= 22; ++field) {
        while (*p == ' ') {
            ++p;
        }
        if (!*p) {
            return 0;
        }
        if (field == 22) {
            return strtoull(p, NULL, 10);
        }
        while (*p && *p != ' ') {
            ++p;
        }
    }
    return 0;
}

static int
read_int(const char *root, const char *path, long *v) {
    char buf[64];
    if (niqlr_sys_read(root, path, buf, sizeof buf) <= 0) {
        return -ENOENT;
    }
    char *end;
    errno = 0;
    long x = strtol(buf, &end, 10);
    if (errno || end == buf) {
        return -EINVAL;
    }
    *v = x;
    return 0;
}

/* Packages, NUMA nodes, the single core, and the idle table over the allowed CPUs. */
static void
describe_cpus(const char *root, niql_endpoint_desc *d) {
    int pkg_one = -2, core_one = -2, pkg_unknown = 0, numa_unknown = 0;
    for (int cpu = 0; cpu < CPUS; ++cpu) {
        if (!bm_test(d->allowed_cpus, cpu)) {
            continue;
        }
        char path[128];
        long pkg = -1, core = -1;
        snprintf(
            path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", cpu);
        (void)read_int(root, path, &pkg);
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/core_id", cpu);
        (void)read_int(root, path, &core);
        if (pkg >= 0 && pkg < 64) {
            d->packages |= (uint64_t)1 << pkg;
        } else {
            pkg_unknown = 1;
        }
        int node = niqlr_sys_cpu_numa(root, cpu);
        if (node >= 0 && node < 64) {
            d->numa |= (uint64_t)1 << node;
        } else {
            numa_unknown = 1;
        }
        if (pkg_one == -2) {
            pkg_one = (int)pkg;
            core_one = (int)core;
        } else if (pkg_one != pkg || core_one != core) {
            core_one = -1;
        }
    }
    /* rc8.30: an allowed CPU whose package is unknown (unreadable, or past the mask) may lie in any
     * package, so the span is unknown (0), as the core's is: never one package it cannot show. */
    if (pkg_unknown) {
        d->packages = 0;
    }
    /* rc8.32 (#23525 N7): so is the NUMA span when an allowed CPU's node is unknown (no node link,
     * or 64 and above): never one node it cannot show */
    if (numa_unknown) {
        d->numa = 0;
    }
    d->core = pkg_one >= 0 && core_one >= 0 ? core_one : -1;
    /* niql_idle_deepest: the deepest state every allowed CPU has enabled; unknown (0, 0) if one
     * lacks a table. */
    uint32_t r, x;
    if (niql_idle_deepest(root, d->allowed_cpus, NIQL_PAIR_CPU_WORDS, &r, &x) == 0) {
        d->idle_residency_us = r;
        d->idle_exit_us = x;
    }
}

/* The CPUs every completion vector of dev interrupts, into bm. The number of vectors read, or
 * -errno (-ENOSPC: a vector's affinity list fills the read, so it may be cut; bm is then partial
 * and the caller ignores it). rc8.34.5 (CodeRabbit 6405530601 I2): *partial is set when a vector
 * was skipped (no IRQ found for it, no affinity file read, or a list that did not parse): bm then
 * misses its CPUs, so a hit still proves affinity but no hit proves nothing. */
static int
card_vectors(const char *root, const char *dev, uint64_t *bm, int *partial) {
    int *irq = niql__calloc(NIQLR_MAX_VECTORS, sizeof *irq),
        *cpu = niql__calloc(NIQLR_MAX_VECTORS, sizeof *cpu);
    if (!irq || !cpu) {
        free(irq);
        free(cpu);
        return -ENOMEM;
    }
    int n = niqlr_sys_vectors(root, dev, irq, cpu, NIQLR_MAX_VECTORS), found = 0;
    *partial = 0;
    for (int k = 0; k < n; ++k) {
        if (irq[k] < 0) {
            *partial = 1;
            continue;
        }
        char path[96], aff[1024];
        snprintf(path, sizeof path, "/proc/irq/%d/effective_affinity_list", irq[k]);
        int got = niqlr_sys_read(root, path, aff, sizeof aff);
        if (got <= 0) {
            snprintf(path, sizeof path, "/proc/irq/%d/smp_affinity_list", irq[k]);
            got = niqlr_sys_read(root, path, aff, sizeof aff);
            if (got <= 0) {
                *partial = 1;
                continue;
            }
        }
        /* rc8.32 (#23525 N8): a read that filled the buffer may have cut the list, its last CPU
         * included ("514" read as "51"): the card's vectors are unknown, as for an unreadable
         * directory (the trailing newline a whole list ends with is stripped, so a whole list of
         * 1022 bytes reads shorter). */
        if (got >= (int)sizeof aff - 1) {
            n = -ENOSPC;
            break;
        }
        if (cpulist_parse(aff, bm) >= 0) {
            ++found;
        } else {
            *partial = 1;
        }
    }
    free(irq);
    free(cpu);
    return n < 0 ? n : found;
}

/* The card's address for a socket, with its netdev and VRF: its GID's IPv4 (RoCE v2), else the
 * IPv4 address of its port's netdev (IPoIB: niqlr_sys_port_netdev's, that port's and no child or
 * representor, or the bond it is in), from its function's whole netdev list as the rules read it.
 * Two such netdevs holding addresses are ambiguous: none is taken (logged), and so is a list too
 * long to hold (more than NIQLR_CARD_NETDEVS), or a netdev whose addresses could not be read
 * (rc8.34.2: it may hold one; rc8.34.1 skipped it). *err (NULL: not asked): 0, -ENOENT no address,
 * -ENOTUNIQ ambiguous. rc8.34's re-review (entries 103 and 107): a port netdev whose bond, or whose
 * address's VRF, could not be read keeps its own address, as rc8.33 read it, for the team's TCP,
 * which binds by address; *unsure (NULL: not asked) is then 1, so the pair's pin refuses it
 * (describe_pin). d83ae598 took no address there. */
static void
card_address(const char *root,
             const niql_remote_card *c,
             niql_pair_card *out,
             int *err,
             int *unsure) {
    if (err) {
        *err = -ENOENT;
    }
    if (unsure) {
        *unsure = 0;
    }
    for (int k = 0; k < c->ngids && k < NIQL_REMOTE_TOPO_GIDS; ++k) {
        const niql_remote_gid *g = &c->gids[k];
        static const uint8_t mapped[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff};
        if (g->index != c->gid_index || g->type != 2 || memcmp(g->gid, mapped, 12)) {
            continue;
        }
        snprintf(out->ipv4,
                 sizeof out->ipv4,
                 "%u.%u.%u.%u",
                 g->gid[12],
                 g->gid[13],
                 g->gid[14],
                 g->gid[15]);
        copy_str(out->netdev, sizeof out->netdev, g->netdev);
        copy_str(out->vrf, sizeof out->vrf, g->master);
        if (err) {
            *err = 0;
        }
        return;
    }
    /* rc8.31 (#23525 16): never c->netdevs, the names that fit its 64 bytes for printing, which can
     * drop a second addressed netdev or the port's own one. */
    char names[NIQLR_CARD_NETDEVS][32];
    int doubt = 0;
    const int nn = niqlr_sys_card_netdevs(root, c->device, names, NIQLR_CARD_NETDEVS);
    if (nn == -ENOSPC) {
        niql__log(NIQL_LOG_INFO,
                  "niql_pair: %s: its function has more than %d netdevs: no address taken",
                  c->device,
                  NIQLR_CARD_NETDEVS);
        if (err) {
            *err = -ENOTUNIQ;
        }
        return;
    }
    for (int k = 0; k < nn; ++k) {
        const char *nd = names[k];
        char ip[16], vrf[32], up[32];
        const int pn = niqlr_sys_port_netdev(root, nd, c->port, up, sizeof up);
        if (!pn) {
            continue;
        }
        if (pn < 0) { /* entry 107: its bond unknown, its own address as rc8.33 read it */
            up[0] = 0;
            doubt = 1;
        }
        const char *use = nd; /* its own address, else its bond's */
        int ar = niqlr_sys_netdev_ipv4(root, use, ip, sizeof ip, vrf, sizeof vrf);
        if (ar == -ENOENT && up[0]) {
            use = up;
            ar = niqlr_sys_netdev_ipv4(root, use, ip, sizeof ip, vrf, sizeof vrf);
        }
        if (ar == -ENOENT) {
            continue;
        }
        if (ar < 0) { /* rc8.34.2: whether it holds an address is unknown */
            niql__log(NIQL_LOG_INFO,
                      "niql_pair: %s port %d: %s's addresses could not be read (%s): no address "
                      "taken",
                      c->device,
                      c->port,
                      use,
                      niqlr_errno_name(ar));
            out->ipv4[0] = out->netdev[0] = out->vrf[0] = 0;
            if (err) {
                *err = -ENOTUNIQ;
            }
            return;
        }
        doubt |= ar == 1; /* its VRF unknown (entry 107) */
        if (!out->ipv4[0]) {
            copy_str(out->ipv4, sizeof out->ipv4, ip);
            copy_str(out->netdev, sizeof out->netdev, use);
            copy_str(out->vrf, sizeof out->vrf, vrf);
        } else if (strcmp(out->netdev, use)) { /* another device (two slaves of one bond are one) */
            niql__log(NIQL_LOG_INFO,
                      "niql_pair: %s port %d: %s and %s both hold addresses: neither taken",
                      c->device,
                      c->port,
                      out->netdev,
                      use);
            out->ipv4[0] = out->netdev[0] = out->vrf[0] = 0;
            if (err) {
                *err = -ENOTUNIQ;
            }
            return;
        }
    }
    if (err && out->ipv4[0]) {
        *err = 0;
    }
    if (unsure && out->ipv4[0]) {
        *unsure = doubt;
    }
}

/* The never and storage rules an address's path meets; NIQL_REMOTE_CF_UNCHECKED when it cannot be
 * classified, so an unscreenable address is never used. */
#define SCREEN_FLAGS                                                                      \
    (NIQL_REMOTE_CF_DEFAULT_ROUTE | NIQL_REMOTE_CF_STORAGE | NIQL_REMOTE_CF_LNET |        \
     NIQL_REMOTE_CF_STORAGE_USE | NIQL_REMOTE_CF_STORAGE_NET | NIQL_REMOTE_CF_UNCHECKED | \
     NIQL_REMOTE_CF_NOT_RULED_OUT)

static uint32_t
screen_at(const char *root, uint32_t rule, const char *ipv4, char *netdev, size_t cap) {
    niql_remote_path_opts o = {.size = sizeof o, .rule = rule, .ipv4 = ipv4, .sys_root = root};
    niql_remote_path p = {.size = sizeof p};
    if (netdev && cap) {
        netdev[0] = 0;
    }
    if (niql_remote_path_check(&o, &p) < 0) {
        return NIQL_REMOTE_CF_UNCHECKED;
    }
    if (netdev && cap) {
        copy_str(netdev, cap, p.netdev);
    }
    return p.flags & SCREEN_FLAGS;
}

static uint32_t
screen(const char *root, uint32_t rule, const char *ipv4) {
    return screen_at(root, rule, ipv4, NULL, 0);
}

/* d's card (card_address's *addr_err and *unsure too; NULL: not asked). elim (rc8.34.5, fabric
 * ports, piece 3): a card the topology took by elimination (tier 3) is taken, for a team, which
 * proves each peer's route (niql_team); else it is no card (not-fabric), as before tier 3: a
 * pair's descriptor carries no such proof. */
static void
describe_card(const niql_remote_topo_opts *opts,
              const char *root,
              niql_endpoint_desc *d,
              int *addr_err,
              int *unsure,
              int elim) {
    niql_pair_card *card = &d->card;
    card->nvectors = -ENOENT;
    card->affine = -1;
    niql_remote_topo *t = niql__calloc(1, sizeof *t);
    if (!t) {
        card->why = NIQL_REMOTE_X_RESOURCES; /* rc8.34's re-review (entry 69): no-card before */
        return;
    }
    niql_remote_topo_opts o = {.size = sizeof o, .cpu = -1, .numa = -1};
    if (opts) {
        memcpy(&o, opts, sizeof o); /* the caller checked opts->size */
        o.size = sizeof o;
        o.cpu = -1;
        o.numa = -1;
    }
    if (__builtin_popcountll(d->numa) == 1) {
        o.numa = __builtin_ctzll(d->numa);
    }
    t->size = sizeof *t;
    int8_t st[NIQL_REMOTE_TOPO_CARDS]; /* the would-be tiers of cards that could not be read */
    int serr = 0, nomem = 0; /* the scan card's errno; out of memory alone (entries 84, 88, 91) */
    int rc = niqlr_topology(&o, t, st, &serr, &nomem);
    card->rule = t->rule;
    if (rc < 0) {
        card->why = rc == -ENOMEM ? NIQL_REMOTE_X_RESOURCES : NIQL_REMOTE_X_NO_CARD;
        free(t);
        return;
    }
    if (t->choice < 0 || t->choice >= t->ncards) {
        /* rc8.34's re-review (entries 73, 84, 88 and 91): out of memory reads resources, as at the
         * picks (round 5's item 1), where it alone left the answer: a storage check the scan could
         * not finish, out of memory its only cause (storage-unchecked; nomem), or the card that
         * could not be read and could have been the choice (scan; its errno, ENOMEM only where
         * every such card failed so). Any other reason stands, whatever else ran out of memory. */
        const int why = t->why ? t->why : NIQL_REMOTE_X_NO_CARD;
        const int oom = (why == NIQL_REMOTE_X_STORAGE_UNCHECKED && nomem) ||
            (why == NIQL_REMOTE_X_SCAN && serr == -ENOMEM);
        card->why = oom ? NIQL_REMOTE_X_RESOURCES : why;
        free(t);
        return;
    }
    if (t->cards[t->choice].tier == 3 && !elim) {
        card->why = NIQL_REMOTE_X_NOT_FABRIC;
        free(t);
        return;
    }
    /* The tie-break: keep the topology's choice when its completion vectors reach the allowed CPUs
     * (or nobody knows); else the first card of its tier, in the topology's order, whose vectors
     * do. An operator's list (opts.devices) keeps its own order. rc8.34's re-review (entry 59): a
     * card that could not be read, of that tier as if it could, reached before any readable card
     * whose vectors do, fails the call (NIQL_REMOTE_X_SCAN) when its own vectors reach the allowed
     * CPUs or cannot be read: the tie-break could have taken it. The topology already failed the
     * call for such a card before its choice. rc8.34's re-review (entry 71): so does a readable
     * card of that tier, reached first, whose only fabric evidence is a pairing such a card would
     * take, when its vectors reach them. */
    int pick = t->choice, tier = t->cards[t->choice].tier;
    uint64_t vec[NIQL_PAIR_CPU_WORDS] = {0};
    int part = 0;
    int nvec = card_vectors(root, t->cards[t->choice].device, vec, &part);
    if (nvec == -ENOMEM) { /* rc8.34's re-review (entry 70): resources, as everywhere in describe */
        card->why = NIQL_REMOTE_X_RESOURCES;
        free(t);
        return;
    }
    int known = bm_any(d->allowed_cpus);
    /* rc8.34.5 (CodeRabbit 6405530601 I2): a hit proves affinity; with a vector skipped, no hit
     * proves nothing (unknown, -1), so the tie-break below, which needs a card known to miss
     * them, does not run */
    int affine = nvec > 0 && known ? (bm_first_and(vec, d->allowed_cpus) >= 0 ? 1 :
                                          part                                ? -1 :
                                                                                0) :
                                     -1;
    if (affine == 0 && !(opts && opts->devices && *opts->devices)) {
        for (int k = 0; k < t->ncards; ++k) {
            const niql_remote_card *c = &t->cards[k];
            if (k != t->choice && c->why == NIQL_REMOTE_X_SCAN && st[k] == tier) {
                uint64_t v[NIQL_PAIR_CPU_WORDS] = {0};
                int vp = 0;
                const int n = card_vectors(root, c->device, v, &vp);
                /* rc8.34.5 (I2's mechanism): a vector skipped is vectors that cannot be read */
                if (n <= 0 || vp || bm_first_and(v, d->allowed_cpus) >= 0) {
                    /* rc8.34's re-review (entry 69): out of memory is resources, as at the picks */
                    card->why = n == -ENOMEM ? NIQL_REMOTE_X_RESOURCES : NIQL_REMOTE_X_SCAN;
                    free(t);
                    return;
                }
                continue;
            }
            if (k == t->choice || c->tier != tier || c->why != NIQL_REMOTE_X_OK) {
                continue;
            }
            uint64_t v[NIQL_PAIR_CPU_WORDS] = {0};
            int vp =
                0; /* a hit proves affinity, partial or not; no hit, as unreadable: not taken */
            int n = card_vectors(root, c->device, v, &vp);
            if (n == -ENOMEM) { /* rc8.34's re-review (entry 70) */
                card->why = NIQL_REMOTE_X_RESOURCES;
                free(t);
                return;
            }
            if (st[k] == tier && n > 0 && bm_first_and(v, d->allowed_cpus) >= 0) {
                /* rc8.34's re-review (entry 71): a card whose only fabric evidence is a pairing
                 * that a card that could not be read would take (the topology marks it with its
                 * tier): the tie-break would take it where the host read whole would not, so scan,
                 * as for that card itself */
                card->why = NIQL_REMOTE_X_SCAN;
                free(t);
                return;
            }
            if (n > 0 && bm_first_and(v, d->allowed_cpus) >= 0) {
                pick = k;
                memcpy(vec, v, sizeof vec);
                nvec = n;
                affine = 1;
                break;
            }
        }
    }
    const niql_remote_card *c = &t->cards[pick];
    copy_str(card->device, sizeof card->device, c->device);
    card->port = c->port;
    card->tier = c->tier;
    card->why = NIQL_REMOTE_X_OK;
    card->link_layer = c->link_layer;
    card->rule = t->rule;
    card->tie_break = pick != t->choice;
    card->nvectors = nvec;
    card->affine = affine;
    memcpy(card->vector_cpus, vec, sizeof vec);
    if (nvec < 0) {
        memset(card->vector_cpus, 0, sizeof card->vector_cpus);
    }
    /* Where the domain would park an unpinned receiver of this thread: its own rule
     * (niqlr_sys_park_pick) with this thread's allowed CPUs and this process's pid. rc8.34 (#23525
     * round 5's item 16): -1 when the rule ran and found no vector it parks on (it takes single-CPU
     * vectors on the device's node only), so the selector names none; rc8.33 left 0 there, and the
     * selector's fallback for an rc8.17 descriptor named the lowest vector CPU in the mask. */
    card->park_cpu_plus1 = 0;
    if (nvec > 0 && known) {
        /* rc8.34's re-review (entry 74): out of memory leaves it 0, unknown */
        int *virq = niql__calloc(NIQLR_MAX_VECTORS, sizeof *virq),
            *vcpu = niql__calloc(NIQLR_MAX_VECTORS, sizeof *vcpu);
        int pc = -1;
        int n =
            virq && vcpu ? niqlr_sys_vectors(root, c->device, virq, vcpu, NIQLR_MAX_VECTORS) : -1;
        const int pr = n > 0 ? niqlr_sys_park_pick(root,
                                                   vcpu,
                                                   n,
                                                   niqlr_sys_dev_numa(root, c->device),
                                                   d->allowed_cpus,
                                                   NIQL_PAIR_CPU_WORDS,
                                                   (unsigned)d->pid,
                                                   &pc) :
                               -EIO;
        card->park_cpu_plus1 = pr >= 0 ? pc + 1 : pr == -ENOENT ? -1 : 0;
        free(virq);
        free(vcpu);
    }
    card_address(root, c, card, addr_err, unsure);
    if (card->ipv4[0]) {
        card->screen = screen(root, t->rule, card->ipv4);
    }
    free(t);
}

/* The card's socket facts for the TCP pin. bind_ok comes from a probe socket bound to the
 * card's netdev the way a pinned endpoint's would be (niql_remote_pin_socket); rc8.34's re-review
 * (entry 107): -1 where the address's bond or VRF could not be read (unsure), so the pin refuses
 * it, never binding outside a VRF it could not see. */
static void
describe_pin(const niql_remote_topo_opts *opts,
             const char *root,
             niql_endpoint_desc *d,
             int unsure) {
    niql_pair_pin *p = &d->pin;
    memset(p, 0, sizeof *p);
    uint32_t pin = NIQL_REMOTE_PIN_DEFAULT;
    if (opts) {
        pin = opts->pin;
    }
    p->wanted = niqlr_pin(pin) == NIQL_REMOTE_PIN_AUTO;
    p->bind_ok = p->holders = p->prefix_len = p->route_first = p->rp_filter = p->arp_ok = -1;
    if (!d->card.netdev[0] || !d->card.ipv4[0]) {
        return;
    }
    niqlr_sys_pin_facts(root, d->card.netdev, d->card.ipv4, p);
    /* rc8.34.4 (F8's family): close-on-exec from its making, as every socket of the library's */
    int fd = unsure ? -1 : niqlr_socket_cloexec(AF_INET, SOCK_STREAM);
    if (fd >= 0) {
        p->bind_ok = niql_remote_pin_socket(fd, d->card.netdev) == 0;
        close(fd);
    }
}

int32_t
niql_endpoint_describe(const niql_remote_topo_opts *opts,
                       const uint8_t *rack_id,
                       niql_endpoint_desc *out_) {
    if (!out_ || out_->size < sizeof *out_ || (opts && opts->size < sizeof *opts)) {
        return -EINVAL;
    }
    niql_endpoint_desc *out = calloc(1, sizeof *out);
    if (!out) {
        return -ENOMEM;
    }
    out->size = sizeof *out;
    out->core = out->cpu_now = out->node_now = -1;
    const char *root = opts && opts->sys_root ? opts->sys_root : "";
    char buf[4096];

    /* Capabilities: the process's table; a test tree's niql-caps instead. */
    out->caps = niql_caps();
    if (*root && niqlr_sys_read(root, "/niql-caps", buf, sizeof buf) > 0) {
        out->caps = (uint32_t)strtoul(buf, NULL, 16);
    }

    /* Node identity: the boot id, then the IPC and network namespaces. */
    if (niqlr_sys_read(root, "/proc/sys/kernel/random/boot_id", buf, sizeof buf) > 0) {
        (void)parse_boot_id(buf, out->node_id);
    }
    put_u64(out->node_id + 16, ns_inode(root, "ipc"));
    put_u64(out->node_id + 24, ns_inode(root, "net"));
    out->pid = (uint64_t)getpid();
    out->start_time = start_time(root);
    const uint64_t pid_ns = ns_inode(root, "pid"); /* nsfs inode numbers fit 32 bits */
    out->pid_ns = pid_ns <= UINT32_MAX ? (uint32_t)pid_ns : 0;

    /* The allowed CPUs: the thread's affinity (inside its cpuset); a test tree's list instead. */
    if (*root && niqlr_sys_read(root, "/niql-affinity", buf, sizeof buf) > 0) {
        (void)cpulist_parse(buf, out->allowed_cpus);
    } else {
#if defined(__linux__)
        cpu_set_t set;
        CPU_ZERO(&set);
        if (sched_getaffinity(0, sizeof set, &set) == 0) {
            for (int cpu = 0; cpu < CPU_SETSIZE && cpu < CPUS; ++cpu) {
                if (CPU_ISSET(cpu, &set)) {
                    bm_set(out->allowed_cpus, cpu);
                }
            }
        }
#endif
    }
    describe_cpus(root, out);
#if defined(__linux__)
    if (!*root) {
        out->cpu_now = sched_getcpu();
        out->node_now = out->cpu_now >= 0 ? niqlr_sys_cpu_numa(root, out->cpu_now) : -1;
    }
#endif

    /* For logs: the short host name. */
    if (*root && niqlr_sys_read(root, "/niql-hostname", buf, sizeof buf) > 0) {
        copy_str(out->host, sizeof out->host, buf);
    } else if (gethostname(buf, sizeof buf) == 0) {
        buf[sizeof buf - 1] = 0;
        copy_str(out->host, sizeof out->host, buf);
    }
    char *dot = strchr(out->host, '.');
    if (dot) {
        *dot = 0;
    }
    if (opts && opts->gpu_pci) {
        copy_str(out->gpu_pci, sizeof out->gpu_pci, opts->gpu_pci);
    }
    if (rack_id) {
        memcpy(out->rack_id, rack_id, sizeof out->rack_id);
    }
    int unsure = 0;
    describe_card(opts, root, out, NULL, &unsure, 0);
    describe_pin(opts, root, out, unsure);
    niql__copy_out(out_, out, sizeof *out);
    free(out);
    return 0;
}

/* ----------------------------------------------------------------- one member's card */
int
niqlr_pair_card(const char *sys_root, int32_t cpu, niql_pair_card *out, int *addr_err) {
    if (addr_err) {
        *addr_err = -ENOENT;
    }
    if (!out) {
        return -EINVAL;
    }
    memset(out, 0, sizeof *out);
    niql_endpoint_desc *d = niql__calloc(1, sizeof *d);
    if (!d) {
        out->why = NIQL_REMOTE_X_RESOURCES; /* rc8.34's re-review (entry 74): no-card before */
        return -ENOMEM;
    }
    const char *root = sys_root ? sys_root : "";
    d->size = sizeof *d;
    d->pid = (uint64_t)getpid();
    if (cpu >= 0 && cpu < CPUS) { /* its allowed CPUs and their node: that one CPU's */
        bm_set(d->allowed_cpus, cpu);
        const int node = niqlr_sys_cpu_numa(root, cpu);
        if (node >= 0 && node < 64) {
            d->numa = 1ull << node;
        }
    }
    niql_remote_topo_opts o = {.size = sizeof o, .cpu = -1, .numa = -1, .sys_root = sys_root};
    describe_card(&o, root, d, addr_err, NULL, 1);
    *out = d->card;
    free(d);
    return 0;
}

uint32_t
niqlr_pair_screen(const char *sys_root, uint32_t rule, const char *ipv4, char *netdev, size_t cap) {
    return screen_at(sys_root ? sys_root : "", rule, ipv4, netdev, cap);
}

/* ----------------------------------------------------------------- select */
const char *
niql_pair_pin_why_name(int32_t why) {
    static const char *const n[] = {
        [NIQL_PAIR_PIN_OK] = "ok",
        [NIQL_PAIR_PIN_OFF] = "pin off",
        [NIQL_PAIR_PIN_NO_TCP] = "no tcp on the cards",
        [NIQL_PAIR_PIN_NO_BIND] = "bind to device refused",
        [NIQL_PAIR_PIN_AMBIGUOUS] = "address not on its netdev alone",
        [NIQL_PAIR_PIN_SUBNET] = "not one subnet",
        [NIQL_PAIR_PIN_RP_FILTER] = "strict reverse-path filter",
        [NIQL_PAIR_PIN_ARP] = "another port may answer arp",
        [NIQL_PAIR_PIN_EPERM] = "bind refused at setup",
        [NIQL_PAIR_PIN_CONNECT] = "pinned connect failed",
        [NIQL_PAIR_PIN_PEER] = "the peer took the unpinned path",
    };
    _Static_assert(sizeof n / sizeof n[0] == NIQL_PAIR_PIN_PEER + 1, "one name per reason");
    const char *s = why >= 0 && why < (int32_t)(sizeof n / sizeof n[0]) ? n[why] : NULL;
    return s ? s : "?"; /* 3 is no reason */
}

const char *
niql_pair_transport_name(int32_t transport) {
    switch (transport) {
    case NIQL_PAIR_STOCK:
        return "stock";
    case NIQL_PAIR_LOCAL:
        return "local";
    case NIQL_PAIR_RDMA:
        return "rdma";
    case NIQL_PAIR_TCP:
        return "tcp";
    case NIQL_PAIR_FRONT_END:
        return "tcp-front-end";
    case NIQL_PAIR_DIRECT:
        return "direct";
    default:
        return "unknown";
    }
}

static int
zeros(const uint8_t *p, size_t n) {
    for (size_t k = 0; k < n; ++k) {
        if (p[k]) {
            return 0;
        }
    }
    return 1;
}

/* The single NUMA node a mask spans, -1 several or unknown. */
static int
one_node(uint64_t numa) {
    return __builtin_popcountll(numa) == 1 ? __builtin_ctzll(numa) : -1;
}

static int
guaranteed_tier(const niql_endpoint_desc *s, const niql_endpoint_desc *d) {
    if (memcmp(s->node_id, d->node_id, sizeof s->node_id) || zeros(s->node_id, 16)) {
        return !zeros(s->rack_id, 16) && !memcmp(s->rack_id, d->rack_id, sizeof s->rack_id) ?
            NIQL_PAIR_T6 :
            NIQL_PAIR_T7;
    }
    /* The same process: the same PID, start time and PID namespace, each known (two PID namespaces
     * can each hold the PID, started in the same tick). */
    if (s->pid == d->pid && s->start_time && s->start_time == d->start_time && s->pid_ns &&
        s->pid_ns == d->pid_ns) {
        return NIQL_PAIR_T1;
    }
    int one_pkg = __builtin_popcountll(s->packages) == 1 && s->packages == d->packages;
    if (one_pkg && s->core >= 0 && s->core == d->core) {
        return NIQL_PAIR_T2;
    }
    return one_pkg ? NIQL_PAIR_T3 : NIQL_PAIR_T4;
}

/* Why a side's card cannot carry RDMA, or NULL. */
static const char *
rdma_miss(const niql_pair_card *c) {
    if (!c->device[0]) {
        return c->why ? niql_remote_why_name(c->why) : "no card";
    }
    return c->tier > 0 ? NULL : "not a fabric card";
}

/* Why a side's card cannot carry TCP, or NULL. */
static const char *
tcp_miss(const niql_pair_card *c) {
    if (!c->device[0]) {
        return c->why ? niql_remote_why_name(c->why) : "no card";
    }
    if (c->tier <= 0) {
        return "not a fabric card";
    }
    if (!c->ipv4[0]) {
        return "no IPv4 address on the card";
    }
    if (c->screen & NIQL_REMOTE_CF_UNCHECKED) {
        return "address not screened";
    }
    if (c->screen & (NIQL_REMOTE_CF_DEFAULT_ROUTE | NIQL_REMOTE_CF_STORAGE | NIQL_REMOTE_CF_LNET)) {
        return "address on a never path";
    }
    if (c->screen) {
        return "address on a storage path";
    }
    return NULL;
}

static void
remote_choice(const niql_endpoint_desc *s,
              const niql_endpoint_desc *d,
              const niql_pair_opts *o,
              niql_pair_choice *out) {
    const char *rs = rdma_miss(&s->card), *rd = rdma_miss(&d->card);
    const char *ts = tcp_miss(&s->card), *td = tcp_miss(&d->card);
    int rdma = !rs && !rd, tcp = !ts && !td;
    if (rdma && s->card.link_layer != d->card.link_layer) {
        rdma = 0;
        append(out->excluded,
               sizeof out->excluded,
               "%srdma (link layers differ)",
               out->excluded[0] ? "; " : "");
    } else if (!rdma) {
        append(out->excluded,
               sizeof out->excluded,
               "%srdma (%s: %s)",
               out->excluded[0] ? "; " : "",
               rs ? "source" : "destination",
               rs ? rs : rd);
    }
    if (!tcp) {
        append(out->excluded,
               sizeof out->excluded,
               "%stcp (%s: %s)",
               out->excluded[0] ? "; " : "",
               ts ? "source" : "destination",
               ts ? ts : td);
    }
    if (o->request == NIQL_PAIR_REQ_RDMA || o->request == NIQL_PAIR_REQ_STOCK) {
        if (tcp) {
            append(out->excluded,
                   sizeof out->excluded,
                   "%stcp (not requested)",
                   out->excluded[0] ? "; " : "");
        }
        tcp = 0;
    }
    if (o->request == NIQL_PAIR_REQ_TCP || o->request == NIQL_PAIR_REQ_STOCK) {
        if (rdma) {
            append(out->excluded,
                   sizeof out->excluded,
                   "%srdma (not requested)",
                   out->excluded[0] ? "; " : "");
        }
        rdma = 0;
    }
    int front = (o->flags & NIQL_PAIR_F_FRONT_END) && o->request != NIQL_PAIR_REQ_RDMA &&
        o->request != NIQL_PAIR_REQ_STOCK;
    out->candidates = (rdma ? 1u << NIQL_PAIR_RDMA : 0u) | (tcp ? 1u << NIQL_PAIR_TCP : 0u) |
        (front ? 1u << NIQL_PAIR_FRONT_END : 0u) | (1u << NIQL_PAIR_STOCK);
    /* The order: RDMA, TCP on the card, the front end (opt-in), the stock path. */
    static const int order[] = {
        NIQL_PAIR_RDMA, NIQL_PAIR_TCP, NIQL_PAIR_FRONT_END, NIQL_PAIR_STOCK};
    int first = -1, second = -1;
    for (size_t k = 0; k < sizeof order / sizeof order[0]; ++k) {
        if (out->candidates & (1u << order[k])) {
            if (first < 0) {
                first = order[k];
            } else if (second < 0) {
                second = order[k];
            }
        }
    }
    out->transport = first;
    out->fallback = second < 0 ? NIQL_PAIR_STOCK : second;
    out->measure = rdma && tcp && !(o->flags & NIQL_PAIR_F_NO_MEASURE);
    out->same_rack = zeros(s->rack_id, 16) || zeros(d->rack_id, 16) ?
        -1 :
        !memcmp(s->rack_id, d->rack_id, sizeof s->rack_id);
    if (first == NIQL_PAIR_RDMA) {
        if (!(o->flags & NIQL_PAIR_F_POLLS) && d->card.nvectors > 0) {
            out->park_cpu = d->card.park_cpu_plus1 > 0 ? d->card.park_cpu_plus1 - 1 :
                d->card.park_cpu_plus1 < 0             ? -1 :
                                             bm_first_and(d->card.vector_cpus, d->allowed_cpus);
        }
        snprintf(out->reason,
                 sizeof out->reason,
                 "%s",
                 out->measure ? "rdma and tcp both safe: measure" : "rdma safe on both cards");
    } else if (first == NIQL_PAIR_TCP) {
        snprintf(out->reason, sizeof out->reason, "tcp on both cards' addresses");
    } else if (first == NIQL_PAIR_FRONT_END) {
        snprintf(out->reason,
                 sizeof out->reason,
                 "no safe card pair: tcp on the front end (operator opt-in)");
    } else {
        snprintf(out->reason, sizeof out->reason, "no safe card pair: the engine's stock path");
    }
}

static const char *const END[] = {"both ends", "the source", "the destination"};

/* Whether ip (text) lies in e's card subnet, from its address and prefix length. */
static int
in_subnet(const niql_endpoint_desc *e, const char *ip) {
    struct in_addr a, b;
    if (e->pin.prefix_len <= 0 || e->pin.prefix_len > 32 ||
        inet_pton(AF_INET, e->card.ipv4, &a) != 1 || inet_pton(AF_INET, ip, &b) != 1) {
        return 0;
    }
    uint32_t mask = htonl(0xffffffffu << (32 - e->pin.prefix_len));
    return (a.s_addr & mask) == (b.s_addr & mask);
}

/* The TCP pin's verdict, the same at both ends (it reads only the two descriptors). */
static void
pin_verdict(const niql_endpoint_desc *s, const niql_endpoint_desc *d, niql_pair_choice *out) {
    const niql_endpoint_desc *e[2] = {s, d};
    out->tcp_pin = 0;
    out->tcp_pin_why = NIQL_PAIR_PIN_OK;
    if (!(out->candidates & (1u << NIQL_PAIR_TCP))) {
        out->tcp_pin_why = NIQL_PAIR_PIN_NO_TCP;
        return;
    }
    /* An end whose card's subnet routes out of another port first sends its TCP there unpinned. */
    int off = -1;
    for (int k = 0; k < 2; ++k) {
        if (!e[k]->card.vrf[0] && e[k]->pin.route_first == 0 && off < 0) {
            off = k;
        }
    }
    int why = NIQL_PAIR_PIN_OK, end = 0;
    for (int k = 0; k < 2 && !why; ++k) {
        if (!e[k]->pin.wanted) {
            why = NIQL_PAIR_PIN_OFF, end = k + 1;
        }
    }
    if (!why) {
        /* The gates, each at both ends, in order; a VRF card passes them (its VRF pins it). */
        static const int gates[] = {NIQL_PAIR_PIN_AMBIGUOUS,
                                    NIQL_PAIR_PIN_NO_BIND,
                                    NIQL_PAIR_PIN_SUBNET,
                                    NIQL_PAIR_PIN_RP_FILTER,
                                    NIQL_PAIR_PIN_ARP};
        for (size_t g = 0; g < sizeof gates / sizeof gates[0] && !why; ++g) {
            for (int k = 0; k < 2 && !why; ++k) {
                const niql_endpoint_desc *x = e[k], *y = e[1 - k];
                const niql_pair_pin *f = &x->pin;
                if (x->card.vrf[0]) {
                    continue;
                }
                int fail = gates[g] == NIQL_PAIR_PIN_AMBIGUOUS ? f->holders != 1 :
                    gates[g] == NIQL_PAIR_PIN_NO_BIND          ? f->bind_ok != 1 :
                    gates[g] == NIQL_PAIR_PIN_SUBNET           ? !in_subnet(x, y->card.ipv4) :
                    gates[g] == NIQL_PAIR_PIN_RP_FILTER ?
                                                       !(f->rp_filter == 0 || f->rp_filter == 2 ||
                                                         f->route_first == 1) :
                                                       f->arp_ok != 1;
                if (fail) {
                    why = gates[g], end = gates[g] == NIQL_PAIR_PIN_SUBNET ? 0 : k + 1;
                }
            }
        }
        out->tcp_pin = why ? -1 : 1;
    }
    out->tcp_pin_why = why;
    out->tcp_pin_end = end;
    if (out->tcp_pin == 1) {
        for (int k = 0; k < 2; ++k) {
            char *b = k ? out->dst_bind : out->src_bind;
            snprintf(b, sizeof out->src_bind, "%s", e[k]->card.vrf[0] ? "" : e[k]->card.netdev);
        }
        snprintf(out->tcp_pin_note,
                 sizeof out->tcp_pin_note,
                 "pinned: %s to %s, %s to %s",
                 END[1],
                 e[0]->card.vrf[0] ? e[0]->card.vrf : e[0]->card.netdev,
                 END[2],
                 e[1]->card.vrf[0] ? e[1]->card.vrf : e[1]->card.netdev);
        return;
    }
    out->tcp_off_card = off >= 0;
    const niql_endpoint_desc *x = end ? e[end - 1] : NULL;
    out->tcp_pin_note[0] = 0;
    append(out->tcp_pin_note,
           sizeof out->tcp_pin_note,
           "%s: %s at %s",
           why == NIQL_PAIR_PIN_OFF ? "unpinned" : "not pinned",
           niql_pair_pin_why_name(why),
           END[end]);
    if (x && why == NIQL_PAIR_PIN_RP_FILTER) {
        append(out->tcp_pin_note,
               sizeof out->tcp_pin_note,
               " (rp_filter %d on %s, %s's route first)",
               x->pin.rp_filter,
               x->card.netdev,
               x->pin.route_dev[0] ? x->pin.route_dev : "no");
    } else if (x && why == NIQL_PAIR_PIN_ARP && x->pin.arp_dev[0]) {
        /* rc8.34's re-review (entry 66): -1 is a port whose L2 cannot be read, or one whose
         * addresses lie past the 256 NIQL lists (on a host with more) */
        append(out->tcp_pin_note,
               sizeof out->tcp_pin_note,
               x->pin.arp_ok == 0 ? " (%s can answer for %s)" :
                                    " (%s may answer for %s: its L2 or addresses are unknown)",
               x->pin.arp_dev,
               x->card.ipv4);
    }
    if (off >= 0) {
        append(out->tcp_pin_note,
               sizeof out->tcp_pin_note,
               "; %s leaves by %s",
               END[off + 1],
               e[off]->pin.route_dev);
    }
}

static int
select_into(const niql_endpoint_desc *src,
            const niql_endpoint_desc *dst,
            const niql_pair_opts *opts,
            niql_pair_choice *out) {
    niql_pair_opts o = {.size = sizeof o, .tier = -1};
    if (opts) {
        o = *opts;
    }
    if (o.tier != -1 && o.tier != NIQL_PAIR_T0 && o.tier != NIQL_PAIR_T5) {
        return -EINVAL;
    }
    memset(out, 0, sizeof *out);
    out->size = sizeof *out;
    out->park_cpu = out->mem_node = out->same_rack = -1;
    copy_str(out->src_host, sizeof out->src_host, src->host);
    copy_str(out->dst_host, sizeof out->dst_host, dst->host);
    out->src_card = src->card;
    out->dst_card = dst->card;
    out->slices.size = sizeof out->slices;
    (void)niql_slice_policy_from(dst->idle_residency_us, dst->idle_exit_us, &out->slices);
    out->tier = o.tier >= 0 ? o.tier : guaranteed_tier(src, dst);
    out->fallback = NIQL_PAIR_STOCK;
    switch (out->tier) {
    case NIQL_PAIR_T0:
        out->transport = NIQL_PAIR_DIRECT;
        out->candidates = 1u << NIQL_PAIR_DIRECT | 1u << NIQL_PAIR_STOCK;
        snprintf(out->reason, sizeof out->reason, "the same thread: a direct call");
        break;
    case NIQL_PAIR_T1:
    case NIQL_PAIR_T2:
    case NIQL_PAIR_T3:
    case NIQL_PAIR_T4:
    case NIQL_PAIR_T5: {
        out->transport = NIQL_PAIR_LOCAL;
        out->candidates = 1u << NIQL_PAIR_LOCAL | 1u << NIQL_PAIR_STOCK;
        int sn = one_node(src->numa), dn = one_node(dst->numa);
        if (out->tier == NIQL_PAIR_T2 || out->tier == NIQL_PAIR_T3) {
            out->mem_node = sn >= 0 && sn == dn ? sn : -1;
        } else if (out->tier == NIQL_PAIR_T4) {
            out->mem_node = dn >= 0 ? dn : sn;
        }
        snprintf(out->reason,
                 sizeof out->reason,
                 "%s",
                 out->tier == NIQL_PAIR_T5 ? "a GPU completion: the engine's event per kind" :
                                             "the same node: the tier's local mechanism");
        break;
    }
    default:
        remote_choice(src, dst, &o, out);
        break;
    }
    int strict = o.request != NIQL_PAIR_REQ_AUTO;
    int asked = o.request == NIQL_PAIR_REQ_RDMA ? NIQL_PAIR_RDMA :
        o.request == NIQL_PAIR_REQ_TCP          ? NIQL_PAIR_TCP :
                                                  NIQL_PAIR_STOCK;
    /* A strict TCP request takes the front end too when the operator allowed it. */
    uint32_t meets =
        asked == NIQL_PAIR_TCP ? (1u << NIQL_PAIR_TCP) | (1u << NIQL_PAIR_FRONT_END) : 1u << asked;
    if (strict && out->tier >= NIQL_PAIR_T6 && asked != NIQL_PAIR_STOCK &&
        !(out->candidates & meets)) {
        snprintf(out->reason,
                 sizeof out->reason,
                 "strict %s request: no safe %s",
                 niql_pair_transport_name(asked),
                 niql_pair_transport_name(asked));
        if (out->excluded[0]) {
            append(out->reason, sizeof out->reason, " (%s)", out->excluded);
        }
        out->transport = NIQL_PAIR_STOCK;
        out->fallback = NIQL_PAIR_STOCK;
        out->measure = 0;
        out->park_cpu = -1;
        return -ENOENT;
    }
    if (strict && o.request == NIQL_PAIR_REQ_STOCK) {
        out->transport = NIQL_PAIR_STOCK;
        out->fallback = NIQL_PAIR_STOCK;
        out->measure = 0;
        out->park_cpu = -1;
        snprintf(out->reason, sizeof out->reason, "the stock path, as requested");
    }
    return 0;
}

/* A measured pair's probe gap (niql_pair_choice.measure_gap_ns): twice the destination's
 * deepest idle residency, from NIQL_REMOTE_MEASURE_GAP_NS to NIQL_REMOTE_MEASURE_MAX_GAP_NS. */
static uint64_t
measure_gap(const niql_endpoint_desc *dst) {
    uint64_t gap = 2000ull * dst->idle_residency_us;
    if (gap < NIQL_REMOTE_MEASURE_GAP_NS) {
        return NIQL_REMOTE_MEASURE_GAP_NS;
    }
    return gap > NIQL_REMOTE_MEASURE_MAX_GAP_NS ? NIQL_REMOTE_MEASURE_MAX_GAP_NS : gap;
}

int32_t
niql_pair_select(const niql_endpoint_desc *src,
                 const niql_endpoint_desc *dst,
                 const niql_pair_opts *opts,
                 niql_pair_choice *out) {
    if (!src || !dst || !out || src->size < sizeof *src || dst->size < sizeof *dst ||
        out->size < sizeof *out || (opts && opts->size < sizeof *opts) ||
        (opts && opts->request > NIQL_PAIR_REQ_STOCK)) {
        return -EINVAL;
    }
    niql_pair_choice *c = calloc(1, sizeof *c);
    if (!c) {
        return -ENOMEM;
    }
    int r = select_into(src, dst, opts, c);
    if (r != -EINVAL) {
        pin_verdict(src, dst, c);
        c->measure_gap_ns = c->measure ? measure_gap(dst) : 0;
        niql__copy_out(out, c, sizeof *c);
    }
    free(c);
    return r;
}

int32_t
niql_pair_settle(niql_pair_choice *choice, const niql_remote_measure *measured) {
    if (!choice || !measured || choice->size < sizeof *choice ||
        measured->size < sizeof *measured || !choice->measure) {
        return -EINVAL;
    }
    if (measured->status == 0 && measured->transport != NIQL_REMOTE_VERBS) {
        return -EINVAL;
    }
    /* rc8.30: a choice takes one verdict (select again to measure again); one settled without a
     * verdict (-1) changed no transport, so it may be settled again. */
    if (choice->settled == 1) {
        return -EINVAL;
    }
    choice->measured = *measured;
    if (measured->status < 0 || measured->choice == 0) {
        choice->settled = -1;
        snprintf(choice->reason,
                 sizeof choice->reason,
                 "measure without a verdict (%s): the static order",
                 niqlr_errno_name(measured->status));
        return 0;
    }
    choice->settled = 1;
    if (measured->choice == NIQL_REMOTE_MEASURE_EP) {
        choice->transport = NIQL_PAIR_RDMA;
        choice->fallback = NIQL_PAIR_TCP;
        snprintf(choice->reason,
                 sizeof choice->reason,
                 "%s",
                 measured->why == NIQL_REMOTE_M_TIE ? "by measure: a tie goes to rdma" :
                                                      "by measure: rdma faster");
    } else {
        choice->transport = NIQL_PAIR_TCP;
        choice->fallback = NIQL_PAIR_RDMA;
        choice->park_cpu = -1;
        snprintf(choice->reason, sizeof choice->reason, "by measure: tcp faster");
    }
    return 0;
}

static void
card_text(char *buf, size_t cap, const niql_pair_card *c, int with_rdma) {
    if (with_rdma) {
        append(buf, cap, " %s:%d (tier %d", c->device, c->port, c->tier);
    } else {
        append(buf, cap, " %s (%s", c->ipv4, c->device);
    }
    if (c->vrf[0]) {
        append(buf, cap, ", vrf %s", c->vrf);
    }
    if (c->tie_break) {
        append(buf, cap, ", vectors' tie-break");
    }
    append(buf, cap, ")");
}

int32_t
niql_pair_describe(const niql_pair_choice *c, char *buf, size_t cap) {
    if (!c || c->size < sizeof *c || (!buf && cap)) {
        return -EINVAL;
    }
    char line[2048] = "";
    append(line,
           sizeof line,
           "niql pair %s -> %s: T%d",
           c->src_host[0] ? c->src_host : "?",
           c->dst_host[0] ? c->dst_host : "?",
           c->tier);
    if (c->tier >= NIQL_PAIR_T6) {
        append(line,
               sizeof line,
               " (rack %s)",
               c->same_rack == 1     ? "same" :
                   c->same_rack == 0 ? "another" :
                                       "unknown");
    }
    append(line, sizeof line, ": %s", niql_pair_transport_name(c->transport));
    if (c->transport == NIQL_PAIR_RDMA) {
        card_text(line, sizeof line, &c->dst_card, 1);
        /* No park CPU: the rule found none, or the destination polls (NIQL_PAIR_F_POLLS, which
         * the choice does not keep). The line says only what is true either way, and names the poll
         * where only it gives the case: a CPU the domain would park on, but none chosen
         * (rc8.34's review). */
        if (c->park_cpu >= 0) {
            append(line, sizeof line, ", park cpu %d", c->park_cpu);
        } else if (c->dst_card.park_cpu_plus1 > 0) {
            append(line, sizeof line, ", the destination polls: no park cpu");
        } else if (c->dst_card.park_cpu_plus1 < 0) {
            append(line, sizeof line, ", no vector the domain would park on");
        } else if (c->dst_card.nvectors > 0) {
            append(
                line, sizeof line, ", no park cpu (none in the destination's mask, or it polls)");
        }
    } else if (c->transport == NIQL_PAIR_TCP) {
        card_text(line, sizeof line, &c->dst_card, 0);
        if (c->tcp_pin_note[0]) {
            append(line, sizeof line, ", %s", c->tcp_pin_note);
        }
    } else if (c->transport == NIQL_PAIR_LOCAL && c->mem_node >= 0) {
        append(line, sizeof line, ", memory on node %d", c->mem_node);
    }
    append(line, sizeof line, "; %s", c->reason);
    if (c->settled == 1 || c->settled == -1) {
        char m[256];
        if (niql_remote_measure_describe(&c->measured, m, sizeof m) > 0) {
            append(line, sizeof line, " [%s]", m);
        }
    }
    if (c->fallback != c->transport) {
        append(line, sizeof line, "; then %s", niql_pair_transport_name(c->fallback));
        /* A TCP fallback's pin verdict stays in this line, where nothing logs INFO. */
        if (c->fallback == NIQL_PAIR_TCP && c->tcp_pin_note[0]) {
            append(line, sizeof line, " (%s)", c->tcp_pin_note);
        }
    }
    if (c->excluded[0]) {
        append(line, sizeof line, "; excluded: %s", c->excluded);
    }
    append(line,
           sizeof line,
           "; slices: linger %u ms x%u, step %u ms (%s)",
           c->slices.linger_cap_ms,
           c->slices.linger_count,
           c->slices.step_slice_ms,
           c->slices.derived ? "from the idle table" : "constants");
    int len = (int)strlen(line);
    if (cap) {
        snprintf(buf, cap, "%s", line);
    }
    return len;
}
