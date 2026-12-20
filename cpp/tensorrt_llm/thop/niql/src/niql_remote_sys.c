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
 * niql_remote: what the host says, read without root. sysfs for RDMA devices,
 * ports, GIDs, NUMA nodes and the NIC's MSI-X vectors; procfs for each IRQ's
 * effective affinity. Every path takes a root prefix so the suite can point
 * it at a fake tree. Linux only; on Darwin every probe reports "absent".
 */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "niql_remote_internal.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <unistd.h>
#include <limits.h>
#include <pwd.h>
#if defined(__linux__)
#include <arpa/inet.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <netinet/in.h>
#include <sched.h>
#include <sys/random.h>
#include <sys/stat.h>
#include <linux/netlink.h>
#include <poll.h>
#include <stdarg.h>
#include <sys/socket.h>
#include <sys/utsname.h>

static int
file_open(const char *full);
#endif

int
niqlr_sys_read(const char *root, const char *path, char *buf, size_t cap) {
    char full[1024];
    if (snprintf(full, sizeof full, "%s%s", root ? root : "", path) >= (int)sizeof full) {
        return -ENAMETOOLONG;
    }
#if defined(__linux__)
    int fd = file_open(full); /* rc8.34's re-review (entry 91): the read-fail hook's too */
#else
    int fd = open(full, O_RDONLY | O_CLOEXEC);
#endif
    if (fd < 0) {
        return -errno;
    }
    ssize_t n = read(fd, buf, cap - 1);
    int err = n < 0 ? errno : 0;
    close(fd);
    if (n < 0) {
        return -err;
    }
    buf[n] = 0;
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == ' ')) {
        buf[--n] = 0;
    }
    return (int)n;
}

/* An errno's name for reasons ("EACCES"), "error" for the rest. */
const char *
niqlr_errno_name(int e) {
    switch (e < 0 ? -e : e) {
    case EACCES:
        return "EACCES";
    case EPERM:
        return "EPERM";
    case ENOENT:
        return "ENOENT";
    case EIO:
        return "EIO";
    case EISDIR:
        return "EISDIR";
    case ENOTDIR:
        return "ENOTDIR";
    case ELOOP:
        return "ELOOP";
    case EPROTONOSUPPORT:
        return "EPROTONOSUPPORT";
    case EAFNOSUPPORT:
        return "EAFNOSUPPORT";
    case EOPNOTSUPP:
        return "EOPNOTSUPP";
    case EINVAL:
        return "EINVAL";
    case ETIMEDOUT:
        return "ETIMEDOUT";
    case ENOMEM:
        return "ENOMEM";
    case EMSGSIZE:
        return "EMSGSIZE";
    case EPROTO:
        return "EPROTO";
    case ENODEV:
        return "ENODEV";
    case EPIPE: /* rc8.27: a team's peer left, or its writer retired it */
        return "EPIPE";
    case ENOSPC: /* rc8.27: a team's segment on a full /dev/shm */
        return "ENOSPC";
    case ERANGE: /* rc8.28: a team's slots under TCP's floor */
        return "ERANGE";
    case ENETUNREACH: /* rc8.28: a team's TCP address or route the path screen refused */
        return "ENETUNREACH";
    case EHOSTUNREACH:
        return "EHOSTUNREACH";
    case ENOTUNIQ: /* rc8.28: a card whose port has several netdevs holding addresses */
        return "ENOTUNIQ";
    case E2BIG: /* rc8.34.2: a cut list (an address's holders, the address stand-in file) */
        return "E2BIG";
    /* rc8.34's re-review (entry 50): the rest of what the TCP bind's warnings can print, which read
     * "error" before: its lookups' errors (the address list, a holder's sysfs entries, a kind
     * query: a name too long, no descriptor or buffer left, no answer yet, a size stat cannot
     * hold) and those of its bind inside a master (no such address there, no port left). */
    case ENAMETOOLONG:
        return "ENAMETOOLONG";
    case EMFILE:
        return "EMFILE";
    case ENFILE:
        return "ENFILE";
    case ENOBUFS:
        return "ENOBUFS";
    case EAGAIN:
        return "EAGAIN";
    case EOVERFLOW:
        return "EOVERFLOW";
    case EADDRNOTAVAIL:
        return "EADDRNOTAVAIL";
    case EADDRINUSE:
        return "EADDRINUSE";
    default:
        return "error";
    }
}

#if defined(__linux__)

static int
read_int(const char *root, const char *path, int *out) {
    char b[64];
    int r = niqlr_sys_read(root, path, b, sizeof b);
    if (r < 0) {
        return r;
    }
    char *end;
    long v = strtol(b, &end, 10);
    if (end == b) {
        return -EINVAL;
    }
    *out = (int)v;
    return 0;
}

/* rc8.32 (#21362 O4): directory listings that tell their end from an error. readdir returns NULL
 * for both and sets errno only on an error, so errno is cleared before each call and read when it
 * returns NULL: dir_next gives the next entry, or NULL with *err 0 at the end and the errno on an
 * error. Every listing in this file reads through them. NIQL_TEST_HOOKS: niql_test_set_readdir_fail
 * fails one listing (the first opened whose path contains a given text) after a given number of
 * entries that do not begin with '.', with a given errno; after -1 fails its open instead. */
#if NIQL_TEST_HOOKS
static _Thread_local char g_rdf_path[256]; /* "" disarmed */
static _Thread_local int g_rdf_after, g_rdf_err, g_rdf_left;
static _Thread_local DIR *g_rdf_dir; /* the listing it fails, once opened */

NIQL_API void
niql_test_set_readdir_fail(const char *path_has, int after, int err) {
    g_rdf_dir = NULL;
    g_rdf_path[0] = 0;
    if (path_has && *path_has && after >= -1 && err > 0) {
        snprintf(g_rdf_path, sizeof g_rdf_path, "%s", path_has);
        g_rdf_after = after;
        g_rdf_err = err;
        g_rdf_left = 1;
    }
}

/* rc8.34's re-review (entry 98): the opens of the next n listings (-1: every one, until disarmed)
 * whose path contains path_has fail with err. */
NIQL_API void
niql_test_set_readdir_fail_n(const char *path_has, int err, int n) {
    niql_test_set_readdir_fail(path_has, -1, err);
    g_rdf_left = g_rdf_path[0] ? n : 0;
    if (!n) {
        g_rdf_path[0] = 0;
    }
}

/* rc8.34's re-review (entries 84 and 91): niql_test_set_read_fail fails one file read
 * (read_all_err's or niqlr_sys_read's: the first whose path contains a given text) at its open,
 * with a given errno; entry 98: niql_test_set_read_fail_n, the next n such reads (-1: every one,
 * until disarmed), as memory that stays short fails a second read too. */
static _Thread_local char g_rf_path[256]; /* "" disarmed */
static _Thread_local int g_rf_err, g_rf_left;

NIQL_API void
niql_test_set_read_fail_n(const char *path_has, int err, int n) {
    g_rf_path[0] = 0;
    if (path_has && *path_has && err > 0 && n != 0) {
        snprintf(g_rf_path, sizeof g_rf_path, "%s", path_has);
        g_rf_err = err;
        g_rf_left = n;
    }
}

NIQL_API void
niql_test_set_read_fail(const char *path_has, int err) {
    niql_test_set_read_fail_n(path_has, err, 1);
}

/* rc8.34.8 (#21362 CodeRabbit 6426481599 N1): the file reads (file_open's) whose path contains a
 * given text, counted on this thread since it was set (niql_test_read_count). */
static _Thread_local char g_rc_path[256]; /* "" not counting */
static _Thread_local int g_rc_count;

NIQL_API int
niql_test_read_count(const char *path_has) {
    if (path_has) {
        snprintf(g_rc_path, sizeof g_rc_path, "%s", path_has);
        g_rc_count = 0;
    }
    return g_rc_count;
}

/* rc8.34's re-review (entries 99, 103 and 104): niql_test_set_link_fail fails the next n realpath
 * or readlink calls (sys_realpath, sys_readlink: a PCI path, a netdev's master link; -1: every one,
 * until disarmed) whose path contains a given text, with a given errno. */
static _Thread_local char g_lf_path[256]; /* "" disarmed */
static _Thread_local int g_lf_err, g_lf_left;

NIQL_API void
niql_test_set_link_fail(const char *path_has, int err, int n) {
    g_lf_path[0] = 0;
    if (path_has && *path_has && err > 0 && n != 0) {
        snprintf(g_lf_path, sizeof g_lf_path, "%s", path_has);
        g_lf_err = err;
        g_lf_left = n;
    }
}

/* Whether the armed failure takes this call (errno set). */
static int
armed_fail(const char *path, char *has, int *left, int err) {
    if (!has[0] || !strstr(path, has)) {
        return 0;
    }
    if (*left > 0 && --*left == 0) {
        has[0] = 0;
    }
    errno = err;
    return 1;
}

/* The PCI listing's first capacity (topo_gpus; 0: its own, 1024), so a test's few functions make
 * it grow. */
static _Thread_local size_t g_gpu_list_start;

NIQL_API void
niql_test_set_gpu_list_start(size_t n) {
    g_gpu_list_start = n;
}
#endif

static DIR *
dir_open(const char *path) {
#if NIQL_TEST_HOOKS
    if (g_rdf_after < 0 && armed_fail(path, g_rdf_path, &g_rdf_left, g_rdf_err)) {
        return NULL; /* the open fails (once, or n times) */
    }
#endif
    DIR *d = opendir(path);
#if NIQL_TEST_HOOKS
    if (d && g_rdf_path[0] && !g_rdf_dir && strstr(path, g_rdf_path)) {
        g_rdf_dir = d;
    }
#endif
    return d;
}

/* realpath and readlink, as the topology, describe's address and the pin read a PCI path or a
 * netdev's master link; NIQL_TEST_HOOKS: the armed call (niql_test_set_link_fail) fails instead. */
static char *
sys_realpath(const char *path, char *real) {
#if NIQL_TEST_HOOKS
    if (armed_fail(path, g_lf_path, &g_lf_left, g_lf_err)) {
        return NULL;
    }
#endif
    return realpath(path, real);
}

static ssize_t
sys_readlink(const char *path, char *buf, size_t cap) {
#if NIQL_TEST_HOOKS
    if (armed_fail(path, g_lf_path, &g_lf_left, g_lf_err)) {
        return -1;
    }
#endif
    return readlink(path, buf, cap);
}

#if NIQL_TEST_HOOKS
/* readdir, or the armed listing's failure as readdir reports one (NULL with errno set), so the
 * failure reaches dir_next's own mapping. */
static struct dirent *
rdf_readdir(DIR *d) {
    if (d == g_rdf_dir && g_rdf_after == 0) {
        g_rdf_dir = NULL;
        g_rdf_path[0] = 0;
        errno = g_rdf_err;
        return NULL;
    }
    struct dirent *e = readdir(d);
    if (e && d == g_rdf_dir && e->d_name[0] != '.') {
        g_rdf_after--;
    }
    return e;
}
#else
#define rdf_readdir readdir
#endif

static struct dirent *
dir_next(DIR *d, int *err) {
    errno = 0;
    struct dirent *e = rdf_readdir(d);
    *err = e ? 0 : errno;
    return e;
}

static void
dir_close(DIR *d) {
#if NIQL_TEST_HOOKS
    if (d == g_rdf_dir) { /* closed before its failure was due: disarmed, as the listing is gone */
        g_rdf_dir = NULL;
        g_rdf_path[0] = 0;
    }
#endif
    closedir(d);
}

int
niqlr_sys_cpu_numa(const char *root, int cpu) {
    if (cpu < 0) {
        return -1;
    }
    char path[256];
    snprintf(path, sizeof path, "%s/sys/devices/system/cpu/cpu%d", root ? root : "", cpu);
    DIR *d = dir_open(path);
    if (!d) {
        return -1;
    }
    int node = -1, err = 0;
    struct dirent *e;
    while ((e = dir_next(d, &err)) != NULL) {
        if (!strncmp(e->d_name, "node", 4) && isdigit((unsigned char)e->d_name[4])) {
            node = atoi(e->d_name + 4);
            break;
        }
    }
    dir_close(d);
    return node; /* a listing that failed before the node link: unknown (-1) */
}

int
niqlr_sys_dev_numa(const char *root, const char *dev) {
    char path[256];
    int v;
    snprintf(path, sizeof path, "/sys/class/infiniband/%s/device/numa_node", dev);
    return read_int(root, path, &v) == 0 ? v : -1;
}

static int
cmp_name(const void *a, const void *b) {
    return strcmp((const char *)a, (const char *)b);
}

int
niqlr_sys_devices(const char *root, char (**out)[64]) {
    *out = NULL;
    char path[256];
    snprintf(path, sizeof path, "%s/sys/class/infiniband", root ? root : "");
    DIR *d = dir_open(path);
    if (!d) {
        return errno == ENOENT || errno == ENOTDIR ? 0 : -errno;
    }
    size_t cap = 64;
    char(*names)[64] = niql__calloc(cap, 64);
    int n = 0, err = 0;
    struct dirent *e;
    while (names && (e = dir_next(d, &err)) != NULL) {
        size_t len = strnlen(e->d_name, 64);
        if (e->d_name[0] == '.' || len >= 64) {
            continue; /* device names are < 64 bytes */
        }
        if ((size_t)n == cap) {
            char(*more)[64] = realloc(names, cap * 2 * 64);
            if (!more) {
                free(names);
                names = NULL;
                break;
            }
            names = more;
            cap *= 2;
        }
        memcpy(names[n++], e->d_name, len + 1);
    }
    dir_close(d);
    if (!names) {
        return -ENOMEM;
    }
    if (err) {
        free(names);
        return -err; /* rc8.32 (#21362 O4): a listing that failed is no list */
    }
    qsort(names, (size_t)n, 64, cmp_name);
    *out = names;
    return n;
}

int
niqlr_sys_ports(const char *root, const char *dev) {
    char path[256];
    snprintf(path, sizeof path, "%s/sys/class/infiniband/%s/ports", root ? root : "", dev);
    DIR *d = dir_open(path);
    if (!d) {
        return -errno;
    }
    int n = 0, err = 0;
    struct dirent *e;
    while ((e = dir_next(d, &err)) != NULL) {
        if (isdigit((unsigned char)e->d_name[0])) {
            n = atoi(e->d_name) > n ? atoi(e->d_name) : n;
        }
    }
    dir_close(d);
    return err ? -err : n;
}

int
niqlr_sys_port_active(const char *root, const char *dev, int port, int *link) {
    char path[256], b[64];
    *link = 0;
    snprintf(path, sizeof path, "/sys/class/infiniband/%s/ports/%d/link_layer", dev, port);
    const int lr = niqlr_sys_read(root, path, b, sizeof b);
    if (lr >= 0) {
        *link = !strcmp(b, "InfiniBand") ? 1 : !strcmp(b, "Ethernet") ? 2 : 0;
    }
    snprintf(path, sizeof path, "/sys/class/infiniband/%s/ports/%d/state", dev, port);
    int r = niqlr_sys_read(root, path, b, sizeof b);
    if (r < 0) {
        return r;
    }
    if (lr == -ENOMEM) {
        /* rc8.34's re-review (entry 100): a link layer that could not be read for want of memory
         * fails the port as its state's read would, so the card is one that could not be read
         * (ENOMEM); before, it read as unknown (0), and an InfiniBand card lost its evidence and
         * GID 0 unsaid. Any other failure leaves it unknown, as before. */
        return -ENOMEM;
    }
    /* "4: ACTIVE"; not "5: ACTIVE_DEFER" */
    return atoi(b) == 4;
}

/* A GID as sysfs prints it, "0000:0000:0000:0000:0000:ffff:0a59:d870", into its 16 bytes (with
 * inet_pton, which reads the same bytes from that form and rejects trailing text). */
static int
parse_gid(const char *s, uint8_t g[16]) {
    return inet_pton(AF_INET6, s, g) == 1 ? 0 : -EINVAL;
}

int
niqlr_sys_find_gid(const char *root, const char *dev, int port, const char *local_ip) {
    uint8_t want[16];
    int have_want = 0;
    if (local_ip) {
        struct in_addr a4;
        struct in6_addr a6;
        memset(want, 0, sizeof want);
        if (inet_pton(AF_INET, local_ip, &a4) == 1) {
            want[10] = want[11] = 0xff;
            memcpy(want + 12, &a4, 4);
            have_want = 1;
        } else if (inet_pton(AF_INET6, local_ip, &a6) == 1) {
            memcpy(want, &a6, 16);
            have_want = 1;
        } else {
            return -EINVAL;
        }
    }
    char path[256], b[128];
    /* rc8.34.7 (#21362 CodeRabbit 4986737122): the first read that failed for a cause other than
     * absence (niqlr_sys_absent), as topo_gids keeps it: a GID, or the type of a GID that would
     * have matched; a GID removed between the two reads (EINVAL, ENODATA) is gone, as there */
    int fault = 0;
    for (int i = 0; i < 1024; ++i) {
        snprintf(path, sizeof path, "/sys/class/infiniband/%s/ports/%d/gids/%d", dev, port, i);
        int r = niqlr_sys_read(root, path, b, sizeof b);
        if (r == -ENOENT) {
            break;
        }
        if (r < 0) {
            if (!fault && !niqlr_sys_absent(r)) {
                fault = r;
            }
            continue;
        }
        uint8_t g[16];
        if (parse_gid(b, g) < 0) {
            continue;
        }
        static const uint8_t zero[16];
        if (!memcmp(g, zero, 16)) {
            continue;
        }
        int v4 = !memcmp(g, "\0\0\0\0\0\0\0\0\0\0\xff\xff", 12);
        const int match = have_want ? !memcmp(g, want, 16) : v4;
        snprintf(path,
                 sizeof path,
                 "/sys/class/infiniband/%s/ports/%d/gid_attrs/types/%d",
                 dev,
                 port,
                 i);
        const int rt = niqlr_sys_read(root, path, b, sizeof b);
        if (rt < 0 && match && !fault && !niqlr_sys_absent(rt) && rt != -EINVAL && rt != -ENODATA) {
            fault = rt;
        }
        if (rt < 0 || strcmp(b, "RoCE v2") != 0) {
            continue;
        }
        if (match) {
            return i;
        }
    }
    return fault ? fault : -ENOENT;
}

/* The single CPU of a cpu-list like "90" or "90-90"; -1 for several. */
static int
single_cpu(const char *list) {
    char *end;
    long a = strtol(list, &end, 10);
    if (end == list) {
        return -1;
    }
    if (*end == 0) {
        return (int)a;
    }
    if (*end == '-') {
        long b = strtol(end + 1, &end, 10);
        if (*end == 0 && a == b) {
            return (int)a;
        }
    }
    return -1;
}

int
niqlr_sys_vectors(const char *root, const char *dev, int *irq, int *cpu, int max) {
    char path[512];
    snprintf(
        path, sizeof path, "%s/sys/class/infiniband/%s/device/msi_irqs", root ? root : "", dev);
    DIR *d = dir_open(path);
    if (!d) {
        return -errno;
    }
    for (int k = 0; k < max; ++k) {
        irq[k] = cpu[k] = -1;
    }
    int top = 0, err = 0, aerr = 0;
    struct dirent *e;
    while ((e = dir_next(d, &err)) != NULL) {
        if (!isdigit((unsigned char)e->d_name[0])) {
            continue;
        }
        int n = atoi(e->d_name);
        char act[256], aff[256];
        snprintf(path, sizeof path, "/sys/kernel/irq/%d/actions", n);
        const int ar = niqlr_sys_read(root, path, act, sizeof act);
        if (ar < 0) {
            /* rc8.34.5 (CodeRabbit 6405530601 I2's mechanism): an IRQ whose actions cannot be read
             * may be a completion vector, so the vectors are not all known: unknown (-errno), as
             * for a listing that fails, never a list read as whole without it. One gone (ENOENT)
             * is none, as before. */
            if (ar != -ENOENT) {
                aerr = aerr ? aerr : -ar;
            }
            continue;
        }
        /* mlx5: "mlx5_comp<K>@pci:0000:..."; one action name per vector. */
        const char *p = strstr(act, "_comp");
        if (!p || !isdigit((unsigned char)p[5])) {
            continue;
        }
        int k = atoi(p + 5);
        if (k < 0 || k >= max) {
            continue;
        }
        snprintf(path, sizeof path, "/proc/irq/%d/effective_affinity_list", n);
        if (niqlr_sys_read(root, path, aff, sizeof aff) < 0) {
            snprintf(path, sizeof path, "/proc/irq/%d/smp_affinity_list", n);
            if (niqlr_sys_read(root, path, aff, sizeof aff) < 0) {
                aff[0] = 0;
            }
        }
        irq[k] = n;
        cpu[k] = single_cpu(aff);
        if (k + 1 > top) {
            top = k + 1;
        }
    }
    dir_close(d);
    return err ? -err : aerr ? -aerr : top;
}

int
niqlr_sys_allowed_numa(const char *root) {
    cpu_set_t s;
    CPU_ZERO(&s);
    if (sched_getaffinity(0, sizeof s, &s) != 0) {
        return -1;
    }
    int node = -2;
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (!CPU_ISSET(c, &s)) {
            continue;
        }
        int n = niqlr_sys_cpu_numa(root, c);
        if (n < 0 || (node != -2 && n != node)) {
            return -1;
        }
        node = n;
    }
    return node < 0 ? -1 : node;
}

int
niqlr_sys_park_pick(const char *root,
                    const int *cpus,
                    int n,
                    int numa,
                    const uint64_t *allowed,
                    int words,
                    unsigned pid,
                    int *cpu) {
    int cand[NIQLR_MAX_VECTORS], nc = 0;
    for (int k = 0; k < n && k < NIQLR_MAX_VECTORS; ++k) {
        int c = cpus[k];
        if (c < 0 || c >= words * 64 || !(allowed[c / 64] >> (c % 64) & 1)) {
            continue;
        }
        int cn = niqlr_sys_cpu_numa(root, c);
        if (numa >= 0 && cn >= 0 && cn != numa) {
            continue;
        }
        cand[nc++] = k;
    }
    if (!nc) {
        return -ENOENT;
    }
    int k = cand[pid % (unsigned)nc];
    *cpu = cpus[k];
    return k;
}

int
niqlr_sys_park_vector(const char *root, const int *cpus, int n, int numa, int *cpu) {
    cpu_set_t s;
    CPU_ZERO(&s);
    if (sched_getaffinity(0, sizeof s, &s) != 0) {
        return -errno;
    }
    uint64_t allowed[NIQL_PAIR_CPU_WORDS] = {0};
    for (int c = 0; c < NIQL_PAIR_CPU_WORDS * 64 && c < CPU_SETSIZE; ++c) {
        if (CPU_ISSET(c, &s)) {
            allowed[c / 64] |= 1ull << (c % 64);
        }
    }
    return niqlr_sys_park_pick(
        root, cpus, n, numa, allowed, NIQL_PAIR_CPU_WORDS, (unsigned)getpid(), cpu);
}

int
niqlr_sys_pinned_cpu(void) {
    cpu_set_t s;
    CPU_ZERO(&s);
    if (sched_getaffinity(0, sizeof s, &s) != 0 || CPU_COUNT(&s) != 1) {
        return -1;
    }
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (CPU_ISSET(c, &s)) {
            return c;
        }
    }
    return -1;
}

#if NIQL_TEST_HOOKS
/* rc8.34.4 (CodeRabbit on #21362, F10): this thread's niqlr_random fails once with err after skip
 * more calls succeed (err 0: none). */
static _Thread_local int g_random_fail, g_random_skip;

NIQL_API void
niql_test_set_random_fail(int err, int skip) {
    g_random_fail = err > 0 ? err : 0;
    g_random_skip = skip > 0 ? skip : 0;
}
#endif

int
niqlr_random(void *buf, size_t n) {
#if NIQL_TEST_HOOKS
    if (g_random_fail && g_random_skip-- == 0) {
        const int e = g_random_fail;
        g_random_fail = 0;
        return -e;
    }
#endif
    uint8_t *p = buf;
    while (n > 0) {
        ssize_t r = getrandom(p, n, 0);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -errno;
        }
        p += r;
        n -= (size_t)r;
    }
    return 0;
}

static int
cmp_ifname(const void *a, const void *b) {
    return strcmp((const char *)a, (const char *)b);
}

static void
ifa_netdev(char *dst, size_t cap, const char *name);
static int
link_kind(const char *netdev, char *kind, size_t cap);
static char *
read_all(const char *root, const char *path, size_t max);

#if NIQL_TEST_HOOKS
static _Thread_local int g_addr_fail; /* the address lookups' errno (0: the real ones) */

NIQL_API void
niql_test_set_addr_lookup_fail(int err) {
    g_addr_fail = err > 0 ? err : 0;
}
#endif

/* The netdevs holding a local address (family 4 or 6), each once, sorted: getifaddrs, or with a
 * sys_root the file <root>/niql-ifaddrs when it exists ("name addr[/len]" lines, IPv4 or IPv6, as
 * stor_ifaddrs reads them). An IPv4 label names its netdev (ifa_netdev). The count, or -errno.
 * *cut (NULL: not asked) is 1 when more than max netdevs hold it: those past max, in the list's
 * order, are not in names (rc8.34.2, CodeRabbit on #23525: rc8.34.1 dropped them unsaid). */
static int
addr_holders(const char *root,
             int family,
             const uint8_t addr[16],
             char (*names)[IFNAMSIZ],
             int max,
             int *cut) {
    const size_t alen = family == 4 ? 4 : 16;
    int n = 0;
    if (cut) {
        *cut = 0;
    }
    char dev[IFNAMSIZ];
    char *text = root && *root ? read_all(root, "/niql-ifaddrs", 65536) : NULL;
    struct ifaddrs *all = NULL;
    if (!text) {
#if NIQL_TEST_HOOKS
        if (g_addr_fail) {
            return -g_addr_fail;
        }
#endif
        if (getifaddrs(&all) < 0) {
            return -errno;
        }
    }
    char *save = NULL, *line = text ? strtok_r(text, "\n", &save) : NULL;
    struct ifaddrs *i = all;
    for (;;) {
        uint8_t a[16];
        const char *name = NULL;
        if (text) {
            if (!line) {
                break;
            }
            char nm[64], at[64];
            if (sscanf(line, "%63s %63s", nm, at) == 2) {
                at[strcspn(at, "/")] = 0;
                if (inet_pton(family == 4 ? AF_INET : AF_INET6, at, a) == 1) {
                    ifa_netdev(dev, sizeof dev, nm);
                    name = dev;
                }
            }
            line = strtok_r(NULL, "\n", &save);
        } else {
            if (!i) {
                break;
            }
            if (i->ifa_addr && i->ifa_name &&
                i->ifa_addr->sa_family == (family == 4 ? AF_INET : AF_INET6)) {
                const void *sa = i->ifa_addr;
                memcpy(a,
                       family == 4 ? (const void *)&((const struct sockaddr_in *)sa)->sin_addr :
                                     (const void *)&((const struct sockaddr_in6 *)sa)->sin6_addr,
                       alen);
                ifa_netdev(dev, sizeof dev, i->ifa_name);
                name = dev;
            }
            i = i->ifa_next;
        }
        if (!name || memcmp(a, addr, alen) || !*name) {
            continue;
        }
        int seen = 0;
        for (int k = 0; k < n && !seen; ++k) {
            seen = !strcmp(names[k], name);
        }
        if (!seen && n < max) {
            snprintf(names[n++], IFNAMSIZ, "%s", name);
        } else if (!seen && cut) {
            *cut = 1;
        }
    }
    free(text);
    if (all) {
        freeifaddrs(all);
    }
    qsort(names, (size_t)n, IFNAMSIZ, cmp_ifname);
    return n;
}

/* A holder's VRF: 1 with its VRF in vrf (the holder itself when it is a VRF device, an address on
 * the VRF as its loopback; else its master when that is a VRF), 0 in none (no master, or one of
 * another kind: a bond, a bridge, a team, Open vSwitch), or -errno unknown: its master link could
 * not be read (any error but ENOENT), its sysfs directory is absent (no /sys, or a sys_root
 * without it: unknown, never "no master"), or the kernel could not say a kind. A VRF is a netdev
 * whose IFLA_INFO_KIND is "vrf" (rtnetlink; rc8.34 took any master that was no bond, bridge or
 * device function, so an Open vSwitch or team port's address entered that master). rc8.34's
 * re-review (entry 48): where the master link was read and only its kind is unknown, vrf names that
 * master all the same, so a bind that finds the address missing from the main table can try it, as
 * rc8.33 did; before, every unknown left vrf "". */
static int
holder_vrf(const char *root, const char *dev, char *vrf, size_t cap) {
    char path[PATH_MAX], target[PATH_MAX], kind[32];
    vrf[0] = 0;
    if (snprintf(path, sizeof path, "%s/sys/class/net/%s/master", root ? root : "", dev) >=
        (int)sizeof path) {
        return -ENAMETOOLONG;
    }
    const ssize_t len = sys_readlink(path, target, sizeof target - 1);
    const char *m = dev;
    if (len > 0) {
        target[len] = 0;
        const char *base = strrchr(target, '/');
        m = base ? base + 1 : target;
    } else if (len < 0 && errno != ENOENT) {
        return -errno;
    } else {
        struct stat st;
        snprintf(path, sizeof path, "%s/sys/class/net/%s", root ? root : "", dev);
        if (stat(path, &st) != 0) {
            return errno == ENOENT ? -ENODEV : -errno; /* the holder unreadable: unknown */
        }
    }
    const int r = link_kind(m, kind, sizeof kind);
    if (r < 0 && len <= 0) {
        return r; /* the holder's own kind is unknown: no master link to name */
    }
    if (r == 0 && strcmp(kind, "vrf")) {
        return 0;
    }
    const size_t ml = strlen(m);
    if (ml >= cap) {
        return r < 0 ? r : -ENAMETOOLONG;
    }
    memcpy(vrf, m, ml + 1); /* checked: GCC's -O1 builds cannot see it for snprintf */
    return r < 0 ? r : 1;
}

int
niqlr_sys_addr_master(const char *root,
                      int family,
                      const uint8_t addr[16],
                      char *ifname,
                      size_t ifcap,
                      char *master,
                      size_t mcap) {
    char names[64][IFNAMSIZ];
    if (!ifcap || !mcap) {
        return -EINVAL;
    }
    ifname[0] = master[0] = 0;
    int cut = 0;
    const int n = addr_holders(root, family, addr, names, 64, &cut);
    if (n < 0) {
        return n;
    }
    /* rc8.34: every holder must be in a VRF (rc8.33 took any master link, a bond's or a bridge's
     * too), and the first by name gives the answer; one in no VRF means the main local table has
     * the address (-ENOENT), whatever another holder's lookup gave; else a lookup that failed makes
     * the answer unknown (its -errno). rc8.34's re-review (entry 48): an unknown answer still names
     * the first holder by name whose VRF, or whose master of a kind the kernel could not give, was
     * read: where a bind may try once the main table proves not to have the address (before, it
     * named none). rc8.34.2 (CodeRabbit on #23525): a holder past the 64 kept may be in no VRF, so
     * where every one kept is in a VRF, a cut list is unknown (-E2BIG); rc8.34.1 gave the VRF.
     * rc8.34.5 (CodeRabbit 6405530601 O6): holders in two VRFs, each read, leave
     * which one a caller screened unsaid: -ENOTUNIQ, both names "" (rc8.34 took the first by
     * name's, which could be another than the screened card's). A holder in no VRF still makes it
     * the main table's (-ENOENT), as before. */
    int first = -1, unknown = 0, two = 0;
    char vrf[IFNAMSIZ], seen[IFNAMSIZ] = ""; /* seen: the first VRF read */
    for (int k = 0; k < n; ++k) {
        vrf[0] = 0; /* holder_vrf names a VRF or master only where it read one */
        const int r = holder_vrf(root, names[k], vrf, sizeof vrf);
        if (r == 0) {
            ifname[0] = master[0] = 0;
            return -ENOENT;
        }
        if (r < 0) {
            unknown = unknown ? unknown : r;
        } else if (!seen[0]) {
            memcpy(seen, vrf, sizeof seen); /* holder_vrf's cap is IFNAMSIZ, as seen's */
        } else if (strcmp(seen, vrf)) {
            two = 1;
        }
        if (first < 0 && vrf[0]) {
            if (strlen(vrf) >= mcap || strlen(names[k]) >= ifcap) {
                unknown = unknown ? unknown : -ENAMETOOLONG;
                continue;
            }
            snprintf(ifname, ifcap, "%s", names[k]);
            snprintf(master, mcap, "%s", vrf);
            first = k;
        }
    }
    if (two) {
        ifname[0] = master[0] = 0;
        return -ENOTUNIQ;
    }
    return unknown ? unknown : cut ? -E2BIG : first < 0 ? -ENOENT : 0;
}

/* rc8.34.7 (the VLAN point of CodeRabbit 6422212074's check, "V"): the netdevs the port's own GID
 * table names for IPv4 addr (gid_attrs/ndevs of each entry whose GID is addr, IPv4-mapped), each
 * once, into names (at most max): ib_core records there the netdev each RoCE address of the port
 * comes from, a VLAN on the function's netdev among them, which the function's netdevs (device/net)
 * do not list. The count, or -errno: a GID, or a matching entry's netdev, that could not be read
 * (absence, and EINVAL or ENODATA for an entry with no netdev or one removed between the reads,
 * aside, as topo_gids reads them), a name too long, or -E2BIG past max. */
static int
card_gid_netdevs(const char *root,
                 const char *dev,
                 int port,
                 const uint8_t addr[16],
                 char (*names)[IFNAMSIZ],
                 int max) {
    uint8_t want[16] = {0};
    want[10] = want[11] = 0xff;
    memcpy(want + 12, addr, 4);
    int n = 0;
    char path[256], b[128], nd[64];
    for (int i = 0; i < 1024; ++i) {
        snprintf(path, sizeof path, "/sys/class/infiniband/%s/ports/%d/gids/%d", dev, port, i);
        const int r = niqlr_sys_read(root, path, b, sizeof b);
        if (r == -ENOENT) {
            break;
        }
        if (r < 0) {
            if (niqlr_sys_absent(r)) {
                continue;
            }
            return r;
        }
        uint8_t g[16];
        if (parse_gid(b, g) < 0 || memcmp(g, want, 16)) {
            continue;
        }
        snprintf(path,
                 sizeof path,
                 "/sys/class/infiniband/%s/ports/%d/gid_attrs/ndevs/%d",
                 dev,
                 port,
                 i);
        const int rn = niqlr_sys_read(root, path, nd, sizeof nd);
        if (rn < 0 && (niqlr_sys_absent(rn) || rn == -EINVAL || rn == -ENODATA)) {
            continue;
        }
        if (rn < 0) {
            return rn;
        }
        if (rn == 0) {
            continue;
        }
        if (rn >= IFNAMSIZ) {
            return -ENAMETOOLONG;
        }
        int seen = 0;
        for (int k = 0; k < n && !seen; ++k) {
            seen = !strcmp(names[k], nd);
        }
        if (seen) {
            continue;
        }
        if (n == max) {
            return -E2BIG;
        }
        memcpy(names[n++], nd, (size_t)rn + 1);
    }
    return n;
}

/* niqlr_sys_card_vrf's one candidate c, a netdev of the card: where it holds addr (held, n), its
 * VRF joins the answer (found -1 none yet; ifname and master the first's); a second answer that
 * differs is -ENOTUNIQ (names cleared); a VRF that cannot be read, or a name too long, sets
 * unknown; one that is not among the holders listed sets missed (rc8.34.8: past a cut list, it may
 * hold addr). 0 or -ENOTUNIQ. */
static int
card_vrf_take(const char *root,
              const char *c,
              char (*held)[IFNAMSIZ],
              int n,
              int *found,
              int *unknown,
              int *missed,
              char *ifname,
              size_t ifcap,
              char *master,
              size_t mcap) {
    if (!c) {
        return 0;
    }
    int holds = 0;
    for (int h = 0; h < n && !holds; ++h) {
        holds = !strcmp(held[h], c);
    }
    if (!holds) {
        *missed = 1;
        return 0;
    }
    char vrf[IFNAMSIZ];
    const int r = holder_vrf(root, c, vrf, sizeof vrf);
    if (r < 0) {
        *unknown = *unknown ? *unknown : r;
        return 0;
    }
    if (*found >= 0 && (r != *found || (r && strcmp(vrf, master)))) {
        ifname[0] = master[0] = 0;
        return -ENOTUNIQ;
    }
    if (*found < 0) {
        if (strlen(c) >= ifcap || (r && strlen(vrf) >= mcap)) {
            *unknown = *unknown ? *unknown : -ENAMETOOLONG;
            return 0;
        }
        snprintf(ifname, ifcap, "%s", c);
        snprintf(master, mcap, "%s", r ? vrf : "");
        *found = r;
    }
    return 0;
}

/* rc8.34.5 (CodeRabbit 6405530601 O6): the VRF of RDMA device dev's port (1 or
 * more) where it holds IPv4 addr: among the netdevs of its function (niqlr_sys_card_netdevs) that
 * are that port's (niqlr_sys_port_netdev), the one holding addr, or the bond it is in, as the
 * pair's card address reads the card; rc8.34.7 (V), and the netdevs the port's own GID table
 * names for addr (card_gid_netdevs: a VLAN's), as the topology's card reads them (topo_gids). 1
 * with that holder in ifname and its VRF in master; 0 it is in no VRF (the main local table has
 * the address); -ENOENT the card holds no such address (or no port is named); -ENOTUNIQ two of its
 * holders are in different VRFs, or one in none; -E2BIG more than 64 netdevs hold addr and one of
 * the card's is not among those listed (rc8.34.8); else -errno unknown. */
int
niqlr_sys_card_vrf(const char *root,
                   const char *dev,
                   int port,
                   const uint8_t addr[16],
                   char *ifname,
                   size_t ifcap,
                   char *master,
                   size_t mcap) {
    if (!ifcap || !mcap) {
        return -EINVAL;
    }
    ifname[0] = master[0] = 0;
    if (port < 1) {
        return -ENOENT;
    }
    char held[64][IFNAMSIZ], names[NIQLR_CARD_NETDEVS][32];
    int cut = 0;
    const int n = addr_holders(root, 4, addr, held, 64, &cut);
    if (n < 0) {
        return n;
    }
    const int nn = niqlr_sys_card_netdevs(root, dev, names, NIQLR_CARD_NETDEVS);
    if (nn < 0) {
        return nn;
    }
    int found = -1, unknown = 0, missed = 0; /* found: holder_vrf's answer for the card's holder */
    for (int k = 0; k < nn; ++k) {
        char up[IFNAMSIZ];
        const int pn = niqlr_sys_port_netdev(root, names[k], port, up, sizeof up);
        if (pn == 0) {
            continue;
        }
        if (pn < 0) { /* its bond unknown: its own address alone, and the answer unsure */
            up[0] = 0;
            unknown = unknown ? unknown : pn;
        }
        const char *cand[2] = {names[k], up[0] ? up : NULL};
        for (int c = 0; c < 2; ++c) {
            if (card_vrf_take(root,
                              cand[c],
                              held,
                              n,
                              &found,
                              &unknown,
                              &missed,
                              ifname,
                              ifcap,
                              master,
                              mcap) < 0) {
                return -ENOTUNIQ;
            }
        }
    }
    /* rc8.34.7 (V): the netdevs the port's GID table names for addr (a VLAN's), the same way */
    char gnd[8][IFNAMSIZ];
    const int ng = card_gid_netdevs(root, dev, port, addr, gnd, 8);
    if (ng < 0) {
        unknown = unknown ? unknown : ng;
    }
    for (int g = 0; g < ng; ++g) {
        if (card_vrf_take(
                root, gnd[g], held, n, &found, &unknown, &missed, ifname, ifcap, master, mcap) <
            0) {
            return -ENOTUNIQ;
        }
    }
    /* rc8.34.8 (#21362 CodeRabbit 6426481599 O1): a holder list cut at 64 that lacks one of the
     * card's netdevs leaves that netdev unread: it may hold addr past the cut, in another VRF (its
     * VLAN, the 65th), so the answer is unknown (-E2BIG) before any VRF read from those listed.
     * rc8.34.5 to rc8.34.7 gave that VRF. Where every candidate is listed, the answer is whole. */
    if (unknown || (cut && missed)) {
        ifname[0] = master[0] = 0;
        return unknown ? unknown : -E2BIG;
    }
    return found >= 0 ? found : cut ? -E2BIG : -ENOENT;
}

int
niqlr_sys_nonlocal_bind(const char *root, int family) {
    char buf[16];
    const char *path =
        family == 6 ? "/proc/sys/net/ipv6/ip_nonlocal_bind" : "/proc/sys/net/ipv4/ip_nonlocal_bind";
    if (niqlr_sys_read(root, path, buf, sizeof buf) <= 0) {
        return -1;
    }
    char *end;
    const long v = strtol(buf, &end, 10);
    return end == buf || v < 0 ? -1 : v != 0;
}

/* ------------------------------------------------------------ topology
 * GPUs and RDMA ports from sysfs, and the PCIe distance between them from their sysfs paths (the
 * chain of PCI functions from the root port down). See niql_remote_topology() for the rule. */
#define TOPO_DEPTH 16

typedef struct topo_pci {
    char root[32]; /* "pci0005:40", "" unknown */
    char chain[TOPO_DEPTH][32]; /* root port ... the function itself */
    int n;
    /* rc8.34's re-review (entry 102), a GPU's: TOPO_OOM_NUMA, TOPO_OOM_PATH where its NUMA node or
     * its PCI path could not be read for want of memory */
    int oom;
} topo_pci;

#define TOPO_OOM_NUMA 1
#define TOPO_OOM_PATH 2

/* rc8.34's re-review (entry 112): whether RDMA device dev's PCI function may be bdf, where its PCI
 * path could not be read: by its device link's last part. 1 it is, or the link could not be read
 * (it may be: as rc8.33, which never took such a function for a GPU); 0 it is not, or there is no
 * link. */
static int
card_fn_may_be(const char *root, const char *dev, const char *bdf) {
    char path[512], target[512];
    if (snprintf(path, sizeof path, "%s/sys/class/infiniband/%s/device", root ? root : "", dev) >=
        (int)sizeof path) {
        return 1;
    }
    const ssize_t len = sys_readlink(path, target, sizeof target - 1);
    if (len < 0) {
        return errno != ENOENT;
    }
    target[len] = 0;
    const char *base = strrchr(target, '/');
    return !strcmp(base ? base + 1 : target, bdf);
}

/* rc8.34's re-review (entries 106 and 110): a PCI function whose vendor or class could not be read
 * for want of memory, so it may be a GPU: its address and PCI path (path_oom where that could not
 * be read either, for want of memory). TOPO_UNK at most: past them, the last stands for any. */
typedef struct topo_unk {
    char bdf[32];
    topo_pci pci;
    int path_oom;
} topo_unk;

#define TOPO_UNK 8

/* "dddd:bb:dd.f" with a domain of 4 or more hex digits. */
static int
is_bdf(const char *s) {
    const char *dot = strrchr(s, '.');
    const char *c2 = strrchr(s, ':');
    if (!dot || !c2 || c2 > dot || dot[1] == 0 || dot[2] != 0 || !isxdigit((unsigned char)dot[1])) {
        return 0;
    }
    const char *c1 = c2 - 3;
    if (c1 < s || *c1 != ':' || c2 - c1 != 3 || dot - c2 != 3 || c1 - s < 4) {
        return 0;
    }
    for (const char *q = s; q < dot; ++q) {
        if (q != c1 && q != c2 && !isxdigit((unsigned char)*q)) {
            return 0;
        }
    }
    return 1;
}

/* A PCI address in the form sysfs names it: lower case, the domain as 4 hex digits when it fits
 * (NVML prints 8). 0, or -EINVAL. */
static int
norm_bdf(const char *in, char *out, size_t cap) {
    unsigned long dom;
    unsigned bus, dev, fn;
    char tail;
    if (!in || sscanf(in, "%lx:%x:%x.%x%c", &dom, &bus, &dev, &fn, &tail) != 4 || bus > 0xff ||
        dev > 0x1f || fn > 7) {
        return -EINVAL;
    }
    snprintf(out, cap, "%04lx:%02x:%02x.%x", dom, bus, dev, fn);
    return 0;
}

/* The PCI chain that rel (a path under root) resolves to; n 0 when it does not resolve into
 * /sys/devices/pci*. 0, or (rc8.34's re-review, entry 93) -ENOMEM where a path could not be
 * resolved for want of memory. */
static int
topo_pci_of(const char *root, const char *rel, topo_pci *out) {
    memset(out, 0, sizeof *out);
    char path[1024], real[PATH_MAX], rootreal[PATH_MAX] = "";
    if (snprintf(path, sizeof path, "%s%s", root ? root : "", rel) >= (int)sizeof path) {
        return 0;
    }
    if (!sys_realpath(path, real) || (root && *root && !realpath(root, rootreal))) {
        return errno == ENOMEM ? -ENOMEM : 0;
    }
    size_t rl = strlen(rootreal);
    if (strncmp(real, rootreal, rl) != 0) {
        return 0;
    }
    const char *p = strstr(real + rl, "/sys/devices/pci");
    if (!p) {
        return 0;
    }
    p += strlen("/sys/devices/");
    const char *e = strchr(p, '/');
    size_t len = e ? (size_t)(e - p) : strlen(p);
    if (len >= sizeof out->root) {
        return 0;
    }
    memcpy(out->root, p, len);
    out->root[len] = 0;
    while (e && out->n < TOPO_DEPTH) {
        p = e + 1;
        e = strchr(p, '/');
        len = e ? (size_t)(e - p) : strlen(p);
        char part[32];
        if (len >= sizeof part) {
            break;
        }
        memcpy(part, p, len);
        part[len] = 0;
        if (!is_bdf(part)) {
            break;
        }
        snprintf(out->chain[out->n++], sizeof out->chain[0], "%s", part);
    }
    return 0;
}

/* PCIe distance between two functions; numa: their NUMA nodes (-1 unknown). */
static int
topo_dist(const topo_pci *a, int numa_a, const topo_pci *b, int numa_b) {
    if (!a->n || !b->n) {
        return NIQL_REMOTE_DIST_UNKNOWN;
    }
    if (strcmp(a->root, b->root) != 0) {
        if (numa_a < 0 || numa_b < 0) {
            return NIQL_REMOTE_DIST_UNKNOWN;
        }
        return numa_a == numa_b ? NIQL_REMOTE_DIST_NODE : NIQL_REMOTE_DIST_SYS;
    }
    int k = 0; /* common bridges, from the root port down (the functions themselves excluded) */
    while (k < a->n - 1 && k < b->n - 1 && !strcmp(a->chain[k], b->chain[k])) {
        ++k;
    }
    if (k == 0) {
        return NIQL_REMOTE_DIST_PHB; /* different root ports of one root */
    }
    /* Bridges between each function and the deepest common one: two (a switch's downstream ports
     * on either side of its upstream port) or fewer is one switch. */
    int hops = (a->n - 1 - k) + (b->n - 1 - k);
    return hops <= 2 ? NIQL_REMOTE_DIST_PIX : NIQL_REMOTE_DIST_PXB;
}

static int
read_hex(const char *root, const char *path, unsigned long *v) {
    char b[64];
    const int r = niqlr_sys_read(root, path, b, sizeof b);
    if (r < 0) {
        return r; /* rc8.34's re-review (entry 93): its errno, for an out of memory */
    }
    char *end;
    *v = strtoul(b, &end, 16);
    return end == b ? -1 : 0;
}

/* NVIDIA display or 3D controllers under /sys/bus/pci/devices, by address. 0 (none when the
 * directory is absent), or -errno: rc8.32 (#23525 N10) -ENOMEM, and (#21362 O4) the listing's
 * error. Every PCI function is read: rc8.31 stopped at 1024 in directory order, so a host with more
 * (SR-IOV's virtual functions) could miss its GPU with nothing said. */
static int
topo_gpus(const char *root,
          niql_remote_topo *t,
          topo_pci *pci,
          const char *want,
          topo_unk *unk,
          int *nunk,
          int *want_unk) {
    char path[512];
    snprintf(path, sizeof path, "%s/sys/bus/pci/devices", root ? root : "");
    DIR *d = dir_open(path);
    if (!d) {
        return errno == ENOENT || errno == ENOTDIR ? 0 : -errno;
    }
    size_t cap = 1024;
#if NIQL_TEST_HOOKS
    if (g_gpu_list_start) {
        cap = g_gpu_list_start;
    }
#endif
    char(*names)[32] = niql__calloc(cap, 32);
    int n = 0, err = 0;
    struct dirent *e;
    while (names && (e = dir_next(d, &err)) != NULL) {
        size_t len = strnlen(e->d_name, 32);
        if (len >= 32 || !is_bdf(e->d_name)) {
            continue;
        }
        if ((size_t)n == cap) {
            char(*more)[32] = realloc(names, cap * 2 * 32);
            if (!more) {
                free(names);
                names = NULL;
                break;
            }
            names = more;
            cap *= 2;
        }
        memcpy(names[n++], e->d_name, len + 1); /* PCI addresses are 12 bytes */
    }
    dir_close(d);
    if (!names) {
        return -ENOMEM;
    }
    if (err) {
        free(names);
        return -err;
    }
    qsort(names, (size_t)n, 32, cmp_name);
    /* rc8.34's re-review (entries 93, 102, 106, 110 and 111): a GPU's NUMA node or PCI path that
     * could not be read for want of memory is left unknown and marked (pci[].oom); a function whose
     * vendor or class could not be (it may be a GPU) goes to unk[] with its PCI path (*nunk), and
     * *want_unk is set where it is the one want names (NULL: none). topo_run fails the call for
     * the caller's own GPU, or where the GPU it names may be such a function, and otherwise refuses
     * only where such a GPU's or function's pairing could change the caller's choice (a node never
     * decides a pairing). d83ae598 failed the call for every caller on a vendor or class read,
     * f4f42cb9 also on any GPU's node or path; 8521e535 for any named GPU not found. */
    *nunk = 0;
    *want_unk = 0;
    for (int i = 0; i < n; ++i) {
        unsigned long vendor = 0, cls = 0;
        snprintf(path, sizeof path, "/sys/bus/pci/devices/%s/vendor", names[i]);
        int r = read_hex(root, path, &vendor);
        if (r == 0 && vendor == 0x10de) {
            snprintf(path, sizeof path, "/sys/bus/pci/devices/%s/class", names[i]);
            r = read_hex(root, path, &cls);
        }
        if (r == -ENOMEM) {
            *want_unk |= want && !strcmp(names[i], want);
            /* entry 110: past TOPO_UNK, the last stands for any, its path unknown */
            const int over = *nunk == TOPO_UNK;
            topo_unk *u = &unk[over ? TOPO_UNK - 1 : (*nunk)++];
            snprintf(u->bdf, sizeof u->bdf, "%s", names[i]);
            snprintf(path, sizeof path, "/sys/bus/pci/devices/%s", names[i]);
            u->path_oom = over || topo_pci_of(root, path, &u->pci) == -ENOMEM;
        }
        if (r < 0 || vendor != 0x10de || ((cls >> 8) != 0x0302 && (cls >> 8) != 0x0300)) {
            continue;
        }
        if (t->ngpus == NIQL_REMOTE_TOPO_GPUS) {
            t->truncated = 1;
            break;
        }
        niql_remote_gpu *g = &t->gpus[t->ngpus];
        snprintf(g->pci, sizeof g->pci, "%s", names[i]);
        int v;
        snprintf(path, sizeof path, "/sys/bus/pci/devices/%s/numa_node", names[i]);
        r = read_int(root, path, &v);
        g->numa = r == 0 ? v : -1;
        g->card = -1;
        g->dist = NIQL_REMOTE_DIST_UNKNOWN;
        snprintf(path, sizeof path, "/sys/bus/pci/devices/%s", names[i]);
        const int pr = topo_pci_of(root, path, &pci[t->ngpus]);
        pci[t->ngpus].oom =
            (r == -ENOMEM ? TOPO_OOM_NUMA : 0) | (pr == -ENOMEM ? TOPO_OOM_PATH : 0);
        t->ngpus++;
    }
    free(names);
    return 0;
}

static int
is_link_local6(const uint8_t g[16]) {
    return g[0] == 0xfe && (g[1] & 0xc0) == 0x80;
}

static int
is_v4_mapped(const uint8_t g[16]) {
    return !memcmp(g, "\0\0\0\0\0\0\0\0\0\0\xff\xff", 12);
}

/* A list of netdev names, at most TOPO_NDS: the host's for each never rule, and each card's for the
 * rules. full: a name did not fit, so the list is not complete. */
#define TOPO_NDS 64

typedef struct topo_nds {
    int n, full;
    /* rc8.34.4 (CodeRabbit on #21362, F6): a card's: the errno of its netdevs listing that failed
     * (full); 0 where its netdevs are only more than the list holds */
    int full_err;
    /* rc8.34 (review entry 30), a card that could not be read (scan_card): the -errno of its port's
     * state or of its device's ports listing (0: read whole), whether its netdevs may be more than
     * these (unread: port 0, or GIDs not read whole), the GID it would use (port 0: one, unknown),
     * and what it would have been for the caller (scan_rank: why, and tier with X_OK; nearer: its
     * GPU's card nearer than the GPU's nearest readable one, which it would have outranked) */
    int scan, scan_unread, scan_gid, scan_why, scan_tier, scan_nearer;
    /* rc8.34's re-review (entries 93 and 98, main's call (b)): which of its own facts ran out of
     * memory (OWN_*), not its port's state or ports listing; 0 none. rc8.34.2: OWN_GIDS too where
     * its GIDs could not be read for another cause, scan then that cause (scan_keep). Entry 105:
     * such a card's port state was read, scan_active (1 ACTIVE). rc8.34.8: scan_def, the own fact
     * whose read failed for a definite cause (OWN_GIDS, or OWN_VRF: a GID's netdev's master link),
     * scan's; 0 none (memory alone); scan_oom, those of scan_own that ran out of memory */
    int scan_own, scan_active, scan_def, scan_oom;
    /* rc8.34's re-review (entries 64's reason and 76), the storage scan's list: name k came from
     * the plain route query standing in for nexthop object plain_id[k], which could not be read
     * (plain_err[k], its -errno; 0: not so, the route's own next hops) */
    uint32_t plain_id[TOPO_NDS];
    int plain_err[TOPO_NDS];
    char name[TOPO_NDS][32];
} topo_nds;

/* rc8.34's re-review (entries 93, 98 and 99): a card's own facts, read once (topo_run), that ran
 * out of memory (topo_nds.scan_own): its PCI path, its NUMA node, a GID or its netdev or type, a
 * GID's netdev's master or that master's kind (its VRF), its function's netdevs listing. */
#define OWN_PCI 1
#define OWN_NUMA 2
#define OWN_GIDS 4
#define OWN_VRF 8
#define OWN_NDS 16

static void
nds_add(topo_nds *s, const char *name, size_t len) {
    if (!len) {
        return;
    }
    for (int k = 0; k < s->n; ++k) {
        if (strlen(s->name[k]) == len && !strncmp(s->name[k], name, len)) {
            return;
        }
    }
    if (len >= sizeof s->name[0] || s->n == TOPO_NDS) {
        s->full = 1;
        return;
    }
    memcpy(s->name[s->n], name, len);
    s->name[s->n][len] = 0;
    s->n++;
}

static int
nds_find(const topo_nds *s, const char *name, size_t len) {
    for (int k = 0; k < s->n; ++k) {
        if (strlen(s->name[k]) == len && !strncmp(s->name[k], name, len)) {
            return k;
        }
    }
    return -1;
}

static int
nds_has(const topo_nds *s, const char *name, size_t len) {
    return nds_find(s, name, len) >= 0;
}

/* A netdev of a card: into its list for the rules (nds), and into its reported list
 * (niql_remote_card.netdevs, comma-separated, once), which keeps only the whole names that fit. */
static void
card_netdev(niql_remote_card *c, topo_nds *nds, const char *name, size_t len) {
    nds_add(nds, name, len);
    if (!len || len >= 32) {
        return;
    }
    size_t have = strlen(c->netdevs);
    for (const char *p = c->netdevs; *p;) {
        size_t l = strcspn(p, ",");
        if (l == len && !strncmp(p, name, len)) {
            return;
        }
        p += l;
        p += *p == ',';
    }
    if (have + (have ? 1 : 0) + len >= sizeof c->netdevs) {
        return;
    }
    if (have) {
        c->netdevs[have++] = ',';
    }
    memcpy(c->netdevs + have, name, len);
    c->netdevs[have + len] = 0;
}

static int
is_l3_master(const char *root, const char *m, int *oom);

/* rc8.34's re-review (entries 93 and 103): netdev's L3 master (its VRF) into master (mcap bytes, ""
 * none), as the topology's GIDs and describe's address read it, so the two never disagree. 0, or
 * -errno where its master link could not be read (ENOENT, no master link: none, 0), or -ENOMEM
 * where the master's kind could not be read for want of memory; a kind otherwise unknown is a VRF
 * (is_l3_master). */
static int
vrf_master(const char *root, const char *netdev, char *master, size_t mcap) {
    char path[1024], target[1024];
    master[0] = 0;
    if (snprintf(path, sizeof path, "%s/sys/class/net/%s/master", root ? root : "", netdev) >=
        (int)sizeof path) {
        return 0; /* as before: no master link to read */
    }
    const ssize_t len = sys_readlink(path, target, sizeof target - 1);
    if (len < 0) {
        return errno == ENOENT ? 0 : -errno;
    }
    target[len] = 0;
    const char *base = strrchr(target, '/');
    base = base ? base + 1 : target;
    const size_t bl = strnlen(base, mcap);
    int oom = 0;
    if (bl < mcap && is_l3_master(root, base, &oom)) {
        memcpy(master, base, bl + 1);
    }
    return oom ? -ENOMEM : 0;
}

/* One port's GIDs, every entry of its table: IB, GID 0; Ethernet, its RoCE v2 GIDs other than
 * link-local ones, each with its netdev and that netdev's VRF. Every non-zero GID's netdev (VLANs
 * included) joins the card's netdevs, and a usable GID's netdev in an L3 master is the card's VRF
 * evidence. Then the GID an endpoint uses: IB 0; Ethernet, the GID of local_ip, else the first IPv4
 * one, else the first IPv6 one, on a netdev; -1 none. gids[] reports the first usable GIDs, the
 * one an endpoint uses always among them (past the last slot, it takes that slot). rc8.34's
 * re-review (entries 93 and 98): *oom (NULL: not wanted) gets OWN_GIDS where a GID, its netdev or
 * its type ran out of memory, and OWN_VRF where a netdev's master or the master's kind did
 * (vrf_master, as describe's address reads it, entry 103). rc8.34.8 (#21362, the RoCE side of B's
 * unread-VRF fix): *verr (NULL: not wanted) gets the first -errno for which a usable GID's netdev's
 * master link could not be read, other than its absence (none) and ENOMEM (*oom): that GID's VRF is
 * unknown, never none (scan_keep). rc8.33 to rc8.34.7 read it as no master, so the card read as one
 * in no VRF, and a caller screened the main table's route for an address a VRF may hold. */
static void
topo_gids(const char *root,
          niql_remote_card *c,
          const uint8_t *want,
          topo_nds *nds,
          int *err,
          int *oom,
          int *verr) {
    char path[512], b[128];
    niql_remote_gid pick[3]; /* the first on a netdev: of local_ip, IPv4, IPv6 */
    int have[3] = {0, 0, 0};
    memset(pick, 0, sizeof pick);
    c->gid_index = -1;
    for (int i = 0; i < 1024; ++i) {
        snprintf(
            path, sizeof path, "/sys/class/infiniband/%s/ports/%d/gids/%d", c->device, c->port, i);
        int r = niqlr_sys_read(root, path, b, sizeof b);
        if (r == -ENOENT) {
            break;
        }
        if (r < 0 && err && !*err && !niqlr_sys_absent(r)) {
            *err = r; /* rc8.34 (review entry 30): scan_card's GIDs are not read whole */
        }
        if (oom && r == -ENOMEM) {
            *oom |= OWN_GIDS;
        }
        uint8_t g[16];
        static const uint8_t zero[16];
        if (r < 0 || parse_gid(b, g) < 0 || !memcmp(g, zero, 16)) {
            continue;
        }
        char nd[64] = "";
        snprintf(path,
                 sizeof path,
                 "/sys/class/infiniband/%s/ports/%d/gid_attrs/ndevs/%d",
                 c->device,
                 c->port,
                 i);
        const int rn = niqlr_sys_read(root, path, nd, sizeof nd);
        if (oom && rn == -ENOMEM) {
            *oom |= OWN_GIDS;
        }
        if (rn >= 0) {
            card_netdev(c, nds, nd, strnlen(nd, sizeof nd));
        } else if (err && !*err && !niqlr_sys_absent(rn) && rn != -EINVAL && rn != -ENODATA) {
            /* rc8.34's re-review (entry 60): ib_core answers EINVAL for a GID with no netdev (every
             * InfiniBand GID): none, not a failed read. rc8.34.3 (the rc8.34.2 review's backlog):
             * so is ENODATA, which a kernel can pass on from rdma_get_gid_attr for a GID removed
             * between this read and the GID's own; mainline answers EINVAL there. */
            *err = rn;
        }
        snprintf(path,
                 sizeof path,
                 "/sys/class/infiniband/%s/ports/%d/gid_attrs/types/%d",
                 c->device,
                 c->port,
                 i);
        int type = 1;
        const int rt = niqlr_sys_read(root, path, b, sizeof b);
        if (rt >= 0 && !strcmp(b, "RoCE v2")) {
            type = 2;
        }
        if (oom && rt == -ENOMEM) {
            *oom |= OWN_GIDS;
        }
        if (c->link_layer == 1 ? i != 0 : (type != 2 || is_link_local6(g))) {
            continue;
        }
        niql_remote_gid x;
        memset(&x, 0, sizeof x);
        x.index = i;
        x.type = type;
        memcpy(x.gid, g, 16);
        size_t ndlen = strnlen(nd, sizeof x.netdev);
        if (ndlen < sizeof x.netdev) {
            memcpy(x.netdev, nd, ndlen + 1); /* netdev names are < 16 bytes (IFNAMSIZ) */
        }
        if (x.netdev[0]) {
            const int vr = vrf_master(root, x.netdev, x.master, sizeof x.master);
            if (vr == -ENOMEM && oom) {
                *oom |= OWN_VRF;
            } else if (vr < 0 && vr != -ENOMEM && verr && !*verr) {
                *verr = vr; /* rc8.34.8: unknown, not none (rc8.33 to rc8.34.7: no master) */
            }
            if (x.master[0]) {
                c->flags |= NIQL_REMOTE_CF_L3MASTER;
            }
        }
        if (c->ngids < NIQL_REMOTE_TOPO_GIDS) {
            c->gids[c->ngids++] = x;
        }
        if (c->link_layer != 1 && x.netdev[0]) {
            const int k[3] = {want && !memcmp(g, want, 16), is_v4_mapped(g), !is_v4_mapped(g)};
            for (int j = 0; j < 3; ++j) {
                if (k[j] && !have[j]) {
                    pick[j] = x;
                    have[j] = 1;
                }
            }
        }
    }
    if (c->link_layer == 1) {
        c->gid_index = c->ngids ? 0 : -1;
        return;
    }
    const niql_remote_gid *ch = have[0] ? &pick[0] : have[1] ? &pick[1] : have[2] ? &pick[2] : NULL;
    if (!ch) {
        return;
    }
    c->gid_index = ch->index;
    for (int k = 0; k < c->ngids; ++k) {
        if (c->gids[k].index == ch->index) {
            return;
        }
    }
    c->gids[c->ngids < NIQL_REMOTE_TOPO_GIDS ? c->ngids++ : NIQL_REMOTE_TOPO_GIDS - 1] = *ch;
}

/* An entry's port: len decimal digits naming 1 to 255 (verbs' port_num is 8 bits), else -1. */
static int
entry_port(const char *s, size_t len) {
    int port = 0;
    if (len < 1 || len > 3) {
        return -1;
    }
    for (size_t k = 0; k < len; ++k) {
        if (!isdigit((unsigned char)s[k])) {
            return -1;
        }
        port = port * 10 + (s[k] - '0');
    }
    return port >= 1 && port <= 255 ? port : -1;
}

/* The position of a card in a comma-separated list, -1 when no entry names it. An entry names a
 * device by its name, every port of it, or one port as "name:port" (NCCL's form, "mlx5_0:2"). An
 * entry whose port is not 1 to 255 names nothing, so it cannot widen the list. */
static int
list_pos(const char *list, const char *name, int port) {
    int pos = 0;
    size_t n = strlen(name);
    for (const char *p = list; *p;) {
        const char *e = strchr(p, ',');
        size_t len = e ? (size_t)(e - p) : strlen(p);
        if (len >= n && !strncmp(p, name, n) &&
            (len == n || (p[n] == ':' && entry_port(p + n + 1, len - n - 1) == port))) {
            return pos;
        }
        pos++;
        if (!e) {
            break;
        }
        p = e + 1;
    }
    return -1;
}

/* As list_pos, for a card whose ports could not be listed (rc8.34 review entry 30): the first
 * entry that names its device, whole or at any port. */
static int
list_pos_any(const char *list, const char *name) {
    int pos = 0;
    size_t n = strlen(name);
    for (const char *p = list; *p;) {
        const char *e = strchr(p, ',');
        size_t len = e ? (size_t)(e - p) : strlen(p);
        if (len >= n && !strncmp(p, name, n) &&
            (len == n || (p[n] == ':' && entry_port(p + n + 1, len - n - 1) > 0))) {
            return pos;
        }
        pos++;
        if (!e) {
            break;
        }
        p = e + 1;
    }
    return -1;
}

/* ---------------------------------------------- the host's signals for the never rules */

/* open for reading, as read_all_err and niqlr_sys_read open; NIQL_TEST_HOOKS: the armed read
 * (niql_test_set_read_fail, _n) fails here instead, with its errno. */
static int
file_open(const char *full) {
#if NIQL_TEST_HOOKS
    if (g_rc_path[0] && strstr(full, g_rc_path)) {
        ++g_rc_count;
    }
    if (armed_fail(full, g_rf_path, &g_rf_left, g_rf_err)) {
        return -1;
    }
#endif
    return open(full, O_RDONLY | O_CLOEXEC);
}

/* A whole file under root, NUL-terminated, at most max bytes; NULL when absent or unreadable (a
 * read error is never returned as a short or empty text), with rc8.32 (#21362 O3) its errno in *err
 * (NULL: not wanted; ENOENT: absent; ENOMEM: no room) and 0 there on success. Free it. */
static char *
read_all_err(const char *root, const char *path, size_t max, int *err) {
    char full[PATH_MAX];
    int e = 0;
    if (err) {
        *err = ENAMETOOLONG;
    }
    if (snprintf(full, sizeof full, "%s%s", root ? root : "", path) >= (int)sizeof full) {
        return NULL;
    }
    int fd = file_open(full);
    if (fd < 0) {
        if (err) {
            *err = errno;
        }
        return NULL;
    }
    size_t cap = 65536, len = 0;
    char *b = malloc(cap + 1);
    if (!b) {
        e = ENOMEM;
    }
    while (b) {
        ssize_t r = read(fd, b + len, cap - len);
        if (r < 0 && errno == EINTR) {
            continue;
        }
        if (r < 0) {
            e = errno;
            free(b);
            b = NULL;
            break;
        }
        if (r == 0) {
            break;
        }
        len += (size_t)r;
        if (len == cap) {
            if (cap >= max) {
                break;
            }
            size_t ncap = cap * 2 > max ? max : cap * 2;
            char *nb = realloc(b, ncap + 1);
            if (!nb) {
                e = ENOMEM;
                free(b);
                b = NULL;
                break;
            }
            b = nb;
            cap = ncap;
        }
    }
    close(fd);
    if (b) {
        b[len] = 0;
    }
    if (err) {
        *err = b ? 0 : e ? e : EIO;
    }
    return b;
}

static char *
read_all(const char *root, const char *path, size_t max) {
    return read_all_err(root, path, max, NULL);
}

/* rc8.34's re-review (entry 91): why a scan could not finish whole, as every cause adds to it: the
 * reason it shows (NULL none), and whether an out of memory (oom) and any other cause (other) were
 * among the causes. The shown reason is the first, but a cause other than an out of memory takes
 * the place of an out of memory's (text_oom), so the reason a caller shows names the definite
 * cause where there is one. An answer that rests on it reads "resources" only where out of memory
 * was its only cause (oom and not other), whatever order the causes came in. */
typedef struct scan_why {
    const char *text;
    int oom, other, text_oom;
} scan_why;

/* A cause: its reason text and err, the errno behind it (0: none, a cut or a full list). */
static void
why_add(scan_why *w, const char *text, int err) {
    if (!text) {
        return;
    }
    const int oom = err == ENOMEM;
    w->oom |= oom;
    w->other |= !oom;
    if (!w->text || (w->text_oom && !oom)) {
        w->text = text;
        w->text_oom = oom;
    }
}

/* Every cause of v, with its shown reason as one. */
static void
why_join(scan_why *w, const scan_why *v) {
    if (!v->text) {
        return;
    }
    w->oom |= v->oom;
    w->other |= v->other;
    if (!w->text || (w->text_oom && !v->text_oom)) {
        w->text = v->text;
        w->text_oom = v->text_oom;
    }
}

/* rtnetlink's route types (RTN_*, linux/rtnetlink.h) that the route readers tell apart */
#define RTNL_BROADCAST 3
#define RTNL_MULTICAST 5
#define RTNL_BLACKHOLE 6 /* RTN_BLACKHOLE, then RTN_UNREACHABLE and RTN_PROHIBIT */
#define RTNL_PROHIBIT 8
#define RTNL_THROW 9 /* RTN_THROW */

typedef struct topo_route {
    char ifname[32];
    uint32_t dest, mask; /* as /proc/net/route prints them: network order in memory */
    int metric;
    /* rc8.34.4 (F1): the route it is a next hop of: its own /proc/net/route line's index, which a
     * multipath route's other next hops (route4_more) share; a second route of the same
     * destination, mask and metric (one appended, which the kernel takes only after the first) is
     * a route of its own. rc8.34.9 (#21362 CodeRabbit 6427864113): with the marks, even where it
     * shares the first's first device; without them (its TOS unread), routes that /proc prints
     * alike share the first one's group, as before (route4_more_hops) */
    int group;
    /* rc8.34.8 (#21362 CodeRabbit 6426481599 O3 and O4, the main table too): what the
     * kernel's route dump says of the route behind the line, which /proc/net/route leaves out,
     * read only for gates c and d (topo_routes_x's marks): tos, its TOS (0: every TOS), and kind,
     * TOPO_RT_THROW or TOPO_RT_BLACKHOLE (/proc prints both as a route by "*"), else 0 */
    uint8_t tos, kind;
} topo_route;

#define TOPO_RT_THROW 1
#define TOPO_RT_BLACKHOLE 2

/* The main table's text is read whole up to ROUTES_MAX bytes: its header and 8191 routes, in the
 * kernel's 128-byte lines. read_all is asked for one byte more, so a table of exactly ROUTES_MAX
 * reads whole and only a longer one is cut. A table not read whole leaves what a scan through it
 * did not mark unchecked, never clean. */
#define ROUTES_MAX (1u << 20)
#define ROUTES_LONG "the route table is longer than 1 MiB"
#define ROUTES_UNREAD "the route table could not be read"
/* rc8.34.4 (CodeRabbit on #21362, F1): the kernel's route dump, which names every next hop of a
 * multipath route (/proc/net/route prints its first only), could not be read whole. */
#define ROUTES_HOPS "the route table's next hops could not all be read"

/* A main-table route of the kernel's dump (route4_dump), each that /proc/net/route prints (all
 * types but broadcast and multicast), in the dump's order: its destination and mask as /proc
 * prints them, its metric, its next hops' devices (nh 0: none, a route /proc prints by "*", unless
 * lo), more where /proc leaves some out (more than one, or a nexthop object's), lo for a route on
 * a blackhole nexthop object whose device the dump does not name (the loopback, which /proc prints
 * by name), its TOS and its type (RTN_*). rc8.34.9 (#21362 CodeRabbit 6427864113): one function
 * for the next hops and the marks, so each route's line is claimed once for both; rc8.34.8 read
 * them by two. */
typedef void (*route4_fn)(void *arg,
                          uint32_t dest,
                          uint32_t mask,
                          int metric,
                          const uint32_t *ifx,
                          int nh,
                          int more,
                          int lo,
                          uint8_t tos,
                          uint8_t type);
static int
route4_dump_wanted(const char *root);
static int
route4_dump(route4_fn fn, void *arg);

/* rc8.34.4 (F1): topo_routes' list, grown by a multipath route's other next hops, each an entry
 * with the route's destination, mask and metric, in the group of the /proc/net/route line that
 * printed the route, or a group of its own past them (next_group) when /proc printed none; and a
 * default route's, its defaults. err: the first failure, a next hop whose netdev is unknown, a
 * line that does not show its route (the table changed between the two reads) or no memory
 * (-errno). rc8.34.9 (#21362 CodeRabbit 6427864113): the line that printed a route is the one it
 * claims (route4_more_route), not the first of its key with its first device. */
typedef struct route4_more {
    const char *root;
    topo_route *r;
    int n, cap;
    topo_nds *defaults;
    int next_group, err;
    /* rc8.34.8: /proc's lines, the first nproc of r; claimed, one byte each, set once a dump route
     * has claimed the line (rc8.34.9: every route, for its next hops as for the marks), and low,
     * the first line not claimed yet (the dump's order is /proc's, so the next route's line is low
     * itself unless the table changed); marks, whether the marks are wanted (rc8.34.10, R3: by
     * every reader), and merr, their first failure; alike (rc8.34.10, R3): the next hops of
     * routes /proc prints alike join the first TOS-0 one's group (topo_routes' readers), where
     * gates c and d keep each route's own group */
    int nproc;
    uint8_t *claimed;
    int low, merr, marks, alike;
} route4_more;

/* rc8.34.4 (F1): a route's next hops that /proc/net/route leaves out (route4_more_route), each an
 * entry in the group of line at, the one the route claimed; at -1, no line of its key left (the
 * table was cut, or grew since /proc was read): a group of its own. tos (rc8.34.10, R3): the
 * route's TOS. 0, or m->err's -errno. */
static int
route4_more_hops(route4_more *m,
                 uint32_t dest,
                 uint32_t mask,
                 int metric,
                 const uint32_t *ifx,
                 int nh,
                 int at,
                 uint8_t tos) {
    int group = -1;
    for (int h = 0; h < nh; ++h) {
        char name[IFNAMSIZ];
        const int nr = niqlr_sys_netdev_by_index(m->root, (long)ifx[h], name, sizeof name);
        if (nr < 0) {
            return m->err = nr;
        }
        const size_t len = strlen(name);
        if (h == 0 && at < 0) {
            group = m->next_group++;
        } else if (h == 0) { /* the route /proc printed: the line it claimed */
            if (m->r[at].metric != metric || strcmp(m->r[at].ifname, name)) {
                /* rc8.34.5 (CodeRabbit 6405530601 O1): /proc printed this route with another
                 * first hop: the table changed between the two reads (a route replaced by
                 * others), and its stale line would win route_best's tie while the new hops read
                 * clean. Not one table: what the scan did not mark is unchecked. rc8.34.9: the
                 * line it claimed, which must show its metric too (rc8.34.5 searched its key's
                 * lines of its metric for one with its first hop). */
                return m->err = -EAGAIN;
            }
            group = m->r[at].group;
            /* rc8.34.9 (#21362 CodeRabbit 6427864113): for gates c and d each route keeps its own
             * group, so a TOS route's mark stays on its own next hops; rc8.34.8 gave a later
             * route's next hops the first alike line's group, where that line's TOS mark or group
             * hid them from gate d. rc8.34.10 (R3): the other readers (alike) take the first TOS-0
             * route of those /proc prints alike, as the kernel's TOS-0 lookups do, and the next
             * hops of every TOS-0 one join its group (rc8.34.9's D1: an appended route's next hops
             * count with the first's); a route with a TOS keeps its own group, which they skip
             * (route_best). rc8.34.9 read no TOS there and joined every route printed alike. */
            for (int k = 0; k < at && m->alike && !tos; ++k) {
                if (m->r[k].dest == dest && m->r[k].mask == mask && m->r[k].metric == metric &&
                    !m->r[k].tos && !strcmp(m->r[k].ifname, name)) {
                    group = m->r[k].group;
                    break;
                }
            }
        }
        if (dest == 0 && mask == 0) {
            nds_add(m->defaults, name, len);
        }
        int have = 0;
        for (int k = 0; k < m->n && !have; ++k) {
            have = m->r[k].group == group && !strcmp(m->r[k].ifname, name);
        }
        if (have) {
            continue;
        }
        if (m->n == m->cap) {
            const int cap = m->cap ? 2 * m->cap : 16;
            topo_route *g = realloc(m->r, (size_t)cap * sizeof *g);
            if (!g) {
                return m->err = -ENOMEM;
            }
            m->r = g;
            m->cap = cap;
        }
        topo_route *t = &m->r[m->n++];
        memset(t, 0, sizeof *t);
        memcpy(t->ifname, name, len + 1); /* IFNAMSIZ fits ifname */
        t->dest = dest;
        t->mask = mask;
        t->metric = metric;
        t->group = group;
    }
    return 0;
}

/* rc8.34.8 (#21362 CodeRabbit 6426481599 O3 and O4, the main table too): gates c and d's
 * marks, from the dump topo_routes reads anyway, for a route that claimed line at (-1: none left;
 * route4_more_route). The line must show its metric and, for a route by no device, "*" (else the
 * table changed between the two reads: -EAGAIN). A route with a TOS, a throw route and a blackhole
 * route mark their line, and the next hops route4_more_hops added to its group, with their TOS and
 * kind; such a route by a device must name the line's (else -EAGAIN; for one of more next hops,
 * route4_more_hops checked it). merr keeps the first failure. rc8.34.9 (R2): a route on a
 * blackhole nexthop object whose device the dump does not name (lo) is one by a device, the
 * loopback, whose name the line shows; rc8.34.8 took it as one by none, so under
 * nexthop_compat_mode 0 its line ("lo") failed the check and gates c and d read no route. */
static void
route4_more_mark(route4_more *m,
                 int at,
                 int metric,
                 const uint32_t *ifx,
                 int nh,
                 int more,
                 int lo,
                 uint8_t tos,
                 uint8_t type) {
    const uint32_t ifx0 = nh ? ifx[0] : 0;
    const int dev = ifx0 || lo;
    if (at < 0 || m->r[at].metric != metric || !dev != !strcmp(m->r[at].ifname, "*")) {
        m->merr = -EAGAIN;
        return;
    }
    const uint8_t kind = type == RTNL_THROW ? TOPO_RT_THROW :
        type == RTNL_BLACKHOLE              ? TOPO_RT_BLACKHOLE :
                                              0;
    if (!tos && !kind) {
        return;
    }
    if (ifx0 && !more) {
        char name[IFNAMSIZ];
        const int nr = niqlr_sys_netdev_by_index(m->root, (long)ifx0, name, sizeof name);
        if (nr < 0 || strcmp(name, m->r[at].ifname)) {
            m->merr = nr < 0 ? nr : -EAGAIN;
            return;
        }
    }
    for (int k = 0; k < m->n; ++k) {
        if (k == at || (k >= m->nproc && m->r[k].group == m->r[at].group)) {
            m->r[k].tos = tos;
            m->r[k].kind = kind;
        }
    }
}

/* rc8.34.9 (#21362 CodeRabbit 6427864113): one route of the dump (route4_fn). The kernel lists a
 * table's routes in one order, in /proc/net/route and in its dump alike, so the dump's k-th
 * main-table route of a destination and mask printed /proc's k-th line of them: the route claims
 * that line, the first of its key not claimed yet, once, and its next hops (route4_more_hops) and
 * its marks (route4_more_mark) both take it. rc8.34.8 claimed lines for the marks alone, after the
 * next hops had found theirs by key and first device. */
static void
route4_more_route(void *arg,
                  uint32_t dest,
                  uint32_t mask,
                  int metric,
                  const uint32_t *ifx,
                  int nh,
                  int more,
                  int lo,
                  uint8_t tos,
                  uint8_t type) {
    route4_more *m = arg;
    if (m->err) {
        return;
    }
    while (m->low < m->nproc && m->claimed[m->low]) {
        m->low++;
    }
    int at = -1;
    for (int k = m->low; k < m->nproc && at < 0; ++k) {
        if (!m->claimed[k] && m->r[k].dest == dest && m->r[k].mask == mask) {
            at = k;
        }
    }
    if (at >= 0) {
        m->claimed[at] = 1;
    }
    if (more && route4_more_hops(m, dest, mask, metric, ifx, nh, at, tos) < 0) {
        return;
    }
    if (m->marks && !m->merr) {
        route4_more_mark(m, at, metric, ifx, nh, more, lo, tos, type);
    }
}

#define ROUTES_MARKS "the route table's TOS and types could not all be read"

/* The main table's IPv4 routes (/proc/net/route) into *out, one entry per line of its text (free
 * it), and the netdevs of its default routes. The count, or -ENOMEM. *why: NULL when the whole
 * table was read, else why not: ROUTES_LONG (the table goes on past ROUTES_MAX: the routes after
 * it are unread) or ROUTES_UNREAD (the file could not be read, so no route is known, not even a
 * default). rc8.34's re-review (entry 91): w (NULL: not wanted) takes that cause. rc8.34.4
 * (CodeRabbit on #21362, F1): /proc/net/route prints a multipath route's first next hop only, so
 * the kernel's route dump (route4_dump) adds the others, each an entry of its own with the route's
 * destination, mask and metric, and a default route's to the defaults; a dump that cannot be read
 * whole leaves *why ROUTES_HOPS (what a scan did not mark is unchecked, never clean). A route of
 * one next hop keeps /proc's entry alone. A test tree reads /proc alone unless the dump's
 * stand-in is set (niql_test_set_rtnl_dump). rc8.34.8: merr (NULL: not wanted) asks for gates c
 * and d's marks (route4_more_mark): each route's TOS and kind on its line; one that could not be
 * read leaves *merr its -errno (0: all read, or no dump to read them from). rc8.34.9: each route
 * of the dump claims its line once, for its next hops and its marks alike (route4_more_route).
 * rc8.34.10 (R3): alike, the grouping of topo_routes' readers (route4_more). */
static int
topo_routes_x(const char *root,
              topo_route **out,
              topo_nds *defaults,
              const char **why,
              scan_why *w,
              int *merr,
              int alike) {
    *out = NULL;
    *why = NULL;
    if (merr) {
        *merr = 0;
    }
    int err = 0;
    char *text = read_all_err(root, "/proc/net/route", ROUTES_MAX + 1, &err);
    if (!text) {
        *why = ROUTES_UNREAD;
        if (w) {
            why_add(w, ROUTES_UNREAD, err);
        }
        return 0;
    }
    if (strlen(text) > ROUTES_MAX) { /* a byte past it: more follow, the last line cut */
        *why = ROUTES_LONG;
        if (w) {
            why_add(w, ROUTES_LONG, 0);
        }
        char *nl = strrchr(text, '\n');
        if (nl) {
            nl[1] = 0;
        } else {
            text[0] = 0;
        }
    }
    size_t lines = 1;
    for (const char *c = text; *c; ++c) {
        lines += *c == '\n';
    }
    topo_route *r = calloc(lines, sizeof *r);
    if (!r) {
        free(text);
        return -ENOMEM;
    }
    int n = 0;
    char *save = NULL;
    for (char *line = strtok_r(text, "\n", &save); line; line = strtok_r(NULL, "\n", &save)) {
        char ifn[64];
        unsigned long dest, gw, mask;
        unsigned flags, refcnt, use;
        int metric;
        if (sscanf(line,
                   "%63s %lx %lx %x %u %u %d %lx",
                   ifn,
                   &dest,
                   &gw,
                   &flags,
                   &refcnt,
                   &use,
                   &metric,
                   &mask) != 8 ||
            !(flags & 0x1u)) {
            continue; /* the header, or not RTF_UP */
        }
        size_t len = strlen(ifn);
        if (dest == 0 && mask == 0) {
            nds_add(defaults, ifn, len);
        }
        if (len < sizeof r[n].ifname) { /* a line is one route at most: n < lines */
            memcpy(r[n].ifname, ifn, len + 1);
            r[n].dest = (uint32_t)dest;
            r[n].mask = (uint32_t)mask;
            r[n].metric = metric;
            r[n].group = n;
            n++;
        }
    }
    free(text);
    if (route4_dump_wanted(root)) { /* rc8.34.4 (F1): every next hop */
        route4_more m = {.root = root,
                         .r = r,
                         .n = n,
                         .cap = (int)lines,
                         .defaults = defaults,
                         .next_group = (int)lines,
                         .nproc = n,
                         .marks = merr != NULL,
                         .alike = alike};
        int dr = -ENOMEM; /* rc8.34.9: the claims (n bytes) serve the next hops too */
        if ((m.claimed = calloc(n ? (size_t)n : 1, 1))) {
            dr = route4_dump(route4_more_route, &m);
        } else {
            m.merr = -ENOMEM;
        }
        free(m.claimed);
        if (merr) {
            *merr = m.merr;
        }
        r = m.r;
        n = m.n;
        const int err = dr < 0 ? dr : m.err;
        if (err < 0) {
            if (!*why) {
                *why = ROUTES_HOPS;
            }
            if (w) {
                why_add(w, ROUTES_HOPS, -err);
            }
        }
    }
    *out = r;
    return n;
}

/* topo_routes_x for every caller but gates c and d (niqlr_sys_pin_facts): the storage scan, the
 * path check and the netdev check. rc8.34.10 (R3): with the marks too, so a route with a TOS is
 * none of theirs (route_best), as for the kernel's TOS-0 lookups, and the next hops of routes
 * /proc prints alike join the first TOS-0 one's group (alike). Marks that could not be read leave
 * the table not whole (ROUTES_MARKS): what a scan did not mark is unchecked, never clean, as for
 * the next hops (ROUTES_HOPS). rc8.34.9 read no marks there. */
static int
topo_routes(const char *root, topo_route **out, topo_nds *defaults, const char **why, scan_why *w) {
    int merr = 0;
    const int n = topo_routes_x(root, out, defaults, why, w, &merr, 1);
    if (n >= 0 && merr < 0) {
        if (!*why) {
            *why = ROUTES_MARKS;
        }
        if (w) {
            why_add(w, ROUTES_MARKS, -merr);
        }
    }
    return n;
}

/* The netdevs of IPv6 default routes (/proc/net/ipv6_route), other than lo and rejects, into
 * defaults. rc8.32 (#21362 O3): read as the main table is, so NULL when it was read whole (or is
 * absent: IPv6 off), else why not: ROUTES6_LONG (it goes on past ROUTES_MAX: a default after it is
 * unread) or ROUTES6_UNREAD (it exists but could not be read: no default is known). rc8.31 read
 * its first MiB and said nothing of the rest, nor of a file it could not read. */
#define ROUTES6_LONG "the IPv6 route table is longer than 1 MiB"
#define ROUTES6_UNREAD "the IPv6 route table could not be read"

static const char *
topo_defaults6(const char *root, topo_nds *defaults, scan_why *w) {
    int err = 0;
    char *text = read_all_err(root, "/proc/net/ipv6_route", ROUTES_MAX + 1, &err);
    if (!text) {
        if (w && err != ENOENT) {
            why_add(w, ROUTES6_UNREAD, err); /* rc8.34's re-review (entry 91): w takes the cause */
        }
        return err == ENOENT ? NULL : ROUTES6_UNREAD;
    }
    const char *why = NULL;
    if (strlen(text) > ROUTES_MAX) { /* a byte past it: more follow, the last line cut */
        why = ROUTES6_LONG;
        if (w) {
            why_add(w, ROUTES6_LONG, 0);
        }
        char *nl = strrchr(text, '\n');
        if (nl) {
            nl[1] = 0;
        } else {
            text[0] = 0;
        }
    }
    char *save = NULL;
    for (char *line = strtok_r(text, "\n", &save); line; line = strtok_r(NULL, "\n", &save)) {
        char dst[64], dlen[8], src[64], slen[8], hop[64], ifn[64];
        unsigned metric, ref, use, flags;
        if (sscanf(line,
                   "%63s %7s %63s %7s %63s %x %x %x %x %63s",
                   dst,
                   dlen,
                   src,
                   slen,
                   hop,
                   &metric,
                   &ref,
                   &use,
                   &flags,
                   ifn) == 10 &&
            !strcmp(dlen, "00") && strspn(dst, "0") == strlen(dst) && strcmp(ifn, "lo") &&
            !(flags & 0x0200u)) {
            nds_add(defaults, ifn, strlen(ifn));
        }
    }
    free(text);
    return why;
}

/* The entry of the longest matching route to ip (network order), the lowest metric, the first
 * listed; -1 none. rc8.34.10 (R3): a route with a TOS is none, as for the kernel's TOS-0 lookups
 * (topo_routes reads each route's TOS from the route dump; a table read without it has none). */
static int
route_best(const topo_route *r, int n, uint32_t ip) {
    int best = -1, bits = -1;
    for (int k = 0; k < n; ++k) {
        if (r[k].tos || (ip & r[k].mask) != r[k].dest) {
            continue;
        }
        int b = __builtin_popcount(r[k].mask);
        if (b > bits || (b == bits && r[k].metric < r[best].metric)) {
            best = k;
            bits = b;
        }
    }
    return best;
}

/* The netdev of the longest matching route to ip (network order); NULL none. */
static const char *
route_of(const topo_route *r, int n, uint32_t ip) {
    const int best = route_best(r, n, ip);
    return best >= 0 ? r[best].ifname : NULL;
}

/* rc8.34.4 (CodeRabbit on #21362, F1): every netdev of that route to fn: a multipath route's each
 * next hop (topo_routes lists them in its group). */
static void
route_each(const topo_route *r,
           int n,
           uint32_t ip,
           void (*fn)(void *arg, const char *ifn),
           void *arg) {
    const int best = route_best(r, n, ip);
    for (int k = 0; best >= 0 && k < n; ++k) {
        if (r[k].group == r[best].group) {
            fn(arg, r[k].ifname);
        }
    }
}

/* The storage scan's room: distinct file-system server addresses, and the mount table it reads
 * (asked for one byte more, as the route table: a table of exactly 8 MiB reads whole). */
#define STORAGE_IPS 256
#define STORAGE_MOUNTINFO_MAX (8u << 20)
/* Why every card or path it didn't mark is unchecked when the scan could not read every mount. */
#define STORAGE_SCAN_FULL "the mounts name more than 256 file-system servers"
#define STORAGE_SCAN_LONG "the mount table is longer than 8 MiB"
#define STORAGE_SCAN_UNREAD "the mount table could not be read"
/* rc8.31 (#23525 10): the servers' netdevs did not all fit the scan's list (TOPO_NDS), so a netdev
 * it dropped could reach one: what it didn't mark is unchecked too. */
#define STORAGE_SCAN_NDS "the file-system servers are reached through more than 64 netdevs"
/* rc8.34 (#23525 round 5's item 11): an IPv6 server's netdev could not be found: the IPv6 route
 * table is not whole (past 1 MiB, or unreadable), no route matches it, or a link-local address has
 * no scope. */
#define STORAGE_SCAN_ROUTE6 "a file-system server's IPv6 route could not be read"
/* rc8.34's review: the scan could not allocate its lists; the first candidate
 * said the mount table or a route could not be read. */
#define STORAGE_SCAN_NOMEM "the storage scan ran out of memory"
/* rc8.34's re-review (entry 37's cause): the storage rule's host addresses (the storage-network
 * guard's networks, the holders of a target's source) are not whole. */
#define STORAGE_SCAN_IFS "the host holds more than 256 IPv4 addresses"
#define STORAGE_SCAN_IFA "the host's IPv4 addresses could not be read"
/* rc8.34's re-review (entries 62, 65): under the storage rule, a card that could not be read whose
 * netdevs are not all known, and storage use that may be its: the storage networks the guard
 * compares may be more */
#define STORAGE_SCAN_CARD "a card that could not be read may hold a storage network"
/* rc8.34.4 (CodeRabbit on #21362, F6): a readable card whose netdevs are not all known */
#define STORAGE_SCAN_CARD_NDS \
    "a card whose netdevs could not all be listed may hold a storage network"
/* rc8.34.5 (CodeRabbit 6405530601 O4): a topology cut at NIQL_REMOTE_TOPO_CARDS ports, and a
 * storage mark that names no port or netdev of a card it holds: the mark may be a dropped card's */
#define STORAGE_SCAN_CUT "a storage mark names a port past the 256 the topology holds"
/* rc8.34's review: a Ceph mount whose monitors could not be read, so the netdevs that reach them
 * are unknown. rc8.34's re-review (entry 38): a mount with any monitor NIQL cannot read (a host
 * name, say: none is looked up), or with none; rc8.34 gave it only when neither its source nor a
 * mon_addr= option named one NIQL could read, so a host-name monitor beside a readable one was
 * dropped unsaid. */
#define STORAGE_SCAN_CEPH "a Ceph mount's monitors could not be read"
/* rc8.34's review: an NVMe-oF or iSER target's IPv6 netdev could not be found (as for a server). */
#define STORAGE_SCAN_TARGET6 "an NVMe-oF or iSER target's IPv6 route could not be read"
/* rc8.34's re-review (entry 36): the kernel could not be asked for an IPv6 server's or target's
 * route, so /proc/net/ipv6_route's longest match stood in (route6_each). */
#define STORAGE_SCAN_ROUTE6Q                                                                       \
    "the kernel could not be asked for an IPv6 route (/proc/net/ipv6_route's longest match stood " \
    "in)"
/* rc8.34's re-review (entry 64's reason): what route6_query adds to a mark's detail where the plain
 * route query stood in for a nexthop object that could not be read, then "%u: %s)", the object's
 * id and the errno's name: 57 characters at most, and no comma (det_add splits a list at commas).
 */
#define ROUTE6_PLAIN " by the plain query (nexthop "

/* rc8.34 (#23525 round 5's item 11): a file-system server's address, IPv4 or IPv6 (an IPv4-mapped
 * one reads as IPv4), and an IPv6 link-local address's scope (its interface, "" none). */
typedef struct fs_server {
    int family; /* 4 or 6 */
    uint8_t addr[16]; /* network order; IPv4 in the first 4 bytes */
    char scope[IFNAMSIZ];
} fs_server;

/* text (len bytes) as a server's address: IPv4, or IPv6, in brackets or not, with "%scope" or not.
 * 0, or -1 when it is none. */
static int
fs_server_of(const char *text, size_t len, fs_server *out) {
    char a[64];
    if (len >= 2 && text[0] == '[' && text[len - 1] == ']') {
        ++text;
        len -= 2;
    }
    memset(out, 0, sizeof *out);
    if (!len || len >= sizeof a) {
        return -1;
    }
    memcpy(a, text, len);
    a[len] = 0;
    if (inet_pton(AF_INET, a, out->addr) == 1) {
        out->family = 4;
        return 0;
    }
    char *pct = strchr(a, '%');
    if (pct) {
        *pct++ = 0;
        if (!*pct || strlen(pct) >= sizeof out->scope) {
            return -1;
        }
        snprintf(out->scope, sizeof out->scope, "%s", pct);
    }
    if (inet_pton(AF_INET6, a, out->addr) != 1) {
        return -1;
    }
    static const uint8_t mapped[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff};
    if (!memcmp(out->addr, mapped, sizeof mapped)) { /* ::ffff:a.b.c.d routes as IPv4 */
        memmove(out->addr, out->addr + 12, 4);
        memset(out->addr + 4, 0, 12);
        out->scope[0] = 0;
        out->family = 4;
        return 0;
    }
    out->family = 6;
    return 0;
}

typedef void (*fs_server_fn)(void *arg, const fs_server *s);

/* One Ceph monitor of n bytes at q ("addr", "addr:port", or "[addr]:port" for IPv6), to fn: 1, or 0
 * when it is no address. */
static int
fs_ceph_mon(const char *q, size_t n, fs_server_fn fn, void *arg) {
    fs_server s;
    const char *rb = n && *q == '[' ? memchr(q, ']', n) : NULL;
    size_t c = 0;
    while (c < n && q[c] != ':') {
        ++c;
    }
    if (rb ? fs_server_of(q, (size_t)(rb - q) + 1, &s) == 0 :
             fs_server_of(q, n, &s) == 0 || fs_server_of(q, c, &s) == 0) {
        fn(arg, &s);
        return 1;
    }
    return 0;
}

/* Each server a mount names, to fn; no name is looked up. A Lustre source's NIDs ("addr@net", split
 * by ',' and ':' up to ":/fsname"; an IPv6 address bare or in brackets), each NFS, CIFS or SMB3
 * addr=, and each Ceph monitor (fs_ceph_mon): in the source, split by ',' up to ":/" (the old
 * syntax), and in the option mon_addr=, split by '/' (rc8.34's review: Linux 5.17's new syntax,
 * "name@fsid.fs=/path", names no monitor in its source; the kernel requires mon_addr= with it and
 * shows the option as given). rc8.34: one reader for topo_storage and stor_mounts; rc8.33's two
 * read IPv4 alone, and an IPv6 server was dropped, unmarked and unsaid (a Lustre NID kept only its
 * last group, a Ceph monitor was cut at its first ':'). The count given to fn; -1 for a Ceph mount
 * that names a monitor NIQL cannot read, or none (STORAGE_SCAN_CEPH), its readable monitors given
 * to fn all the same. rc8.34's re-review (entry 38): rc8.34 returned the count alone, and both
 * callers gave the reason only for a count of 0. */
static int
fs_servers(const char *fstype, const char *source, const char *opts, fs_server_fn fn, void *arg) {
    fs_server s;
    int got = 0;
    if (!strcmp(fstype, "lustre")) {
        const char *stop = strstr(source, ":/");
        const char *end = stop ? stop : source + strlen(source);
        for (const char *q = source; q < end;) {
            const char *at = memchr(q, '@', (size_t)(end - q));
            if (!at) {
                break;
            }
            if (fs_server_of(q, (size_t)(at - q), &s) == 0) {
                fn(arg, &s);
                ++got;
            }
            q = at + 1;
            while (q < end && isalnum((unsigned char)*q)) {
                ++q; /* the network: tcp, o2ib1 */
            }
            q += q < end; /* the ',' or ':' after it */
        }
    } else if (!strncmp(fstype, "nfs", 3) || !strcmp(fstype, "cifs") || !strcmp(fstype, "smb3")) {
        for (const char *a = strstr(opts, "addr="); a; a = strstr(a + 5, "addr=")) {
            if ((a == opts || a[-1] == ',') && /* addr=, not clientaddr= */
                fs_server_of(a + 5, strcspn(a + 5, ","), &s) == 0) {
                fn(arg, &s);
                ++got;
            }
        }
    } else if (!strcmp(fstype, "ceph")) {
        int mons = 0; /* the monitors it names, read or not */
        /* The old syntax, as ceph_parse_old_source reads it: the monitors, then the ':' just before
         * the path's first '/' (or the end, for no path). */
        const char *slash = strchr(source, '/');
        const char *end = slash ? slash : source + strlen(source);
        if (end > source && end[-1] == ':') {
            --end;
            for (const char *q = source; q < end;) {
                size_t whole = 0;
                while (q + whole < end && q[whole] != ',') {
                    ++whole;
                }
                got += fs_ceph_mon(q, whole, fn, arg);
                ++mons;
                q += whole + 1;
            }
        }
        for (const char *a = strstr(opts, "mon_addr="); a; a = strstr(a + 9, "mon_addr=")) {
            if (a != opts && a[-1] != ',') {
                continue;
            }
            const char *v = a + 9, *e = v + strcspn(v, ",");
            for (const char *q = v; q < e;) {
                size_t whole = 0;
                while (q + whole < e && q[whole] != '/') {
                    ++whole;
                }
                got += fs_ceph_mon(q, whole, fn, arg);
                ++mons;
                q += whole + 1;
            }
        }
        return got && got == mons ? got : -1;
    }
    return got;
}

/* rc8.34: /proc/net/ipv6_route's routes, every table's, other than rejects: since rc8.34's
 * re-review (entry 36) only the stand-in for the kernel's own route when the kernel cannot be asked
 * (route6_each). lo's routes stay (rc8.34's review): an address whose best match leaves by lo is
 * this host's own. */
typedef struct route6 {
    uint8_t dest[16];
    int plen;
    int local; /* a local route (RTF_LOCAL, or by lo): the address is this host's own */
    char ifname[IFNAMSIZ];
} route6;

typedef struct routes6 {
    int read; /* 1 once tried */
    int n; /* routes, -1 the table could not be read (absent: IPv6 off, no route either) */
    int cut; /* it goes on past ROUTES_MAX */
    int nomem; /* n -1 for want of memory */
    route6 *r;
} routes6;

static void
routes6_read(const char *root, routes6 *t) {
    t->read = 1;
    t->n = -1;
    int err = 0;
    char *text = read_all_err(root, "/proc/net/ipv6_route", ROUTES_MAX + 1, &err);
    if (!text) {
        t->nomem = err == ENOMEM;
        return;
    }
    if (strlen(text) > ROUTES_MAX) { /* a byte past it: more follow, the last line cut */
        t->cut = 1;
        char *nl = strrchr(text, '\n');
        if (nl) {
            nl[1] = 0;
        } else {
            text[0] = 0;
        }
    }
    size_t lines = 1;
    for (const char *c = text; *c; ++c) {
        lines += *c == '\n';
    }
    t->r = calloc(lines, sizeof *t->r);
    if (!t->r) {
        t->nomem = 1;
        free(text);
        return;
    }
    t->n = 0;
    char *save = NULL;
    for (char *line = strtok_r(text, "\n", &save); line; line = strtok_r(NULL, "\n", &save)) {
        char dst[64], dlen[8], src[64], slen[8], hop[64], ifn[64];
        unsigned metric, ref, use, flags;
        if (sscanf(line,
                   "%63s %7s %63s %7s %63s %x %x %x %x %63s",
                   dst,
                   dlen,
                   src,
                   slen,
                   hop,
                   &metric,
                   &ref,
                   &use,
                   &flags,
                   ifn) != 10 ||
            strlen(dst) != 32 || (flags & 0x0200u) || strlen(ifn) >= IFNAMSIZ) {
            continue;
        }
        route6 *e = &t->r[t->n];
        int ok = 1;
        for (int b = 0; b < 16 && ok; ++b) {
            unsigned v = 0;
            ok = sscanf(dst + 2 * b, "%2x", &v) == 1;
            e->dest[b] = (uint8_t)v;
        }
        char *end;
        long pl = strtol(dlen, &end, 16);
        if (ok && end != dlen && pl >= 0 && pl <= 128) {
            e->plen = (int)pl;
            e->local = (flags & 0x80000000u) || !strcmp(ifn, "lo");
            memcpy(e->ifname, ifn, strlen(ifn) + 1);
            t->n++;
        }
    }
    free(text);
}

static int
prefix6_has(const uint8_t dest[16], int plen, const uint8_t a[16]) {
    const int whole = plen / 8, rest = plen % 8;
    if (memcmp(dest, a, (size_t)whole)) {
        return 0;
    }
    const uint8_t m = (uint8_t)(0xffu << (8 - rest));
    return !rest || (dest[whole] & m) == (a[whole] & m);
}

/* rc8.34's re-review (entries 64 and 76): where the plain route query stood in for a nexthop object
 * that could not be read (route6_query), the object's id and the lookup's -errno (err 0: the
 * route's own next hops), set before fn hears of that next hop; and text, the caller's mark detail
 * (cap bytes, NULL none), which gets ROUTE6_PLAIN "%u: %s)" whole, its server text giving way
 * first. */
typedef struct route6_note {
    char *text;
    size_t cap;
    uint32_t id;
    int err;
} route6_note;

static int
route6_ask(const char *root,
           const uint8_t addr[16],
           void (*fn)(void *arg, const char *ifn),
           void *arg,
           int *asked,
           route6_note *note);

/* The netdev that reaches an IPv6 server or target, to fn. A link-local address: its scope, the
 * interface; the kernel writes it as an index ("fe80::1%3"), which names a netdev under root (a
 * scope that is a name is taken as one). Else rc8.34's re-review (entry 36): the kernel's own route
 * for it (route6_ask), the one an unbound socket of this host takes, its rules and tables applied:
 * its netdev, every next hop's of a multipath route (entry 51), or nothing for a local route (this
 * host's own address). The first candidate marked
 * every route of /proc/net/ipv6_route that matched (ipv6_route names no table, so one table's
 * longest match could hide the one the main table gives), ::/0 included: a front end's card took
 * storage use for every IPv6 server, and under the storage rule its network's cards the
 * storage-network guard. When the kernel cannot be asked, /proc/net/ipv6_route's longest match
 * stands in (every route of that length, whichever table; t read once) and *fallback is set to the
 * first query's errno, for the caller to say so. rc8.34's re-review (entries 64 and 76): where the
 * plain route query stood in for a nexthop object that could not be read (route6_query), note
 * (NULL: not wanted) says so before fn hears of that next hop, so that the caller's mark carries
 * it. 0, or -1 when no route reaches it, the stand-in table is not whole (unread, or cut), or a
 * link-local address's scope is missing or names no netdev: the scan cannot say which netdev
 * reaches it; rc8.34's re-review (entry 91): -ENOMEM instead where memory was the cause (the
 * kernel's answer, or the stand-in table it could not hold). */
static int
route6_each(const char *root,
            routes6 *t,
            const fs_server *s,
            void (*fn)(void *arg, const char *ifn),
            void *arg,
            int *fallback,
            route6_note *note) {
    if (s->addr[0] == 0xfe && (s->addr[1] & 0xc0) == 0x80) { /* fe80::/10 */
        if (!s->scope[0]) {
            return -1;
        }
        if (strspn(s->scope, "0123456789") == strlen(s->scope)) {
            char ifn[IFNAMSIZ];
            if (niqlr_sys_netdev_by_index(root, strtol(s->scope, NULL, 10), ifn, sizeof ifn) < 0) {
                return -1;
            }
            fn(arg, ifn);
            return 0;
        }
        fn(arg, s->scope);
        return 0;
    }
    int asked = 0;
    const int r = route6_ask(root, s->addr, fn, arg, &asked, note);
    if (r >= 0) {
        return 0; /* its netdevs given to fn, or none: this host's own address */
    }
    if (asked) {
        return r == -ENOMEM ? -ENOMEM : -1; /* the kernel: no route reaches it, or no memory */
    }
    if (!*fallback) {
        *fallback = -r; /* the first query's errno, for the caller's reason */
    }
    if (!t->read) {
        routes6_read(root, t);
    }
    int best = -1, local = 0;
    for (int k = 0; k < t->n; ++k) {
        if (t->r[k].plen >= best && prefix6_has(t->r[k].dest, t->r[k].plen, s->addr)) {
            local = (t->r[k].plen > best ? 0 : local) || t->r[k].local;
            best = t->r[k].plen;
        }
    }
    if (best >= 0 && local) {
        return t->cut ? -1 : 0; /* this host's own address (unless a longer match was cut) */
    }
    for (int k = 0; best >= 0 && k < t->n; ++k) {
        if (!t->r[k].local && t->r[k].plen == best &&
            prefix6_has(t->r[k].dest, t->r[k].plen, s->addr)) {
            fn(arg, t->r[k].ifname);
        }
    }
    return t->nomem ? -ENOMEM : best < 0 || t->n < 0 || t->cut ? -1 : 0;
}

/* The scan's servers, each once: a server many mounts name takes one place. With STORAGE_IPS of a
 * family held, another one sets full (the scan is incomplete). */
typedef struct fs_list {
    uint32_t ips[STORAGE_IPS];
    int n;
    fs_server *ip6; /* STORAGE_IPS of them, taken at the first */
    int n6;
    int full, nomem;
    int ceph; /* a Ceph mount whose monitors could not be read (STORAGE_SCAN_CEPH) */
} fs_list;

static void
fs_list_add(void *arg, const fs_server *s) {
    fs_list *l = arg;
    if (s->family == 4) {
        uint32_t v;
        memcpy(&v, s->addr, sizeof v);
        for (int k = 0; k < l->n; ++k) {
            if (l->ips[k] == v) {
                return;
            }
        }
        if (l->n == STORAGE_IPS) {
            l->full = 1;
            return;
        }
        l->ips[l->n++] = v;
        return;
    }
    for (int k = 0; k < l->n6; ++k) {
        if (!memcmp(l->ip6[k].addr, s->addr, 16) && !strcmp(l->ip6[k].scope, s->scope)) {
            return;
        }
    }
    /* A marked allocation (tests can fail it), taken only at the first IPv6 server. */
    if (!l->ip6 && !(l->ip6 = niql__calloc(STORAGE_IPS, sizeof *l->ip6))) {
        l->nomem = 1;
        return;
    }
    if (l->n6 == STORAGE_IPS) {
        l->full = 1;
        return;
    }
    l->ip6[l->n6++] = *s;
}

/* rc8.34's re-review (entry 64's reason): topo_storage's IPv6 servers. A name given once
 * route6_query has written its note (the plain route query standing in) is marked plain, whether
 * listed already or not. */
typedef struct nds_noted {
    topo_nds *nds;
    const route6_note *note;
} nds_noted;

/* rc8.34.4 (F1): a netdev to the list arg, as route_each gives them. */
static void
nds_add_name(void *arg, const char *ifn) {
    nds_add(arg, ifn, strlen(ifn));
}

static void
nds_add_noted(void *arg, const char *ifn) {
    nds_noted *x = arg;
    nds_add(x->nds, ifn, strlen(ifn));
    const int k = x->note->err ? nds_find(x->nds, ifn, strlen(ifn)) : -1;
    if (k >= 0 && !x->nds->plain_err[k]) { /* the first server's object, as its mark */
        x->nds->plain_id[k] = x->note->id;
        x->nds->plain_err[k] = x->note->err;
    }
}

/* The netdevs that reach a mounted network file system's server (/proc/self/mountinfo): each Lustre
 * NID's address and each NFS, CIFS or Ceph mount's addr= or monitor address (fs_servers), IPv4
 * through the main table's longest matching route (r, nr; rwhy: why that table is incomplete, NULL
 * whole), IPv6 through route6_each (rc8.34). Names are not looked up. NULL when the scan read every
 * mount through whole tables; else why it is incomplete (more servers than STORAGE_IPS, a mount
 * table past STORAGE_MOUNTINFO_MAX or one it could not read, the servers reached through more
 * netdevs than its list holds, an IPv6 server's netdev it could not find (STORAGE_SCAN_ROUTE6), or
 * rwhy: a server's route, or a default route, may be in the part not read), so a caller says
 * unchecked, never clean, for what it didn't mark. rc8.34's re-review (entry 91): w (NULL: not
 * wanted) takes every cause, rw (NULL: rwhy alone) rwhy's, the reason returned w's shown one. */
static const char *
topo_storage(const char *root,
             const topo_route *r,
             int nr,
             const char *rwhy,
             const scan_why *rw,
             topo_nds *storage,
             scan_why *w) {
    scan_why acc = {0};
    int err = 0;
    char *text = read_all_err(root, "/proc/self/mountinfo", STORAGE_MOUNTINFO_MAX + 1, &err);
    if (!text) { /* absent or unreadable (no procfs, EMFILE, no memory): no mount was checked */
        why_add(&acc, err == ENOMEM ? STORAGE_SCAN_NOMEM : STORAGE_SCAN_UNREAD, err);
        if (w) {
            *w = acc;
        }
        return acc.text;
    }
    const int long_ = strlen(text) > STORAGE_MOUNTINFO_MAX; /* a byte past it: more follow */
    fs_list *l = calloc(1, sizeof *l);
    if (!l) {
        free(text);
        why_add(&acc, STORAGE_SCAN_NOMEM, ENOMEM);
        if (w) {
            *w = acc;
        }
        return acc.text;
    }
    char *save = NULL;
    for (char *line = strtok_r(text, "\n", &save); line; line = strtok_r(NULL, "\n", &save)) {
        char *sep = strstr(line, " - ");
        char fstype[64], source[1024], opts[4096];
        source[0] = opts[0] = 0;
        if (!sep || sscanf(sep + 3, "%63s %1023s %4095s", fstype, source, opts) < 2) {
            continue;
        }
        if (fs_servers(fstype, source, opts, fs_list_add, l) < 0) {
            l->ceph = 1; /* a Ceph monitor it could not read (rc8.34's re-review, entry 38) */
        }
    }
    free(text);
    for (int k = 0; k < l->n; ++k) {
        route_each(r, nr, l->ips[k], nds_add_name, storage); /* rc8.34.4 (F1): every next hop */
    }
    scan_why w6 = {0}; /* the IPv6 servers' causes */
    if (l->nomem) {
        why_add(&w6, STORAGE_SCAN_NOMEM, ENOMEM);
    }
    if (l->n6) {
        routes6 t = {0};
        int fallback = 0;
        for (int k = 0; k < l->n6; ++k) {
            /* rc8.34's re-review (entry 64's reason): the names this server's plain route query
             * gave, for the path check to say so */
            route6_note note = {0};
            nds_noted x = {storage, &note};
            const int r6 = route6_each(root, &t, &l->ip6[k], nds_add_noted, &x, &fallback, &note);
            if (r6 < 0) {
                why_add(&w6, r6 == -ENOMEM ? STORAGE_SCAN_NOMEM : STORAGE_SCAN_ROUTE6, -r6);
            }
        }
        if (fallback) { /* rc8.34's re-review (entry 36): a route not the kernel's */
            why_add(&w6, STORAGE_SCAN_ROUTE6Q, fallback);
        }
        free(t.r);
    }
    const int full = l->full, ceph = l->ceph;
    free(l->ip6);
    free(l);
    /* The reason, in this order (entry 91: a definite cause before an out of memory's) */
    if (long_) {
        why_add(&acc, STORAGE_SCAN_LONG, 0);
    }
    if (full) {
        why_add(&acc, STORAGE_SCAN_FULL, 0);
    }
    if (storage->full) {
        why_add(&acc, STORAGE_SCAN_NDS, 0);
    }
    why_join(&acc, &w6);
    if (ceph) {
        why_add(&acc, STORAGE_SCAN_CEPH, 0);
    }
    if (rw) {
        why_join(&acc, rw);
    } else {
        why_add(&acc, rwhy, 0);
    }
    if (w) {
        *w = acc;
    }
    return acc.text;
}

/* rc8.31 (#23525 10): the other never rules' host lists are capped like the storage scan's
 * (TOPO_NDS), so a list that dropped a name is no complete list either. rc8.32 (#21362 O5): each
 * list has its own reason, and a netdev is judged by each list's own mark: why the storage scan,
 * the default routes' list and LNet's list are not whole, NULL where they are. The default routes
 * come from both route tables, so a table not read whole leaves their list incomplete too. */
#define TOPO_DEFAULTS_FULL "the default routes leave through more than 64 netdevs"
#define TOPO_LNET_FULL "LNet's networks name more than 64 netdevs"

typedef struct topo_whys {
    const char *storage; /* topo_storage's reason */
    const char *defaults; /* their list full, else the main table's rwhy, else the IPv6 table's */
    const char *lnet; /* its list full, else a networks parameter not read whole */
} topo_whys;

static topo_whys
topo_lists(const char *swhy,
           const char *rwhy,
           const char *w6,
           const topo_nds *defaults,
           const char *lwhy,
           const topo_nds *lnet) {
    topo_whys w = {.storage = swhy};
    w.defaults = defaults->full ? TOPO_DEFAULTS_FULL : rwhy ? rwhy : w6;
    w.lnet = lnet->full ? TOPO_LNET_FULL : lwhy;
    return w;
}

/* Why a netdev with never flags f reads unchecked, NULL when it doesn't: a list that is not whole
 * and did not mark it (storage: STORAGE, the default routes: DEFAULT_ROUTE, LNet: LNET). rc8.31 put
 * every list's reason to the storage scan's test, so a STORAGE-marked netdev that a cut LNet list
 * may have named read checked. A netdev the default routes' list marked is not unchecked by that
 * list's overflow (its own default route is known); another incomplete list still makes it so. */
static const char *
lists_unchecked(uint32_t f, const topo_whys *w) {
    return w->storage && !(f & NIQL_REMOTE_CF_STORAGE)     ? w->storage :
        w->defaults && !(f & NIQL_REMOTE_CF_DEFAULT_ROUTE) ? w->defaults :
        w->lnet && !(f & NIQL_REMOTE_CF_LNET)              ? w->lnet :
                                                             NULL;
}

/* The netdevs LNet's networks name (/sys/module/lnet/parameters/networks and ip2nets), as in
 * "o2ib(stor_p1s1,os_p1s0.160)". rc8.32 (#21362 O5): NULL when both were read whole (or are absent:
 * no LNet), else why not; rc8.31 read 64 KiB of each and said nothing of the rest, nor of a
 * parameter it could not read. rc8.34 (#23525 round 5's item 5): one parser for topo_lnet and
 * stor_lnet (lnet_each), in LNet's own syntax, and a network that names no interface is resolved
 * or makes the list inconclusive (LNET_IMPLICIT). Documented limits: a host that sets LNet up with
 * lnetctl alone (both parameters empty) shows no LNet here, and neither does one that sets neither
 * parameter, where LNet runs its default network, tcp, on an interface it picks (review). */
#define LNET_MAX 65536u
#define LNET_LONG "an LNet networks parameter is cut (past 64 KiB or at the sysfs page)"
#define LNET_UNREAD "an LNet networks parameter could not be read"
#define LNET_IMPLICIT "an LNet network names no interface (LNet chooses it)"

/* lnet_each's callback: one interface (ifn, il bytes) of the network net (nl bytes). */
typedef void (*lnet_fn)(void *arg, const char *net, size_t nl, const char *ifn, size_t il);

/* LNet's white space (isspace, as lnet_match_network_tokens splits an entry). */
static int
lnet_space(char c) {
    return c == ' ' || c == '\t' || c == '\v' || c == '\f' || c == '\r' || c == '\n';
}

/* A network that names no interface takes LNet's choice. o2ib* runs on ko2iblnd's ipif_name
 * (kiblnd_startup takes it as the interface's name, and starts only on an interface of that name),
 * given to fn as if named; loopback ("lo") is LNet's own; any other network (socklnd takes the
 * first interface LNet lists), or an ipif_name that cannot be read, leaves NIQL no name:
 * LNET_IMPLICIT, so every netdev LNet did not mark reads unchecked, as for a cut list. rc8.34's
 * re-review (entry 91): that cause into w, an ipif_name read's errno with it. */
static const char *
lnet_implicit(const char *root, const char *net, size_t nl, lnet_fn fn, void *arg, scan_why *w) {
    int err = 0;
    size_t tl = nl;
    while (tl && isdigit((unsigned char)net[tl - 1])) {
        --tl;
    }
    if (tl == 2 && !strncmp(net, "lo", 2)) {
        return NULL;
    }
    if (tl == 4 && !strncmp(net, "o2ib", 4)) {
        char *v = read_all_err(root, "/sys/module/ko2iblnd/parameters/ipif_name", 64, &err);
        size_t k = v ? strlen(v) : 0;
        const int whole = k && v[k - 1] == '\n';
        while (k && lnet_space(v[k - 1])) {
            --k;
        }
        int name = whole && k && k < IFNAMSIZ;
        for (size_t i = 0; name && i < k; ++i) {
            name = !lnet_space(v[i]) && v[i] != '/';
        }
        if (name) {
            fn(arg, net, nl, v, k);
        }
        free(v);
        if (name) {
            return NULL;
        }
        err = v ? 0 : err; /* read, but no name in it */
    }
    why_add(w, LNET_IMPLICIT, err);
    return LNET_IMPLICIT;
}

/* One networks value, or an ip2nets entry's networks, over [p, end), as lnet_parse_networks reads
 * them (Lustre master):
 *   networks := entry {',' entry}    entry := net ['(' iface {',' iface} ')'] ['[' cpts ']']
 *   iface := name ['[' cpts ']']
 * A name runs to a space, '[', ']' or ',' (a network's also to ':', '(' or ')'); a CPT list is
 * skipped whole, so its commas split nothing (rc8.33 split at every comma inside the parentheses:
 * "o2ib(ib0[0,1])" held "ib0[0" and "1]", and missed ib0). Text after an entry, to the next
 * comma, is skipped, as LNet skips it. An entry without a network's name names nothing (an unset
 * parameter reads "(null)"). cut: the value was cut short, so a name, or an entry, that the cut
 * ends may be shorter than LNet's: it is dropped (the list is not whole already). */
static const char *
lnet_networks(const char *root,
              const char *p,
              const char *end,
              int cut,
              lnet_fn fn,
              void *arg,
              scan_why *w) {
    const char *why = NULL;
    while (p < end) {
        while (p < end && lnet_space(*p)) {
            ++p;
        }
        const char *net = p;
        while (p < end && !lnet_space(*p) && !strchr(":()[],", *p)) {
            ++p;
        }
        const size_t nl = (size_t)(p - net);
        while (p < end && lnet_space(*p)) {
            ++p;
        }
        int listed = 0;
        if (p < end && *p == '(') {
            listed = 1;
            const char *close = memchr(p, ')', (size_t)(end - p));
            const char *lim = close ? close : end;
            for (const char *q = p + 1; q < lim;) {
                while (q < lim && lnet_space(*q)) {
                    ++q;
                }
                const char *n0 = q;
                while (q < lim && !lnet_space(*q) && !strchr("[],", *q)) {
                    ++q;
                }
                const char *n1 = q;
                while (q < lim && lnet_space(*q)) {
                    ++q;
                }
                if (q < lim && *q == '[') { /* the interface's CPT list */
                    const char *rb = memchr(q, ']', (size_t)(lim - q));
                    q = rb ? rb + 1 : lim;
                }
                if (nl && n1 > n0 && !(cut && n1 == end)) {
                    fn(arg, net, nl, n0, (size_t)(n1 - n0));
                }
                while (q < lim && *q != ',') {
                    ++q;
                }
                q += q < lim;
            }
            p = close ? close + 1 : end;
            while (p < end && lnet_space(*p)) {
                ++p;
            }
        }
        if (p < end && *p == '[') { /* the network's CPT list */
            const char *rb = memchr(p, ']', (size_t)(end - p));
            p = rb ? rb + 1 : end;
        }
        while (p < end && *p != ',') {
            ++p;
        }
        if (nl && !listed && !(cut && p == end)) {
            const char *iw = lnet_implicit(root, net, nl, fn, arg, w);
            why = why ? why : iw;
        }
        p += p < end;
    }
    return why;
}

static int
lnet_host_ips(const char *root, uint32_t *ips, int max);

/* One number of an LNet address pattern (cfs_str2num_check), decimal, 0-255. 0, or -1, which
 * makes the pattern one that does not parse, so its entry counts. rc8.34's re-review (entry 40): a
 * number with a leading zero, or in hex, is -1: LNet's versions read those differently (strtoul's
 * base 0 takes 010 as 8 and 0x10 as 16; kstrtouint's base 10 takes 010 as 10 and refuses 0x10), so
 * NIQL cannot say which value LNet took; rc8.34 read them as base 0 does. */
static int
lnet_num(const char *p, size_t n, unsigned *v) {
    char b[16];
    if (!n || n >= sizeof b || !isdigit((unsigned char)*p) || (n > 1 && *p == '0')) {
        return -1;
    }
    memcpy(b, p, n);
    b[n] = 0;
    char *end;
    const unsigned long x = strtoul(b, &end, 10);
    if (*end || x > 255) {
        return -1;
    }
    *v = (unsigned)x;
    return 0;
}

/* One part of an LNet address pattern: its ranges (lo, hi, step), as cfs_range_expr_parse takes
 * them: "*", a number, and in brackets "a-b" and "a-b/step" too. */
typedef struct lnet_part {
    int n;
    unsigned lo[32], hi[32], step[32];
} lnet_part;

static int
lnet_item(const char *p, size_t n, int bracketed, lnet_part *pt) {
    unsigned lo, hi, st = 1;
    if (pt->n == 32) {
        return -1;
    }
    if (n == 1 && *p == '*') {
        lo = 0, hi = 255;
    } else if (lnet_num(p, n, &lo) == 0) {
        hi = lo;
    } else {
        const char *dash = bracketed ? memchr(p, '-', n) : NULL;
        if (!dash) {
            return -1;
        }
        const char *slash = memchr(dash, '/', n - (size_t)(dash - p));
        const char *he = slash ? slash : p + n;
        if (lnet_num(p, (size_t)(dash - p), &lo) < 0 ||
            lnet_num(dash + 1, (size_t)(he - dash - 1), &hi) < 0 ||
            (slash && lnet_num(slash + 1, (size_t)(p + n - slash - 1), &st) < 0) || hi < lo ||
            !st) {
            return -1;
        }
    }
    pt->lo[pt->n] = lo, pt->hi[pt->n] = hi, pt->step[pt->n] = st;
    pt->n++;
    return 0;
}

/* Whether an ip2nets entry's address pattern (cfs_ip_addr_parse: four parts split by '.', each
 * "*", a number, or a bracketed list of "a", "a-b" and "a-b/step" items) matches one of the host's
 * addresses (ips, network order): 1, 0, or -1 when it does not parse. */
static int
lnet_pattern_match(const char *p, size_t n, const uint32_t *ips, int nip) {
    lnet_part part[4];
    int k = 0;
    const char *end = p + n;
    for (const char *q = p;;) {
        const char *dot = memchr(q, '.', (size_t)(end - q));
        const char *pe = dot ? dot : end;
        const size_t pl = (size_t)(pe - q);
        if (k == 4) {
            return -1;
        }
        lnet_part *pt = &part[k++];
        pt->n = 0;
        if (pl >= 2 && q[0] == '[' && q[pl - 1] == ']') {
            for (const char *a = q + 1;;) { /* every item, an empty one too */
                const char *c = memchr(a, ',', (size_t)(pe - 1 - a));
                const char *ae = c ? c : pe - 1;
                if (lnet_item(a, (size_t)(ae - a), 1, pt) < 0) {
                    return -1;
                }
                if (!c) {
                    break;
                }
                a = c + 1;
            }
        } else if (lnet_item(q, pl, 0, pt) < 0) {
            return -1;
        }
        if (!dot) {
            break;
        }
        q = dot + 1;
    }
    if (k != 4) {
        return -1;
    }
    for (int i = 0; i < nip; ++i) {
        const uint8_t *b = (const uint8_t *)&ips[i];
        int all = 1;
        for (int j = 0; j < 4 && all; ++j) {
            int hit = 0;
            for (int r = 0; r < part[j].n && !hit; ++r) {
                hit = b[j] >= part[j].lo[r] && b[j] <= part[j].hi[r] &&
                    (b[j] - part[j].lo[r]) % part[j].step[r] == 0;
            }
            all = hit;
        }
        if (all) {
            return 1;
        }
    }
    return 0;
}

/* An ip2nets value: entries separated by ';', '\n' or '\r' (lnet_issep), '#' starting a comment to
 * the entry's end; an entry's first word is its networks (lnet_networks), the rest the address
 * patterns that select it. rc8.34's review: as lnet_match_networks, an entry
 * counts only where one of its patterns matches one of this host's IPv4 addresses (an entry with no
 * pattern never does); one for other nodes is skipped, so "tcp 192.168.0.*" for another class of
 * node no longer makes every node's list inconclusive. A pattern that does not parse, an entry the
 * cut ends, or host addresses that cannot be read make the entry count, as before, and so do host
 * addresses NIQL cannot hold whole (more than 256: rc8.34's re-review, entry 37). LNet also skips
 * an entry whose network an earlier one took; NIQL counts it (more marks, never fewer). LNet
 * matched the addresses of its own network namespace when it started; NIQL matches its caller's
 * namespace's addresses as they are now (a documented limit). */
static const char *
lnet_ip2nets(const char *root,
             const char *p,
             const char *end,
             int cut,
             lnet_fn fn,
             void *arg,
             scan_why *wl) {
    const char *why = NULL;
    uint32_t *ips = NULL;
    int nip = -1; /* not read yet; -errno when they cannot be */
    while (p < end) {
        const char *e = p;
        while (e < end && *e != ';' && *e != '\n' && *e != '\r') {
            ++e;
        }
        const char *hash = memchr(p, '#', (size_t)(e - p));
        const char *stop = hash ? hash : e;
        while (p < stop && lnet_space(*p)) {
            ++p;
        }
        const char *w = p;
        while (w < stop && !lnet_space(*w)) {
            ++w;
        }
        int counts = w > p;
        if (counts && !(cut && stop == end)) {
            if (nip == -1) {
                ips = calloc(256, sizeof *ips);
                nip = ips ? lnet_host_ips(root, ips, 256) : -ENOMEM;
            }
            if (nip >= 0) {
                int matched = 0;
                for (const char *t = w; t < stop && matched <= 0;) {
                    while (t < stop && lnet_space(*t)) {
                        ++t;
                    }
                    const char *te = t;
                    while (te < stop && !lnet_space(*te)) {
                        ++te;
                    }
                    if (te > t) {
                        const int m = lnet_pattern_match(t, (size_t)(te - t), ips, nip);
                        matched = m < 0 ? 1 : matched | m; /* one that does not parse: counts */
                    }
                    t = te;
                }
                counts = matched > 0;
            }
        }
        if (counts) {
            const char *r = lnet_networks(root, p, w, cut && w == end, fn, arg, wl);
            why = why ? why : r;
        }
        p = e + (e < end);
    }
    free(ips);
    return why;
}

/* Both parameters, each interface to fn: NULL when both were read whole (or are absent: no LNet)
 * and each network names its interfaces or resolves them, else the first reason found
 * (LNET_UNREAD, LNET_LONG, LNET_IMPLICIT). rc8.34's re-review (entry 91): wl (NULL: not wanted)
 * takes every cause, the reason returned its shown one. */
static const char *
lnet_each(const char *root, lnet_fn fn, void *arg, scan_why *wl) {
    static const char *const params[] = {"/sys/module/lnet/parameters/networks",
                                         "/sys/module/lnet/parameters/ip2nets"};
    scan_why acc = {0};
    for (int i = 0; i < 2; ++i) {
        int err = 0;
        char *text = read_all_err(root, params[i], LNET_MAX + 1, &err);
        if (!text) {
            if (err != ENOENT) {
                why_add(&acc, LNET_UNREAD, err);
            }
            continue;
        }
        /* Cut: a byte past LNET_MAX, or no trailing newline (rc8.32's review): sysfs shows a charp
         * parameter through one page, so a longer value comes back cut short, without it. */
        size_t tl = strlen(text);
        const int cut = tl > LNET_MAX || (tl && text[tl - 1] != '\n');
        if (cut) {
            why_add(&acc, LNET_LONG, 0);
            tl = tl > LNET_MAX ? LNET_MAX : tl;
        }
        if (i == 0) {
            (void)lnet_networks(root, text, text + tl, cut, fn, arg, &acc);
        } else {
            (void)lnet_ip2nets(root, text, text + tl, cut, fn, arg, &acc);
        }
        free(text);
    }
    if (wl) {
        *wl = acc;
    }
    return acc.text;
}

static void
lnet_nds(void *arg, const char *net, size_t nl, const char *ifn, size_t il) {
    (void)net, (void)nl;
    nds_add(arg, ifn, il);
}

static const char *
topo_lnet(const char *root, topo_nds *lnet, scan_why *wl) {
    return lnet_each(root, lnet_nds, lnet, wl);
}

/* ---------------------------------------------- the job's list */
#define TOPO_JOB 64

typedef struct topo_job {
    int set; /* a list applies */
    int exclude; /* NCCL's leading ^ */
    int exact; /* NCCL's leading =; UCX names are exact */
    int n;
    /* rc8.34.4 (CodeRabbit on #21362, F2): a name it could not hold (past TOPO_JOB, or too long) */
    int cut;
    char name[TOPO_JOB][64];
    int port[TOPO_JOB]; /* 0: any port */
} topo_job;

/* NCCL_IB_HCA ("[^][=]dev[:port][...],..."; fields after the port, as "dev::0:0", are ignored) or
 * UCX_NET_DEVICES ("dev:port,..."; "all" sets no list). */
static void
job_parse(const char *v, int ucx, topo_job *j) {
    memset(j, 0, sizeof *j);
    if (!v) {
        return;
    }
    while (*v == ' ') {
        ++v;
    }
    if (!*v || (ucx && !strcmp(v, "all"))) {
        return;
    }
    if (!ucx && *v == '^') {
        j->exclude = 1;
        ++v;
    }
    if (!ucx && *v == '=') {
        j->exact = 1;
        ++v;
    }
    j->exact |= ucx;
    for (const char *p = v; *p;) {
        size_t len = strcspn(p, ","), nl = strcspn(p, ",:");
        nl = nl < len ? nl : len;
        if (nl && (nl >= sizeof j->name[0] || j->n == TOPO_JOB)) {
            j->cut = 1; /* rc8.34.4 (F2): rc8.34.3 dropped it unsaid */
        } else if (nl) {
            memcpy(j->name[j->n], p, nl);
            j->name[j->n][nl] = 0;
            j->port[j->n] = nl < len && p[nl] == ':' && isdigit((unsigned char)p[nl + 1]) ?
                atoi(p + nl + 1) :
                0;
            j->n++;
        }
        p += len;
        p += *p == ',';
    }
    j->set = j->n > 0 || j->cut; /* a list held in part still applies */
}

/* rc8.34.5 (fabric ports, piece 1): the most of a value NCCL keeps (its envValue), and of a
 * configuration file read */
#define NCCL_VALUE 1024
#define NCCL_CONF_MAX (1u << 20)

const char *
niqlr_nccl_value(const char *root, const char *name, char *buf, size_t cap) {
    const char *e = getenv(name);
    if (e) {
        return e;
    }
    if (!cap) {
        return NULL;
    }
    char home[PATH_MAX];
    const char *conf = getenv("NCCL_CONF_FILE");
    if (!conf || !*conf) {
        struct passwd pw, *res = NULL;
        char pbuf[4096];
        conf = getpwuid_r(getuid(), &pw, pbuf, sizeof pbuf, &res) == 0 && res && res->pw_dir &&
                snprintf(home, sizeof home, "%s/.nccl.conf", res->pw_dir) < (int)sizeof home ?
            home :
            NULL;
    }
    const char *const files[2] = {conf, "/etc/nccl.conf"};
    const size_t nl = strlen(name);
    for (int k = 0; k < 2; ++k) {
        char *t = files[k] ? read_all_err(root, files[k], NCCL_CONF_MAX, NULL) : NULL;
        int found = 0;
        for (char *line = t; line && *line && !found;) {
            char *end = strchr(line, '\n');
            const size_t len = end ? (size_t)(end - line) : strlen(line);
            if (len > nl && !strncmp(line, name, nl) && line[nl] == '=') {
                const size_t vl = len - nl - 1 < cap - 1 ? len - nl - 1 : cap - 1;
                memcpy(buf, line + nl + 1, vl);
                buf[vl] = 0;
                found = 1;
            }
            line = end ? end + 1 : line + len;
        }
        free(t);
        if (found) {
            return buf;
        }
    }
    return NULL;
}

/* rc8.34.5: whether list s (job_parse's form; ucx: UCX's) names an RDMA device here (names, n of
 * them), read from the whole string as job_parse reads it, past what a cut list holds (CodeRabbit
 * 6405530601 O3): an NCCL name by prefix unless the list is exact ("="), a UCX name exactly. The
 * leading "^" of an exclusion list is skipped. */
static int
job_names_here(const char *s, int ucx, char (*names)[64], int n) {
    if (!s) {
        return 0;
    }
    while (*s == ' ') {
        ++s;
    }
    int exact = ucx;
    if (!ucx && *s == '^') {
        ++s;
    }
    if (!ucx && *s == '=') {
        exact = 1;
        ++s;
    }
    while (*s) {
        const size_t len = strcspn(s, ","), nc = strcspn(s, ",:"), nl = nc < len ? nc : len;
        for (int i = 0; nl && i < n; ++i) {
            if (exact ? strlen(names[i]) == nl && !strncmp(s, names[i], nl) :
                        !strncmp(s, names[i], nl)) {
                return 1;
            }
        }
        s += len;
        s += *s == ',';
    }
    return 0;
}

/* rc8.34.4 (CodeRabbit on #21362, F2): an exclusion list not held whole may exclude any card, so it
 * lists none (selection declines, NOT_JOB_LISTED); rc8.34.3 took an excluded card past the 64th
 * name, or one named too long, for allowed. A cut inclusion list only admits fewer cards. */
static int
job_listed(const topo_job *j, const char *dev, int port) {
    if (j->exclude && j->cut) {
        return 0;
    }
    int hit = 0;
    for (int k = 0; k < j->n && !hit; ++k) {
        int name =
            j->exact ? !strcmp(dev, j->name[k]) : !strncmp(dev, j->name[k], strlen(j->name[k]));
        hit = name && (!j->port[k] || j->port[k] == port);
    }
    return j->exclude ? !hit : hit;
}

/* Whether the job's list could name some port of dev, whose ports could not be listed (rc8.34
 * review entry 30): a list that names dev at any port, or an exclusion list that does not exclude
 * it whole. */
static int
job_could_list(const topo_job *j, const char *dev) {
    if (j->exclude && j->cut) {
        return 0; /* rc8.34.4 (F2), as job_listed */
    }
    for (int k = 0; k < j->n; ++k) {
        int name =
            j->exact ? !strcmp(dev, j->name[k]) : !strncmp(dev, j->name[k], strlen(j->name[k]));
        if (name && (!j->exclude || !j->port[k])) {
            return !j->exclude;
        }
    }
    return j->exclude;
}

/* An L3 master (a VRF): a netdev whose IFLA_INFO_KIND is "vrf" (link_kind), as the TCP bind's
 * holder_vrf reads it. A bond, a bridge or a device's function (its bonding/, bridge/ or device in
 * sysfs) is none, with no query. rc8.34's re-review (entry 44): before, every other master was one,
 * so a team or Open vSwitch port's card was a VRF card (CF_L3MASTER, the GID's master, the
 * descriptor's vrf) where the bind, which asks the kernel, bound plainly: its pin failed (NO_BIND)
 * and a strict pair was refused. A kind the kernel cannot give keeps that older answer, a VRF,
 * because the bind never takes an unknown for "no VRF" either: a VRF card's end is left to its
 * own bind, which enters that master only where the main table lacks the address and fails closed
 * where a plain bind could leave the VRF, so a wrong guess costs the pin, never a socket outside
 * its VRF. "None" would pin the card's netdev on gates read from the main table, while a socket on
 * a VRF's port routes by the VRF's table. */
static int
is_l3_master(const char *root, const char *m, int *oom) {
    static const char *const sub[] = {"bonding", "bridge", "device"};
    char p[PATH_MAX], kind[32];
    struct stat st;
    if (!m[0] ||
        snprintf(p, sizeof p, "%s/sys/class/net/%s", root ? root : "", m) >= (int)sizeof p) {
        return 0;
    }
    /* rc8.34's re-review (entry 93): *oom (NULL: not wanted) set where a read ran out of memory */
    if (stat(p, &st) != 0) {
        if (oom && errno == ENOMEM) {
            *oom = 1;
        }
        return 0;
    }
    for (int k = 0; k < 3; ++k) {
        snprintf(p, sizeof p, "%s/sys/class/net/%s/%s", root ? root : "", m, sub[k]);
        if (lstat(p, &st) == 0) {
            return 0;
        }
        if (oom && errno == ENOMEM) {
            *oom = 1;
        }
    }
    const int r = link_kind(m, kind, sizeof kind);
    if (oom && r == -ENOMEM) {
        *oom = 1;
    }
    return r < 0 || !strcmp(kind, "vrf");
}

/* A bond master: its netdev has bonding/ (a bridge, a team device or a VRF is not one). */
static int
is_bond(const char *root, const char *m) {
    char p[PATH_MAX];
    struct stat st;
    return m[0] &&
        snprintf(p, sizeof p, "%s/sys/class/net/%s/bonding", root ? root : "", m) < (int)sizeof p &&
        lstat(p, &st) == 0;
}

/* A card's function's netdevs (/sys/class/infiniband/<dev>/device/net: IPoIB or Ethernet). 0, or
 * (rc8.34's re-review, entry 93) -ENOMEM where the listing ran out of memory. */
static int
card_function_netdevs(const char *root, niql_remote_card *c, topo_nds *nds) {
    char p[PATH_MAX];
    if (snprintf(
            p, sizeof p, "%s/sys/class/infiniband/%s/device/net", root ? root : "", c->device) >=
        (int)sizeof p) {
        return 0;
    }
    DIR *d = dir_open(p);
    if (!d) {
        const int oe = errno;
        if (oe != ENOENT && oe != ENOTDIR) {
            /* rc8.32 (review): it may hold netdevs (EMFILE, EACCES, ...): not none */
            nds->full = 1;
            nds->full_err = oe;
        }
        return oe == ENOMEM ? -ENOMEM : 0;
    }
    int err = 0;
    struct dirent *e;
    while ((e = dir_next(d, &err)) != NULL) {
        if (e->d_name[0] != '.') {
            card_netdev(c, nds, e->d_name, strnlen(e->d_name, 32));
        }
    }
    dir_close(d);
    if (err) {
        nds->full = 1; /* rc8.32 (#21362 O4): a listing that failed is no complete list */
        nds->full_err = err;
    }
    return err == ENOMEM ? -ENOMEM : 0;
}

_Static_assert(NIQLR_CARD_NETDEVS == TOPO_NDS, "niql_pair's card list holds what the rules hold");

int
niqlr_sys_card_netdevs(const char *root, const char *dev, char (*names)[32], int max) {
    char p[PATH_MAX];
    if (!dev || !*dev || strchr(dev, '/') ||
        snprintf(p, sizeof p, "%s/sys/class/infiniband/%s/device/net", root ? root : "", dev) >=
            (int)sizeof p) {
        return -ENOENT;
    }
    DIR *d = dir_open(p);
    if (!d) {
        const int e = errno;
        return e > 0 ? -e : -ENOENT;
    }
    int n = 0, over = 0, err = 0;
    for (struct dirent *e; (e = dir_next(d, &err)) != NULL;) {
        const size_t len = strnlen(e->d_name, sizeof names[0]);
        if (e->d_name[0] == '.') {
            continue;
        }
        if (n == max || len >= sizeof names[0]) {
            over = 1;
            continue;
        }
        memcpy(names[n], e->d_name, len + 1);
        n++;
    }
    dir_close(d);
    return err ? -err : over ? -ENOSPC : n;
}

/* Every never signal one of the card's netdevs (its complete list, nds) raises. */
static uint32_t
card_never(const topo_nds *nds,
           const topo_nds *defaults,
           const topo_nds *storage,
           const topo_nds *lnet) {
    uint32_t f = 0;
    for (int k = 0; k < nds->n; ++k) {
        const char *p = nds->name[k];
        size_t l = strlen(p);
        f |= nds_has(defaults, p, l) ? NIQL_REMOTE_CF_DEFAULT_ROUTE : 0;
        f |= nds_has(storage, p, l) ? NIQL_REMOTE_CF_STORAGE : 0;
        f |= nds_has(lnet, p, l) ? NIQL_REMOTE_CF_LNET : 0;
    }
    return f;
}

/* ---------------------------------------------- storage use per card (the storage rule)
 * One reader of the host's storage signals, for niqlr_sys_topology and niqlr_sys_path_check. Each
 * signal becomes a mark on a netdev, or on an RDMA device (and port), with its words; a card takes
 * the marks of its netdevs and of its device. Read without root, from /proc, /sys, mmfs.cfg,
 * cufile.json and the kernel's RDMA resource table (netlink). */
#define STOR_MARKS 512
#define STOR_IFS 256
#define STOR_RES_DEVS 256
#define STOR_UNCL 6

typedef struct stor_mark {
    char netdev[32]; /* the netdev it names, "" for a device mark */
    char device[64]; /* the RDMA device it names, "" for a netdev mark */
    int port; /* a device mark's port, 0 any */
    uint32_t flag; /* NIQL_REMOTE_CF_* */
    uint32_t fs; /* the RDMA-capable file system whose client it shows (NIQL_REMOTE_FS_*), 0 */
    /* rc8.34's re-review (entry 64's reason): 96 before; room for the longest server text NIQL
     * writes (76) and route6_query's note (57) */
    char detail[160];
} stor_mark;

typedef struct stor_ifa {
    char name[32];
    uint32_t addr, mask; /* network order; mask 0: unknown */
} stor_ifa;

enum { RES_QP, RES_CM_ID, RES_CTX, RES_KINDS };

static const char *const RES_KIND[RES_KINDS] = {"qp", "cm_id", "ctx"};

typedef struct stor_res_dev {
    char name[64];
    int64_t count[RES_KINDS]; /* the summary's count, -1 unknown */
    int64_t seen[RES_KINDS]; /* entries this process saw */
    int err[RES_KINDS]; /* the kind's dump failed: -errno */
    int nuncl; /* unclassified owners named here */
    int more; /* ... and beyond STOR_UNCL */
    char uncl[STOR_UNCL][32];
} stor_res_dev;

typedef struct stor_host {
    int nifa;
    stor_ifa ifa[STOR_IFS];
    int nmarks;
    stor_mark marks[STOR_MARKS];
    char inconclusive[160]; /* host-wide: every card keeps TCP; "" none */
    /* rc8.34's re-review (entry 91): inconclusive's causes (stor_why): an out of memory, another,
     * and whether the reason shown is an out of memory's */
    int why_oom, why_other, why_text_oom;
    uint32_t rdma_fs; /* NIQL_REMOTE_FS_* mounted */
    uint32_t fs_config; /* ... attributed by a readable config (GPFS: mmfs.cfg) */
    int res; /* the resource table: 1 read, else -errno */
    int nres;
    stor_res_dev res_devs[STOR_RES_DEVS];
    char job[32]; /* this process's Slurm job ("job_<id>"), "" none */
} stor_host;

static void __attribute__((format(printf, 3, 4)))
stor_fmt(char *buf, size_t cap, const char *f, ...) {
    va_list ap;
    va_start(ap, f);
    vsnprintf(buf, cap, f, ap);
    va_end(ap);
}

static void
stor_cpy(char *dst, size_t cap, const char *src, size_t len) {
    len = len < cap ? len : cap - 1;
    memcpy(dst, src, len);
    dst[len] = 0;
}

/* rc8.34's re-review (entry 91): a cause the host's scan could not finish by (h->inconclusive), err
 * its errno (0: none), as why_add takes one: the first reason is shown, and a definite cause takes
 * an out of memory's place; last: stor_gds's own order, its reason shown over what came before,
 * save (entry 96) an out of memory's over a definite cause's. */
static void
stor_why_v(stor_host *h, int last, int err, const char *f, va_list ap) {
    const int oom = err == ENOMEM;
    h->why_oom |= oom;
    h->why_other |= !oom;
    if (h->inconclusive[0] && (last ? oom && !h->why_text_oom : !(h->why_text_oom && !oom))) {
        return;
    }
    vsnprintf(h->inconclusive, sizeof h->inconclusive, f, ap);
    h->why_text_oom = oom;
}

static void __attribute__((format(printf, 3, 4)))
stor_why(stor_host *h, int err, const char *f, ...) {
    va_list ap;
    va_start(ap, f);
    stor_why_v(h, 0, err, f, ap);
    va_end(ap);
}

static void __attribute__((format(printf, 3, 4)))
stor_why_last(stor_host *h, int err, const char *f, ...) {
    va_list ap;
    va_start(ap, f);
    stor_why_v(h, 1, err, f, ap);
    va_end(ap);
}

/* The topology's own lists' causes (topo_run's), as one cause with its shown reason. */
static void
stor_why_join(stor_host *h, const scan_why *w) {
    if (!w->text) {
        return;
    }
    h->why_oom |= w->oom;
    h->why_other |= w->other;
    if (!h->inconclusive[0] || (h->why_text_oom && !w->text_oom)) {
        stor_cpy(h->inconclusive, sizeof h->inconclusive, w->text, strlen(w->text));
        h->why_text_oom = w->text_oom;
    }
}

static stor_mark *
stor_add(stor_host *h, const char *netdev, const char *device, int port, uint32_t flag) {
    if (h->nmarks == STOR_MARKS) {
        /* rc8.26.3: a signal past the room is not dropped silently: the scan is incomplete, so
         * every card is unchecked, never clean */
        stor_why(h, 0, "more storage signals than the scan holds (%d)", STOR_MARKS);
        return NULL;
    }
    stor_mark *m = &h->marks[h->nmarks++];
    memset(m, 0, sizeof *m);
    if (netdev) {
        stor_cpy(m->netdev, sizeof m->netdev, netdev, strlen(netdev));
    }
    if (device) {
        stor_cpy(m->device, sizeof m->device, device, strlen(device));
    }
    m->port = port;
    m->flag = flag;
    return m;
}

/* The netdev that holds ip on this host (the first by name), NULL none. */
static const char *
stor_holder(const stor_host *h, uint32_t ip) {
    const char *dev = NULL;
    for (int k = 0; k < h->nifa; ++k) {
        if (h->ifa[k].addr == ip && (!dev || strcmp(h->ifa[k].name, dev) < 0)) {
            dev = h->ifa[k].name;
        }
    }
    return dev;
}

/* An IPv4 address's netdev from the name getifaddrs gives it: a labelled address ("ib0:1", the
 * alias convention) names its netdev before the colon, which a netdev's own name never holds.
 * rc8.34's review: rc8.33 took the label for a netdev, so its holder matched no
 * netdev. */
static void
ifa_netdev(char *dst, size_t cap, const char *name) {
    stor_cpy(dst, cap, name, strcspn(name, ":"));
}

/* The IPv4 addresses and netmasks this host's interfaces hold, each under its netdev's name
 * (ifa_netdev): getifaddrs; with a sys_root, the file <root>/niql-ifaddrs instead when it exists
 * ("name a.b.c.d[/len]" lines). 0; 1 when the list is cut: the host holds more than STOR_IFS,
 * and h lacks those past it; or -errno when getifaddrs failed (none read). rc8.34's re-review
 * (entry 37): rc8.34 stopped at STOR_IFS unsaid, so lnet_host_ips and gate d took a cut list for a
 * whole one. */
static int
stor_ifaddrs(const char *root, stor_host *h) {
    char *text = root && *root ? read_all(root, "/niql-ifaddrs", 65536) : NULL;
    int cut = 0;
    if (text) {
        char *save = NULL;
        for (char *line = strtok_r(text, "\n", &save); line; line = strtok_r(NULL, "\n", &save)) {
            char name[64], a[64];
            struct in_addr in;
            if (sscanf(line, "%63s %63s", name, a) != 2 || strlen(name) >= sizeof h->ifa[0].name) {
                continue;
            }
            int len = -1;
            char *slash = strchr(a, '/');
            if (slash) {
                *slash = 0;
                len = atoi(slash + 1);
            }
            if (inet_pton(AF_INET, a, &in) != 1) {
                continue;
            }
            if (h->nifa == STOR_IFS) {
                cut = 1;
                break;
            }
            stor_ifa *f = &h->ifa[h->nifa++];
            ifa_netdev(f->name, sizeof f->name, name);
            f->addr = in.s_addr;
            f->mask = len > 0 && len <= 32 ? htonl(0xffffffffu << (32 - len)) : 0;
        }
        free(text);
        return cut;
    }
    struct ifaddrs *all;
#if NIQL_TEST_HOOKS
    if (g_addr_fail) {
        return -g_addr_fail;
    }
#endif
    if (getifaddrs(&all) < 0) {
        return -errno;
    }
    for (struct ifaddrs *i = all; i; i = i->ifa_next) {
        if (!i->ifa_addr || i->ifa_addr->sa_family != AF_INET || !i->ifa_name ||
            strnlen(i->ifa_name, sizeof h->ifa[0].name) == sizeof h->ifa[0].name) {
            continue;
        }
        if (h->nifa == STOR_IFS) {
            cut = 1;
            break;
        }
        stor_ifa *f = &h->ifa[h->nifa++];
        ifa_netdev(f->name, sizeof f->name, i->ifa_name);
        f->addr = ((const struct sockaddr_in *)(const void *)i->ifa_addr)->sin_addr.s_addr;
        f->mask = i->ifa_netmask && i->ifa_netmask->sa_family == AF_INET ?
            ((const struct sockaddr_in *)(const void *)i->ifa_netmask)->sin_addr.s_addr :
            0;
    }
    freeifaddrs(all);
    return cut;
}

/* The host's IPv4 addresses as LNet matches ip2nets against them (lnet_ipaddr_enumerate skips
 * loopback interfaces): stor_ifaddrs', other than 127/8. The count; -E2BIG when the host holds
 * more than the list does (stor_ifaddrs cut it, or max), so that every entry counts, as when the
 * addresses cannot be read; or -errno. rc8.34's re-review (entry 37): rc8.34 matched the first
 * 256 alone, and skipped an entry whose only matching address was past them. */
static int
lnet_host_ips(const char *root, uint32_t *ips, int max) {
    stor_host *h = calloc(1, sizeof *h);
    if (!h) {
        return -ENOMEM;
    }
    const int r = stor_ifaddrs(root, h);
    /* more: the list is cut (stor_ifaddrs' 1), or holds more than max */
    int n = 0, more = r > 0;
    for (int k = 0; r >= 0 && k < h->nifa && !more; ++k) {
        if ((ntohl(h->ifa[k].addr) >> 24) == 127) {
            continue;
        }
        if (n == max) {
            more = 1;
        } else {
            ips[n++] = h->ifa[k].addr;
        }
    }
    free(h);
    return r < 0 ? r : more ? -E2BIG : n;
}

/* The niql-ifaddrs stand-in's read, stor_ifaddrs' (one byte more, to tell a cut file). */
#define IFADDRS_MAX 65536u

/* The first IPv4 address netdev holds (network order), from stor_ifaddrs' source and in its order,
 * matched by the name stor_ifaddrs keeps (ifa_netdev's), with no inventory cap. 0; -ENOENT only
 * when a whole search found none; -E2BIG when the stand-in file is longer than its read and netdev
 * is not in its whole lines; -errno when the addresses could not be read (getifaddrs, or a
 * stand-in file that exists). rc8.34.2 (CodeRabbit on #21362 and #23525): rc8.34.1 searched
 * stor_ifaddrs' list, which stops at STOR_IFS, and ignored a cut or failed list, so a netdev whose
 * address came after the first STOR_IFS, or any netdev when the addresses could not be read, held
 * none. */
static int
netdev_first_ipv4(const char *root, const char *netdev, uint32_t *addr) {
    stor_ifa f;
    if (root && *root) {
        int e = 0;
        char *text = read_all_err(root, "/niql-ifaddrs", IFADDRS_MAX + 1, &e);
        if (!text && e != ENOENT) {
            return -e;
        }
        if (text) {
            const int cut = strlen(text) > IFADDRS_MAX;
            int rc = -ENOENT;
            if (cut) { /* whole lines only: a cut last line could read as another address */
                char *nl = strrchr(text, '\n');
                *(nl ? nl : text) = 0;
            }
            char *save = NULL;
            for (char *line = strtok_r(text, "\n", &save); line && rc;
                 line = strtok_r(NULL, "\n", &save)) {
                char name[64], a[64];
                struct in_addr in;
                if (sscanf(line, "%63s %63s", name, a) != 2 || strlen(name) >= sizeof f.name) {
                    continue;
                }
                a[strcspn(a, "/")] = 0;
                if (inet_pton(AF_INET, a, &in) != 1) {
                    continue;
                }
                ifa_netdev(f.name, sizeof f.name, name);
                if (!strcmp(f.name, netdev)) {
                    *addr = in.s_addr;
                    rc = 0;
                }
            }
            free(text);
            return rc && cut ? -E2BIG : rc;
        }
    }
    struct ifaddrs *all;
#if NIQL_TEST_HOOKS
    if (g_addr_fail) {
        return -g_addr_fail;
    }
#endif
    if (getifaddrs(&all) < 0) {
        return -errno;
    }
    int rc = -ENOENT;
    for (struct ifaddrs *i = all; i && rc; i = i->ifa_next) {
        if (!i->ifa_addr || i->ifa_addr->sa_family != AF_INET || !i->ifa_name ||
            strnlen(i->ifa_name, sizeof f.name) == sizeof f.name) {
            continue;
        }
        ifa_netdev(f.name, sizeof f.name, i->ifa_name);
        if (!strcmp(f.name, netdev)) {
            *addr = ((const struct sockaddr_in *)(const void *)i->ifa_addr)->sin_addr.s_addr;
            rc = 0;
        }
    }
    freeifaddrs(all);
    return rc;
}

int
niqlr_sys_netdev_ipv4(const char *root,
                      const char *netdev,
                      char *ipv4,
                      size_t cap,
                      char *master,
                      size_t mcap) {
    if (!netdev || !*netdev || !ipv4 || cap < INET_ADDRSTRLEN || !master || !mcap) {
        return -EINVAL;
    }
    ipv4[0] = master[0] = 0;
    uint32_t addr = 0;
    int rc = netdev_first_ipv4(root, netdev, &addr);
    if (!rc) {
        struct in_addr in = {.s_addr = addr};
        rc = inet_ntop(AF_INET, &in, ipv4, (socklen_t)cap) ? 0 : -ENOSPC;
    }
    if (!rc && vrf_master(root, netdev, master, mcap) < 0) {
        /* rc8.34's re-review (entries 103 and 107): its VRF as the topology reads it; one that
         * could not be read gives 1, the address kept with master "" (unknown), for a caller that
         * binds by address alone (the team's TCP), where rc8.33 read it as none; the pair's pin
         * refuses it (describe_pin). d83ae598 dropped the address. rc8.34.3 (CodeRabbit on
         * #21362): vrf_master fills master before it learns the kind ran out of memory, so the
         * name is cleared here; rc8.34.2 passed it on, and the pin took the card for a VRF one,
         * which skips its gates. */
        master[0] = 0;
        rc = 1;
    }
    return rc;
}

/* One numeric attribute of a netdev (/sys/class/net/<netdev>/<attr>, in base), -1 unreadable. */
static long
net_attr(const char *root, const char *netdev, const char *attr, int base) {
    char path[256], buf[64];
    if (snprintf(path, sizeof path, "/sys/class/net/%s/%s", netdev, attr) >= (int)sizeof path ||
        niqlr_sys_read(root, path, buf, sizeof buf) <= 0) {
        return -1;
    }
    char *end;
    long v = strtol(buf, &end, base);
    return end == buf || v < 0 ? -1 : v;
}

long
niqlr_sys_netdev_index(const char *root, const char *netdev) {
    return !netdev || !*netdev || strchr(netdev, '/') ? -1 : net_attr(root, netdev, "ifindex", 10);
}

int
niqlr_sys_netdev_by_index(const char *root, long ifx, char *name, size_t cap) {
    if (!name || !cap) {
        return -EINVAL;
    }
    name[0] = 0;
    if (ifx <= 0 || ifx > UINT_MAX) {
        return -ENOENT;
    }
    if (!root || !root[0]) {
        /* rc8.34's re-review (entry 53): this host's own netdevs by the kernel's index-to-name
         * lookup, not a scan of /sys/class/net for each IPv6 server. */
        char nm[IF_NAMESIZE];
        if (!if_indextoname((unsigned)ifx, nm)) {
            return errno == ENXIO || errno == ENODEV ? -ENOENT : -errno;
        }
        return snprintf(name, cap, "%s", nm) < (int)cap ? 0 : -ENOSPC;
    }
    char path[PATH_MAX];
    if (snprintf(path, sizeof path, "%s/sys/class/net", root) >= (int)sizeof path) {
        return -ENOENT;
    }
    DIR *d = dir_open(path);
    if (!d) {
        return -errno;
    }
    int r = -ENOENT, err = 0;
    for (struct dirent *e; (e = dir_next(d, &err));) {
        if (e->d_name[0] != '.' && net_attr(root, e->d_name, "ifindex", 10) == ifx) {
            r = snprintf(name, cap, "%s", e->d_name) < (int)cap ? 0 : -ENOSPC;
            break;
        }
    }
    dir_close(d);
    return err ? -err : r; /* rc8.32 (#21362 O4): a failed listing may hold the netdev */
}

int
niqlr_sys_port_netdev(const char *root, const char *netdev, int port, char *upper, size_t cap) {
    if (upper && cap) {
        upper[0] = 0;
    }
    if (!netdev || !*netdev || strchr(netdev, '/')) {
        return 0;
    }
    /* Its port: dev_port, or dev_id where dev_port is 0 or unreadable (IPoIB before Linux 5.2 kept
     * the port there); both unreadable, unknown and taken. */
    const long dp = net_attr(root, netdev, "dev_port", 10),
               di = net_attr(root, netdev, "dev_id", 16);
    const long idx = dp > 0 ? dp : di >= 0 ? di : dp;
    if (port > 0 && idx >= 0 && idx != port - 1) {
        return 0;
    }
    /* A child (an IPoIB pkey interface) links to its parent's ifindex. */
    const long ifx = net_attr(root, netdev, "ifindex", 10),
               ifl = net_attr(root, netdev, "iflink", 10);
    if (ifx >= 0 && ifl >= 0 && ifx != ifl) {
        return 0;
    }
    /* A switchdev representor names a VF or SF (pf0vf3, pf0sf8); the uplink (p0) is the port. */
    char path[256], name[64];
    if (snprintf(path, sizeof path, "/sys/class/net/%s/phys_port_name", netdev) <
            (int)sizeof path &&
        niqlr_sys_read(root, path, name, sizeof name) > 0 &&
        (strstr(name, "vf") || strstr(name, "sf"))) {
        return 0;
    }
    if (upper && cap) { /* the bond it is in: no other master (a bridge, a VRF) is followed */
        char link[1024], target[1024];
        if (snprintf(link, sizeof link, "%s/sys/class/net/%s/master", root ? root : "", netdev) <
            (int)sizeof link) {
            ssize_t len = sys_readlink(link, target, sizeof target - 1);
            if (len < 0 && errno != ENOENT) {
                /* rc8.34's re-review (entry 103): the bond it may be in is unknown, never none
                 * (rc8.33 missed the bond, so an address the bond holds went unseen) */
                return -errno;
            }
            if (len > 0) {
                target[len] = 0;
                const char *base = strrchr(target, '/');
                base = base ? base + 1 : target;
                if (strlen(base) < cap && is_bond(root, base)) {
                    memcpy(upper, base, strlen(base) + 1);
                }
            }
        }
    }
    return 1;
}

/* ------------------------------------------------------- the TCP pin's facts */
/* One IPv4 conf value of an interface ("all" included), -1 unknown. */
static long
pin_conf_one(const char *root, const char *dev, const char *knob) {
    char path[256], buf[64];
    if (snprintf(path, sizeof path, "/proc/sys/net/ipv4/conf/%s/%s", dev, knob) >=
            (int)sizeof path ||
        niqlr_sys_read(root, path, buf, sizeof buf) <= 0) {
        return -1;
    }
    char *end;
    long v = strtol(buf, &end, 10);
    return end == buf || v < 0 ? -1 : v;
}

/* An interface's effective rp_filter or arp_ignore: the larger of conf/all and its own, as the
 * kernel takes them; -1 unknown. */
static long
pin_conf(const char *root, const char *dev, const char *knob) {
    long all = pin_conf_one(root, "all", knob), own = pin_conf_one(root, dev, knob);
    return all < 0 || own < 0 ? -1 : all > own ? all : own;
}

/* An IPoIB netdev's InfiniBand subnet prefix: bytes 4..11 of its 20-byte hardware address (the
 * queue pair number, then the port's GID). 0, or -1 when it is not IPoIB or cannot be read. */
static int
pin_ib_prefix(const char *root, const char *dev, uint8_t prefix[8]) {
    char path[256], buf[128];
    if (snprintf(path, sizeof path, "/sys/class/net/%s/type", dev) >= (int)sizeof path ||
        niqlr_sys_read(root, path, buf, sizeof buf) <= 0 ||
        atoi(buf) != 32 /* ARPHRD_INFINIBAND */) {
        return -1;
    }
    if (snprintf(path, sizeof path, "/sys/class/net/%s/address", dev) >= (int)sizeof path ||
        niqlr_sys_read(root, path, buf, sizeof buf) <= 0) {
        return -1;
    }
    unsigned b[20];
    int got = 0;
    for (const char *p = buf; got < 20 && *p;) {
        char *end;
        unsigned long v = strtoul(p, &end, 16);
        if (end == p || v > 0xff) {
            return -1;
        }
        b[got++] = (unsigned)v;
        p = *end == ':' ? end + 1 : end;
        if (*end != ':') {
            break;
        }
    }
    if (got != 20) {
        return -1;
    }
    for (int k = 0; k < 8; ++k) {
        prefix[k] = (uint8_t)b[4 + k];
    }
    return 0;
}

/* An IPoIB netdev's partition: the low 15 bits of its partition key (/sys/class/net/<dev>/pkey;
 * the top bit is the membership type, the same partition either way). -1 unreadable. Each
 * partition has its own broadcast group, so a port in another one never hears the card's ARP. */
static long
pin_pkey(const char *root, const char *dev) {
    const long v = net_attr(root, dev, "pkey", 16);
    return v < 0 ? -1 : v & 0x7fff;
}

/* The netdev that answers ARP arriving on dev: dev itself, or, when dev is a port of a bond or a
 * bridge, that master, which takes the port's frames and answers in its place (and its own master,
 * when it is a port of one in turn; eight at most). A VRF's port answers for itself, as does a port
 * whose master's kind sysfs does not show (team, Open vSwitch). buf (cap bytes) holds a master's
 * name. rc8.34's re-review (entry 41): rc8.34 took a bond's or a bridge's port as one that never
 * answers, so a port holding an address in the card's subnet passed while its master answered for
 * it; the master is judged in its place now (pin_port_arp). Entry 103: NULL where a master link
 * could not be read: who answers is unknown (rc8.33 judged such a port to answer itself). */
static const char *
pin_enslaved(const char *root, const char *dev, char *buf, size_t cap) {
    static const char *const sub[] = {"bonding", "bridge"};
    const char *at = dev;
    for (int depth = 0; depth < 8; ++depth) {
        char path[PATH_MAX], target[PATH_MAX];
        if (snprintf(path, sizeof path, "%s/sys/class/net/%s/master", root ? root : "", at) >=
            (int)sizeof path) {
            break;
        }
        const ssize_t len = sys_readlink(path, target, sizeof target - 1);
        if (len < 0 && errno != ENOENT) {
            return NULL;
        }
        if (len <= 0) {
            break;
        }
        target[len] = 0;
        const char *base = strrchr(target, '/');
        base = base ? base + 1 : target;
        struct stat st;
        int takes = 0;
        for (int k = 0; k < 2 && !takes; ++k) {
            takes =
                snprintf(
                    path, sizeof path, "%s/sys/class/net/%s/%s", root ? root : "", base, sub[k]) <
                    (int)sizeof path &&
                lstat(path, &st) == 0;
        }
        const size_t bl = strlen(base);
        if (!takes || bl >= cap) {
            break;
        }
        memcpy(buf, base, bl + 1); /* checked: base is no longer than cap - 1 */
        at = buf;
    }
    return at;
}

/* What the host's address list shows of dev: 1 an IPv4 address, and *in (when in is not NULL)
 * whether one is in net/mask; 0 none; -1 none shown while the list is cut (stor_ifaddrs' 1): it
 * may hold one past the cut. */
static int
pin_holds(const stor_host *h, int cut, const char *dev, uint32_t net, uint32_t mask, int *in) {
    int held = 0, inside = 0;
    for (int k = 0; k < h->nifa; ++k) {
        if (!strcmp(h->ifa[k].name, dev)) {
            held = 1;
            inside |= (h->ifa[k].addr & mask) == net;
        }
    }
    if (in) {
        *in = inside;
    }
    return held ? 1 : cut ? -1 : 0;
}

/* The host's address entries that hold the card's IPv4 address a (network order), counted in one
 * pass over the whole list, as stor_ifaddrs reads it (getifaddrs; with a sys_root,
 * <root>/niql-ifaddrs when it exists), each label under its netdev (ifa_netdev): the count, *own 1
 * when one of them is netdev's and *mask that one's netmask (0 unknown); or -errno. rc8.34's
 * re-review (entry 54): the count came from stor_ifaddrs' list, which a host with more than
 * STOR_IFS addresses cuts, so it was unknown there (-1) and gate a failed for every card: such a
 * host never pinned. */
static int
pin_holders(const char *root, uint32_t a, const char *netdev, int *own, uint32_t *mask) {
    char *text = root && *root ? read_all(root, "/niql-ifaddrs", 65536) : NULL;
    int n = 0;
    *own = 0;
    *mask = 0;
    if (text) {
        char *save = NULL;
        for (char *line = strtok_r(text, "\n", &save); line; line = strtok_r(NULL, "\n", &save)) {
            char name[64], at[64], dev[32];
            struct in_addr in;
            if (sscanf(line, "%63s %63s", name, at) != 2 || strlen(name) >= sizeof dev) {
                continue;
            }
            int len = -1;
            char *slash = strchr(at, '/');
            if (slash) {
                *slash = 0;
                len = atoi(slash + 1);
            }
            if (inet_pton(AF_INET, at, &in) != 1 || in.s_addr != a) {
                continue;
            }
            n++;
            ifa_netdev(dev, sizeof dev, name);
            if (!strcmp(dev, netdev)) {
                *own = 1;
                *mask = len > 0 && len <= 32 ? htonl(0xffffffffu << (32 - len)) : 0;
            }
        }
        free(text);
        return n;
    }
    struct ifaddrs *all;
#if NIQL_TEST_HOOKS
    if (g_addr_fail) {
        return -g_addr_fail;
    }
#endif
    if (getifaddrs(&all) < 0) {
        return -errno;
    }
    for (struct ifaddrs *i = all; i; i = i->ifa_next) {
        char dev[32];
        if (!i->ifa_addr || i->ifa_addr->sa_family != AF_INET || !i->ifa_name ||
            strnlen(i->ifa_name, sizeof dev) == sizeof dev ||
            ((const struct sockaddr_in *)(const void *)i->ifa_addr)->sin_addr.s_addr != a) {
            continue;
        }
        n++;
        ifa_netdev(dev, sizeof dev, i->ifa_name);
        if (!strcmp(dev, netdev)) {
            *own = 1;
            *mask = i->ifa_netmask && i->ifa_netmask->sa_family == AF_INET ?
                ((const struct sockaddr_in *)(const void *)i->ifa_netmask)->sin_addr.s_addr :
                0;
        }
    }
    freeifaddrs(all);
    return n;
}

/* rc8.34.5 (CodeRabbit 6405530601 O2): the card subnet's routes, for gate d's filters: r (nr
 * entries, topo_routes'), the subnet net and mask, and group, its first route's (-1: none);
 * rc8.34.8, pass: that first route is a throw route (its askers go on past the main table). */
typedef struct pin_routes {
    const topo_route *r;
    int nr, group;
    uint32_t net, mask;
    int pass;
} pin_routes;

/* 1 when a route inside the card's subnet leaves by dev: one of the next hops of the subnet's first
 * route, or any narrower route's. The kernel reaches an asker there by it, so dev's arp_filter or
 * strict rp_filter, which route from the card's address to the asker, let dev answer that asker.
 * rc8.34.8: not a route with a TOS, which those TOS-0 lookups never take. */
static int
pin_route_via(const pin_routes *pr, const char *dev) {
    for (int k = 0; pr && k < pr->nr; ++k) {
        const topo_route *t = &pr->r[k];
        if (t->tos || (t->dest & pr->mask) != pr->net || (t->mask & pr->mask) != pr->mask ||
            strcmp(t->ifname, dev)) {
            continue;
        }
        if (t->mask != pr->mask || t->group == pr->group) {
            return 1;
        }
    }
    return 0;
}

/* rc8.34.7 (#21362 CodeRabbit 6422212074): gate d's walk of the policy rules, defined with the
 * rules' dump below (pin_walk_rules). */
typedef struct pin_walk pin_walk;
static pin_walk *
pin_walk_new(const char *root,
             uint32_t a,
             uint32_t net,
             uint32_t mask,
             int len,
             const topo_route *mr,
             int nmr,
             int *unknown);
static void
pin_walk_free(pin_walk *w);
static int
pin_routes_away(const pin_walk *w,
                int unknown,
                const char *root,
                const pin_routes *pr,
                const char *first,
                const char *a,
                const char *o);
static int
pin_vrf_free(const char *root, const char *a);

/* Gate d for one other port o (see niql_pair_pin.arp_ok): 1 it does not hear the card's ARP or
 * will not answer for the card's address; 0 an IPoIB port on the card's L2 that can answer; -1 a
 * port whose L2 cannot be read that can, or one that can unless it holds no address, which the
 * cut address list cannot say. addressed: o holds an IPv4 address (1, 0, or -1 unknown: the list
 * is cut), in_subnet one in the card's subnet (likewise). card: the card's netdev; ib: it is
 * IPoIB, its prefix mine and partition mkey (-1 unreadable). first: the netdev the subnet's first
 * route leaves by, NULL unknown; pr: the subnet's routes. h: the host's addresses, cut: h's list is
 * cut (stor_ifaddrs' 1).
 *
 * Linux answers a request for any local address on the port it reaches (arp_ignore 0) unless:
 * - the port's effective arp_ignore (the larger of conf/all and its own) is 1 or 2 (only its own
 *   addresses) or 8 (none); 3 refuses host-scope addresses alone, and 4-7 answer;
 * - the route to the asker from the card's address leaves by another port, with arp_filter on (it
 *   drops what that route does not send by it) or a strict rp_filter (the request fails the
 *   reverse-path test); a port holding no IPv4 address fails that test under a loose rp_filter
 *   too (the kernel's no-address rule). The asker is in the card's subnet, so the subnet's first
 *   route stands for that route; unknown keeps the port (rc8.34 took these two skips whatever the
 *   route, so a port holding the first route was skipped where it answers).
 * A bond's or a bridge's port hears the request, and its master, which takes the port's frames,
 * answers it (pin_enslaved): the master's arp_ignore, arp_filter, rp_filter, route and addresses
 * decide, and the card's own master is the card. rc8.34's re-review (entry 41): rc8.34 took such a
 * port as one that never answers.
 * Another VRF does not stop it: under Linux's default rule order (lookup local before the l3mdev
 * rule) the card's address is local there too, so the port counts, as in rc8.33. */
static int
pin_port_arp(const char *root,
             const stor_host *h,
             int cut,
             const char *card,
             const char *o,
             int addressed,
             int in_subnet,
             int ib,
             const uint8_t mine[8],
             long mkey,
             const char *first,
             const pin_routes *pr,
             const pin_walk *w,
             int wunk) {
    uint8_t theirs[8];
    const int known = ib && pin_ib_prefix(root, o, theirs) == 0;
    if (known) {
        const long okey = pin_pkey(root, o);
        if (memcmp(mine, theirs, 8) || (mkey >= 0 && okey >= 0 && mkey != okey)) {
            return 1; /* another InfiniBand subnet or partition */
        }
    } else if (!addressed || !in_subnet) {
        return 1; /* an L2 NIQL cannot read, outside the subnet that stands in for it */
    }
    char master[IFNAMSIZ] = "";
    const char *a = pin_enslaved(root, o, master, sizeof master); /* the port that answers */
    if (!a) {
        return -1; /* rc8.34's re-review (entry 103): who answers is unknown */
    }
    if (a != o) {
        if (!strcmp(a, card)) {
            return 1; /* the card's own master: the card answers, as it should */
        }
        addressed = pin_holds(h, cut, a, 0, 0, NULL);
    }
    const long ignore = pin_conf(root, a, "arp_ignore");
    if (ignore == 1 || ignore == 2 || ignore == 8) {
        return 1;
    }
    int unsure = 0; /* refused only if it holds no address, which the cut list cannot say */
    /* rc8.34.5 (CodeRabbit 6405530601 O2): the first route stands for the route to the asker only
     * where no route inside the subnet leaves by the port (or its master): a narrower route, or
     * another next hop of the first route, reaches some asker by it, and that asker gets an answer
     * (rc8.34.4 took the filters as proof from the first route alone). rc8.34.7 (#21362 CodeRabbit
     * 6422212074): the route is the policy rules' (pin_routes_away): every table their walk
     * reaches must send the askers away from the port, the main table only where the walk reaches
     * it; a walk NIQL could not read or model, or a port in a VRF (whose lookup is its VRF's
     * table), leaves the filters' proof unknown, -1 (rc8.34.6: the main table alone, a VRF's port
     * judged by it). */
    const int away = pin_routes_away(w, wunk, root, pr, first, a, o);
    if (away != 0) {
        const long rpf = pin_conf(root, a, "rp_filter");
        if (pin_conf(root, a, "arp_filter") >= 1 || rpf == 1 || (!addressed && rpf > 0)) {
            if (away > 0 && pin_vrf_free(root, a) > 0) {
                return 1;
            }
            unsure = 1;
        } else {
            unsure = addressed < 0 && rpf > 0;
        }
    }
    return known && !unsure ? 0 : -1;
}

/* Gate d's tally: a port's verdict r (pin_port_arp) into arp; 0 wins over -1, and arp_dev names
 * the port that set it. */
static void
pin_arp_tally(niql_pair_pin *f, int *arp, int r, const char *o) {
    if (r == 0) {
        *arp = 0;
        stor_cpy(f->arp_dev, sizeof f->arp_dev, o, strlen(o));
    } else if (r < 0) {
        if (*arp == 1) {
            stor_cpy(f->arp_dev, sizeof f->arp_dev, o, strlen(o));
        }
        *arp = -1;
    }
}

void
niqlr_sys_pin_facts(const char *root, const char *netdev, const char *ipv4, niql_pair_pin *f) {
    f->holders = f->prefix_len = f->route_first = f->rp_filter = f->arp_ok = -1;
    f->route_dev[0] = f->arp_dev[0] = 0;
    struct in_addr in;
    if (!netdev || !*netdev || !ipv4 || inet_pton(AF_INET, ipv4, &in) != 1) {
        return;
    }
    const uint32_t a = in.s_addr;
    stor_host *h = calloc(1, sizeof *h);
    topo_route *r = NULL;
    topo_nds *defaults = calloc(1, sizeof *defaults);
    if (!h || !defaults) {
        free(h);
        free(defaults);
        return;
    }
    const int ir = stor_ifaddrs(root, h);
    const int cut = ir > 0; /* the host holds more addresses than h */
    uint32_t mask = 0;
    int own = 0;
    /* rc8.34's re-review (entry 54): the holders of the card's address are counted over the whole
     * list (pin_holders), so a cut list, which gate d still reads below, leaves them exact; entry
     * 37 made them unknown there, so gate a failed for every card of a host with more than
     * STOR_IFS addresses. A list that could not be read leaves them unknown (it gave 0). */
    const int holders = ir < 0 ? ir : pin_holders(root, a, netdev, &own, &mask);
    f->holders = holders < 0 ? -1 : own ? holders : 0;
    const uint32_t m = ntohl(mask);
    const int len = __builtin_popcount(m);
    if (own && len > 0 && m == 0xffffffffu << (32 - len)) {
        f->prefix_len = len;
    }
    f->rp_filter = (int32_t)pin_conf(root, netdev, "rp_filter");
    if (f->prefix_len > 0) {
        const uint32_t net = a & mask;
        /* The subnet's route as the kernel takes it: the lowest metric, then the first listed. A
         * table not read whole may hold a first route past what was read: unknown (rc8.30).
         * rc8.34.8 (#21362 CodeRabbit 6426481599 O3 and O4, the main table too): read with
         * the dump's marks (topo_routes_x), so the main table follows the walk's rule for every
         * table: a route with a TOS is none of the filters' lookups (they carry TOS 0), and a throw
         * route first passes the askers on past the main table (pass), so route_first is unknown
         * there; marks that could not be read leave the table unread. rc8.34.7 took a TOS route or
         * a throw route (printed by "*") as an ordinary one. */
        const char *rwhy = NULL;
        int merr = 0;
        int nr = topo_routes_x(root, &r, defaults, &rwhy, NULL, &merr, 0), best = -1;
        if (merr && !rwhy) {
            rwhy = ROUTES_MARKS;
        }
        for (int k = 0; !rwhy && k < nr; ++k) {
            if (!r[k].tos && r[k].dest == net && r[k].mask == mask &&
                (best < 0 || r[k].metric < r[best].metric)) {
                best = k;
            }
        }
        const int pass = best >= 0 && r[best].kind == TOPO_RT_THROW;
        if (best >= 0 && !pass) {
            f->route_first = !strcmp(r[best].ifname, netdev);
            if (!f->route_first) {
                snprintf(f->route_dev, sizeof f->route_dev, "%s", r[best].ifname);
            }
        }
        /* ARP (gate d): each other port that can hear the card's ARP sits on another L2, or will
         * not answer for the card's address (pin_port_arp). The L2 is read for InfiniBand alone:
         * an IPoIB netdev's subnet prefix and partition key, one prefix and key counting as one L2
         * (separate fabrics that share a prefix, fe80:: by default, count as one: a documented
         * limit). rc8.34 (#23525 round 5's item 12): an IPoIB port on the card's L2 is checked
         * whatever its IP subnet, and whether or not it holds an IPv4 address (rc8.33 skipped
         * one outside the card's subnet before reading its prefix, and every port holding no IPv4
         * address; Linux answers ARP for any local address on the L2 the request reaches). A port
         * whose L2 cannot be read (Ethernet, RoCE) is checked only when it holds an address in
         * the card's subnet, the subnet standing in for its L2 (a documented limit). A port that
         * is down still counts (it can come up), and so does one of another hardware type in the
         * card's subnet (a peer whose route for the subnet leaves by Ethernet asks there). A bond's
         * or a bridge's port is judged by its master, which answers in its place (pin_port_arp). */
        uint8_t mine[8];
        const int ib = pin_ib_prefix(root, netdev, mine) == 0;
        const long mkey = ib ? pin_pkey(root, netdev) : -1;
        const char *first = f->route_first == 1 ? netdev :
            f->route_first == 0                 ? f->route_dev :
                                                  NULL;
        const pin_routes pr = {r, rwhy ? 0 : nr, best >= 0 ? r[best].group : -1, net, mask, pass};
        /* rc8.34.7: the policy rules' walk for the filters' lookups (NULL: the main table alone) */
        int wunk = 0;
        pin_walk *w = pin_walk_new(root, a, net, mask, len, r, rwhy ? 0 : nr, &wunk);
        int arp = 1;
        for (int k = 0; k < h->nifa && arp != 0; ++k) {
            const stor_ifa *o = &h->ifa[k];
            if (strcmp(o->name, netdev)) {
                pin_arp_tally(f,
                              &arp,
                              pin_port_arp(root,
                                           h,
                                           cut,
                                           netdev,
                                           o->name,
                                           1,
                                           (o->addr & mask) == net,
                                           ib,
                                           mine,
                                           mkey,
                                           first,
                                           &pr,
                                           w,
                                           wunk),
                              o->name);
            }
        }
        if ((ib || cut) && arp != 0) {
            /* The ports holding no IPv4 address. A listing that fails may hold one: unknown.
             * rc8.34's re-review (entry 37): an address list that is cut (the host holds more than
             * STOR_IFS) lacks the addresses past the cut, so for any card the ports it may have
             * cut are checked with what it cannot show taken as unknown: a port it shows no address
             * of may hold one (-1), and edge, the netdev of its last address, may hold more past
             * it, one in the card's subnet among them (a netdev's addresses come together, as the
             * kernel lists them to getifaddrs). rc8.34 took a port past the cut for one holding
             * none, which a loose rp_filter refuses, and for an Ethernet card checked none. */
            const char *edge = cut && h->nifa ? h->ifa[h->nifa - 1].name : NULL;
            char dir[PATH_MAX];
            DIR *d =
                snprintf(dir, sizeof dir, "%s/sys/class/net", root ? root : "") < (int)sizeof dir ?
                dir_open(dir) :
                NULL;
            int err = d ? 0 : ENOENT;
            for (struct dirent *e; d && arp != 0 && (e = dir_next(d, &err));) {
                if (!strcmp(e->d_name, netdev) || e->d_name[0] == '.') {
                    continue;
                }
                int in = 0;
                const int held = pin_holds(h, cut, e->d_name, net, mask, &in);
                /* else checked above with every fact known */
                if (held <= 0 || (edge && !in && !strcmp(e->d_name, edge))) {
                    pin_arp_tally(f,
                                  &arp,
                                  pin_port_arp(root,
                                               h,
                                               cut,
                                               netdev,
                                               e->d_name,
                                               held,
                                               cut ? -1 : 0,
                                               ib,
                                               mine,
                                               mkey,
                                               first,
                                               &pr,
                                               w,
                                               wunk),
                                  e->d_name);
                }
            }
            if (d) {
                dir_close(d);
            }
            if (err && arp == 1) {
                arp = -1;
            }
        }
        f->arp_ok = arp;
        pin_walk_free(w);
    }
    free(h);
    free(r);
    free(defaults);
}

static int
ip_of(const char *text, size_t len, uint32_t *ip) {
    char a[64];
    struct in_addr in;
    if (!len || len >= sizeof a) {
        return -1;
    }
    memcpy(a, text, len);
    a[len] = 0;
    if (inet_pton(AF_INET, a, &in) != 1) {
        return -1;
    }
    *ip = in.s_addr;
    return 0;
}

/* One mark per server: one that many mounts name takes one, leaving room for others (rc8.26.3). */
static void
stor_mark_once(stor_host *h, const char *ifn, uint32_t flag, const char *detail) {
    for (int q = 0; q < h->nmarks; ++q) {
        if (h->marks[q].flag == flag && !strcmp(h->marks[q].netdev, ifn) &&
            !strcmp(h->marks[q].detail, detail)) {
            return;
        }
    }
    stor_mark *m = stor_add(h, ifn, NULL, 0, flag);
    if (m) {
        stor_cpy(m->detail, sizeof m->detail, detail, strlen(detail));
    }
}

/* One mount's servers for stor_mounts: what each mark says, and the IPv6 routes, read once. */
typedef struct stor_mount {
    const char *root;
    const topo_route *r;
    int nr;
    stor_host *h;
    const char *fstype;
    int rdma; /* an NFS mount over RDMA (proto=rdma, or rdma6) */
    uint32_t flag;
    char detail[sizeof((stor_mark *)0)->detail];
    routes6 *r6;
} stor_mount;

static void
stor_mount_mark(void *arg, const char *ifn) {
    stor_mount *c = arg;
    stor_mark_once(c->h, ifn, c->flag, c->detail);
}

static void
stor_mount_server(void *arg, const fs_server *s) {
    stor_mount *c = arg;
    char a[INET6_ADDRSTRLEN] = "";
    inet_ntop(s->family == 4 ? AF_INET : AF_INET6, s->addr, a, sizeof a);
    c->flag = c->rdma ? NIQL_REMOTE_CF_STORAGE | NIQL_REMOTE_CF_NFS_RDMA : NIQL_REMOTE_CF_STORAGE;
    if (c->rdma) {
        stor_fmt(c->detail, sizeof c->detail, "nfs-rdma %s", a);
    } else {
        stor_fmt(c->detail, sizeof c->detail, "fs-server %s (%.24s)", a, c->fstype);
    }
    if (s->family == 4) {
        uint32_t v;
        memcpy(&v, s->addr, sizeof v);
        route_each(c->r, c->nr, v, stor_mount_mark, c); /* rc8.34.4 (F1): every next hop */
        return;
    }
    int fallback = 0;
    route6_note note = {c->detail, sizeof c->detail, 0, 0};
    const int r = route6_each(c->root, c->r6, s, stor_mount_mark, c, &fallback, &note);
    if (r < 0 || fallback) { /* rc8.34's re-review (entry 91): with the lookup's errno */
        const char *why = r >= 0 ? STORAGE_SCAN_ROUTE6Q :
            r == -ENOMEM         ? STORAGE_SCAN_NOMEM :
                                   STORAGE_SCAN_ROUTE6;
        stor_why(c->h, r >= 0 ? fallback : -r, "%s", why);
    }
}

/* The mounts: each file server's route (fs-server; nfs-rdma for an NFS mount with proto=rdma or
 * rdma6), and the RDMA-capable file systems mounted. As topo_storage reads them (fs_servers: IPv6
 * too, rc8.34): no name lookups. */
static void
stor_mounts(const char *root, const topo_route *r, int nr, stor_host *h) {
    int err = 0;
    char *text = read_all_err(root, "/proc/self/mountinfo", STORAGE_MOUNTINFO_MAX + 1, &err);
    if (!text) { /* no mount was checked: every card unchecked, never clean (rc8.30) */
        stor_why(h, err, "%s", err == ENOMEM ? STORAGE_SCAN_NOMEM : STORAGE_SCAN_UNREAD);
        return;
    }
    if (strlen(text) > STORAGE_MOUNTINFO_MAX) { /* more mounts follow */
        stor_why(h, 0, "%s", STORAGE_SCAN_LONG);
    }

    static const struct {
        const char *fstype;
        uint32_t bit;
    } rdma_fs[] = {{"gpfs", NIQL_REMOTE_FS_GPFS},
                   {"beegfs", NIQL_REMOTE_FS_BEEGFS},
                   {"wekafs", NIQL_REMOTE_FS_WEKAFS},
                   {"fuse.dfuse", NIQL_REMOTE_FS_DAOS},
                   {"ceph", NIQL_REMOTE_FS_CEPH},
                   {"fuse.ceph-fuse", NIQL_REMOTE_FS_CEPH}};

    routes6 r6 = {0};
    char *save = NULL;
    for (char *line = strtok_r(text, "\n", &save); line; line = strtok_r(NULL, "\n", &save)) {
        char *sep = strstr(line, " - ");
        char fstype[64], source[1024], opts[4096];
        source[0] = opts[0] = 0;
        if (!sep || sscanf(sep + 3, "%63s %1023s %4095s", fstype, source, opts) < 2) {
            continue;
        }
        for (size_t k = 0; k < sizeof rdma_fs / sizeof rdma_fs[0]; ++k) {
            if (!strcmp(fstype, rdma_fs[k].fstype)) {
                h->rdma_fs |= rdma_fs[k].bit;
            }
        }
        int rdma = 0;
        if (!strncmp(fstype, "nfs", 3) || !strcmp(fstype, "cifs") || !strcmp(fstype, "smb3")) {
            /* proto=rdma, or rdma6 over IPv6 (rc8.34's review) */
            for (char *q = strstr(opts, "proto=rdma"); q; q = strstr(q + 10, "proto=rdma")) {
                const char *e = q + 10 + (q[10] == '6');
                rdma |= (q == opts || q[-1] == ',') && (*e == 0 || *e == ',');
            }
        }
        stor_mount c = {
            .root = root, .r = r, .nr = nr, .h = h, .fstype = fstype, .rdma = rdma, .r6 = &r6};
        if (fs_servers(fstype, source, opts, stor_mount_server, &c) < 0) {
            stor_why(h, 0, "%s", STORAGE_SCAN_CEPH);
        }
    }
    free(text);
    free(r6.r);
}

static void
stor_lnet_mark(void *arg, const char *net, size_t nl, const char *ifn, size_t il) {
    stor_host *h = arg;
    char nd[32], nm[24];
    if (il >= sizeof nd) {
        return;
    }
    stor_cpy(nd, sizeof nd, ifn, il);
    stor_cpy(nm, sizeof nm, net, nl);
    stor_mark *m = stor_add(h, nd, NULL, 0, NIQL_REMOTE_CF_LNET);
    if (m) {
        stor_fmt(m->detail, sizeof m->detail, "lnet %s", nm[0] ? nm : "?");
    }
}

/* LNet's networks for the storage rule's marks: each netdev a network names (an o2ib network that
 * names none: ko2iblnd's ipif_name), with the network, through topo_lnet's parser (rc8.34: one
 * parser). Whether a list is whole is topo_lnet's to judge: under this rule a list that is not
 * makes the host inconclusive (every card and path unchecked). */
static void
stor_lnet(const char *root, stor_host *h) {
    (void)lnet_each(root, stor_lnet_mark, h, NULL);
}

/* The value of key= in a comma-separated "k=v,k=v" text, as a server's address (fs_server_of: IPv4,
 * or IPv6 with or without brackets and a %scope). 0, or -1. rc8.34's review: IPv6 too; rc8.33 read
 * IPv4 alone, and an IPv6 target was dropped, unmarked and unsaid. */
static int
kv_server(const char *text, const char *key, fs_server *s) {
    size_t kl = strlen(key);
    for (const char *p = text; p && *p;) {
        if (!strncmp(p, key, kl) && p[kl] == '=') {
            return fs_server_of(p + kl + 1, strcspn(p + kl + 1, ",\n "), s);
        }
        p = strchr(p, ',');
        p = p ? p + 1 : NULL;
    }
    return -1;
}

/* The netdev that holds a server's address on this host: IPv4 from the host's addresses
 * (stor_holder), IPv6 the first holder by name (addr_holders); NULL none. */
static const char *
stor_server_holder(const char *root,
                   const stor_host *h,
                   const fs_server *s,
                   char (*held)[IFNAMSIZ]) {
    if (s->family == 4) {
        uint32_t v;
        memcpy(&v, s->addr, sizeof v);
        return stor_holder(h, v);
    }
    return addr_holders(root, 6, s->addr, held, 4, NULL) > 0 ? held[0] : NULL;
}

/* One netdev of a storage target, marked c->flag with c->detail. */
static void
stor_target_add(void *arg, const char *nd) {
    stor_mount *c = arg;
    stor_mark *m = stor_add(c->h, nd, NULL, 0, c->flag);
    if (m) {
        stor_cpy(m->detail, sizeof m->detail, c->detail, strlen(c->detail));
    }
}

/* A storage target's netdevs, marked c->flag with c->detail: an IPv4 target's holder, else the main
 * table's longest route to it, as rc8.33 (rc8.34.4, CodeRabbit on #21362, F1: every next hop of a
 * multipath one, route_each); an IPv6 target's holder, else every route that may reach it
 * (route6_each, as for a file-system server; a target no route reaches leaves the host
 * inconclusive, STORAGE_SCAN_TARGET6). */
static void
stor_target_mark(stor_mount *c, const fs_server *s) {
    char held[4][IFNAMSIZ];
    const char *nd = stor_server_holder(c->root, c->h, s, held);
    if (nd) {
        stor_target_add(c, nd);
        return;
    }
    if (s->family == 4) {
        uint32_t v;
        memcpy(&v, s->addr, sizeof v);
        route_each(c->r, c->nr, v, stor_target_add, c);
        return;
    }
    int fallback = 0;
    route6_note note = {c->detail, sizeof c->detail, 0, 0};
    const int r = route6_each(c->root, c->r6, s, stor_mount_mark, c, &fallback, &note);
    if (r < 0 || fallback) { /* rc8.34's re-review (entry 91): with the lookup's errno */
        const char *why = r >= 0 ? STORAGE_SCAN_ROUTE6Q :
            r == -ENOMEM         ? STORAGE_SCAN_NOMEM :
                                   STORAGE_SCAN_TARGET6;
        stor_why(c->h, r >= 0 ? fallback : -r, "%s", why);
    }
}

/* A storage class's entries (/sys/class/nvme and the like), sorted: the count; 0 when the class is
 * absent; rc8.32 (#21362 O4) -errno when it can't be listed whole, and -ENOSPC when it has more
 * than max (rc8.31 kept the first max in directory order and said nothing). */
static int
dir_names(const char *root, const char *path, char names[][64], int max) {
    char p[PATH_MAX];
    if (snprintf(p, sizeof p, "%s%s", root ? root : "", path) >= (int)sizeof p) {
        return -ENAMETOOLONG;
    }
    DIR *d = dir_open(p);
    if (!d) {
        return errno == ENOENT || errno == ENOTDIR ? 0 : -errno;
    }
    int n = 0, over = 0, err = 0;
    struct dirent *e;
    while ((e = dir_next(d, &err)) != NULL) {
        if (e->d_name[0] != '.' && strlen(e->d_name) < 64) {
            if (n == max) {
                over = 1;
                break;
            }
            stor_cpy(names[n], 64, e->d_name, strlen(e->d_name));
            n++;
        }
    }
    dir_close(d);
    if (err || over) {
        return err ? -err : -ENOSPC;
    }
    qsort(names, (size_t)n, 64, cmp_name);
    return n;
}

/* rc8.32 (#21362 O4): a storage scan's class that could not be listed whole (-err; ENOSPC: more
 * entries than the scan holds; ENOMEM: no room to list it): the host is inconclusive, and every
 * card keeps TCP, with the first such reason. */
static void
stor_list_failed(stor_host *h, const char *path, int err) {
    stor_why(h,
             err,
             "%.96s: %s",
             path,
             err == ENOSPC     ? "more than 256 entries" :
                 err == ENOMEM ? "no memory to list it" :
                                 niqlr_errno_name(err));
}

/* rc8.34.4 (CodeRabbit on #21362, F3): a storage probe's read of an attribute whose absence means
 * another type (an NVMe transport, a SCSI host's proc_name or local_ib_device): r, its result, from
 * niqlr_sys_read. ENOENT (or no error) skips the device; any other error makes the scan
 * inconclusive, since the device may be the type the probe looks for (rc8.34.3 skipped it unsaid,
 * so a storage card it would have marked looked clean). */
static void
stor_read_failed(stor_host *h, const char *path, int r) {
    if (r < 0 && r != -ENOENT) {
        stor_why(h, -r, "%.96s: %s", path, niqlr_errno_name(r));
    }
}

/* NVMe over Fabrics controllers on RDMA: the netdev of their src_addr (or host_traddr), else the
 * route to their traddr (stor_target_mark; rc8.34's review: IPv6 too). rc8.34.4 (F3): an RDMA
 * controller whose address cannot be read makes the scan inconclusive. */
static void
stor_nvme(const char *root, const topo_route *r, int nr, stor_host *h) {
    char(*names)[64] = calloc(256, 64);
    if (!names) {
        stor_list_failed(h, "/sys/class/nvme", ENOMEM);
        return;
    }
    int n = dir_names(root, "/sys/class/nvme", names, 256);
    if (n < 0) {
        stor_list_failed(h, "/sys/class/nvme", -n);
    }
    routes6 r6 = {0};
    for (int i = 0; i < n; ++i) {
        char path[160], b[512];
        stor_fmt(path, sizeof path, "/sys/class/nvme/%s/transport", names[i]);
        int rr = niqlr_sys_read(root, path, b, sizeof b);
        if (rr < 0 || strcmp(b, "rdma")) {
            stor_read_failed(h, path, rr);
            continue;
        }
        stor_fmt(path, sizeof path, "/sys/class/nvme/%s/address", names[i]);
        rr = niqlr_sys_read(root, path, b, sizeof b);
        if (rr < 0) {
            stor_why(h, -rr, "%.96s: %s", path, niqlr_errno_name(rr)); /* an RDMA controller */
            continue;
        }
        fs_server src, dst;
        char held[4][IFNAMSIZ];
        const char *nd = NULL;
        if (kv_server(b, "src_addr", &src) == 0 || kv_server(b, "host_traddr", &src) == 0) {
            nd = stor_server_holder(root, h, &src, held);
        }
        const int have_dst = kv_server(b, "traddr", &dst) == 0;
        char a[INET6_ADDRSTRLEN] = "?";
        if (have_dst) {
            inet_ntop(dst.family == 4 ? AF_INET : AF_INET6, dst.addr, a, sizeof a);
        }
        stor_mount c = {
            .root = root, .r = r, .nr = nr, .h = h, .flag = NIQL_REMOTE_CF_NVMEOF, .r6 = &r6};
        stor_fmt(c.detail, sizeof c.detail, "nvmeof %.16s traddr=%s", names[i], a);
        if (nd) {
            stor_mark *m = stor_add(h, nd, NULL, 0, NIQL_REMOTE_CF_NVMEOF);
            if (m) {
                stor_cpy(m->detail, sizeof m->detail, c.detail, strlen(c.detail));
            }
        } else if (have_dst) {
            stor_target_mark(&c, &dst);
        }
    }
    free(r6.r);
    free(names);
}

/* iSER: the iSCSI connections whose SCSI host is iser (its proc_name), by the route to their
 * target (stor_target_mark; rc8.34's review: IPv6 too, as the kernel prints it, %pI6). */
static void
stor_iser(const char *root, const topo_route *r, int nr, stor_host *h) {
    char(*names)[64] = calloc(256, 64);
    if (!names) {
        stor_list_failed(h, "/sys/class/iscsi_connection", ENOMEM);
        return;
    }
    int n = dir_names(root, "/sys/class/iscsi_connection", names, 256);
    if (n < 0) {
        stor_list_failed(h, "/sys/class/iscsi_connection", -n);
    }
    routes6 r6 = {0};
    for (int i = 0; i < n; ++i) {
        char path[PATH_MAX], real[PATH_MAX], b[128];
        if (snprintf(path,
                     sizeof path,
                     "%s/sys/class/iscsi_connection/%s",
                     root ? root : "",
                     names[i]) >= (int)sizeof path) {
            continue;
        }
        if (!realpath(path, real)) {
            const int e = errno; /* rc8.34.4 (F3): ENOENT, a connection gone; else unknown */
            if (e != ENOENT) {
                stor_why(h, e, "%.96s: %s", path + (root ? strlen(root) : 0), niqlr_errno_name(e));
            }
            continue;
        }
        const char *host = NULL, *from = strstr(real, "/sys/devices/");
        size_t hl = 0;
        for (const char *p = strstr(from ? from : real, "/host"); p; p = strstr(p + 1, "/host")) {
            size_t d = strspn(p + 5, "0123456789");
            if (d && (p[5 + d] == '/' || !p[5 + d])) {
                host = p + 1, hl = 4 + d;
            }
        }
        char hostname[32];
        if (!host || hl >= sizeof hostname) {
            continue;
        }
        stor_cpy(hostname, sizeof hostname, host, hl);
        char rel[128];
        stor_fmt(rel, sizeof rel, "/sys/class/scsi_host/%s/proc_name", hostname);
        int rr = niqlr_sys_read(root, rel, b, sizeof b);
        if (rr < 0 || strcmp(b, "iser")) {
            stor_read_failed(h, rel, rr);
            continue;
        }
        fs_server tgt;
        stor_fmt(rel, sizeof rel, "/sys/class/iscsi_connection/%s/address", names[i]);
        rr = niqlr_sys_read(root, rel, b, sizeof b);
        if (rr < 0 || fs_server_of(b, strlen(b), &tgt) < 0) {
            char prel[128];
            stor_fmt(
                prel, sizeof prel, "/sys/class/iscsi_connection/%s/persistent_address", names[i]);
            const int rp = niqlr_sys_read(root, prel, b, sizeof b);
            if (rp < 0 || fs_server_of(b, strlen(b), &tgt) < 0) {
                /* rc8.34.4 (CodeRabbit on #21362, F3): an iSER connection whose target neither
                 * address gives cannot be placed: the scan is inconclusive (rc8.34.3 skipped it) */
                const int e = rr < 0 ? rr : rp < 0 ? rp : -EINVAL;
                stor_why(h,
                         -e,
                         "%.96s: %s",
                         rr < 0 ? rel : prel,
                         rr < 0 || rp < 0 ? niqlr_errno_name(e) : "unparsable");
                continue;
            }
        }
        char a[INET6_ADDRSTRLEN] = "?";
        inet_ntop(tgt.family == 4 ? AF_INET : AF_INET6, tgt.addr, a, sizeof a);
        stor_mount c = {
            .root = root, .r = r, .nr = nr, .h = h, .flag = NIQL_REMOTE_CF_ISER, .r6 = &r6};
        stor_fmt(c.detail, sizeof c.detail, "iser %s", a);
        stor_target_mark(&c, &tgt);
    }
    free(r6.r);
    free(names);
}

/* SRP hosts: the RDMA device and port each names. */
static void
stor_srp(const char *root, stor_host *h) {
    char(*names)[64] = calloc(256, 64);
    if (!names) {
        stor_list_failed(h, "/sys/class/scsi_host", ENOMEM);
        return;
    }
    int n = dir_names(root, "/sys/class/scsi_host", names, 256);
    if (n < 0) {
        stor_list_failed(h, "/sys/class/scsi_host", -n);
    }
    for (int i = 0; i < n; ++i) {
        char path[160], dev[64], b[32];
        stor_fmt(path, sizeof path, "/sys/class/scsi_host/%s/local_ib_device", names[i]);
        const int rr = niqlr_sys_read(root, path, dev, sizeof dev);
        if (rr <= 0) {
            stor_read_failed(h, path, rr); /* absent or empty: not an SRP host */
            continue;
        }
        stor_fmt(path, sizeof path, "/sys/class/scsi_host/%s/local_ib_port", names[i]);
        int port = niqlr_sys_read(root, path, b, sizeof b) > 0 ? atoi(b) : 0;
        stor_mark *m = stor_add(h, NULL, dev, port, NIQL_REMOTE_CF_SRP);
        if (m) {
            stor_fmt(m->detail, sizeof m->detail, "srp %.24s", names[i]);
        }
    }
    free(names);
}

/* ------------------------------------------- a small JSON reader, for cufile.json
 * cufile.json is JSON with // and / * * / comments. jv_* walk one value at a time (depth-bounded);
 * the caller looks for properties.rdma_dev_addr_list, an array of address strings. */
typedef struct jv {
    const char *p, *end;
    int bad;
} jv;

static void
jv_ws(jv *j) {
    while (j->p < j->end) {
        if (isspace((unsigned char)*j->p)) {
            j->p++;
        } else if (j->p + 1 < j->end && j->p[0] == '/' && j->p[1] == '/') {
            while (j->p < j->end && *j->p != '\n') {
                j->p++;
            }
        } else if (j->p + 1 < j->end && j->p[0] == '/' && j->p[1] == '*') {
            const char *e = j->p + 2;
            while (e + 1 < j->end && !(e[0] == '*' && e[1] == '/')) {
                e++;
            }
            if (e + 1 >= j->end) {
                j->bad = 1;
                j->p = j->end;
                return;
            }
            j->p = e + 2;
        } else {
            return;
        }
    }
}

/* A string at j->p (after its quote): its raw bytes [*s, *s + *len), escapes kept. */
static int
jv_string(jv *j, const char **s, size_t *len) {
    if (j->p >= j->end || *j->p != '"') {
        j->bad = 1;
        return -1;
    }
    const char *q = ++j->p;
    while (j->p < j->end && *j->p != '"') {
        j->p += *j->p == '\\' ? 2 : 1;
    }
    if (j->p >= j->end) {
        j->bad = 1;
        return -1;
    }
    *s = q;
    *len = (size_t)(j->p - q);
    j->p++;
    return 0;
}

static void
jv_skip(jv *j, int depth) {
    jv_ws(j);
    if (j->bad || j->p >= j->end || depth > 64) {
        j->bad = 1;
        return;
    }
    const char *s;
    size_t len;
    char c = *j->p;
    if (c == '"') {
        jv_string(j, &s, &len);
    } else if (c == '{' || c == '[') {
        char close_ = c == '{' ? '}' : ']';
        j->p++;
        jv_ws(j);
        if (j->p < j->end && *j->p == close_) {
            j->p++;
            return;
        }
        for (;;) {
            if (c == '{') {
                jv_ws(j);
                if (jv_string(j, &s, &len) < 0) {
                    return;
                }
                jv_ws(j);
                if (j->p >= j->end || *j->p != ':') {
                    j->bad = 1;
                    return;
                }
                j->p++;
            }
            jv_skip(j, depth + 1);
            jv_ws(j);
            if (j->bad || j->p >= j->end) {
                j->bad = 1;
                return;
            }
            if (*j->p == ',') {
                j->p++;
                continue;
            }
            if (*j->p == close_) {
                j->p++;
                return;
            }
            j->bad = 1;
            return;
        }
    } else {
        /* A number, true, false or null. */
        const char *q = j->p;
        while (j->p < j->end && (isalnum((unsigned char)*j->p) || strchr("+-.", *j->p))) {
            j->p++;
        }
        j->bad |= j->p == q;
    }
}

/* In the object at j->p, the value of key: j->p at it, 0; -1 absent (j->p past the object). A key
 * compared on the way that holds an escape (a backslash) is not decoded, so whether it is key is
 * unknown: the object is unparsable (j->bad), never "absent". rc8.34.3 (CodeRabbit on #21362):
 * rc8.34.2 compared the raw bytes, so an escaped spelling of key read as absent. */
static int
jv_find(jv *j, const char *key) {
    jv_ws(j);
    if (j->p >= j->end || *j->p != '{') {
        j->bad = 1;
        return -1;
    }
    j->p++;
    for (;;) {
        jv_ws(j);
        if (j->p < j->end && *j->p == '}') {
            j->p++;
            return -1;
        }
        const char *s;
        size_t len;
        if (jv_string(j, &s, &len) < 0) {
            return -1;
        }
        if (memchr(s, '\\', len)) {
            j->bad = 1;
            return -1;
        }
        jv_ws(j);
        if (j->p >= j->end || *j->p != ':') {
            j->bad = 1;
            return -1;
        }
        j->p++;
        if (len == strlen(key) && !strncmp(s, key, len)) {
            jv_ws(j);
            return 0;
        }
        jv_skip(j, 1);
        jv_ws(j);
        if (j->bad || j->p >= j->end) {
            j->bad = 1;
            return -1;
        }
        if (*j->p == ',') {
            j->p++;
        } else if (*j->p == '}') {
            j->p++;
            return -1;
        } else {
            j->bad = 1;
            return -1;
        }
    }
}

/* GPUDirect Storage: cufile.json's properties.rdma_dev_addr_list, each address's netdev. A config
 * that exists but cannot be read or parsed leaves every card unchecked. rc8.34.3 (CodeRabbit on
 * #21362): the whole list is read (rc8.34.2 stopped at 64 addresses and said nothing of the rest;
 * the marks' own room still reports an incomplete scan), and an address that holds an escape is
 * unparsable, since its decoded text is unknown (rc8.34.2 skipped it, so its card read clean). */
static void
stor_gds(const char *root, stor_host *h) {
    const char *env = getenv("CUFILE_ENV_PATH_JSON");
    const char *path = env && *env ? env : "/etc/cufile.json";
    char full[PATH_MAX];
    if (snprintf(full, sizeof full, "%s%s", root ? root : "", path) >= (int)sizeof full) {
        stor_why_last(h, ENAMETOOLONG, "gds %.96s: ENAMETOOLONG", path);
        return;
    }
    int fd = open(full, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        const int e = errno;
        if (e != ENOENT) {
            stor_why_last(h, e, "gds %.96s: %s", path, niqlr_errno_name(e));
        }
        return;
    }
    close(fd);
    int err = 0;
    char *text = read_all_err(root, path, 1u << 20, &err);
    if (!text) {
        stor_why_last(h, err, "gds %.96s: unreadable", path);
        return;
    }
    jv j = {text, text + strlen(text), 0};
    int found = jv_find(&j, "properties") == 0 && jv_find(&j, "rdma_dev_addr_list") == 0;
    if (found) {
        jv_ws(&j);
        if (j.p < j.end && *j.p == '[') {
            j.p++;
            while (!j.bad) { /* each step reads an entry, or sets bad: the list ends */
                jv_ws(&j);
                if (j.p < j.end && *j.p == ']') {
                    break;
                }
                const char *s;
                size_t len;
                uint32_t ip;
                if (j.p < j.end && *j.p == '"') {
                    if (jv_string(&j, &s, &len) == 0 && memchr(s, '\\', len)) {
                        j.bad = 1;
                    } else if (!j.bad && ip_of(s, len, &ip) == 0) {
                        const char *nd = stor_holder(h, ip);
                        if (nd) {
                            char a[INET_ADDRSTRLEN];
                            inet_ntop(AF_INET, &ip, a, sizeof a);
                            stor_mark *m = stor_add(h, nd, NULL, 0, NIQL_REMOTE_CF_GDS);
                            if (m) {
                                stor_fmt(m->detail, sizeof m->detail, "gds %s", a);
                            }
                        }
                    }
                } else {
                    jv_skip(&j, 1);
                }
                jv_ws(&j);
                if (j.p < j.end && *j.p == ',') {
                    j.p++;
                }
            }
        } else {
            /* a list that is not a list; rc8.34.7 (#21362 CodeRabbit 6422212074): or no value at
             * all, a file that ends after the key's colon (a cut write, a NUL there), which read as
             * no list: every card clean. rc8.34.8 (#21362 CodeRabbit 6426481599 O2): null only as a
             * whole token that its object goes on after (a comma or the closing brace next), so
             * "nullx", or a file that ends after null, is unparsable too (rc8.34.7 took any text
             * starting with null for no list) */
            int none = j.p + 4 <= j.end && !memcmp(j.p, "null", 4);
            if (none) {
                j.p += 4;
                jv_ws(&j);
                none = !j.bad && j.p < j.end && (*j.p == ',' || *j.p == '}');
            }
            if (!none) {
                j.bad = 1;
            }
        }
    }
    if (j.bad) {
        stor_why_last(h, 0, "gds %.96s: unparsable", path);
    }
    free(text);
}

/* mmfs.cfg is read whole up to MMFS_MAX bytes; read_all is asked for one byte more, so a file of
 * exactly MMFS_MAX still counts as whole. */
#define MMFS_MAX (1u << 16)

/* GPFS: mmfs.cfg's verbsPorts ("dev/port[/fabric] ..."), when it can be read, name its cards; then,
 * when it was read whole, GPFS's RDMA use is attributed by its config. A longer file keeps the
 * marks of its whole lines within the read and attributes nothing, which leaves GPFS to the
 * resource table, and its cards unchecked without one. rc8.34.2 (CodeRabbit on #23525): rc8.34.1
 * read 64 KiB and attributed GPFS whatever the length, so a port named past them was taken for
 * clean. */
static void
stor_gpfs(const char *root, stor_host *h) {
    if (!(h->rdma_fs & NIQL_REMOTE_FS_GPFS)) {
        return;
    }
    char *text = read_all(root, "/var/mmfs/gen/mmfs.cfg", MMFS_MAX + 1);
    if (!text) {
        return;
    }
    if (strlen(text) > MMFS_MAX) { /* a byte past it: more follow, the last line cut */
        char *nl = strrchr(text, '\n');
        *(nl ? nl : text) = 0;
    } else {
        h->fs_config |= NIQL_REMOTE_FS_GPFS;
    }
    char *save = NULL;
    for (char *line = strtok_r(text, "\n", &save); line; line = strtok_r(NULL, "\n", &save)) {
        while (*line == ' ' || *line == '\t') {
            ++line;
        }
        if (strncmp(line, "verbsPorts", 10) || (line[10] != ' ' && line[10] != '\t')) {
            continue;
        }
        char *s2 = NULL;
        for (char *w = strtok_r(line + 10, " \t", &s2); w; w = strtok_r(NULL, " \t", &s2)) {
            char dev[64];
            size_t dl = strcspn(w, "/");
            if (!dl || dl >= sizeof dev) {
                continue;
            }
            stor_cpy(dev, sizeof dev, w, dl);
            int port = w[dl] == '/' ? atoi(w + dl + 1) : 0;
            stor_mark *m = stor_add(h, NULL, dev, port, NIQL_REMOTE_CF_GPFS_PORT);
            if (m) {
                m->fs = NIQL_REMOTE_FS_GPFS;
                stor_fmt(m->detail, sizeof m->detail, "gpfs verbsPorts");
            }
        }
    }
    free(text);
}

/* ------------------------------------------- the kernel's RDMA resource table
 * Owners of RDMA resources, per device: the summary's counts of QPs, CM ids and contexts, then each
 * entry with its owner (a kernel module's name, or a process id whose comm names it). RDMA netlink
 * (NETLINK_RDMA, the nldev client), as rdma(8) reads it, unprivileged. A kind is read whole when
 * this process sees every entry the summary counts; only a device read whole in every kind decides
 * that a client is absent from it. The constants are the kernel's uapi (rdma/rdma_netlink.h). */
#define RNL_NETLINK_RDMA 20
#define RNL_NLDEV 5
#define RNL_TYPE(op) ((RNL_NLDEV << 10) + (op))

enum {
    RNL_CMD_RES_GET = 9,
    RNL_CMD_RES_QP_GET = 10,
    RNL_CMD_RES_CM_ID_GET = 11,
    RNL_CMD_RES_CTX_GET = 22,
};

enum {
    RNL_A_DEV_INDEX = 1,
    RNL_A_DEV_NAME = 2,
    RNL_A_RES_SUMMARY = 15,
    RNL_A_RES_SUMMARY_ENTRY = 16,
    RNL_A_RES_SUMMARY_ENTRY_NAME = 17,
    RNL_A_RES_SUMMARY_ENTRY_CURR = 18,
    RNL_A_RES_QP = 19,
    RNL_A_RES_QP_ENTRY = 20,
    RNL_A_RES_PID = 28,
    RNL_A_RES_KERN_NAME = 29,
    RNL_A_RES_CM_ID = 30,
    RNL_A_RES_CM_ID_ENTRY = 31,
    RNL_A_RES_CTX = 86,
    RNL_A_RES_CTX_ENTRY = 87,
};
#if defined(__has_include)
#if __has_include(<rdma/rdma_netlink.h>)
#include <rdma/rdma_netlink.h>
_Static_assert((int)RNL_NETLINK_RDMA == (int)NETLINK_RDMA, "NETLINK_RDMA");
_Static_assert((int)RNL_NLDEV == (int)RDMA_NL_NLDEV, "RDMA_NL_NLDEV");
_Static_assert((int)RNL_CMD_RES_GET == (int)RDMA_NLDEV_CMD_RES_GET, "RDMA_NLDEV_CMD_RES_GET");
_Static_assert((int)RNL_CMD_RES_QP_GET == (int)RDMA_NLDEV_CMD_RES_QP_GET,
               "RDMA_NLDEV_CMD_RES_QP_GET");
_Static_assert((int)RNL_CMD_RES_CM_ID_GET == (int)RDMA_NLDEV_CMD_RES_CM_ID_GET,
               "RDMA_NLDEV_CMD_RES_CM_ID_GET");
_Static_assert((int)RNL_CMD_RES_CTX_GET == (int)RDMA_NLDEV_CMD_RES_CTX_GET,
               "RDMA_NLDEV_CMD_RES_CTX_GET");
_Static_assert((int)RNL_A_DEV_INDEX == (int)RDMA_NLDEV_ATTR_DEV_INDEX, "RDMA_NLDEV_ATTR_DEV_INDEX");
_Static_assert((int)RNL_A_DEV_NAME == (int)RDMA_NLDEV_ATTR_DEV_NAME, "RDMA_NLDEV_ATTR_DEV_NAME");
_Static_assert((int)RNL_A_RES_SUMMARY == (int)RDMA_NLDEV_ATTR_RES_SUMMARY, "RES_SUMMARY");
_Static_assert((int)RNL_A_RES_SUMMARY_ENTRY == (int)RDMA_NLDEV_ATTR_RES_SUMMARY_ENTRY,
               "RES_SUMMARY_ENTRY");
_Static_assert((int)RNL_A_RES_SUMMARY_ENTRY_NAME == (int)RDMA_NLDEV_ATTR_RES_SUMMARY_ENTRY_NAME,
               "RES_SUMMARY_ENTRY_NAME");
_Static_assert((int)RNL_A_RES_SUMMARY_ENTRY_CURR == (int)RDMA_NLDEV_ATTR_RES_SUMMARY_ENTRY_CURR,
               "RES_SUMMARY_ENTRY_CURR");
_Static_assert((int)RNL_A_RES_QP == (int)RDMA_NLDEV_ATTR_RES_QP, "RES_QP");
_Static_assert((int)RNL_A_RES_QP_ENTRY == (int)RDMA_NLDEV_ATTR_RES_QP_ENTRY, "RES_QP_ENTRY");
_Static_assert((int)RNL_A_RES_PID == (int)RDMA_NLDEV_ATTR_RES_PID, "RES_PID");
_Static_assert((int)RNL_A_RES_KERN_NAME == (int)RDMA_NLDEV_ATTR_RES_KERN_NAME, "RES_KERN_NAME");
_Static_assert((int)RNL_A_RES_CM_ID == (int)RDMA_NLDEV_ATTR_RES_CM_ID, "RES_CM_ID");
_Static_assert((int)RNL_A_RES_CM_ID_ENTRY == (int)RDMA_NLDEV_ATTR_RES_CM_ID_ENTRY,
               "RES_CM_ID_ENTRY");
_Static_assert((int)RNL_A_RES_CTX == (int)RDMA_NLDEV_ATTR_RES_CTX, "RES_CTX");
_Static_assert((int)RNL_A_RES_CTX_ENTRY == (int)RDMA_NLDEV_ATTR_RES_CTX_ENTRY, "RES_CTX_ENTRY");
#endif
#endif

/* Owners that mean storage use (by name prefix, lower case; a longer prefix first). */
static const struct {
    const char *prefix, *kind;
    uint32_t fs; /* the RDMA-capable file system whose client it is, 0 none */
} STOR_OWNERS[] = {
    {"ko2iblnd", "lnet", 0},
    {"rpcrdma", "nfs-rdma", 0},
    {"xprtrdma", "nfs-rdma", 0},
    {"svcrdma", "nfs-rdma server", 0},
    {"nvme_rdma", "nvmeof", 0},
    {"nvmet_rdma", "nvmeof target", 0},
    {"ib_isert", "iser target", 0},
    {"ib_iser", "iser", 0},
    {"ib_srpt", "srp target", 0},
    {"ib_srp", "srp", 0},
    {"rds_rdma", "rds", 0},
    {"mmfsd", "gpfs", NIQL_REMOTE_FS_GPFS},
    {"beegfs", "beegfs", NIQL_REMOTE_FS_BEEGFS},
    {"weka", "wekafs", NIQL_REMOTE_FS_WEKAFS},
    {"dfuse", "daos", NIQL_REMOTE_FS_DAOS},
    {"daos", "daos", NIQL_REMOTE_FS_DAOS},
    {"ceph", "ceph", NIQL_REMOTE_FS_CEPH},
};

/* Owners named as non-storage infrastructure: the verbs core's and the driver's own QPs, the
 * connection manager (its passive-side ids; the user of a connection shows on its QPs under its own
 * name), IPoIB, MADs, Spectrum-X congestion control, the subnet manager and the address cache. */
static const char *const INFRA_OWNERS[] = {"ib_core",
                                           "mlx5_ib",
                                           "rdma_cm",
                                           "ib_cm",
                                           "ib_ipoib",
                                           "ib_mad",
                                           "ib_sa",
                                           "doca_spcx_cc",
                                           "opensm",
                                           "ibacm"};

static int
owner_storage(const char *name) {
    for (size_t k = 0; k < sizeof STOR_OWNERS / sizeof STOR_OWNERS[0]; ++k) {
        if (!strncmp(name, STOR_OWNERS[k].prefix, strlen(STOR_OWNERS[k].prefix))) {
            return (int)k;
        }
    }
    return -1;
}

static int
owner_infra(const char *name) {
    for (size_t k = 0; k < sizeof INFRA_OWNERS / sizeof INFRA_OWNERS[0]; ++k) {
        if (!strncmp(name, INFRA_OWNERS[k], strlen(INFRA_OWNERS[k]))) {
            return 1;
        }
    }
    return 0;
}

/* The Slurm job a cgroup text names ("/job_<id>/" or at a line's end), as "job_<id>"; "" none. */
static void
job_of(const char *cgroup, char *out, size_t cap) {
    out[0] = 0;
    for (const char *p = cgroup ? strstr(cgroup, "/job_") : NULL; p; p = strstr(p + 1, "/job_")) {
        size_t d = strspn(p + 5, "0123456789");
        if (d && (p[5 + d] == '/' || p[5 + d] == '\n' || !p[5 + d]) && 4 + d < cap) {
            stor_cpy(out, cap, p + 1, 4 + d);
            return;
        }
    }
}

static stor_res_dev *
res_dev(stor_host *h, const char *name) {
    for (int k = 0; k < h->nres; ++k) {
        if (!strcmp(h->res_devs[k].name, name)) {
            return &h->res_devs[k];
        }
    }
    if (h->nres == STOR_RES_DEVS || strlen(name) >= sizeof h->res_devs[0].name) {
        return NULL;
    }
    stor_res_dev *d = &h->res_devs[h->nres++];
    memset(d, 0, sizeof *d);
    stor_cpy(d->name, sizeof d->name, name, strlen(name));
    for (int k = 0; k < RES_KINDS; ++k) {
        d->count[k] = -1;
    }
    return d;
}

/* One entry of kind on device d: owner is a kernel module's name, or pid > 0 a process. */
static void
res_entry(const char *root, stor_host *h, stor_res_dev *d, int kind, const char *kern, int pid) {
    d->seen[kind]++;
    char name[64] = "", path[64], cg[4096];
    int own = 0;
    if (kern && *kern) {
        stor_cpy(name, sizeof name, kern, strlen(kern));
    } else if (pid > 0) {
        stor_fmt(path, sizeof path, "/proc/%d/comm", pid);
        if (niqlr_sys_read(root, path, name, sizeof name) <= 0) {
            stor_fmt(name, sizeof name, "pid %d", pid);
        }
        if (h->job[0]) {
            char job[32];
            stor_fmt(path, sizeof path, "/proc/%d/cgroup", pid);
            job_of(niqlr_sys_read(root, path, cg, sizeof cg) > 0 ? cg : NULL, job, sizeof job);
            own = !strcmp(job, h->job);
        }
    } else {
        stor_cpy(name, sizeof name, "?", 1);
    }
    char lower[64];
    size_t n = 0;
    for (const char *p = name; *p && n + 1 < sizeof lower; ++p) {
        if (*p != '[' && *p != ']') {
            lower[n++] = (char)tolower((unsigned char)*p);
        }
    }
    lower[n] = 0;
    int s = owner_storage(lower);
    if (s >= 0) {
        for (int k = 0; k < h->nmarks; ++k) {
            const stor_mark *m = &h->marks[k];
            if (m->flag == NIQL_REMOTE_CF_RES_STORAGE && !strcmp(m->device, d->name) &&
                !strncmp(m->detail + 9, STOR_OWNERS[s].kind, strlen(STOR_OWNERS[s].kind)) &&
                m->detail[9 + strlen(STOR_OWNERS[s].kind)] == ':') {
                return; /* this kind already marks the device */
            }
        }
        stor_mark *m = stor_add(h, NULL, d->name, 0, NIQL_REMOTE_CF_RES_STORAGE);
        if (m) {
            m->fs = STOR_OWNERS[s].fs;
            stor_fmt(m->detail, sizeof m->detail, "rdma-res %s: %.40s", STOR_OWNERS[s].kind, name);
        }
        return;
    }
    if (own || owner_infra(lower)) {
        return;
    }
    for (int k = 0; k < d->nuncl; ++k) {
        if (!strcmp(d->uncl[k], name)) {
            return;
        }
    }
    if (d->nuncl < STOR_UNCL) {
        stor_cpy(d->uncl[d->nuncl], sizeof d->uncl[0], name, strlen(name));
        d->nuncl++;
    } else {
        d->more++;
    }
}

/* Tests: <root>/niql-rdma-res, lines "dev <name> [qp N] [cm_id N] [ctx N]" (the summary), "<kind>
 * <dev> kern <module>" or "<kind> <dev> pid <pid>" (an entry), "fail <kind> <dev> <errno>" (that
 * dump failed), "error <errno>" (the table unreadable). Without the file, a sys_root has no table.
 */
static void
res_fake(const char *root, stor_host *h, char *text) {
    char *save = NULL;
    h->res = 1;
    for (char *line = strtok_r(text, "\n", &save); line; line = strtok_r(NULL, "\n", &save)) {
        char w[5][64];
        int nw = sscanf(line, "%63s %63s %63s %63s %63s", w[0], w[1], w[2], w[3], w[4]);
        /* rc8.34.4 (CodeRabbit on #21362, F4): a blank line, or a fail record without its kind,
         * holds nothing to read (rc8.34.3 compared w[0], or w[1], unset) */
        if (nw < 1 || (nw < 2 && !strcmp(w[0], "fail"))) {
            continue;
        }
        if (nw >= 2 && !strcmp(w[0], "error")) {
            h->res = -atoi(w[1]) ? -atoi(w[1]) : -EIO;
            return;
        }
        if (nw >= 2 && !strcmp(w[0], "dev")) {
            stor_res_dev *d = res_dev(h, w[1]);
            char *p = line;
            for (int k = 0; d && k < RES_KINDS; ++k) {
                char key[16];
                stor_fmt(key, sizeof key, " %s ", RES_KIND[k]);
                if ((p = strstr(line, key)) != NULL) {
                    d->count[k] = atoll(p + strlen(key));
                }
            }
            continue;
        }
        int kind = -1;
        for (int k = 0; k < RES_KINDS; ++k) {
            if (!strcmp(w[!strcmp(w[0], "fail") ? 1 : 0], RES_KIND[k])) {
                kind = k;
            }
        }
        if (kind < 0) {
            continue;
        }
        if (!strcmp(w[0], "fail") && nw >= 4) {
            stor_res_dev *d = res_dev(h, w[2]);
            if (d) {
                d->err[kind] = -atoi(w[3]) ? -atoi(w[3]) : -EIO;
            }
        } else if (nw >= 4) {
            stor_res_dev *d = res_dev(h, w[1]);
            if (d) {
                res_entry(root,
                          h,
                          d,
                          kind,
                          !strcmp(w[2], "kern") ? w[3] : NULL,
                          !strcmp(w[2], "pid") ? atoi(w[3]) : 0);
            }
        }
    }
}

#define RNL_BUF (64u << 10)

typedef struct rnl {
    int fd;
    uint32_t seq;
    uint64_t deadline;
    uint8_t *buf;
} rnl;

/* The attributes of a payload, by type: tb[type] = the attribute, NULL absent. */
static void
rnl_parse(const uint8_t *p, size_t len, const struct nlattr **tb, int max) {
    memset(tb, 0, sizeof *tb * (size_t)max);
    while (len >= NLA_HDRLEN) {
        const struct nlattr *a = (const struct nlattr *)(const void *)p;
        if (a->nla_len < NLA_HDRLEN || a->nla_len > len) {
            return;
        }
        int type = a->nla_type & NLA_TYPE_MASK;
        if (type < max) {
            tb[type] = a;
        }
        size_t step = NLA_ALIGN(a->nla_len);
        if (step >= len) {
            return;
        }
        p += step;
        len -= step;
    }
}

static const uint8_t *
rnl_data(const struct nlattr *a, size_t *len) {
    *len = a->nla_len - NLA_HDRLEN;
    return (const uint8_t *)a + NLA_HDRLEN;
}

static uint64_t
rnl_u64(const struct nlattr *a) {
    size_t len;
    const uint8_t *d = rnl_data(a, &len);
    uint64_t v = 0;
    if (len >= 8) {
        memcpy(&v, d, 8);
    } else if (len >= 4) {
        uint32_t x;
        memcpy(&x, d, 4);
        v = x;
    }
    return v;
}

static void
rnl_str(const struct nlattr *a, char *out, size_t cap) {
    size_t len;
    const uint8_t *d = rnl_data(a, &len);
    stor_cpy(out, cap, (const char *)d, strnlen((const char *)d, len));
}

/* One dump request (cmd, with dev_index when >= 0), then each reply message to fn. 0, or -errno. */
static int
rnl_dump(rnl *r,
         int cmd,
         int dev_index,
         void (*fn)(const struct nlattr **tb, void *arg),
         void *arg) {
    struct {
        struct nlmsghdr h;
        uint8_t attrs[NLA_HDRLEN + 4];
    } req;

    memset(&req, 0, sizeof req);
    req.h.nlmsg_type = (uint16_t)RNL_TYPE(cmd);
    req.h.nlmsg_flags = NLM_F_REQUEST | NLM_F_DUMP;
    req.h.nlmsg_seq = ++r->seq;
    size_t len = NLMSG_HDRLEN;
    if (dev_index >= 0) {
        struct nlattr *a = (struct nlattr *)(void *)req.attrs;
        a->nla_len = NLA_HDRLEN + 4;
        a->nla_type = RNL_A_DEV_INDEX;
        uint32_t v = (uint32_t)dev_index;
        memcpy(req.attrs + NLA_HDRLEN, &v, 4);
        len += NLA_ALIGN(a->nla_len);
    }
    req.h.nlmsg_len = (uint32_t)len;
    struct sockaddr_nl to = {.nl_family = AF_NETLINK};
    if (sendto(r->fd, &req, len, 0, (const struct sockaddr *)&to, sizeof to) < 0) {
        return -errno;
    }
    for (;;) {
        struct pollfd pf = {.fd = r->fd, .events = POLLIN};
        int pr = niql__poll(&pf, 1, r->deadline);
        if (pr == -EINTR) {
            continue;
        }
        if (pr <= 0) {
            return pr < 0 ? pr : -ETIMEDOUT;
        }
        ssize_t n = recv(r->fd, r->buf, RNL_BUF, MSG_DONTWAIT | MSG_TRUNC);
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN) {
                continue;
            }
            return -errno;
        }
        if ((size_t)n > RNL_BUF) {
            return -EMSGSIZE;
        }
        int left = (int)n;
        for (const struct nlmsghdr *h = (const struct nlmsghdr *)(const void *)r->buf;
             NLMSG_OK(h, left);
             h = NLMSG_NEXT(h, left)) {
            if (h->nlmsg_seq != r->seq) {
                continue;
            }
            if (h->nlmsg_type == NLMSG_DONE) {
                return 0;
            }
            if (h->nlmsg_type == NLMSG_ERROR) {
                const struct nlmsgerr *e = NLMSG_DATA(h);
                return e->error ? e->error : 0;
            }
            if (h->nlmsg_type != RNL_TYPE(cmd)) {
                continue;
            }
            const struct nlattr *tb[RNL_A_RES_CTX_ENTRY + 1];
            rnl_parse(
                NLMSG_DATA(h), h->nlmsg_len - NLMSG_HDRLEN, tb, (int)(sizeof tb / sizeof tb[0]));
            fn(tb, arg);
            if (!(h->nlmsg_flags & NLM_F_MULTI)) {
                return 0;
            }
        }
    }
}

typedef struct rnl_devs {
    int n;
    int index[STOR_RES_DEVS];
    char name[STOR_RES_DEVS][64];
    stor_host *h;
} rnl_devs;

static void
rnl_summary(const struct nlattr **tb, void *arg) {
    rnl_devs *v = arg;
    if (!tb[RNL_A_DEV_INDEX] || !tb[RNL_A_DEV_NAME] || v->n == STOR_RES_DEVS) {
        return;
    }
    char name[64];
    rnl_str(tb[RNL_A_DEV_NAME], name, sizeof name);
    stor_res_dev *d = res_dev(v->h, name);
    if (!d) {
        return;
    }
    v->index[v->n] = (int)rnl_u64(tb[RNL_A_DEV_INDEX]);
    stor_cpy(v->name[v->n], sizeof v->name[0], name, strlen(name));
    v->n++;
    if (!tb[RNL_A_RES_SUMMARY]) {
        return;
    }
    size_t len;
    const uint8_t *p = rnl_data(tb[RNL_A_RES_SUMMARY], &len);
    while (len >= NLA_HDRLEN) {
        const struct nlattr *e = (const struct nlattr *)(const void *)p;
        if (e->nla_len < NLA_HDRLEN || e->nla_len > len) {
            break;
        }
        if ((e->nla_type & NLA_TYPE_MASK) == RNL_A_RES_SUMMARY_ENTRY) {
            const struct nlattr *sb[RNL_A_RES_SUMMARY_ENTRY_CURR + 1];
            size_t el;
            const uint8_t *ed = rnl_data(e, &el);
            rnl_parse(ed, el, sb, (int)(sizeof sb / sizeof sb[0]));
            if (sb[RNL_A_RES_SUMMARY_ENTRY_NAME] && sb[RNL_A_RES_SUMMARY_ENTRY_CURR]) {
                char kind[16];
                rnl_str(sb[RNL_A_RES_SUMMARY_ENTRY_NAME], kind, sizeof kind);
                for (int k = 0; k < RES_KINDS; ++k) {
                    if (!strcmp(kind, RES_KIND[k])) {
                        d->count[k] = (int64_t)rnl_u64(sb[RNL_A_RES_SUMMARY_ENTRY_CURR]);
                    }
                }
            }
        }
        size_t step = NLA_ALIGN(e->nla_len);
        if (step >= len) {
            break;
        }
        p += step;
        len -= step;
    }
}

typedef struct rnl_kind {
    const char *root;
    stor_host *h;
    int kind;
} rnl_kind;

static void
rnl_entries(const struct nlattr **tb, void *arg) {
    rnl_kind *v = arg;
    static const int table[RES_KINDS] = {RNL_A_RES_QP, RNL_A_RES_CM_ID, RNL_A_RES_CTX};
    static const int entry[RES_KINDS] = {
        RNL_A_RES_QP_ENTRY, RNL_A_RES_CM_ID_ENTRY, RNL_A_RES_CTX_ENTRY};
    if (!tb[RNL_A_DEV_NAME] || !tb[table[v->kind]]) {
        return;
    }
    char name[64];
    rnl_str(tb[RNL_A_DEV_NAME], name, sizeof name);
    stor_res_dev *d = res_dev(v->h, name);
    if (!d) {
        return;
    }
    size_t len;
    const uint8_t *p = rnl_data(tb[table[v->kind]], &len);
    while (len >= NLA_HDRLEN) {
        const struct nlattr *e = (const struct nlattr *)(const void *)p;
        if (e->nla_len < NLA_HDRLEN || e->nla_len > len) {
            break;
        }
        if ((e->nla_type & NLA_TYPE_MASK) == entry[v->kind]) {
            const struct nlattr *eb[RNL_A_RES_KERN_NAME + 1];
            size_t el;
            const uint8_t *ed = rnl_data(e, &el);
            rnl_parse(ed, el, eb, (int)(sizeof eb / sizeof eb[0]));
            char kern[64] = "";
            if (eb[RNL_A_RES_KERN_NAME]) {
                rnl_str(eb[RNL_A_RES_KERN_NAME], kern, sizeof kern);
            }
            int pid = eb[RNL_A_RES_PID] ? (int)rnl_u64(eb[RNL_A_RES_PID]) : 0;
            res_entry(v->root, v->h, d, v->kind, kern[0] ? kern : NULL, pid);
        }
        size_t step = NLA_ALIGN(e->nla_len);
        if (step >= len) {
            break;
        }
        p += step;
        len -= step;
    }
}

/* The resource table: the fake file under a sys_root, else RDMA netlink, bounded at 2 s. */
static void
stor_res(const char *root, stor_host *h) {
    char cg[4096];
    job_of(niqlr_sys_read(root, "/proc/self/cgroup", cg, sizeof cg) > 0 ? cg : NULL,
           h->job,
           sizeof h->job);
    if (root && *root) {
        char *text = read_all(root, "/niql-rdma-res", 1u << 20);
        if (!text) {
            h->res = -ENOENT;
            return;
        }
        res_fake(root, h, text);
        free(text);
        return;
    }
    rnl r = {.fd = socket(AF_NETLINK, SOCK_RAW | SOCK_CLOEXEC, RNL_NETLINK_RDMA),
             .deadline = niql_deadline_in_ns(2000000000ull)};
    if (r.fd < 0) {
        h->res = -errno;
        return;
    }
    rnl_devs *devs = calloc(1, sizeof *devs);
    r.buf = malloc(RNL_BUF);
    if (!devs || !r.buf) {
        h->res = -ENOMEM;
    } else {
        devs->h = h;
        int e = rnl_dump(&r, RNL_CMD_RES_GET, -1, rnl_summary, devs);
        h->res = e < 0 ? e : 1;
        static const int cmds[RES_KINDS] = {
            RNL_CMD_RES_QP_GET, RNL_CMD_RES_CM_ID_GET, RNL_CMD_RES_CTX_GET};
        for (int i = 0; e == 0 && i < devs->n; ++i) {
            stor_res_dev *d = res_dev(h, devs->name[i]);
            for (int k = 0; d && k < RES_KINDS; ++k) {
                rnl_kind v = {root, h, k};
                int64_t before = d->seen[k];
                int ek = rnl_dump(&r, cmds[k], devs->index[i], rnl_entries, &v);
                if (ek < 0) {
                    d->err[k] = ek;
                    d->seen[k] = before;
                    if (ek == -ETIMEDOUT) {
                        h->res = ek; /* the bound is spent: the rest is unread */
                        e = ek;
                        break;
                    }
                }
            }
        }
    }
    free(devs);
    free(r.buf);
    close(r.fd);
}

/* A device read whole: every kind's dump worked, and it saw what the summary counts. rc8.34's
 * re-review (entry 91): *err the failed dump's errno where one failed, else 0. */
static int
res_whole(const stor_res_dev *d, char *why, size_t cap, int *err) {
    *err = 0;
    if (!d) {
        stor_fmt(why, cap, "not listed");
        return 0;
    }
    for (int k = 0; k < RES_KINDS; ++k) {
        if (d->err[k] || d->count[k] < 0) {
            stor_fmt(why, cap, "%s unreadable", RES_KIND[k]);
            *err = -d->err[k];
            return 0;
        }
        if (d->count[k] > 0 && d->seen[k] < d->count[k]) {
            stor_fmt(why, cap, "%s %s", RES_KIND[k], d->seen[k] ? "partial" : "none seen");
            return 0;
        }
    }
    return 1;
}

static const char *
fs_name(uint32_t bit) {
    switch (bit) {
    case NIQL_REMOTE_FS_GPFS:
        return "gpfs";
    case NIQL_REMOTE_FS_BEEGFS:
        return "beegfs";
    case NIQL_REMOTE_FS_WEKAFS:
        return "wekafs";
    case NIQL_REMOTE_FS_DAOS:
        return "daos";
    default:
        return "ceph";
    }
}

static void
fs_names(uint32_t bits, char *out, size_t cap) {
    out[0] = 0;
    size_t n = 0;
    for (uint32_t b = 1; b <= NIQL_REMOTE_FS_CEPH; b <<= 1) {
        if (bits & b) {
            int w = snprintf(out + n, cap > n ? cap - n : 0, "%s%s", n ? ", " : "", fs_name(b));
            n += w > 0 ? (size_t)w : 0;
        }
    }
}

#if NIQL_TEST_HOOKS
/* Tests and the gates: the resource table as this library reads it, in niql-rdma-res's form plus
 * what the classes made of it: "res 1" (or "res -errno"), then per device "dev <name> qp C cm_id C
 * ctx C seen S S S err E E E", its storage marks "mark <dev> <words>" and its unclassified owners
 * "uncl <dev> <name>...". The length written, or -errno. */
int
niql_test_rdma_res(const char *root, char *buf, size_t cap) {
    stor_host *h = calloc(1, sizeof *h);
    if (!h || !buf || !cap) {
        free(h);
        return -EINVAL;
    }
    stor_res(root, h);
    size_t n = 0;
#define D(...) niqlr_appendf(buf, cap, &n, __VA_ARGS__) /* rc8.34.4 (F5): never past buf */
    D("res %d\n", h->res);
    for (int k = 0; k < h->nres; ++k) {
        const stor_res_dev *d = &h->res_devs[k];
        D("dev %s qp %lld cm_id %lld ctx %lld seen %lld %lld %lld err %d %d %d\n",
          d->name,
          (long long)d->count[0],
          (long long)d->count[1],
          (long long)d->count[2],
          (long long)d->seen[0],
          (long long)d->seen[1],
          (long long)d->seen[2],
          d->err[0],
          d->err[1],
          d->err[2]);
        for (int u = 0; u < d->nuncl; ++u) {
            D("uncl %s %s\n", d->name, d->uncl[u]);
        }
    }
    for (int k = 0; k < h->nmarks; ++k) {
        D("mark %s %s\n", h->marks[k].device, h->marks[k].detail);
    }
#undef D
    free(h);
    return n < cap ? (int)n : -ENOSPC;
}
#endif

/* Read every signal once. */
static stor_host *
stor_read(const char *root, const topo_route *r, int nr) {
    stor_host *h = niql__calloc(1, sizeof *h);
    if (!h) {
        return NULL;
    }
    /* rc8.34's re-review (entry 37's cause): an address list that is cut, or could not be read,
     * leaves the guard's networks and the targets' source holders unknown: every card unchecked.
     * rc8.34 judged by the addresses it held, so a storage network past the cut was never seen. */
    const int ir = stor_ifaddrs(root, h);
    if (ir != 0) {
        stor_why(h, ir < 0 ? -ir : 0, "%s", ir > 0 ? STORAGE_SCAN_IFS : STORAGE_SCAN_IFA);
    }
    stor_mounts(root, r, nr, h);
    stor_lnet(root, h);
    stor_nvme(root, r, nr, h);
    stor_iser(root, r, nr, h);
    stor_srp(root, h);
    stor_gds(root, h);
    stor_gpfs(root, h);
    stor_res(root, h);
    return h;
}

/* ------------------------------------------- the storage rule on the cards */
/* Append ", what" to a list in buf, once. */
static void
det_add(char *buf, size_t cap, const char *what) {
    size_t have = strlen(buf), wl = strlen(what);
    for (const char *p = buf; *p;) {
        size_t l = strcspn(p, ",");
        if (l == wl && !strncmp(p, what, wl)) {
            return;
        }
        p += l;
        p += strspn(p, ", ");
    }
    if (have + 2 + wl + 1 > cap) {
        if (have + (have ? 6 : 4) <= cap && strcmp(buf + have - (have >= 3 ? 3 : have), "...")) {
            memcpy(buf + have, have ? ", ..." : "...", have ? 6 : 4);
        }
        return;
    }
    if (have) {
        memcpy(buf + have, ", ", 2);
        have += 2;
    }
    memcpy(buf + have, what, wl + 1);
}

/* rc8.34's re-review (entry 64's reason): a mark whose route the plain query gave (route6_query's
 * note in its detail). A found list takes such marks first, so that det_add, which drops a whole
 * item that does not fit, never drops a note for another server's text. */
static int
mark_plain(const stor_mark *m) {
    return strstr(m->detail, ROUTE6_PLAIN) != NULL;
}

/* rc8.34's re-review (entry 64's reason): a found list (a noted item first) into dst, cap bytes
 * with its NUL, its first note kept whole: where the list does not fit, its later items give way
 * first (", ..."), then that item's server text ("..."), then the ", ..." (entry 89). A list
 * without a note is cut as stor_cpy cuts, and so is one whose cap is too small for the note itself
 * (entry 83: a listed card that could not be read, whose prefix and scan text leave less room than
 * the longest note). */
static void
found_fit(char *dst, size_t cap, const char *found) {
    const size_t fl = strlen(found);
    const char *nt = strstr(found, ROUTE6_PLAIN);
    const char *ne = nt ? strchr(nt + strlen(ROUTE6_PLAIN), ')') : NULL;
    if (!cap) {
        return;
    }
    if (fl < cap || !ne) {
        stor_cpy(dst, cap, found, fl);
        return;
    }
    const size_t item = (size_t)(ne + 1 - found), nl = (size_t)(ne + 1 - nt);
    const size_t more = fl > item ? 5 : 0; /* entry 83: ", ..." for the items it drops, always */
    if (item + more < cap) {
        memcpy(dst, found, item);
        memcpy(dst + item, ", ...", more);
        dst[item + more] = 0;
    } else if (nl + 3 < cap) {
        /* rc8.34's re-review (entry 89): where the note fits but not with its ", ...", the note
         * whole, the ", ..." giving way (the candidate before cut the note there) */
        const size_t m = nl + 3 + more < cap ? more : 0;
        const size_t keep = cap - 1 - nl - 3 - m;
        memcpy(dst, found, keep);
        memcpy(dst + keep, "...", 3);
        memcpy(dst + keep + 3, nt, nl);
        memcpy(dst + keep + 3 + nl, ", ...", m);
        dst[keep + 3 + nl + m] = 0;
    } else {
        stor_cpy(dst, cap, found, fl);
    }
}

/* rc8.34's re-review (entry 80): the room found_fit gives a found list in a reason of cap bytes,
 * used of them taken before it (its clause's own words included): with a note, enough to keep tail
 * bytes for the clauses after it whole where the note still fits whole, else the note alone
 * (end: what a reason that runs over cap writes at its end, "..."); 0 for a list without a note,
 * which keeps its old cut. */
static size_t
found_room(const char *found, size_t cap, size_t used, size_t tail, size_t end) {
    const char *nt = strstr(found, ROUTE6_PLAIN);
    const char *ne = nt ? strchr(nt + strlen(ROUTE6_PLAIN), ')') : NULL;
    if (!ne) {
        return 0;
    }
    const size_t nl = (size_t)(ne + 1 - nt);
    if (used + tail + nl + 4 < cap) {
        return cap - used - tail;
    }
    return used + end < cap ? cap - used - end : 0;
}

#if NIQL_TEST_HOOKS
/* Tests: det_add itself, for its bounds. */
void
niql_test_det_add(char *buf, size_t cap, const char *what) {
    det_add(buf, cap, what);
}
#endif

/* The IPv4 networks of a card's netdevs ("a.b.c.d/len"), with masks: the guard's, at most
 * STOR_NETS. */
#define STOR_NETS 512

typedef struct stor_net {
    uint32_t net, mask;
    int card;
    char text[24];
} stor_net;

static void
net_text(uint32_t net, uint32_t mask, char *out, size_t cap) {
    char a[INET_ADDRSTRLEN];
    inet_ntop(AF_INET, &net, a, sizeof a);
    stor_fmt(out, cap, "%s/%d", a, __builtin_popcount(mask));
}

#define CF_STORE (NIQL_REMOTE_CF_STORAGE | NIQL_REMOTE_CF_LNET | NIQL_REMOTE_CF_STORAGE_USE)

/* Per-card text the storage rule keeps while it runs (the reasons are composed after the tiers). */
typedef struct stor_text {
    char found[160]; /* storage use found, the marks' words */
    char net[96]; /* the guard's */
    char unchecked[128];
    int unchecked_oom; /* rc8.34's re-review (entry 91): unchecked's cause was out of memory alone
                        */
    char not_ruled_out[160];
} stor_text;

/* rc8.34's re-review (entry 76): the storage card's item the guard quotes: the first of its found
 * list without a plain-query note (noted items come first), else the first item's server text. */
static void
guard_item(char *dst, size_t cap, const char *found) {
    const char *pick = NULL;
    size_t plen = 0;
    for (const char *p = found; *p;) {
        const size_t l = strcspn(p, ",");
        const char *nt = strstr(p, ROUTE6_PLAIN);
        if (!(l == 3 && !strncmp(p, "...", 3))) {
            if (!nt || nt >= p + l) {
                pick = p, plen = l;
                break;
            }
            if (!pick) {
                pick = p, plen = (size_t)(nt - p);
            }
        }
        p += l;
        p += strspn(p, ", ");
    }
    stor_cpy(dst, cap, pick ? pick : "", plen);
}

/* The marks of every card, the unclassified owners, the checks that could not run, the guard (in
 * nets, STOR_NETS of them: the caller's, so a guard that cannot run never leaves its cards clean)
 * and the narrow rule; then the topology's storage fields. */
static void
stor_apply(stor_host *h, niql_remote_topo *t, const topo_nds *cnds, stor_text *tx, stor_net *nets) {
    uint32_t attributed = 0;
    for (int c = 0; c < t->ncards; ++c) {
        niql_remote_card *C = &t->cards[c];
        /* rc8.34's re-review (entry 64's reason): the marks the plain query gave first */
        for (int k = 0; k < 2 * h->nmarks; ++k) {
            const stor_mark *m = &h->marks[k % h->nmarks];
            if (mark_plain(m) != (k < h->nmarks)) {
                continue;
            }
            int hit = m->netdev[0] ?
                nds_has(&cnds[c], m->netdev, strlen(m->netdev)) :
                !strcmp(m->device, C->device) && (!m->port || !C->port || m->port == C->port);
            if (hit) {
                C->flags |= m->flag;
                attributed |= m->fs;
                det_add(tx[c].found, sizeof tx[c].found, m->detail);
            }
        }
        for (int k = 0; k < h->nres; ++k) {
            const stor_res_dev *d = &h->res_devs[k];
            if (strcmp(d->name, C->device) || !d->nuncl) {
                continue;
            }
            C->flags |= NIQL_REMOTE_CF_UNCLASSIFIED;
            for (int u = 0; u < d->nuncl && u < 3; ++u) {
                det_add(C->owners, sizeof C->owners, d->uncl[u]);
            }
            int more = d->nuncl - 3 + d->more;
            if (more > 0) {
                size_t l = strlen(C->owners);
                stor_fmt(C->owners + l, sizeof C->owners - l, " (+%d)", more);
            }
            t->unclassified++;
        }
    }
    /* The checks that could not run: the host's, then an RDMA-capable file system's per card. */
    uint32_t fs_open = h->rdma_fs & ~h->fs_config;
    char fs[64];
    fs_names(fs_open, fs, sizeof fs);
    if (fs_open && h->res < 0) {
        stor_why(h,
                 -h->res,
                 "%s mounted, its RDMA use not attributable; rdma res: %s",
                 fs,
                 niqlr_errno_name(h->res));
    }
    for (int c = 0; c < t->ncards; ++c) {
        niql_remote_card *C = &t->cards[c];
        if (h->inconclusive[0]) {
            C->flags |= NIQL_REMOTE_CF_UNCHECKED;
            stor_cpy(
                tx[c].unchecked, sizeof tx[c].unchecked, h->inconclusive, strlen(h->inconclusive));
            tx[c].unchecked_oom = h->why_oom && !h->why_other;
        } else if (fs_open) {
            const stor_res_dev *d = NULL;
            for (int k = 0; k < h->nres && !d; ++k) {
                d = strcmp(h->res_devs[k].name, C->device) ? NULL : &h->res_devs[k];
            }
            char why[48];
            int rerr = 0;
            if (!res_whole(d, why, sizeof why, &rerr)) {
                C->flags |= NIQL_REMOTE_CF_UNCHECKED;
                stor_fmt(
                    tx[c].unchecked, sizeof tx[c].unchecked, "%s mounted; rdma res %s", fs, why);
                tx[c].unchecked_oom = rerr == ENOMEM;
            }
        }
    }
    /* The guard: an address on the IPv4 network of a card with storage use (its first use). */
    int nn = 0;
    for (int c = 0; c < t->ncards; ++c) {
        const niql_remote_card *C = &t->cards[c];
        if (!(C->flags & CF_STORE)) {
            continue;
        }
        for (int k = 0; k < h->nifa && nn < STOR_NETS; ++k) {
            const stor_ifa *f = &h->ifa[k];
            if (!f->mask || !nds_has(&cnds[c], f->name, strlen(f->name))) {
                continue;
            }
            int dup = 0;
            for (int q = 0; q < nn && !dup; ++q) {
                dup = nets[q].net == (f->addr & f->mask) && nets[q].mask == f->mask;
            }
            if (!dup) {
                nets[nn].net = f->addr & f->mask;
                nets[nn].mask = f->mask;
                nets[nn].card = c;
                net_text(nets[nn].net, f->mask, nets[nn].text, sizeof nets[nn].text);
                nn++;
            }
        }
    }
    for (int c = 0; c < t->ncards; ++c) {
        niql_remote_card *C = &t->cards[c];
        if (C->flags & CF_STORE) {
            continue;
        }
        for (int k = 0; k < h->nifa && !(C->flags & NIQL_REMOTE_CF_STORAGE_NET); ++k) {
            const stor_ifa *f = &h->ifa[k];
            if (!f->mask || !nds_has(&cnds[c], f->name, strlen(f->name))) {
                continue;
            }
            for (int q = 0; q < nn; ++q) {
                /* Inside the storage network, by its mask: a /32 in a storage /24 is in it. */
                if (nets[q].card != c && nets[q].net == (f->addr & nets[q].mask)) {
                    const niql_remote_card *S = &t->cards[nets[q].card];
                    char first[96];
                    guard_item(first, sizeof first, tx[nets[q].card].found);
                    C->flags |= NIQL_REMOTE_CF_STORAGE_NET;
                    stor_fmt(tx[c].net,
                             sizeof tx[c].net,
                             "shares %s with %s: %s",
                             nets[q].text,
                             S->device,
                             first);
                    break;
                }
            }
        }
    }
    /* The narrow rule: a mounted RDMA-capable file system whose client shows on no card leaves a
     * card with an unclassified owner on TCP. */
    uint32_t unattributed = h->rdma_fs & ~attributed;
    if (unattributed) {
        char names[64];
        fs_names(unattributed, names, sizeof names);
        for (int c = 0; c < t->ncards; ++c) {
            niql_remote_card *C = &t->cards[c];
            if (C->flags & NIQL_REMOTE_CF_UNCLASSIFIED) {
                C->flags |= NIQL_REMOTE_CF_NOT_RULED_OUT;
                stor_fmt(tx[c].not_ruled_out,
                         sizeof tx[c].not_ruled_out,
                         "%s mounted, client unattributed; unclassified owners: %s",
                         names,
                         C->owners);
            }
        }
    }
    t->rdma_fs = h->rdma_fs;
    t->unattributed = unattributed;
    t->res = h->res;
    stor_cpy(t->inconclusive, sizeof t->inconclusive, h->inconclusive, strlen(h->inconclusive));
}

/* rc8.34's re-review (entry 64's reason): under the evidence rule too, which writes a
 * card no reason of its own, a card that lists a netdev the plain route query marked says so, the
 * nexthop object and why: after the text it holds (a scan card's), never over it. */
static void
plain_reason(niql_remote_card *C, const topo_nds *nds, const topo_nds *storage) {
    for (int k = 0; k < nds->n; ++k) {
        const int s = nds_find(storage, nds->name[k], strlen(nds->name[k]));
        if (s >= 0 && storage->plain_err[s]) {
            const size_t have = strnlen(C->reason, sizeof C->reason);
            stor_fmt(C->reason + have,
                     sizeof C->reason - have,
                     "%sstorage (by the plain query: nexthop %u: %s)",
                     have ? "; " : "",
                     (unsigned)storage->plain_id[s],
                     niqlr_errno_name(storage->plain_err[s]));
            return;
        }
    }
}

/* A card's reason under the storage rule, once its why is known; rc8.34.5, what names a card that
 * qualifies: "fabric" (the storage rule), or "by elimination" (tier 3, elim_reason). */
static void
stor_reason(niql_remote_card *C, const stor_text *x, const char *what) {
    char *r = C->reason;
    size_t cap = sizeof C->reason, n = 0;
#define R(...) niqlr_appendf(r, cap, &n, __VA_ARGS__) /* rc8.34.4 (F5): never past r */
    const char *sep = "";
    const uint32_t out = NIQL_REMOTE_CF_DEFAULT_ROUTE | CF_STORE | NIQL_REMOTE_CF_STORAGE_NET |
        NIQL_REMOTE_CF_UNCHECKED | NIQL_REMOTE_CF_NOT_RULED_OUT;
    /* rc8.34 (review entry 30): a card that could not be read keeps scan_card's text, first; its
     * unchecked mark is that scan's unless a storage check said more */
    char scan[sizeof C->reason] = "";
    if (C->why == NIQL_REMOTE_X_SCAN) {
        memcpy(scan, C->reason, sizeof scan);
    }
    if ((C->flags & out) && (C->flags & (NIQL_REMOTE_CF_JOB_LISTED | NIQL_REMOTE_CF_LISTED))) {
        R("%s but excluded: ", C->flags & NIQL_REMOTE_CF_LISTED ? "listed" : "listed by the job");
    }
    if (scan[0]) {
        R("%s", scan);
        sep = "; ";
    }
    if (C->flags & NIQL_REMOTE_CF_DEFAULT_ROUTE) {
        R("%sdefault-route", sep); /* rc8.34's re-review (entry 82): after a scan's text too */
        sep = "; ";
    }
    if (C->flags & CF_STORE) {
        /* rc8.34's re-review (entries 64's reason and 80): a note kept whole, and the clauses after
         * it whole where the note still fits, its server text giving way first; else clear of the
         * "..." a longer reason ends with */
        size_t tail = 0;
        if (C->flags & NIQL_REMOTE_CF_STORAGE_NET) {
            tail += strlen("; storage-network ()") + strlen(x->net);
        }
        if ((C->flags & NIQL_REMOTE_CF_UNCHECKED) && (!scan[0] || x->unchecked[0])) {
            tail += strlen("; storage-unchecked ()") + strlen(x->unchecked);
        }
        if (C->flags & NIQL_REMOTE_CF_NOT_RULED_OUT) {
            tail += strlen("; storage not ruled out: ") + strlen(x->not_ruled_out);
        }
        char f[sizeof x->found];
        const size_t room =
            found_room(x->found, cap, n + strlen(sep) + sizeof "storage ()" - 1, tail, 3);
        if (room) {
            found_fit(f, room, x->found);
        } else {
            stor_cpy(f, sizeof f, x->found, strlen(x->found));
        }
        R("%sstorage (%s)", sep, f);
        sep = "; ";
    }
    if (C->flags & NIQL_REMOTE_CF_STORAGE_NET) {
        R("%sstorage-network (%s)", sep, x->net);
        sep = "; ";
    }
    if ((C->flags & NIQL_REMOTE_CF_UNCHECKED) && (!scan[0] || x->unchecked[0])) {
        R("%sstorage-unchecked (%s)", sep, x->unchecked);
        sep = "; ";
    }
    if (C->flags & NIQL_REMOTE_CF_NOT_RULED_OUT) {
        R("%sstorage not ruled out: %s", sep, x->not_ruled_out);
        sep = "; ";
    }
    if (!*sep) {
        if (C->fabric) {
            /* A copy: snprintf's arguments are never fields of the card it writes. */
            char owners[sizeof C->owners];
            memcpy(owners, C->owners, sizeof owners);
            R("%s (%s, no storage use%s%s)",
              what,
              C->link_layer == 1 ? "IB" : "RoCE",
              owners[0] ? "; unclassified RDMA owners: " : "",
              owners);
        } else {
            R("%s", niql_remote_why_name(C->why));
        }
    }
#undef R
    if (n >= cap && cap > 4) {
        memcpy(r + cap - 4, "...", 4);
    }
}

/* A RoCE card's endpoint GID is an IPv4 address. */
static int
gid_v4(const niql_remote_card *c) {
    for (int k = 0; k < c->ngids; ++k) {
        if (c->gids[k].index == c->gid_index) {
            return is_v4_mapped(c->gids[k].gid);
        }
    }
    return 0;
}

/* rc8.34's re-review (entries 68 and 71): card b's only fabric evidence is a pairing (no
 * InfiniBand, VRF or job list, nor the storage rule's plain path), and for every GPU that pairs it
 * a card that could not be read, as if it could, sits nearer than b (PIX or PXB): those GPUs would
 * pair that card instead, so b would be no fabric card. The first such card's index, else -1 (a GPU
 * that keeps its pairing, or other evidence). The pairing's own rule: a GPU pairs its nearest
 * cards. */
static int
pairing_taken(const niql_remote_topo *t,
              int b,
              const topo_pci *gpci,
              const topo_pci *cpci,
              const topo_nds *cnds,
              int srule) {
    const niql_remote_card *B = &t->cards[b];
    const uint32_t other = NIQL_REMOTE_CF_IB | NIQL_REMOTE_CF_L3MASTER | NIQL_REMOTE_CF_JOB_LISTED;
    if (!(B->flags & NIQL_REMOTE_CF_PAIRED) || (B->flags & other) ||
        (srule && (B->link_layer == 1 || gid_v4(B)))) {
        return -1;
    }
    int by = -1;
    for (int g = 0; g < t->ngpus; ++g) {
        const niql_remote_gpu *G = &t->gpus[g];
        if ((G->dist != NIQL_REMOTE_DIST_PIX && G->dist != NIQL_REMOTE_DIST_PXB) ||
            topo_dist(&gpci[g], G->numa, &cpci[b], B->numa) != G->dist) {
            continue; /* b is not this GPU's pair */
        }
        int taken = -1;
        for (int c = 0; c < t->ncards && taken < 0; ++c) {
            /* entry 105: a port read DOWN pairs nothing, as a readable card's */
            const int ds = cnds[c].scan && cnds[c].scan_gid >= 0 &&
                    (!cnds[c].scan_own || cnds[c].scan_active) ?
                topo_dist(&gpci[g], G->numa, &cpci[c], t->cards[c].numa) :
                0;
            if ((ds == NIQL_REMOTE_DIST_PIX || ds == NIQL_REMOTE_DIST_PXB) && ds < G->dist) {
                taken = c;
            }
        }
        if (taken < 0) {
            return -1; /* this GPU keeps its pairing, so b stays a fabric card */
        }
        by = by < 0 ? taken : by;
    }
    return by;
}

/* rc8.34's re-review (entries 93 and 98): a card's NUMA node as niqlr_sys_dev_numa reads it, -1
 * unknown, with OWN_NUMA in *oom where its read ran out of memory. */
static int
card_numa(const char *root, const char *dev, int *oom) {
    char path[256];
    int v;
    snprintf(path, sizeof path, "/sys/class/infiniband/%s/device/numa_node", dev);
    const int r = read_int(root, path, &v);
    *oom |= r == -ENOMEM ? OWN_NUMA : 0;
    return r == 0 ? v : -1;
}

/* What own (OWN_*) names, for a reason: "NUMA node", "PCI path and netdevs", ... */
static void
own_text(int own, char *buf, size_t cap) {
    static const char *const name[] = {"PCI path", "NUMA node", "GIDs", "VRF", "netdevs"};
    int n = 0, left = 0;
    for (int k = 0; k < 5; ++k) {
        left += (own >> k) & 1;
    }
    buf[0] = 0;
    for (int k = 0; k < 5; ++k) {
        if (!((own >> k) & 1)) {
            continue;
        }
        const size_t have = strlen(buf);
        snprintf(buf + have, cap - have, "%s%s", !n ? "" : left == 1 ? " and " : ", ", name[k]);
        n++;
        left--;
    }
}

/* rc8.34's re-review (entries 93, 98 and 101, main's call (b)): card c, read as any card's
 * (topo_run), whose own facts (own: OWN_*) ran out of memory: a card that could not be read
 * (ENOMEM), kept with what it read and never read again (memory still short fails a second read as
 * it failed the first; f4f42cb9 read it again, and a second failure judged it against the facts it
 * lacked, so another card was taken unsaid). scan_rank judges what it lacks in its favour. Its
 * netdevs count as not all read only where its netdevs listing or its GIDs could not be read (gerr:
 * their first failure), never for its node, path or VRF alone. rc8.34.2 (CodeRabbit on #23525):
 * also a card whose GIDs could not be read for another cause (gerr, neither absent nor EINVAL: a
 * GID's or its netdev's read), which could not be read with that cause, the definite one (entry 91:
 * a definite cause beats ENOMEM). rc8.34.1 judged it a readable card on the netdevs it did read, so
 * a VLAN known only through a GID that could not be read never met the rules. rc8.34.8 (#21362, the
 * RoCE side of B's unread-VRF fix): so is a card a usable GID's netdev's master link could not be
 * read for (verr, topo_gids'), with that cause: its VRF, as for ENOMEM (OWN_VRF), judged in its
 * favour; the GIDs' cause first where both failed. scan_def names the fact. */
static void
scan_keep(niql_remote_card *c, topo_nds *nd, int own, int gerr, int verr) {
    const int def = gerr && gerr != -ENOMEM ? OWN_GIDS : verr ? OWN_VRF : 0;
    const int definite = def == OWN_GIDS ? gerr : def ? verr : 0;
    nd->scan = definite ? definite : -ENOMEM;
    nd->scan_def = def;
    nd->scan_oom = own;
    nd->scan_own = own | def | (verr ? OWN_VRF : 0);
    nd->scan_active = c->active; /* entry 105: read, so never judged ACTIVE in its favour */
    nd->scan_unread = gerr != 0 || (own & OWN_NDS);
    /* a GID it would use: its own; GIDs not read whole, or a link layer unknown (judged InfiniBand,
     * entry 61): maybe (0) */
    nd->scan_gid = c->gid_index >= 0               ? c->gid_index :
        gerr || (own & OWN_GIDS) || !c->link_layer ? 0 :
                                                     -1;
    c->active = 0;
    c->gid_index = -1;
    c->rate_gbps = -1;
    char what[64], dw[16] = "";
    if (def) {
        own_text(def, dw, sizeof dw); /* GIDs, or VRF */
    }
    if (definite && (own & ~def)) { /* its other own facts ran out of memory */
        own_text(own & ~def, what, sizeof what);
        stor_fmt(c->reason,
                 sizeof c->reason,
                 "scan: port %d's %s could not be read (%s), nor its %s (ENOMEM)",
                 c->port,
                 dw,
                 niqlr_errno_name(definite),
                 what);
    } else if (definite) {
        stor_fmt(c->reason,
                 sizeof c->reason,
                 "scan: port %d's %s could not be read (%s)",
                 c->port,
                 dw,
                 niqlr_errno_name(definite));
    } else {
        own_text(own, what, sizeof what);
        stor_fmt(c->reason,
                 sizeof c->reason,
                 "scan: port %d's %s could not be read (ENOMEM)",
                 c->port,
                 what);
    }
}

/* rc8.34 (review entry 30): a card whose port's state (port > 0) or whose device's ports (port 0)
 * could not be read, err its -errno. It stays in the topology but is never usable: active 0,
 * gid_index -1, and (scan_rank) why NIQL_REMOTE_X_SCAN, unchecked, its reason saying what could not
 * be read. Its device's facts (PCI, NUMA node, its function's netdevs) are read as any card's, and
 * a known port's link layer and GIDs, so that scan_rank can judge whether it could have been the
 * caller's choice. The first candidate failed the whole topology here, so one bad card cost every
 * GPU its card; rc8.33 dropped the card unsaid, and rc8.32 failed the topology for a ports listing.
 * A card whose own facts ran out of memory is scan_keep's. -1 when the cards are full (truncated).
 */
static int
scan_card(const char *root,
          niql_remote_topo *t,
          const char *dev,
          int port,
          int link,
          int err,
          const topo_pci *pci,
          const uint8_t *want,
          topo_pci *cpci,
          topo_nds *cnds) {
    if (t->ncards == NIQL_REMOTE_TOPO_CARDS) {
        t->truncated = 1;
        return -1;
    }
    const int k = t->ncards;
    niql_remote_card *c = &t->cards[k];
    topo_nds *nd = &cnds[k];
    cpci[k] = *pci;
    snprintf(c->device, sizeof c->device, "%s", dev);
    if (pci->n) {
        snprintf(c->pci, sizeof c->pci, "%s", pci->chain[pci->n - 1]);
    }
    c->port = port;
    c->link_layer = link;
    c->rate_gbps = -1;
    c->numa = niqlr_sys_dev_numa(root, dev);
    c->gpu = -1;
    c->gid_index = -1;
    nd->scan = err;
    nd->scan_unread = !port;
    nd->scan_gid = 0; /* port 0: it may have one */
    if (port) {
        int gerr = 0;
        /* rc8.34's re-review (entry 61): an unknown link layer is judged as InfiniBand (scan_rank),
         * so its GID is InfiniBand's, GID 0 when the port has one; the RoCE rule could find none
         * and call the card unaddressed, its GPU then getting another card unsaid */
        c->link_layer = link ? link : 1;
        topo_gids(root, c, want, nd, &gerr, NULL, NULL);
        c->link_layer = link;
        nd->scan_gid = gerr ? 0 : c->gid_index; /* a GID it would use; unread GIDs: maybe */
        nd->scan_unread = gerr != 0;
        c->gid_index = -1;
        /* rc8.34's re-review (entry 100): an out of memory may be its link layer's */
        stor_fmt(c->reason,
                 sizeof c->reason,
                 err == -ENOMEM ? "scan: port %d's state or link layer could not be read (%s)" :
                                  "scan: port %d's state could not be read (%s)",
                 port,
                 niqlr_errno_name(err));
    } else {
        stor_fmt(c->reason,
                 sizeof c->reason,
                 "scan: its ports could not be listed (%s)",
                 niqlr_errno_name(err));
    }
    card_function_netdevs(root, c, nd);
    t->ncards++;
    return 0;
}

/* rc8.34.5 (fabric ports, piece 3): tier 3's candidates on a host topo_run admitted: each usable
 * RoCE v2 port whose GID is an IPv4 address its GID's own netdev holds in the caller's network
 * namespace (h, the storage scan's address list, read whole: a pod that sees a host's ports holds
 * none of their addresses), with nothing in out (the never rules, the storage scan's findings),
 * into elim[]. Then the stray-port guard: every candidate alike in link rate, MTU and IPv4 prefix
 * length, each known. Rails are built alike; a port that differs (a storage or management network
 * the rules did not mark, a port at another speed) or one whose facts cannot be read could be a
 * stray, so then no port is taken: tier 3 refuses rather than guess. A card that is no candidate
 * gets why in note[] (96 bytes each), and a refusal also goes in t->why_text. */
static void
elim_pass(const char *root,
          niql_remote_topo *t,
          const stor_host *h,
          uint32_t out,
          int *elim,
          char (*note)[96]) {
    int mtu[NIQL_REMOTE_TOPO_CARDS], plen[NIQL_REMOTE_TOPO_CARDS];
    for (int c = 0; c < t->ncards; ++c) {
        const niql_remote_card *C = &t->cards[c];
        mtu[c] = plen[c] = -1;
        if (!C->active || C->gid_index < 0 || (C->flags & out)) {
            continue; /* its reason or tags say why */
        }
        const niql_remote_gid *G = NULL;
        for (int k = 0; k < C->ngids && !G; ++k) {
            G = C->gids[k].index == C->gid_index ? &C->gids[k] : NULL;
        }
        if (C->link_layer != 2 || !G || !is_v4_mapped(G->gid)) {
            stor_fmt(note[c], sizeof note[c], "by elimination: no RoCE v2 IPv4 address");
            continue;
        }
        uint32_t a;
        memcpy(&a, G->gid + 12, 4);
        const stor_ifa *f = NULL;
        for (int k = 0; k < h->nifa && !f && G->netdev[0]; ++k) {
            f = h->ifa[k].addr == a && !strcmp(h->ifa[k].name, G->netdev) ? &h->ifa[k] : NULL;
        }
        if (!f) {
            char ip[INET_ADDRSTRLEN] = "?";
            inet_ntop(AF_INET, &a, ip, sizeof ip);
            stor_fmt(note[c],
                     sizeof note[c],
                     "by elimination: %s is not held by %s in this network namespace",
                     ip,
                     G->netdev[0] ? G->netdev : "its netdev");
            continue;
        }
        char path[96], b[32];
        snprintf(path, sizeof path, "/sys/class/net/%s/mtu", G->netdev);
        mtu[c] = niqlr_sys_read(root, path, b, sizeof b) >= 0 && isdigit((unsigned char)b[0]) ?
            atoi(b) :
            -1;
        plen[c] = f->mask ? __builtin_popcount(f->mask) : -1;
        elim[c] = 1;
    }
    char refuse[96] = "";
    for (int c = 0, first = -1; c < t->ncards && !refuse[0]; ++c) {
        if (!elim[c]) {
            continue;
        }
        const niql_remote_card *C = &t->cards[c];
        const char *unknown = C->rate_gbps <= 0 ? "link rate" :
            mtu[c] < 0                          ? "MTU" :
            plen[c] < 0                         ? "prefix length" :
                                                  NULL;
        if (unknown) {
            stor_fmt(refuse,
                     sizeof refuse,
                     "by elimination: refused, %s:%d's %s unknown",
                     C->device,
                     C->port,
                     unknown);
            continue;
        }
        if (first < 0) {
            first = c;
            continue;
        }
        const niql_remote_card *F = &t->cards[first];
        if (C->rate_gbps != F->rate_gbps) {
            stor_fmt(refuse,
                     sizeof refuse,
                     "by elimination: refused, rates differ (%dG %s:%d, %dG %s:%d)",
                     F->rate_gbps,
                     F->device,
                     F->port,
                     C->rate_gbps,
                     C->device,
                     C->port);
        } else if (mtu[c] != mtu[first] || plen[c] != plen[first]) {
            const int m = mtu[c] != mtu[first];
            stor_fmt(refuse,
                     sizeof refuse,
                     "by elimination: refused, %s differ (%s%d %s:%d, %s%d %s:%d)",
                     m ? "MTUs" : "prefix lengths",
                     m ? "" : "/",
                     m ? mtu[first] : plen[first],
                     F->device,
                     F->port,
                     m ? "" : "/",
                     m ? mtu[c] : plen[c],
                     C->device,
                     C->port);
        }
    }
    if (refuse[0]) {
        for (int c = 0; c < t->ncards; ++c) {
            if (elim[c]) {
                elim[c] = 0;
                memcpy(note[c], refuse, sizeof refuse);
            }
        }
        stor_cpy(t->why_text, sizeof t->why_text, refuse, strlen(refuse));
    }
}

/* rc8.34.5 (fabric ports, piece 3): a card's reason where tier 3 judged the host (topo_run), under
 * the evidence rule: a card a never rule excludes keeps that rule's words alone, as before tier 3
 * (its tags, and plain_reason's); else a candidate's "by elimination (RoCE, no storage use)", a
 * card the storage scan marked in the storage rule's words, or why it is no candidate (note). */
static void
elim_reason(niql_remote_card *C, const stor_text *x, int cand, const char *note, uint32_t never) {
    const uint32_t scanned = NIQL_REMOTE_CF_STORAGE_USE | NIQL_REMOTE_CF_STORAGE_NET |
        NIQL_REMOTE_CF_UNCHECKED | NIQL_REMOTE_CF_NOT_RULED_OUT;
    if (C->flags & never) {
        return;
    }
    if (cand || (C->flags & scanned)) {
        stor_reason(C, x, "by elimination");
    } else if (note[0]) {
        stor_cpy(C->reason, sizeof C->reason, note, strlen(note));
    }
}

/* A card's place for the caller: C->fabric, then C->tier (1 its GPU's card, or listed; 2 another
 * fabric card on its node; rc8.34.5, 3 a card on its node by elimination) or, with tier 0, C->why.
 * full: its netdevs are more than the rules' list holds. elim: tier 3's candidate (elim_pass). */
static void
card_rank(const niql_remote_topo *t,
          niql_remote_card *C,
          int full,
          uint32_t never,
          uint32_t stored,
          uint32_t evidence,
          int srule,
          int elim,
          const char *devices,
          const topo_job *job) {
    const niql_remote_gpu *mine = t->gpu >= 0 ? &t->gpus[t->gpu] : NULL;
    int usable = C->active && C->gid_index >= 0;
    /* The storage rule: InfiniBand, or a RoCE v2 GID of an IPv4 address, is enough. */
    int plain = srule && usable && (C->link_layer == 1 || gid_v4(C));
    C->fabric = usable && !full && !(C->flags & (never | stored)) &&
        ((C->flags & evidence) || plain || elim);
    int socket = C->numa >= 0 ? C->numa : C->gpu >= 0 ? t->gpus[C->gpu].numa : -1;
    if (!C->active) {
        C->why = NIQL_REMOTE_X_DOWN;
    } else if (C->gid_index < 0) {
        C->why = NIQL_REMOTE_X_NO_ADDRESS;
    } else if (full) {
        C->why = NIQL_REMOTE_X_NAMES_FULL; /* the rules cannot clear names they do not hold */
    } else if (C->flags & never) {
        C->why = C->flags & NIQL_REMOTE_CF_DEFAULT_ROUTE ? NIQL_REMOTE_X_DEFAULT_ROUTE :
            C->flags & NIQL_REMOTE_CF_STORAGE            ? NIQL_REMOTE_X_STORAGE :
                                                           NIQL_REMOTE_X_LNET;
    } else if (C->flags & stored & NIQL_REMOTE_CF_STORAGE_USE) {
        C->why = NIQL_REMOTE_X_STORAGE_USE;
    } else if (C->flags & stored & NIQL_REMOTE_CF_STORAGE_NET) {
        C->why = NIQL_REMOTE_X_STORAGE_NETWORK;
    } else if (C->flags & stored & NIQL_REMOTE_CF_UNCHECKED) {
        C->why = NIQL_REMOTE_X_STORAGE_UNCHECKED;
    } else if (C->flags & stored & NIQL_REMOTE_CF_NOT_RULED_OUT) {
        C->why = NIQL_REMOTE_X_NOT_RULED_OUT;
    } else if (devices) {
        if (C->flags & NIQL_REMOTE_CF_LISTED) {
            C->tier = 1;
        } else {
            C->why = NIQL_REMOTE_X_NOT_LISTED;
        }
    } else if (job->set && !(C->flags & NIQL_REMOTE_CF_JOB_LISTED)) {
        C->why = NIQL_REMOTE_X_NOT_JOB_LISTED;
    } else if (!(C->flags & evidence) && !plain && !elim) {
        /* The storage rule needs an IPv4 RoCE v2 address where nothing else is evidence. */
        C->why = srule ? NIQL_REMOTE_X_NO_ADDRESS : NIQL_REMOTE_X_NOT_FABRIC;
    } else if (elim) { /* rc8.34.5 (fabric ports, piece 3): by elimination, on the caller's node */
        if (t->numa < 0 || socket == t->numa) {
            C->tier = 3;
        } else {
            C->why = NIQL_REMOTE_X_OTHER_SOCKET;
        }
    } else if ((C->flags & NIQL_REMOTE_CF_PAIRED) && mine && C->dist == mine->dist &&
               (mine->dist == NIQL_REMOTE_DIST_PIX || mine->dist == NIQL_REMOTE_DIST_PXB)) {
        C->tier = 1;
    } else if (t->numa < 0 || socket == t->numa) {
        C->tier = 2;
    } else {
        C->why = NIQL_REMOTE_X_OTHER_SOCKET;
    }
}

/* Whether a card at distance d is a GPU's nearest card behind a shared switch, the GPU's nearest
 * usable card being at G->dist. */
static int
nearest_card(int d, const niql_remote_gpu *G) {
    const int sw = G->dist == NIQL_REMOTE_DIST_PIX || G->dist == NIQL_REMOTE_DIST_PXB;
    return (d == NIQL_REMOTE_DIST_PIX || d == NIQL_REMOTE_DIST_PXB) && (!sw || d <= G->dist);
}

/* rc8.34 (review entry 30): what a card that could not be read (scan_card) would have been for the
 * caller, judged as if it could: its port ACTIVE, with the GID it would use, InfiniBand where its
 * link layer is unknown, and paired with each GPU whose nearest card behind a shared switch it
 * would be; the rest as any card's (card_rank: its never and storage marks, the lists, the tiers),
 * its GPU's card tier 1 even when nearer than the GPU's nearest usable card. Into cnds[c].scan_why
 * and .scan_tier. The card itself is never chosen: tier 0, why NIQL_REMOTE_X_SCAN, and unchecked.
 */
static void
scan_rank(niql_remote_topo *t,
          int c,
          topo_nds *cnds,
          const topo_pci *gpci,
          const topo_pci *cpci,
          uint32_t never,
          uint32_t stored,
          uint32_t evidence,
          int srule,
          const char *devices,
          const topo_job *job) {
    niql_remote_card *C = &t->cards[c];
    niql_remote_card w = *C;
    const int own = cnds[c].scan_own;
    /* rc8.34's re-review (entry 105): a port whose state was read keeps it (d83ae598 judged a DOWN
     * port ACTIVE when its other facts ran out of memory); one whose state could not be is ACTIVE
     */
    w.active = own ? cnds[c].scan_active : 1;
    w.gid_index = cnds[c].scan_gid;
    if (!w.link_layer) {
        w.link_layer = 1; /* unknown: it may be InfiniBand, the evidence */
    }
    if (w.link_layer == 1) {
        w.flags |= NIQL_REMOTE_CF_IB;
    }
    /* rc8.34's re-review (entry 98): its own facts that ran out of memory, in its favour, as an
     * unknown link layer is InfiniBand (entry 61): on the caller's node, a GID's netdev in a VRF
     * (the evidence), and a netdevs listing that failed no more names than the rules hold (its
     * "full" set aside; the storage guard still counts them unread, scan_unread) */
    if (own & OWN_NUMA) {
        w.numa = t->numa;
    }
    if (own & OWN_VRF) {
        w.flags |= NIQL_REMOTE_CF_L3MASTER;
    }
    if (!C->port) {
        if (devices && list_pos_any(devices, C->device) >= 0) {
            w.flags |= NIQL_REMOTE_CF_LISTED;
        }
        if (job->set && job_could_list(job, C->device)) {
            w.flags |= NIQL_REMOTE_CF_JOB_LISTED;
        }
    }
    for (int g = 0; g < t->ngpus; ++g) {
        const niql_remote_gpu *G = &t->gpus[g];
        if ((own & OWN_PCI) || nearest_card(topo_dist(&gpci[g], G->numa, &cpci[c], w.numa), G)) {
            /* entry 99: a path unknown may be any GPU's nearest card, the caller's first */
            w.flags |= NIQL_REMOTE_CF_PAIRED;
            if (w.gpu < 0) {
                w.gpu = (own & OWN_PCI) && t->gpu >= 0 ? t->gpu : g;
            }
        }
    }
    card_rank(
        t, &w, (own & OWN_NDS) ? 0 : cnds[c].full, never, stored, evidence, srule, 0, devices, job);
    const niql_remote_gpu *G = t->gpu >= 0 ? &t->gpus[t->gpu] : NULL;
    const int sw = G && (G->dist == NIQL_REMOTE_DIST_PIX || G->dist == NIQL_REMOTE_DIST_PXB);
    if (w.why == NIQL_REMOTE_X_OK && !devices && G && (own & OWN_PCI) &&
        (w.numa < 0 || G->numa < 0 || w.numa == G->numa)) {
        /* rc8.34's re-review (entry 99): its PCI path unknown, it may sit behind the GPU's switch:
         * the GPU's card (tier 1), nearer than the GPU's nearest readable card where that one is
         * PXB (PIX is the nearest there is); f4f42cb9 read it at no distance, never tier 1 */
        w.tier = 1;
        cnds[c].scan_nearer = sw && G->dist == NIQL_REMOTE_DIST_PXB;
    } else if (w.why == NIQL_REMOTE_X_OK && !devices && G && nearest_card(w.dist, G)) {
        w.tier = 1; /* its GPU's card */
        /* rc8.34's re-review (entry 59): nearer than the GPU's nearest readable card, it would
         * have been the GPU's only tier-1 card, ahead of every card the choice could be */
        cnds[c].scan_nearer = sw && w.dist < G->dist;
    }
    cnds[c].scan_why = w.why;
    cnds[c].scan_tier = w.tier;
    C->tier = 0;
    C->fabric = 0;
    C->why = NIQL_REMOTE_X_SCAN;
    C->flags |= NIQL_REMOTE_CF_UNCHECKED;
}

/* The topology under a rule; with keep, the storage rule's host signals stay for the caller.
 * scan_err (NULL: not wanted): 0, or (rc8.34 review entry 30) the -errno of the card that could
 * not be read and could have been the caller's choice (why NIQL_REMOTE_X_SCAN). scan_tier (NULL:
 * not wanted; NIQL_REMOTE_TOPO_CARDS entries), rc8.34's re-review (entry 59): for each card that
 * could not be read, the tier it would have had for the caller (1 or 2), else 0. nomem (NULL: not
 * wanted), rc8.34's re-review (entries 84 and 91): 1 when there is no choice for a storage check
 * the scan could not finish (storage-unchecked) and out of memory was its only cause, else 0. */
static int
topo_run(const char *root,
         int numa,
         const char *gpu_pci,
         const char *local_ip,
         const char *devices,
         const char *job_devices,
         uint32_t rule,
         niql_remote_topo *t,
         stor_host **keep,
         topo_nds **keep_nds,
         int *scan_err,
         int8_t *scan_tier,
         int *nomem) {
    uint32_t size = t->size;
    if (scan_err) {
        *scan_err = 0;
    }
    if (nomem) {
        *nomem = 0;
    }
    if (scan_tier) {
        memset(scan_tier, 0, NIQL_REMOTE_TOPO_CARDS);
    }
    memset(t, 0, sizeof *t);
    t->size = size;
    t->numa = numa;
    t->gpu = t->choice = -1;
    t->rule = rule;
    uint8_t want[16], *wantp = NULL;
    if (local_ip) {
        struct in_addr a4;
        struct in6_addr a6;
        memset(want, 0, sizeof want);
        if (inet_pton(AF_INET, local_ip, &a4) == 1) {
            want[10] = want[11] = 0xff;
            memcpy(want + 12, &a4, 4);
            wantp = want;
        } else if (inet_pton(AF_INET6, local_ip, &a6) == 1) {
            memcpy(want, &a6, 16);
            wantp = want;
        }
    }
    topo_pci *gpci = calloc(NIQL_REMOTE_TOPO_GPUS, sizeof *gpci);
    topo_pci *cpci = calloc(NIQL_REMOTE_TOPO_CARDS, sizeof *cpci);
    topo_nds *cnds = calloc(NIQL_REMOTE_TOPO_CARDS, sizeof *cnds); /* each card's, for the rules */
    char(*names)[64] = NULL; /* every device's name (niqlr_sys_devices) */
    if (!gpci || !cpci || !cnds) {
        free(gpci), free(cpci), free(cnds);
        return -ENOMEM;
    }
    /* rc8.32 (#23525 N10): GPUs that could not be listed fail the call, never a partial topology */
    char want_gpu[32] = "";
    if (gpu_pci && norm_bdf(gpu_pci, want_gpu, sizeof want_gpu) != 0) {
        want_gpu[0] = 0;
    }
    topo_unk
        unk[TOPO_UNK]; /* rc8.34's re-review (entries 106 and 110): functions of unknown kind */
    int nunk = 0, want_unk = 0;
    const int gr = topo_gpus(root, t, gpci, want_gpu[0] ? want_gpu : NULL, unk, &nunk, &want_unk);
    if (gr < 0) {
        free(gpci), free(cpci), free(cnds), free(names);
        return gr;
    }
    for (int g = 0; want_gpu[0] && g < t->ngpus; ++g) {
        if (!strcmp(t->gpus[g].pci, want_gpu)) {
            t->gpu = g;
        }
    }
    if ((t->gpu >= 0 && gpci[t->gpu].oom) || want_unk) {
        /* rc8.34's re-review (entries 93, 102, 106 and 111): the caller's own GPU's NUMA node or
         * PCI path could not be read for want of memory, or the GPU it names is a function whose
         * kind could not be read: the call fails, as for its listing (rc8.33 ranked the cards
         * without them). A named GPU not on the host ranks as rc8.33 ranked it. */
        free(gpci), free(cpci), free(cnds), free(names);
        return -ENOMEM;
    }
    if (t->numa < 0 && t->gpu >= 0) {
        t->numa = t->gpus[t->gpu].numa;
    }
    const int ndev = niqlr_sys_devices(root, &names); /* rc8.32: every device, sorted */
    if (ndev < 0) { /* rc8.32 (#21362 O4): the cards could not be listed, as for the GPUs */
        free(gpci), free(cpci), free(cnds), free(names);
        return ndev;
    }
    for (int i = 0; i < ndev; ++i) {
        char path[512], b[64];
        snprintf(path, sizeof path, "/sys/class/infiniband/%s/device", names[i]);
        topo_pci pci;
        const int pci_oom = topo_pci_of(root, path, &pci) == -ENOMEM ? OWN_PCI : 0; /* entry 93 */
        int ports = niqlr_sys_ports(root, names[i]);
        if (ports < 0 && !niqlr_sys_absent(ports)) {
            /* rc8.34 (review entry 30): its ports could not be listed: one card of unknown port
             * (0) that the caller's choice can wait on (scan_card, scan_rank); rc8.32 failed the
             * whole call, rc8.31 read it as no ports, the device's cards missing unsaid */
            scan_card(root, t, names[i], 0, 0, ports, &pci, wantp, cpci, cnds);
            continue;
        }
        for (int p = 1; p <= ports; ++p) {
            int link;
            int active = niqlr_sys_port_active(root, names[i], p, &link);
            if (active < 0 && !niqlr_sys_absent(active)) {
                /* rc8.34 (review entry 30): its state could not be read: a card the caller's choice
                 * can wait on, never chosen (scan_card, scan_rank); rc8.33 read it as no such
                 * port, so the fabric pick dropped the card unsaid and could choose another */
                if (scan_card(root, t, names[i], p, link, active, &pci, wantp, cpci, cnds) < 0) {
                    break;
                }
                continue;
            }
            if (active < 0) {
                continue; /* no such port */
            }
            if (t->ncards == NIQL_REMOTE_TOPO_CARDS) {
                t->truncated = 1;
                break;
            }
            niql_remote_card *c = &t->cards[t->ncards];
            cpci[t->ncards] = pci;
            snprintf(c->device, sizeof c->device, "%s", names[i]);
            if (pci.n) {
                snprintf(c->pci, sizeof c->pci, "%s", pci.chain[pci.n - 1]);
            }
            c->port = p;
            c->active = active == 1;
            c->link_layer = link;
            snprintf(path, sizeof path, "/sys/class/infiniband/%s/ports/%d/rate", names[i], p);
            c->rate_gbps =
                niqlr_sys_read(root, path, b, sizeof b) >= 0 && isdigit((unsigned char)b[0]) ?
                atoi(b) :
                -1;
            int oom = pci_oom, gerr = 0, verr = 0;
            c->numa = card_numa(root, names[i], &oom);
            c->gpu = -1;
            topo_gids(root, c, wantp, &cnds[t->ncards], &gerr, &oom, &verr);
            oom |= card_function_netdevs(root, c, &cnds[t->ncards]) == -ENOMEM ? OWN_NDS : 0;
            if (oom || gerr || verr) {
                /* rc8.34's re-review (entries 93, 98 and 101, main's call (b)): a card whose own
                 * facts ran out of memory is a card that could not be read (ENOMEM), judged as one
                 * whose state could not be (entry 59's rule) on what it read and, for what it
                 * lacks, in its favour; never a card judged on facts it lacks, which could give
                 * another card unsaid, as rc8.33 judged it. rc8.34.2: so is one whose GIDs could
                 * not be read for another cause (gerr), with that cause; rc8.34.8, one whose GID's
                 * VRF could not be (verr) */
                scan_keep(c, &cnds[t->ncards], oom, gerr, verr);
            }
            t->ncards++;
        }
    }
    /* The job's list, where NCCL reads it (rc8.34.5, fabric ports, piece 1): job_devices; else
     * NCCL_IB_HCA from the environment or NCCL's configuration files (niqlr_nccl_value); else
     * UCX_NET_DEVICES, then NIXL_UCX_NET_DEVICES, a UCX list only if it names an RDMA device here
     * (it may name netdevs for UCX's TCP transport). An inclusion list in NCCL's form that names no
     * RDMA device here is ignored (a warning): from the environment, the next one decides; the
     * caller's own, no list does. NCCL itself would stay on sockets with it, but it names nothing
     * NIQL could take (an image carrying another site's names, say). An exclusion list always
     * applies. rc8.34.5 (CodeRabbit 6405530601 O3): whether a list names a device here is read from
     * its whole string (job_names_here), past the TOPO_JOB names a cut list holds. */
    topo_job *job = calloc(1, sizeof *job);
    if (!job) {
        free(gpci), free(cpci), free(cnds), free(names);
        return -ENOMEM;
    }
    char hbuf[NCCL_VALUE];
    const char *list =
        job_devices ? job_devices : niqlr_nccl_value(root, "NCCL_IB_HCA", hbuf, sizeof hbuf);
    if (list && *list) {
        job_parse(list, 0, job);
        if (job->set && !job->exclude && !job_names_here(list, 0, names, ndev)) {
            niql__log(
                NIQL_LOG_WARN,
                "niql_remote: %s \"%.80s\" names no RDMA device on this host: ignored, as no list "
                "(NCCL would stay on sockets with it)",
                job_devices ? "the job's list" : "NCCL_IB_HCA",
                list);
            memset(job, 0, sizeof *job);
        }
    }
    static const char *const ucx[2] = {"UCX_NET_DEVICES", "NIXL_UCX_NET_DEVICES"};
    for (int k = 0; k < 2 && !job_devices && !job->set; ++k) {
        const char *u = getenv(ucx[k]);
        job_parse(u, 1, job);
        if (job->set && !job_names_here(u, 1, names, ndev)) {
            memset(job, 0, sizeof *job);
        }
    }
    if (job->exclude && job->cut) { /* rc8.34.4 (CodeRabbit on #21362, F2) */
        niql__log(NIQL_LOG_WARN,
                  "niql_remote: the job's exclusion list names more than %d devices, or one of %zu "
                  "bytes or more: it cannot be held whole, so no card is taken as not excluded",
                  TOPO_JOB,
                  sizeof job->name[0]);
    }
    free(names);
    /* Pairing: each GPU's nearest usable card or cards, if they share a switch with it. */
    for (int g = 0; g < t->ngpus; ++g) {
        niql_remote_gpu *G = &t->gpus[g];
        int best = 0;
        for (int c = 0; c < t->ncards; ++c) {
            if (!t->cards[c].active || t->cards[c].gid_index < 0) {
                continue;
            }
            int d = topo_dist(&gpci[g], G->numa, &cpci[c], t->cards[c].numa);
            if (d && (!best || d < best)) {
                best = d;
            }
        }
        G->dist = best;
        if (best != NIQL_REMOTE_DIST_PIX && best != NIQL_REMOTE_DIST_PXB) {
            continue;
        }
        for (int c = 0; c < t->ncards; ++c) {
            niql_remote_card *C = &t->cards[c];
            if (C->active && C->gid_index >= 0 &&
                topo_dist(&gpci[g], G->numa, &cpci[c], C->numa) == best) {
                C->flags |= NIQL_REMOTE_CF_PAIRED;
                if (C->gpu < 0) {
                    C->gpu = g;
                }
                if (G->card < 0) {
                    G->card = c;
                }
            }
        }
    }
    /* The host's signals for the never rules. */
    topo_route *routes = NULL;
    topo_nds *defaults = calloc(1, sizeof *defaults), *storage = calloc(1, sizeof *storage),
             *lnet = calloc(1, sizeof *lnet);
    const char *rwhy = NULL;
    scan_why rw = {0}, w6w = {0}, sw = {0}, lw = {0}, all = {0}; /* rc8.34's re-review (91) */
    const int nroutes =
        defaults && storage && lnet ? topo_routes(root, &routes, defaults, &rwhy, &rw) : -ENOMEM;
    if (nroutes < 0) {
        free(routes), free(defaults), free(storage), free(lnet), free(job), free(gpci), free(cpci);
        free(cnds);
        return -ENOMEM;
    }
    const char *w6 = topo_defaults6(root, defaults, &w6w);
    const char *swhy = topo_storage(root, routes, nroutes, rwhy, &rw, storage, &sw);
    const char *lwhy = topo_lnet(root, lnet, &lw);
    const topo_whys lists = topo_lists(swhy, rwhy, w6, defaults, lwhy, lnet);
    /* The host's reason: the first list that is not whole (the storage scan, the default routes,
     * LNet), with every list's causes (rc8.34's re-review, entry 91: a definite cause's reason in
     * place of an out of memory's) */
    why_join(&all, &sw);
    if (defaults->full) {
        why_add(&all, TOPO_DEFAULTS_FULL, 0);
    }
    why_join(&all, &rw);
    why_join(&all, &w6w);
    if (lnet->full) {
        why_add(&all, TOPO_LNET_FULL, 0);
    }
    why_join(&all, &lw);
    const char *sfull = all.text;
    /* Each card's evidence and never signals (and under the storage rule, its storage use), then
     * the caller's tier or reason. */
    const niql_remote_gpu *mine = t->gpu >= 0 ? &t->gpus[t->gpu] : NULL;
    const uint32_t never =
        NIQL_REMOTE_CF_DEFAULT_ROUTE | NIQL_REMOTE_CF_STORAGE | NIQL_REMOTE_CF_LNET;
    const uint32_t evidence = NIQL_REMOTE_CF_IB | NIQL_REMOTE_CF_L3MASTER |
        NIQL_REMOTE_CF_JOB_LISTED | NIQL_REMOTE_CF_PAIRED;
    const int srule = rule == NIQL_REMOTE_RULE_STORAGE;
    /* An incomplete storage scan: each card it didn't mark is unchecked, under either rule */
    const uint32_t sstored = NIQL_REMOTE_CF_STORAGE_USE | NIQL_REMOTE_CF_STORAGE_NET |
        NIQL_REMOTE_CF_UNCHECKED | NIQL_REMOTE_CF_NOT_RULED_OUT;
    uint32_t stored = srule ? sstored : sfull ? NIQL_REMOTE_CF_UNCHECKED : 0;
    for (int c = 0; c < t->ncards; ++c) {
        niql_remote_card *C = &t->cards[c];
        C->dist = mine ? topo_dist(&gpci[t->gpu], mine->numa, &cpci[c], C->numa) : 0;
        C->flags |= C->link_layer == 1 ? NIQL_REMOTE_CF_IB : 0; /* L3MASTER: topo_gids */
        C->flags |= job->set && job_listed(job, C->device, C->port) ? NIQL_REMOTE_CF_JOB_LISTED : 0;
        C->flags |=
            devices && list_pos(devices, C->device, C->port) >= 0 ? NIQL_REMOTE_CF_LISTED : 0;
        C->flags |= card_never(&cnds[c], defaults, storage, lnet);
        if (lists_unchecked(C->flags, &lists)) { /* rc8.32 (#21362 O5): each list by its own mark */
            C->flags |= NIQL_REMOTE_CF_UNCHECKED;
        }
    }
    if (sfull && !srule) {
        stor_cpy(t->inconclusive, sizeof t->inconclusive, sfull, strlen(sfull));
    }
    /* rc8.34.5 (fabric ports, piece 3): tier 3, by elimination. Under the evidence rule, a host
     * with no list (no operator's, no job's: an ignored one is none), no fabric evidence on any
     * card (InfiniBand, a VRF, a pairing), and read whole (every list the rules read; every card,
     * its netdevs, GPU and PCI function; no card past the cut) takes its RoCE v2 ports by
     * elimination: the storage rule's scan on every card, with the never rules, then elim_pass's
     * guards. Each peer's route is the team's to prove (niql_team). A host with evidence or a list,
     * or not read whole, keeps rc8.34.4's answer. */
    int t3 = !srule && !devices && !job->set && !sfull && !t->truncated && !nunk;
    for (int g = 0; t3 && g < t->ngpus; ++g) {
        t3 = !gpci[g].oom;
    }
    for (int c = 0; t3 && c < t->ncards; ++c) {
        t3 = !cnds[c].scan && !cnds[c].full &&
            !(t->cards[c].flags & (evidence | NIQL_REMOTE_CF_UNCHECKED));
    }
    stored = t3 ? sstored : stored;
    stor_host *h = NULL;
    stor_text *tx = NULL;
    int *elim = NULL;
    char(*note)[96] = NULL;
    if (srule || t3) {
        h = stor_read(root, routes, nroutes);
        /* rc8.30: the guard's networks fail the scan like its other tables, never skip the guard */
        stor_net *nets = niql__calloc(STOR_NETS, sizeof *nets);
        tx = calloc((size_t)(t->ncards ? t->ncards : 1), sizeof *tx);
        if (!h || !nets || !tx) {
            free(h), free(nets), free(tx), free(routes), free(defaults), free(storage), free(lnet);
            free(job), free(gpci), free(cpci), free(cnds);
            return -ENOMEM;
        }
        stor_why_join(h, &all); /* every card unchecked, with the reason and its causes */
        /* rc8.34's re-review (entry 62): a card that could not be read whose netdevs are not all
         * known may hold a storage network the guard never sees. Entry 65: only where storage use
         * may be its, a storage mark on its device or on one of its known netdevs, or one on a
         * netdev no card lists (its unknown ones may hold it); then every card it didn't mark is
         * unchecked, as for an incomplete scan. Without such a mark it holds no storage network,
         * and the other cards keep their verdicts, as rc8.33 kept them. */
        for (int c = 0; c < t->ncards; ++c) { /* entry 91: every such card's cause, read or not */
            /* rc8.34.4 (CodeRabbit on #21362, F6): a readable card whose netdevs are not all known
             * (a listing that failed, or more than the list holds) hides a storage network as an
             * unread one does; rc8.34.3 passed over it, NAMES_FULL refusing only that card */
            const int unread = cnds[c].scan && cnds[c].scan_unread;
            if (!unread && !cnds[c].full) {
                continue;
            }
            const niql_remote_card *U = &t->cards[c];
            int hazard = 0;
            for (int k = 0; k < h->nmarks && !hazard; ++k) {
                const stor_mark *m = &h->marks[k];
                if (!(m->flag & CF_STORE)) {
                    continue;
                }
                if (!m->netdev[0]) {
                    /* rc8.34's re-review (entry 77): a card whose ports could not be listed (port
                     * 0) may be any port a mark names (GPFS verbsPorts, SRP) */
                    hazard = !strcmp(m->device, U->device) &&
                        (!m->port || !U->port || m->port == U->port);
                    continue;
                }
                const size_t ml = strlen(m->netdev);
                const int its = nds_has(&cnds[c], m->netdev, ml);
                int any = its;
                for (int q = 0; q < t->ncards && !any; ++q) {
                    any = nds_has(&cnds[q], m->netdev, ml);
                }
                hazard = its || !any;
            }
            if (hazard && unread) {
                stor_why(h, -cnds[c].scan, "%s", STORAGE_SCAN_CARD);
            } else if (hazard) {
                stor_why(h, cnds[c].full_err, "%s", STORAGE_SCAN_CARD_NDS);
            }
        }
        /* rc8.34.5 (CodeRabbit 6405530601 O4): past NIQL_REMOTE_TOPO_CARDS ports the cards are cut,
         * and a storage mark naming no port or netdev of a card kept (a GPFS verbsPorts entry on a
         * dropped device, say) may be a dropped card's: its networks never enter the guard, so a
         * kept card inside them would pass. Every card unchecked, as for a scan not read whole; a
         * mark on a kept card keeps its exact check. rc8.34.4 set only truncated, which the
         * description alone reads. */
        for (int k = 0; t->truncated && k < h->nmarks; ++k) {
            const stor_mark *m = &h->marks[k];
            int kept = !(m->flag & CF_STORE);
            for (int q = 0; q < t->ncards && !kept; ++q) {
                kept = m->netdev[0] ? nds_has(&cnds[q], m->netdev, strlen(m->netdev)) :
                                      !strcmp(m->device, t->cards[q].device) &&
                        (!m->port || m->port == t->cards[q].port);
            }
            if (!kept) {
                stor_why(h, 0, "%s", STORAGE_SCAN_CUT);
                break;
            }
        }
        stor_apply(h, t, cnds, tx, nets);
        free(nets);
    }
    if (t3) {
        elim = calloc((size_t)(t->ncards ? t->ncards : 1), sizeof *elim);
        note = calloc((size_t)(t->ncards ? t->ncards : 1), sizeof *note);
        if (!elim || !note) {
            free(elim), free(note), free(h), free(tx), free(routes), free(defaults), free(storage);
            free(lnet), free(job), free(gpci), free(cpci), free(cnds);
            return -ENOMEM;
        }
        elim_pass(root, t, h, never | stored, elim, note);
    }
    for (int c = 0; c < t->ncards; ++c) {
        if (cnds[c].scan) { /* rc8.34 (review entry 30): never chosen; what it would have been */
            scan_rank(t, c, cnds, gpci, cpci, never, stored, evidence, srule, devices, job);
        } else {
            card_rank(t,
                      &t->cards[c],
                      cnds[c].full,
                      never,
                      stored,
                      evidence,
                      srule,
                      elim ? elim[c] : 0,
                      devices,
                      job);
        }
    }
    /* A list's own cards give the reason when nothing it names survives: an operator's list, else
     * the job's. */
    const uint32_t named = devices ? NIQL_REMOTE_CF_LISTED :
        job->set                   ? NIQL_REMOTE_CF_JOB_LISTED :
                                     0;
    /* The choice: tier, then the operator's list position, then name and port (the cards' order).
     */
    for (int c = 0; c < t->ncards; ++c) {
        const niql_remote_card *C = &t->cards[c];
        if (!C->tier) {
            continue;
        }
        if (t->choice < 0) {
            t->choice = c;
            continue;
        }
        const niql_remote_card *B = &t->cards[t->choice];
        int kc = devices ? list_pos(devices, C->device, C->port) : 0,
            kb = devices ? list_pos(devices, B->device, B->port) : 0;
        if (C->tier < B->tier || (C->tier == B->tier && kc < kb)) {
            t->choice = c; /* ties keep the earlier card: name, then port order */
        }
    }
    /* rc8.34 (review entry 30): a card that could not be read fails the caller's choice, with
     * NIQL_REMOTE_X_SCAN, when it could have been that choice. rc8.34's re-review (entry 59): when
     * the choice above would have reached it first, as if it could be read: a better tier (its
     * GPU's card nearer than the GPU's nearest readable one among them), the same tier with an
     * earlier place in the cards' order, or with an operator's list, named before the choice. Else
     * it changes nothing (a later card of the same tier matters only to the pair's affinity
     * tie-break, which describe_card judges), and with no choice it gives its would-be reason to
     * the nearest miss. */
    int scan_win = -1;
    for (int c = 0; c < t->ncards && (scan_win < 0 || cnds[scan_win].scan == -ENOMEM); ++c) {
        /* rc8.34's re-review (entry 91): the first such card whose read did not fail for want of
         * memory, else the first that did, so that scan_err is ENOMEM ("resources") only when
         * every card that could have been the choice failed so */
        if (!cnds[c].scan || cnds[c].scan_why != NIQL_REMOTE_X_OK ||
            (scan_win >= 0 && cnds[c].scan == -ENOMEM)) {
            continue;
        }
        const niql_remote_card *B = t->choice >= 0 ? &t->cards[t->choice] : NULL;
        int win = !B;
        if (B && devices) {
            const niql_remote_card *C = &t->cards[c];
            int kc = C->port ? list_pos(devices, C->device, C->port) :
                               list_pos_any(devices, C->device),
                kb = list_pos(devices, B->device, B->port);
            win = kc < kb || (kc == kb && c < t->choice);
        } else if (B) {
            win = cnds[c].scan_nearer || cnds[c].scan_tier < B->tier ||
                (cnds[c].scan_tier == B->tier && c < t->choice);
        }
        if (win) {
            scan_win = c;
        }
    }
    /* rc8.34's re-review (entry 68): a choice whose only fabric evidence is a pairing that a card
     * that could not be read would take (pairing_taken): the choice would be no fabric card, and
     * the caller's choice another. Scan, so the caller never takes it unsaid. */
    if (scan_win < 0 && t->choice >= 0 && !devices) {
        const int by = pairing_taken(t, t->choice, gpci, cpci, cnds, srule);
        if (by >= 0) {
            scan_win = by;
        }
    }
    /* rc8.34's re-review (entry 102): another GPU whose PCI path could not be read for want of
     * memory pairs no card. Where that pairing would have made a readable card lacking evidence of
     * its own (no list) the choice, ahead of it as for a card that could not be read, the answer
     * is scan (ENOMEM), naming that card and the GPU, never another card unsaid. Its NUMA node
     * alone never decides a pairing, so one that could not be read is only unknown. */
    int gwin = -1, gby = -1;
    /* entries 106 and 110: a function whose kind could not be read may be a GPU (g >= ngpus): it
     * pairs, as one would, the usable cards nearest its PCI path behind a shared switch (the
     * pairing rule), and any card only where its path could not be read either; an RDMA card's own
     * function is no GPU (entry 112: known by its device link where its PCI path could not be
     * read). 8521e535 had it pair every card. */
    for (int g = 0; !devices && gwin < 0 && g < t->ngpus + nunk; ++g) {
        const topo_pci *gp = NULL; /* the pairer's path; NULL: unknown, so any card */
        if (g < t->ngpus) {
            if (!(gpci[g].oom & TOPO_OOM_PATH) || g == t->gpu) {
                continue;
            }
        } else {
            const topo_unk *u = &unk[g - t->ngpus];
            int card = 0;
            for (int c = 0; c < t->ncards && !card; ++c) {
                card = t->cards[c].pci[0] ? !strcmp(t->cards[c].pci, u->bdf) :
                                            card_fn_may_be(root, t->cards[c].device, u->bdf);
            }
            if (card) {
                continue;
            }
            gp = u->path_oom ? NULL : &u->pci;
        }
        int best = 0;
        for (int c = 0; gp && c < t->ncards; ++c) {
            if (t->cards[c].active && t->cards[c].gid_index >= 0) {
                const int d = topo_dist(gp, -1, &cpci[c], t->cards[c].numa);
                if (d && (!best || d < best)) {
                    best = d;
                }
            }
        }
        if (gp && best != NIQL_REMOTE_DIST_PIX && best != NIQL_REMOTE_DIST_PXB) {
            continue; /* it would pair no card */
        }
        for (int c = 0; c < t->ncards && gwin < 0; ++c) {
            const niql_remote_card *C = &t->cards[c];
            if (cnds[c].scan || C->why == NIQL_REMOTE_X_OK ||
                (gp &&
                 (!C->active || C->gid_index < 0 ||
                  topo_dist(gp, -1, &cpci[c], C->numa) != best))) {
                continue;
            }
            niql_remote_card w = *C;
            w.flags |= NIQL_REMOTE_CF_PAIRED;
            if (w.gpu < 0 && g < t->ngpus) {
                w.gpu = g;
            }
            w.why = NIQL_REMOTE_X_OK;
            w.tier = 0;
            card_rank(t, &w, cnds[c].full, never, stored, evidence, srule, 0, devices, job);
            const niql_remote_card *B = t->choice >= 0 ? &t->cards[t->choice] : NULL;
            if (w.why == NIQL_REMOTE_X_OK && w.tier &&
                (!B || w.tier < B->tier || (w.tier == B->tier && c < t->choice))) {
                gwin = c;
                gby = g;
            }
        }
    }
    for (int c = 0; scan_tier && c < t->ncards; ++c) {
        if (cnds[c].scan && cnds[c].scan_why == NIQL_REMOTE_X_OK) {
            scan_tier[c] = (int8_t)cnds[c].scan_tier;
        } else if (!cnds[c].scan && !devices && c != t->choice && t->cards[c].tier &&
                   pairing_taken(t, c, gpci, cpci, cnds, srule) >= 0) {
            /* rc8.34's re-review (entry 71): a readable card describe's tie-break could take, whose
             * only evidence is a pairing such a card would take: its tier, refused there */
            scan_tier[c] = (int8_t)t->cards[c].tier;
        }
    }
    int miss = -1; /* the nearest miss's card */
    if (t->choice < 0) {
        static const int order[] = {NIQL_REMOTE_X_OTHER_SOCKET,
                                    NIQL_REMOTE_X_NOT_FABRIC,
                                    NIQL_REMOTE_X_NOT_JOB_LISTED,
                                    NIQL_REMOTE_X_NOT_LISTED,
                                    NIQL_REMOTE_X_NOT_RULED_OUT,
                                    NIQL_REMOTE_X_STORAGE_UNCHECKED,
                                    NIQL_REMOTE_X_STORAGE_NETWORK,
                                    NIQL_REMOTE_X_STORAGE_USE,
                                    NIQL_REMOTE_X_DEFAULT_ROUTE,
                                    NIQL_REMOTE_X_STORAGE,
                                    NIQL_REMOTE_X_LNET,
                                    NIQL_REMOTE_X_NAMES_FULL,
                                    NIQL_REMOTE_X_NO_ADDRESS,
                                    NIQL_REMOTE_X_DOWN};
        /* The nearest miss: among the cards a list names when it names any (so a list naming only
         * the front end gives "default-route"), else among all cards ("not-listed" when it names
         * none). */
        t->why = NIQL_REMOTE_X_NO_CARD;
        for (int pass = named ? 0 : 1; pass < 2 && t->why == NIQL_REMOTE_X_NO_CARD; ++pass) {
            for (int k = 0;
                 k < (int)(sizeof order / sizeof order[0]) && t->why == NIQL_REMOTE_X_NO_CARD;
                 ++k) {
                for (int c = 0; c < t->ncards; ++c) {
                    const int why = cnds[c].scan ? cnds[c].scan_why : t->cards[c].why;
                    if (why == order[k] && (pass || (t->cards[c].flags & named))) {
                        t->why = order[k];
                        miss = c;
                        break;
                    }
                }
            }
        }
    }
    if (scan_win >= 0) {
        const niql_remote_card *S = &t->cards[scan_win];
        t->choice = -1;
        t->why = NIQL_REMOTE_X_SCAN;
        if (S->port) {
            char what[64] = "state", more[96] = "";
            const int own = cnds[scan_win].scan_own, err = cnds[scan_win].scan,
                      def = cnds[scan_win].scan_def, oomb = cnds[scan_win].scan_oom & ~def;
            if (def) { /* rc8.34.2: its GIDs' cause (scan_keep); rc8.34.8: or its VRF's */
                own_text(def, what, sizeof what);
                if (oomb) {
                    char oom[64];
                    own_text(oomb, oom, sizeof oom);
                    snprintf(more, sizeof more, ", nor its %s (ENOMEM)", oom);
                }
            } else if (own) { /* rc8.34's re-review (entry 98): which own facts */
                own_text(own, what, sizeof what);
            } else if (err == -ENOMEM) { /* entry 100 */
                snprintf(what, sizeof what, "state or link layer");
            }
            stor_fmt(
                t->why_text,
                sizeof t->why_text,
                "scan: %s port %d could have been the choice, but its %s could not be read (%s)%s",
                S->device,
                S->port,
                what,
                niqlr_errno_name(err),
                more);
        } else {
            stor_fmt(t->why_text,
                     sizeof t->why_text,
                     "scan: %s could have been the choice, but its ports could not be listed (%s)",
                     S->device,
                     niqlr_errno_name(cnds[scan_win].scan));
        }
        if (scan_err) {
            *scan_err = cnds[scan_win].scan;
        }
    } else if (gwin >= 0) { /* rc8.34's re-review (entry 102) */
        const niql_remote_card *S = &t->cards[gwin];
        t->choice = -1;
        t->why = NIQL_REMOTE_X_SCAN;
        stor_fmt(t->why_text,
                 sizeof t->why_text,
                 gby < t->ngpus ?
                     "scan: %s port %d could have been the choice, paired with GPU %s, "
                     "whose PCI path could not be read (ENOMEM)" :
                     "scan: %s port %d could have been the choice, paired with %s, a "
                     "PCI function whose kind could not be read (ENOMEM)",
                 S->device,
                 S->port,
                 gby < t->ngpus ? t->gpus[gby].pci : unk[gby - t->ngpus].bdf);
        if (scan_err) {
            *scan_err = -ENOMEM;
        }
    }
    if (srule && t->choice < 0 && t->why != NIQL_REMOTE_X_SCAN) {
        /* Every card on the caller's node that would qualify but for its storage use carries
         * storage: say so, and which. */
        int cands = 0, all = 1;
        char list[160] = "";
        for (int c = 0; c < t->ncards; ++c) {
            const niql_remote_card *C = &t->cards[c];
            int socket = C->numa >= 0 ? C->numa : C->gpu >= 0 ? t->gpus[C->gpu].numa : -1;
            int would = C->active && C->gid_index >= 0 &&
                (C->link_layer == 1 || gid_v4(C) || (C->flags & evidence)) &&
                !(C->flags & NIQL_REMOTE_CF_DEFAULT_ROUTE) && (t->numa < 0 || socket == t->numa) &&
                (!devices || (C->flags & NIQL_REMOTE_CF_LISTED)) &&
                (!job->set || (C->flags & NIQL_REMOTE_CF_JOB_LISTED));
            if (!would) {
                continue;
            }
            cands++;
            if (C->why == NIQL_REMOTE_X_STORAGE || C->why == NIQL_REMOTE_X_LNET ||
                C->why == NIQL_REMOTE_X_STORAGE_USE || C->why == NIQL_REMOTE_X_STORAGE_NETWORK) {
                const char *what = C->flags & NIQL_REMOTE_CF_STORAGE_NET && !(C->flags & CF_STORE) ?
                    "storage-network" :
                    tx[c].found;
                char item[96];
                stor_fmt(item, sizeof item, "%s %.*s", C->device, (int)strcspn(what, " ,"), what);
                det_add(list, sizeof list, item);
            } else {
                all = 0;
            }
        }
        if (cands && all) {
            t->why = NIQL_REMOTE_X_ALL_STORAGE;
            stor_fmt(t->why_text,
                     sizeof t->why_text,
                     "every fabric card on node %d carries storage: %s",
                     t->numa,
                     list);
        }
    }
    for (int c = 0; srule && c < t->ncards; ++c) {
        stor_reason(&t->cards[c], &tx[c], "fabric");
    }
    for (int c = 0; !srule && c < t->ncards; ++c) {
        if (t3) { /* rc8.34.5: what elimination found */
            elim_reason(&t->cards[c], &tx[c], elim[c], note[c], never);
        }
        plain_reason(&t->cards[c], &cnds[c], storage);
    }
    /* rc8.34's re-review (entries 84 and 91): no choice for a storage check the scan could not
     * finish, out of memory its only cause: the nearest miss's own reason's under the storage rule
     * (the host's, else its own), the lists' under the evidence rule */
    if (nomem && t->choice < 0 && t->why == NIQL_REMOTE_X_STORAGE_UNCHECKED) {
        *nomem = srule || t3 ? miss >= 0 && tx[miss].unchecked_oom : all.oom && !all.other;
    }
    free(routes), free(defaults), free(storage), free(lnet), free(job);
    free(tx), free(elim), free(note);
    if (keep) {
        *keep = h;
    } else {
        free(h);
    }
    if (keep_nds) {
        *keep_nds = cnds;
    } else {
        free(cnds);
    }
    free(gpci);
    free(cpci);
    return 0;
}

int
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
                   int *nomem) {
    return topo_run(root,
                    numa,
                    gpu_pci,
                    local_ip,
                    devices,
                    job_devices,
                    rule,
                    t,
                    NULL,
                    NULL,
                    scan_err,
                    scan_tier,
                    nomem);
}

/* ---------------------------------------------- the never rules of one IPv4 path */
/* The IPv4 addresses this host's interfaces hold (network order), each with its netdev's name
 * (ifa_netdev: a labelled address, "eth0:1", is eth0's), to fn, every one: getifaddrs; with a
 * sys_root (tests: a fake tree) the file <root>/niql-ifaddrs instead when it exists, one
 * "name a.b.c.d[/len]" per line. 0, or -errno from getifaddrs. rc8.34's re-review (entry 39):
 * rc8.34 kept the label as the name, so the path screen judged "eth0:1", a name no route or list
 * holds, where the bind, gate d and the storage rule judge eth0. Entry 56: it kept the first 256 in
 * a list and judged from them unsaid, so on a host with more an address past them took its route's
 * netdev, and a netdev holding only such addresses was none; the path screen keeps no list now. */
static int
ifaddrs4_each(const char *root, void (*fn)(void *arg, const char *name, uint32_t addr), void *arg) {
    char *text = root && *root ? read_all(root, "/niql-ifaddrs", 65536) : NULL;
    char name[32];
    if (text) {
        char *save = NULL;
        for (char *line = strtok_r(text, "\n", &save); line; line = strtok_r(NULL, "\n", &save)) {
            char n[64], a[64];
            struct in_addr in;
            if (sscanf(line, "%63s %63s", n, a) != 2) {
                continue;
            }
            a[strcspn(a, "/")] = 0; /* The "a.b.c.d/len" form: the address */
            if (strlen(n) < sizeof name && inet_pton(AF_INET, a, &in) == 1) {
                ifa_netdev(name, sizeof name, n);
                fn(arg, name, in.s_addr);
            }
        }
        free(text);
        return 0;
    }
    struct ifaddrs *all;
    if (getifaddrs(&all) < 0) {
        return -errno;
    }
    for (struct ifaddrs *i = all; i; i = i->ifa_next) {
        if (!i->ifa_addr || i->ifa_addr->sa_family != AF_INET || !i->ifa_name ||
            strnlen(i->ifa_name, sizeof name) == sizeof name) {
            continue;
        }
        ifa_netdev(name, sizeof name, i->ifa_name);
        fn(arg, name, ((const struct sockaddr_in *)(const void *)i->ifa_addr)->sin_addr.s_addr);
    }
    freeifaddrs(all);
    return 0;
}

/* ifaddrs4_each's walks for the path screen: the holder of ip, the first by name ("" none), and
 * (rc8.34.5) whether another netdev holds it too (more); and whether netdev name holds an address.
 */
typedef struct path_holder {
    uint32_t ip;
    char dev[32];
    int more;
} path_holder;

static void
path_holder_fn(void *arg, const char *name, uint32_t addr) {
    path_holder *h = arg;
    if (addr != h->ip) {
        return;
    }
    h->more |= h->dev[0] && strcmp(name, h->dev);
    if (!h->dev[0] || strcmp(name, h->dev) < 0) {
        stor_cpy(h->dev, sizeof h->dev, name, strlen(name));
    }
}

/* rc8.34.5 (the path screen in two VRFs, Dec 18): whether IPv4 address
 * ip's holders span two VRFs, which leaves unsaid which holder's path a socket of that address
 * takes (O6's bind refuses the same address, -ENOTUNIQ). "" when they do not; else why, into buf:
 * two VRFs read (holder_vrf), or a VRF read beside a holder whose VRF could not be (it may be a
 * second one), or holders that could not be listed whole while one is in a VRF. A holder in no VRF
 * beside one in a VRF is not two VRFs: the main table has the address, as rc8.34's documented
 * plain bind keeps it. For an address with two holders or more (path_holder's more). */
static void
path_vrfs(const char *root, uint32_t ip, char *buf, size_t cap) {
    char names[64][IFNAMSIZ], v0[IFNAMSIZ] = "";
    uint8_t a[16] = {0};
    memcpy(a, &ip, 4);
    int cut = 0, first = -1, unknown = -1, uerr = 0;
    buf[0] = 0;
    const int n = addr_holders(root, 4, a, names, 64, &cut);
    if (n < 0) {
        stor_fmt(buf, cap, "its address's holders could not be listed (%s)", niqlr_errno_name(n));
        return;
    }
    for (int k = 0; k < n; ++k) {
        char vrf[IFNAMSIZ];
        const int r = holder_vrf(root, names[k], vrf, sizeof vrf);
        if (r < 0 && unknown < 0) {
            unknown = k, uerr = r;
        } else if (r > 0 && first < 0) {
            first = k;
            memcpy(v0, vrf, sizeof v0); /* holder_vrf's cap is IFNAMSIZ, as v0's */
        } else if (r > 0 && strcmp(v0, vrf)) {
            stor_fmt(buf,
                     cap,
                     "its address is held in two VRFs: %s by %s, %s by %s",
                     v0,
                     names[first],
                     vrf,
                     names[k]);
            return;
        }
    }
    if (first >= 0 && unknown >= 0) {
        stor_fmt(buf,
                 cap,
                 "its address is held in VRF %s by %s, and by %s, whose VRF could not be read (%s)",
                 v0,
                 names[first],
                 names[unknown],
                 niqlr_errno_name(uerr));
    } else if (first >= 0 && cut) {
        stor_fmt(buf,
                 cap,
                 "its address is held in VRF %s by %s, and by more netdevs than NIQL lists (64)",
                 v0,
                 names[first]);
    }
}

typedef struct path_named {
    const char *name;
    int have;
} path_named;

static void
path_named_fn(void *arg, const char *name, uint32_t addr) {
    path_named *h = arg;
    (void)addr;
    h->have |= !strcmp(name, h->name);
}

/* rc8.34.8 (#21362 CodeRabbit 6426481599 N1): the host's facts one path check judges each holder
 * by, read once for the check (niqlr_sys_path_check, niqlr_sys_netdev_check): the main table
 * (routes, rwhy), the default routes (defaults, w6), the netdevs that reach a mounted file system's
 * server (storage) and that LNet's networks name (lnet), with their lists' marks (lists); and
 * under the storage rule, the storage topology (scan_*), run at its first use (path_storage_scan).
 * rc8.34.7 read the mount table and LNet once per holder judged, and under the storage rule ran
 * the topology once per holder too. Each holder keeps its own verdict and reason. */
typedef struct path_facts {
    const char *root;
    const topo_route *routes;
    int nroutes;
    const char *rwhy, *w6;
    const topo_nds *defaults;
    topo_nds *storage, *lnet;
    topo_whys lists;
    int scanned, scan_r;
    niql_remote_topo *scan_t;
    stor_host *scan_h;
    topo_nds *scan_cnds;
} path_facts;

/* pf's facts for one check: 0, or -ENOMEM (pf then holds nothing to close). */
static int
path_facts_open(path_facts *pf,
                const char *root,
                const topo_route *routes,
                int nroutes,
                const char *rwhy,
                const char *w6,
                const topo_nds *defaults) {
    memset(pf, 0, sizeof *pf);
    pf->root = root;
    pf->routes = routes;
    pf->nroutes = nroutes;
    pf->rwhy = rwhy;
    pf->w6 = w6;
    pf->defaults = defaults;
    pf->storage = calloc(1, sizeof *pf->storage);
    pf->lnet = calloc(1, sizeof *pf->lnet);
    if (!pf->storage || !pf->lnet) {
        free(pf->storage);
        free(pf->lnet);
        pf->storage = pf->lnet = NULL;
        return -ENOMEM;
    }
    const char *swhy = topo_storage(root, routes, nroutes, rwhy, NULL, pf->storage, NULL);
    const char *lwhy = topo_lnet(root, pf->lnet, NULL);
    pf->lists = topo_lists(swhy, rwhy, w6, defaults, lwhy, pf->lnet);
    return 0;
}

static void
path_facts_close(path_facts *pf) {
    free(pf->storage);
    free(pf->lnet);
    free(pf->scan_t);
    free(pf->scan_h);
    free(pf->scan_cnds);
    memset(pf, 0, sizeof *pf);
}

/* The storage topology of pf's check, run at the first call: 0, or why it could not run (-errno).
 */
static int
path_storage_scan(path_facts *pf) {
    if (!pf->scanned) {
        pf->scanned = 1;
        pf->scan_r = -ENOMEM;
        pf->scan_t = niql__calloc(1, sizeof *pf->scan_t);
        if (pf->scan_t) {
            pf->scan_t->size = sizeof *pf->scan_t;
            pf->scan_r = topo_run(pf->root,
                                  -1,
                                  NULL,
                                  NULL,
                                  NULL,
                                  "",
                                  NIQL_REMOTE_RULE_STORAGE,
                                  pf->scan_t,
                                  &pf->scan_h,
                                  &pf->scan_cnds,
                                  NULL,
                                  NULL,
                                  NULL);
        }
        if (!pf->scan_r && (!pf->scan_h || !pf->scan_cnds)) {
            pf->scan_r = -ENOMEM;
        }
    }
    return pf->scan_r;
}

/* Under the storage rule: what the cards that list the path's netdev carry, the marks that name the
 * netdev itself, and the guard for its own addresses, from the check's storage topology
 * (path_storage_scan). why: the reason the caller left the path unchecked for (path_judge's), NULL
 * none. */
static void
path_storage(path_facts *pf, const char *dev, const char *why, niql_remote_path *out) {
    const int r = path_storage_scan(pf);
    if (r != 0) {
        /* The scan could not run: the path is unchecked (every caller treats it as unscreened),
         * never clean. */
        out->flags |= NIQL_REMOTE_CF_UNCHECKED;
        stor_fmt(out->reason,
                 sizeof out->reason,
                 "%sstorage-unchecked (the storage scan: %s)",
                 out->flags & NIQL_REMOTE_CF_DEFAULT_ROUTE ? "default-route; " : "",
                 niqlr_errno_name(r));
        return;
    }
    niql_remote_topo *t = pf->scan_t;
    stor_host *h = pf->scan_h;
    topo_nds *cnds = pf->scan_cnds;
    const uint32_t take = CF_STORE | NIQL_REMOTE_CF_STORAGE_NET | NIQL_REMOTE_CF_UNCHECKED |
        NIQL_REMOTE_CF_NOT_RULED_OUT | NIQL_REMOTE_CF_DEFAULT_ROUTE;
    const niql_remote_card *mine = NULL;
    int partial = 0; /* a card whose netdevs do not all fit: it may hold dev unseen */
    int unread = 0; /* rc8.34 (review entry 30): a card that could not be read, its netdevs too */
    int mine_full = 0; /* a card that lists dev and whose netdevs do not all fit */
    /* rc8.34's re-review (entry 56): the first card that lists dev and is unchecked itself (one
     * that could not be read, NIQL_REMOTE_X_SCAN), named with its reason. Where the first card that
     * lists dev is clean, the path takes that card's mark, and rc8.34 gave it no reason:
     * "storage-unchecked ()". */
    char unc[128] = "";
    for (int c = 0; c < t->ncards; ++c) {
        const niql_remote_card *C = &t->cards[c];
        partial |= cnds[c].full;
        unread |= cnds[c].scan_unread;
        if (!nds_has(&cnds[c], dev, strlen(dev))) {
            continue;
        }
        out->flags |= C->flags & take;
        mine_full |= cnds[c].full;
        if (!unc[0] && (C->flags & NIQL_REMOTE_CF_UNCHECKED)) {
            stor_fmt(unc, sizeof unc, "%.48s:%d: %s", C->device, C->port, C->reason);
        }
        if (!mine) {
            mine = C;
            stor_fmt(out->card, sizeof out->card, "%.48s:%d", C->device, C->port);
        }
    }
    if (!mine && (partial || unread)) {
        /* A card whose netdevs do not all fit, or (rc8.34 review entry 30) that could not be read,
         * may hold dev: unchecked, as when the scan fails. */
        out->flags |= NIQL_REMOTE_CF_UNCHECKED;
        stor_fmt(out->reason,
                 sizeof out->reason,
                 "%sstorage-unchecked (%s)",
                 out->flags & NIQL_REMOTE_CF_DEFAULT_ROUTE ? "default-route; " : "",
                 partial ? "a card's netdevs do not all fit" :
                           "a card that could not be read may hold it");
        return;
    }
    /* A check that could not run concerns every netdev, as it does every card: unchecked, never
     * clean, whether a card lists dev or not. rc8.34 (#23525 round 5's item 7): so does a card that
     * lists dev but whose netdevs do not all fit. The topology refuses it (NAMES_FULL) without
     * marking it unchecked, and the marks of the names it dropped (a route to a file server, an
     * NVMe-oF source address, a cufile.json address) never reach it: rc8.33 judged dev by that
     * card's marks alone, and the path came out clean. */
    if (h->inconclusive[0] || mine_full) {
        out->flags |= NIQL_REMOTE_CF_UNCHECKED;
    }
    char found[160] = "", net[96] = "";
    /* rc8.34's re-review (entry 64's reason): the marks the plain query gave first */
    for (int k = 0; k < 2 * h->nmarks; ++k) {
        const stor_mark *m = &h->marks[k % h->nmarks];
        if (mark_plain(m) == (k < h->nmarks) && !strcmp(m->netdev, dev)) {
            out->flags |= m->flag;
            det_add(found, sizeof found, m->detail);
        }
    }
    if (!(out->flags & (CF_STORE | NIQL_REMOTE_CF_STORAGE_NET))) {
        /* The guard: an address of the netdev on a storage card's IPv4 network. */
        for (int k = 0; k < h->nifa && !net[0]; ++k) {
            const stor_ifa *f = &h->ifa[k];
            if (!f->mask || strcmp(f->name, dev)) {
                continue;
            }
            for (int c = 0; c < t->ncards && !net[0]; ++c) {
                const niql_remote_card *S = &t->cards[c];
                if (!(S->flags & CF_STORE) || S == mine) {
                    continue;
                }
                for (int q = 0; q < h->nifa; ++q) {
                    const stor_ifa *g = &h->ifa[q];
                    /* Inside the storage network, by its mask, as the topology's guard. */
                    if (g->mask && (f->addr & g->mask) == (g->addr & g->mask) &&
                        nds_has(&cnds[c], g->name, strlen(g->name)) && strcmp(g->name, dev)) {
                        char text[24];
                        net_text(g->addr & g->mask, g->mask, text, sizeof text);
                        stor_fmt(net, sizeof net, "shares %s with %s", text, S->device);
                        out->flags |= NIQL_REMOTE_CF_STORAGE_NET;
                        break;
                    }
                }
            }
        }
    }
    const uint32_t excl = take & ~NIQL_REMOTE_CF_DEFAULT_ROUTE;
    if (mine && (mine->flags & excl)) {
        stor_cpy(out->reason, sizeof out->reason, mine->reason, strlen(mine->reason));
    } else {
        size_t n = 0;
        const char *sep = "";
/* rc8.34.4 (F5): never past the reason */
#define P(...) niqlr_appendf(out->reason, sizeof out->reason, &n, __VA_ARGS__)
        const char *uw = h->inconclusive[0] ? h->inconclusive :
            mine_full                       ? "its card's netdevs do not all fit" :
            unc[0]                          ? unc :
            why                             ? why :
                                              h->inconclusive;
        if (out->flags & NIQL_REMOTE_CF_DEFAULT_ROUTE) {
            P("default-route");
            sep = "; ";
        }
        if (found[0] && (out->flags & CF_STORE)) {
            /* rc8.34's re-review (entries 64's reason and 80): a noted item, first, kept whole, and
             * the clauses after it where the note still fits, its server text giving way first */
            const size_t tail = (net[0] ? strlen("; storage-network ()") + strlen(net) : 0) +
                (out->flags & NIQL_REMOTE_CF_UNCHECKED ?
                     strlen("; storage-unchecked ()") + strnlen(uw, 100) :
                     0);
            char f[sizeof found];
            const size_t room = found_room(
                found, sizeof out->reason, n + strlen(sep) + sizeof "storage ()" - 1, tail, 0);
            if (room) {
                found_fit(f, room, found);
            } else {
                stor_cpy(f, sizeof f, found, strlen(found));
            }
            P("%sstorage (%s)", sep, f);
            sep = "; ";
        }
        if (net[0]) {
            P("%sstorage-network (%s)", sep, net);
            sep = "; ";
        }
        if (out->flags & NIQL_REMOTE_CF_UNCHECKED) {
            P("%sstorage-unchecked (%.100s)", sep, uw);
        }
#undef P
    }
}

/* The evidence rule's path reason into r (cap bytes): the never rules that hold, in order:
 * "default-route, storage, lnet", the storage word followed by sw (rc8.34's re-review, entry 64's
 * reason), then an incomplete scan's "storage-unchecked (why)", uwhy (NULL none). */
static void
path_words(char *r, size_t cap, uint32_t flags, const char *sw, const char *uwhy) {
    static const struct {
        uint32_t flag;
        const char *word;
    } words[] = {{NIQL_REMOTE_CF_DEFAULT_ROUTE, "default-route"},
                 {NIQL_REMOTE_CF_STORAGE, "storage"},
                 {NIQL_REMOTE_CF_LNET, "lnet"}};

    r[0] = 0;
    for (size_t k = 0; k < sizeof words / sizeof words[0]; ++k) {
        const size_t l = strlen(r);
        if (flags & words[k].flag) {
            stor_fmt(r + l,
                     cap - l,
                     "%s%s%s",
                     l ? ", " : "",
                     words[k].word,
                     words[k].flag == NIQL_REMOTE_CF_STORAGE ? sw : "");
        }
    }
    if (uwhy) {
        const size_t l = strlen(r);
        stor_fmt(r + l, cap - l, "%sstorage-unchecked (%.100s)", l ? ", " : "", uwhy);
    }
}

/* The NIQL_REMOTE_X_* of the first rule flags meets, NIQL_REMOTE_X_OK none (path_judge's order). */
static int32_t
path_why(uint32_t f) {
    return f & NIQL_REMOTE_CF_DEFAULT_ROUTE ? NIQL_REMOTE_X_DEFAULT_ROUTE :
        f & NIQL_REMOTE_CF_STORAGE          ? NIQL_REMOTE_X_STORAGE :
        f & NIQL_REMOTE_CF_LNET             ? NIQL_REMOTE_X_LNET :
        f & NIQL_REMOTE_CF_STORAGE_USE      ? NIQL_REMOTE_X_STORAGE_USE :
        f & NIQL_REMOTE_CF_STORAGE_NET      ? NIQL_REMOTE_X_STORAGE_NETWORK :
        f & NIQL_REMOTE_CF_UNCHECKED        ? NIQL_REMOTE_X_STORAGE_UNCHECKED :
        f & NIQL_REMOTE_CF_NOT_RULED_OUT    ? NIQL_REMOTE_X_NOT_RULED_OUT :
                                              NIQL_REMOTE_X_OK;
}

/* The never rules netdev dev (len bytes, shorter than out->netdev) meets, read as
 * niql_remote_topology reads them for a card's netdevs, from the check's facts (pf): a default
 * route on it (defaults), the main table (routes) reaching a mounted file system's server through
 * it, LNet's networks naming it, and unchecked when the storage scan did not run whole and did not
 * mark it (topo_storage's reasons: more servers than it holds, a mount table past
 * STORAGE_MOUNTINFO_MAX or unreadable, the servers reached through more netdevs than its list
 * holds, or a main table not read whole, rwhy), or when the default routes' or LNet's list dropped
 * a name (lists_unchecked: each list judged by its own mark); under the storage rule its storage
 * checks too (path_storage). Into out: netdev, flags, why and reason. niqlr_sys_path_check judges
 * the device it finds for an address with it, and niqlr_sys_netdev_check a device by name, so the
 * two agree. vwhy (rc8.34.5; NULL or "" none): the address's holders span two VRFs (path_vrfs), so
 * the path is unchecked for that, first. */
static void
path_judge(path_facts *pf,
           const char *dev,
           size_t len,
           uint32_t rule,
           const char *vwhy,
           niql_remote_path *out) {
    const topo_nds *storage = pf->storage;
    out->flags = (nds_has(pf->defaults, dev, len) ? NIQL_REMOTE_CF_DEFAULT_ROUTE : 0) |
        (nds_has(storage, dev, len) ? NIQL_REMOTE_CF_STORAGE : 0) |
        (nds_has(pf->lnet, dev, len) ? NIQL_REMOTE_CF_LNET : 0);
    /* An incomplete storage scan, or a never rule's list that is not whole: a path that list didn't
     * mark may reach a server, or leave by a netdev, it dropped (rc8.32: each list by its own mark)
     */
    const char *uwhy = lists_unchecked(out->flags, &pf->lists);
    uwhy = vwhy && vwhy[0] ? vwhy : uwhy; /* rc8.34.5: two VRFs first, the screen's own doubt */
    if (uwhy) {
        out->flags |= NIQL_REMOTE_CF_UNCHECKED;
    }
    memcpy(out->netdev, dev, len);
    out->netdev[len] = 0;
    if (rule == NIQL_REMOTE_RULE_STORAGE) {
        path_storage(pf, out->netdev, uwhy, out);
    } else {
        /* rc8.34's re-review (entries 64's reason and 76): a storage mark from the plain route
         * query, which stood in for a nexthop object that could not be read, names the object and
         * why; where that would cut the unchecked clause after it (LNet's longest reason), the
         * short form, the card's reason keeping the object */
        const int six = nds_find(storage, dev, len);
        char sw[80] = "", whole[512];
        if (six >= 0 && storage->plain_err[six]) {
            stor_fmt(sw,
                     sizeof sw,
                     " (by the plain query: nexthop %u: %s)",
                     (unsigned)storage->plain_id[six],
                     niqlr_errno_name(storage->plain_err[six]));
            path_words(whole, sizeof whole, out->flags, sw, uwhy);
            if (strlen(whole) >= sizeof out->reason) {
                stor_cpy(sw, sizeof sw, " (by the plain query)", strlen(" (by the plain query)"));
            }
        }
        path_words(out->reason, sizeof out->reason, out->flags, sw, uwhy);
    }
    out->why = path_why(out->flags);
}

/* rc8.34.7 (#21362 CodeRabbit 6422212074): the path of an address with more than one holder. out
 * holds the first holder by name's (path_judge); every other holder of ip (addr_holders, in name
 * order) is judged as it is, since a plain bind takes the main table's holder and a bind inside a
 * VRF the VRF's, and the screen is told neither. The path meets each rule any holder meets
 * (flags, why), and netdev names the first holder by name that meets a never rule (PATH_NEVER),
 * else the first by name, as before; a holder that adds a rule or a doubt adds its own clause to
 * reason ("eth2: default-route"). Clean holders stay clean. Holders that could not be listed
 * whole (an error, or more than 64) leave the path unchecked. 0 or -ENOMEM. rc8.34.5 and rc8.34.6
 * judged the first holder by name alone, so a never rule on another holder went unseen. */
#define PATH_NEVER                                                                 \
    (NIQL_REMOTE_CF_DEFAULT_ROUTE | NIQL_REMOTE_CF_STORAGE | NIQL_REMOTE_CF_LNET | \
     NIQL_REMOTE_CF_STORAGE_USE | NIQL_REMOTE_CF_STORAGE_NET)

static void
path_clause(niql_remote_path *out, const char *dev, const char *reason) {
    const size_t l = strlen(out->reason);
    stor_fmt(out->reason + l, sizeof out->reason - l, "%s%s: %s", l ? "; " : "", dev, reason);
}

static int
path_every(path_facts *pf, uint32_t ip, uint32_t rule, const char *vwhy, niql_remote_path *out) {
    char names[64][IFNAMSIZ], first[sizeof out->netdev];
    uint8_t a[16] = {0};
    memcpy(a, &ip, 4);
    memcpy(first, out->netdev, sizeof first);
    int cut = 0;
    const int n = addr_holders(pf->root, 4, a, names, 64, &cut);
    if (n < 0 || cut) {
        out->flags |= NIQL_REMOTE_CF_UNCHECKED;
        const size_t l = strlen(out->reason);
        stor_fmt(out->reason + l,
                 sizeof out->reason - l,
                 "%sstorage-unchecked (its address's other holders could not all be read: %s)",
                 l ? ", " : "",
                 n < 0 ? niqlr_errno_name(n) : "more than 64");
    }
    niql_remote_path *t = calloc(1, sizeof *t);
    if (!t) {
        return -ENOMEM;
    }
    for (int k = 0; k < n; ++k) {
        if (!strcmp(names[k], first)) {
            continue;
        }
        memset(t, 0, sizeof *t);
        t->size = out->size;
        t->rule = out->rule;
        path_judge(pf, names[k], strlen(names[k]), rule, vwhy, t);
        if ((t->flags & PATH_NEVER) && !(out->flags & PATH_NEVER)) {
            /* the first holder by name to meet a never rule names the path */
            const uint32_t was = out->flags;
            char wdev[sizeof out->netdev], wreason[sizeof out->reason];
            memcpy(wdev, out->netdev, sizeof wdev);
            memcpy(wreason, out->reason, sizeof wreason);
            *out = *t;
            if (was & ~t->flags) {
                out->flags |= was;
                path_clause(out, wdev, wreason);
            }
        } else if (t->flags & ~out->flags) {
            out->flags |= t->flags;
            path_clause(out, names[k], t->reason);
        }
    }
    free(t);
    out->why = path_why(out->flags);
    return 0;
}

int
niqlr_sys_path_check(const char *root, uint32_t ip, uint32_t rule, niql_remote_path *out) {
    topo_route *routes = NULL;
    topo_nds *defaults = calloc(1, sizeof *defaults);
    const char *rwhy = NULL;
    int r = 0;
    if (!defaults) {
        r = -ENOMEM;
        goto out;
    }
    /* The holder, the first by name, of every address the host holds; else the main table's
     * longest matching route. rc8.34.5: an address held in two VRFs is unchecked (path_vrfs).
     * rc8.34.7: with more than one holder, every holder is judged (path_every). */
    path_holder ph = {.ip = ip};
    r = ifaddrs4_each(root, path_holder_fn, &ph);
    if (r < 0) {
        goto out;
    }
    const char *dev = ph.dev[0] ? ph.dev : NULL;
    char vwhy[160] = "";
    if (ph.more) {
        path_vrfs(root, ip, vwhy, sizeof vwhy);
    }
    int nroutes = topo_routes(root, &routes, defaults, &rwhy, NULL);
    if (nroutes < 0) {
        r = nroutes;
        goto out;
    }
    const char *w6 = topo_defaults6(root, defaults, NULL);
    if (!dev) {
        dev = route_of(routes, nroutes, ip);
    }
    if (!dev) {
        r = -ENODEV;
        goto out;
    }
    size_t len = strlen(dev);
    if (len >= sizeof out->netdev) {
        r = -ENOSPC;
        goto out;
    }
    path_facts pf;
    r = path_facts_open(&pf, root, routes, nroutes, rwhy, w6, defaults);
    if (r < 0) {
        goto out;
    }
    path_judge(&pf, dev, len, rule, vwhy, out);
    if (ph.more) {
        r = path_every(&pf, ip, rule, vwhy, out);
    }
    path_facts_close(&pf);
out:
    free(routes);
    free(defaults);
    return r;
}

int
niqlr_sys_netdev_check(const char *root, const char *name, uint32_t rule, niql_remote_path *out) {
    const size_t len = strlen(name);
    /* No netdev has such a name, so none is looked up by it (a path out of sysfs among them). */
    if (len >= sizeof out->netdev || strchr(name, '/') || !strcmp(name, ".") ||
        !strcmp(name, "..")) {
        return -ENODEV;
    }
    topo_route *routes = NULL;
    topo_nds *defaults = calloc(1, sizeof *defaults);
    const char *rwhy = NULL;
    int r = -ENODEV;
    if (!defaults) {
        r = -ENOMEM;
        goto out;
    }
    path_named pn = {.name = name};
    const int ra = ifaddrs4_each(root, path_named_fn, &pn);
    if (ra < 0) {
        r = ra;
        goto out;
    }
    int nroutes = topo_routes(root, &routes, defaults, &rwhy, NULL);
    if (nroutes < 0) {
        r = nroutes;
        goto out;
    }
    const char *w6 = topo_defaults6(root, defaults, NULL);
    /* A netdev the host has, as niqlr_sys_path_check can reach one: it holds an address, or a route
     * leaves through it; or sysfs names it (an output device with neither). */
    int have = pn.have;
    for (int k = 0; k < nroutes && !have; ++k) {
        have = !strcmp(routes[k].ifname, name);
    }
    if (!have) { /* sysfs's netdevs are directories; a file beside them (bonding_masters) is none */
        char path[PATH_MAX];
        struct stat st;
        have = snprintf(path, sizeof path, "%s/sys/class/net/%s", root ? root : "", name) <
                (int)sizeof path &&
            stat(path, &st) == 0 && S_ISDIR(st.st_mode);
    }
    if (have) {
        path_facts pf;
        r = path_facts_open(&pf, root, routes, nroutes, rwhy, w6, defaults);
        if (!r) {
            path_judge(&pf, name, len, rule, NULL, out);
            path_facts_close(&pf);
        }
    }
out:
    free(routes);
    free(defaults);
    return r;
}

/* ---------------------------------------------- the TCP route of a peer (rtnetlink)
 * The kernel's uapi values (linux/rtnetlink.h, linux/netlink.h): RTM_GETROUTE's request and its
 * RTM_NEWROUTE answer, with the attributes a TCP connection's lookup carries. RTA_IP_PROTO,
 * RTA_SPORT and RTA_DPORT came in Linux 4.17; NETLINK_GET_STRICT_CHK in 4.20. */
#define RTNL_NEWROUTE 24
#define RTNL_GETROUTE 26

enum {
    RTNL_A_DST = 1,
    RTNL_A_SRC = 2,
    RTNL_A_OIF = 4,
    RTNL_A_PREFSRC = 7,
    RTNL_A_IP_PROTO = 27,
    RTNL_A_DPORT = 29
};
#ifndef SOL_NETLINK
#define SOL_NETLINK 270
#endif
#ifndef NETLINK_GET_STRICT_CHK
#define NETLINK_GET_STRICT_CHK 12
#endif

typedef struct rtnl_rtmsg { /* struct rtmsg */
    uint8_t family, dst_len, src_len, tos, table, protocol, scope, type;
    uint32_t flags;
} rtnl_rtmsg;

typedef struct rtnl_req { /* the request: header, rtmsg, then at most five 4-byte attributes */
    struct nlmsghdr h;
    rtnl_rtmsg r;
    uint8_t attrs[5 * 8];
} rtnl_req;

#if NIQL_TEST_HOOKS
static int (*g_rtnl_fn)(const void *req, size_t len, void *reply, size_t cap, void *arg);
static void *g_rtnl_arg;
static int g_rtnl_attrs = -1;
/* rc8.34's re-review (entry 50): link_kind's own stand-in (RTM_GETLINK), apart from the route
 * queries' above; before, the route queries' stand-in answered link_kind's requests too. */
static int (*g_rtnl_link_fn)(const void *req, size_t len, void *reply, size_t cap, void *arg);
static void *g_rtnl_link_arg;

void
niql_test_set_rtnl(int (*fn)(const void *req, size_t len, void *reply, size_t cap, void *arg),
                   void *arg,
                   int attrs) {
    g_rtnl_fn = fn;
    g_rtnl_arg = arg;
    g_rtnl_attrs = attrs;
}

void
niql_test_set_rtnl_link(int (*fn)(const void *req, size_t len, void *reply, size_t cap, void *arg),
                        void *arg) {
    g_rtnl_link_fn = fn;
    g_rtnl_link_arg = arg;
}
#endif

/* One attribute at req[*off]: its header, n bytes of data, padding. 0, or -ENOSPC. */
static int
rtnl_put(uint8_t *req, size_t cap, size_t *off, uint16_t type, const void *data, size_t n) {
    const size_t len = (size_t)NLA_HDRLEN + n, step = NLA_ALIGN(len);
    if (*off > cap || cap - *off < step) {
        return -ENOSPC;
    }
    struct nlattr a = {.nla_len = (uint16_t)len, .nla_type = type};
    memset(req + *off, 0, step);
    memcpy(req + *off, &a, sizeof a);
    memcpy(req + *off + NLA_HDRLEN, data, n);
    *off += step;
    return 0;
}

/* Whether the running kernel's release is at least major.minor. */
static int
release_at_least(int major, int minor) {
    struct utsname u;
    int a = 0, b = 0;
    if (uname(&u) != 0 || sscanf(u.release, "%d.%d", &a, &b) != 2) {
        return 0;
    }
    return a > major || (a == major && b >= minor);
}

/* An RTM_GETROUTE request for dst's host route, its destination the first attribute. off: the
 * attributes' end. */
static int
rtnl_route_req(rtnl_req *req, uint32_t dst, size_t *off) {
    memset(req, 0, sizeof *req);
    req->h.nlmsg_type = RTNL_GETROUTE;
    req->h.nlmsg_flags = NLM_F_REQUEST;
    req->h.nlmsg_seq = 1;
    req->r.family = AF_INET;
    req->r.dst_len = 32;
    *off = 0;
    return rtnl_put(req->attrs, sizeof req->attrs, off, RTNL_A_DST, &dst, 4);
}

/* One route request (attrs: its attributes' length) and its answer, with the test's stand-in
 * (fake) when one is set, else with the kernel over fd, which it closes. The answer's source in
 * *src (from, the source asked with, when the kernel names no other) and, when out_oif, the
 * interface it leaves on (0 unnamed). 0; -EADDRNOTAVAIL (a route without a source address); -EPROTO
 * (no answer); or the kernel's or the socket's -errno. */
static int
rtnl_exchange(int fd,
              int (*fake)(const void *, size_t, void *, size_t, void *),
              void *fake_arg,
              rtnl_req *req,
              size_t attrs,
              uint32_t from,
              uint32_t *src,
              int *out_oif) {
    const size_t len = offsetof(rtnl_req, attrs) + attrs;
    req->h.nlmsg_len = (uint32_t)len;

    union { /* h: the alignment of the messages in b */
        struct nlmsghdr h;
        uint8_t b[4096];
    } reply;

    ssize_t n;
    if (fake) {
        n = fake(req, len, reply.b, sizeof reply.b, fake_arg);
    } else {
        struct sockaddr_nl to = {.nl_family = AF_NETLINK}, peer;
        memset(&peer, 0, sizeof peer);
        socklen_t fl = sizeof peer;
        if (sendto(fd, req, len, 0, (const struct sockaddr *)&to, sizeof to) < 0) {
            n = -errno;
        } else {
            /* The kernel answers a route request before sendto returns. */
            do {
                n = recvfrom(
                    fd, reply.b, sizeof reply.b, MSG_DONTWAIT, (struct sockaddr *)&peer, &fl);
            } while (n < 0 && errno == EINTR);
            n = n < 0 ? -errno : peer.nl_pid != 0 ? -EPROTO : n;
        }
        close(fd);
    }
    if (n < 0) {
        return (int)n;
    }
    int left = (int)n;
    for (const struct nlmsghdr *h = (const struct nlmsghdr *)(const void *)reply.b;
         NLMSG_OK(h, left);
         h = NLMSG_NEXT(h, left)) {
        if (h->nlmsg_seq != 1) {
            continue;
        }
        if (h->nlmsg_type == NLMSG_ERROR) {
            const struct nlmsgerr *e = NLMSG_DATA(h);
            if (h->nlmsg_len < NLMSG_LENGTH(sizeof *e) || e->error >= 0) {
                return -EPROTO;
            }
            return e->error;
        }
        if (h->nlmsg_type != RTNL_NEWROUTE ||
            h->nlmsg_len < NLMSG_LENGTH(NLMSG_ALIGN(sizeof(rtnl_rtmsg)))) {
            continue;
        }
        const uint8_t *p = (const uint8_t *)NLMSG_DATA(h) + NLMSG_ALIGN(sizeof(rtnl_rtmsg));
        size_t rest = h->nlmsg_len - NLMSG_LENGTH(NLMSG_ALIGN(sizeof(rtnl_rtmsg)));
        int have_src = 0;
        uint32_t ifx = 0;
        while (rest >= (size_t)NLA_HDRLEN) {
            struct nlattr a;
            memcpy(&a, p, sizeof a);
            if (a.nla_len < NLA_HDRLEN || a.nla_len > rest) {
                break;
            }
            const int type = a.nla_type & NLA_TYPE_MASK;
            if (type == RTNL_A_PREFSRC && a.nla_len == NLA_HDRLEN + 4) {
                memcpy(src, p + NLA_HDRLEN, 4);
                have_src = 1;
            } else if (type == RTNL_A_OIF && a.nla_len == NLA_HDRLEN + 4) {
                memcpy(&ifx, p + NLA_HDRLEN, 4);
            }
            const size_t step = NLA_ALIGN(a.nla_len);
            if (step >= rest) {
                break;
            }
            p += step;
            rest -= step;
        }
        if (out_oif) {
            *out_oif = (int)ifx;
        }
        if (!have_src && from) { /* the kernel names no other source than the one asked with */
            *src = from;
            have_src = 1;
        }
        return have_src ? 0 : -EADDRNOTAVAIL; /* a route, but no source address in it */
    }
    return -EPROTO;
}

int
niqlr_sys_route_tcp(uint32_t dst,
                    uint16_t port,
                    int oif,
                    uint32_t from,
                    uint32_t *src,
                    int *out_oif) {
    if (out_oif) {
        *out_oif = 0;
    }
    int (*fake)(const void *, size_t, void *, size_t, void *) = NULL;
    void *fake_arg = NULL;
    int attrs = -1;
#if NIQL_TEST_HOOKS
    fake = g_rtnl_fn;
    fake_arg = g_rtnl_arg;
    attrs = g_rtnl_attrs;
#endif
    int fd = -1;
    if (!fake) {
        fd = socket(AF_NETLINK, SOCK_RAW | SOCK_CLOEXEC, NETLINK_ROUTE);
        if (fd < 0) {
            return -errno;
        }
    }
    if (attrs < 0) {
        /* A kernel that takes strict checking (4.20 on) refuses an attribute it does not know, so
         * one that answers knows the TCP ones; before that, its release says (4.17 on). A kernel
         * without them would ignore them silently and answer for any protocol. */
        int one = 1;
        attrs = fake ||
            (fd >= 0 &&
             setsockopt(fd, SOL_NETLINK, NETLINK_GET_STRICT_CHK, &one, sizeof one) == 0) ||
            release_at_least(4, 17);
    }
    if (!attrs) {
        if (fd >= 0) {
            close(fd);
        }
        return 1;
    }
    rtnl_req req;
    size_t off;
    const uint8_t proto = IPPROTO_TCP;
    const uint16_t dport = htons(port);
    const uint32_t ifx = (uint32_t)oif;
    int r = rtnl_route_req(&req, dst, &off);
    if (r == 0 && from) { /* the socket's bound source: its source rules (ip rule from) apply */
        req.r.src_len = 32;
        r = rtnl_put(req.attrs, sizeof req.attrs, &off, RTNL_A_SRC, &from, 4);
    }
    if (r == 0) {
        r = rtnl_put(req.attrs, sizeof req.attrs, &off, RTNL_A_IP_PROTO, &proto, 1);
    }
    if (r == 0 && port) {
        r = rtnl_put(req.attrs, sizeof req.attrs, &off, RTNL_A_DPORT, &dport, 2);
    }
    if (r == 0 && oif > 0) {
        r = rtnl_put(req.attrs, sizeof req.attrs, &off, RTNL_A_OIF, &ifx, 4);
    }
    if (r < 0) {
        if (fd >= 0) {
            close(fd);
        }
        return r;
    }
    return rtnl_exchange(fd, fake, fake_arg, &req, off, from, src, out_oif);
}

/* rc8.34's re-review (entry 36): the kernel's route for an IPv6 address, as an unbound socket of
 * this host takes it (RTM_GETROUTE: the rules, and whichever table they pick). Entry 51: asked with
 * RTM_F_FIB_MATCH (Linux 4.13 on), the kernel answers with the route that matched, a multipath
 * route's every next hop in RTA_MULTIPATH; a plain query names the one next hop its hash picks for
 * a query with no source, while the mount's own connections may take another. An older kernel
 * ignores the flag and names the one. Entry 64: a route on a nexthop object (net.ipv6's
 * nexthop_compat_mode 0, as FRR sets it) names only RTA_NH_ID; that object's devices are asked for
 * (route6_nexthop). Each next hop's netdev goes to fn (whatever its flags: a dead next hop may come
 * back), after the whole answer was read; their count is returned. 0 for a local route (the address
 * is this host's own: RTN_LOCAL, or out by lo); else a -errno, with *asked 1 when the kernel
 * answered (no route reaches it: -ENETUNREACH, or a reject route's error; a route the scan cannot
 * place on a netdev: -ENODEV; more next hops than it holds: -E2BIG) and 0 when it could not be
 * asked, or its answer could not be read. The test's stand-in (niql_test_set_rtnl) answers in the
 * kernel's place when it is set (entry 52). Else under a test tree (root not "")
 * <root>/niql-routes6 stands in for the kernel's answer: "prefix/len netdev" lines (netdev "local"
 * or lo: a local route), the routes an unbound socket would pick from, the longest match taken; an
 * absent file is a kernel that could not be asked. */
#define ROUTE6_HOPS 64
#define RTNL_A_MULTIPATH 9
#define RTNL_A_NH_ID 30 /* RTA_NH_ID */
#define RTNL_F_FIB_MATCH 0x2000u /* RTM_F_FIB_MATCH */
#define RTNL_NEWNEXTHOP 104
#define RTNL_GETNEXTHOP 106

enum { RTNL_NHA_ID = 1, RTNL_NHA_GROUP = 2, RTNL_NHA_OIF = 5 }; /* linux/nexthop.h */

/* One rtnetlink request (len bytes) and its answer, a single datagram, into reply: the test's
 * stand-in when it is set, else the kernel over a socket of its own. The answer's length, or
 * -errno (-EPROTO: not the kernel's). */
static ssize_t
rtnl_ask(const void *req, size_t len, void *reply, size_t cap) {
#if NIQL_TEST_HOOKS
    if (g_rtnl_fn) {
        return g_rtnl_fn(req, len, reply, cap, g_rtnl_arg);
    }
#endif
    const int fd = socket(AF_NETLINK, SOCK_RAW | SOCK_CLOEXEC, NETLINK_ROUTE);
    if (fd < 0) {
        return -errno;
    }
    struct sockaddr_nl to = {.nl_family = AF_NETLINK}, peer;
    memset(&peer, 0, sizeof peer);
    socklen_t fl = sizeof peer;
    ssize_t n;
    if (sendto(fd, req, len, 0, (const struct sockaddr *)&to, sizeof to) < 0) {
        n = -errno;
    } else {
        /* The kernel answers a route or nexthop request before sendto returns. */
        do {
            n = recvfrom(fd, reply, cap, MSG_DONTWAIT, (struct sockaddr *)&peer, &fl);
        } while (n < 0 && errno == EINTR);
        n = n < 0 ? -errno : peer.nl_pid != 0 ? -EPROTO : n;
    }
    close(fd);
    return n;
}

/* A next hop's device x into ifx (nh of them, ROUTE6_HOPS at most), once; *over past them. */
static void
route6_hop(uint32_t x, uint32_t *ifx, int *nh, int *over) {
    for (int k = 0; k < *nh; ++k) {
        if (ifx[k] == x) {
            return;
        }
    }
    if (*nh == ROUTE6_HOPS) {
        *over = 1;
    } else {
        ifx[(*nh)++] = x;
    }
}

/* rc8.34's re-review (entry 64): the devices of nexthop object id (RTM_GETNEXTHOP; Linux 5.3 on,
 * as nexthop objects are): its NHA_OIF, or a group's members' (NHA_GROUP, each asked in turn; depth
 * 1, as a group holds no groups), into ifx as route6_hop keeps them. 0; -ENODEV when it names no
 * device (a blackhole); or -errno (-EPROTO: an answer that cannot be read). */
static int
route6_nexthop(uint32_t id, int depth, uint32_t *ifx, int *nh, int *over) {
    struct {
        struct nlmsghdr h;
        uint8_t m[8]; /* struct nhmsg: family (any), scope, protocol, resvd, flags */
        uint8_t attrs[8];
    } req;

    memset(&req, 0, sizeof req);
    req.h.nlmsg_type = RTNL_GETNEXTHOP;
    req.h.nlmsg_flags = NLM_F_REQUEST;
    req.h.nlmsg_seq = 1;
    size_t off = 0;
    const int pr = rtnl_put(req.attrs, sizeof req.attrs, &off, RTNL_NHA_ID, &id, 4);
    if (pr < 0) {
        return pr;
    }
    const size_t len = sizeof req.h + sizeof req.m + off;
    req.h.nlmsg_len = (uint32_t)len;

    union { /* h: the alignment of the messages in b */
        struct nlmsghdr h;
        uint8_t b[4096];
    } reply;

    const ssize_t n = rtnl_ask(&req, len, reply.b, sizeof reply.b);
    if (n < 0) {
        return (int)n;
    }
    int left = (int)n;
    for (const struct nlmsghdr *h = (const struct nlmsghdr *)(const void *)reply.b;
         NLMSG_OK(h, left);
         h = NLMSG_NEXT(h, left)) {
        if (h->nlmsg_seq != 1) {
            continue;
        }
        if (h->nlmsg_type == NLMSG_ERROR) {
            const struct nlmsgerr *e = NLMSG_DATA(h);
            return h->nlmsg_len < NLMSG_LENGTH(sizeof *e) || e->error >= 0 ? -EPROTO : e->error;
        }
        if (h->nlmsg_type != RTNL_NEWNEXTHOP || h->nlmsg_len < NLMSG_LENGTH(sizeof req.m)) {
            continue;
        }
        const uint8_t *p = (const uint8_t *)NLMSG_DATA(h) + sizeof req.m;
        size_t rest = h->nlmsg_len - NLMSG_LENGTH(sizeof req.m);
        int found = 0;
        while (rest >= (size_t)NLA_HDRLEN && !*over) {
            struct nlattr a;
            memcpy(&a, p, sizeof a);
            if (a.nla_len < NLA_HDRLEN || a.nla_len > rest) {
                return -EPROTO;
            }
            const int type = a.nla_type & NLA_TYPE_MASK;
            const size_t dl = a.nla_len - NLA_HDRLEN;
            if (type == RTNL_NHA_OIF && dl == 4) {
                uint32_t x;
                memcpy(&x, p + NLA_HDRLEN, 4);
                if (x) {
                    route6_hop(x, ifx, nh, over);
                    found = 1;
                }
            } else if (type == RTNL_NHA_GROUP && depth == 0) {
                if (dl % 8) {
                    return -EPROTO; /* struct nexthop_grp: id, weight, weight_high, resvd2 */
                }
                for (size_t k = 0; k < dl && !*over; k += 8) {
                    uint32_t m;
                    memcpy(&m, p + NLA_HDRLEN + k, 4);
                    const int rm = route6_nexthop(m, 1, ifx, nh, over);
                    if (rm < 0) {
                        return rm;
                    }
                }
                found = 1;
            }
            const size_t step = NLA_ALIGN(a.nla_len);
            if (step >= rest) {
                break;
            }
            p += step;
            rest -= step;
        }
        return found || *over ? 0 : -ENODEV;
    }
    return -EPROTO;
}

/* The devices of an RTA_MULTIPATH attribute's next hops (struct rtnexthop: rtnh_len, flags, hops,
 * ifindex, each followed by its own attributes, at 4-byte steps), into ifx as route6_hop keeps
 * them. 0, or -EPROTO for a next hop that runs past the attribute. */
static int
rtnl_hops(const uint8_t *q, size_t qr, uint32_t *ifx, int *nh, int *over) {
    while (qr) {
        uint16_t hl;
        int32_t hi;
        if (qr < 8) {
            return -EPROTO;
        }
        memcpy(&hl, q, 2);
        memcpy(&hi, q + 4, 4);
        if (hl < 8 || hl > qr) {
            return -EPROTO;
        }
        const size_t hs = ((size_t)hl + 3u) & ~(size_t)3u;
        q += hs < qr ? hs : qr;
        qr -= hs < qr ? hs : qr;
        if (hi > 0) { /* a next hop that names no device: none */
            route6_hop((uint32_t)hi, ifx, nh, over);
        }
    }
    return 0;
}

/* ---------------------------------------------- the main table's IPv4 routes, every next hop
 * rc8.34.4 (CodeRabbit on #21362, F1): /proc/net/route prints one line per route, with its first
 * next hop, so a multipath route's other netdevs (a default route over two, a file server's route
 * over two) were never seen. The kernel's route dump (RTM_GETROUTE, NLM_F_DUMP, AF_INET) names
 * them all: RTA_OIF, RTA_MULTIPATH's next hops, or a nexthop object's devices (route6_nexthop). */
#define RTNL_A_PRIORITY 6 /* RTA_PRIORITY */
#define RTNL_A_TABLE 15 /* RTA_TABLE */
#define RTNL_TABLE_MAIN 254 /* RT_TABLE_MAIN */
#define RTNL_UNICAST 1 /* RTN_UNICAST */
#define ROUTE4_BUF (64u << 10) /* one datagram of the dump: the kernel's are 32 KiB at most */
#define ROUTE4_DUMP_MAX (16u << 20) /* a dump past it is not read whole (-EFBIG) */

#if NIQL_TEST_HOOKS
static int (*g_rtnl_dump_fn)(const void *req, size_t len, void *reply, size_t cap, void *arg);
static void *g_rtnl_dump_arg;

void
niql_test_set_rtnl_dump(int (*fn)(const void *req, size_t len, void *reply, size_t cap, void *arg),
                        void *arg) {
    g_rtnl_dump_fn = fn;
    g_rtnl_dump_arg = arg;
}
#endif

/* Whether topo_routes reads the dump: this host's (root NULL or ""), or a test tree's through its
 * stand-in only. */
static int
route4_dump_wanted(const char *root) {
#if NIQL_TEST_HOOKS
    if (g_rtnl_dump_fn) {
        return 1;
    }
#endif
    return !root || !root[0];
}

/* rc8.34.7: an RTM_NEWROUTE's fields, as the dump's readers take them: its table, destination
 * (dst, len), metric (prio), type, nexthop object (nhid) and next hops' devices (ifx, nh; over:
 * more than ROUTE6_HOPS); rc8.34.8, its TOS (rtm_tos: the DSCP bits a lookup's TOS must match,
 * 0 any). 1 an IPv4 route, 0 another family, -EPROTO an answer that cannot be read. route4_msg's
 * reading before rc8.34.7, unchanged. */
typedef struct route4_rt {
    uint32_t table, dst, prio, nhid, ifx[ROUTE6_HOPS];
    uint8_t len, type, tos;
    int nh, over;
} route4_rt;

static int
route4_parse(const struct nlmsghdr *h, route4_rt *rt) {
    if (h->nlmsg_len < NLMSG_LENGTH(NLMSG_ALIGN(sizeof(rtnl_rtmsg)))) {
        return -EPROTO;
    }
    rtnl_rtmsg rm;
    memcpy(&rm, NLMSG_DATA(h), sizeof rm);
    if (rm.family != AF_INET) {
        return 0;
    }
    if (rm.dst_len > 32) {
        return -EPROTO;
    }
    rt->table = rm.table;
    rt->dst = rt->prio = rt->nhid = 0;
    rt->len = rm.dst_len;
    rt->type = rm.type;
    rt->tos = rm.tos;
    rt->nh = rt->over = 0;
    const uint8_t *p = (const uint8_t *)NLMSG_DATA(h) + NLMSG_ALIGN(sizeof(rtnl_rtmsg));
    size_t rest = h->nlmsg_len - NLMSG_LENGTH(NLMSG_ALIGN(sizeof(rtnl_rtmsg)));
    while (rest >= (size_t)NLA_HDRLEN) {
        struct nlattr a;
        memcpy(&a, p, sizeof a);
        if (a.nla_len < NLA_HDRLEN || a.nla_len > rest) {
            return -EPROTO;
        }
        const int type = a.nla_type & NLA_TYPE_MASK;
        const uint8_t *q = p + NLA_HDRLEN;
        const size_t qr = a.nla_len - NLA_HDRLEN;
        if (qr == 4 && type == RTNL_A_TABLE) {
            memcpy(&rt->table, q, 4);
        } else if (qr == 4 && type == RTNL_A_DST) {
            memcpy(&rt->dst, q, 4);
        } else if (qr == 4 && type == RTNL_A_PRIORITY) {
            memcpy(&rt->prio, q, 4);
        } else if (qr == 4 && type == RTNL_A_NH_ID) {
            memcpy(&rt->nhid, q, 4);
        } else if (qr == 4 && type == RTNL_A_OIF) {
            uint32_t x;
            memcpy(&x, q, 4);
            if (x) {
                route6_hop(x, rt->ifx, &rt->nh, &rt->over);
            }
        } else if (type == RTNL_A_MULTIPATH && rtnl_hops(q, qr, rt->ifx, &rt->nh, &rt->over) < 0) {
            return -EPROTO;
        }
        const size_t step = NLA_ALIGN(a.nla_len);
        if (step >= rest) {
            break;
        }
        p += step;
        rest -= step;
    }
    return 1;
}

/* One RTM_NEWROUTE of the dump: each route of the main table that /proc/net/route prints (all
 * types but broadcast and multicast) to fn, once, with its next hops (a nexthop object's asked for)
 * and more where they are more than one or a nexthop object's (a single next hop is /proc's own
 * line). rc8.34.9: rc8.34.4 to rc8.34.8 gave fn those with more alone, and rc8.34.8 every route to
 * a second function, mark. 0, or -errno: -EPROTO an answer that cannot be read, -E2BIG more next
 * hops than ROUTE6_HOPS, or a nexthop object's lookup's error. rc8.34.9 (R2): a route on a
 * blackhole nexthop object whose device the dump does not name (nexthop_compat_mode 0 leaves a
 * nexthop object's devices out) is one by the loopback, which the kernel gives such an object and
 * /proc prints by name: lo. The kernel's dump types such a route a blackhole (fib_dump_info); one
 * typed unicast whose object names no device (route6_nexthop's -ENODEV) is read the same way.
 * rc8.34.8 read both as routes by no device, which /proc would print by "*". */
static int
route4_msg(const struct nlmsghdr *h, route4_fn fn, void *arg) {
    route4_rt rt;
    const int pr = route4_parse(h, &rt);
    if (pr <= 0) {
        return pr;
    }
    if (rt.table != RTNL_TABLE_MAIN || rt.type == RTNL_BROADCAST || rt.type == RTNL_MULTICAST) {
        return 0;
    }
    const uint32_t mask = rt.len ? htonl(0xffffffffu << (32 - rt.len)) : 0;
    if (rt.type == RTNL_UNICAST && rt.nhid && !rt.nh && !rt.over) {
        const int nr = route6_nexthop(rt.nhid, 0, rt.ifx, &rt.nh, &rt.over);
        if (nr == -ENODEV) { /* an object that names no device: a blackhole's */
            rt.type = RTNL_BLACKHOLE;
            rt.nh = 0;
        } else if (nr < 0) {
            return nr;
        }
    }
    int more = 0;
    if (rt.type == RTNL_UNICAST) {
        if (rt.over) {
            return -E2BIG;
        }
        more = rt.nh > 1 || rt.nhid;
    }
    const int lo = rt.type == RTNL_BLACKHOLE && rt.nhid && !rt.nh;
    fn(arg, rt.dst & mask, mask, (int)rt.prio, rt.ifx, rt.nh, more, lo, rt.tos, rt.type);
    return 0;
}

/* rc8.34.7: a dump's reader, one message of the type it asked for at a time (route4_msg's,
 * rule4_msg's, pin_rt_msg's): 0 to go on, or -errno. */
typedef int (*rtnl4_msg_fn)(const struct nlmsghdr *h, void *ctx);

typedef struct route4_cb {
    route4_fn fn;
    void *arg;
} route4_cb;

static int
route4_msg_cb(const struct nlmsghdr *h, void *ctx) {
    const route4_cb *c = ctx;
    return route4_msg(h, c->fn, c->arg);
}

/* One datagram of the dump (n bytes at b), its messages of type want to msg. 0 (more to come), 1
 * its end (NLMSG_DONE), or -errno: the dump's error (NLMSG_ERROR, or NLMSG_DONE's), -EAGAIN for a
 * dump the kernel interrupted (NLM_F_DUMP_INTR: the table changed as it was read), or msg's.
 * rc8.34.7: route4_batch's, for any dump (the rules' too). */
static int
rtnl4_batch(const uint8_t *b, size_t n, uint16_t want, rtnl4_msg_fn msg, void *ctx) {
    int left = (int)n;
    for (const struct nlmsghdr *h = (const struct nlmsghdr *)(const void *)b; NLMSG_OK(h, left);
         h = NLMSG_NEXT(h, left)) {
        if (h->nlmsg_seq != 1) {
            continue;
        }
        if (h->nlmsg_flags & NLM_F_DUMP_INTR) {
            return -EAGAIN;
        }
        if (h->nlmsg_type == NLMSG_DONE) {
            int e = 0;
            if (h->nlmsg_len >= NLMSG_LENGTH(sizeof e)) {
                memcpy(&e, NLMSG_DATA(h), sizeof e);
            }
            return e < 0 ? e : 1;
        }
        if (h->nlmsg_type == NLMSG_ERROR) {
            const struct nlmsgerr *e = NLMSG_DATA(h);
            return h->nlmsg_len < NLMSG_LENGTH(sizeof e) || e->error >= 0 ? -EPROTO : e->error;
        }
        if (h->nlmsg_type == want) {
            const int r = msg(h, ctx);
            if (r < 0) {
                return r;
            }
        }
    }
    return 0;
}

/* A dump of the kernel's (request type ask, AF_INET: RTM_GETROUTE, rc8.34.7 RTM_GETRULE too),
 * each message of type want to msg. 0 when the dump was read whole, else -errno: it could not be
 * asked or read (-ETIMEDOUT for a kernel silent for a second), -EFBIG past ROUTE4_DUMP_MAX,
 * -ENOMEM, or rtnl4_batch's. stand_in (tests: NULL none) answers in the kernel's place, the whole
 * dump in one reply. route4_dump's body before rc8.34.7. */
static int
rtnl4_dump(uint16_t ask,
           uint16_t want,
           rtnl4_msg_fn msg,
           void *ctx,
           int (*stand_in)(const void *req, size_t len, void *reply, size_t cap, void *arg),
           void *stand_in_arg) {
    struct {
        struct nlmsghdr h;
        rtnl_rtmsg r; /* struct rtmsg, or struct fib_rule_hdr: 12 bytes, family first */
    } req;

    memset(&req, 0, sizeof req);
    const size_t len = NLMSG_LENGTH(sizeof req.r);
    req.h.nlmsg_len = (uint32_t)len;
    req.h.nlmsg_type = ask;
    req.h.nlmsg_flags = NLM_F_REQUEST | NLM_F_DUMP;
    req.h.nlmsg_seq = 1;
    req.r.family = AF_INET;

    union { /* h: the alignment of the messages in b */
        struct nlmsghdr h;
        uint8_t b[ROUTE4_BUF];
    } *reply = malloc(sizeof *reply);

    if (!reply) {
        return -ENOMEM;
    }
    int r = 0;
    if (stand_in) {
        const int n = stand_in(&req, len, reply->b, sizeof reply->b, stand_in_arg);
        r = n < 0 ? n : rtnl4_batch(reply->b, (size_t)n, want, msg, ctx);
        free(reply);
        return r < 0 ? r : r == 1 ? 0 : -EPROTO; /* the reply holds the whole dump, its end too */
    }
    const int fd = socket(AF_NETLINK, SOCK_RAW | SOCK_CLOEXEC, NETLINK_ROUTE);
    if (fd < 0) {
        r = -errno;
        free(reply);
        return r;
    }
    /* The kernel writes the dump as it is read: a bound, never a wait. */
    const struct timeval tv = {.tv_sec = 1};
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    struct sockaddr_nl to = {.nl_family = AF_NETLINK};
    if (sendto(fd, &req, len, 0, (const struct sockaddr *)&to, sizeof to) < 0) {
        r = -errno;
    }
    size_t total = 0;
    while (r == 0) {
        struct sockaddr_nl peer;
        memset(&peer, 0, sizeof peer);
        socklen_t fl = sizeof peer;
        ssize_t n;
        do {
            n = recvfrom(fd, reply->b, sizeof reply->b, MSG_TRUNC, (struct sockaddr *)&peer, &fl);
        } while (n < 0 && errno == EINTR);
        if (n < 0) {
            r = errno == EAGAIN || errno == EWOULDBLOCK ? -ETIMEDOUT : -errno;
        } else if (peer.nl_pid != 0 || (size_t)n > sizeof reply->b) {
            r = -EPROTO;
        } else if ((total += (size_t)n) > ROUTE4_DUMP_MAX) {
            r = -EFBIG;
        } else {
            r = rtnl4_batch(reply->b, (size_t)n, want, msg, ctx);
        }
    }
    close(fd);
    free(reply);
    return r < 0 ? r : 0;
}

/* The main table's IPv4 routes as the kernel holds them (RTM_GETROUTE's dump), each that
 * /proc/net/route prints to fn (route4_msg; rc8.34.9, one call each). 0 when the dump was read
 * whole, else -errno (rtnl4_dump's). The test's stand-in (niql_test_set_rtnl_dump) answers in the
 * kernel's place when it is set, the whole dump in one reply. */
static int
route4_dump(route4_fn fn, void *arg) {
    route4_cb c = {fn, arg};
    int (*stand_in)(const void *, size_t, void *, size_t, void *) = NULL;
    void *sa = NULL;
#if NIQL_TEST_HOOKS
    stand_in = g_rtnl_dump_fn;
    sa = g_rtnl_dump_arg;
#endif
    return rtnl4_dump(RTNL_GETROUTE, RTNL_NEWROUTE, route4_msg_cb, &c, stand_in, sa);
}

/* ---------------------------------------------- the IPv4 policy rules (gate d)
 * rc8.34.7 (#21362 CodeRabbit 6422212074): gate d's filters (arp_filter, a strict rp_filter) let a
 * port answer an asker only where the kernel's route from the card's address to that asker leaves
 * by it, and the kernel finds that route through the policy rules (ip rule), not the main table
 * alone. The rules as the kernel holds them: RTM_GETRULE's dump, each an RTM_NEWRULE (struct
 * fib_rule_hdr, then FRA_* attributes; linux/fib_rules.h). */
#define RTNL_NEWRULE 32 /* RTM_NEWRULE */
#define RTNL_GETRULE 34 /* RTM_GETRULE */

enum { /* FRA_*: the attributes of a rule that the walk reads */
       RULE4_A_DST = 1,
       RULE4_A_SRC = 2,
       RULE4_A_IIFNAME = 3,
       RULE4_A_PRIORITY = 6,
       RULE4_A_FWMARK = 10,
       RULE4_A_TUN_ID = 12,
       RULE4_A_SUPPRESS_IFGROUP = 13,
       RULE4_A_SUPPRESS_PREFIXLEN = 14,
       RULE4_A_TABLE = 15,
       RULE4_A_FWMASK = 16,
       RULE4_A_OIFNAME = 17,
       RULE4_A_L3MDEV = 19,
       RULE4_A_UID_RANGE = 20,
       RULE4_A_IP_PROTO = 22,
       RULE4_A_SPORT_RANGE = 23,
       RULE4_A_DPORT_RANGE = 24,
       RULE4_A_DSCP = 25,
       RULE4_A_SPORT_MASK = 28,
       RULE4_A_DPORT_MASK = 29,
       RULE4_A_DSCP_MASK = 30,
       RULE4_A_KNOWN = 30 /* the last attribute NIQL knows; one past it makes a rule unknown */
};

enum { /* FR_ACT_* */
       RULE4_TO_TBL = 1,
       RULE4_NOP = 3,
       RULE4_BLACKHOLE = 6,
       RULE4_UNREACHABLE = 7,
       RULE4_PROHIBIT = 8
};

#define RULE4_INVERT 0x2u /* FIB_RULE_INVERT: "not" */
#define RULE4_MAX 4096 /* rules past it: the dump is not read whole (-E2BIG) */

/* A rule as the walk reads it (pin_walk_rules): priority, table, action, its source and
 * destination prefixes (network order), suppress_prefixlength (sp, -1 none), and two verdicts read
 * from its other selectors. never: a selector the filters' lookups never meet. Those lookups go
 * from the card's address to the asker, as the kernel's output route (arp_filter) or its reverse
 * path check (rp_filter) asks it for an ARP request: iif lo, no oif and no L3 master (a port in
 * no VRF), mark 0, uid 0, TOS 0, no protocol, no ports, no tunnel. So an iif other than lo, an
 * oif, an l3mdev rule, a mark not 0 under its mask, a tunnel id, a uid range past 0, a TOS or DSCP
 * not 0 (under its mask), a protocol, or a port range never match. unknown: suppress_ifgroup, or an
 * attribute past those NIQL knows; inverted: "not", which matches what its selectors do not.
 * sport (rc8.34.10): a source-port selector, a range (FRA_SPORT_RANGE) or a port under a mask
 * (FRA_SPORT_MASK), which the egress route's screen reads (niqlr_sys_sport_ruled). */
typedef struct rule4 {
    uint32_t prio, table, src, dst;
    int sp;
    uint8_t src_len, dst_len, action, never, unknown, inverted, sport;
} rule4;

typedef struct rule4_list {
    rule4 *r;
    int n, cap;
} rule4_list;

#if NIQL_TEST_HOOKS
static int (*g_rule_dump_fn)(const void *req, size_t len, void *reply, size_t cap, void *arg);
static void *g_rule_dump_arg;

void
niql_test_set_rule_dump(int (*fn)(const void *req, size_t len, void *reply, size_t cap, void *arg),
                        void *arg) {
    g_rule_dump_fn = fn;
    g_rule_dump_arg = arg;
}
#endif

/* Whether gate d reads the rules: this host's (root NULL or ""), or a test tree's through its
 * stand-in only (a tree without one keeps the main table alone, as before rc8.34.7). */
static int
rule4_dump_wanted(const char *root) {
#if NIQL_TEST_HOOKS
    if (g_rule_dump_fn) {
        return 1;
    }
#endif
    return !root || !root[0];
}

/* One RTM_NEWRULE of the dump: an IPv4 rule into the list (ctx). 0, or -errno: -EPROTO an answer
 * that cannot be read, -E2BIG past RULE4_MAX, -ENOMEM. */
static int
rule4_msg(const struct nlmsghdr *h, void *ctx) {
    rule4_list *list = ctx;
    uint8_t hdr[12]; /* struct fib_rule_hdr */
    if (h->nlmsg_len < NLMSG_LENGTH(sizeof hdr)) {
        return -EPROTO;
    }
    memcpy(hdr, NLMSG_DATA(h), sizeof hdr);
    if (hdr[0] != AF_INET) {
        return 0;
    }
    if (hdr[1] > 32 || hdr[2] > 32) {
        return -EPROTO;
    }
    rule4 x;
    memset(&x, 0, sizeof x);
    x.dst_len = hdr[1];
    x.src_len = hdr[2];
    x.table = hdr[4];
    x.action = hdr[7];
    x.sp = -1;
    uint32_t flags;
    memcpy(&flags, hdr + 8, 4);
    x.inverted = (flags & RULE4_INVERT) != 0;
    x.never = hdr[3] != 0; /* a TOS */
    uint32_t mark = 0, mmask = 0xffffffffu;
    int marked = 0, ranged[2] = {0, 0}, pmasked[2] = {0, 0};
    uint16_t pstart[2] = {0, 0}, pmask[2] = {0, 0};
    uint8_t dscp = 0, dmask = 0x3f;
    const uint8_t *p = (const uint8_t *)NLMSG_DATA(h) + NLMSG_ALIGN(sizeof hdr);
    size_t rest = h->nlmsg_len - NLMSG_LENGTH(NLMSG_ALIGN(sizeof hdr));
    while (rest >= (size_t)NLA_HDRLEN) {
        struct nlattr a;
        memcpy(&a, p, sizeof a);
        if (a.nla_len < NLA_HDRLEN || a.nla_len > rest) {
            return -EPROTO;
        }
        const int type = a.nla_type & NLA_TYPE_MASK;
        const uint8_t *q = p + NLA_HDRLEN;
        const size_t qr = a.nla_len - NLA_HDRLEN;
        uint32_t v = 0;
        if (qr >= 4) {
            memcpy(&v, q, 4);
        }
        switch (type) {
        case RULE4_A_DST:
        case RULE4_A_SRC:
            if (qr != 4) {
                return -EPROTO;
            }
            memcpy(type == RULE4_A_DST ? &x.dst : &x.src, q, 4);
            break;
        case RULE4_A_IIFNAME: /* "lo" alone meets a lookup of this host's own (iif lo) */
            x.never |= !(qr >= 3 && q[0] == 'l' && q[1] == 'o' && q[2] == 0);
            break;
        case RULE4_A_OIFNAME:
        case RULE4_A_IP_PROTO:
        case RULE4_A_L3MDEV:
            x.never |= qr >= 1 && q[0] != 0;
            break;
        case RULE4_A_TUN_ID:
            for (size_t k = 0; k < qr; ++k) {
                x.never |= q[k] != 0;
            }
            break;
        case RULE4_A_PRIORITY:
        case RULE4_A_TABLE:
            if (qr != 4) {
                return -EPROTO;
            }
            if (type == RULE4_A_PRIORITY) {
                x.prio = v;
            } else {
                x.table = v;
            }
            break;
        case RULE4_A_FWMARK:
        case RULE4_A_FWMASK:
            if (qr != 4) {
                return -EPROTO;
            }
            marked = 1;
            if (type == RULE4_A_FWMARK) {
                mark = v;
            } else {
                mmask = v;
            }
            break;
        case RULE4_A_UID_RANGE: /* struct fib_rule_uid_range: start, end */
            x.never |= qr >= 4 && v > 0;
            break;
        case RULE4_A_SPORT_RANGE:
        case RULE4_A_DPORT_RANGE: { /* struct fib_rule_port_range: start, end */
            const int d = type == RULE4_A_DPORT_RANGE;
            if (qr >= 2) {
                ranged[d] = 1;
                memcpy(&pstart[d], q, 2);
            }
            x.sport |= !d; /* the kernel dumps a port selector only where the rule has one */
            break;
        }
        case RULE4_A_SPORT_MASK:
        case RULE4_A_DPORT_MASK: {
            const int d = type == RULE4_A_DPORT_MASK;
            if (qr >= 2) {
                pmasked[d] = 1;
                memcpy(&pmask[d], q, 2);
            }
            x.sport |= !d;
            break;
        }
        case RULE4_A_DSCP:
            dscp = qr >= 1 ? q[0] : 0;
            break;
        case RULE4_A_DSCP_MASK:
            dmask = qr >= 1 ? q[0] : dmask;
            break;
        case RULE4_A_SUPPRESS_PREFIXLEN:
            x.sp = qr == 4 && v <= 32 ? (int)v : -1; /* -1 (0xffffffff): none */
            break;
        case RULE4_A_SUPPRESS_IFGROUP:
            x.unknown |= qr == 4 && v != 0xffffffffu;
            break;
        default:
            x.unknown |= type > RULE4_A_KNOWN;
            break;
        }
        const size_t step = NLA_ALIGN(a.nla_len);
        if (step >= rest) {
            break;
        }
        p += step;
        rest -= step;
    }
    x.never |= marked && (mark & mmask) != 0;
    x.never |= (dscp & dmask) != 0;
    for (int d = 0; d < 2; ++d) { /* port 0: a range never holds it; a masked value of 0 does */
        x.never |= ranged[d] && (!pmasked[d] || (pstart[d] & pmask[d]) != 0);
    }
    if (list->n == list->cap) {
        if (list->cap >= RULE4_MAX) {
            return -E2BIG;
        }
        const int cap = list->cap ? list->cap * 2 : 16;
        rule4 *g = realloc(list->r, (size_t)cap * sizeof *g);
        if (!g) {
            return -ENOMEM;
        }
        list->r = g;
        list->cap = cap;
    }
    list->r[list->n++] = x;
    return 0;
}

/* The IPv4 rules, in the kernel's order (by priority), into list (free list->r). 0, or -errno
 * (rtnl4_dump's, rule4_msg's). The test's stand-in (niql_test_set_rule_dump) answers in the
 * kernel's place when it is set. */
static int
rule4_dump(rule4_list *list) {
    int (*stand_in)(const void *, size_t, void *, size_t, void *) = NULL;
    void *sa = NULL;
#if NIQL_TEST_HOOKS
    stand_in = g_rule_dump_fn;
    sa = g_rule_dump_arg;
#endif
    return rtnl4_dump(RTNL_GETRULE, RTNL_NEWRULE, rule4_msg, list, stand_in, sa);
}

/* rc8.34.10 (#21362 CodeRabbit 6431548744): whether an IPv4 policy rule selects by source port,
 * in any table, with any action, "not" too. A TCP connection takes its source port at connect,
 * after niql_remote_egress_route's lookup, which carries none, and the kernel routes it again
 * with that port, so such a rule can send it by another table. 0 none; 1 one; -errno where the
 * rules could not be read (rule4_dump's). A kernel without IPv4 policy routing has no rules, so
 * none selects by source port: without CONFIG_FIB_RULES no handler takes RTM_GETRULE
 * (rtnetlink answers -EOPNOTSUPP), and with it but without CONFIG_IP_MULTIPLE_TABLES IPv4 has
 * no rules (the dump ends -EAFNOSUPPORT): 0. */
int
niqlr_sys_sport_ruled(void) {
    rule4_list list = {NULL, 0, 0};
    int r = rule4_dump(&list);
    if (r == -EOPNOTSUPP || r == -EAFNOSUPPORT) {
        r = 0;
    }
    for (int k = 0; !r && k < list.n; ++k) {
        r = list.r[k].sport;
    }
    free(list.r);
    return r;
}

/* ---------------------------------------------- gate d's walk of the rules (rc8.34.7)
 * The tables the filters' lookups from the card's address to an asker in its subnet (net, len)
 * consult, the kernel's way (fib_rules_lookup): each rule that can match, in order; a table with
 * no route for an asker passes the lookup on to the next rule (a throw route too), and the first
 * table, or failing rule, that decides every asker ends it. pin_walk_rules reads them; pin_tvia
 * judges a table's routes; pin_routes_away (gate d) needs each table the walk reaches to send the
 * card's askers away from the port. */
#define PIN_TABLES 16 /* tables past it in one walk: unknown */
#define PIN_ROUTES 1024 /* their routes meeting the subnet past it: unknown */

struct pin_walk {
    int unknown; /* the rules or a table could not be read or judged: gate d's filters prove nothing
                  */
    int main; /* the main table is reached */
    int nt;
    uint32_t table[PIN_TABLES];
    int sp[PIN_TABLES];
    int nr; /* routes of those tables that meet the subnet (pin_rt_msg) */
    route4_rt *r;
    const char *root;
    uint32_t net, mask;
    int len, err;
};

/* How a rule meets the lookups from address a to the subnet: 0 not at all, 1 every asker, 2 those
 * in its destination prefix, which lies inside the subnet. */
static int
pin_rule_meets(const rule4 *x, uint32_t a, uint32_t net, int len) {
    if (x->never) {
        return 0;
    }
    const uint32_t sm = x->src_len ? htonl(0xffffffffu << (32 - x->src_len)) : 0;
    if ((a ^ x->src) & sm) {
        return 0;
    }
    if (x->dst_len <= len) {
        const uint32_t dm = x->dst_len ? htonl(0xffffffffu << (32 - x->dst_len)) : 0;
        return (net ^ x->dst) & dm ? 0 : 1;
    }
    const uint32_t m = len ? htonl(0xffffffffu << (32 - len)) : 0;
    return (x->dst & m) == net ? 2 : 0;
}

static int
pin_walk_has(const pin_walk *w, uint32_t table) {
    for (int k = 0; k < w->nt; ++k) {
        if (w->table[k] == table) {
            return 1;
        }
    }
    return 0;
}

/* One RTM_NEWROUTE of the route dump: a route of a table the walk may reach that meets the subnet
 * (one inside it, or one that covers it), its nexthop object read (route6_nexthop), kept in w.
 * rc8.34.8 (#21362 CodeRabbit 6426481599 O3): not one with a nonzero TOS. The filters' lookups
 * carry TOS 0, and the kernel takes a route with a TOS only for a lookup with that TOS, so such a
 * route never answers them; rc8.34.7 kept it, and a TOS-only route covering the subnet decided
 * every asker in its table though the kernel goes on past it. */
static int
pin_rt_msg(const struct nlmsghdr *h, void *ctx) {
    pin_walk *w = ctx;
    route4_rt rt;
    const int pr = route4_parse(h, &rt);
    if (pr <= 0) {
        return pr;
    }
    if (rt.table == RTNL_TABLE_MAIN || !pin_walk_has(w, rt.table) || rt.tos ||
        (rt.type != RTNL_UNICAST && rt.type != RTNL_THROW &&
         (rt.type < RTNL_BLACKHOLE || rt.type > RTNL_PROHIBIT))) {
        return 0; /* the main table is topo_routes'; local and broadcast routes hold no asker */
    }
    const uint32_t rm = rt.len ? htonl(0xffffffffu << (32 - rt.len)) : 0;
    const int covers = rt.len <= w->len && (w->net & rm) == (rt.dst & rm);
    const int inside = rt.len > w->len && (rt.dst & w->mask) == w->net;
    if (!covers && !inside) {
        return 0;
    }
    if (rt.type == RTNL_UNICAST && rt.nhid && !rt.nh && !rt.over) {
        const int nr = route6_nexthop(rt.nhid, 0, rt.ifx, &rt.nh, &rt.over);
        if (nr < 0) {
            return nr;
        }
    }
    if (rt.over) {
        return -E2BIG;
    }
    if (w->nr >= PIN_ROUTES) {
        return -E2BIG;
    }
    if (!w->r && !(w->r = calloc(PIN_ROUTES, sizeof *w->r))) {
        return -ENOMEM;
    }
    rt.dst &= rm;
    w->r[w->nr++] = rt;
    return 0;
}

/* The route table t's lookups take for the askers its narrower routes leave: its longest route
 * covering the subnet, the lowest metric among those (the kernel's longest-prefix match, as for
 * the main table's first route); an index into w->r, or -1 none. Throw routes count: one that wins
 * passes its askers on to the next rule. */
static int
pin_tbest(const pin_walk *w, uint32_t t) {
    int best = -1;
    for (int k = 0; k < w->nr; ++k) {
        const route4_rt *x = &w->r[k];
        if (x->table != t || x->len > w->len) {
            continue;
        }
        if (best < 0 || x->len > w->r[best].len ||
            (x->len == w->r[best].len && x->prio < w->r[best].prio)) {
            best = k;
        }
    }
    return best;
}

/* Whether table t (its routes in w) decides every asker in the subnet: the route that covers it
 * (pin_tbest) is no throw route and not suppressed (its prefix longer than sp), and no route inside
 * the subnet passes some asker on, a throw route or a suppressed one. The main table: topo_routes'
 * (mr, nmr). rc8.34.8 (#21362 CodeRabbit 6426481599 O4): rc8.34.7 took any covering route that
 * was no throw route, so a longer throw route, inside the subnet or covering it, did not stop the
 * walk ending there, though the kernel goes on to the next rule for the askers it holds. */
static int
pin_covers(const pin_walk *w, uint32_t t, int sp, const topo_route *mr, int nmr) {
    if (t == RTNL_TABLE_MAIN) {
        /* rc8.34.8 (O3 and O4, the main table too): the same rule, from topo_routes' marks: TOS
         * routes left out; the covering route the lookups take, the longest (lowest metric, then
         * first listed, as the kernel's list), a throw route or a suppressed one; or a throw route
         * or a suppressed one inside the subnet: not every asker decided. rc8.34.7: any covering
         * route.
         */
        int best = -1, bl = -1;
        for (int k = 0; k < nmr; ++k) {
            const int l = __builtin_popcount(ntohl(mr[k].mask));
            if (mr[k].tos || l > w->len || (w->net & mr[k].mask) != mr[k].dest) {
                continue;
            }
            if (best < 0 || l > bl || (l == bl && mr[k].metric < mr[best].metric)) {
                best = k;
                bl = l;
            }
        }
        if (best < 0 || bl <= sp || mr[best].kind == TOPO_RT_THROW) {
            return 0;
        }
        for (int k = 0; k < nmr; ++k) {
            const int l = __builtin_popcount(ntohl(mr[k].mask));
            if (!mr[k].tos && l > w->len && (mr[k].dest & w->mask) == w->net &&
                (mr[k].kind == TOPO_RT_THROW || l <= sp)) {
                return 0;
            }
        }
        return 1;
    }
    const int best = pin_tbest(w, t);
    if (best < 0 || (int)w->r[best].len <= sp) {
        return 0;
    }
    for (int k = 0; k < w->nr; ++k) {
        const route4_rt *x = &w->r[k];
        if (x->table != t || x->type != RTNL_THROW) {
            continue;
        }
        if (x->len > w->len || (x->len == w->r[best].len && x->prio == w->r[best].prio)) {
            return 0; /* inside the subnet, or the covering route itself: some askers go on */
        }
    }
    for (int k = 0; k < w->nr; ++k) {
        if (w->r[k].table == t && w->r[k].len > w->len && (int)w->r[k].len <= sp) {
            return 0; /* a narrower route the rule suppresses: its askers go on */
        }
    }
    return 1;
}

/* The tables the lookups reach (w->table, w->sp; w->main for the main table, which topo_routes
 * read: mr, nmr), read from the rules (rule4_dump) and the route dump for their tables. w->unknown
 * where a rule NIQL does not model can match (inverted, a goto, suppress_ifgroup, an attribute it
 * does not know), the main table's subnet route may be suppressed, more than PIN_TABLES tables
 * are reached, or a dump fails. An address in the walk's terms: a, net and mask in network order,
 * len the subnet's prefix length. */
static void
pin_walk_rules(pin_walk *w, uint32_t a, const topo_route *mr, int nmr) {
    rule4_list list = {NULL, 0, 0};
    int r = rule4_dump(&list);
    /* The tables a matching rule names, other than local and main: their routes, one dump. */
    for (int k = 0; !r && k < list.n; ++k) {
        const rule4 *x = &list.r[k];
        if (x->action == RULE4_TO_TBL && x->table != 255 && x->table != RTNL_TABLE_MAIN &&
            pin_rule_meets(x, a, w->net, w->len) && !pin_walk_has(w, x->table)) {
            if (w->nt == PIN_TABLES) {
                r = -E2BIG;
                break;
            }
            w->table[w->nt++] = x->table;
        }
    }
    if (!r && w->nt) {
        if (!route4_dump_wanted(w->root)) {
            r = -ENOENT; /* a test tree without the route dump's stand-in: the tables are unread */
        } else {
            int (*stand_in)(const void *, size_t, void *, size_t, void *) = NULL;
            void *sa = NULL;
#if NIQL_TEST_HOOKS
            stand_in = g_rtnl_dump_fn;
            sa = g_rtnl_dump_arg;
#endif
            r = rtnl4_dump(RTNL_GETROUTE, RTNL_NEWROUTE, pin_rt_msg, w, stand_in, sa);
        }
    }
    w->nt = 0; /* now the tables the walk reaches, in its order (a table once per rule) */
    for (int k = 0; !r && k < list.n; ++k) {
        const rule4 *x = &list.r[k];
        if (x->inverted) {
            r = -EOPNOTSUPP; /* "not": it matches what its selectors do not */
            break;
        }
        const int m = pin_rule_meets(x, a, w->net, w->len);
        if (!m || x->action == RULE4_NOP || (x->action == RULE4_TO_TBL && x->table == 255)) {
            continue; /* local holds no asker's route */
        }
        if (x->unknown) {
            r = -EOPNOTSUPP;
        } else if (x->action == RULE4_TO_TBL && x->table == RTNL_TABLE_MAIN) {
            if (x->sp >= w->len) {
                r = -EOPNOTSUPP; /* the subnet's own route suppressed: gate d reads main whole */
            } else {
                w->main = 1;
                if (m == 1 && pin_covers(w, RTNL_TABLE_MAIN, x->sp, mr, nmr)) {
                    break;
                }
            }
        } else if (x->action == RULE4_TO_TBL) {
            if (w->nt == PIN_TABLES) {
                r = -E2BIG;
            } else {
                w->table[w->nt] = x->table;
                w->sp[w->nt++] = x->sp;
                if (m == 1 && pin_covers(w, x->table, x->sp, mr, nmr)) {
                    break;
                }
            }
        } else if (x->action >= RULE4_BLACKHOLE && x->action <= RULE4_PROHIBIT) {
            if (m == 1) {
                break; /* every lookup fails here: the filters refuse every asker */
            }
        } else {
            r = -EOPNOTSUPP; /* a goto, or an action NIQL does not know */
        }
    }
    free(list.r);
    if (r) {
        w->unknown = 1;
        w->err = r;
    }
}

/* 1 where table t (sp: its rule's suppress_prefixlength) can send some asker in the subnet by the
 * netdev of index dev: the route covering the subnet that its lookups take (pin_tbest, not
 * suppressed) or a narrower route inside it, a next hop of either by dev. rc8.34.8: a throw route
 * that wins the covering match sends none by dev (its askers go on to the next rule, judged
 * there), though a unicast route of its length and metric still counts; rc8.34.7 took the longest
 * covering route that was no throw route in its place, a shorter one the throw route hides. */
static int
pin_tvia(const pin_walk *w, uint32_t t, int sp, long dev) {
    int best = pin_tbest(w, t);
    if (best >= 0 && (int)w->r[best].len <= sp) {
        best = -1;
    }
    for (int k = 0; k < w->nr; ++k) {
        const route4_rt *x = &w->r[k];
        if (x->table != t || x->type != RTNL_UNICAST || (int)x->len <= sp) {
            continue;
        }
        const int counts = x->len > w->len ||
            (best >= 0 && x->len == w->r[best].len && x->prio == w->r[best].prio);
        for (int h = 0; counts && h < x->nh; ++h) {
            if ((long)x->ifx[h] == dev) {
                return 1;
            }
        }
    }
    return 0;
}

static pin_walk *
pin_walk_new(const char *root,
             uint32_t a,
             uint32_t net,
             uint32_t mask,
             int len,
             const topo_route *mr,
             int nmr,
             int *unknown) {
    *unknown = 0;
    if (!rule4_dump_wanted(root)) {
        return NULL; /* the main table alone, as before rc8.34.7 (a test tree without the stand-in)
                      */
    }
    pin_walk *w = calloc(1, sizeof *w);
    if (!w) {
        *unknown = 1;
        return NULL;
    }
    w->root = root;
    w->net = net;
    w->mask = mask;
    w->len = len;
    pin_walk_rules(w, a, mr, nmr);
    return w;
}

static void
pin_walk_free(pin_walk *w) {
    if (w) {
        free(w->r);
        free(w);
    }
}

/* Gate d's route condition for port o, a the netdev that answers for it (o, or its master): 1 every
 * table the lookups reach sends the card's askers away from a and o, 0 one can send some by them,
 * -1 unknown (the walk, or a netdev's index, could not be read). The main table as before
 * rc8.34.7: its first route for the subnet (first) leaves by neither, nor does a narrower route or
 * another next hop of the first (pin_route_via). w NULL (unknown 0): the main table alone.
 * rc8.34.8: a throw route first (pr->pass) sends none of its askers by a port: they go on to the
 * walk's later tables, so with a walk only the narrower routes count (without one, unknown: 0). */
static int
pin_routes_away(const pin_walk *w,
                int unknown,
                const char *root,
                const pin_routes *pr,
                const char *first,
                const char *a,
                const char *o) {
    const int main_away = (first ? strcmp(first, a) != 0 : w && pr && pr->pass) &&
        !pin_route_via(pr, a) && !pin_route_via(pr, o);
    if (unknown || (w && w->unknown)) {
        return -1;
    }
    if (!w) {
        return main_away;
    }
    if (w->main && !main_away) {
        return 0;
    }
    if (!w->nt) {
        return 1;
    }
    const long ai = niqlr_sys_netdev_index(root, a),
               oi = a == o ? ai : niqlr_sys_netdev_index(root, o);
    if (ai <= 0 || oi <= 0) {
        return -1;
    }
    for (int k = 0; k < w->nt; ++k) {
        if (pin_tvia(w, w->table[k], w->sp[k], ai) || pin_tvia(w, w->table[k], w->sp[k], oi)) {
            return 0;
        }
    }
    return 1;
}

/* 1 where netdev a is in no VRF (no master, or a master of another kind), 0 in one (its master's
 * IFLA_INFO_KIND is vrf), -1 unknown (the master link or its kind cannot be read). A port in a VRF
 * looks the route to an asker up in its VRF's table (the l3mdev rule), which gate d does not read
 * (rc8.34.7: its filters prove nothing there). */
static int
pin_vrf_free(const char *root, const char *a) {
    char path[PATH_MAX], target[PATH_MAX], kind[32];
    if (snprintf(path, sizeof path, "%s/sys/class/net/%s/master", root ? root : "", a) >=
        (int)sizeof path) {
        return -1;
    }
    const ssize_t len = sys_readlink(path, target, sizeof target - 1);
    if (len <= 0) {
        return len < 0 && errno != ENOENT ? -1 : 1;
    }
    target[len] = 0;
    const char *base = strrchr(target, '/');
    base = base ? base + 1 : target;
    return link_kind(base, kind, sizeof kind) < 0 ? -1 : strcmp(kind, "vrf") ? 1 : 0;
}

static int
route6_query(const char *root,
             const uint8_t addr[16],
             uint32_t rflags,
             void (*fn)(void *arg, const char *ifn),
             void *arg,
             int *asked,
             route6_note *note);

static int
route6_ask(const char *root,
           const uint8_t addr[16],
           void (*fn)(void *arg, const char *ifn),
           void *arg,
           int *asked,
           route6_note *note) {
    *asked = 0;
    int fake = 0;
#if NIQL_TEST_HOOKS
    fake = g_rtnl_fn != NULL;
#endif
    if (!fake && root && root[0]) {
        int err = 0;
        char *text = read_all_err(root, "/niql-routes6", 65536, &err);
        if (!text) {
            return -(err ? err : ENOENT);
        }
        *asked = 1;
        int best = -1, r = -ENETUNREACH;
        char dev[IFNAMSIZ + 1] = "";
        char *save = NULL;
        for (char *line = strtok_r(text, "\n", &save); line; line = strtok_r(NULL, "\n", &save)) {
            char pfx[64], d[IFNAMSIZ + 1];
            int len = -1;
            uint8_t a[16];
            if (sscanf(line, "%63[^/]/%d %16s", pfx, &len, d) != 3 || len < 0 || len > 128 ||
                len <= best || inet_pton(AF_INET6, pfx, a) != 1 || !prefix6_has(a, len, addr)) {
                continue;
            }
            best = len;
            if (!strcmp(d, "local") || !strcmp(d, "lo")) {
                r = 0;
            } else if (strlen(d) < IFNAMSIZ) {
                memcpy(dev, d, strlen(d) + 1);
                r = 1;
            } else {
                r = -ENAMETOOLONG;
            }
        }
        free(text);
        if (r == 1) {
            fn(arg, dev);
        }
        return r;
    }
    return route6_query(root, addr, RTNL_F_FIB_MATCH, fn, arg, asked, note);
}

/* route6_ask's question to the kernel (or the test's stand-in): RTM_GETROUTE for addr with rflags
 * (RTM_F_FIB_MATCH, or 0 for the plain query), its answer read as route6_ask says. rc8.34's
 * re-review (entry 64): a route naming only its nexthop object is resolved with
 * RTM_GETNEXTHOP (route6_nexthop), a group's every member; where that lookup fails, the plain
 * query's next hop stands in, never "the scan cannot say": the log says so, and so does the scan's
 * output (entries 64's reason and 76): note (NULL none), before fn hears of that next hop. */
static int
route6_query(const char *root,
             const uint8_t addr[16],
             uint32_t rflags,
             void (*fn)(void *arg, const char *ifn),
             void *arg,
             int *asked,
             route6_note *note) {
    *asked = 0;
    rtnl_req req;
    memset(&req, 0, sizeof req);
    req.h.nlmsg_type = RTNL_GETROUTE;
    req.h.nlmsg_flags = NLM_F_REQUEST;
    req.h.nlmsg_seq = 1;
    req.r.family = AF_INET6;
    req.r.dst_len = 128;
    req.r.flags = rflags;
    size_t off = 0;
    const int pr = rtnl_put(req.attrs, sizeof req.attrs, &off, RTNL_A_DST, addr, 16);
    if (pr < 0) {
        return pr;
    }
    const size_t len = offsetof(rtnl_req, attrs) + off;
    req.h.nlmsg_len = (uint32_t)len;

    union { /* h: the alignment of the messages in b */
        struct nlmsghdr h;
        uint8_t b[4096];
    } reply;

    const ssize_t n = rtnl_ask(&req, len, reply.b, sizeof reply.b);
    if (n < 0) {
        return (int)n;
    }
    int left = (int)n;
    for (const struct nlmsghdr *h = (const struct nlmsghdr *)(const void *)reply.b;
         NLMSG_OK(h, left);
         h = NLMSG_NEXT(h, left)) {
        if (h->nlmsg_seq != 1) {
            continue;
        }
        if (h->nlmsg_type == NLMSG_ERROR) {
            const struct nlmsgerr *e = NLMSG_DATA(h);
            if (h->nlmsg_len < NLMSG_LENGTH(sizeof *e) || e->error >= 0) {
                return -EPROTO;
            }
            *asked = 1;
            return e->error;
        }
        if (h->nlmsg_type != RTNL_NEWROUTE ||
            h->nlmsg_len < NLMSG_LENGTH(NLMSG_ALIGN(sizeof(rtnl_rtmsg)))) {
            continue;
        }
        rtnl_rtmsg rm;
        memcpy(&rm, NLMSG_DATA(h), sizeof rm);
        if (rm.type == 2) { /* RTN_LOCAL */
            *asked = 1;
            return 0;
        }
        const uint8_t *p = (const uint8_t *)NLMSG_DATA(h) + NLMSG_ALIGN(sizeof(rtnl_rtmsg));
        size_t rest = h->nlmsg_len - NLMSG_LENGTH(NLMSG_ALIGN(sizeof(rtnl_rtmsg)));
        uint32_t ifx[ROUTE6_HOPS], nhid = 0;
        int nh = 0, over = 0;
        while (rest >= (size_t)NLA_HDRLEN) {
            struct nlattr a;
            memcpy(&a, p, sizeof a);
            if (a.nla_len < NLA_HDRLEN || a.nla_len > rest) {
                return -EPROTO; /* an answer that cannot be read: not asked */
            }
            const int type = a.nla_type & NLA_TYPE_MASK;
            const uint8_t *q = p + NLA_HDRLEN;
            size_t qr = a.nla_len - NLA_HDRLEN;
            if (type == RTNL_A_OIF && qr == 4) {
                uint32_t x;
                memcpy(&x, q, 4);
                if (x) {
                    route6_hop(x, ifx, &nh, &over);
                }
            } else if (type == RTNL_A_NH_ID && qr == 4) {
                memcpy(&nhid, q, 4);
            } else if (type == RTNL_A_MULTIPATH && rtnl_hops(q, qr, ifx, &nh, &over) < 0) {
                return -EPROTO; /* rc8.34.4: the next hops' reader, shared with route4_msg */
            }
            const size_t step = NLA_ALIGN(a.nla_len);
            if (step >= rest) {
                break;
            }
            p += step;
            rest -= step;
        }
        *asked = 1;
        if (!nh && !over && nhid) {
            const int nr =
                (rflags & RTNL_F_FIB_MATCH) ? route6_nexthop(nhid, 0, ifx, &nh, &over) : -ENODEV;
            if (nr < 0 && (rflags & RTNL_F_FIB_MATCH)) {
                char a6[INET6_ADDRSTRLEN] = "?";
                inet_ntop(AF_INET6, addr, a6, sizeof a6);
                /* rc8.34's re-review (entry 79): the note as it was, for a plain query that cannot
                 * be asked or read either: /proc's longest match then stands in, and says so */
                char was[256];
                const size_t wl = note && note->text ? strnlen(note->text, note->cap) : 0;
                const int keep = note && note->text && wl < sizeof was;
                if (keep) {
                    memcpy(was, note->text, wl + 1);
                }
                if (note) {
                    note->id = nhid;
                    note->err = nr;
                    char nb[64];
                    const int nl = snprintf(nb,
                                            sizeof nb,
                                            ROUTE6_PLAIN "%u: %s)",
                                            (unsigned)nhid,
                                            niqlr_errno_name(nr));
                    if (note->text && nl > 0 && (size_t)nl < note->cap) {
                        size_t have = wl;
                        if (have + (size_t)nl >= note->cap) {
                            /* the server text gives way, never the reason (76 + 57 fit today) */
                            have = note->cap - 1 - (size_t)nl;
                        }
                        memcpy(note->text + have, nb, (size_t)nl + 1);
                    }
                }
                const int pr = route6_query(root, addr, 0, fn, arg, asked, NULL);
                if (pr < 0 && !*asked && note) {
                    note->id = 0;
                    note->err = 0;
                    if (keep) {
                        memcpy(note->text, was, wl + 1);
                    }
                }
                /* rc8.34's re-review (entry 76): an object read whole that names no device (a
                 * blackhole) is no read failure; entry 90: logged once the plain query's outcome
                 * is known, naming what stood in */
                /* entry 97: each outcome says what it is */
                char then[160];
                if (pr > 0) {
                    snprintf(then,
                             sizeof then,
                             "the plain route query's next hop stands in, the group's other "
                             "members (if any) unmarked");
                } else if (pr == 0) {
                    snprintf(then,
                             sizeof then,
                             "the plain route query found the address this host's own (local, or "
                             "out by lo), so nothing is marked");
                } else if (*asked && pr == -ENETUNREACH) {
                    snprintf(then, sizeof then, "the plain route query found no route either");
                } else if (*asked) {
                    snprintf(then,
                             sizeof then,
                             "the plain route query's answer could not be used either (%s)",
                             niqlr_errno_name(pr));
                } else {
                    snprintf(then,
                             sizeof then,
                             "the plain route query could not be asked either, so "
                             "/proc/net/ipv6_route's longest match stands in where it has one");
                }
                niql__log(NIQL_LOG_WARN,
                          "niql_remote: storage scan: the route to %s names nexthop object %u, "
                          "which %s%s%s: %s",
                          a6,
                          (unsigned)nhid,
                          nr == -ENODEV ? "names no device" : "could not be read (",
                          nr == -ENODEV ? "" : niqlr_errno_name(nr),
                          nr == -ENODEV ? "" : ")",
                          then);
                return pr;
            }
        }
        if (over) {
            return -E2BIG;
        }
        if (!nh) {
            return -ENODEV; /* a route the scan cannot place on a netdev */
        }
        char names[ROUTE6_HOPS][IFNAMSIZ];
        for (int k = 0; k < nh; ++k) {
            if (niqlr_sys_netdev_by_index(root, (long)ifx[k], names[k], sizeof names[k]) < 0) {
                return -ENODEV; /* a next hop the scan cannot place on a netdev */
            }
        }
        if (nh == 1 && !strcmp(names[0], "lo")) {
            return 0; /* out by lo: this host's own address */
        }
        for (int k = 0; k < nh; ++k) {
            fn(arg, names[k]);
        }
        return nh;
    }
    return -EPROTO;
}

int
niqlr_sys_route_any(uint32_t dst, int oif, uint32_t from, uint32_t *src, int *out_oif) {
    if (out_oif) {
        *out_oif = 0;
    }
    int (*fake)(const void *, size_t, void *, size_t, void *) = NULL;
    void *fake_arg = NULL;
#if NIQL_TEST_HOOKS
    fake = g_rtnl_fn;
    fake_arg = g_rtnl_arg;
#endif
    int fd = -1;
    if (!fake) {
        fd = socket(AF_NETLINK, SOCK_RAW | SOCK_CLOEXEC, NETLINK_ROUTE);
        if (fd < 0) {
            return -errno;
        }
    }
    rtnl_req req;
    size_t off;
    const uint32_t ifx = (uint32_t)oif;
    int r = rtnl_route_req(&req, dst, &off);
    if (r == 0 && from) { /* rc8.32 (#21362 I2): a bound source, as niqlr_sys_route_tcp asks */
        req.r.src_len = 32;
        r = rtnl_put(req.attrs, sizeof req.attrs, &off, RTNL_A_SRC, &from, 4);
    }
    if (r == 0 && oif > 0) { /* a pinned end: output lookups have long honored RTA_OIF */
        r = rtnl_put(req.attrs, sizeof req.attrs, &off, RTNL_A_OIF, &ifx, 4);
    }
    if (r < 0) {
        if (fd >= 0) {
            close(fd);
        }
        return r;
    }
    return rtnl_exchange(fd, fake, fake_arg, &req, off, from, src, out_oif);
}

/* rc8.34.5 (fabric ports, piece 3): the kernel's exact-match route (RTM_F_FIB_MATCH, as UCX asks
 * it) from src out of netdev oif to dst: a lookup that takes only next hops through oif, so a
 * default route on another netdev never answers it. A unicast route, not a default one, with a
 * next hop through oif proves dst is reached through that port by a route of its own (a rail's
 * /31 neighbour, a plane's /16 via the leaf). 0 for such a route; -ENETUNREACH for none (the
 * kernel's EHOSTUNREACH or ENETUNREACH: no route through oif; a default route; another type; a
 * route naming no next hop through oif); or the -errno it could not be asked or read with. *len:
 * the matched route's prefix length, -1 none. Before Linux 4.13 the kernel ignores the flag and
 * names its cached route, whose prefix length is always 32: the check then proves only a route
 * through oif. */
int
niqlr_sys_route_own(uint32_t src, int oif, uint32_t dst, int *len) {
    *len = -1;
    if (oif <= 0) {
        return -EINVAL;
    }
    rtnl_req req;
    size_t off;
    const uint32_t ifx = (uint32_t)oif;
    int r = rtnl_route_req(&req, dst, &off);
    req.r.flags = RTNL_F_FIB_MATCH;
    if (r == 0 && src) { /* its source rules (ip rule from) choose the table, as for the QP's */
        req.r.src_len = 32;
        r = rtnl_put(req.attrs, sizeof req.attrs, &off, RTNL_A_SRC, &src, 4);
    }
    if (r == 0) {
        r = rtnl_put(req.attrs, sizeof req.attrs, &off, RTNL_A_OIF, &ifx, 4);
    }
    if (r < 0) {
        return r;
    }
    const size_t rl = offsetof(rtnl_req, attrs) + off;
    req.h.nlmsg_len = (uint32_t)rl;

    union { /* h: the alignment of the messages in b */
        struct nlmsghdr h;
        uint8_t b[4096];
    } reply;

    const ssize_t n = rtnl_ask(&req, rl, reply.b, sizeof reply.b);
    if (n < 0) {
        return (int)n;
    }
    int left = (int)n;
    for (const struct nlmsghdr *h = (const struct nlmsghdr *)(const void *)reply.b;
         NLMSG_OK(h, left);
         h = NLMSG_NEXT(h, left)) {
        if (h->nlmsg_seq != 1) {
            continue;
        }
        if (h->nlmsg_type == NLMSG_ERROR) {
            const struct nlmsgerr *e = NLMSG_DATA(h);
            if (h->nlmsg_len < NLMSG_LENGTH(sizeof *e) || e->error >= 0) {
                return -EPROTO;
            }
            return e->error == -EHOSTUNREACH ? -ENETUNREACH : e->error;
        }
        if (h->nlmsg_type != RTNL_NEWROUTE ||
            h->nlmsg_len < NLMSG_LENGTH(NLMSG_ALIGN(sizeof(rtnl_rtmsg)))) {
            continue;
        }
        rtnl_rtmsg rm;
        memcpy(&rm, NLMSG_DATA(h), sizeof rm);
        const uint8_t *p = (const uint8_t *)NLMSG_DATA(h) + NLMSG_ALIGN(sizeof(rtnl_rtmsg));
        size_t rest = h->nlmsg_len - NLMSG_LENGTH(NLMSG_ALIGN(sizeof(rtnl_rtmsg)));
        uint32_t hops[ROUTE6_HOPS], nhid = 0;
        int nh = 0, over = 0;
        while (rest >= (size_t)NLA_HDRLEN) {
            struct nlattr a;
            memcpy(&a, p, sizeof a);
            if (a.nla_len < NLA_HDRLEN || a.nla_len > rest) {
                return -EPROTO;
            }
            const int type = a.nla_type & NLA_TYPE_MASK;
            const uint8_t *q = p + NLA_HDRLEN;
            const size_t qr = a.nla_len - NLA_HDRLEN;
            if (type == RTNL_A_OIF && qr == 4) {
                uint32_t x;
                memcpy(&x, q, 4);
                if (x) {
                    route6_hop(x, hops, &nh, &over);
                }
            } else if (type == RTNL_A_NH_ID && qr == 4) {
                memcpy(&nhid, q, 4);
            } else if (type == RTNL_A_MULTIPATH && rtnl_hops(q, qr, hops, &nh, &over) < 0) {
                return -EPROTO;
            }
            const size_t step = NLA_ALIGN(a.nla_len);
            if (step >= rest) {
                break;
            }
            p += step;
            rest -= step;
        }
        if (!nh && !over && nhid) {
            const int nr = route6_nexthop(nhid, 0, hops, &nh, &over);
            if (nr < 0 && nr != -ENODEV) {
                return nr;
            }
        }
        *len = rm.dst_len;
        int through = 0;
        for (int k = 0; k < nh && !through; ++k) {
            through = hops[k] == ifx;
        }
        return rm.type == RTNL_UNICAST && rm.dst_len > 0 && through ? 0 : -ENETUNREACH;
    }
    return -EPROTO;
}

/* A netdev's kind (IFLA_INFO_KIND: "vrf", "bond", "team", "openvswitch"; "" for a device with
 * none, a physical port), from the kernel: RTM_GETLINK by name (IFLA_IFNAME), its answer's
 * IFLA_LINKINFO. With the test's stand-in for link requests (niql_test_set_rtnl_link) when one is
 * set (rc8.34's re-review, entry 50: before, the route queries' stand-in, niql_test_set_rtnl,
 * answered it). 0, or -errno (the kernel's: -ENODEV for no such netdev; -EPROTO no answer). */
#define RTNL_NEWLINK 16
#define RTNL_GETLINK 18

enum { RTNL_IFLA_IFNAME = 3, RTNL_IFLA_LINKINFO = 18, RTNL_IFLA_INFO_KIND = 1 };

typedef struct rtnl_ifinfo { /* struct ifinfomsg */
    uint8_t family, pad;
    uint16_t type;
    int32_t index;
    uint32_t flags, change;
} rtnl_ifinfo;

/* The kind inside an IFLA_LINKINFO's nested attributes, "" none. */
static void
link_kind_of(const uint8_t *p, size_t rest, char *kind, size_t cap) {
    while (rest >= NLA_HDRLEN) {
        struct nlattr a;
        memcpy(&a, p, sizeof a);
        if (a.nla_len < NLA_HDRLEN || a.nla_len > rest) {
            return;
        }
        if ((a.nla_type & NLA_TYPE_MASK) == RTNL_IFLA_INFO_KIND) {
            const size_t n = strnlen((const char *)p + NLA_HDRLEN, a.nla_len - NLA_HDRLEN);
            if (n < cap) {
                memcpy(kind, p + NLA_HDRLEN, n);
                kind[n] = 0;
            }
            return;
        }
        const size_t step = NLA_ALIGN(a.nla_len);
        if (step >= rest) {
            return;
        }
        p += step;
        rest -= step;
    }
}

static int
link_kind(const char *netdev, char *kind, size_t cap) {
    kind[0] = 0;
    const size_t nl = strlen(netdev);
    if (!nl || nl >= IFNAMSIZ || !cap) {
        return -EINVAL;
    }

    union {
        struct nlmsghdr h;
        uint8_t b[NLMSG_HDRLEN + NLMSG_ALIGN(sizeof(rtnl_ifinfo)) + NLA_HDRLEN + IFNAMSIZ + 4];
    } req;

    memset(&req, 0, sizeof req);
    req.h.nlmsg_type = RTNL_GETLINK;
    req.h.nlmsg_flags = NLM_F_REQUEST;
    req.h.nlmsg_seq = 2;
    uint8_t *attrs = req.b + NLMSG_HDRLEN + NLMSG_ALIGN(sizeof(rtnl_ifinfo));
    size_t off = 0;
    const size_t acap = sizeof req.b - (size_t)(attrs - req.b);
    if (rtnl_put(attrs, acap, &off, RTNL_IFLA_IFNAME, netdev, nl + 1) < 0) {
        return -ENOSPC;
    }
    const size_t len = (size_t)(attrs - req.b) + off;
    req.h.nlmsg_len = (uint32_t)len;
    const size_t rcap = 32768; /* one link's answer, its statistics included */
    uint8_t *reply = malloc(rcap);
    if (!reply) {
        return -ENOMEM;
    }
    ssize_t n;
    int (*fake)(const void *, size_t, void *, size_t, void *) = NULL;
    void *fake_arg = NULL;
#if NIQL_TEST_HOOKS
    fake = g_rtnl_link_fn;
    fake_arg = g_rtnl_link_arg;
#endif
    if (fake) {
        n = fake(&req, len, reply, rcap, fake_arg);
    } else {
        const int fd = socket(AF_NETLINK, SOCK_RAW | SOCK_CLOEXEC, NETLINK_ROUTE);
        if (fd < 0) {
            free(reply);
            return -errno;
        }
        struct sockaddr_nl to = {.nl_family = AF_NETLINK}, peer;
        memset(&peer, 0, sizeof peer);
        socklen_t fl = sizeof peer;
        if (sendto(fd, &req, len, 0, (const struct sockaddr *)&to, sizeof to) < 0) {
            n = -errno;
        } else {
            /* The kernel answers a link request before sendto returns. */
            do {
                n = recvfrom(fd, reply, rcap, MSG_DONTWAIT, (struct sockaddr *)&peer, &fl);
            } while (n < 0 && errno == EINTR);
            n = n < 0 ? -errno : peer.nl_pid != 0 ? -EPROTO : n;
        }
        close(fd);
    }
    int r = n < 0 ? (int)n : -EPROTO;
    int left = n < 0 ? 0 : (int)n;
    for (const struct nlmsghdr *h = (const struct nlmsghdr *)(const void *)reply;
         r == -EPROTO && NLMSG_OK(h, left);
         h = NLMSG_NEXT(h, left)) {
        if (h->nlmsg_seq != 2) {
            continue;
        }
        if (h->nlmsg_type == NLMSG_ERROR) {
            const struct nlmsgerr *e = NLMSG_DATA(h);
            r = h->nlmsg_len >= NLMSG_LENGTH(sizeof *e) && e->error < 0 ? e->error : -EPROTO;
            break;
        }
        if (h->nlmsg_type != RTNL_NEWLINK ||
            h->nlmsg_len < NLMSG_LENGTH(NLMSG_ALIGN(sizeof(rtnl_ifinfo)))) {
            continue;
        }
        const uint8_t *p = (const uint8_t *)NLMSG_DATA(h) + NLMSG_ALIGN(sizeof(rtnl_ifinfo));
        size_t rest = h->nlmsg_len - NLMSG_LENGTH(NLMSG_ALIGN(sizeof(rtnl_ifinfo)));
        while (rest >= NLA_HDRLEN) {
            struct nlattr a;
            memcpy(&a, p, sizeof a);
            if (a.nla_len < NLA_HDRLEN || a.nla_len > rest) {
                break;
            }
            if ((a.nla_type & NLA_TYPE_MASK) == RTNL_IFLA_LINKINFO) {
                link_kind_of(p + NLA_HDRLEN, a.nla_len - NLA_HDRLEN, kind, cap);
                break;
            }
            const size_t step = NLA_ALIGN(a.nla_len);
            if (step >= rest) {
                break;
            }
            p += step;
            rest -= step;
        }
        r = 0;
    }
    free(reply);
    return r;
}

#else /* Darwin test backend: no RDMA, no sysfs. */

/* No rtnetlink here: the UDP query's answer stands (niql_remote_egress_tcp returns 1). */
int
niqlr_sys_route_tcp(uint32_t dst,
                    uint16_t port,
                    int oif,
                    uint32_t from,
                    uint32_t *src,
                    int *out_oif) {
    (void)dst, (void)port, (void)oif, (void)from, (void)src;
    if (out_oif) {
        *out_oif = 0;
    }
    return 1;
}

/* Nor a plain one: niql_remote_egress_route answers with the UDP query's source and no device. */
int
niqlr_sys_route_any(uint32_t dst, int oif, uint32_t from, uint32_t *src, int *out_oif) {
    (void)dst, (void)oif, (void)from, (void)src;
    if (out_oif) {
        *out_oif = 0;
    }
    return 1;
}

/* No policy rules here, so none selects by source port. */
int
niqlr_sys_sport_ruled(void) {
    return 0;
}

/* Nor an exact-match one: no route of its own is proven (tier 3 is Linux only, as the topology). */
int
niqlr_sys_route_own(uint32_t src, int oif, uint32_t dst, int *len) {
    (void)src, (void)oif, (void)dst;
    *len = -1;
    return -ENOTSUP;
}

#if NIQL_TEST_HOOKS
void
niql_test_set_rtnl(int (*fn)(const void *req, size_t len, void *reply, size_t cap, void *arg),
                   void *arg,
                   int attrs) {
    (void)fn, (void)arg, (void)attrs;
}

void
niql_test_set_rtnl_link(int (*fn)(const void *req, size_t len, void *reply, size_t cap, void *arg),
                        void *arg) {
    (void)fn, (void)arg;
}

void
niql_test_set_rtnl_dump(int (*fn)(const void *req, size_t len, void *reply, size_t cap, void *arg),
                        void *arg) {
    (void)fn, (void)arg;
}

void
niql_test_set_rule_dump(int (*fn)(const void *req, size_t len, void *reply, size_t cap, void *arg),
                        void *arg) {
    (void)fn, (void)arg;
}

/* No sysfs listings here. */
void
niql_test_set_readdir_fail(const char *path_has, int after, int err) {
    (void)path_has, (void)after, (void)err;
}

void
niql_test_set_read_fail(const char *path_has, int err) {
    (void)path_has, (void)err;
}

void
niql_test_set_read_fail_n(const char *path_has, int err, int n) {
    (void)path_has, (void)err, (void)n;
}

int
niql_test_read_count(const char *path_has) {
    (void)path_has;
    return 0;
}

void
niql_test_set_readdir_fail_n(const char *path_has, int err, int n) {
    (void)path_has, (void)err, (void)n;
}

void
niql_test_set_link_fail(const char *path_has, int err, int n) {
    (void)path_has, (void)err, (void)n;
}

void
niql_test_set_addr_lookup_fail(int err) {
    (void)err;
}

void
niql_test_set_gpu_list_start(size_t n) {
    (void)n;
}
#endif

int
niqlr_sys_path_check(const char *root, uint32_t ip, uint32_t rule, niql_remote_path *out) {
    (void)root, (void)ip, (void)rule, (void)out;
    return -ENOTSUP;
}

int
niqlr_sys_netdev_check(const char *root, const char *name, uint32_t rule, niql_remote_path *out) {
    (void)root, (void)name, (void)rule, (void)out;
    return -ENOTSUP;
}

#if NIQL_TEST_HOOKS
int
niql_test_rdma_res(const char *root, char *buf, size_t cap) {
    (void)root, (void)buf, (void)cap;
    return -ENOTSUP;
}
#endif

int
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
                   int *nomem) {
    (void)root, (void)gpu_pci, (void)local_ip, (void)devices, (void)job_devices;
    if (scan_err) {
        *scan_err = 0;
    }
    if (nomem) {
        *nomem = 0;
    }
    if (scan_tier) {
        memset(scan_tier, 0, NIQL_REMOTE_TOPO_CARDS);
    }
    uint32_t size = t->size;
    memset(t, 0, sizeof *t);
    t->size = size;
    t->numa = numa;
    t->gpu = t->choice = -1;
    t->why = NIQL_REMOTE_X_NO_CARD;
    t->rule = rule;
    return 0;
}

int
niqlr_sys_addr_master(const char *root,
                      int family,
                      const uint8_t addr[16],
                      char *ifname,
                      size_t ifcap,
                      char *master,
                      size_t mcap) {
    (void)root, (void)family, (void)addr, (void)ifname, (void)ifcap, (void)master, (void)mcap;
    return -ENOTSUP;
}

int
niqlr_sys_card_vrf(const char *root,
                   const char *dev,
                   int port,
                   const uint8_t addr[16],
                   char *ifname,
                   size_t ifcap,
                   char *master,
                   size_t mcap) {
    (void)root, (void)dev, (void)port, (void)addr, (void)ifname, (void)ifcap, (void)master;
    (void)mcap;
    return -ENOTSUP;
}

int
niqlr_sys_nonlocal_bind(const char *root, int family) {
    (void)root, (void)family;
    return -1;
}

int
niqlr_sys_cpu_numa(const char *root, int cpu) {
    return -1;
}

int
niqlr_sys_dev_numa(const char *root, const char *dev) {
    return -1;
}

int
niqlr_sys_devices(const char *root, char (**out)[64]) {
    (void)root;
    *out = NULL;
    return 0;
}

int
niqlr_sys_ports(const char *root, const char *dev) {
    return -ENOENT;
}

int
niqlr_sys_port_active(const char *root, const char *dev, int port, int *link) {
    *link = 0;
    return -ENOENT;
}

int
niqlr_sys_find_gid(const char *root, const char *dev, int port, const char *local_ip) {
    return -ENOENT;
}

int
niqlr_sys_vectors(const char *root, const char *dev, int *irq, int *cpu, int max) {
    return -ENOENT;
}

int
niqlr_sys_allowed_numa(const char *root) {
    return -1;
}

int
niqlr_sys_park_pick(const char *root,
                    const int *cpus,
                    int n,
                    int numa,
                    const uint64_t *allowed,
                    int words,
                    unsigned pid,
                    int *cpu) {
    return -ENOENT;
}

int
niqlr_sys_park_vector(const char *root, const int *cpus, int n, int numa, int *cpu) {
    return -ENOENT;
}

int
niqlr_sys_pinned_cpu(void) {
    return -1;
}

int
niqlr_sys_netdev_ipv4(const char *root,
                      const char *netdev,
                      char *ipv4,
                      size_t cap,
                      char *master,
                      size_t mcap) {
    if (ipv4 && cap) {
        ipv4[0] = 0;
    }
    if (master && mcap) {
        master[0] = 0;
    }
    return -ENOTSUP;
}

long
niqlr_sys_netdev_index(const char *root, const char *netdev) {
    (void)root, (void)netdev;
    return -1;
}

int
niqlr_sys_netdev_by_index(const char *root, long ifx, char *name, size_t cap) {
    (void)root, (void)ifx;
    if (name && cap) {
        name[0] = 0;
    }
    return -ENOTSUP;
}

int
niqlr_sys_port_netdev(const char *root, const char *netdev, int port, char *upper, size_t cap) {
    (void)root, (void)netdev, (void)port;
    if (upper && cap) {
        upper[0] = 0;
    }
    return 0;
}

int
niqlr_sys_card_netdevs(const char *root, const char *dev, char (*names)[32], int max) {
    (void)root, (void)dev, (void)names, (void)max;
    return -ENOTSUP;
}

void
niqlr_sys_pin_facts(const char *root, const char *netdev, const char *ipv4, niql_pair_pin *f) {
    (void)root, (void)netdev, (void)ipv4;
    f->holders = f->prefix_len = f->route_first = f->rp_filter = f->arp_ok = -1;
    f->route_dev[0] = f->arp_dev[0] = 0;
}

#if NIQL_TEST_HOOKS
/* rc8.34.4 (F10): as on Linux. */
static _Thread_local int g_random_fail, g_random_skip;

NIQL_API void
niql_test_set_random_fail(int err, int skip) {
    g_random_fail = err > 0 ? err : 0;
    g_random_skip = skip > 0 ? skip : 0;
}
#endif

int
niqlr_random(void *buf, size_t n) {
#if NIQL_TEST_HOOKS
    if (g_random_fail && g_random_skip-- == 0) {
        const int e = g_random_fail;
        g_random_fail = 0;
        return -e;
    }
#endif
    arc4random_buf(buf, n);
    return 0;
}

#endif

uint32_t
niqlr_sys_memlock_kib(void) {
    struct rlimit r;
    if (getrlimit(RLIMIT_MEMLOCK, &r) != 0) {
        return 0;
    }
    if (r.rlim_cur == RLIM_INFINITY) {
        return UINT32_MAX;
    }
    uint64_t k = (uint64_t)r.rlim_cur / 1024u;
    return k >= UINT32_MAX ? UINT32_MAX - 1 : (uint32_t)k;
}
