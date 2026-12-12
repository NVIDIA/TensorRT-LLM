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
#endif

int
niqlr_sys_read(const char *root, const char *path, char *buf, size_t cap) {
    char full[1024];
    if (snprintf(full, sizeof full, "%s%s", root ? root : "", path) >= (int)sizeof full) {
        return -ENAMETOOLONG;
    }
    int fd = open(full, O_RDONLY | O_CLOEXEC);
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
static _Thread_local int g_rdf_after, g_rdf_err;
static _Thread_local DIR *g_rdf_dir; /* the listing it fails, once opened */

NIQL_API void
niql_test_set_readdir_fail(const char *path_has, int after, int err) {
    g_rdf_dir = NULL;
    g_rdf_path[0] = 0;
    if (path_has && *path_has && after >= -1 && err > 0) {
        snprintf(g_rdf_path, sizeof g_rdf_path, "%s", path_has);
        g_rdf_after = after;
        g_rdf_err = err;
    }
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
    if (g_rdf_path[0] && g_rdf_after < 0 && strstr(path, g_rdf_path)) { /* the open fails, once */
        g_rdf_path[0] = 0;
        errno = g_rdf_err;
        return NULL;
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
    if (niqlr_sys_read(root, path, b, sizeof b) >= 0) {
        *link = !strcmp(b, "InfiniBand") ? 1 : !strcmp(b, "Ethernet") ? 2 : 0;
    }
    snprintf(path, sizeof path, "/sys/class/infiniband/%s/ports/%d/state", dev, port);
    int r = niqlr_sys_read(root, path, b, sizeof b);
    if (r < 0) {
        return r;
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
    for (int i = 0; i < 1024; ++i) {
        snprintf(path, sizeof path, "/sys/class/infiniband/%s/ports/%d/gids/%d", dev, port, i);
        int r = niqlr_sys_read(root, path, b, sizeof b);
        if (r == -ENOENT) {
            break;
        }
        if (r < 0) {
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
        snprintf(path,
                 sizeof path,
                 "/sys/class/infiniband/%s/ports/%d/gid_attrs/types/%d",
                 dev,
                 port,
                 i);
        if (niqlr_sys_read(root, path, b, sizeof b) < 0 || strcmp(b, "RoCE v2") != 0) {
            continue;
        }
        int v4 = !memcmp(g, "\0\0\0\0\0\0\0\0\0\0\xff\xff", 12);
        if (have_want ? !memcmp(g, want, 16) : v4) {
            return i;
        }
    }
    return -ENOENT;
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
    int top = 0, err = 0;
    struct dirent *e;
    while ((e = dir_next(d, &err)) != NULL) {
        if (!isdigit((unsigned char)e->d_name[0])) {
            continue;
        }
        int n = atoi(e->d_name);
        char act[256], aff[256];
        snprintf(path, sizeof path, "/sys/kernel/irq/%d/actions", n);
        if (niqlr_sys_read(root, path, act, sizeof act) < 0) {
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
    return err ? -err : top;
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

int
niqlr_random(void *buf, size_t n) {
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

int
niqlr_sys_addr_master(const char *root,
                      int family,
                      const uint8_t addr[16],
                      char *ifname,
                      size_t ifcap,
                      char *master,
                      size_t mcap) {
    struct ifaddrs *all;
    if (getifaddrs(&all) < 0) {
        return -errno;
    }
    char names[64][IFNAMSIZ];
    int n = 0;
    for (struct ifaddrs *i = all; i && n < 64; i = i->ifa_next) {
        if (!i->ifa_addr || !i->ifa_name || strlen(i->ifa_name) >= IFNAMSIZ) {
            continue;
        }
        const void *sa = i->ifa_addr;
        const void *a = NULL;
        size_t alen = 0;
        if (family == 4 && i->ifa_addr->sa_family == AF_INET) {
            a = &((const struct sockaddr_in *)sa)->sin_addr;
            alen = 4;
        } else if (family == 6 && i->ifa_addr->sa_family == AF_INET6) {
            a = &((const struct sockaddr_in6 *)sa)->sin6_addr;
            alen = 16;
        }
        if (!a || memcmp(a, addr, alen)) {
            continue;
        }
        int seen = 0;
        for (int k = 0; k < n && !seen; ++k) {
            seen = !strcmp(names[k], i->ifa_name);
        }
        if (!seen) {
            snprintf(names[n++], IFNAMSIZ, "%s", i->ifa_name);
        }
    }
    freeifaddrs(all);
    qsort(names, (size_t)n, IFNAMSIZ, cmp_ifname);
    for (int k = 0; k < n; ++k) {
        char path[1024], target[1024];
        if (snprintf(path, sizeof path, "%s/sys/class/net/%s/master", root ? root : "", names[k]) >=
            (int)sizeof path) {
            continue;
        }
        ssize_t len = readlink(path, target, sizeof target - 1);
        if (len <= 0) {
            continue;
        }
        target[len] = 0;
        const char *base = strrchr(target, '/');
        base = base ? base + 1 : target;
        if (!*base || strlen(base) >= mcap || strlen(names[k]) >= ifcap) {
            continue;
        }
        snprintf(ifname, ifcap, "%s", names[k]);
        snprintf(master, mcap, "%s", base);
        return 0;
    }
    return -ENOENT;
}

/* ------------------------------------------------------------ topology
 * GPUs and RDMA ports from sysfs, and the PCIe distance between them from their sysfs paths (the
 * chain of PCI functions from the root port down). See niql_remote_topology() for the rule. */
#define TOPO_DEPTH 16

typedef struct topo_pci {
    char root[32]; /* "pci0005:40", "" unknown */
    char chain[TOPO_DEPTH][32]; /* root port ... the function itself */
    int n;
} topo_pci;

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
 * /sys/devices/pci*. */
static void
topo_pci_of(const char *root, const char *rel, topo_pci *out) {
    memset(out, 0, sizeof *out);
    char path[1024], real[PATH_MAX], rootreal[PATH_MAX] = "";
    if (snprintf(path, sizeof path, "%s%s", root ? root : "", rel) >= (int)sizeof path ||
        !realpath(path, real)) {
        return;
    }
    if (root && *root && !realpath(root, rootreal)) {
        return;
    }
    size_t rl = strlen(rootreal);
    if (strncmp(real, rootreal, rl) != 0) {
        return;
    }
    const char *p = strstr(real + rl, "/sys/devices/pci");
    if (!p) {
        return;
    }
    p += strlen("/sys/devices/");
    const char *e = strchr(p, '/');
    size_t len = e ? (size_t)(e - p) : strlen(p);
    if (len >= sizeof out->root) {
        return;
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
    if (niqlr_sys_read(root, path, b, sizeof b) < 0) {
        return -1;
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
topo_gpus(const char *root, niql_remote_topo *t, topo_pci *pci) {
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
    for (int i = 0; i < n; ++i) {
        unsigned long vendor, cls;
        snprintf(path, sizeof path, "/sys/bus/pci/devices/%s/vendor", names[i]);
        if (read_hex(root, path, &vendor) < 0 || vendor != 0x10de) {
            continue;
        }
        snprintf(path, sizeof path, "/sys/bus/pci/devices/%s/class", names[i]);
        if (read_hex(root, path, &cls) < 0 || ((cls >> 8) != 0x0302 && (cls >> 8) != 0x0300)) {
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
        g->numa = read_int(root, path, &v) == 0 ? v : -1;
        g->card = -1;
        g->dist = NIQL_REMOTE_DIST_UNKNOWN;
        snprintf(path, sizeof path, "/sys/bus/pci/devices/%s", names[i]);
        topo_pci_of(root, path, &pci[t->ngpus]);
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
    char name[TOPO_NDS][32];
} topo_nds;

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
nds_has(const topo_nds *s, const char *name, size_t len) {
    for (int k = 0; k < s->n; ++k) {
        if (strlen(s->name[k]) == len && !strncmp(s->name[k], name, len)) {
            return 1;
        }
    }
    return 0;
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
is_l3_master(const char *root, const char *m);

/* One port's GIDs, every entry of its table: IB, GID 0; Ethernet, its RoCE v2 GIDs other than
 * link-local ones, each with its netdev and that netdev's VRF. Every non-zero GID's netdev (VLANs
 * included) joins the card's netdevs, and a usable GID's netdev in an L3 master is the card's VRF
 * evidence. Then the GID an endpoint uses: IB 0; Ethernet, the GID of local_ip, else the first IPv4
 * one, else the first IPv6 one, on a netdev; -1 none. gids[] reports the first usable GIDs, the
 * one an endpoint uses always among them (past the last slot, it takes that slot). */
static void
topo_gids(const char *root, niql_remote_card *c, const uint8_t *want, topo_nds *nds) {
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
        if (niqlr_sys_read(root, path, nd, sizeof nd) >= 0) {
            card_netdev(c, nds, nd, strnlen(nd, sizeof nd));
        }
        snprintf(path,
                 sizeof path,
                 "/sys/class/infiniband/%s/ports/%d/gid_attrs/types/%d",
                 c->device,
                 c->port,
                 i);
        int type = 1;
        if (niqlr_sys_read(root, path, b, sizeof b) >= 0 && !strcmp(b, "RoCE v2")) {
            type = 2;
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
            char link[1024], target[1024];
            if (snprintf(
                    link, sizeof link, "%s/sys/class/net/%s/master", root ? root : "", x.netdev) <
                (int)sizeof link) {
                ssize_t len = readlink(link, target, sizeof target - 1);
                if (len > 0) {
                    target[len] = 0;
                    const char *base = strrchr(target, '/');
                    base = base ? base + 1 : target;
                    size_t blen = strnlen(base, sizeof x.master);
                    if (blen < sizeof x.master && is_l3_master(root, base)) {
                        memcpy(x.master, base, blen + 1);
                        c->flags |= NIQL_REMOTE_CF_L3MASTER;
                    }
                }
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

/* ---------------------------------------------- the host's signals for the never rules */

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
    int fd = open(full, O_RDONLY | O_CLOEXEC);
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

typedef struct topo_route {
    char ifname[32];
    uint32_t dest, mask; /* as /proc/net/route prints them: network order in memory */
    int metric;
} topo_route;

/* The main table's text is read whole up to ROUTES_MAX bytes: its header and 8191 routes, in the
 * kernel's 128-byte lines. read_all is asked for one byte more, so a table of exactly ROUTES_MAX
 * reads whole and only a longer one is cut. A table not read whole leaves what a scan through it
 * did not mark unchecked, never clean. */
#define ROUTES_MAX (1u << 20)
#define ROUTES_LONG "the route table is longer than 1 MiB"
#define ROUTES_UNREAD "the route table could not be read"

/* The main table's IPv4 routes (/proc/net/route) into *out, one entry per line of its text (free
 * it), and the netdevs of its default routes. The count, or -ENOMEM. *why: NULL when the whole
 * table was read, else why not: ROUTES_LONG (the table goes on past ROUTES_MAX: the routes after
 * it are unread) or ROUTES_UNREAD (the file could not be read, so no route is known, not even a
 * default). */
static int
topo_routes(const char *root, topo_route **out, topo_nds *defaults, const char **why) {
    *out = NULL;
    *why = NULL;
    char *text = read_all(root, "/proc/net/route", ROUTES_MAX + 1);
    if (!text) {
        *why = ROUTES_UNREAD;
        return 0;
    }
    if (strlen(text) > ROUTES_MAX) { /* a byte past it: more follow, the last line cut */
        *why = ROUTES_LONG;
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
            n++;
        }
    }
    free(text);
    *out = r;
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
topo_defaults6(const char *root, topo_nds *defaults) {
    int err = 0;
    char *text = read_all_err(root, "/proc/net/ipv6_route", ROUTES_MAX + 1, &err);
    if (!text) {
        return err == ENOENT ? NULL : ROUTES6_UNREAD;
    }
    const char *why = NULL;
    if (strlen(text) > ROUTES_MAX) { /* a byte past it: more follow, the last line cut */
        why = ROUTES6_LONG;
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

/* The netdev of the longest matching route to ip (network order); NULL none. */
static const char *
route_of(const topo_route *r, int n, uint32_t ip) {
    int best = -1, bits = -1;
    for (int k = 0; k < n; ++k) {
        if ((ip & r[k].mask) != r[k].dest) {
            continue;
        }
        int b = __builtin_popcount(r[k].mask);
        if (b > bits || (b == bits && r[k].metric < r[best].metric)) {
            best = k;
            bits = b;
        }
    }
    return best >= 0 ? r[best].ifname : NULL;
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

/* One server address, once: a server many mounts name takes one place. With max held, another one
 * sets *full (the scan is incomplete). */
static void
storage_ip(const char *text, size_t len, uint32_t *ips, int *n, int max, int *full) {
    char a[64];
    struct in_addr in;
    if (!len || len >= sizeof a) {
        return;
    }
    memcpy(a, text, len);
    a[len] = 0;
    if (inet_pton(AF_INET, a, &in) != 1) {
        return;
    }
    for (int k = 0; k < *n; ++k) {
        if (ips[k] == in.s_addr) {
            return;
        }
    }
    if (*n == max) {
        *full = 1;
        return;
    }
    ips[(*n)++] = in.s_addr;
}

/* The netdevs that reach a mounted network file system's server (/proc/self/mountinfo): each Lustre
 * NID's address and each NFS, CIFS or Ceph mount's addr= or monitor address, through the main
 * table's longest matching route (r, nr; rwhy: why that table is incomplete, NULL whole). Names are
 * not looked up. NULL when the scan read every mount through the whole table; else why it is
 * incomplete (more servers than STORAGE_IPS, a mount table past STORAGE_MOUNTINFO_MAX or one it
 * could not read, the servers reached through more netdevs than its list holds, or rwhy: a
 * server's route, or a default route, may be in the part not read), so a caller says unchecked,
 * never clean, for what it didn't mark. */
static const char *
topo_storage(const char *root, const topo_route *r, int nr, const char *rwhy, topo_nds *storage) {
    char *text = read_all(root, "/proc/self/mountinfo", STORAGE_MOUNTINFO_MAX + 1);
    if (!text) { /* absent or unreadable (no procfs, EMFILE, no memory): no mount was checked */
        return STORAGE_SCAN_UNREAD;
    }
    const int long_ = strlen(text) > STORAGE_MOUNTINFO_MAX; /* a byte past it: more follow */
    int full = 0;
    uint32_t ips[STORAGE_IPS];
    int n = 0;
    char *save = NULL;
    for (char *line = strtok_r(text, "\n", &save); line; line = strtok_r(NULL, "\n", &save)) {
        char *sep = strstr(line, " - ");
        char fstype[64], source[1024], opts[4096];
        source[0] = opts[0] = 0;
        if (!sep || sscanf(sep + 3, "%63s %1023s %4095s", fstype, source, opts) < 2) {
            continue;
        }
        if (!strcmp(fstype, "lustre")) {
            for (char *at = strchr(source, '@'); at; at = strchr(at + 1, '@')) {
                char *q = at;
                while (q > source && (isdigit((unsigned char)q[-1]) || q[-1] == '.')) {
                    --q;
                }
                storage_ip(q, (size_t)(at - q), ips, &n, STORAGE_IPS, &full);
            }
        } else if (!strncmp(fstype, "nfs", 3) || !strcmp(fstype, "cifs") ||
                   !strcmp(fstype, "smb3")) {
            for (char *a = strstr(opts, "addr="); a; a = strstr(a + 5, "addr=")) {
                if (a == opts || a[-1] == ',') { /* addr=, not clientaddr= */
                    storage_ip(a + 5, strcspn(a + 5, ","), ips, &n, STORAGE_IPS, &full);
                }
            }
        } else if (!strcmp(fstype, "ceph")) {
            char *end = strstr(source, ":/");
            for (char *q = source; q && (!end || q < end);) {
                storage_ip(q, strcspn(q, ",:"), ips, &n, STORAGE_IPS, &full);
                char *c = strchr(q, ',');
                q = c ? c + 1 : NULL;
            }
        }
    }
    free(text);
    for (int k = 0; k < n; ++k) {
        const char *ifn = route_of(r, nr, ips[k]);
        if (ifn) {
            nds_add(storage, ifn, strlen(ifn));
        }
    }
    return long_      ? STORAGE_SCAN_LONG :
        full          ? STORAGE_SCAN_FULL :
        storage->full ? STORAGE_SCAN_NDS :
                        rwhy;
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

/* The host's reason (its inconclusive): the first list that is not whole, NULL when all are. */
static const char *
topo_lists_whole(const topo_whys *w) {
    return w->storage ? w->storage : w->defaults ? w->defaults : w->lnet;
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
 * parameter it could not read. */
#define LNET_MAX 65536u
#define LNET_LONG "an LNet networks parameter is cut (past 64 KiB or at the sysfs page)"
#define LNET_UNREAD "an LNet networks parameter could not be read"

static const char *
topo_lnet(const char *root, topo_nds *lnet) {
    static const char *const params[] = {"/sys/module/lnet/parameters/networks",
                                         "/sys/module/lnet/parameters/ip2nets"};
    const char *why = NULL;
    for (int i = 0; i < 2; ++i) {
        int err = 0;
        char *text = read_all_err(root, params[i], LNET_MAX + 1, &err);
        if (!text) {
            if (err != ENOENT && !why) {
                why = LNET_UNREAD;
            }
            continue;
        }
        /* Cut: a byte past LNET_MAX, or no trailing newline (rc8.32's review): sysfs shows a charp
         * parameter through one page, so a longer value comes back cut short, without its newline.
         * A name may be cut, and more may follow. */
        const size_t tl = strlen(text);
        if (tl > LNET_MAX || (tl && text[tl - 1] != '\n')) {
            why = why ? why : LNET_LONG;
            text[tl > LNET_MAX ? LNET_MAX : tl] = 0;
            char *cut = strrchr(text, ',');
            char *paren = strrchr(text, '(');
            if (cut && (!paren || cut > paren)) {
                *cut = ')'; /* the open list ends before its cut name */
                cut[1] = 0;
            } else if (paren) {
                *paren = 0; /* no name of the open list is whole */
            }
        }
        for (char *open_ = strchr(text, '('); open_; open_ = strchr(open_ + 1, '(')) {
            char *close_ = strchr(open_, ')');
            if (!close_) {
                break;
            }
            for (char *q = open_ + 1; q < close_;) {
                char *e = q;
                while (e < close_ && *e != ',') {
                    ++e;
                }
                char *a = q, *b = e;
                while (a < b && *a == ' ') {
                    ++a;
                }
                while (b > a && b[-1] == ' ') {
                    --b;
                }
                nds_add(lnet, a, (size_t)(b - a));
                q = e < close_ ? e + 1 : close_;
            }
        }
        free(text);
    }
    return why;
}

/* ---------------------------------------------- the job's list */
#define TOPO_JOB 64

typedef struct topo_job {
    int set; /* a list applies */
    int exclude; /* NCCL's leading ^ */
    int exact; /* NCCL's leading =; UCX names are exact */
    int n;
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
    for (const char *p = v; *p && j->n < TOPO_JOB;) {
        size_t len = strcspn(p, ","), nl = strcspn(p, ",:");
        nl = nl < len ? nl : len;
        if (nl && nl < sizeof j->name[0]) {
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
    j->set = j->n > 0;
}

static int
job_listed(const topo_job *j, const char *dev, int port) {
    int hit = 0;
    for (int k = 0; k < j->n && !hit; ++k) {
        int name =
            j->exact ? !strcmp(dev, j->name[k]) : !strncmp(dev, j->name[k], strlen(j->name[k]));
        hit = name && (!j->port[k] || j->port[k] == port);
    }
    return j->exclude ? !hit : hit;
}

/* An L3 master (a VRF): a master that is neither a bond, nor a bridge, nor a device's function. */
static int
is_l3_master(const char *root, const char *m) {
    static const char *const sub[] = {"bonding", "bridge", "device"};
    char p[PATH_MAX];
    struct stat st;
    if (!m[0] ||
        snprintf(p, sizeof p, "%s/sys/class/net/%s", root ? root : "", m) >= (int)sizeof p ||
        stat(p, &st) != 0) {
        return 0;
    }
    for (int k = 0; k < 3; ++k) {
        snprintf(p, sizeof p, "%s/sys/class/net/%s/%s", root ? root : "", m, sub[k]);
        if (lstat(p, &st) == 0) {
            return 0;
        }
    }
    return 1;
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

/* A card's function's netdevs (/sys/class/infiniband/<dev>/device/net: IPoIB or Ethernet). */
static void
card_function_netdevs(const char *root, niql_remote_card *c, topo_nds *nds) {
    char p[PATH_MAX];
    if (snprintf(
            p, sizeof p, "%s/sys/class/infiniband/%s/device/net", root ? root : "", c->device) >=
        (int)sizeof p) {
        return;
    }
    DIR *d = dir_open(p);
    if (!d) {
        if (errno != ENOENT && errno != ENOTDIR) {
            /* rc8.32 (review): it may hold netdevs (EMFILE, EACCES, ...): not none */
            nds->full = 1;
        }
        return;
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
    }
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
    char detail[96];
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

static stor_mark *
stor_add(stor_host *h, const char *netdev, const char *device, int port, uint32_t flag) {
    if (h->nmarks == STOR_MARKS) {
        /* rc8.26.3: a signal past the room is not dropped silently: the scan is incomplete, so
         * every card is unchecked, never clean */
        if (!h->inconclusive[0]) {
            stor_fmt(h->inconclusive,
                     sizeof h->inconclusive,
                     "more storage signals than the scan holds (%d)",
                     STOR_MARKS);
        }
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

/* The netdev a storage target's address is reached through: its holder (a local address), else the
 * main table's longest matching route. */
static const char *
stor_reach(const stor_host *h, const topo_route *r, int nr, uint32_t ip) {
    const char *dev = stor_holder(h, ip);
    return dev ? dev : route_of(r, nr, ip);
}

/* The IPv4 addresses and netmasks this host's interfaces hold: getifaddrs; with a sys_root, the
 * file <root>/niql-ifaddrs instead when it exists ("name a.b.c.d[/len]" lines). */
static void
stor_ifaddrs(const char *root, stor_host *h) {
    char *text = root && *root ? read_all(root, "/niql-ifaddrs", 65536) : NULL;
    if (text) {
        char *save = NULL;
        for (char *line = strtok_r(text, "\n", &save); line && h->nifa < STOR_IFS;
             line = strtok_r(NULL, "\n", &save)) {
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
            stor_ifa *f = &h->ifa[h->nifa++];
            stor_cpy(f->name, sizeof f->name, name, strlen(name));
            f->addr = in.s_addr;
            f->mask = len > 0 && len <= 32 ? htonl(0xffffffffu << (32 - len)) : 0;
        }
        free(text);
        return;
    }
    struct ifaddrs *all;
    if (getifaddrs(&all) < 0) {
        return;
    }
    for (struct ifaddrs *i = all; i && h->nifa < STOR_IFS; i = i->ifa_next) {
        if (!i->ifa_addr || i->ifa_addr->sa_family != AF_INET || !i->ifa_name ||
            strnlen(i->ifa_name, sizeof h->ifa[0].name) == sizeof h->ifa[0].name) {
            continue;
        }
        stor_ifa *f = &h->ifa[h->nifa++];
        stor_cpy(f->name, sizeof f->name, i->ifa_name, strlen(i->ifa_name));
        f->addr = ((const struct sockaddr_in *)(const void *)i->ifa_addr)->sin_addr.s_addr;
        f->mask = i->ifa_netmask && i->ifa_netmask->sa_family == AF_INET ?
            ((const struct sockaddr_in *)(const void *)i->ifa_netmask)->sin_addr.s_addr :
            0;
    }
    freeifaddrs(all);
}

/* Netdev's L3 master (its VRF) from sysfs, "" none. */
static void
netdev_master(const char *root, const char *netdev, char *master, size_t mcap) {
    char path[1024], target[1024];
    master[0] = 0;
    if (snprintf(path, sizeof path, "%s/sys/class/net/%s/master", root ? root : "", netdev) >=
        (int)sizeof path) {
        return;
    }
    ssize_t len = readlink(path, target, sizeof target - 1);
    if (len <= 0) {
        return;
    }
    target[len] = 0;
    const char *base = strrchr(target, '/');
    base = base ? base + 1 : target;
    if (strlen(base) < mcap && is_l3_master(root, base)) {
        memcpy(master, base, strlen(base) + 1);
    }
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
    stor_host *h = calloc(1, sizeof *h);
    if (!h) {
        return -ENOMEM;
    }
    stor_ifaddrs(root, h);
    int rc = -ENOENT;
    for (int k = 0; k < h->nifa; ++k) {
        if (!strcmp(h->ifa[k].name, netdev)) {
            struct in_addr in = {.s_addr = h->ifa[k].addr};
            rc = inet_ntop(AF_INET, &in, ipv4, (socklen_t)cap) ? 0 : -ENOSPC;
            break;
        }
    }
    free(h);
    if (!rc) {
        netdev_master(root, netdev, master, mcap);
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
    char path[PATH_MAX];
    if (ifx <= 0 ||
        snprintf(path, sizeof path, "%s/sys/class/net", root ? root : "") >= (int)sizeof path) {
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
            ssize_t len = readlink(link, target, sizeof target - 1);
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
    stor_ifaddrs(root, h);
    uint32_t mask = 0;
    int holders = 0, own = 0;
    for (int k = 0; k < h->nifa; ++k) {
        if (h->ifa[k].addr == a) {
            holders++;
            if (!strcmp(h->ifa[k].name, netdev)) {
                own = 1;
                mask = h->ifa[k].mask;
            }
        }
    }
    f->holders = own ? holders : 0;
    const uint32_t m = ntohl(mask);
    const int len = __builtin_popcount(m);
    if (own && len > 0 && m == 0xffffffffu << (32 - len)) {
        f->prefix_len = len;
    }
    f->rp_filter = (int32_t)pin_conf(root, netdev, "rp_filter");
    if (f->prefix_len > 0) {
        const uint32_t net = a & mask;
        /* The subnet's route as the kernel takes it: the lowest metric, then the first listed. A
         * table not read whole may hold a first route past what was read: unknown (rc8.30). */
        const char *rwhy = NULL;
        int nr = topo_routes(root, &r, defaults, &rwhy), best = -1;
        for (int k = 0; !rwhy && k < nr; ++k) {
            if (r[k].dest == net && r[k].mask == mask &&
                (best < 0 || r[k].metric < r[best].metric)) {
                best = k;
            }
        }
        if (best >= 0) {
            f->route_first = !strcmp(r[best].ifname, netdev);
            if (!f->route_first) {
                snprintf(f->route_dev, sizeof f->route_dev, "%s", r[best].ifname);
            }
        }
        /* ARP (gate d): each other port that holds an address in the subnet sits on another L2,
         * or will not answer for an address it does not hold (arp_ignore 1 or more). The L2 is read
         * for InfiniBand alone: an IPoIB netdev's subnet prefix (a partition key can split one
         * prefix further; NIQL does not read it, so one prefix counts as one L2). A port on the
         * card's InfiniBand subnet without arp_ignore 1 or more can answer: 0. A port whose L2
         * cannot be read (Ethernet, RoCE, or either end not IPoIB) without it may: -1, unless
         * another can (0 wins). arp_dev names the port. */
        uint8_t mine[8], theirs[8];
        const int ib = pin_ib_prefix(root, netdev, mine) == 0;
        int arp = 1;
        for (int k = 0; k < h->nifa && arp != 0; ++k) {
            const stor_ifa *o = &h->ifa[k];
            if (!strcmp(o->name, netdev) || (o->addr & mask) != net) {
                continue;
            }
            const int known = ib && pin_ib_prefix(root, o->name, theirs) == 0;
            if (known && memcmp(mine, theirs, 8)) {
                continue; /* another InfiniBand subnet: it never hears the card's ARP */
            }
            if (pin_conf(root, o->name, "arp_ignore") >= 1) {
                continue; /* it answers only for its own addresses */
            }
            if (!known) {
                if (arp == 1) {
                    snprintf(f->arp_dev, sizeof f->arp_dev, "%s", o->name);
                }
                arp = -1;
                continue;
            }
            arp = 0;
            snprintf(f->arp_dev, sizeof f->arp_dev, "%s", o->name);
        }
        f->arp_ok = arp;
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

/* The mounts: each file server's route (fs-server; nfs-rdma for an NFS mount with proto=rdma), and
 * the RDMA-capable file systems mounted. As topo_storage reads them: no name lookups. */
static void
stor_mounts(const char *root, const topo_route *r, int nr, stor_host *h) {
    char *text = read_all(root, "/proc/self/mountinfo", STORAGE_MOUNTINFO_MAX + 1);
    if (!text) { /* no mount was checked: every card unchecked, never clean (rc8.30) */
        if (!h->inconclusive[0]) {
            stor_cpy(h->inconclusive,
                     sizeof h->inconclusive,
                     STORAGE_SCAN_UNREAD,
                     strlen(STORAGE_SCAN_UNREAD));
        }
        return;
    }
    if (strlen(text) > STORAGE_MOUNTINFO_MAX && !h->inconclusive[0]) { /* more mounts follow */
        stor_cpy(
            h->inconclusive, sizeof h->inconclusive, STORAGE_SCAN_LONG, strlen(STORAGE_SCAN_LONG));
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
        uint32_t ips[64];
        int n = 0;
        int rdma = 0;
        if (!strcmp(fstype, "lustre")) {
            for (char *at = strchr(source, '@'); at && n < 64; at = strchr(at + 1, '@')) {
                char *q = at;
                while (q > source && (isdigit((unsigned char)q[-1]) || q[-1] == '.')) {
                    --q;
                }
                n += ip_of(q, (size_t)(at - q), &ips[n]) == 0;
            }
        } else if (!strncmp(fstype, "nfs", 3) || !strcmp(fstype, "cifs") ||
                   !strcmp(fstype, "smb3")) {
            for (char *a = strstr(opts, "addr="); a && n < 64; a = strstr(a + 5, "addr=")) {
                if (a == opts || a[-1] == ',') {
                    n += ip_of(a + 5, strcspn(a + 5, ","), &ips[n]) == 0;
                }
            }
            for (char *p = strstr(opts, "proto=rdma"); p; p = strstr(p + 10, "proto=rdma")) {
                rdma |= (p == opts || p[-1] == ',') && (p[10] == 0 || p[10] == ',');
            }
        } else if (!strcmp(fstype, "ceph")) {
            char *end = strstr(source, ":/");
            for (char *q = source; q && (!end || q < end) && n < 64;) {
                n += ip_of(q, strcspn(q, ",:"), &ips[n]) == 0;
                char *c = strchr(q, ',');
                q = c ? c + 1 : NULL;
            }
        }
        for (int k = 0; k < n; ++k) {
            const char *ifn = route_of(r, nr, ips[k]);
            if (!ifn) {
                continue;
            }
            char a[INET_ADDRSTRLEN], detail[sizeof h->marks[0].detail];
            inet_ntop(AF_INET, &ips[k], a, sizeof a);
            const uint32_t flag =
                rdma ? NIQL_REMOTE_CF_STORAGE | NIQL_REMOTE_CF_NFS_RDMA : NIQL_REMOTE_CF_STORAGE;
            if (rdma) {
                stor_fmt(detail, sizeof detail, "nfs-rdma %s", a);
            } else {
                stor_fmt(detail, sizeof detail, "fs-server %s (%.24s)", a, fstype);
            }
            /* rc8.26.3: a server many mounts name takes one mark, leaving room for every other */
            int seen = 0;
            for (int q = 0; q < h->nmarks && !seen; ++q) {
                seen = h->marks[q].flag == flag && !strcmp(h->marks[q].netdev, ifn) &&
                    !strcmp(h->marks[q].detail, detail);
            }
            stor_mark *m = seen ? NULL : stor_add(h, ifn, NULL, 0, flag);
            if (m) {
                stor_cpy(m->detail, sizeof m->detail, detail, strlen(detail));
            }
        }
    }
    free(text);
}

/* LNet's networks for the storage rule's marks: each netdev a network names, with the network,
 * parsed as topo_lnet parses them. Whether a list is whole is topo_lnet's to judge: under this rule
 * a list that is not makes the host inconclusive (every card and path unchecked). */
static void
stor_lnet(const char *root, stor_host *h) {
    static const char *const params[] = {"/sys/module/lnet/parameters/networks",
                                         "/sys/module/lnet/parameters/ip2nets"};
    for (int i = 0; i < 2; ++i) {
        char *text = read_all(root, params[i], 65536);
        if (!text) {
            continue;
        }
        for (char *open_ = strchr(text, '('); open_; open_ = strchr(open_ + 1, '(')) {
            char *close_ = strchr(open_, ')');
            if (!close_) {
                break;
            }
            char *n0 = open_; /* the network's name, before the parenthesis */
            while (n0 > text && (isalnum((unsigned char)n0[-1]) || n0[-1] == '_')) {
                --n0;
            }
            char net[24];
            stor_cpy(net, sizeof net, n0, (size_t)(open_ - n0));
            for (char *q = open_ + 1; q < close_;) {
                char *e = q;
                while (e < close_ && *e != ',') {
                    ++e;
                }
                char *a = q, *b = e;
                while (a < b && *a == ' ') {
                    ++a;
                }
                while (b > a && b[-1] == ' ') {
                    --b;
                }
                char nd[32];
                if (b > a && (size_t)(b - a) < sizeof nd) {
                    stor_cpy(nd, sizeof nd, a, (size_t)(b - a));
                    stor_mark *m = stor_add(h, nd, NULL, 0, NIQL_REMOTE_CF_LNET);
                    if (m) {
                        stor_fmt(m->detail, sizeof m->detail, "lnet %s", net[0] ? net : "?");
                    }
                }
                q = e < close_ ? e + 1 : close_;
            }
        }
        free(text);
    }
}

/* The value of key= in a comma-separated "k=v,k=v" text, as an IPv4 address. */
static int
kv_ip(const char *text, const char *key, uint32_t *ip) {
    size_t kl = strlen(key);
    for (const char *p = text; p && *p;) {
        if (!strncmp(p, key, kl) && p[kl] == '=') {
            return ip_of(p + kl + 1, strcspn(p + kl + 1, ",\n "), ip);
        }
        p = strchr(p, ',');
        p = p ? p + 1 : NULL;
    }
    return -1;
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
    if (!h->inconclusive[0]) {
        stor_fmt(h->inconclusive,
                 sizeof h->inconclusive,
                 "%.96s: %s",
                 path,
                 err == ENOSPC     ? "more than 256 entries" :
                     err == ENOMEM ? "no memory to list it" :
                                     niqlr_errno_name(err));
    }
}

/* NVMe over Fabrics controllers on RDMA: the netdev of their src_addr (or host_traddr), else the
 * route to their traddr. */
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
    for (int i = 0; i < n; ++i) {
        char path[160], b[512];
        stor_fmt(path, sizeof path, "/sys/class/nvme/%s/transport", names[i]);
        if (niqlr_sys_read(root, path, b, sizeof b) < 0 || strcmp(b, "rdma")) {
            continue;
        }
        stor_fmt(path, sizeof path, "/sys/class/nvme/%s/address", names[i]);
        if (niqlr_sys_read(root, path, b, sizeof b) < 0) {
            continue;
        }
        uint32_t src, dst;
        const char *nd = NULL;
        if (kv_ip(b, "src_addr", &src) == 0 || kv_ip(b, "host_traddr", &src) == 0) {
            nd = stor_holder(h, src);
        }
        int have_dst = kv_ip(b, "traddr", &dst) == 0;
        if (!nd && have_dst) {
            nd = stor_reach(h, r, nr, dst);
        }
        if (nd) {
            char a[INET_ADDRSTRLEN] = "?";
            if (have_dst) {
                inet_ntop(AF_INET, &dst, a, sizeof a);
            }
            stor_mark *m = stor_add(h, nd, NULL, 0, NIQL_REMOTE_CF_NVMEOF);
            if (m) {
                stor_fmt(m->detail, sizeof m->detail, "nvmeof %.16s traddr=%s", names[i], a);
            }
        }
    }
    free(names);
}

/* iSER: the iSCSI connections whose SCSI host is iser (its proc_name), by the route to their
 * target. */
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
    for (int i = 0; i < n; ++i) {
        char path[PATH_MAX], real[PATH_MAX], b[128];
        if (snprintf(path,
                     sizeof path,
                     "%s/sys/class/iscsi_connection/%s",
                     root ? root : "",
                     names[i]) >= (int)sizeof path ||
            !realpath(path, real)) {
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
        if (niqlr_sys_read(root, rel, b, sizeof b) < 0 || strcmp(b, "iser")) {
            continue;
        }
        uint32_t ip;
        stor_fmt(rel, sizeof rel, "/sys/class/iscsi_connection/%s/address", names[i]);
        if (niqlr_sys_read(root, rel, b, sizeof b) < 0 || ip_of(b, strlen(b), &ip) < 0) {
            stor_fmt(
                rel, sizeof rel, "/sys/class/iscsi_connection/%s/persistent_address", names[i]);
            if (niqlr_sys_read(root, rel, b, sizeof b) < 0 || ip_of(b, strlen(b), &ip) < 0) {
                continue;
            }
        }
        const char *nd = stor_reach(h, r, nr, ip);
        if (nd) {
            char a[INET_ADDRSTRLEN];
            inet_ntop(AF_INET, &ip, a, sizeof a);
            stor_mark *m = stor_add(h, nd, NULL, 0, NIQL_REMOTE_CF_ISER);
            if (m) {
                stor_fmt(m->detail, sizeof m->detail, "iser %s", a);
            }
        }
    }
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
        if (niqlr_sys_read(root, path, dev, sizeof dev) <= 0) {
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

/* In the object at j->p, the value of key: j->p at it, 0; -1 absent (j->p past the object). */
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
 * that exists but cannot be read or parsed leaves every card unchecked. */
static void
stor_gds(const char *root, stor_host *h) {
    const char *env = getenv("CUFILE_ENV_PATH_JSON");
    const char *path = env && *env ? env : "/etc/cufile.json";
    char full[PATH_MAX];
    if (snprintf(full, sizeof full, "%s%s", root ? root : "", path) >= (int)sizeof full) {
        stor_fmt(h->inconclusive, sizeof h->inconclusive, "gds %.96s: ENAMETOOLONG", path);
        return;
    }
    int fd = open(full, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        if (errno != ENOENT) {
            stor_fmt(h->inconclusive,
                     sizeof h->inconclusive,
                     "gds %.96s: %s",
                     path,
                     niqlr_errno_name(errno));
        }
        return;
    }
    close(fd);
    char *text = read_all(root, path, 1u << 20);
    if (!text) {
        stor_fmt(h->inconclusive, sizeof h->inconclusive, "gds %.96s: unreadable", path);
        return;
    }
    jv j = {text, text + strlen(text), 0};
    int found = jv_find(&j, "properties") == 0 && jv_find(&j, "rdma_dev_addr_list") == 0;
    if (found) {
        jv_ws(&j);
        if (j.p < j.end && *j.p == '[') {
            j.p++;
            for (int k = 0; k < 64 && !j.bad; ++k) {
                jv_ws(&j);
                if (j.p < j.end && *j.p == ']') {
                    break;
                }
                const char *s;
                size_t len;
                uint32_t ip;
                if (j.p < j.end && *j.p == '"') {
                    if (jv_string(&j, &s, &len) == 0 && ip_of(s, len, &ip) == 0) {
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
        } else if (j.p < j.end && strncmp(j.p, "null", 4)) {
            j.bad = 1; /* a list that is not a list */
        }
    }
    if (j.bad) {
        stor_fmt(h->inconclusive, sizeof h->inconclusive, "gds %.96s: unparsable", path);
    }
    free(text);
}

/* GPFS: mmfs.cfg's verbsPorts ("dev/port[/fabric] ..."), when it can be read, name its cards; then
 * GPFS's RDMA use is attributed by its config. */
static void
stor_gpfs(const char *root, stor_host *h) {
    if (!(h->rdma_fs & NIQL_REMOTE_FS_GPFS)) {
        return;
    }
    char *text = read_all(root, "/var/mmfs/gen/mmfs.cfg", 1u << 16);
    if (!text) {
        return;
    }
    h->fs_config |= NIQL_REMOTE_FS_GPFS;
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
            if (!strcmp(w[nw >= 1 && !strcmp(w[0], "fail") ? 1 : 0], RES_KIND[k])) {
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

/* A device read whole: every kind's dump worked, and it saw what the summary counts. */
static int
res_whole(const stor_res_dev *d, char *why, size_t cap) {
    if (!d) {
        stor_fmt(why, cap, "not listed");
        return 0;
    }
    for (int k = 0; k < RES_KINDS; ++k) {
        if (d->err[k] || d->count[k] < 0) {
            stor_fmt(why, cap, "%s unreadable", RES_KIND[k]);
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
#define D(...)                                                          \
    do {                                                                \
        int w_ = snprintf(buf + n, n < cap ? cap - n : 0, __VA_ARGS__); \
        n += w_ > 0 ? (size_t)w_ : 0;                                   \
    } while (0)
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
    stor_ifaddrs(root, h);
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
    char not_ruled_out[160];
} stor_text;

/* The marks of every card, the unclassified owners, the checks that could not run, the guard (in
 * nets, STOR_NETS of them: the caller's, so a guard that cannot run never leaves its cards clean)
 * and the narrow rule; then the topology's storage fields. */
static void
stor_apply(stor_host *h, niql_remote_topo *t, const topo_nds *cnds, stor_text *tx, stor_net *nets) {
    uint32_t attributed = 0;
    for (int c = 0; c < t->ncards; ++c) {
        niql_remote_card *C = &t->cards[c];
        for (int k = 0; k < h->nmarks; ++k) {
            const stor_mark *m = &h->marks[k];
            int hit = m->netdev[0] ?
                nds_has(&cnds[c], m->netdev, strlen(m->netdev)) :
                !strcmp(m->device, C->device) && (!m->port || m->port == C->port);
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
    if (!h->inconclusive[0] && fs_open && h->res < 0) {
        stor_fmt(h->inconclusive,
                 sizeof h->inconclusive,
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
        } else if (fs_open) {
            const stor_res_dev *d = NULL;
            for (int k = 0; k < h->nres && !d; ++k) {
                d = strcmp(h->res_devs[k].name, C->device) ? NULL : &h->res_devs[k];
            }
            char why[48];
            if (!res_whole(d, why, sizeof why)) {
                C->flags |= NIQL_REMOTE_CF_UNCHECKED;
                stor_fmt(
                    tx[c].unchecked, sizeof tx[c].unchecked, "%s mounted; rdma res %s", fs, why);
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
                    stor_cpy(first,
                             sizeof first,
                             tx[nets[q].card].found,
                             strcspn(tx[nets[q].card].found, ","));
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

/* A card's reason under the storage rule, once its why is known. */
static void
stor_reason(niql_remote_card *C, const stor_text *x) {
    char *r = C->reason;
    size_t cap = sizeof C->reason, n = 0;
#define R(...)                                                        \
    do {                                                              \
        int w_ = snprintf(r + n, n < cap ? cap - n : 0, __VA_ARGS__); \
        n += w_ > 0 ? (size_t)w_ : 0;                                 \
    } while (0)
    const char *sep = "";
    const uint32_t out = NIQL_REMOTE_CF_DEFAULT_ROUTE | CF_STORE | NIQL_REMOTE_CF_STORAGE_NET |
        NIQL_REMOTE_CF_UNCHECKED | NIQL_REMOTE_CF_NOT_RULED_OUT;
    if ((C->flags & out) && (C->flags & (NIQL_REMOTE_CF_JOB_LISTED | NIQL_REMOTE_CF_LISTED))) {
        R("%s but excluded: ", C->flags & NIQL_REMOTE_CF_LISTED ? "listed" : "listed by the job");
    }
    if (C->flags & NIQL_REMOTE_CF_DEFAULT_ROUTE) {
        R("default-route");
        sep = "; ";
    }
    if (C->flags & CF_STORE) {
        R("%sstorage (%s)", sep, x->found);
        sep = "; ";
    }
    if (C->flags & NIQL_REMOTE_CF_STORAGE_NET) {
        R("%sstorage-network (%s)", sep, x->net);
        sep = "; ";
    }
    if (C->flags & NIQL_REMOTE_CF_UNCHECKED) {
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
            R("fabric (%s, no storage use%s%s)",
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

/* The topology under a rule; with keep, the storage rule's host signals stay for the caller. */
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
         topo_nds **keep_nds) {
    uint32_t size = t->size;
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
    const int gr = topo_gpus(root, t, gpci);
    if (gr < 0) {
        free(gpci), free(cpci), free(cnds), free(names);
        return gr;
    }
    char want_gpu[32] = "";
    if (gpu_pci && norm_bdf(gpu_pci, want_gpu, sizeof want_gpu) == 0) {
        for (int g = 0; g < t->ngpus; ++g) {
            if (!strcmp(t->gpus[g].pci, want_gpu)) {
                t->gpu = g;
            }
        }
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
        int ports = niqlr_sys_ports(root, names[i]);
        if (ports < 0 && ports != -ENOENT && ports != -ENOTDIR) {
            /* rc8.32 (review): a ports listing that failed fails the call, as the device
             * listing's does; rc8.31 read it as no ports, so the device's cards went missing
             * unsaid (under the storage rule, with the marks only they would carry) */
            free(gpci), free(cpci), free(cnds), free(names);
            return ports;
        }
        char path[512], b[64];
        snprintf(path, sizeof path, "/sys/class/infiniband/%s/device", names[i]);
        topo_pci pci;
        topo_pci_of(root, path, &pci);
        for (int p = 1; p <= ports; ++p) {
            int link;
            int active = niqlr_sys_port_active(root, names[i], p, &link);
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
            c->numa = niqlr_sys_dev_numa(root, names[i]);
            c->gpu = -1;
            topo_gids(root, c, wantp, &cnds[t->ncards]);
            card_function_netdevs(root, c, &cnds[t->ncards]);
            t->ncards++;
        }
    }
    /* The job's list: NCCL_IB_HCA, else UCX_NET_DEVICES only if it names an RDMA device here (it
     * may name netdevs for UCX's TCP transport). */
    topo_job *job = calloc(1, sizeof *job);
    if (!job) {
        free(gpci), free(cpci), free(cnds), free(names);
        return -ENOMEM;
    }
    if (job_devices) {
        job_parse(job_devices, 0, job);
    } else if (getenv("NCCL_IB_HCA") && *getenv("NCCL_IB_HCA")) {
        job_parse(getenv("NCCL_IB_HCA"), 0, job);
    } else {
        job_parse(getenv("UCX_NET_DEVICES"), 1, job);
        int any = 0;
        for (int k = 0; k < job->n && !any; ++k) {
            for (int i = 0; i < ndev && !any; ++i) {
                any = !strcmp(job->name[k], names[i]);
            }
        }
        job->set = job->set && any;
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
    const int nroutes =
        defaults && storage && lnet ? topo_routes(root, &routes, defaults, &rwhy) : -ENOMEM;
    if (nroutes < 0) {
        free(routes), free(defaults), free(storage), free(lnet), free(job), free(gpci), free(cpci);
        free(cnds);
        return -ENOMEM;
    }
    const char *w6 = topo_defaults6(root, defaults);
    const char *swhy = topo_storage(root, routes, nroutes, rwhy, storage);
    const char *lwhy = topo_lnet(root, lnet);
    const topo_whys lists = topo_lists(swhy, rwhy, w6, defaults, lwhy, lnet);
    const char *sfull = topo_lists_whole(&lists);
    /* Each card's evidence and never signals (and under the storage rule, its storage use), then
     * the caller's tier or reason. */
    const niql_remote_gpu *mine = t->gpu >= 0 ? &t->gpus[t->gpu] : NULL;
    const uint32_t never =
        NIQL_REMOTE_CF_DEFAULT_ROUTE | NIQL_REMOTE_CF_STORAGE | NIQL_REMOTE_CF_LNET;
    const uint32_t evidence = NIQL_REMOTE_CF_IB | NIQL_REMOTE_CF_L3MASTER |
        NIQL_REMOTE_CF_JOB_LISTED | NIQL_REMOTE_CF_PAIRED;
    const int srule = rule == NIQL_REMOTE_RULE_STORAGE;
    /* An incomplete storage scan: each card it didn't mark is unchecked, under either rule */
    const uint32_t stored = srule ? NIQL_REMOTE_CF_STORAGE_USE | NIQL_REMOTE_CF_STORAGE_NET |
            NIQL_REMOTE_CF_UNCHECKED | NIQL_REMOTE_CF_NOT_RULED_OUT :
        sfull ? NIQL_REMOTE_CF_UNCHECKED :
                0;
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
    stor_host *h = NULL;
    stor_text *tx = NULL;
    if (srule) {
        h = stor_read(root, routes, nroutes);
        /* rc8.30: the guard's networks fail the scan like its other tables, never skip the guard */
        stor_net *nets = niql__calloc(STOR_NETS, sizeof *nets);
        tx = calloc((size_t)(t->ncards ? t->ncards : 1), sizeof *tx);
        if (!h || !nets || !tx) {
            free(h), free(nets), free(tx), free(routes), free(defaults), free(storage), free(lnet);
            free(job), free(gpci), free(cpci), free(cnds);
            return -ENOMEM;
        }
        if (sfull && !h->inconclusive[0]) { /* every card unchecked, with the reason */
            stor_cpy(h->inconclusive, sizeof h->inconclusive, sfull, strlen(sfull));
        }
        stor_apply(h, t, cnds, tx, nets);
        free(nets);
    }
    for (int c = 0; c < t->ncards; ++c) {
        niql_remote_card *C = &t->cards[c];
        int usable = C->active && C->gid_index >= 0;
        /* The storage rule: InfiniBand, or a RoCE v2 GID of an IPv4 address, is enough. */
        int plain = srule && usable && (C->link_layer == 1 || gid_v4(C));
        C->fabric = usable && !cnds[c].full && !(C->flags & (never | stored)) &&
            ((C->flags & evidence) || plain);
        int socket = C->numa >= 0 ? C->numa : C->gpu >= 0 ? t->gpus[C->gpu].numa : -1;
        if (!C->active) {
            C->why = NIQL_REMOTE_X_DOWN;
        } else if (C->gid_index < 0) {
            C->why = NIQL_REMOTE_X_NO_ADDRESS;
        } else if (cnds[c].full) {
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
        } else if (!(C->flags & evidence) && !plain) {
            /* The storage rule needs an IPv4 RoCE v2 address where nothing else is evidence. */
            C->why = srule ? NIQL_REMOTE_X_NO_ADDRESS : NIQL_REMOTE_X_NOT_FABRIC;
        } else if ((C->flags & NIQL_REMOTE_CF_PAIRED) && mine && C->dist == mine->dist &&
                   (mine->dist == NIQL_REMOTE_DIST_PIX || mine->dist == NIQL_REMOTE_DIST_PXB)) {
            C->tier = 1;
        } else if (t->numa < 0 || socket == t->numa) {
            C->tier = 2;
        } else {
            C->why = NIQL_REMOTE_X_OTHER_SOCKET;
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
                    if (t->cards[c].why == order[k] && (pass || (t->cards[c].flags & named))) {
                        t->why = order[k];
                        break;
                    }
                }
            }
        }
    }
    if (srule && t->choice < 0) {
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
        stor_reason(&t->cards[c], &tx[c]);
    }
    free(routes), free(defaults), free(storage), free(lnet), free(job);
    free(tx);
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
                   niql_remote_topo *t) {
    return topo_run(root, numa, gpu_pci, local_ip, devices, job_devices, rule, t, NULL, NULL);
}

/* ---------------------------------------------- the never rules of one IPv4 path */
#define PATH_IFS 256

/* The IPv4 addresses this host's interfaces hold (network order), with their names: getifaddrs;
 * with a sys_root (tests: a fake tree) the file <root>/niql-ifaddrs instead when it exists, one
 * "name a.b.c.d" per line. The count, or -errno from getifaddrs. */
static int
ifaddrs4(const char *root, char names[][32], uint32_t *addrs, int max) {
    int n = 0;
    char *text = root && *root ? read_all(root, "/niql-ifaddrs", 65536) : NULL;
    if (text) {
        char *save = NULL;
        for (char *line = strtok_r(text, "\n", &save); line && n < max;
             line = strtok_r(NULL, "\n", &save)) {
            char name[64], a[64];
            struct in_addr in;
            if (sscanf(line, "%63s %63s", name, a) != 2) {
                continue;
            }
            a[strcspn(a, "/")] = 0; /* The "a.b.c.d/len" form: the address */
            if (strlen(name) < sizeof names[0] && inet_pton(AF_INET, a, &in) == 1) {
                memcpy(names[n], name, strlen(name) + 1);
                addrs[n++] = in.s_addr;
            }
        }
        free(text);
        return n;
    }
    struct ifaddrs *all;
    if (getifaddrs(&all) < 0) {
        return -errno;
    }
    for (struct ifaddrs *i = all; i && n < max; i = i->ifa_next) {
        if (!i->ifa_addr || i->ifa_addr->sa_family != AF_INET || !i->ifa_name) {
            continue;
        }
        size_t nl = strnlen(i->ifa_name, sizeof names[0]);
        if (nl == sizeof names[0]) {
            continue;
        }
        memcpy(names[n], i->ifa_name, nl + 1);
        addrs[n++] = ((const struct sockaddr_in *)(const void *)i->ifa_addr)->sin_addr.s_addr;
    }
    freeifaddrs(all);
    return n;
}

/* Under the storage rule: what the cards that list the path's netdev carry, the marks that name the
 * netdev itself, and the guard for its own addresses. */
static void
path_storage(const char *root, const char *dev, niql_remote_path *out) {
    niql_remote_topo *t = niql__calloc(1, sizeof *t);
    stor_host *h = NULL;
    topo_nds *cnds = NULL;
    int r = -ENOMEM;
    if (t) {
        t->size = sizeof *t;
        r = topo_run(root, -1, NULL, NULL, NULL, "", NIQL_REMOTE_RULE_STORAGE, t, &h, &cnds);
    }
    if (r != 0 || !h || !cnds) {
        /* The scan could not run: the path is unchecked (every caller treats it as unscreened),
         * never clean. */
        out->flags |= NIQL_REMOTE_CF_UNCHECKED;
        stor_fmt(out->reason,
                 sizeof out->reason,
                 "%sstorage-unchecked (the storage scan: %s)",
                 out->flags & NIQL_REMOTE_CF_DEFAULT_ROUTE ? "default-route; " : "",
                 niqlr_errno_name(r ? r : -ENOMEM));
        free(t);
        free(h);
        free(cnds);
        return;
    }
    const uint32_t take = CF_STORE | NIQL_REMOTE_CF_STORAGE_NET | NIQL_REMOTE_CF_UNCHECKED |
        NIQL_REMOTE_CF_NOT_RULED_OUT | NIQL_REMOTE_CF_DEFAULT_ROUTE;
    const niql_remote_card *mine = NULL;
    int partial = 0; /* a card whose netdevs do not all fit: it may hold dev unseen */
    for (int c = 0; c < t->ncards; ++c) {
        const niql_remote_card *C = &t->cards[c];
        partial |= cnds[c].full;
        if (!nds_has(&cnds[c], dev, strlen(dev))) {
            continue;
        }
        out->flags |= C->flags & take;
        if (!mine) {
            mine = C;
            stor_fmt(out->card, sizeof out->card, "%.48s:%d", C->device, C->port);
        }
    }
    if (!mine && partial) {
        /* A card whose netdevs do not all fit may hold dev: unchecked, as when the scan fails. */
        out->flags |= NIQL_REMOTE_CF_UNCHECKED;
        stor_fmt(out->reason,
                 sizeof out->reason,
                 "%sstorage-unchecked (a card's netdevs do not all fit)",
                 out->flags & NIQL_REMOTE_CF_DEFAULT_ROUTE ? "default-route; " : "");
        free(t);
        free(h);
        free(cnds);
        return;
    }
    /* A check that could not run concerns every netdev, as it does every card: unchecked, never
     * clean, whether a card lists dev or not. */
    if (h->inconclusive[0]) {
        out->flags |= NIQL_REMOTE_CF_UNCHECKED;
    }
    char found[160] = "", net[96] = "";
    for (int k = 0; k < h->nmarks; ++k) {
        if (!strcmp(h->marks[k].netdev, dev)) {
            out->flags |= h->marks[k].flag;
            det_add(found, sizeof found, h->marks[k].detail);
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
#define P(...)                                                                                  \
    do {                                                                                        \
        int w_ = snprintf(                                                                      \
            out->reason + n, n < sizeof out->reason ? sizeof out->reason - n : 0, __VA_ARGS__); \
        n += w_ > 0 ? (size_t)w_ : 0;                                                           \
    } while (0)
        if (out->flags & NIQL_REMOTE_CF_DEFAULT_ROUTE) {
            P("default-route");
            sep = "; ";
        }
        if (found[0] && (out->flags & CF_STORE)) {
            P("%sstorage (%s)", sep, found);
            sep = "; ";
        }
        if (net[0]) {
            P("%sstorage-network (%s)", sep, net);
            sep = "; ";
        }
        if (out->flags & NIQL_REMOTE_CF_UNCHECKED) {
            P("%sstorage-unchecked (%.100s)", sep, h->inconclusive);
        }
#undef P
    }
    free(t);
    free(h);
    free(cnds);
}

/* The never rules netdev dev (len bytes, shorter than out->netdev) meets, read as
 * niql_remote_topology reads them for a card's netdevs: a default route on it (defaults), the main
 * table (routes) reaching a mounted file system's server through it, LNet's networks naming it,
 * and unchecked when the storage scan did not run whole and did not mark it (topo_storage's
 * reasons: more servers than it holds, a mount table past STORAGE_MOUNTINFO_MAX or unreadable, the
 * servers reached through more netdevs than its list holds, or a main table not read whole, rwhy),
 * or when the default routes' or LNet's list dropped a name (lists_unchecked: each list judged by
 * its own mark); under the storage rule its storage checks too (path_storage). Into out: netdev,
 * flags, why and reason.
 * niqlr_sys_path_check judges the device it finds for an address with it, and
 * niqlr_sys_netdev_check a device by name, so the two agree. 0 or -ENOMEM. */
static int
path_judge(const char *root,
           const topo_route *routes,
           int nroutes,
           const char *rwhy,
           const char *w6,
           const topo_nds *defaults,
           const char *dev,
           size_t len,
           uint32_t rule,
           niql_remote_path *out) {
    topo_nds *storage = calloc(1, sizeof *storage), *lnet = calloc(1, sizeof *lnet);
    if (!storage || !lnet) {
        free(storage);
        free(lnet);
        return -ENOMEM;
    }
    const char *swhy = topo_storage(root, routes, nroutes, rwhy, storage);
    const char *lwhy = topo_lnet(root, lnet);
    const topo_whys lists = topo_lists(swhy, rwhy, w6, defaults, lwhy, lnet);
    out->flags = (nds_has(defaults, dev, len) ? NIQL_REMOTE_CF_DEFAULT_ROUTE : 0) |
        (nds_has(storage, dev, len) ? NIQL_REMOTE_CF_STORAGE : 0) |
        (nds_has(lnet, dev, len) ? NIQL_REMOTE_CF_LNET : 0);
    /* An incomplete storage scan, or a never rule's list that is not whole: a path that list didn't
     * mark may reach a server, or leave by a netdev, it dropped (rc8.32: each list by its own mark)
     */
    const char *uwhy = lists_unchecked(out->flags, &lists);
    if (uwhy) {
        out->flags |= NIQL_REMOTE_CF_UNCHECKED;
    }
    memcpy(out->netdev, dev, len);
    out->netdev[len] = 0;
    if (rule == NIQL_REMOTE_RULE_STORAGE) {
        path_storage(root, out->netdev, out);
    } else {
        /* The never rules that hold, in order: "default-route, storage, lnet", then an incomplete
         * scan's "storage-unchecked (why)" (why: lists_unchecked's reason) */
        static const struct {
            uint32_t flag;
            const char *word;
        } words[] = {{NIQL_REMOTE_CF_DEFAULT_ROUTE, "default-route"},
                     {NIQL_REMOTE_CF_STORAGE, "storage"},
                     {NIQL_REMOTE_CF_LNET, "lnet"}};

        out->reason[0] = 0;
        for (size_t k = 0; k < sizeof words / sizeof words[0]; ++k) {
            const size_t l = strlen(out->reason);
            if (out->flags & words[k].flag) {
                stor_fmt(
                    out->reason + l, sizeof out->reason - l, "%s%s", l ? ", " : "", words[k].word);
            }
        }
        if (uwhy) {
            const size_t l = strlen(out->reason);
            stor_fmt(out->reason + l,
                     sizeof out->reason - l,
                     "%sstorage-unchecked (%.100s)",
                     l ? ", " : "",
                     uwhy);
        }
    }
    const uint32_t f = out->flags;
    out->why = f & NIQL_REMOTE_CF_DEFAULT_ROUTE ? NIQL_REMOTE_X_DEFAULT_ROUTE :
        f & NIQL_REMOTE_CF_STORAGE              ? NIQL_REMOTE_X_STORAGE :
        f & NIQL_REMOTE_CF_LNET                 ? NIQL_REMOTE_X_LNET :
        f & NIQL_REMOTE_CF_STORAGE_USE          ? NIQL_REMOTE_X_STORAGE_USE :
        f & NIQL_REMOTE_CF_STORAGE_NET          ? NIQL_REMOTE_X_STORAGE_NETWORK :
        f & NIQL_REMOTE_CF_UNCHECKED            ? NIQL_REMOTE_X_STORAGE_UNCHECKED :
        f & NIQL_REMOTE_CF_NOT_RULED_OUT        ? NIQL_REMOTE_X_NOT_RULED_OUT :
                                                  NIQL_REMOTE_X_OK;
    free(storage);
    free(lnet);
    return 0;
}

int
niqlr_sys_path_check(const char *root, uint32_t ip, uint32_t rule, niql_remote_path *out) {
    char(*names)[32] = calloc(PATH_IFS, sizeof *names);
    uint32_t *addrs = calloc(PATH_IFS, sizeof *addrs);
    topo_route *routes = NULL;
    topo_nds *defaults = calloc(1, sizeof *defaults);
    const char *rwhy = NULL;
    int r = 0;
    if (!names || !addrs || !defaults) {
        r = -ENOMEM;
        goto out;
    }
    int n = ifaddrs4(root, names, addrs, PATH_IFS);
    if (n < 0) {
        r = n;
        goto out;
    }
    /* The holder, the first by name; else the main table's longest matching route. */
    const char *dev = NULL;
    for (int k = 0; k < n; ++k) {
        if (addrs[k] == ip && (!dev || strcmp(names[k], dev) < 0)) {
            dev = names[k];
        }
    }
    int nroutes = topo_routes(root, &routes, defaults, &rwhy);
    if (nroutes < 0) {
        r = nroutes;
        goto out;
    }
    const char *w6 = topo_defaults6(root, defaults);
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
    r = path_judge(root, routes, nroutes, rwhy, w6, defaults, dev, len, rule, out);
out:
    free(names);
    free(addrs);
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
    char(*names)[32] = calloc(PATH_IFS, sizeof *names);
    uint32_t *addrs = calloc(PATH_IFS, sizeof *addrs);
    topo_route *routes = NULL;
    topo_nds *defaults = calloc(1, sizeof *defaults);
    const char *rwhy = NULL;
    int r = -ENODEV;
    if (!names || !addrs || !defaults) {
        r = -ENOMEM;
        goto out;
    }
    int n = ifaddrs4(root, names, addrs, PATH_IFS);
    if (n < 0) {
        r = n;
        goto out;
    }
    int nroutes = topo_routes(root, &routes, defaults, &rwhy);
    if (nroutes < 0) {
        r = nroutes;
        goto out;
    }
    const char *w6 = topo_defaults6(root, defaults);
    /* A netdev the host has, as niqlr_sys_path_check can reach one: it holds an address, or a route
     * leaves through it; or sysfs names it (an output device with neither). */
    int have = 0;
    for (int k = 0; k < n && !have; ++k) {
        have = !strcmp(names[k], name);
    }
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
        r = path_judge(root, routes, nroutes, rwhy, w6, defaults, name, len, rule, out);
    }
out:
    free(names);
    free(addrs);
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

void
niql_test_set_rtnl(int (*fn)(const void *req, size_t len, void *reply, size_t cap, void *arg),
                   void *arg,
                   int attrs) {
    g_rtnl_fn = fn;
    g_rtnl_arg = arg;
    g_rtnl_attrs = attrs;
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

#if NIQL_TEST_HOOKS
void
niql_test_set_rtnl(int (*fn)(const void *req, size_t len, void *reply, size_t cap, void *arg),
                   void *arg,
                   int attrs) {
    (void)fn, (void)arg, (void)attrs;
}

/* No sysfs listings here. */
void
niql_test_set_readdir_fail(const char *path_has, int after, int err) {
    (void)path_has, (void)after, (void)err;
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
                   niql_remote_topo *t) {
    (void)root, (void)gpu_pci, (void)local_ip, (void)devices, (void)job_devices;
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

int
niqlr_random(void *buf, size_t n) {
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
