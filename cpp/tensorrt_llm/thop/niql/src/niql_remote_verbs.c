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
 * niql_remote VERBS backend: RC SEND/RECV with inline sends, a receive CQ on a
 * completion channel whose vector's IRQ is on the receiver's CPU.
 *
 * libibverbs is loaded with dlopen at domain open, so libniql needs
 * rdma-core neither to link nor to load. The header is needed to build this
 * file. Only exported libibverbs functions are called through the table
 * below; the four hot-path calls (ibv_post_send/post_recv/poll_cq/
 * req_notify_cq) are verbs.h inlines that dispatch through the provider's
 * context ops and reference no symbol. The shared library links with
 * -z defs, so a stray direct reference fails the build.
 *
 * Choices that matter for latency:
 *   - the receive CQ's completion vector is the one whose IRQ is affine to
 *     the receiver's CPU: one CPU leaves idle per message, not two;
 *   - the send CQ is never armed, so send completions never wake anyone;
 *   - sends are inline (no send-side registration) and selectively signaled;
 *   - no remote access is granted: the QP takes SEND only, into receives the
 *     owner posted;
 *   - a flush (niql_remote_flush) waits for the newest send's completion; an
 *     unsignaled newest send gets a signaled zero-length marker behind it
 *     (SEND with immediate NIQLR_FLUSH_IMM), which the receiver discards.
 */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "niql_remote_internal.h"

#if NIQL_REMOTE_HAVE_VERBS
#include <arpa/inet.h>
#include <ctype.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <infiniband/verbs.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

/* The exported libibverbs functions called through the table: ibv_<name>, loaded with dlsym.
 * One list drives the fields and the loads, and each field takes its function's type from verbs.h
 * (__typeof__; nothing references the symbol). Two keep a written type: rdma-core exports
 * ibv_query_port with its compat attribute struct and wraps it in a macro and an inline, and
 * ibv_reg_mr is a macro over the exported function. */
/* clang-format off */
#define NIQLR_IBV_SYMS(X)                                                                      \
    X(get_device_list) X(free_device_list) X(get_device_name) X(open_device) X(close_device)   \
    X(query_gid) X(alloc_pd) X(dealloc_pd) X(dereg_mr) X(create_comp_channel)                  \
    X(destroy_comp_channel) X(create_cq) X(destroy_cq) X(create_qp) X(modify_qp) X(destroy_qp) \
    X(get_cq_event) X(ack_cq_events)
/* clang-format on */

typedef struct niqlr_ibv {
    void *h;
#define NIQLR_IBV_FIELD(f) __typeof__(&ibv_##f) f;
    NIQLR_IBV_SYMS(NIQLR_IBV_FIELD)
#undef NIQLR_IBV_FIELD
    int (*query_port)(struct ibv_context *, uint8_t, struct ibv_port_attr *);
    struct ibv_mr *(*reg_mr)(struct ibv_pd *, void *, size_t, int);
} niqlr_ibv;

struct niqlr_verbs_dom {
    niqlr_ibv I;
    struct ibv_device **list;
    struct ibv_context *ctx;
    struct ibv_pd *pd;
    char dev[64];
    int port, gid_index, link_layer, lid, mtu, numa;
    uint32_t max_msg; /* the port's largest message; 0 when the provider does not say */
    union ibv_gid gid;
    int vector, irq, irq_cpu, affine, num_vectors;
    int tc,
        sl; /* rc8.34.5: the traffic class and service level its queue pairs take (port_class) */
};

static void
port_class(niql_remote_domain *d, struct niqlr_verbs_dom *v);

struct niqlr_verbs_ep {
    struct ibv_comp_channel *ch; /* RECV role */
    struct ibv_cq *scq, *rcq; /* rcq == scq for SEND-only */
    struct ibv_qp *qp;
    struct ibv_mr *mr;
    uint8_t *ring;
    uint32_t slot, depth, max_inline, psn, sig_every, send_depth;
    uint64_t posted, done_upto;
    uint64_t last_sig; /* wr_id of the newest signaled send (niqlr_verbs_flush) */
    uint64_t live_marker; /* wr_id of the outstanding liveness marker, 0 none */
    int peer_bye; /* The peer's goodbye arrived (niql_remote_close_ordered) */
    uint32_t unacked;
    int armed; /* armed and its event not consumed yet: an event may be queued */
    struct ibv_wc pend;
    int have_pend;
    int last_status; /* the last failed completion's ibv_wc_status */
    int reap_due; /* A batch's signaled post whose send-CQ poll is due */
    int nb; /* The channel fd is non-blocking (the caller took the wait fd) */
    uint64_t live_posted; /* When the outstanding marker was posted */
};

#define ACK_BATCH 64u

static int
load(niqlr_ibv *I, const char *lib) {
    I->h = dlopen(lib ? lib : "libibverbs.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!I->h) {
        static _Atomic int logged;
        const char *why = dlerror();
        if (!atomic_exchange_explicit(&logged, 1, memory_order_relaxed)) {
            niql__log(NIQL_LOG_WARN,
                      "niql_remote: %s did not load: %s",
                      lib ? lib : "libibverbs.so.1",
                      why ? why : "?");
        }
        return -ENOENT;
    }
#define SYM(f)                                      \
    do {                                            \
        *(void **)(&I->f) = dlsym(I->h, "ibv_" #f); \
        if (!I->f)                                  \
            return -ENOSYS;                         \
    } while (0);
    NIQLR_IBV_SYMS(SYM)
    SYM(query_port)
    SYM(reg_mr)
#undef SYM
    return 0;
}

static void
reason(niql_remote_domain *d, int r, int err) {
    d->verbs.reason = r;
    d->verbs.err = err < 0 ? -err : err;
}

/* Registrations and queue buffers are pinned and count against
 * RLIMIT_MEMLOCK; with 64 KiB pages a receiving endpoint needs about six
 * pages. Below this floor, do not try (the creation would fail anyway). */
static uint32_t
memlock_need_kib(const niql_remote_domain *d) {
    if (niqlr_memlock_floor_override != UINT32_MAX) {
        return niqlr_memlock_floor_override;
    }
    long page = sysconf(_SC_PAGESIZE);
    uint64_t slot = ((uint64_t)d->o.max_msg + 63u) & ~63ull;
    uint64_t kib = (6ull * (uint64_t)(page > 0 ? page : 4096) + slot * d->o.recv_depth) / 1024u;
    return kib < 256 ? 256 : (uint32_t)kib;
}

static void
free_dom(struct niqlr_verbs_dom *v) {
    if (!v) {
        return;
    }
    if (v->pd) {
        v->I.dealloc_pd(v->pd);
    }
    if (v->ctx) {
        v->I.close_device(v->ctx);
    }
    if (v->list) {
        v->I.free_device_list(v->list);
    }
    if (v->I.h) {
        dlclose(v->I.h);
    }
    free(v);
}

static int
pick_from(niql_remote_domain *d, struct niqlr_verbs_dom *v, char (*names)[64], int n, int *err);

/* A failed read's reason: RESOURCES for ENOMEM, as for the devices' listing, else SCAN. */
static int
scan_reason(int r) {
    return r == -ENOMEM ? NIQL_REMOTE_R_RESOURCES : NIQL_REMOTE_R_SCAN;
}

/* NIQL_REMOTE_F_FABRIC with no device: niql_remote_topology's choice for the domain's GPU
 * and NUMA node. */
static int
pick_fabric(niql_remote_domain *d, struct niqlr_verbs_dom *v, int *err) {
    niql_remote_topo *t = calloc(1, sizeof *t);
    if (!t) {
        *err = ENOMEM;
        return NIQL_REMOTE_R_RESOURCES;
    }
    t->size = sizeof *t;
    int why = NIQL_REMOTE_R_RESOURCES, serr = 0, nomem = 0;
    const int r = niqlr_sys_topology(d->o.sys_root,
                                     d->cpu_numa,
                                     d->o.gpu_pci,
                                     d->o.local_ip,
                                     d->o.devices,
                                     NULL,
                                     d->o.rule,
                                     t,
                                     &serr,
                                     NULL,
                                     &nomem);
    if (r < 0) { /* rc8.33: "resources", errno 0, for a sysfs EIO too (the topology's listings: the
                    GPUs' and the RDMA devices') */
        *err = -r;
        why = scan_reason(r);
    } else {
        if (t->choice < 0 && t->why == NIQL_REMOTE_X_STORAGE_UNCHECKED && nomem) {
            /* rc8.34's re-review (entries 85, 88 and 91): a storage check the scan could not
             * finish, out of memory its only cause: resources, ENOMEM, as describe says;
             * storage-unchecked stays in fabric_why. A card that could not be read goes by its own
             * errno below (ENOMEM only where every such card failed so), and any other reason
             * without a choice stands, whatever else ran out of memory. */
            d->info.fabric_why = t->why;
            *err = ENOMEM;
            why = NIQL_REMOTE_R_RESOURCES;
        } else if (t->choice < 0 && t->why == NIQL_REMOTE_X_SCAN) {
            /* rc8.34 (review entry 30): a card whose port state or ports could not be read could
             * have been the choice: scan with its errno (scan_reason), as the other picks; one
             * that could not have been changes nothing */
            d->info.fabric_why = t->why;
            *err = -serr;
            why = scan_reason(serr);
        } else if (t->choice < 0) {
            d->info.fabric_why = t->why;
            why = t->ncards ? NIQL_REMOTE_R_NOT_FABRIC : NIQL_REMOTE_R_NO_DEVICE;
        } else if (t->cards[t->choice].tier == 3) {
            /* rc8.34.5 (fabric ports, piece 3): a card by elimination is a team's, which proves
             * each peer's route (niql_team); a domain's peers come without one: none, as before */
            d->info.fabric_why = NIQL_REMOTE_X_NOT_FABRIC;
            why = NIQL_REMOTE_R_NOT_FABRIC;
        } else {
            const niql_remote_card *c = &t->cards[t->choice];
            snprintf(v->dev, sizeof v->dev, "%s", c->device);
            v->port = c->port;
            v->gid_index = d->o.gid_index >= 0 ? d->o.gid_index : c->gid_index;
            v->link_layer = c->link_layer;
            v->numa = c->numa;
            d->info.fabric_tier = c->tier;
            why = NIQL_REMOTE_R_OK;
        }
    }
    free(t);
    return why;
}

/* Pick device, port and GID from sysfs: ACTIVE ports only; Ethernet needs a
 * RoCE v2 GID for local_ip; prefer the receiver's NUMA node, then the name
 * order. Returns a NIQL_REMOTE_R_* code, and in *err the errno behind it (0 none). rc8.34 (#21362
 * round 5's items 1 and 2): a listing of the devices that failed is NIQL_REMOTE_R_SCAN with its
 * errno, and so is a device's ports listing or a port's state that failed when that port could
 * have been the choice (pick_from; the fabric pick: niqlr_sys_topology's rule); scan_reason gives
 * RESOURCES for ENOMEM, at every pick. rc8.33 read them as an empty class (NO_DEVICE), a device
 * without ports (NO_PORT, or another device picked), errno 0. */
static int
pick(niql_remote_domain *d, struct niqlr_verbs_dom *v, int *err) {
    *err = 0;
    if ((d->o.flags & NIQL_REMOTE_F_FABRIC) && !d->o.device) {
        return pick_fabric(d, v, err);
    }
    char(*names)[64] = NULL;
    const int n = niqlr_sys_devices(d->o.sys_root, &names); /* rc8.32: every device, sorted */
    if (n < 0) {
        *err = -n;
        return scan_reason(n);
    }
    int why = pick_from(d, v, names, n, err);
    free(names);
    return why;
}

/* The choice among the devices (and opts.device, opts.port): the first ACTIVE port, by name and
 * port, with the best NUMA score. A ports listing or a port's state that could not be read
 * (niqlr_sys_absent's errnos aside), or (rc8.34.7) a RoCE port's GID table that could not be read
 * whole where no GID matched (niqlr_sys_find_gid's -errno), counts as a port that would qualify,
 * with that device's score: if it would have been the choice, the pick fails with its errno
 * (scan_reason); if a port read earlier already outranks it, or one read later does, it changes
 * nothing (rc8.34 review: rc8.34's first candidate failed the whole auto pick for any device, even
 * one that could not win). */
static int
pick_from(niql_remote_domain *d, struct niqlr_verbs_dom *v, char (*names)[64], int n, int *err) {
    const char *root = d->o.sys_root;
    if (n <= 0) {
        return NIQL_REMOTE_R_NO_DEVICE;
    }
    int best = -1, best_score = -1, seen_dev = 0, seen_active = 0, best_port = 0, best_gid = -1,
        best_link = 0, best_err = 0;
    for (int i = 0; i < n; ++i) {
        if (d->o.device && strcmp(d->o.device, names[i]) != 0) {
            continue;
        }
        seen_dev = 1;
        const int numa = niqlr_sys_dev_numa(root, names[i]);
        const int score = (d->cpu_numa >= 0 && numa == d->cpu_numa) ? 2 :
            (numa < 0 || d->cpu_numa < 0)                           ? 1 :
                                                                      0;
        int ports = niqlr_sys_ports(root, names[i]);
        if (ports < 0 && !niqlr_sys_absent(ports)) { /* not a device without ports */
            if (score > best_score) {
                best = -1;
                best_score = score;
                best_err = -ports;
            }
            continue;
        }
        for (int p = 1; p <= ports; ++p) {
            if (d->o.port > 0 && p != d->o.port) {
                continue;
            }
            int link;
            const int act = niqlr_sys_port_active(root, names[i], p, &link);
            if (act < 0 && !niqlr_sys_absent(act)) { /* not a port that is not there */
                if (score > best_score) {
                    best = -1;
                    best_score = score;
                    best_err = -act;
                }
                continue;
            }
            if (act != 1) {
                continue;
            }
            seen_active = 1;
            int gid = d->o.gid_index;
            if (link == 2) {
                if (gid < 0) {
                    gid = niqlr_sys_find_gid(root, names[i], p, d->o.local_ip);
                    /* rc8.34.7 (#21362 CodeRabbit 4986737122): a GID table that could not be
                     * read whole, without a match, counts as a port that would qualify, as an
                     * unreadable port state does (rc8.34.6: a port without the GID, no-gid) */
                    if (gid < 0 && gid != -ENOENT) {
                        if (score > best_score) {
                            best = -1;
                            best_score = score;
                            best_err = -gid;
                        }
                        continue;
                    }
                }
                if (gid < 0) {
                    continue;
                }
            } else if (gid < 0) {
                gid = 0;
            }
            if (score > best_score) {
                best = i;
                best_score = score;
                best_port = p;
                best_gid = gid;
                best_link = link;
                best_err = 0;
            }
        }
    }
    if (best_err) { /* the choice would have been a port that could not be read */
        *err = best_err;
        return scan_reason(-best_err);
    }
    if (!seen_dev) {
        return NIQL_REMOTE_R_NO_DEVICE;
    }
    if (!seen_active) {
        return NIQL_REMOTE_R_NO_PORT;
    }
    if (best < 0) {
        return NIQL_REMOTE_R_NO_GID;
    }
    snprintf(v->dev, sizeof v->dev, "%s", names[best]);
    v->port = best_port;
    v->gid_index = best_gid;
    v->link_layer = best_link;
    v->numa = niqlr_sys_dev_numa(root, names[best]);
    return NIQL_REMOTE_R_OK;
}

/* rc8.31 (#23525 18): a verbs call that returns its error (ibv_modify_qp, ibv_query_port) as
 * -errno. Its return value is the error; errno need not hold it (a provider's own argument check
 * returns EINVAL and leaves errno as it was). rdma-core's providers return a positive errno; one
 * that returns it negated is taken as it is; errno is read only for an old provider's -1. */
static int
verbs_rc(int rc) {
    return rc > 0 ? -rc : rc < -1 ? rc : errno > 0 ? -errno : -EIO;
}

void
niqlr_verbs_domain_open(niql_remote_domain *d) {
    niql_remote_info *in = &d->info;
    in->memlock_kib = niqlr_sys_memlock_kib();
    if (in->memlock_kib < memlock_need_kib(d)) {
        reason(d, NIQL_REMOTE_R_MEMLOCK, 0);
        return;
    }
    struct niqlr_verbs_dom *v = calloc(1, sizeof *v);
    if (!v) {
        reason(d, NIQL_REMOTE_R_RESOURCES, ENOMEM);
        return;
    }
    v->vector = v->irq = v->irq_cpu = -1;
    int r = load(&v->I, d->o.verbs_lib);
    if (r < 0) {
        reason(d, NIQL_REMOTE_R_LIBRARY, r);
        free_dom(v);
        return;
    }
    int err = 0;
    int why = pick(d, v, &err);
    if (why != NIQL_REMOTE_R_OK) {
        reason(d, why, err);
        free_dom(v);
        return;
    }
    int num = 0;
    v->list = v->I.get_device_list(&num);
    for (int i = 0; v->list && i < num; ++i) {
        if (!strcmp(v->I.get_device_name(v->list[i]), v->dev)) {
            v->ctx = v->I.open_device(v->list[i]);
        }
    }
    if (!v->ctx) {
        reason(d, NIQL_REMOTE_R_OPEN, errno);
        free_dom(v);
        return;
    }
    struct ibv_port_attr pa;
    memset(&pa, 0, sizeof pa);
    const int qr = v->I.query_port(v->ctx, (uint8_t)v->port, &pa);
    if (qr != 0 || pa.state != IBV_PORT_ACTIVE) { /* a port that is not ACTIVE has no error */
        reason(d, NIQL_REMOTE_R_NO_PORT, qr ? -verbs_rc(qr) : 0);
        free_dom(v);
        return;
    }
    v->lid = pa.lid;
    v->mtu = pa.active_mtu;
    v->max_msg = pa.max_msg_sz;
    if (pa.link_layer == IBV_LINK_LAYER_ETHERNET) {
        v->link_layer = 2;
    } else if (pa.link_layer == IBV_LINK_LAYER_INFINIBAND) {
        v->link_layer = 1;
    }
    static const uint8_t zero_gid[16];
    if (v->I.query_gid(v->ctx, (uint8_t)v->port, v->gid_index, &v->gid) != 0 ||
        (v->link_layer == 2 && !memcmp(v->gid.raw, zero_gid, 16))) { /* RoCE needs a real GID */
        reason(d, NIQL_REMOTE_R_NO_GID, errno);
        free_dom(v);
        return;
    }
    port_class(d, v);
    v->pd = v->I.alloc_pd(v->ctx);
    if (!v->pd) {
        reason(d, NIQL_REMOTE_R_RESOURCES, errno);
        free_dom(v);
        return;
    }
    /* The completion vector: forced, else the one whose IRQ is on our CPU. */
    int irqs[NIQLR_MAX_VECTORS], cpus[NIQLR_MAX_VECTORS];
    v->num_vectors = niqlr_sys_vectors(d->o.sys_root, v->dev, irqs, cpus, NIQLR_MAX_VECTORS);
    int nv = v->ctx->num_comp_vectors;
    if (d->o.comp_vector >= 0) {
        if (d->o.comp_vector >= nv) {
            reason(d, NIQL_REMOTE_R_RESOURCES, EINVAL);
            free_dom(v);
            return;
        }
        v->vector = d->o.comp_vector;
    } else if (d->cpu >= 0) {
        for (int k = 0; k < v->num_vectors && k < nv; ++k) {
            if (cpus[k] == d->cpu) {
                v->vector = k;
                break;
            }
        }
    } else if (d->o.flags & NIQL_REMOTE_F_PARK_ON_IRQ_CPU) {
        /* Unpinned receiver: a vector CPU in its affinity, where it will park. */
        int c = -1;
        int k = niqlr_sys_park_vector(
            d->o.sys_root, cpus, v->num_vectors < nv ? v->num_vectors : nv, v->numa, &c);
        if (k >= 0) {
            v->vector = k;
            d->cpu = d->park_cpu = c;
            d->cpu_numa = niqlr_sys_cpu_numa(d->o.sys_root, c);
            in->park_cpu = c;
            in->cpu = c;
            in->cpu_numa = d->cpu_numa;
        }
    }
    if (v->vector < 0) {
        v->vector = 0;
    }
    if (v->vector < v->num_vectors) {
        v->irq = irqs[v->vector];
        v->irq_cpu = cpus[v->vector];
    }
    v->affine = d->cpu >= 0 && v->irq_cpu == d->cpu;
    d->vd = v;
    reason(d, NIQL_REMOTE_R_OK, 0);
    d->offers |= NIQL_REMOTE_VERBS; /* for sending, whenever the device works */
    /* Does a receiver here want VERBS? (verbs_reason then says why not) */
    int want = 1;
    if (d->o.flags & NIQL_REMOTE_F_AFFINE_ONLY) {
        if (d->cpu < 0) {
            want = 0;
            reason(d, NIQL_REMOTE_R_NO_CPU, 0);
        } else if (!v->affine) {
            want = 0;
            reason(d, NIQL_REMOTE_R_NOT_AFFINE, 0);
        }
    }
    if (want && (d->o.flags & NIQL_REMOTE_F_NUMA_ONLY) && v->numa >= 0 && d->cpu_numa >= 0 &&
        v->numa != d->cpu_numa) {
        want = 0;
        reason(d, NIQL_REMOTE_R_NOT_NUMA, 0);
    }
    if (want) {
        d->wants |= NIQL_REMOTE_VERBS;
    }
    snprintf(in->device, sizeof in->device, "%s", v->dev);
    in->port = v->port;
    in->gid_index = v->gid_index;
    in->link_layer = v->link_layer;
    in->comp_vector = v->vector;
    in->irq = v->irq;
    in->irq_cpu = v->irq_cpu;
    in->affine = v->affine;
    in->device_numa = v->numa;
    in->mtu = (uint32_t)v->mtu;
}

void
niqlr_verbs_domain_close(niql_remote_domain *d) {
    free_dom(d->vd);
    d->vd = NULL;
}

void
niqlr_verbs_ep_close(niql_remote *ep) {
    struct niqlr_verbs_ep *e = ep->ve;
    if (!e) {
        return;
    }
    niqlr_ibv *I = &ep->d->vd->I;
    if (e->unacked && e->rcq) {
        I->ack_cq_events(e->rcq, e->unacked);
    }
    if (e->qp) {
        I->destroy_qp(e->qp);
    }
    if (e->rcq && e->rcq != e->scq) {
        I->destroy_cq(e->rcq);
    }
    if (e->scq) {
        I->destroy_cq(e->scq);
    }
    if (e->mr) {
        I->dereg_mr(e->mr);
    }
    free(e->ring);
    if (e->ch) {
        I->destroy_comp_channel(e->ch);
    }
    free(e);
    ep->ve = NULL;
}

static int
post_recv(niql_remote *ep, uint32_t i) {
    struct niqlr_verbs_ep *e = ep->ve;
    struct ibv_sge sge = {
        .addr = (uintptr_t)(e->ring + (size_t)i * e->slot), .length = e->slot, .lkey = e->mr->lkey};
    struct ibv_recv_wr *bad = NULL, wr = {.wr_id = i, .sg_list = &sge, .num_sge = 1};
    int rc = ibv_post_recv(e->qp, &wr, &bad);
    return rc ? -rc : 0;
}

static int
qp_init(niql_remote_domain *d, struct ibv_qp *qp);

int
niqlr_verbs_ep_open(niql_remote *ep) {
    niql_remote_domain *d = ep->d;
    struct niqlr_verbs_dom *v = d->vd;
    if (!v) {
        return -ENODEV;
    }
    struct niqlr_verbs_ep *e = calloc(1, sizeof *e);
    if (!e) {
        return -ENOMEM;
    }
    ep->ve = e;
    niqlr_ibv *I = &v->I;
    int recv = (ep->role & NIQL_REMOTE_ROLE_RECV) != 0;
    int r = 0;
    e->send_depth = d->o.send_depth;
    e->sig_every = e->send_depth / 4 ? e->send_depth / 4 : 1;
    if (recv) {
        e->ch = I->create_comp_channel(v->ctx);
        if (!e->ch) {
            goto sys_fail;
        }
    }
    /* A receiving endpoint's send CQ is on its channel, armed (solicited-only) only behind
     * a liveness marker, so a failed marker wakes the receive and a successful send never does. */
    e->scq = I->create_cq(v->ctx, (int)e->send_depth, NULL, recv ? e->ch : NULL, v->vector);
    if (!e->scq) {
        goto sys_fail;
    }
    if (recv) {
        e->depth = d->o.recv_depth;
        e->rcq = I->create_cq(v->ctx, (int)e->depth + 1, NULL, e->ch, v->vector);
        if (!e->rcq) {
            goto sys_fail;
        }
    } else {
        e->rcq = e->scq;
    }
    struct ibv_qp_init_attr ia = {.send_cq = e->scq,
                                  .recv_cq = e->rcq,
                                  .cap = {.max_send_wr = e->send_depth,
                                          .max_recv_wr = recv ? e->depth : 1,
                                          .max_send_sge = 1,
                                          .max_recv_sge = 1,
                                          .max_inline_data = ep->max_msg},
                                  .qp_type = IBV_QPT_RC,
                                  .sq_sig_all = 0};
    e->qp = I->create_qp(v->pd, &ia);
    if (!e->qp) {
        goto sys_fail;
    }
    e->max_inline = ia.cap.max_inline_data;
    if (e->max_inline < ep->max_msg) {
        r = -EMSGSIZE;
        goto fail;
    }
    if ((r = qp_init(d, e->qp)) < 0) { /* rc8.31: modify_qp's own error, not errno's */
        goto fail;
    }
    if (recv) {
        e->slot = (ep->max_msg + 63u) & ~63u;
        if (!e->slot) {
            e->slot = 64;
        }
        size_t bytes = (size_t)e->slot * e->depth;
        long page = sysconf(_SC_PAGESIZE);
        size_t align = page > 0 ? (size_t)page : 4096;
        e->ring = aligned_alloc(align, (bytes + align - 1) / align * align);
        if (!e->ring) {
            r = -ENOMEM;
            goto fail;
        }
        memset(e->ring, 0, bytes);
        e->mr = I->reg_mr(v->pd, e->ring, bytes, IBV_ACCESS_LOCAL_WRITE);
        if (!e->mr) {
            goto sys_fail;
        }
        for (uint32_t i = 0; i < e->depth; ++i) {
            if ((r = post_recv(ep, i)) < 0) {
                goto fail;
            }
        }
    }
    uint32_t psn;
    if ((r = niqlr_random(&psn, sizeof psn)) < 0) {
        goto fail;
    }
    e->psn = psn & 0xffffffu;
    return 0;
sys_fail:
    r = errno ? -errno : -ENOMEM;
fail:
    d->info.verbs_errno = -r;
    niqlr_verbs_ep_close(ep);
    return r;
}

/* rc8.34.5 (fabric ports, piece 2): a whole number 0 to max at s, after leading spaces, ending at a
 * space, newline or the end; -1 otherwise. */
static long
class_value(const char *s, long max) {
    while (*s == ' ') {
        ++s;
    }
    char *end;
    errno = 0;
    const long x = isdigit((unsigned char)*s) ? strtol(s, &end, 10) : -1;
    return x < 0 || x > max || errno || (*end && *end != ' ' && *end != '\n') ? -1 : x;
}

/* rc8.34.5 (fabric ports, piece 2): the class NCCL's own queue pairs take, so that NIQL's RDMA
 * shares the job's (Spectrum-X runs a lossless, congestion-controlled class: NCCL_IB_TC=96 in
 * production). The traffic class: NCCL_IB_TC (the environment or NCCL's configuration files,
 * niqlr_nccl_value), else the port's configured default: the RDMA CM's default ToS (configfs, where
 * root made the device's group), else the device's tc setting
 * (/sys/class/infiniband/<dev>/tc/<port>/traffic_class, "Global tclass=N" once set); else 0. The
 * service level: NCCL_IB_SL, else 0, NCCL's default too. All read-only, none needs privilege. A
 * value out of range is no value (a warning). rc8.34.4 sent class 0 and level 0 always. */
static void
port_class(niql_remote_domain *d, struct niqlr_verbs_dom *v) {
    const char *root = d->o.sys_root;
    char b[1024], path[256], t[128];
    const char *from = "no setting";
    v->tc = v->sl = 0;
    const char *e = niqlr_nccl_value(root, "NCCL_IB_TC", b, sizeof b);
    long x = e && *e ? class_value(e, 255) : -1;
    if (x >= 0) {
        v->tc = (int)x;
        from = "NCCL_IB_TC";
    } else {
        if (e && *e) {
            niql__log(NIQL_LOG_WARN,
                      "niql_remote: verbs: NCCL_IB_TC \"%.32s\" is no class (0 to 255)",
                      e);
        }
        snprintf(path,
                 sizeof path,
                 "/sys/kernel/config/rdma_cm/%s/ports/%d/default_roce_tos",
                 v->dev,
                 v->port);
        x = niqlr_sys_read(root, path, t, sizeof t) > 0 ? class_value(t, 255) : -1;
        if (x >= 0) {
            v->tc = (int)x;
            from = "the RDMA CM's default ToS";
        } else {
            snprintf(
                path, sizeof path, "/sys/class/infiniband/%s/tc/%d/traffic_class", v->dev, v->port);
            const int got = niqlr_sys_read(root, path, t, sizeof t);
            const char *c = got > 0 ? strstr(t, "tclass=") : NULL;
            x = c ? class_value(c + 7, 255) : got > 0 ? class_value(t, 255) : -1;
            if (x >= 0) {
                v->tc = (int)x;
                from = "the device's tc setting";
            }
        }
    }
    e = niqlr_nccl_value(root, "NCCL_IB_SL", b, sizeof b);
    x = e && *e ? class_value(e, 15) : -1;
    if (x >= 0) {
        v->sl = (int)x;
    } else if (e && *e) {
        niql__log(NIQL_LOG_WARN,
                  "niql_remote: verbs: NCCL_IB_SL \"%.32s\" is no service level (0 to 15)",
                  e);
    }
    niql__log(NIQL_LOG_INFO,
              "niql_remote: verbs: %s port %d: traffic class %d (%s), service level %d%s",
              v->dev,
              v->port,
              v->tc,
              from,
              v->sl,
              v->sl ? " (NCCL_IB_SL)" : "");
}

/* An RC queue pair to INIT: SEND/RECV only, no remote memory access. 0 or -errno. */
static int
qp_init(niql_remote_domain *d, struct ibv_qp *qp) {
    struct niqlr_verbs_dom *v = d->vd;
    struct ibv_qp_attr a = {.qp_state = IBV_QPS_INIT,
                            .qp_access_flags = 0, /* SEND/RECV only: no remote memory access */
                            .pkey_index = 0,
                            .port_num = (uint8_t)v->port};
    const int rc = v->I.modify_qp(
        qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
    return rc ? verbs_rc(rc) : 0;
}

/* An RC queue pair from INIT to RTS toward peer: RTR, then RTS. The path MTU is the smaller of
 * the two ports'. RoCE is routed by GID; InfiniBand by LID, with a GRH only across subnets. 0 or
 * -errno. */
static int
qp_rts(niql_remote_domain *d, struct ibv_qp *qp, uint32_t my_psn, const niqlr_rl_addr *peer) {
    struct niqlr_verbs_dom *v = d->vd;
    struct ibv_qp_attr a = {.qp_state = IBV_QPS_RTR,
                            .path_mtu = (enum ibv_mtu)(v->mtu < peer->mtu ? v->mtu : peer->mtu),
                            .rq_psn = peer->psn,
                            .dest_qp_num = peer->qpn,
                            .ah_attr = {.sl = (uint8_t)v->sl, .port_num = (uint8_t)v->port},
                            .max_dest_rd_atomic = 0,
                            .min_rnr_timer = 12}; /* 0.64 ms */
    if (v->link_layer == 2) { /* RoCE: always routed by GID */
        a.ah_attr.is_global = 1;
        memcpy(a.ah_attr.grh.dgid.raw, peer->gid, 16);
        a.ah_attr.grh.sgid_index = (uint8_t)v->gid_index;
        a.ah_attr.grh.hop_limit = 64;
        a.ah_attr.grh.traffic_class = (uint8_t)v->tc;
    } else { /* InfiniBand: LID; a GRH only across subnets */
        a.ah_attr.dlid = peer->lid;
        if (peer->gid_valid && memcmp(peer->gid, v->gid.raw, 8) != 0) {
            a.ah_attr.is_global = 1;
            memcpy(a.ah_attr.grh.dgid.raw, peer->gid, 16);
            a.ah_attr.grh.sgid_index = (uint8_t)v->gid_index;
            a.ah_attr.grh.hop_limit = 64;
            a.ah_attr.grh.traffic_class = (uint8_t)v->tc;
        }
    }
    niqlr_ibv *I = &v->I;
    int rc = I->modify_qp(qp,
                          &a,
                          IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                              IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER);
    if (rc) {
        return verbs_rc(rc);
    }
    a = (struct ibv_qp_attr){.qp_state = IBV_QPS_RTS,
                             .sq_psn = my_psn,
                             .max_rd_atomic = 0,
                             .timeout = (uint8_t)(d->o.ack_timeout < 0 ? 14 : d->o.ack_timeout),
                             .retry_cnt = (uint8_t)(d->o.retry_cnt < 0 ? 7 : d->o.retry_cnt),
                             .rnr_retry = (uint8_t)(d->o.rnr_retry < 0 ? 7 : d->o.rnr_retry)};
    rc = I->modify_qp(qp,
                      &a,
                      IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                          IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC);
    return rc ? verbs_rc(rc) : 0;
}

/* This domain's port as a peer addresses queue pair qpn, which starts at psn. */
static void
own_addr(const niql_remote_domain *d, uint32_t qpn, uint32_t psn, niqlr_rl_addr *out) {
    const struct niqlr_verbs_dom *v = d->vd;
    static const uint8_t zero[16];
    memset(out, 0, sizeof *out);
    out->qpn = qpn;
    out->psn = psn;
    out->lid = (uint16_t)v->lid;
    out->link_layer = (uint8_t)v->link_layer;
    out->mtu = (uint8_t)v->mtu;
    out->port = (uint8_t)v->port;
    out->gid_valid = memcmp(v->gid.raw, zero, 16) != 0;
    memcpy(out->gid, v->gid.raw, 16);
}

void
niqlr_verbs_blob(const niql_remote *ep, niqlr_blob *b) {
    const struct niqlr_verbs_dom *v = ep->d->vd;
    const struct niqlr_verbs_ep *e = ep->ve;
    if (!v || !e) {
        return;
    }
    b->qpn = e->qp->qp_num;
    b->psn = e->psn;
    b->lid = (uint16_t)v->lid;
    b->link_layer = (uint8_t)v->link_layer;
    b->mtu = (uint8_t)v->mtu;
    b->port = (uint8_t)v->port;
    static const uint8_t zero[16];
    b->gid_valid = memcmp(v->gid.raw, zero, 16) != 0;
    memcpy(b->gid, v->gid.raw, 16);
}

int
niqlr_verbs_connect(niql_remote *ep, const niqlr_blob *mine, const niqlr_blob *peer) {
    struct niqlr_verbs_ep *e = ep->ve;
    if (!ep->d->vd || !e) {
        return -ENODEV;
    }
    /* mine carries this port's MTU: the path takes the smaller of the two. */
    niqlr_rl_addr p = {.qpn = peer->qpn,
                       .psn = peer->psn,
                       .lid = peer->lid,
                       .link_layer = peer->link_layer,
                       .mtu = mine->mtu < peer->mtu ? mine->mtu : peer->mtu,
                       .port = peer->port,
                       .gid_valid = peer->gid_valid};
    memcpy(p.gid, peer->gid, 16);
    return qp_rts(ep->d, e->qp, e->psn, &p);
}

/* Reap send completions without blocking. 0, or -ECONNRESET on an error
 * completion (the QP is then in the error state). */
static int
reap(niql_remote *ep) {
    struct niqlr_verbs_ep *e = ep->ve;
    struct ibv_wc wc[8];
    for (;;) {
        int n = ibv_poll_cq(e->scq, 8, wc);
        if (n < 0) {
            return -EIO;
        }
        for (int i = 0; i < n; ++i) {
            if (wc[i].status != IBV_WC_SUCCESS) {
                e->last_status = (int)wc[i].status;
                return -ECONNRESET;
            }
            ep->st.send_reaped++;
            if (wc[i].wr_id > e->done_upto) {
                e->done_upto = wc[i].wr_id;
            }
        }
        if (n < 8) {
            return 0;
        }
    }
}

/* One inline SEND, by the rules below. */
int
niqlr_verbs_send(niql_remote *ep, const void *buf, uint32_t len, int defer) {
    struct niqlr_verbs_ep *e = ep->ve;
    uint64_t id = e->posted + 1;
    int sig = id % e->sig_every == 0;
    /* A full queue always polls first. A batch (defer) polls for a signaled
     * post after its last post (niqlr_verbs_reap_deferred); done_upto is then
     * older here, which only makes the full and last-slot checks earlier. */
    if ((sig && !defer) || id - e->done_upto >= e->send_depth) {
        int r = reap(ep);
        if (r < 0) {
            return r;
        }
        if (id - e->done_upto >= e->send_depth) {
            return -EAGAIN;
        }
    }
    /* The last free slot is always signaled, so the queue can drain. */
    if (id - e->done_upto == e->send_depth - 1) {
        sig = 1;
    }
    struct ibv_sge sge = {.addr = (uintptr_t)buf, .length = len, .lkey = 0};
    struct ibv_send_wr *bad = NULL;
    struct ibv_send_wr wr = {
        .wr_id = id,
        .sg_list = len ? &sge : NULL,
        .num_sge = len ? 1 : 0,
        .opcode = IBV_WR_SEND,
        .send_flags = IBV_SEND_INLINE | (sig ? IBV_SEND_SIGNALED : 0),
    };
    int rc = ibv_post_send(e->qp, &wr, &bad);
    if (rc) {
        return rc == ENOMEM ? -EAGAIN : -rc;
    }
    e->posted = id;
    if (sig) {
        e->last_sig = id;
        ep->st.send_signaled++;
        if (defer) {
            e->reap_due = 1;
        }
    }
    return 0;
}

int
niqlr_verbs_reap_deferred(niql_remote *ep) {
    struct niqlr_verbs_ep *e = ep->ve;
    if (!e->reap_due) {
        return 0;
    }
    e->reap_due = 0;
    return reap(ep);
}

/* RC completes in order, so the newest send's completion means every earlier
 * send has reached the peer. An unsignaled newest send gets a signaled
 * zero-length marker behind it. Its slot is free: the last free slot is
 * always signaled, so a queue whose newest send is unsignaled is not full.
 * The wait is a reap loop with naps of 20 us doubling to 1 ms (a teardown
 * path: the send CQ has no channel to sleep on). */
int
niqlr_verbs_flush(niql_remote *ep, uint64_t deadline_ns) {
    struct niqlr_verbs_ep *e = ep->ve;
    int r = reap(ep);
    if (r < 0) {
        return r;
    }
    if (e->done_upto >= e->posted) {
        return 0;
    }
    if (e->last_sig != e->posted) {
        uint64_t id = e->posted + 1;
        struct ibv_send_wr *bad = NULL;
        struct ibv_send_wr wr = {
            .wr_id = id,
            .opcode = IBV_WR_SEND_WITH_IMM,
            .send_flags = IBV_SEND_INLINE | IBV_SEND_SIGNALED,
            .imm_data = htonl(NIQLR_FLUSH_IMM),
        };
        int rc = ibv_post_send(e->qp, &wr, &bad);
        if (rc) {
            return rc == ENOMEM ? -EAGAIN : -rc;
        }
        e->posted = e->last_sig = id;
        ep->st.send_signaled++;
        ep->st.flush_markers++;
    }
    uint64_t target = e->posted, nap = 20000;
    for (;;) {
        r = reap(ep);
        if (r < 0) {
            return r;
        }
        if (e->done_upto >= target) {
            return 0;
        }
        uint64_t now = niql__monotonic_ns();
        if (deadline_ns != NIQL_FOREVER && now >= deadline_ns) {
            return -ETIMEDOUT;
        }
        uint64_t ns =
            deadline_ns != NIQL_FOREVER && deadline_ns - now < nap ? deadline_ns - now : nap;
        struct timespec ts = {(time_t)(ns / 1000000000ull), (long)(ns % 1000000000ull)};
        nanosleep(&ts, NULL);
        if (nap < 1000000) {
            nap *= 2;
        }
    }
}

/* Liveness (niql_remote_set_liveness). The marker is a flush marker, so the peer's NIQL
 * reposts its receive and discards it. The send CQ is on the receive's channel and is armed
 * (solicited-only) behind each marker, so a failed marker wakes the receive at once and a
 * successful one raises no event; nothing needs a look. A dead peer's retries end in about 0.5 s by
 * the IB formula at the defaults (ack_timeout 14, retry_cnt 7), and can take several seconds on a
 * RoCE fabric. The next marker is due one gap after the last was posted, so the wake that finds its
 * acknowledgement posts the next one: one wake per probe. A stalled peer's RNR keeps a marker
 * outstanding, and the receive then checks it once per gap. */
#define NIQLR_LIVE_RETRY_NS 100000000ull /* a full send queue: try the marker after this */
#define NIQLR_LIVE_MAX_GAP_NS 30000000000ull

int
niqlr_verbs_live(niql_remote *ep, uint64_t now, uint64_t *wake) {
    struct niqlr_verbs_ep *e = ep->ve;
    int r = reap(ep);
    if (r < 0) {
        if (e->live_marker) {
            ep->st.live_failures++;
        }
        return r;
    }
    if (e->live_marker && e->done_upto >= e->live_marker) { /* acknowledged: the peer is there */
        e->live_marker = 0;
        /* rc8.30: a restart after the marker was posted (a message, niql_remote_recv) set the
         * schedule anew; it stands, and the backoff waits for a marker of its own. rc8.32 (#21362
         * I1): a restart at the marker's own reading counts as after it. A marker is posted only
         * once now >= live_next, and every restart sets live_next a whole idle gap (1 ms or more)
         * ahead, so a marker never follows a restart within the same reading: equal readings mean
         * the restart came second. */
        if (ep->live_restart < e->live_posted) {
            uint64_t gap = ep->live_gap;
            ep->live_gap =
                ep->live_gap < NIQLR_LIVE_MAX_GAP_NS / 2 ? ep->live_gap * 2 : NIQLR_LIVE_MAX_GAP_NS;
            if (ep->live_gap < ep->live_idle) {
                ep->live_gap = ep->live_idle;
            }
            ep->live_next = niql__add_sat(e->live_posted, gap); /* rc8.31: saturating */
        }
    }
    if (!e->live_marker && now >= ep->live_next) {
        uint64_t id = e->posted + 1;
        /* Never the last free slot (kept for a signaled send); a busy queue's own completions
         * will show a dead peer, so try again later. */
        int rc = id - e->done_upto >= e->send_depth - 1 ? ENOMEM : 0;
        if (!rc) {
            struct ibv_send_wr *bad = NULL;
            struct ibv_send_wr wr = {
                .wr_id = id,
                .opcode = IBV_WR_SEND_WITH_IMM,
                .send_flags = IBV_SEND_INLINE | IBV_SEND_SIGNALED,
                .imm_data = htonl(NIQLR_FLUSH_IMM),
            };
            rc = ibv_post_send(e->qp, &wr, &bad);
        }
        if (rc == ENOMEM) {
            ep->live_next = now + NIQLR_LIVE_RETRY_NS;
        } else if (rc) {
            return -rc;
        } else {
            e->posted = e->last_sig = id;
            e->live_marker = id;
            e->live_posted = now;
            ep->st.send_signaled++;
            ep->st.live_probes++;
            /* Arm for a failure, then re-check: one may have landed before the arm. */
            rc = ibv_req_notify_cq(e->scq, 1);
            if (rc) {
                return -rc;
            }
            r = reap(ep);
            if (r < 0) {
                ep->st.live_failures++;
                return r;
            }
        }
    }
    if (e->live_marker) { /* a failure wakes the receive; otherwise check at the next due */
        uint64_t due = niql__add_sat(e->live_posted, ep->live_gap);
        *wake = due > now ? due : niql__add_sat(now, ep->live_gap);
    } else {
        *wake = ep->live_next;
    }
    return 0;
}

/* The ordered close (niql_remote_close_ordered). A goodbye is a signaled send behind every
 * earlier one, so its acknowledgement says they all arrived (RC completes in order); no flush is
 * needed first. 0 posted (*id its wr_id), -EAGAIN the send queue is full (reap and try again), or
 * -errno. */
static int
post_bye(niql_remote *ep, uint64_t *id) {
    struct niqlr_verbs_ep *e = ep->ve;
    int r = reap(ep);
    if (r < 0) {
        return r;
    }
    uint64_t next = e->posted + 1;
    if (next - e->done_upto >= e->send_depth) {
        return -EAGAIN;
    }
    struct ibv_send_wr *bad = NULL;
    struct ibv_send_wr wr = {
        .wr_id = next,
        .opcode = IBV_WR_SEND_WITH_IMM,
        .send_flags = IBV_SEND_INLINE | IBV_SEND_SIGNALED,
        .imm_data = htonl(NIQLR_BYE_IMM),
    };
    int rc = ibv_post_send(e->qp, &wr, &bad);
    if (rc) {
        return rc == ENOMEM ? -EAGAIN : -rc;
    }
    e->posted = e->last_sig = *id = next;
    ep->st.send_signaled++;
    return 0;
}

/* The goodbye flows wherever the pair's data does. This end posts one when it sends and
 * its peer receives; it waits for the peer's when it receives and the peer sends. A pair that sends
 * and receives does both (the exchange); a one-directional pair (wake-only too) one each. */
static int
bye_own(const niql_remote *ep) {
    return (ep->role & NIQL_REMOTE_ROLE_SEND) && (ep->peer_role & NIQL_REMOTE_ROLE_RECV);
}

static int
bye_theirs(const niql_remote *ep) {
    return (ep->role & NIQL_REMOTE_ROLE_RECV) && (ep->peer_role & NIQL_REMOTE_ROLE_SEND);
}

/* One look at an endpoint in the exchange: post its goodbye if it owes one; drop what the peer
 * still sends (its receive reposted, so a peer that sends more before its goodbye never meets RNR)
 * until the peer's goodbye, if one is due; and reap. 0 done, 1 not yet, or -errno. */
static int
bye_step(niql_remote *ep, uint64_t *id) {
    struct niqlr_verbs_ep *e = ep->ve;
    int r, own = bye_own(ep), theirs = bye_theirs(ep);
    if (own && !*id && (r = post_bye(ep, id)) < 0 && r != -EAGAIN) {
        return r;
    }
    /* At most a ring's worth per look, so a peer that keeps sending cannot hold the caller's loop
     * past its deadline (the peer's RNR retries wait meanwhile). */
    for (uint32_t k = 0; theirs && !e->peer_bye && k < e->depth; ++k) {
        struct ibv_wc wc;
        int n = ibv_poll_cq(e->rcq, 1, &wc);
        if (n < 0) {
            return -EIO;
        }
        if (n == 0) {
            break;
        }
        if (wc.status != IBV_WC_SUCCESS) {
            e->last_status = (int)wc.status;
            return -ECONNRESET;
        }
        if ((uint32_t)wc.wr_id >= e->depth) {
            return -EPROTO;
        }
        if ((wc.wc_flags & IBV_WC_WITH_IMM) && wc.imm_data == htonl(NIQLR_BYE_IMM)) {
            e->peer_bye = 1;
        }
        if ((r = post_recv(ep, (uint32_t)wc.wr_id)) < 0) {
            return r;
        }
    }
    if (own && (r = reap(ep)) < 0) {
        return r;
    }
    return (!own || (*id && e->done_upto >= *id)) && (!theirs || e->peer_bye) ? 0 : 1;
}

/* The exchange for n endpoints at once: every goodbye is posted before anything waits, so ranks
 * that close shared pairs in different orders never wait on one another. A teardown path: rounds
 * over the endpoints with naps of 20 us doubling to 1 ms, as niqlr_verbs_flush. */
void
niqlr_verbs_bye_all(niql_remote *const *eps, uint32_t n, uint64_t deadline_ns, int32_t *codes) {
    uint64_t *ids = calloc(n ? n : 1, sizeof *ids);
    for (uint32_t i = 0; i < n; ++i) {
        niql_remote *ep = eps[i];
        struct niqlr_verbs_ep *e = ep->ve;
        codes[i] = 1;
        if (!ids) {
            codes[i] = -ENOMEM;
        } else if (ep->connected < 0 && !e->peer_bye) {
            codes[i] = ep->failure;
        } else if (e->have_pend) { /* a peeked message nobody read: dropped */
            e->have_pend = 0;
            if (e->pend.status != IBV_WC_SUCCESS) {
                codes[i] = -ECONNRESET;
            } else if ((uint32_t)e->pend.wr_id < e->depth) {
                int r = post_recv(ep, (uint32_t)e->pend.wr_id);
                codes[i] = r < 0 ? r : 1;
            }
        }
    }
    for (uint32_t i = 0; ids && i < n; ++i) { /* every goodbye first */
        if (codes[i] == 1 && bye_own(eps[i])) {
            int r = post_bye(eps[i], &ids[i]);
            if (r < 0 && r != -EAGAIN) {
                codes[i] = r;
            }
        }
    }
    uint64_t nap = 20000;
    while (ids) {
        int left = 0;
        for (uint32_t i = 0; i < n; ++i) {
            if (codes[i] == 1) {
                codes[i] = bye_step(eps[i], &ids[i]);
                left += codes[i] == 1;
            }
        }
        if (!left) {
            break;
        }
        uint64_t now = niql__monotonic_ns();
        if (deadline_ns != NIQL_FOREVER && now >= deadline_ns) {
            for (uint32_t i = 0; i < n; ++i) {
                if (codes[i] == 1) {
                    codes[i] = -ETIMEDOUT;
                }
            }
            break;
        }
        uint64_t ns =
            deadline_ns != NIQL_FOREVER && deadline_ns - now < nap ? deadline_ns - now : nap;
        struct timespec ts = {(time_t)(ns / 1000000000ull), (long)(ns % 1000000000ull)};
        nanosleep(&ts, NULL);
        if (nap < 1000000) {
            nap *= 2;
        }
    }
    free(ids);
}

int
niqlr_verbs_poll(niql_remote *ep, void *buf, uint32_t cap, uint32_t *len) {
    struct niqlr_verbs_ep *e = ep->ve;
    struct ibv_wc wc;
    if (e->have_pend) {
        wc = e->pend;
    } else {
        for (;;) {
            int n = ibv_poll_cq(e->rcq, 1, &wc);
            if (n < 0) {
                return -EIO;
            }
            if (n == 0) {
                return 0;
            }
            /* A goodbye ends the peer's sending (niql_remote_close_ordered): the receive
             * sees a hang-up, as a TCP peer's close gives. */
            if (wc.status == IBV_WC_SUCCESS && (wc.wc_flags & IBV_WC_WITH_IMM) &&
                wc.imm_data == htonl(NIQLR_BYE_IMM)) {
                if ((uint32_t)wc.wr_id >= e->depth) {
                    return -EPROTO;
                }
                e->peer_bye = 1;
                ep->st.hangups++;
                int p = post_recv(ep, (uint32_t)wc.wr_id);
                return p < 0 ? p : -ECONNRESET;
            }
            /* A flush marker: repost its receive and discard it (never a message). */
            if (wc.status != IBV_WC_SUCCESS || !(wc.wc_flags & IBV_WC_WITH_IMM) ||
                wc.imm_data != htonl(NIQLR_FLUSH_IMM)) {
                break;
            }
            if ((uint32_t)wc.wr_id >= e->depth) {
                return -EPROTO;
            }
            ep->st.markers++;
            int p = post_recv(ep, (uint32_t)wc.wr_id);
            if (p < 0) {
                return p;
            }
        }
    }
    if (!buf && !len) { /* peek: keep it for the next poll */
        e->pend = wc;
        e->have_pend = 1;
        return 1;
    }
    e->have_pend = 0;
    if (wc.status != IBV_WC_SUCCESS) {
        e->last_status = (int)wc.status;
        return -ECONNRESET;
    }
    uint32_t i = (uint32_t)wc.wr_id;
    if (i >= e->depth) {
        return -EPROTO;
    }
    int r = 1;
    if (wc.byte_len > cap) {
        r = -EMSGSIZE;
    } else {
        if (wc.byte_len) {
            memcpy(buf, e->ring + (size_t)i * e->slot, wc.byte_len);
        }
        *len = wc.byte_len;
    }
    int p = post_recv(ep, i);
    return p < 0 ? p : r;
}

int
niqlr_verbs_arm(niql_remote *ep) {
    int rc = ibv_req_notify_cq(ep->ve->rcq, 0);
    if (rc) {
        return -rc;
    }
    ep->ve->armed = 1;
    return 0;
}

/* Consume an event already queued on the channel, without blocking: for the
 * caller-polls-the-fd path, where nothing else would read it (a stale event
 * left there keeps the fd readable). Only while an arm is outstanding: one read
 * on the non-blocking fd of a caller that took the wait fd, else a zero-timeout
 * poll and a read. 1 consumed, 0 none, -errno. */
int
niqlr_verbs_drain_event(niql_remote *ep) {
    struct niqlr_verbs_ep *e = ep->ve;
    if (!e->armed || !e->ch) {
        return 0;
    }
    if (e->nb) { /* the read itself says whether one is there */
        int r = niqlr_verbs_event(ep);
        return r == -EAGAIN ? 0 : r < 0 ? r : 1;
    }
    struct pollfd pf = {.fd = e->ch->fd, .events = POLLIN, .revents = 0};
    int r = niql__poll(&pf, 1, NIQL_NO_WAIT);
    if (r <= 0) {
        return r;
    }
    r = niqlr_verbs_event(ep);
    return r < 0 ? r : 1;
}

int
niqlr_verbs_fd(const niql_remote *ep) {
    return ep->ve && ep->ve->ch ? ep->ve->ch->fd : -1;
}

void
niqlr_verbs_polled(const niql_remote *ep) {
    struct niqlr_verbs_ep *e = ep->ve;
    if (!e || !e->ch || e->nb) {
        return;
    }
    int fl = fcntl(e->ch->fd, F_GETFL);
    if (fl >= 0 && fcntl(e->ch->fd, F_SETFL, fl | O_NONBLOCK) == 0) {
        e->nb = 1;
    }
}

int
niqlr_verbs_nonblocking(const niql_remote *ep) {
    return ep->ve && ep->ve->nb;
}

int
niqlr_verbs_event(niql_remote *ep) {
    struct niqlr_verbs_ep *e = ep->ve;
    niqlr_ibv *I = &ep->d->vd->I;
    struct ibv_cq *cq;
    void *ctx;
    if (I->get_cq_event(e->ch, &cq, &ctx) != 0) {
        return errno == EINTR ? -EINTR : errno == EAGAIN ? -EAGAIN : -EIO;
    }
    if (cq == e->scq) { /* a failed liveness marker; the next reap reports it */
        I->ack_cq_events(e->scq, 1);
        return 0;
    }
    e->armed = 0; /* an event disarms the CQ */
    if (++e->unacked >= ACK_BATCH) {
        I->ack_cq_events(e->rcq, e->unacked);
        e->unacked = 0;
        ep->st.acks++;
    }
    return 0;
}

void
niqlr_verbs_info(const niql_remote *ep, niql_remote_info *out) {
    if (ep->ve) {
        out->max_inline = ep->ve->max_inline;
    }
}

/* ------------------------------------------------------------------------------------------- the
 * team's loopback (niql_team.c's LB: the writer finishes LB itself, with no publisher thread). Both
 * queue pairs are this process's, so the connect needs no wire handshake: each takes the other's
 * QPN and PSN, and the card's own LID or GID. */
struct niqlr_verbs_loop {
    niql_remote_domain *d;
    struct ibv_comp_channel *ch;
    struct ibv_cq *scq; /* the sends' completions: polled only, never armed */
    struct ibv_cq *rcq; /* the receives': on the channel, the only CQ that is armed */
    struct ibv_qp *tx, *rx;
    struct ibv_mr *src_mr, *dst_mr;
    uint8_t *src, *dst;
    size_t src_len, dst_len;
    uint32_t tx_psn, rx_psn;
    uint64_t next_id; /* the receive's wr_id: one copy at a time */
    uint32_t unacked; /* events read, not acknowledged yet */
    int armed; /* rcq armed and its event not consumed: one may be queued from the last copy */
    int dead; /* an error completion: the queue pairs are in error */
};

#define LOOP_DEPTH 4u /* outstanding work requests per queue: one copy, its send, the hello */

/* One of the loop's two queue pairs to RTS, toward the other on this same port. */
static int
loop_move(niqlr_verbs_loop *lp,
          struct ibv_qp *qp,
          uint32_t my_psn,
          uint32_t peer_qpn,
          uint32_t peer_psn) {
    niqlr_rl_addr self;
    own_addr(lp->d, peer_qpn, peer_psn, &self);
    int r = qp_init(lp->d, qp);
    return r < 0 ? r : qp_rts(lp->d, qp, my_psn, &self);
}

static int
loop_post(niqlr_verbs_loop *lp, size_t src_off, size_t dst_off, uint32_t len, uint64_t id) {
    struct ibv_sge rs = {
        .addr = (uintptr_t)(lp->dst + dst_off), .length = len, .lkey = lp->dst_mr->lkey};
    struct ibv_recv_wr rw = {.wr_id = id, .sg_list = &rs, .num_sge = 1}, *rbad = NULL;
    int rc = ibv_post_recv(lp->rx, &rw, &rbad);
    if (rc) {
        return -rc;
    }
    struct ibv_sge ss = {
        .addr = (uintptr_t)(lp->src + src_off), .length = len, .lkey = lp->src_mr->lkey};
    struct ibv_send_wr sw = {.wr_id = id,
                             .sg_list = &ss,
                             .num_sge = len ? 1 : 0,
                             .opcode = IBV_WR_SEND,
                             .send_flags = IBV_SEND_SIGNALED},
                       *sbad = NULL;
    rc = ibv_post_send(lp->tx, &sw, &sbad);
    if (rc) {
        /* rc8.32 (#23525 N5): the receive is posted and cannot be taken back, so the next copy's
         * SEND would land in it: the loop is dead (the next copy refuses before posting). */
        lp->dead = 1;
        return -rc;
    }
    return 0;
}

/* The sends' completions, without blocking: 0, or -ECONNRESET on an error one. */
static int
loop_reap(niqlr_verbs_loop *lp) {
    struct ibv_wc wc[8];
    for (;;) {
        int n = ibv_poll_cq(lp->scq, 8, wc);
        if (n < 0) {
            return -EIO;
        }
        for (int k = 0; k < n; ++k) {
            if (wc[k].status != IBV_WC_SUCCESS) {
                lp->dead = 1;
                return -ECONNRESET;
            }
        }
        if (n < 8) {
            return 0;
        }
    }
}

/* One queued event, consumed without blocking (the channel fd is non-blocking): 1 consumed, 0 none.
 */
static int
loop_event(niqlr_verbs_loop *lp) {
    niqlr_ibv *I = &lp->d->vd->I;
    struct ibv_cq *cq = NULL;
    void *ctx = NULL;
    if (I->get_cq_event(lp->ch, &cq, &ctx) != 0) {
        return 0;
    }
    lp->armed = 0; /* an event disarms the CQ */
    if (++lp->unacked >= ACK_BATCH) {
        I->ack_cq_events(lp->rcq, lp->unacked);
        lp->unacked = 0;
    }
    return 1;
}

/* rcq's next completion is the receive with wr_id id: 1 got it, 0 none yet, < 0 an error
 * completion. */
static int
loop_check(niqlr_verbs_loop *lp, uint64_t id) {
    struct ibv_wc wc;
    int n = ibv_poll_cq(lp->rcq, 1, &wc);
    if (n <= 0) {
        return n < 0 ? -EIO : 0;
    }
    if (wc.status != IBV_WC_SUCCESS) {
        lp->dead = 1;
        return -ECONNRESET;
    }
    if (wc.opcode != IBV_WC_RECV ||
        wc.wr_id != id) { /* one copy at a time; one QP's receives complete in order */
        lp->dead = 1;
        return -EPROTO;
    }
    return 1;
}

/* Wait for the receive with wr_id id, by NIQL's wait rule: check; arm; re-check; park on the
 * channel; consume the event; check. An event left queued by the last copy's arm is drained first,
 * so it costs no wake here. */
static int
loop_wait(niqlr_verbs_loop *lp, uint64_t id, uint64_t deadline_ns) {
    if (lp->armed) {
        loop_event(lp);
    }
    for (;;) {
        int r = loop_check(lp, id); /* check */
        if (r) {
            return r < 0 ? r : 0;
        }
        if (!lp->armed) {
            if (ibv_req_notify_cq(lp->rcq, 0)) {
                return -EIO;
            }
            lp->armed = 1;
            if ((r = loop_check(lp, id))) { /* re-check: it may have come before the arm */
                return r < 0 ? r : 0;
            }
        }
        struct pollfd pf = {.fd = lp->ch->fd, .events = POLLIN, .revents = 0};
        int pr = niql__poll(&pf, 1, deadline_ns); /* park */
        if (pr == 0) { /* the deadline: one last check */
            r = loop_check(lp, id);
            return r > 0 ? 0 : (r < 0 ? r : -ETIMEDOUT);
        }
        if (pr < 0 && pr != -EINTR) {
            return pr;
        }
        if (pr > 0) {
            loop_event(lp);
        }
    }
}

void
niqlr_verbs_loop_close(niqlr_verbs_loop *lp) {
    if (!lp) {
        return;
    }
    niqlr_ibv *I = &lp->d->vd->I;
    if (lp->unacked && lp->rcq) {
        I->ack_cq_events(lp->rcq,
                         lp->unacked); /* before the destroy: real libibverbs hangs otherwise */
    }
    if (lp->tx) {
        I->destroy_qp(lp->tx);
    }
    if (lp->rx) {
        I->destroy_qp(lp->rx);
    }
    if (lp->rcq) {
        I->destroy_cq(lp->rcq);
    }
    if (lp->scq) {
        I->destroy_cq(lp->scq);
    }
    if (lp->src_mr) {
        I->dereg_mr(lp->src_mr);
    }
    if (lp->dst_mr) {
        I->dereg_mr(lp->dst_mr);
    }
    if (lp->ch) {
        I->destroy_comp_channel(lp->ch);
    }
    free(lp);
}

int
niqlr_verbs_loop_open(niql_remote_domain *d,
                      void *src,
                      size_t src_len,
                      void *dst,
                      size_t dst_len,
                      size_t max_copy,
                      uint64_t deadline_ns,
                      niqlr_verbs_loop **out) {
    if (!d || !src || !dst || !src_len || !dst_len || !max_copy || !out) {
        return -EINVAL;
    }
    *out = NULL;
    struct niqlr_verbs_dom *v = d->vd;
    if (!v || !(d->offers & NIQL_REMOTE_VERBS)) {
        return -ENODEV;
    }
    /* the card cannot send a whole copy in one message */
    if (v->max_msg && v->max_msg < max_copy) {
        return -EMSGSIZE;
    }
    /* Both regions stay pinned while the loop lives. */
    uint32_t have = niqlr_sys_memlock_kib();
    uint64_t need = (src_len + dst_len) / 1024u + memlock_need_kib(d);
    if (have != UINT32_MAX && niqlr_memlock_floor_override != 0 && need > have) {
        return -ENOMEM;
    }
    niqlr_verbs_loop *lp = calloc(1, sizeof *lp);
    if (!lp) {
        return -ENOMEM;
    }
    lp->d = d;
    lp->src = src, lp->src_len = src_len, lp->dst = dst, lp->dst_len = dst_len;
    niqlr_ibv *I = &v->I;
    int r = -EIO;
    lp->ch = I->create_comp_channel(v->ctx);
    if (!lp->ch) {
        goto sys_fail;
    }
    int fl = fcntl(lp->ch->fd, F_GETFL);
    if (fl < 0 || fcntl(lp->ch->fd, F_SETFL, fl | O_NONBLOCK) < 0) {
        goto sys_fail;
    }
    lp->scq = I->create_cq(v->ctx, (int)(2 * LOOP_DEPTH), NULL, NULL, v->vector);
    lp->rcq = lp->scq ? I->create_cq(v->ctx, (int)(2 * LOOP_DEPTH), NULL, lp->ch, v->vector) : NULL;
    if (!lp->scq || !lp->rcq) {
        goto sys_fail;
    }
    lp->src_mr = I->reg_mr(v->pd, src, src_len, IBV_ACCESS_LOCAL_WRITE);
    lp->dst_mr = lp->src_mr ? I->reg_mr(v->pd, dst, dst_len, IBV_ACCESS_LOCAL_WRITE) : NULL;
    if (!lp->src_mr || !lp->dst_mr) {
        r = errno ? -errno : -ENOMEM;
        goto fail;
    }
    struct ibv_qp_init_attr ia = {.send_cq = lp->scq,
                                  .recv_cq = lp->scq, /* tx never receives */
                                  .cap = {.max_send_wr = LOOP_DEPTH,
                                          .max_recv_wr = LOOP_DEPTH,
                                          .max_send_sge = 1,
                                          .max_recv_sge = 1,
                                          .max_inline_data = 0},
                                  .qp_type = IBV_QPT_RC,
                                  .sq_sig_all = 0};
    lp->tx = I->create_qp(v->pd, &ia);
    ia.cap.max_inline_data = 0; /* create_qp writes back what it allows */
    ia.recv_cq = lp->rcq; /* rx never sends; its receives are the ones a wait parks for */
    lp->rx = lp->tx ? I->create_qp(v->pd, &ia) : NULL;
    if (!lp->tx || !lp->rx) {
        goto sys_fail;
    }
    uint32_t psn[2] = {0, 0};
    if (niqlr_random(psn, sizeof psn) != 0) {
        psn[0] = 0x2a5a5, psn[1] = 0x15a5a;
    }
    lp->tx_psn = psn[0] & 0xffffffu, lp->rx_psn = psn[1] & 0xffffffu;
    if ((r = loop_move(lp, lp->tx, lp->tx_psn, lp->rx->qp_num, lp->rx_psn)) < 0 ||
        (r = loop_move(lp, lp->rx, lp->rx_psn, lp->tx->qp_num, lp->tx_psn)) < 0) {
        goto fail;
    }
    /* The hello: one empty message through the loopback, so a card that cannot loop back fails
     * here. */
    lp->next_id = 1;
    if ((r = loop_post(lp, 0, 0, 0, lp->next_id)) < 0 ||
        (r = loop_wait(lp, lp->next_id, deadline_ns)) < 0) {
        goto fail;
    }
    lp->next_id++;
    *out = lp;
    return 0;
sys_fail:
    r = errno ? -errno : -EIO;
fail:
    niqlr_verbs_loop_close(lp);
    return r;
}

int
niqlr_verbs_loop_copy(niqlr_verbs_loop *lp,
                      size_t src_off,
                      size_t dst_off,
                      uint32_t len,
                      uint64_t deadline_ns) {
    if (!lp || src_off > lp->src_len || len > lp->src_len - src_off || dst_off > lp->dst_len ||
        len > lp->dst_len - dst_off) {
        return -EINVAL;
    }
    if (lp->dead) {
        return -ECONNRESET;
    }
    int r = loop_reap(lp); /* the last copy's send, without blocking */
    if (r < 0) {
        return r;
    }
    uint64_t id = lp->next_id++;
    r = loop_post(lp, src_off, dst_off, len, id);
    return r < 0 ? r : loop_wait(lp, id, deadline_ns);
}

/* ---------------------------------------------------------------- the team's remote links */

#define RL_FRAME_ROOM 64u /* a frame receive's room: a frame is 40 bytes */
#define RL_CONTROL 4u /* the writer's sends per link beyond its credits: HELLO, PING, BYE */
/* A reader's frames in flight: its credits (at most its slots, 64) and the rest. */
#define RL_FRAMES 128u
#define RL_SIGNAL_EVERY 4u /* a reader signals every 4th frame; errors complete regardless */

struct niqlr_verbs_rhub {
    niql_remote_domain *d;
    struct ibv_comp_channel *ch;
    struct ibv_cq *scq; /* the sends': armed only while the writer drains */
    struct ibv_cq *rcq; /* the frames': armed only while the writer waits for one */
    struct ibv_mr *src_mr, *rx_mr;
    uint8_t *src, *rx;
    size_t src_len;
    uint32_t links, depth;
    struct ibv_qp **qp;
    uint32_t *psn;
    /* per link: 1 an error completion came, or its send's completion poll failed (its sends stop;
     * the others' go on); 2 a post it refused (the queue pair is not in error: its BYE is tried) */
    uint8_t *dead;
    uint64_t out; /* sends posted, not completed */
    uint32_t unacked_s, unacked_r; /* events read, not acknowledged, per CQ */
    int armed_s, armed_r;
    int32_t failed; /* the link of the first failure (dead), -1 none */
};

struct niqlr_verbs_rlink {
    niql_remote_domain *d;
    struct ibv_comp_channel *ch;
    struct ibv_cq *scq; /* the frames' sends: polled only */
    struct ibv_cq *rcq; /* the messages: on the channel, armed only while the reader waits */
    struct ibv_qp *qp;
    struct ibv_mr *mr;
    uint8_t *slots;
    size_t stride;
    uint32_t n, max_slots, psn, unacked, unsig;
    int armed, dead;
};

static size_t
page_round(size_t len, size_t *align) {
    long page = sysconf(_SC_PAGESIZE);
    *align = page > 0 ? (size_t)page : 4096;
    return (len + *align - 1) / *align * *align;
}

/* len more bytes to pin on d's card: -ENOMEM when RLIMIT_MEMLOCK cannot hold them, as LB checks. */
static int
memlock_room(const niql_remote_domain *d, size_t len) {
    uint32_t have = niqlr_sys_memlock_kib();
    uint64_t need = len / 1024u + memlock_need_kib(d);
    return have != UINT32_MAX && niqlr_memlock_floor_override != 0 && need > have ? -ENOMEM : 0;
}

static int
nonblocking(int fd) {
    int fl = fcntl(fd, F_GETFL);
    return fl < 0 || fcntl(fd, F_SETFL, fl | O_NONBLOCK) < 0 ? -1 : 0;
}

void
niqlr_verbs_rhub_close(niqlr_verbs_rhub *h) {
    if (!h) {
        return;
    }
    niqlr_ibv *I = &h->d->vd->I;
    if (h->unacked_s && h->scq) { /* before the destroy: real libibverbs hangs otherwise */
        I->ack_cq_events(h->scq, h->unacked_s);
    }
    if (h->unacked_r && h->rcq) {
        I->ack_cq_events(h->rcq, h->unacked_r);
    }
    for (uint32_t i = 0; h->qp && i < h->links; i++) {
        if (h->qp[i]) {
            I->destroy_qp(h->qp[i]);
        }
    }
    if (h->rcq) {
        I->destroy_cq(h->rcq);
    }
    if (h->scq) {
        I->destroy_cq(h->scq);
    }
    if (h->src_mr) {
        I->dereg_mr(h->src_mr);
    }
    if (h->rx_mr) {
        I->dereg_mr(h->rx_mr);
    }
    if (h->ch) {
        I->destroy_comp_channel(h->ch);
    }
    free(h->qp);
    free(h->psn);
    free(h->dead);
    free(h->rx);
    free(h);
}

int
niqlr_verbs_rhub_open(niql_remote_domain *d,
                      void *src,
                      size_t src_len,
                      uint32_t links,
                      uint32_t depth,
                      size_t max_send,
                      niqlr_verbs_rhub **out) {
    if (!d || !src || !src_len || !links || !depth || !max_send || !out) {
        return -EINVAL;
    }
    *out = NULL;
    struct niqlr_verbs_dom *v = d->vd;
    if (!v || !(d->offers & NIQL_REMOTE_VERBS)) {
        return -ENODEV;
    }
    if (v->max_msg && v->max_msg < max_send) { /* the card cannot send a whole slot */
        return -EMSGSIZE;
    }
    size_t align, rx_len = page_round((size_t)links * depth * RL_FRAME_ROOM, &align);
    if (memlock_room(d, src_len + rx_len) < 0) {
        return -ENOMEM;
    }
    niqlr_verbs_rhub *h = calloc(1, sizeof *h);
    if (!h) {
        return -ENOMEM;
    }
    h->d = d, h->src = src, h->src_len = src_len, h->links = links, h->depth = depth;
    h->failed = -1;
    niqlr_ibv *I = &v->I;
    int r = -ENOMEM;
    h->qp = calloc(links, sizeof *h->qp);
    h->psn = calloc(links, sizeof *h->psn);
    h->dead = calloc(links, sizeof *h->dead);
    h->rx = aligned_alloc(align, rx_len);
    if (!h->qp || !h->psn || !h->dead || !h->rx) {
        goto fail;
    }
    memset(h->rx, 0, rx_len);
    h->ch = I->create_comp_channel(v->ctx);
    if (!h->ch || nonblocking(h->ch->fd) < 0) {
        goto sys_fail;
    }
    h->scq = I->create_cq(v->ctx, (int)(links * (depth + RL_CONTROL)), NULL, h->ch, v->vector);
    h->rcq =
        h->scq ? I->create_cq(v->ctx, (int)(links * depth + 1u), NULL, h->ch, v->vector) : NULL;
    if (!h->scq || !h->rcq) {
        goto sys_fail;
    }
    h->src_mr = I->reg_mr(v->pd, src, src_len, IBV_ACCESS_LOCAL_WRITE);
    h->rx_mr = h->src_mr ? I->reg_mr(v->pd, h->rx, rx_len, IBV_ACCESS_LOCAL_WRITE) : NULL;
    if (!h->src_mr || !h->rx_mr) {
        r = errno ? -errno : -ENOMEM;
        goto fail;
    }
    for (uint32_t i = 0; i < links; i++) {
        struct ibv_qp_init_attr ia = {.send_cq = h->scq,
                                      .recv_cq = h->rcq,
                                      .cap = {.max_send_wr = depth + RL_CONTROL,
                                              .max_recv_wr = depth,
                                              .max_send_sge = 1,
                                              .max_recv_sge = 1,
                                              .max_inline_data = 0},
                                      .qp_type = IBV_QPT_RC,
                                      .sq_sig_all = 0};
        h->qp[i] = I->create_qp(v->pd, &ia);
        if (!h->qp[i]) {
            goto sys_fail;
        }
        uint32_t psn;
        if ((r = qp_init(d, h->qp[i])) < 0 || (r = niqlr_random(&psn, sizeof psn)) < 0) {
            goto fail;
        }
        h->psn[i] = psn & 0xffffffu;
    }
    *out = h;
    return 0;
sys_fail:
    r = errno ? -errno : -EIO;
fail:
    niqlr_verbs_rhub_close(h);
    return r;
}

void
niqlr_verbs_rhub_addr(const niqlr_verbs_rhub *h, uint32_t link, niqlr_rl_addr *out) {
    if (h && out && link < h->links) {
        own_addr(h->d, h->qp[link]->qp_num, h->psn[link], out);
    }
}

static int
rhub_post_frame(niqlr_verbs_rhub *h, uint32_t link, uint32_t j) {
    struct ibv_sge s = {.addr = (uintptr_t)(h->rx + ((size_t)link * h->depth + j) * RL_FRAME_ROOM),
                        .length = RL_FRAME_ROOM,
                        .lkey = h->rx_mr->lkey};
    struct ibv_recv_wr w = {.wr_id = (uint64_t)link << 32 | j, .sg_list = &s, .num_sge = 1},
                       *bad = NULL;
    int rc = ibv_post_recv(h->qp[link], &w, &bad);
    return rc ? -rc : 0;
}

int
niqlr_verbs_rhub_connect(niqlr_verbs_rhub *h, uint32_t link, const niqlr_rl_addr *peer) {
    if (!h || !peer || link >= h->links) {
        return -EINVAL;
    }
    for (uint32_t j = 0; j < h->depth; j++) { /* before RTR: no frame can find none */
        int r = rhub_post_frame(h, link, j);
        if (r < 0) {
            return r;
        }
    }
    return qp_rts(h->d, h->qp[link], h->psn[link], peer);
}

/* An error completion on link i: that link is dead, and the first one is the hub's failure. */
static void
rhub_link_failed(niqlr_verbs_rhub *h, uint32_t i) {
    if (i < h->links) {
        h->dead[i] = 1;
    }
    if (h->failed < 0) {
        h->failed = (int32_t)i;
    }
}

/* The sends' completions, without waiting: 0, or -ECONNRESET once any failed. */
static int
rhub_reap(niqlr_verbs_rhub *h) {
    struct ibv_wc wc[16];
    for (;;) {
        int n = ibv_poll_cq(h->scq, 16, wc);
        if (n < 0) {
            return -EIO;
        }
        for (int k = 0; k < n; ++k) {
            h->out -= h->out > 0;
            if (wc[k].status != IBV_WC_SUCCESS) {
                rhub_link_failed(h, (uint32_t)(wc[k].wr_id >> 32));
            }
        }
        if (n < 16) {
            return h->failed >= 0 ? -ECONNRESET : 0;
        }
    }
}

int
niqlr_verbs_rhub_send(niqlr_verbs_rhub *h, uint32_t link, size_t off, uint32_t len, uint32_t imm) {
    if (!h || link >= h->links || off > h->src_len || len > h->src_len - off) {
        return -EINVAL;
    }
    /* Only this link's own death stops its copy, data or control: whether a publish goes ahead is
     * decided once, by its caller, before any link has it, so no reader has a message from both the
     * team and the stock path; and a retiring writer's BYE reaches every live link, and a link that
     * only refused a post (its BYE is control, without data). A completion poll that fails (a CQ
     * error) fails this link, which then misses this copy: as an error completion does, so the
     * next publish fails, and its reader can't take a later message for this one. */
    const int r = rhub_reap(h);
    if (r == -EIO) {
        rhub_link_failed(h, link);
        return r;
    }
    if (h->dead[link] && !(h->dead[link] == 2 && !len)) {
        return -ECONNRESET;
    }
    struct ibv_sge s = {.addr = (uintptr_t)(h->src + off), .length = len, .lkey = h->src_mr->lkey};
    struct ibv_send_wr w = {.wr_id = (uint64_t)link << 32,
                            .sg_list = &s,
                            .num_sge = len ? 1 : 0,
                            .opcode = IBV_WR_SEND_WITH_IMM,
                            .send_flags = IBV_SEND_SIGNALED,
                            .imm_data = htonl(imm)},
                       *bad = NULL;
    int rc = ibv_post_send(h->qp[link], &w, &bad);
    if (rc) {
        /* A post this link refused (its send queue's state, or a full queue the credits should
         * rule out): the link is gone for data, as after an error completion, though its queue pair
         * is not in error, so a later BYE is still tried. The provider's errno is said here; the
         * caller sees the link's failure rather than an EINVAL it would take as its own. */
        if (!h->dead[link]) {
            niql__log(NIQL_LOG_WARN,
                      "niql_remote: a team link (%u) refused a post (%s): the link is down",
                      link,
                      niqlr_errno_name(-rc));
        }
        rhub_link_failed(h, link);
        if (h->dead[link] == 1 && len) { /* refused, not errored: control may still go */
            h->dead[link] = 2;
        }
        return -ECONNRESET;
    }
    h->out++;
    return 0;
}

/* One frame, without waiting: 1 with *link and *f, 0 none, < 0 an error. */
static int
rhub_check(niqlr_verbs_rhub *h, uint32_t *link, niqlr_rl_frame *f) {
    int r = rhub_reap(h);
    if (r < 0) {
        *link = (uint32_t)h->failed;
        return r;
    }
    struct ibv_wc wc;
    int n = ibv_poll_cq(h->rcq, 1, &wc);
    if (n <= 0) {
        return n < 0 ? -EIO : 0;
    }
    uint32_t i = (uint32_t)(wc.wr_id >> 32), j = (uint32_t)wc.wr_id;
    if (i >= h->links || j >= h->depth) {
        return -EPROTO;
    }
    *link = i;
    if (wc.status != IBV_WC_SUCCESS) {
        rhub_link_failed(h, i);
        return -ECONNRESET;
    }
    if (wc.byte_len != sizeof *f) { /* a frame of another size: the link still carries */
        if (h->failed < 0) {
            h->failed = (int32_t)i;
        }
        return -EPROTO;
    }
    memcpy(f, h->rx + ((size_t)i * h->depth + j) * RL_FRAME_ROOM, sizeof *f);
    r = rhub_post_frame(h, i, j);
    return r < 0 ? r : 1;
}

/* One queued event, consumed without blocking: 1 consumed, 0 none. */
static int
rhub_event(niqlr_verbs_rhub *h) {
    niqlr_ibv *I = &h->d->vd->I;
    struct ibv_cq *cq = NULL;
    void *ctx = NULL;
    if (I->get_cq_event(h->ch, &cq, &ctx) != 0) {
        return 0;
    }
    int *armed = cq == h->scq ? &h->armed_s : &h->armed_r; /* an event disarms its CQ */
    uint32_t *unacked = cq == h->scq ? &h->unacked_s : &h->unacked_r;
    *armed = 0;
    if (++*unacked >= ACK_BATCH) {
        I->ack_cq_events(cq, *unacked);
        *unacked = 0;
    }
    return 1;
}

/* Arm the frames' CQ where it is not armed: 0, or -EIO. The sends' CQ stays unarmed: each signaled
 * send would wake a waiting writer once, for nothing it waits for. A send that fails still ends
 * the wait: its link's error state flushes the link's frame receives onto this CQ. */
static int
rhub_arm_frames(niqlr_verbs_rhub *h) {
    if (!h->armed_r) {
        if (ibv_req_notify_cq(h->rcq, 0)) {
            return -EIO;
        }
        h->armed_r = 1;
    }
    return 0;
}

/* Park on the channel until an event or deadline_ns: 1 an event (consumed), 0 the deadline, or
 * -errno. */
static int
rhub_park(niqlr_verbs_rhub *h, uint64_t deadline_ns) {
    struct pollfd pf = {.fd = h->ch->fd, .events = POLLIN, .revents = 0};
    int pr = niql__poll(&pf, 1, deadline_ns);
    if (pr > 0) {
        while (rhub_event(h)) {}
        return 1;
    }
    return pr == -EINTR ? 1 : pr; /* a signal: check, then park again to the same deadline */
}

int
niqlr_verbs_rhub_frame(niqlr_verbs_rhub *h,
                       uint64_t deadline_ns,
                       uint32_t *link,
                       niqlr_rl_frame *f) {
    if (!h || !link || !f) {
        return -EINVAL;
    }
    while (rhub_event(h)) { /* events the last wait's arms left queued cost no wake here */
    }
    for (;;) {
        int r = rhub_check(h, link, f); /* check */
        if (r) {
            return r < 0 ? r : 0;
        }
        if (!deadline_ns) {
            return -EAGAIN;
        }
        if ((r = rhub_arm_frames(h)) < 0) {
            return r;
        }
        if ((r = rhub_check(h, link, f))) { /* re-check: it may have come before the arm */
            return r < 0 ? r : 0;
        }
        if ((r = rhub_park(h, deadline_ns)) <= 0) { /* park */
            if (r < 0) {
                return r;
            }
            r = rhub_check(h, link, f); /* the deadline: one last check */
            return r > 0 ? 0 : (r < 0 ? r : -ETIMEDOUT);
        }
    }
}

int
niqlr_verbs_rhub_drain(niqlr_verbs_rhub *h, uint64_t deadline_ns) {
    if (!h) {
        return -EINVAL;
    }
    while (rhub_event(h)) {}
    /* Every send, a failed link's included (its error state completes the rest): a dead link must
     * not cut short the wait for the live links' BYEs. */
    for (;;) {
        int r = rhub_reap(h);
        if (r == -EIO || !h->out) {
            return r;
        }
        if (!h->armed_s) {
            if (ibv_req_notify_cq(h->scq, 0)) {
                return -EIO;
            }
            h->armed_s = 1;
        }
        if ((r = rhub_reap(h)) == -EIO || !h->out) {
            return r;
        }
        if ((r = rhub_park(h, deadline_ns)) <= 0) {
            if (r < 0) {
                return r;
            }
            r = rhub_reap(h);
            return r == -EIO ? r : (h->out ? -ETIMEDOUT : r);
        }
    }
}

int32_t
niqlr_verbs_rhub_failed(const niqlr_verbs_rhub *h) {
    return h ? h->failed : -1;
}

void
niqlr_verbs_rlink_close(niqlr_verbs_rlink *l) {
    if (!l) {
        return;
    }
    niqlr_ibv *I = &l->d->vd->I;
    if (l->unacked && l->rcq) { /* before the destroy: real libibverbs hangs otherwise */
        I->ack_cq_events(l->rcq, l->unacked);
    }
    if (l->qp) {
        I->destroy_qp(l->qp);
    }
    if (l->rcq) {
        I->destroy_cq(l->rcq);
    }
    if (l->scq) {
        I->destroy_cq(l->scq);
    }
    if (l->mr) {
        I->dereg_mr(l->mr);
    }
    if (l->ch) {
        I->destroy_comp_channel(l->ch);
    }
    free(l);
}

int
niqlr_verbs_rlink_open(niql_remote_domain *d, uint32_t max_slots, niqlr_verbs_rlink **out) {
    if (!d || !max_slots || !out) {
        return -EINVAL;
    }
    *out = NULL;
    struct niqlr_verbs_dom *v = d->vd;
    if (!v || !(d->offers & NIQL_REMOTE_VERBS)) {
        return -ENODEV;
    }
    niqlr_verbs_rlink *l = calloc(1, sizeof *l);
    if (!l) {
        return -ENOMEM;
    }
    l->d = d, l->max_slots = max_slots;
    niqlr_ibv *I = &v->I;
    int r = -EIO;
    l->ch = I->create_comp_channel(v->ctx);
    if (!l->ch || nonblocking(l->ch->fd) < 0) {
        goto sys_fail;
    }
    l->scq = I->create_cq(v->ctx, (int)RL_FRAMES, NULL, NULL, v->vector);
    l->rcq = l->scq ? I->create_cq(v->ctx, (int)max_slots + 1, NULL, l->ch, v->vector) : NULL;
    if (!l->scq || !l->rcq) {
        goto sys_fail;
    }
    struct ibv_qp_init_attr ia = {.send_cq = l->scq,
                                  .recv_cq = l->rcq,
                                  .cap = {.max_send_wr = RL_FRAMES,
                                          .max_recv_wr = max_slots,
                                          .max_send_sge = 1,
                                          .max_recv_sge = 1,
                                          .max_inline_data = sizeof(niqlr_rl_frame)},
                                  .qp_type = IBV_QPT_RC,
                                  .sq_sig_all = 0};
    l->qp = I->create_qp(v->pd, &ia);
    if (!l->qp) {
        goto sys_fail;
    }
    if (ia.cap.max_inline_data < sizeof(niqlr_rl_frame)) { /* frames go inline */
        r = -EMSGSIZE;
        goto fail;
    }
    uint32_t psn;
    if ((r = qp_init(d, l->qp)) < 0 || (r = niqlr_random(&psn, sizeof psn)) < 0) {
        goto fail;
    }
    l->psn = psn & 0xffffffu;
    *out = l;
    return 0;
sys_fail:
    r = errno ? -errno : -EIO;
fail:
    niqlr_verbs_rlink_close(l);
    return r;
}

void
niqlr_verbs_rlink_addr(const niqlr_verbs_rlink *l, niqlr_rl_addr *out) {
    if (l && out) {
        own_addr(l->d, l->qp->qp_num, l->psn, out);
    }
}

int
niqlr_verbs_rlink_repost(niqlr_verbs_rlink *l, uint32_t slot) {
    if (!l || !l->mr || slot >= l->n) {
        return -EINVAL;
    }
    struct ibv_sge s = {.addr = (uintptr_t)(l->slots + (size_t)slot * l->stride),
                        .length = (uint32_t)l->stride,
                        .lkey = l->mr->lkey};
    struct ibv_recv_wr w = {.wr_id = slot, .sg_list = &s, .num_sge = 1}, *bad = NULL;
    int rc = ibv_post_recv(l->qp, &w, &bad);
    return rc ? -rc : 0;
}

int
niqlr_verbs_rlink_slots(niqlr_verbs_rlink *l, void *slots, size_t stride, uint32_t n) {
    if (!l || !slots || !stride || stride > UINT32_MAX || !n || n > l->max_slots || l->mr) {
        return -EINVAL;
    }
    const struct niqlr_verbs_dom *v = l->d->vd;
    if (v->max_msg && v->max_msg < stride) { /* the card cannot take a whole slot */
        return -EMSGSIZE;
    }
    if (memlock_room(l->d, stride * n) < 0) {
        return -ENOMEM;
    }
    l->mr = l->d->vd->I.reg_mr(l->d->vd->pd, slots, stride * n, IBV_ACCESS_LOCAL_WRITE);
    if (!l->mr) {
        return errno ? -errno : -ENOMEM;
    }
    l->slots = slots, l->stride = stride, l->n = n;
    for (uint32_t k = 0; k < n; k++) { /* in slot order: the k-th message lands in slot k */
        int r = niqlr_verbs_rlink_repost(l, k);
        if (r < 0) {
            return r;
        }
    }
    return 0;
}

int
niqlr_verbs_rlink_connect(niqlr_verbs_rlink *l, const niqlr_rl_addr *peer) {
    return !l || !peer ? -EINVAL : qp_rts(l->d, l->qp, l->psn, peer);
}

/* The next message without waiting: 1 with its slot, length and immediate; 0 none; < 0 an error
 * (the link is dead). */
static int
rlink_check(niqlr_verbs_rlink *l, uint32_t *slot, uint32_t *len, uint32_t *imm) {
    struct ibv_wc wc;
    int n = ibv_poll_cq(l->rcq, 1, &wc);
    if (n <= 0) {
        return n < 0 ? -EIO : 0;
    }
    if (wc.status != IBV_WC_SUCCESS) {
        l->dead = 1;
        return -ECONNRESET;
    }
    if (wc.opcode != IBV_WC_RECV || wc.wr_id >= l->n) {
        l->dead = 1;
        return -EPROTO;
    }
    *slot = (uint32_t)wc.wr_id;
    *len = wc.byte_len;
    *imm = (wc.wc_flags & IBV_WC_WITH_IMM) ? ntohl(wc.imm_data) : 0;
    return 1;
}

static int
rlink_event(niqlr_verbs_rlink *l) {
    niqlr_ibv *I = &l->d->vd->I;
    struct ibv_cq *cq = NULL;
    void *ctx = NULL;
    if (I->get_cq_event(l->ch, &cq, &ctx) != 0) {
        return 0;
    }
    l->armed = 0;
    if (++l->unacked >= ACK_BATCH) {
        I->ack_cq_events(l->rcq, l->unacked);
        l->unacked = 0;
    }
    return 1;
}

int
niqlr_verbs_rlink_wait(niqlr_verbs_rlink *l,
                       uint64_t deadline_ns,
                       uint32_t *slot,
                       uint32_t *len,
                       uint32_t *imm) {
    if (!l || !slot || !len || !imm) {
        return -EINVAL;
    }
    if (l->armed) {
        rlink_event(l); /* the last wait's arm may have left one queued */
    }
    for (;;) {
        /* check: what landed before a failure comes first */
        int r = rlink_check(l, slot, len, imm);
        if (r) {
            return r < 0 ? r : 0;
        }
        if (l->dead) { /* nothing left, and nothing more can come */
            return -ECONNRESET;
        }
        if (!l->armed) {
            if (ibv_req_notify_cq(l->rcq, 0)) {
                return -EIO;
            }
            l->armed = 1;
            if ((r = rlink_check(l, slot, len, imm))) { /* re-check */
                return r < 0 ? r : 0;
            }
        }
        struct pollfd pf = {.fd = l->ch->fd, .events = POLLIN, .revents = 0};
        int pr = niql__poll(&pf, 1, deadline_ns); /* park */
        if (pr == 0) { /* the deadline: one last check */
            r = rlink_check(l, slot, len, imm);
            return r > 0 ? 0 : (r < 0 ? r : -ETIMEDOUT);
        }
        if (pr < 0 && pr != -EINTR) {
            return pr;
        }
        if (pr > 0) {
            rlink_event(l);
        }
    }
}

int
niqlr_verbs_rlink_frame(niqlr_verbs_rlink *l, const niqlr_rl_frame *f) {
    if (!l || !f) {
        return -EINVAL;
    }
    struct ibv_wc wc[8];
    for (int n = 8; n == 8 && !l->dead;) { /* the earlier frames, without waiting */
        if ((n = ibv_poll_cq(l->scq, 8, wc)) < 0) {
            return -EIO;
        }
        for (int k = 0; k < n; ++k) {
            l->dead |= wc[k].status != IBV_WC_SUCCESS;
        }
    }
    if (l->dead) {
        return -ECONNRESET;
    }
    int sig = ++l->unsig >= RL_SIGNAL_EVERY;
    if (sig) {
        l->unsig = 0;
    }
    struct ibv_sge s = {.addr = (uintptr_t)f, .length = sizeof *f, .lkey = 0};
    struct ibv_send_wr w = {.wr_id = 0,
                            .sg_list = &s,
                            .num_sge = 1,
                            .opcode = IBV_WR_SEND,
                            .send_flags = IBV_SEND_INLINE | (sig ? IBV_SEND_SIGNALED : 0u)},
                       *bad = NULL;
    int rc = ibv_post_send(l->qp, &w, &bad);
    return rc ? -rc : 0;
}

#endif /* NIQL_REMOTE_HAVE_VERBS */
