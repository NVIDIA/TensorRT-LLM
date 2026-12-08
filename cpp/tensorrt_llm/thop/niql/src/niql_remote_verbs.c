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
    union ibv_gid gid;
    int vector, irq, irq_cpu, affine, num_vectors;
};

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
pick_from(niql_remote_domain *d, struct niqlr_verbs_dom *v, char (*names)[64], int n);

/* Pick device, port and GID from sysfs: ACTIVE ports only; Ethernet needs a
 * RoCE v2 GID for local_ip; prefer the receiver's NUMA node, then the name
 * order. Returns a NIQL_REMOTE_R_* code. */
/* NIQL_REMOTE_F_FABRIC with no device: niql_remote_topology's choice for the domain's GPU
 * and NUMA node. */
static int
pick_fabric(niql_remote_domain *d, struct niqlr_verbs_dom *v) {
    niql_remote_topo *t = calloc(1, sizeof *t);
    if (!t) {
        return NIQL_REMOTE_R_RESOURCES;
    }
    t->size = sizeof *t;
    int why = NIQL_REMOTE_R_RESOURCES;
    if (niqlr_sys_topology(d->o.sys_root,
                           d->cpu_numa,
                           d->o.gpu_pci,
                           d->o.local_ip,
                           d->o.devices,
                           NULL,
                           d->o.rule,
                           t) == 0) {
        if (t->choice < 0) {
            d->info.fabric_why = t->why;
            why = t->ncards ? NIQL_REMOTE_R_NOT_FABRIC : NIQL_REMOTE_R_NO_DEVICE;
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

static int
pick(niql_remote_domain *d, struct niqlr_verbs_dom *v) {
    if ((d->o.flags & NIQL_REMOTE_F_FABRIC) && !d->o.device) {
        return pick_fabric(d, v);
    }
    char(*names)[64] = calloc(256, 64);
    if (!names) {
        return NIQL_REMOTE_R_RESOURCES;
    }
    int why = pick_from(d, v, names, niqlr_sys_devices(d->o.sys_root, names, 256));
    free(names);
    return why;
}

static int
pick_from(niql_remote_domain *d, struct niqlr_verbs_dom *v, char (*names)[64], int n) {
    const char *root = d->o.sys_root;
    if (n <= 0) {
        return NIQL_REMOTE_R_NO_DEVICE;
    }
    int best = -1, best_score = -1, seen_dev = 0, seen_active = 0, best_port = 0, best_gid = -1,
        best_link = 0;
    for (int i = 0; i < n; ++i) {
        if (d->o.device && strcmp(d->o.device, names[i]) != 0) {
            continue;
        }
        seen_dev = 1;
        int ports = niqlr_sys_ports(root, names[i]);
        for (int p = 1; p <= ports; ++p) {
            if (d->o.port > 0 && p != d->o.port) {
                continue;
            }
            int link;
            if (niqlr_sys_port_active(root, names[i], p, &link) != 1) {
                continue;
            }
            seen_active = 1;
            int gid = d->o.gid_index;
            if (link == 2) {
                if (gid < 0) {
                    gid = niqlr_sys_find_gid(root, names[i], p, d->o.local_ip);
                }
                if (gid < 0) {
                    continue;
                }
            } else if (gid < 0) {
                gid = 0;
            }
            int numa = niqlr_sys_dev_numa(root, names[i]);
            int score = (d->cpu_numa >= 0 && numa == d->cpu_numa) ? 2 :
                (numa < 0 || d->cpu_numa < 0)                     ? 1 :
                                                                    0;
            if (score > best_score) {
                best = i;
                best_score = score;
                best_port = p;
                best_gid = gid;
                best_link = link;
            }
        }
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
    int why = pick(d, v);
    if (why != NIQL_REMOTE_R_OK) {
        reason(d, why, 0);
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
    if (v->I.query_port(v->ctx, (uint8_t)v->port, &pa) != 0 || pa.state != IBV_PORT_ACTIVE) {
        reason(d, NIQL_REMOTE_R_NO_PORT, errno);
        free_dom(v);
        return;
    }
    v->lid = pa.lid;
    v->mtu = pa.active_mtu;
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
    struct ibv_qp_attr a = {.qp_state = IBV_QPS_INIT,
                            .qp_access_flags = 0, /* SEND/RECV only: no remote memory access */
                            .pkey_index = 0,
                            .port_num = (uint8_t)v->port};
    if (I->modify_qp(
            e->qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS)) {
        goto sys_fail;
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
    niql_remote_domain *d = ep->d;
    struct niqlr_verbs_dom *v = d->vd;
    struct niqlr_verbs_ep *e = ep->ve;
    if (!v || !e) {
        return -ENODEV;
    }
    struct ibv_qp_attr a = {.qp_state = IBV_QPS_RTR,
                            .path_mtu =
                                (enum ibv_mtu)(mine->mtu < peer->mtu ? mine->mtu : peer->mtu),
                            .rq_psn = peer->psn,
                            .dest_qp_num = peer->qpn,
                            .ah_attr = {.sl = 0, .port_num = (uint8_t)v->port},
                            .max_dest_rd_atomic = 0,
                            .min_rnr_timer = 12}; /* 0.64 ms */
    if (v->link_layer == 2) { /* RoCE: always routed by GID */
        a.ah_attr.is_global = 1;
        memcpy(a.ah_attr.grh.dgid.raw, peer->gid, 16);
        a.ah_attr.grh.sgid_index = (uint8_t)v->gid_index;
        a.ah_attr.grh.hop_limit = 64;
        a.ah_attr.grh.traffic_class = 0;
    } else { /* InfiniBand: LID; a GRH only across subnets */
        a.ah_attr.dlid = peer->lid;
        if (peer->gid_valid && memcmp(peer->gid, v->gid.raw, 8) != 0) {
            a.ah_attr.is_global = 1;
            memcpy(a.ah_attr.grh.dgid.raw, peer->gid, 16);
            a.ah_attr.grh.sgid_index = (uint8_t)v->gid_index;
            a.ah_attr.grh.hop_limit = 64;
        }
    }
    niqlr_ibv *I = &v->I;
    if (I->modify_qp(e->qp,
                     &a,
                     IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                         IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER)) {
        return errno ? -errno : -EIO;
    }
    a = (struct ibv_qp_attr){.qp_state = IBV_QPS_RTS,
                             .sq_psn = e->psn,
                             .max_rd_atomic = 0,
                             .timeout = (uint8_t)(d->o.ack_timeout < 0 ? 14 : d->o.ack_timeout),
                             .retry_cnt = (uint8_t)(d->o.retry_cnt < 0 ? 7 : d->o.retry_cnt),
                             .rnr_retry = (uint8_t)(d->o.rnr_retry < 0 ? 7 : d->o.rnr_retry)};
    if (I->modify_qp(e->qp,
                     &a,
                     IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                         IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC)) {
        return errno ? -errno : -EIO;
    }
    return 0;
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
        uint64_t gap = ep->live_gap;
        ep->live_gap =
            ep->live_gap < NIQLR_LIVE_MAX_GAP_NS / 2 ? ep->live_gap * 2 : NIQLR_LIVE_MAX_GAP_NS;
        if (ep->live_gap < ep->live_idle) {
            ep->live_gap = ep->live_idle;
        }
        ep->live_next = e->live_posted + gap;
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
        uint64_t due = e->live_posted + ep->live_gap;
        *wake = due > now ? due : now + ep->live_gap;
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

#endif /* NIQL_REMOTE_HAVE_VERBS */
