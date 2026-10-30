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
 * The wake group: a leader's wake of every follower in one call, across tiers
 * (niql_remote.h, "wake group"). Nothing in a call waits:
 *   - VERBS endpoints: inline posts, back to back, each by niqlr_verbs_send's rules with its
 *     signaled send-CQ poll deferred to after the last post (the rule niql_remote_send_batch
 *     follows); a full send queue is -EAGAIN;
 *   - TCP endpoints: one MSG_DONTWAIT sendmsg of a whole frame; a frame the kernel took in part
 *     keeps its rest in the endpoint (niql_remote_send_complete finishes it);
 *   - sockets: one MSG_DONTWAIT send each; a short write is the caller's to finish;
 *   - words: the publish of niql_wake_word.h, then FUTEX_WAKE only if a waiter is announced.
 * The lock serializes the calls; it is held only by calls that never wait.
 */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "niql_remote_internal.h"
#include "niql_wake_word.h"

#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>

#if !defined(MSG_NOSIGNAL)
#define MSG_NOSIGNAL 0 /* Darwin: callers set SO_NOSIGPIPE on their sockets */
#endif

struct niql_wake_group {
    pthread_mutex_t mu;
    int closed;
    uint32_t n_eps, n_fds, n_words;
    niql_remote **eps;
    int *fds;
    niql_wake_word *words;
    int64_t *scratch; /* results when the caller passes none */
};

int32_t
niql_wake_group_create(const niql_wake_group_opts *o, niql_wake_group **out) {
    if (!out) {
        return -EINVAL;
    }
    *out = NULL;
    if (!o || o->size < sizeof *o || o->flags || o->reserved || (o->n_eps && !o->eps) ||
        (o->n_fds && !o->fds) || (o->n_words && !o->words)) {
        return -EINVAL;
    }
    for (uint32_t i = 0; i < o->n_eps; ++i) {
        niql_remote *ep = o->eps[i];
        if (!ep) {
            return -EINVAL;
        }
        for (uint32_t k = 0; k < i; ++k) {
            if (o->eps[k] == ep) {
                return -EINVAL;
            }
        }
        if (ep->connected < 0) {
            return ep->failure;
        }
        if (!ep->connected) {
            return -ENOTCONN;
        }
        if (!(ep->role & NIQL_REMOTE_ROLE_SEND) ||
            (ep->transport != NIQL_REMOTE_VERBS && ep->transport != NIQL_REMOTE_TCP)) {
            return -EOPNOTSUPP;
        }
    }
    for (uint32_t j = 0; j < o->n_fds; ++j) {
        if (o->fds[j] < 0) {
            return -EINVAL;
        }
    }
    for (uint32_t w = 0; w < o->n_words; ++w) {
        const niql_wake_word *x = &o->words[w];
        uint32_t op = x->flags & (NIQL_WAKE_STORE | NIQL_WAKE_ADD);
        if (!x->word || x->reserved ||
            (x->flags & ~(NIQL_WAKE_STORE | NIQL_WAKE_ADD | NIQL_WAKE_PRIVATE)) ||
            (op != NIQL_WAKE_STORE && op != NIQL_WAKE_ADD) || ((uintptr_t)x->word & 3u) ||
            ((uintptr_t)x->waiters & 3u)) {
            return -EINVAL;
        }
    }
    niql_wake_group *g = calloc(1, sizeof *g);
    size_t n = (size_t)o->n_eps + o->n_fds + o->n_words;
    if (!g) {
        return -ENOMEM;
    }
    g->eps = calloc(o->n_eps ? o->n_eps : 1, sizeof *g->eps);
    g->fds = calloc(o->n_fds ? o->n_fds : 1, sizeof *g->fds);
    g->words = calloc(o->n_words ? o->n_words : 1, sizeof *g->words);
    g->scratch = calloc(n ? n : 1, sizeof *g->scratch);
    if (!g->eps || !g->fds || !g->words || !g->scratch || pthread_mutex_init(&g->mu, NULL)) {
        free(g->eps);
        free(g->fds);
        free(g->words);
        free(g->scratch);
        free(g);
        return -ENOMEM;
    }
    if (o->n_eps) {
        memcpy(g->eps, o->eps, o->n_eps * sizeof *g->eps);
    }
    if (o->n_fds) {
        memcpy(g->fds, o->fds, o->n_fds * sizeof *g->fds);
    }
    if (o->n_words) {
        memcpy(g->words, o->words, o->n_words * sizeof *g->words);
    }
    g->n_eps = o->n_eps;
    g->n_fds = o->n_fds;
    g->n_words = o->n_words;
    *out = g;
    return 0;
}

/* One socket's frame: 0 whole, > 0 torn (bytes written), -EAGAIN nothing written, or -errno. */
static int64_t
fd_frame(int fd, const void *buf, uint32_t len) {
    if (!len) {
        return 0;
    }
    if (!buf) {
        return -EINVAL;
    }
    ssize_t k;
    do {
        k = send(fd, buf, len, MSG_NOSIGNAL | MSG_DONTWAIT);
    } while (k < 0 && errno == EINTR);
    if (k < 0) {
        return errno == EAGAIN || errno == EWOULDBLOCK ? -EAGAIN : -errno;
    }
    return (size_t)k == len ? 0 : k > 0 ? (int64_t)k : -EAGAIN;
}

/* The call under the lock: endpoints (VERBS posts first, their deferred polls after the last), then
 * TCP endpoints, sockets and words. Returns how many members did not take their frame whole. */
static int32_t
wake_all(niql_wake_group *g,
         const void *const *ebufs,
         const uint32_t *elens,
         const void *const *fbufs,
         const uint32_t *flens,
         uint32_t value,
         int64_t *res) {
    int32_t short_or_failed = 0;
#if NIQL_REMOTE_HAVE_VERBS
    for (uint32_t i = 0; i < g->n_eps; ++i) {
        niql_remote *ep = g->eps[i];
        if (ep->transport == NIQL_REMOTE_VERBS) {
            res[i] = niqlr_send_nowait(ep, ebufs[i], elens[i], 1);
        }
    }
    for (uint32_t i = 0; i < g->n_eps; ++i) {
        niql_remote *ep = g->eps[i];
        if (ep->transport == NIQL_REMOTE_VERBS && ep->connected > 0) {
            int r = niqlr_verbs_reap_deferred(ep);
            if (r < 0) {
                niqlr_fail(ep, r);
            }
        }
    }
    /* A poll that found a failed completion fails the endpoint: its frame may not be delivered. */
    for (uint32_t i = 0; i < g->n_eps; ++i) {
        niql_remote *ep = g->eps[i];
        if (ep->transport == NIQL_REMOTE_VERBS && res[i] == 0 && ep->connected < 0) {
            res[i] = ep->failure;
        }
    }
#endif
    for (uint32_t i = 0; i < g->n_eps; ++i) {
        niql_remote *ep = g->eps[i];
        if (ep->transport != NIQL_REMOTE_VERBS) {
            res[i] = niqlr_send_nowait(ep, ebufs[i], elens[i], 1);
        }
        short_or_failed += res[i] != 0;
    }
    for (uint32_t j = 0; j < g->n_fds; ++j) {
        int64_t r = fd_frame(g->fds[j], fbufs ? fbufs[j] : NULL, flens ? flens[j] : 0);
        res[g->n_eps + j] = r;
        short_or_failed += r != 0;
    }
    for (uint32_t w = 0; w < g->n_words; ++w) {
        const niql_wake_word *x = &g->words[w];
        uint32_t seen = niqlr_wake_word_set((_Atomic uint32_t *)x->word,
                                            (_Atomic uint32_t *)x->waiters,
                                            value,
                                            (x->flags & NIQL_WAKE_ADD) != 0);
        int64_t r = 0;
        if (seen) {
            int e = niql__futex_wake(
                (_Atomic uint32_t *)x->word, INT_MAX, (x->flags & NIQL_WAKE_PRIVATE) != 0);
            r = e ? -(int64_t)e : 1;
        }
        res[g->n_eps + g->n_fds + w] = r;
        short_or_failed += r < 0;
    }
    return short_or_failed;
}

int32_t
niql_wake_group_send(niql_wake_group *g,
                     const void *const *bufs,
                     const uint32_t *lens,
                     uint32_t value,
                     int64_t *results) {
    if (!g || ((g->n_eps || g->n_fds) && (!bufs || !lens))) {
        return -EINVAL;
    }
    pthread_mutex_lock(&g->mu);
    int32_t r;
    if (g->closed) {
        r = -EPIPE;
    } else {
        r = wake_all(g,
                     bufs,
                     lens,
                     bufs ? bufs + g->n_eps : NULL,
                     lens ? lens + g->n_eps : NULL,
                     value,
                     results ? results : g->scratch);
    }
    pthread_mutex_unlock(&g->mu);
    return r;
}

int32_t
niql_wake_group_close(niql_wake_group *g) {
    if (!g) {
        return -EINVAL;
    }
    pthread_mutex_lock(&g->mu); /* waits for a call in progress, which never waits itself */
    g->closed = 1;
    pthread_mutex_unlock(&g->mu);
    return 0;
}

void
niql_wake_group_free(niql_wake_group *g) {
    if (!g) {
        return;
    }
    niql_wake_group_close(g);
    pthread_mutex_destroy(&g->mu);
    free(g->eps);
    free(g->fds);
    free(g->words);
    free(g->scratch);
    free(g);
}
