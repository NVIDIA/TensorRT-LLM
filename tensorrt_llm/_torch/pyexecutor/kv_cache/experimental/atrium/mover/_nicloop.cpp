// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// atrium's native NIC loop (nicloop.py): a NIXL agent whose one-sided transfers are posted and driven to completion
// by a thread of its own, never by the Python interpreter. A transfer with the UCX backend advances only while its
// status is polled; polled from Python, every poll waits for the interpreter lock behind the process's other threads
// (a busy executor cut the per-GPU landing rate several-fold). Here one loop thread posts queued jobs and
// polls every job in flight; Python only queues a job (addresses copied) and reads its status word.
//
// C ABI (ctypes; every call releases the interpreter lock):
//   void*   nl_create(name, ucx_tls, ucx_net_devices, ucx_gid_index)   NULL on failure (nl_error)
//   int     nl_register(h, kind, addrs, lens, n, dev)                  kind 0 DRAM, 1 VRAM; 0 = ok
//   int64   nl_metadata(h, buf, cap)                                   bytes needed (copied when <= cap)
//   int     nl_load(h, blob, n, name_out, cap)                         the remote agent's name; 0 = ok
//   int64   nl_post(h, op, remote, lkind, ldev, rkind, rdev, la, ra, ln, n)   op 0 READ, 1 WRITE; job id > 0
//   int     nl_state(h, id)                                            0 queued / in flight, 1 done, < 0 failed:
//                                                                      -1xx createXferReq, -2xx postXferReq, -3xx in
//                                                                      flight (xx = -nixl_status_t); -999 unknown id
//                                                                      (a done / failed id is forgotten once read)
//   int64   nl_stats(h, out, n)                                        posted, done, failed, polls, max in flight
//   void    nl_destroy(h)
//   const char* nl_error()                                             the last creation error (this thread)
#include <nixl.h>

#include <dlfcn.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

thread_local std::string g_error;

struct Job {
    int64_t id = 0;
    nixl_xfer_op_t op = NIXL_READ;
    std::string remote;
    nixl_mem_t lkind = VRAM_SEG, rkind = DRAM_SEG;
    uint64_t ldev = 0, rdev = 0;
    std::vector<int64_t> la, ra, ln;
    nixlXferReqH *req = nullptr;
};

typedef int (*cuCtxGetCurrent_t)(void **);
typedef int (*cuCtxSetCurrent_t)(void *);

struct Loop {
    void *cuda_ctx = nullptr;  // the creating thread's CUDA context, made current in the loop thread
    nixlAgent *agent = nullptr;
    nixlBackendH *backend = nullptr;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Job *> queued;
    std::unordered_map<int64_t, int> status;  // id -> 0 / 1 / -1
    std::atomic<bool> stop{false};
    std::thread th;
    int64_t next_id = 1;
    std::atomic<int64_t> posted{0}, done{0}, failed{0}, polls{0}, max_inflight{0};

    void finish(Job *j, int st) {
        if (j->req) agent->releaseXferReq(j->req);
        {
            std::lock_guard<std::mutex> g(mu);
            status[j->id] = st;
        }
        (st == 1 ? done : failed)++;
        delete j;
    }

    void start(Job *j) {
        nixl_xfer_dlist_t l(j->lkind), r(j->rkind);
        for (size_t i = 0; i < j->ln.size(); ++i) {
            l.addDesc(nixlBasicDesc((uintptr_t)j->la[i], (size_t)j->ln[i], j->ldev));
            r.addDesc(nixlBasicDesc((uintptr_t)j->ra[i], (size_t)j->ln[i], j->rdev));
        }
        nixl_status_t c = agent->createXferReq(j->op, l, r, j->remote, j->req);
        if (c != NIXL_SUCCESS) {
            j->req = nullptr;
            finish(j, -100 + (int)c);  // (-1xx: createXferReq refused, xx = -nixl_status_t)
            return;
        }
        nixl_status_t s = agent->postXferReq(j->req);
        posted++;
        if (s == NIXL_SUCCESS) {
            finish(j, 1);
        } else if (s != NIXL_IN_PROG) {
            finish(j, -200 + (int)s);  // (-2xx: postXferReq failed)
        } else {
            inflight.push_back(j);
        }
    }

    std::vector<Job *> inflight;

    void run() {
        if (cuda_ctx) {
            void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
            if (!lib) lib = dlopen("libcuda.so.1", RTLD_NOW);
            auto set = lib ? (cuCtxSetCurrent_t)dlsym(lib, "cuCtxSetCurrent") : nullptr;
            if (set) set(cuda_ctx);
        }
        while (!stop.load(std::memory_order_relaxed)) {
            std::deque<Job *> take;
            {
                std::unique_lock<std::mutex> g(mu);
                if (queued.empty() && inflight.empty()) {
                    cv.wait_for(g, std::chrono::milliseconds(5));
                }
                take.swap(queued);
            }
            for (Job *j : take) start(j);
            if ((int64_t)inflight.size() > max_inflight.load()) max_inflight = (int64_t)inflight.size();
            for (size_t i = 0; i < inflight.size();) {
                Job *j = inflight[i];
                nixl_status_t s = agent->getXferStatus(j->req);
                polls++;
                if (s == NIXL_IN_PROG) {
                    ++i;
                    continue;
                }
                inflight[i] = inflight.back();
                inflight.pop_back();
                finish(j, s == NIXL_SUCCESS ? 1 : -300 + (int)s);  // (-3xx: failed in flight)
            }
            if (!inflight.empty()) std::this_thread::yield();
        }
        for (Job *j : inflight) finish(j, -1);
        inflight.clear();
    }
};

struct EnvGuard {  // the UCX settings of this agent only, as NicAgent sets them around nixl_agent()
    std::vector<std::pair<std::string, std::string>> saved;
    std::vector<std::string> unset;
    void set(const char *k, const char *v) {
        if (!v || !*v) return;
        const char *old = getenv(k);
        if (old) saved.emplace_back(k, old); else unset.emplace_back(k);
        setenv(k, v, 1);
    }
    ~EnvGuard() {
        for (auto &kv : saved) setenv(kv.first.c_str(), kv.second.c_str(), 1);
        for (auto &k : unset) unsetenv(k.c_str());
    }
};

}  // namespace

extern "C" {

const char *nl_error() { return g_error.c_str(); }

void *nl_create(const char *name, const char *tls, const char *devices, const char *gid) {
    try {
        auto *lp = new Loop();
        {
            EnvGuard env;
            env.set("UCX_TLS", tls);
            env.set("UCX_NET_DEVICES", devices);
            env.set("UCX_IB_GID_INDEX", gid);
            nixlAgentConfig cfg;
            cfg.useProgThread = false;  // (this loop drives the transfers)
            // registrations and peer loads come from Python threads while the loop thread posts and polls
            cfg.syncMode = nixl_thread_sync_t::NIXL_THREAD_SYNC_RW;
            lp->agent = new nixlAgent(name, cfg);
            nixl_mem_list_t mems;
            nixl_b_params_t params;
            lp->agent->getPluginParams("UCX", mems, params);
            if (lp->agent->createBackend("UCX", params, lp->backend) != NIXL_SUCCESS) {
                g_error = "createBackend(UCX) failed";
                delete lp->agent;
                delete lp;
                return nullptr;
            }
        }
        {
            void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
            if (!lib) lib = dlopen("libcuda.so.1", RTLD_NOW);
            auto get = lib ? (cuCtxGetCurrent_t)dlsym(lib, "cuCtxGetCurrent") : nullptr;
            if (get) get(&lp->cuda_ctx);
        }
        lp->th = std::thread([lp] { lp->run(); });
        return lp;
    } catch (const std::exception &e) {
        g_error = e.what();
        return nullptr;
    }
}

int nl_register(void *h, int kind, const int64_t *addrs, const int64_t *lens, int n, int dev) {
    auto *lp = static_cast<Loop *>(h);
    nixl_reg_dlist_t d(kind == 1 ? VRAM_SEG : DRAM_SEG);
    for (int i = 0; i < n; ++i) d.addDesc(nixlBlobDesc((uintptr_t)addrs[i], (size_t)lens[i], (uint64_t)dev, ""));
    return lp->agent->registerMem(d) == NIXL_SUCCESS ? 0 : -1;
}

int64_t nl_metadata(void *h, char *buf, int64_t cap) {
    auto *lp = static_cast<Loop *>(h);
    nixl_blob_t md;
    if (lp->agent->getLocalMD(md) != NIXL_SUCCESS) return -1;
    if ((int64_t)md.size() <= cap && buf) memcpy(buf, md.data(), md.size());
    return (int64_t)md.size();
}

int nl_load(void *h, const char *blob, int64_t n, char *name_out, int cap) {
    auto *lp = static_cast<Loop *>(h);
    std::string name;
    if (lp->agent->loadRemoteMD(nixl_blob_t(blob, (size_t)n), name) != NIXL_SUCCESS) return -1;
    if ((int)name.size() + 1 > cap) return -2;
    memcpy(name_out, name.c_str(), name.size() + 1);
    return 0;
}

int64_t nl_post(void *h, int op, const char *remote, int lkind, int64_t ldev, int rkind, int64_t rdev,
                const int64_t *la, const int64_t *ra, const int64_t *ln, int64_t n) {
    auto *lp = static_cast<Loop *>(h);
    auto *j = new Job();
    j->op = op == 1 ? NIXL_WRITE : NIXL_READ;
    j->remote = remote;
    j->lkind = lkind == 1 ? VRAM_SEG : DRAM_SEG;
    j->rkind = rkind == 1 ? VRAM_SEG : DRAM_SEG;
    j->ldev = (uint64_t)ldev;
    j->rdev = (uint64_t)rdev;
    j->la.assign(la, la + n);
    j->ra.assign(ra, ra + n);
    j->ln.assign(ln, ln + n);
    {
        std::lock_guard<std::mutex> g(lp->mu);
        j->id = lp->next_id++;
        lp->status[j->id] = 0;
        lp->queued.push_back(j);
    }
    lp->cv.notify_one();
    return j->id;
}

int nl_state(void *h, int64_t id) {
    auto *lp = static_cast<Loop *>(h);
    std::lock_guard<std::mutex> g(lp->mu);
    auto it = lp->status.find(id);
    if (it == lp->status.end()) return -999;
    int st = it->second;
    if (st != 0) lp->status.erase(it);
    return st;
}

int64_t nl_stats(void *h, int64_t *out, int n) {
    auto *lp = static_cast<Loop *>(h);
    int64_t v[5] = {lp->posted.load(), lp->done.load(), lp->failed.load(), lp->polls.load(), lp->max_inflight.load()};
    for (int i = 0; i < n && i < 5; ++i) out[i] = v[i];
    return 5;
}

void nl_destroy(void *h) {
    auto *lp = static_cast<Loop *>(h);
    lp->stop = true;
    lp->cv.notify_one();
    if (lp->th.joinable()) lp->th.join();
    delete lp->agent;
    delete lp;
}

}  // extern "C"
