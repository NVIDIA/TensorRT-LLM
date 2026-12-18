// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// The mover's native core: see mover_core.h.
#include "mover_core.h"

#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace kvp
{

int64_t now_ns()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// Elements of n bytes at p, `width` bytes each, whose `mask` bits are all set (not finite): one pass that only asks
// whether there is one, a second that counts them when there is (fastpass.py's kvp_scan).
static uint64_t scan(uint8_t const* p, uint64_t n, int width, uint32_t mask)
{
    uint64_t count = 0, i;
    if (width == 1)
    {
        const uint8_t m = (uint8_t) mask;
        uint8_t hit = 0;
        for (i = 0; i < n; ++i)
            hit |= (uint8_t) ((p[i] & m) == m);
        if (!hit)
            return 0;
        for (i = 0; i < n; ++i)
            count += (p[i] & m) == m;
    }
    else if (width == 2)
    {
        uint16_t const* q = (uint16_t const*) (void const*) p;
        const uint16_t m = (uint16_t) mask;
        const uint64_t k = n / 2;
        uint16_t hit = 0;
        for (i = 0; i < k; ++i)
            hit |= (uint16_t) ((q[i] & m) == m);
        if (!hit)
            return 0;
        for (i = 0; i < k; ++i)
            count += (q[i] & m) == m;
    }
    else if (width == 4)
    {
        uint32_t const* q = (uint32_t const*) (void const*) p;
        const uint64_t k = n / 4;
        uint32_t hit = 0;
        for (i = 0; i < k; ++i)
            hit |= (uint32_t) ((q[i] & mask) == mask);
        if (!hit)
            return 0;
        for (i = 0; i < k; ++i)
            count += (q[i] & mask) == mask;
    }
    return count;
}

int page_pass(Xxh3 const& x, int64_t n_pages, uint64_t const* first, uint64_t const* addr, uint64_t const* len,
    GroupPlan const& plan, uint64_t chunk, uint64_t* out_hash, uint64_t* out_counts)
{
    void* st = x.create();
    const int64_t n_regions = (int64_t) plan.reg_end.size();
    const uint64_t page_bytes = plan.page_bytes;
    if (!st)
        return -1;
    for (int64_t pg = 0; pg < n_pages; ++pg)
    {
        uint64_t* counts = out_counts + pg * n_regions;
        uint64_t pos = 0;
        for (int64_t r = 0; r < n_regions; ++r)
            counts[r] = 0;
        x.reset(st);
        int64_t r = 0;
        for (uint64_t k = first[pg]; k < first[pg + 1] && pos < page_bytes; ++k)
        {
            uint8_t const* base = (uint8_t const*) (uintptr_t) addr[k];
            const uint64_t n = len[k] < page_bytes - pos ? len[k] : page_bytes - pos;
            uint64_t off = 0;
            while (off < n)
            {
                const uint64_t take = n - off < chunk ? n - off : chunk;
                uint8_t const* p = base + off;
                uint64_t at = pos;
                const uint64_t end = pos + take;
                x.update(st, p, (size_t) take);
                while (at < end)
                {
                    while (at >= plan.reg_end[r])
                        ++r;
                    const uint64_t stop = end < plan.reg_end[r] ? end : plan.reg_end[r];
                    if (plan.width[r])
                    {
                        if ((stop - at) % (uint64_t) plan.width[r])
                        {
                            x.free_state(st);
                            return -2;
                        }
                        counts[r] += scan(p + (at - pos), stop - at, plan.width[r], plan.mask[r]);
                    }
                    at = stop;
                }
                off += take;
                pos += take;
            }
        }
        if (pos < page_bytes)
        {
            x.free_state(st);
            return (int) (-3 - pg);
        }
        out_hash[pg] = (uint64_t) x.digest(st);
    }
    x.free_state(st);
    return 0;
}

Core::Core(std::map<int, GroupPlan> groups, Xxh3 const* xxh3, std::map<int, std::pair<int, std::vector<int>>> threads,
    uint32_t pages_per_job, uint64_t chunk, int kinds)
    : groups_(std::move(groups))
    , xxh3_(*xxh3)
    , pages_per_job_(std::max<uint32_t>(1, pages_per_job))
    , chunk_(chunk)
    , kq_times_(kinds)
    , kq_bytes_(kinds, 0)
{
    for (auto& [numa, spec] : threads)
    {
        auto node = std::make_unique<Node>();
        node->cpus = spec.second;
        Node* raw = node.get();
        int const id = numa;
        for (int i = 0; i < std::max(1, spec.first); ++i)
            raw->threads.emplace_back([this, raw, id] { work(raw, id); });
        nodes_[numa] = std::move(node);
    }
}

Core::~Core()
{
    close();
}

void Core::close()
{
    std::lock_guard<std::mutex> closing(close_mu_); // a second caller returns once the first joined every worker
    if (closed_)
        return;
    stop_ = true;
    for (auto& [numa, node] : nodes_)
    {
        {
            std::lock_guard<std::mutex> g(node->mu);
        }
        node->cv.notify_all();
    }
    for (auto& [numa, node] : nodes_)
        for (auto& t : node->threads)
            if (t.joinable())
                t.join();
    closed_ = true;
    {
        std::lock_guard<std::mutex> g(done_mu_);
    }
    done_cv_.notify_all();
}

void Core::submit(uint64_t key, int kind, int group, uint32_t pages, uint64_t const* first, uint64_t const* addr,
    uint64_t const* len, size_t runs, uint32_t const* page_numa, uint64_t const* want,
    std::vector<std::pair<uint32_t, uint32_t>> const& ranges)
{
    if (stop_)
        throw std::runtime_error("the mover's core is closed");
    auto g = groups_.find(group);
    if (g == groups_.end())
        throw std::invalid_argument("layer group " + std::to_string(group) + " is not in this layout");
    if (!pages)
        throw std::invalid_argument("no pages");
    if (kind < 0 || (size_t) kind >= kq_times_.size())
        throw std::invalid_argument("an unknown task kind");
    if (first[0] != 0 || first[pages] != runs)
        throw std::invalid_argument("the page runs do not tile the runs");
    for (uint32_t p = 0; p < pages; ++p)
    {
        if (first[p + 1] <= first[p])
            throw std::invalid_argument("a page without runs");
        if (nodes_.find((int) page_numa[p]) == nodes_.end())
            throw std::invalid_argument("no worker pool on NUMA node " + std::to_string(page_numa[p]));
    }
    GroupPlan const& plan = g->second;
    auto t = std::make_shared<Task>();
    t->key = key;
    t->kind = kind;
    t->group = group;
    t->pages = pages;
    t->plan = &plan;
    t->first.assign(first, first + pages + 1);
    t->addr.assign(addr, addr + runs);
    t->len.assign(len, len + runs);
    if (want != nullptr)
        t->want.assign(want, want + pages);
    t->hashes.assign(pages, 0);
    t->counts.assign((size_t) pages * plan.reg_end.size(), 0);
    t->checked.assign(pages, ranges.empty() ? 1 : 0);
    std::vector<std::pair<uint32_t, uint32_t>> todo;
    if (ranges.empty())
    {
        todo.emplace_back(0, pages);
    }
    else
    {
        for (auto [lo, hi] : ranges)
        {
            if (lo >= hi || hi > pages)
                throw std::invalid_argument("a checked range outside the task's pages");
            todo.emplace_back(lo, hi);
            for (uint32_t p = lo; p < hi; ++p)
                t->checked[p] = 1;
        }
    }
    // jobs: consecutive pages that start on one node, pages_per_job at most (Mover.submit's split)
    std::vector<std::pair<int, Job>> jobs;
    for (auto [lo, hi] : todo)
    {
        uint32_t p = lo;
        while (p < hi)
        {
            int const numa = (int) page_numa[p];
            uint32_t q = p + 1;
            while (q < hi && q - p < pages_per_job_ && (int) page_numa[q] == numa)
                ++q;
            jobs.emplace_back(numa, Job{t, p, q, 0, (uint64_t) (q - p) * plan.page_bytes});
            p = q;
        }
    }
    t->left = (int) jobs.size();
    const int64_t now = now_ns();
    {
        std::lock_guard<std::mutex> lk(kq_mu_);
        for (auto& [numa, j] : jobs)
        {
            j.queued_ns = now;
            kq_times_[kind].insert(now);
            kq_bytes_[kind] += j.bytes;
        }
    }
    for (auto& [numa, j] : jobs)
    {
        Node* node = nodes_.at(numa).get();
        {
            std::lock_guard<std::mutex> lk(node->mu);
            node->q.push_back(std::move(j));
        }
        node->cv.notify_one();
    }
}

void Core::work(Node* node, int numa)
{
    const std::string name = "kvpool-mvw" + std::to_string(numa); // (as the Python path's kvpool-mover<numa>_<i>)
    pthread_setname_np(pthread_self(), name.substr(0, 15).c_str());
    if (!node->cpus.empty())
    {
        cpu_set_t set;
        CPU_ZERO(&set);
        for (int c : node->cpus)
            CPU_SET(c, &set);
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set); // (as Mover._pin: a core it cannot have is ignored)
    }
    for (;;)
    {
        Job job;
        {
            std::unique_lock<std::mutex> lk(node->mu);
            node->cv.wait(lk, [&] { return stop_ || !node->q.empty(); });
            if (node->q.empty())
                return; // stopping, and every queued job ran
            job = std::move(node->q.front());
            node->q.pop_front();
        }
        run_job(node, job);
    }
}

void Core::run_job(Node* node, Job& job)
{
    Task& t = *job.task;
    {
        std::lock_guard<std::mutex> lk(kq_mu_);
        auto it = kq_times_[t.kind].find(job.queued_ns);
        if (it != kq_times_[t.kind].end())
            kq_times_[t.kind].erase(it);
        kq_bytes_[t.kind] -= job.bytes;
    }
    const int64_t t0 = now_ns();
    const size_t R = t.plan->reg_end.size();
    int const rc = page_pass(xxh3_, (int64_t) (job.p1 - job.p0), t.first.data() + job.p0, t.addr.data(), t.len.data(),
        *t.plan, chunk_, t.hashes.data() + job.p0, t.counts.data() + (size_t) job.p0 * R);
    const int64_t busy = now_ns() - t0;
    if (rc != 0)
    {
        std::string why;
        if (rc <= -3)
        {
            const uint32_t p = job.p0 + (uint32_t) (-3 - rc);
            uint64_t held = 0;
            for (uint64_t k = t.first[p]; k < t.first[p + 1]; ++k)
                held += t.len[k];
            why = "ValueError: the runs hold " + std::to_string(held) + " B of a " + std::to_string(t.plan->page_bytes)
                + " B page";
        }
        else
        {
            why = rc == -2 ? "ValueError: a region's elements cut by a piece"
                           : "ValueError: the C pass failed (" + std::to_string(rc) + ")";
        }
        std::lock_guard<std::mutex> lk(t.mu);
        if (t.error.empty())
            t.error = why;
    }
    else
    {
        node->bytes += job.bytes;
    }
    node->busy_ns += busy;
    node->jobs += 1;
    t.busy_ns += busy;
    if (t.left.fetch_sub(1) == 1)
        finish(job.task);
}

void Core::finish(std::shared_ptr<Task> const& t)
{
    Done d;
    d.task = t;
    const size_t R = t->plan->reg_end.size();
    d.per_region.assign(R, 0);
    if (t->error.empty())
    {
        bool const check = !t->want.empty();
        for (uint32_t p = 0; p < t->pages; ++p)
        {
            if (!t->checked[p])
                continue;
            ++d.checked;
            uint64_t const* c = t->counts.data() + (size_t) p * R;
            bool any = false;
            for (size_t r = 0; r < R; ++r)
            {
                d.per_region[r] += c[r];
                any |= c[r] != 0;
            }
            if (any)
                d.bad.push_back(p);
            if (check && t->hashes[p] != t->want[p])
                d.mismatch.push_back(p);
        }
    }
    {
        std::lock_guard<std::mutex> lk(done_mu_);
        done_.push_back(std::move(d));
    }
    done_cv_.notify_one();
}

std::vector<Done> Core::wait(double timeout_s, size_t max_n)
{
    std::vector<Done> out;
    std::unique_lock<std::mutex> lk(done_mu_);
    if (done_.empty() && timeout_s > 0)
        done_cv_.wait_for(lk, std::chrono::duration<double>(timeout_s), [&] { return !done_.empty() || stop_; });
    while (!done_.empty() && out.size() < max_n)
    {
        out.push_back(std::move(done_.front()));
        done_.pop_front();
    }
    return out;
}

std::map<int, Core::NodeStats> Core::node_stats()
{
    std::map<int, NodeStats> out;
    for (auto& [numa, node] : nodes_)
        out[numa] = NodeStats{
            (int) node->threads.size(), node->cpus, node->bytes.load(), node->jobs.load(), node->busy_ns.load() / 1e9};
    return out;
}

std::vector<Core::KindQueue> Core::queue_stats()
{
    std::vector<KindQueue> out;
    const int64_t now = now_ns();
    std::lock_guard<std::mutex> lk(kq_mu_);
    for (size_t k = 0; k < kq_times_.size(); ++k)
        out.push_back(KindQueue{(uint64_t) kq_times_[k].size(), kq_bytes_[k],
            kq_times_[k].empty() ? 0.0 : (now - *kq_times_[k].begin()) / 1e9});
    return out;
}

} // namespace kvp
