// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// The mover's native core (kv_pool/mover.py, MOVER_NATIVE): its tasks' pages as arrays end to end, hashed and
// scanned on worker threads of its own -- pinned per NUMA node, never holding the Python lock -- with each task's
// verdict summed here, so the Python around it does a constant amount of work a task, none a page.
//
// - A task is pages of one layer group: page p is the runs [first[p], first[p + 1]) of (addr, len) in this process,
//   resolved and checked by the Python around it (one numpy pass a task: Mover._plan's refusals are said there),
//   hashed on the pool of the NUMA node it starts on (page_numa).
// - The pass is fastpass.py's kvp_pass, unchanged: python-xxhash's own XXH3 (its exported streaming functions, by
//   address: a signature is bit for bit xxhash.xxh3_64's), and the non-finite scan per region with its element
//   width, hashed then scanned chunk by chunk while in cache.
// - A task is cut into jobs of at most pages_per_job consecutive pages of one node on that node's queue; the job
//   that ends a task sums its verdict and puts it on the done queue, which `wait` hands to Python (the lock released
//   while it waits). A task is never dropped: one whose job fails ends with that error, and close() runs every
//   queued job before its threads stop.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace kvp
{

// python-xxhash's XXH3 streaming functions, as fastpass._xxh3_functions finds them (its _XXH3 struct's layout)
struct Xxh3
{
    void* (*create)();
    int (*reset)(void*);
    int (*update)(void*, void const*, size_t);
    unsigned long long (*digest)(void const*);
    int (*free_state)(void*);
};

struct GroupPlan
{
    uint64_t page_bytes = 0;
    std::vector<uint64_t> reg_end; // region r ends at byte reg_end[r] of the page
    std::vector<int32_t> width;    // its element width; 0: not scanned
    std::vector<uint32_t> mask;    // the bits whose all being set means "not finite"
};

// kvp_pass of fastpass.py: every page of [first, first + n_pages): its xxh3_64 and non-finite elements per region.
// 0, or -1 (no hash state), -2 (a region cut by a piece), -(3 + pg) (page pg of the call is short).
int page_pass(Xxh3 const& x, int64_t n_pages, uint64_t const* first, uint64_t const* addr, uint64_t const* len,
    GroupPlan const& plan, uint64_t chunk, uint64_t* out_hash, uint64_t* out_counts);

struct Task
{
    uint64_t key = 0;
    int kind = 0;
    int group = 0;
    uint32_t pages = 0;
    GroupPlan const* plan = nullptr;
    std::vector<uint64_t> first;          // pages + 1 run indices
    std::vector<uint64_t> addr, len;
    std::vector<uint64_t> want;           // the writers' signatures (empty: a sign task)
    std::vector<uint8_t> checked;         // page hashed (a land pull's unread parts are not)
    std::vector<uint64_t> hashes, counts; // pages, pages x regions
    std::atomic<int> left{0};
    std::atomic<int64_t> busy_ns{0};
    std::mutex mu;
    std::string error;
};

struct Done
{
    std::shared_ptr<Task> task;
    // over the checked pages: page indices (ascending) whose hash is not the writer's, and whose scan found any
    std::vector<uint32_t> mismatch, bad;
    std::vector<uint64_t> per_region;
    uint32_t checked = 0;
};

class Core
{
public:
    // threads[numa]: the node's worker count and the cores they are pinned to (none: not pinned)
    Core(std::map<int, GroupPlan> groups, Xxh3 const* xxh3, std::map<int, std::pair<int, std::vector<int>>> threads,
        uint32_t pages_per_job, uint64_t chunk, int kinds);
    ~Core();

    // queues a task (throws std::invalid_argument on arrays that do not fit together); want: the writers' signatures
    // (nullptr: a sign task); ranges: [lo, hi) page ranges to hash (empty: every page)
    void submit(uint64_t key, int kind, int group, uint32_t pages, uint64_t const* first, uint64_t const* addr,
        uint64_t const* len, size_t runs, uint32_t const* page_numa, uint64_t const* want,
        std::vector<std::pair<uint32_t, uint32_t>> const& ranges);
    // the tasks that ended since, waiting up to timeout_s for one; max_n at most
    std::vector<Done> wait(double timeout_s, size_t max_n);
    void close();

    struct NodeStats
    {
        int threads;
        std::vector<int> cpus;
        uint64_t bytes, jobs;
        double busy_s;
    };

    struct KindQueue
    {
        uint64_t jobs, bytes;
        double oldest_s;
    };

    std::map<int, NodeStats> node_stats();
    std::vector<KindQueue> queue_stats();

private:
    struct Job
    {
        std::shared_ptr<Task> task;
        uint32_t p0, p1;
        int64_t queued_ns;
        uint64_t bytes;
    };

    struct Node
    {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<Job> q;
        std::vector<std::thread> threads;
        std::vector<int> cpus;
        std::atomic<uint64_t> bytes{0}, jobs{0};
        std::atomic<int64_t> busy_ns{0};
    };

    void work(Node* node, int numa);
    void run_job(Node* node, Job& job);
    void finish(std::shared_ptr<Task> const& t);

    std::map<int, GroupPlan> groups_;
    Xxh3 xxh3_;
    uint32_t pages_per_job_;
    uint64_t chunk_;
    std::map<int, std::unique_ptr<Node>> nodes_;
    std::atomic<bool> stop_{false};
    std::mutex close_mu_;
    bool closed_ = false;
    std::mutex done_mu_;
    std::condition_variable done_cv_;
    std::deque<Done> done_;
    // queued jobs per kind: count, bytes and their queue times (the oldest is the stats line's oldest_s)
    std::mutex kq_mu_;
    std::vector<std::multiset<int64_t>> kq_times_;
    std::vector<uint64_t> kq_bytes_;
};

int64_t now_ns();

// An address interval [base, base + len) with one more number (a registration's VMM chunk, a span's device).
struct Ivl
{
    uint64_t base, len, aux;
};

// NixlPullSource._page_descs (mover.py), by arrays: page p of a pull lands in the runs [first[p], first[p + 1]) of
// (addr, len) and is read from the source's regions (base + stride x src_page[p], size each, in order); each piece is
// cut where a destination run or a region ends (_pair), where one of this agent's registrations ends (_local_cuts),
// at the VMM chunk of the source registration holding it (_chunks), and takes the device of the source span holding
// it (_Peer.device_of); with `merge`, neighbours on both sides inside one chunk and one registration go as one
// (_merged). The same rows, in the same order. `registered`, `chunks`, `spans` sorted by base and disjoint (the
// caller checks; where they are not, the Python loop is the only one that holds). Returns the rows before the merge;
// `missing` is set to an address no span holds (the rows are then not to be used: _Peer.device_of raises).
size_t pull_descs(uint32_t pages, uint64_t const* first, uint64_t const* addr, uint64_t const* len,
    int64_t const* src_page, uint64_t const* regions, size_t n_regions, std::vector<Ivl> const& registered,
    std::vector<Ivl> const& chunks, std::vector<Ivl> const& spans, bool merge, std::vector<uint64_t>& local,
    std::vector<uint64_t>& remote, bool& missing, uint64_t& missing_at);

} // namespace kvp
