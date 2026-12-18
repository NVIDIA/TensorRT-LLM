// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// _kvpool_native.MoverCore: the mover's native core (mover_core.h) for kv_pool/mover.py. Arrays in are numpy arrays
// of the exact dtype (read-only ones taken as they are); arrays out are numpy arrays owning their memory. Arrays that
// do not fit together are ValueError; `wait` and `close` release the Python lock while they wait.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <algorithm>

#include "mover_core.h"

namespace nb = nanobind;

namespace
{

template <class T>
using In = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

template <class T>
nb::ndarray<nb::numpy, T, nb::ndim<1>> owned(std::vector<T>&& v)
{
    auto* heap = new std::vector<T>(std::move(v));
    nb::capsule owner(heap, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
    return nb::ndarray<nb::numpy, T, nb::ndim<1>>(heap->data(), {heap->size()}, owner);
}

struct MoverCore
{
    std::unique_ptr<kvp::Core> core;
    kvp::Xxh3 xxh3;

    MoverCore(std::map<int, std::pair<uint64_t, std::vector<std::tuple<uint64_t, int32_t, uint32_t>>>> const& groups,
        uintptr_t xxh3_table, std::map<int, std::pair<int, std::vector<int>>> const& threads, uint32_t pages_per_job,
        uint64_t chunk, int kinds)
    {
        xxh3 = *reinterpret_cast<kvp::Xxh3 const*>(xxh3_table);
        std::map<int, kvp::GroupPlan> plans;
        for (auto& [gid, spec] : groups)
        {
            kvp::GroupPlan p;
            p.page_bytes = spec.first;
            for (auto& [end, width, mask] : spec.second)
            {
                p.reg_end.push_back(end);
                p.width.push_back(width);
                p.mask.push_back(mask);
            }
            if (p.reg_end.empty() || p.reg_end.back() != p.page_bytes)
                throw std::invalid_argument(
                    "layer group " + std::to_string(gid) + ": its regions do not end at its page");
            plans[gid] = std::move(p);
        }
        core = std::make_unique<kvp::Core>(std::move(plans), &xxh3, threads, pages_per_job, chunk, kinds);
    }

    void submit(uint64_t key, int kind, int group, In<uint64_t> first, In<uint64_t> addr, In<uint64_t> len,
        In<uint32_t> page_numa, std::optional<In<uint64_t>> want,
        std::vector<std::pair<uint32_t, uint32_t>> const& ranges)
    {
        const size_t pages = page_numa.shape(0), runs = addr.shape(0);
        if (first.shape(0) != pages + 1 || len.shape(0) != runs || (want && want->shape(0) != pages))
            throw std::invalid_argument("the task's arrays differ in length");
        core->submit(key, kind, group, (uint32_t) pages, first.data(), addr.data(), len.data(), runs, page_numa.data(),
            want ? want->data() : nullptr, ranges);
    }

    nb::list wait(double timeout_s, size_t max_n)
    {
        std::vector<kvp::Done> got;
        {
            nb::gil_scoped_release unlocked;
            got = core->wait(timeout_s, max_n);
        }
        nb::list out;
        for (auto& d : got)
        {
            kvp::Task& t = *d.task;
            out.append(nb::make_tuple(t.key, t.error, t.busy_ns.load() / 1e9, owned(std::move(t.hashes)),
                owned(std::move(d.mismatch)), owned(std::move(d.bad)), owned(std::move(d.per_region)), d.checked));
        }
        return out;
    }

    nb::tuple stats()
    {
        nb::dict nodes;
        for (auto& [numa, s] : core->node_stats())
        {
            nb::dict n;
            n["threads"] = s.threads;
            n["cpus"] = s.cpus;
            n["bytes"] = s.bytes;
            n["busy_s"] = s.busy_s;
            n["jobs"] = s.jobs;
            nodes[nb::int_(numa)] = n;
        }
        nb::list queue;
        for (auto& q : core->queue_stats())
            queue.append(nb::make_tuple(q.jobs, q.bytes, q.oldest_s));
        return nb::make_tuple(nodes, queue);
    }

    void close()
    {
        nb::gil_scoped_release unlocked;
        core->close();
    }
};

// a pull's descriptors (kvp::pull_descs) against one generation rank's registrations and this agent's own: built once
// a peer, sorted and checked disjoint here (ValueError if not: the Python loop is the one that holds then)
struct PullTables
{
    std::vector<kvp::Ivl> registered, chunks, spans;

    static std::vector<kvp::Ivl> table(In<uint64_t> flat, size_t width, char const* what)
    {
        if (flat.shape(0) % width)
            throw std::invalid_argument(std::string(what) + ": not whole rows");
        std::vector<kvp::Ivl> v;
        for (size_t k = 0; k < flat.shape(0); k += width)
            v.push_back(kvp::Ivl{flat.data()[k], flat.data()[k + 1], width > 2 ? flat.data()[k + 2] : 0});
        std::sort(v.begin(), v.end(), [](kvp::Ivl const& a, kvp::Ivl const& b) { return a.base < b.base; });
        for (size_t k = 1; k < v.size(); ++k)
            if (v[k - 1].base + v[k - 1].len > v[k].base)
                throw std::invalid_argument(std::string(what) + ": intervals overlap");
        return v;
    }

    PullTables(In<uint64_t> registered_, In<uint64_t> chunks_, In<uint64_t> spans_)
        : registered(table(registered_, 2, "registered"))
        , chunks(table(chunks_, 3, "chunks"))
        , spans(table(spans_, 3, "spans"))
    {
    }

    // (local (n, 3), remote (n, 3), descriptors before the merge, an address no span holds or None)
    nb::tuple descs(
        In<uint64_t> first, In<uint64_t> addr, In<uint64_t> len, In<int64_t> src_page, In<uint64_t> regions, bool merge)
    {
        const size_t pages = src_page.shape(0);
        if (first.shape(0) != pages + 1 || len.shape(0) != addr.shape(0) || regions.shape(0) % 3
            || (pages && first.data()[pages] > addr.shape(0)))
            throw std::invalid_argument("the pull's arrays differ in length");
        std::vector<uint64_t> local, remote;
        bool missing = false;
        uint64_t at = 0;
        size_t cut;
        {
            nb::gil_scoped_release unlocked;
            cut = kvp::pull_descs((uint32_t) pages, first.data(), addr.data(), len.data(), src_page.data(),
                regions.data(), regions.shape(0) / 3, registered, chunks, spans, merge, local, remote, missing, at);
        }
        if (missing)
            return nb::make_tuple(nb::none(), nb::none(), cut, at);
        const size_t n = local.size() / 3;
        auto shaped = [n](std::vector<uint64_t>&& v)
        {
            auto* heap = new std::vector<uint64_t>(std::move(v));
            nb::capsule owner(heap, [](void* p) noexcept { delete static_cast<std::vector<uint64_t>*>(p); });
            return nb::ndarray<nb::numpy, uint64_t, nb::ndim<2>>(heap->data(), {n, 3}, owner);
        };
        return nb::make_tuple(shaped(std::move(local)), shaped(std::move(remote)), cut, nb::none());
    }
};

} // namespace

void kvp_bind_mover(nb::module_& m)
{
    nb::class_<PullTables>(m, "PullTables")
        .def(nb::init<In<uint64_t>, In<uint64_t>, In<uint64_t>>(), nb::arg("registered"), nb::arg("chunks"),
            nb::arg("spans"))
        .def("descs", &PullTables::descs, nb::arg("first"), nb::arg("addr"), nb::arg("len"), nb::arg("src_page"),
            nb::arg("regions"), nb::arg("merge"));
    nb::class_<MoverCore>(m, "MoverCore")
        .def(nb::init<std::map<int, std::pair<uint64_t, std::vector<std::tuple<uint64_t, int32_t, uint32_t>>>> const&,
                 uintptr_t, std::map<int, std::pair<int, std::vector<int>>> const&, uint32_t, uint64_t, int>(),
            nb::arg("groups"), nb::arg("xxh3_table"), nb::arg("threads"), nb::arg("pages_per_job"), nb::arg("chunk"),
            nb::arg("kinds"))
        .def("submit", &MoverCore::submit, nb::arg("key"), nb::arg("kind"), nb::arg("group"), nb::arg("first"),
            nb::arg("addr"), nb::arg("len"), nb::arg("page_numa"), nb::arg("want").none(), nb::arg("ranges"))
        .def("wait", &MoverCore::wait, nb::arg("timeout_s"), nb::arg("max_n") = 1024)
        .def("stats", &MoverCore::stats)
        .def("close", &MoverCore::close);
}
