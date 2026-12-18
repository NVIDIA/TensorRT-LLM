// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// A pull's NIXL descriptors by arrays: see pull_descs in mover_core.h.
#include <algorithm>

#include "mover_core.h"

namespace kvp
{

// the interval holding `a` (disjoint, sorted by base), or nullptr
static Ivl const* holding(std::vector<Ivl> const& v, uint64_t a)
{
    auto it = std::upper_bound(v.begin(), v.end(), a, [](uint64_t x, Ivl const& i) { return x < i.base; });
    if (it == v.begin())
        return nullptr;
    --it;
    return a < it->base + it->len ? &*it : nullptr;
}

size_t pull_descs(uint32_t pages, uint64_t const* first, uint64_t const* addr, uint64_t const* len,
    int64_t const* src_page, uint64_t const* regions, size_t n_regions, std::vector<Ivl> const& registered,
    std::vector<Ivl> const& chunks, std::vector<Ivl> const& spans, bool merge, std::vector<uint64_t>& local,
    std::vector<uint64_t>& remote, bool& missing, uint64_t& missing_at)
{
    missing = false;
    local.clear();
    remote.clear();
    auto emit = [&](uint64_t la, uint64_t ra, uint64_t n)
    {
        const Ivl* s = holding(spans, ra);
        if (!s)
        {
            if (!missing)
                missing_at = ra;
            missing = true;
            return;
        }
        local.insert(local.end(), {la, n, 0});
        remote.insert(remote.end(), {ra, n, s->aux});
    };
    for (uint32_t p = 0; p < pages; ++p)
    {
        // _pair: the page's destination runs against its source pieces, cut wherever one of either side ends
        uint64_t i = first[p], j = 0;
        const uint64_t i_end = first[p + 1];
        if (i >= i_end || !n_regions)
            continue;
        uint64_t da = addr[i], dn = len[i];
        uint64_t sa = regions[0] + regions[1] * (uint64_t) src_page[p], sn = regions[2];
        while (i < i_end && j < n_regions)
        {
            const uint64_t n = std::min(dn, sn);
            // _local_cuts: [da, da + n) cut where the registration holding each address ends
            uint64_t address = da, left = n;
            while (left > 0)
            {
                uint64_t end = address + left;
                if (Ivl const* r = holding(registered, address))
                    end = std::min(end, r->base + r->len);
                const uint64_t lm = end - address;
                // _chunks: the source bytes cut at the VMM chunks of the registration holding their first address
                uint64_t ra = sa + (address - da), rl = lm;
                Ivl const* c = holding(chunks, ra);
                if (c && c->aux > 0 && c->aux < c->len)
                {
                    const uint64_t base = c->base, chunk = c->aux;
                    while (rl > 0)
                    {
                        const uint64_t e = std::min(ra + rl, base + ((ra - base) / chunk + 1) * chunk);
                        emit(address + (ra - (sa + (address - da))), ra, e - ra);
                        rl -= e - ra;
                        ra = e;
                    }
                }
                else
                {
                    emit(address, ra, rl);
                }
                left -= lm;
                address = end;
            }
            da += n;
            dn -= n;
            sa += n;
            sn -= n;
            if (dn == 0 && ++i < i_end)
            {
                da = addr[i];
                dn = len[i];
            }
            if (sn == 0 && ++j < n_regions)
            {
                sa = regions[3 * j] + regions[3 * j + 1] * (uint64_t) src_page[p];
                sn = regions[3 * j + 2];
            }
        }
    }
    const size_t cut = local.size() / 3;
    if (!merge || missing || cut < 2)
        return cut;
    // _merged: where = (the source registration holding the remote address, its chunk), (the registration of this
    // agent's holding the local bytes whole); a descriptor joins the one before when both continue it on its device
    // and its where is the run's
    std::vector<uint64_t> ml, mr;
    bool have_last = false, last_known = false;
    uint64_t last_c = 0, last_x = 0, last_l = 0;
    for (size_t k = 0; k < cut; ++k)
    {
        const uint64_t la = local[3 * k], ln = local[3 * k + 1], ld = local[3 * k + 2];
        const uint64_t ra = remote[3 * k], rn = remote[3 * k + 1], rd = remote[3 * k + 2];
        Ivl const* c = holding(chunks, ra);
        Ivl const* l = holding(registered, la);
        bool const l_whole = l && la + ln <= l->base + l->len;
        bool const known = c && l_whole;
        uint64_t cx = 0;
        if (c && c->aux > 0 && c->aux < c->len)
            cx = (ra - c->base) / c->aux;
        if (have_last && known && last_known && c->base == last_c && cx == last_x && l->base == last_l)
        {
            const size_t q = ml.size() - 3;
            if (ml[q] + ml[q + 1] == la && mr[q] + mr[q + 1] == ra && ml[q + 2] == ld && mr[q + 2] == rd)
            {
                ml[q + 1] += ln;
                mr[q + 1] += rn;
                continue;
            }
        }
        ml.insert(ml.end(), {la, ln, ld});
        mr.insert(mr.end(), {ra, rn, rd});
        have_last = true;
        last_known = known;
        if (known)
        {
            last_c = c->base;
            last_x = cx;
            last_l = l->base;
        }
    }
    local.swap(ml);
    remote.swap(mr);
    return cut;
}

} // namespace kvp
