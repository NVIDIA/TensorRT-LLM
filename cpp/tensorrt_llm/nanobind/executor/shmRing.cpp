/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Lock-free POSIX /dev/shm SPSC ring buffer (ShmRing) with Linux futex
// wakeups, nb::gil_scoped_release, and per-lane fault/ack atomics.

#include "tensorrt_llm/nanobind/executor/shmRing.h"

#include <Python.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <linux/futex.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace nb = nanobind;

namespace tensorrt_llm::nanobind::shm_ring
{
namespace
{

constexpr uint32_t kShmMagic = 0x54525348U, kShmVersion = 1U, kRecPadKind = 0xFFFFFFFFU, kMaxLanes = 64U;
constexpr size_t kHeaderBytes = 4096U, kMinCap = 1024U * 1024U, kMaxCap = 2ULL * 1024U * 1024U * 1024U;
constexpr auto kAcq = std::memory_order_acquire, kRel = std::memory_order_release, kSeq = std::memory_order_seq_cst;

struct alignas(64) ShmHeader
{
    uint32_t magic, version;
    uint64_t dataCap;
    alignas(64) std::atomic<uint64_t> writePos, readPos;
    alignas(64) std::atomic<uint32_t> notifySeq, spaceSeq, writerWaiting, closed, readerClosed;
    alignas(64) std::atomic<uint64_t> faultedMask;
    alignas(64) std::atomic<uint64_t> laneAckSeq[kMaxLanes];
};

static_assert(sizeof(ShmHeader) <= kHeaderBytes, "ShmHeader must fit in kHeaderBytes");
static_assert(std::atomic<uint64_t>::is_always_lock_free && std::atomic<uint32_t>::is_always_lock_free,
    "SHM ring requires lock-free 32-bit and 64-bit atomics");

struct RecordHdr
{
    uint32_t wid, kind, len, reserved;
    uint64_t seq;
};

static_assert(sizeof(RecordHdr) == 24U, "RecordHdr must remain 24 bytes");

#if defined(__linux__)

inline void futexOp(std::atomic<uint32_t>* addr, int op, uint32_t val, int ms = 0) noexcept
{
    struct timespec ts
    {
        ms / 1000, static_cast<long>(ms % 1000) * 1'000'000L
    };

    syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), op, val, op == FUTEX_WAIT ? &ts : nullptr, nullptr, 0);
}

class ShmRing
{
public:
    ShmRing(std::string const& name, size_t capacityBytes)
        : mName(name)
        , mIsWriter(capacityBytes > 0U)
    {
        if (name.size() < 2U || name[0] != '/' || name.find('/', 1U) != std::string::npos)
        {
            throw std::invalid_argument("ShmRing name must start with '/' and contain no extra '/'");
        }
        if (mIsWriter && (capacityBytes < kMinCap || capacityBytes > kMaxCap))
        {
            throw std::invalid_argument("ShmRing capacity must be between 1 MiB and 2 GiB");
        }
        auto fail = [this](std::string const& msg)
        {
            closeRing(mIsWriter);
            throw std::runtime_error(msg);
        };
        mFd = shm_open(mName.c_str(), mIsWriter ? (O_CREAT | O_EXCL | O_RDWR) : O_RDWR, 0600);
        if (mFd < 0)
        {
            fail("shm_open failed: " + std::string(std::strerror(errno)));
        }
        if (mIsWriter)
        {
            mTotalSize = kHeaderBytes + ((capacityBytes + 7U) & ~size_t{7U});
            if (ftruncate(mFd, static_cast<off_t>(mTotalSize)) != 0)
            {
                fail("ftruncate failed: " + std::string(std::strerror(errno)));
            }
        }
        else
        {
            struct stat st;
            if (fstat(mFd, &st) != 0 || st.st_size < static_cast<off_t>(kHeaderBytes + kMinCap))
            {
                fail("ShmRing: invalid or undersized SHM segment");
            }
            mTotalSize = static_cast<size_t>(st.st_size);
        }
        void* const mapped = mmap(nullptr, mTotalSize, PROT_READ | PROT_WRITE, MAP_SHARED, mFd, 0);
        if (mapped == MAP_FAILED)
        {
            fail("mmap failed: " + std::string(std::strerror(errno)));
        }
        mBase = static_cast<uint8_t*>(mapped);
        mHdr = reinterpret_cast<ShmHeader*>(mBase);
        mData = mBase + kHeaderBytes;
        mCap = mIsWriter ? (mTotalSize - kHeaderBytes) : static_cast<size_t>(mHdr->dataCap);
        if (mIsWriter)
        {
            mHdr->magic = kShmMagic;
            mHdr->version = kShmVersion;
            mHdr->dataCap = mCap;
            mHdr->closed.store(0U, kRel);
        }
        else if (mHdr->magic != kShmMagic || mHdr->version != kShmVersion || mCap < kMinCap
            || mCap > mTotalSize - kHeaderBytes || (mCap & 7U) != 0U)
        {
            fail("ShmRing: invalid ring header");
        }
    }

    ~ShmRing()
    {
        closeRing(mIsWriter);
    }

    ShmRing(ShmRing const&) = delete;
    ShmRing& operator=(ShmRing const&) = delete;

    void unlinkShm() noexcept
    {
        if (!mUnlinked && !mName.empty())
        {
            shm_unlink(mName.c_str());
            mUnlinked = true;
        }
    }

    void closeRing(bool unlinkFlag) noexcept
    {
        if (mHdr != nullptr)
        {
            auto& flag = mIsWriter ? mHdr->closed : mHdr->readerClosed;
            auto& seq = mIsWriter ? mHdr->notifySeq : mHdr->spaceSeq;
            flag.store(1U, kRel);
            seq.fetch_add(1U, kRel);
            futexOp(&seq, FUTEX_WAKE, 1U);
            munmap(mBase, mTotalSize);
            mBase = mData = nullptr;
            mHdr = nullptr;
        }
        if (mFd >= 0)
        {
            ::close(mFd);
            mFd = -1;
        }
        if (unlinkFlag)
        {
            unlinkShm();
        }
    }

    bool pushFrame(uint32_t wid, uint32_t kind, nb::handle dataObj, uint64_t seq, int timeoutMs)
    {
        Py_buffer view{};
        if (PyObject_GetBuffer(dataObj.ptr(), &view, PyBUF_SIMPLE) != 0)
        {
            throw nb::python_error();
        }
        std::unique_ptr<Py_buffer, decltype(&PyBuffer_Release)> guard(&view, &PyBuffer_Release);
        size_t const len = static_cast<size_t>(view.len);
        size_t const recBytes = (sizeof(RecordHdr) + len + 7U) & ~size_t{7U};
        if (!mIsWriter || !mHdr || len > std::numeric_limits<uint32_t>::max() || recBytes + sizeof(RecordHdr) >= mCap)
        {
            return false;
        }
        nb::gil_scoped_release nogil;
        auto closed
            = [this]() noexcept { return mHdr->closed.load(kAcq) != 0U || mHdr->readerClosed.load(kAcq) != 0U; };
        uint64_t wp = mHdr->writePos.load(std::memory_order_relaxed);
        size_t off = static_cast<size_t>(wp % mCap), tailRem = mCap - off;
        bool const hasDeadline = timeoutMs >= 0;
        auto const deadline = hasDeadline ? std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs)
                                          : std::chrono::steady_clock::time_point::max();
        auto waitSpace = [&](size_t need) noexcept
        {
            for (int spins = 0; !closed(); ++spins)
            {
                if (mCap - (wp - mHdr->readPos.load(kSeq)) >= need)
                {
                    mHdr->writerWaiting.store(0U, kRel);
                    return true;
                }
                int waitMs = 50;
                if (hasDeadline)
                {
                    auto const rem = std::chrono::duration_cast<std::chrono::milliseconds>(
                        deadline - std::chrono::steady_clock::now())
                                         .count();
                    if (rem <= 0)
                    {
                        break;
                    }
                    waitMs = static_cast<int>(std::min<int64_t>(rem, 50));
                }
                if (spins <= 200)
                {
#if defined(__aarch64__)
                    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
                    asm volatile("pause" ::: "memory");
#endif
                    continue;
                }
                if (spins == 201)
                {
                    mHdr->writerWaiting.store(1U, kSeq);
                }
                uint32_t const s = mHdr->spaceSeq.load(kAcq);
                if (mCap - (wp - mHdr->readPos.load(kSeq)) >= need)
                {
                    mHdr->writerWaiting.store(0U, kRel);
                    return true;
                }
                futexOp(&mHdr->spaceSeq, FUTEX_WAIT, s, waitMs);
            }
            mHdr->writerWaiting.store(0U, kRel);
            return false;
        };
        auto publish = [this](uint64_t nextWp) noexcept
        {
            mHdr->writePos.store(nextWp, kRel);
            mHdr->notifySeq.fetch_add(1U, kRel);
            futexOp(&mHdr->notifySeq, FUTEX_WAKE, 1U);
        };
        if (tailRem < recBytes + sizeof(RecordHdr))
        {
            if (!waitSpace(tailRem))
            {
                return false;
            }
            RecordHdr const pad{0U, kRecPadKind, static_cast<uint32_t>(tailRem), 0U, 0U};
            std::memcpy(mData + off, &pad, sizeof(RecordHdr));
            wp += tailRem;
            off = 0U;
            publish(wp);
        }
        if (!waitSpace(recBytes))
        {
            return false;
        }
        RecordHdr const rh{wid, kind, static_cast<uint32_t>(len), 0U, seq};
        std::memcpy(mData + off, &rh, sizeof(RecordHdr));
        if (len > 0U)
        {
            std::memcpy(mData + off + sizeof(RecordHdr), view.buf, len);
        }
        publish(wp + recBytes);
        return true;
    }

    nb::list popBatch(int maxItems, int timeoutMs)
    {
        if (mIsWriter || !mHdr || maxItems <= 0)
        {
            return nb::list();
        }

        struct Rec
        {
            uint32_t w, k;
            uint64_t s;
            std::string d;
        };

        std::vector<Rec> out;
        out.reserve(static_cast<size_t>(maxItems));
        bool corrupt = false;
        {
            nb::gil_scoped_release nogil;
            uint64_t rp = mHdr->readPos.load(std::memory_order_relaxed), wp = mHdr->writePos.load(kAcq);
            if (rp == wp && mHdr->closed.load(kAcq) == 0U && timeoutMs > 0)
            {
                uint32_t const seq = mHdr->notifySeq.load(kAcq);
                wp = mHdr->writePos.load(kAcq);
                if (rp == wp && mHdr->closed.load(kAcq) == 0U)
                {
                    futexOp(&mHdr->notifySeq, FUTEX_WAIT, seq, timeoutMs);
                }
                wp = mHdr->writePos.load(kAcq);
            }
            uint64_t const startRp = rp;
            while (rp < wp && static_cast<int>(out.size()) < maxItems)
            {
                size_t const off = static_cast<size_t>(rp % mCap);
                uint64_t const maxAvail = std::min<uint64_t>(mCap - off, wp - rp);
                RecordHdr rh{};
                if (maxAvail < sizeof(RecordHdr))
                {
                    corrupt = true;
                    break;
                }
                std::memcpy(&rh, mData + off, sizeof(RecordHdr));
                size_t const step = (rh.kind == kRecPadKind)
                    ? size_t{rh.len}
                    : ((sizeof(RecordHdr) + size_t{rh.len} + 7U) & ~size_t{7U});
                if (step == 0U || step > maxAvail)
                {
                    corrupt = true;
                    break;
                }
                if (rh.kind != kRecPadKind)
                {
                    out.push_back(Rec{rh.wid, rh.kind, rh.seq,
                        std::string(reinterpret_cast<char const*>(mData + off + sizeof(RecordHdr)), rh.len)});
                }
                rp += step;
            }
            if (rp != startRp)
            {
                mHdr->readPos.store(rp, kSeq);
                if (mHdr->writerWaiting.load(kSeq) != 0U)
                {
                    mHdr->spaceSeq.fetch_add(1U, kRel);
                    futexOp(&mHdr->spaceSeq, FUTEX_WAKE, 1U);
                }
            }
        }
        if (corrupt)
        {
            throw std::runtime_error("ShmRing: encountered corrupt record header");
        }
        nb::list res;
        for (auto const& r : out)
        {
            res.append(nb::make_tuple(r.w, r.k, r.s, nb::bytes(r.d.data(), r.d.size())));
        }
        return res;
    }

    ShmHeader* mHdr{nullptr};

private:
    std::string mName;
    bool mIsWriter{false}, mUnlinked{false};
    size_t mTotalSize{0U}, mCap{0U};
    int mFd{-1};
    uint8_t *mBase{nullptr}, *mData{nullptr};
};

#endif // defined(__linux__)

} // namespace

void initBindings(nb::module_& m)
{
    m.attr("MAX_TRACKED_LANES") = kMaxLanes;
#if defined(__linux__)
    nb::class_<ShmRing>(m, "ShmRing")
        .def(nb::init<std::string const&, size_t>(), nb::arg("name"), nb::arg("capacity_bytes") = size_t{0U})
        .def("push_frame", &ShmRing::pushFrame, nb::arg("wid"), nb::arg("kind"), nb::arg("data"),
            nb::arg("seq") = uint64_t{0U}, nb::arg("timeout_ms") = 5000)
        .def("pop_batch", &ShmRing::popBatch, nb::arg("max_items") = 64, nb::arg("timeout_ms") = 5)
        .def("unlink_shm", &ShmRing::unlinkShm)
        .def("close", &ShmRing::closeRing, nb::arg("unlink_shm") = false)
        .def("is_reader_closed", [](ShmRing const& s) { return !s.mHdr || s.mHdr->readerClosed.load(kAcq) != 0U; })
        .def("is_closed_and_empty",
            [](ShmRing const& s) {
                return !s.mHdr
                    || (s.mHdr->closed.load(kAcq) != 0U && s.mHdr->readPos.load(kAcq) == s.mHdr->writePos.load(kAcq));
            })
        .def("faulted_mask", [](ShmRing const& s) { return s.mHdr ? s.mHdr->faultedMask.load(kAcq) : 0ULL; })
        .def("mark_lane_faulted",
            [](ShmRing& s, uint32_t w)
            { (s.mHdr && w < kMaxLanes) ? s.mHdr->faultedMask.fetch_or(1ULL << w, kRel) : 0ULL; })
        .def("ack_lane",
            [](ShmRing& s, uint32_t w, uint64_t seq)
            { (s.mHdr && w < kMaxLanes) ? (s.mHdr->laneAckSeq[w].store(seq, kRel), 0) : 0; })
        .def("lane_ack_seq",
            [](ShmRing const& s, uint32_t w)
            { return (s.mHdr && w < kMaxLanes) ? s.mHdr->laneAckSeq[w].load(kAcq) : 0ULL; });
#else
    m.def(
        "ShmRing", [](std::string const&, size_t) { throw std::runtime_error("ShmRing is only supported on Linux"); });
#endif
}

} // namespace tensorrt_llm::nanobind::shm_ring
