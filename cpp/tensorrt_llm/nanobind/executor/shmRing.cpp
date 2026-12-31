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
#include <new>
#include <optional>
#include <stdexcept>
#include <string>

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
constexpr size_t kAlignMask = size_t{7U}, kMinNameLen = size_t{2U};
constexpr auto kAcq = std::memory_order_acquire, kRel = std::memory_order_release, kSeq = std::memory_order_seq_cst;
constexpr int kWaitSpinLimit = 200;
constexpr int kMaxWaitSliceMs = 50;
constexpr int kMsPerSec = 1000;
constexpr long kNsPerMs = 1'000'000L;
constexpr int64_t kUsPerMs = 1000;
constexpr int64_t kUsRoundUp = 999;
constexpr int kDefaultPushTimeoutMs = 5000;
constexpr int kDefaultPopMaxItems = 64;
constexpr int kDefaultPopTimeoutMs = 5;
constexpr size_t kDefaultPopMaxBytes = size_t{2U} * 1024U * 1024U;
#if defined(__linux__)
constexpr mode_t kShmOpenMode = 0600;
#endif

struct alignas(64) ShmHeader
{
    std::atomic<uint32_t> magic{0U};
    uint32_t version{0U};
    uint64_t dataCap{0U};
    alignas(64) std::atomic<uint64_t> writePos{0U};
    alignas(64) std::atomic<uint64_t> readPos{0U};
    alignas(64) std::atomic<uint32_t> notifySeq{0U}, readerWaiting{0U}, closed{0U};
    alignas(64) std::atomic<uint32_t> spaceSeq{0U}, writerWaiting{0U}, readerClosed{0U};
    alignas(64) std::atomic<uint64_t> faultedMask{0U};
    alignas(64) std::atomic<uint64_t> laneAckSeq[kMaxLanes]{};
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

inline void futexOp(std::atomic<uint32_t>& seq, int op, uint32_t val, int ms = 0) noexcept
{
    if (op == FUTEX_WAKE)
    {
        seq.fetch_add(1U, kRel);
    }

    struct timespec ts
    {
        ms / kMsPerSec, static_cast<long>(ms % kMsPerSec) * kNsPerMs
    };

    syscall(SYS_futex, reinterpret_cast<uint32_t*>(&seq), op, val, op == FUTEX_WAIT ? &ts : nullptr, nullptr, 0);
}

inline void cpuRelax() noexcept
{
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    asm volatile("pause" ::: "memory");
#endif
}

//! Lock-free POSIX /dev/shm SPSC ring buffer with futex wakeups and per-lane fault/ack atomics.
class ShmRing
{
public:
    //! Open or create a POSIX SHM ring. `capacityBytes > 0` creates the writer; `0` attaches the reader.
    ShmRing(std::string const& name, size_t capacityBytes)
        : mName(name)
        , mIsWriter(capacityBytes > 0U)
        , mOwnerPid(::getpid())
    {
        if (name.size() < kMinNameLen || name[0] != '/' || name.find('/', 1U) != std::string::npos
            || (mIsWriter && (capacityBytes < kMinCap || capacityBytes > kMaxCap)))
        {
            throw std::invalid_argument("Invalid ShmRing name or capacity");
        }
        mFd = shm_open(mName.c_str(), mIsWriter ? (O_CREAT | O_EXCL | O_RDWR) : O_RDWR, kShmOpenMode);
        if (mFd < 0)
        {
            throw std::runtime_error("ShmRing: shm_open(" + mName + ") failed: " + std::string(std::strerror(errno)));
        }
        mCreated = mIsWriter;
        auto fail = [this](std::string const& msg)
        {
            closeRingImpl(mCreated, false);
            throw std::runtime_error(msg);
        };
        struct stat st;
        if (mIsWriter)
        {
            mTotalSize = kHeaderBytes + ((capacityBytes + kAlignMask) & ~kAlignMask);
            int rc = ftruncate(mFd, static_cast<off_t>(mTotalSize));
            while (rc != 0 && errno == EINTR)
            {
                rc = ftruncate(mFd, static_cast<off_t>(mTotalSize));
            }
            if (rc != 0)
            {
                fail("ShmRing: ftruncate(" + std::to_string(mTotalSize)
                    + " bytes) failed: " + std::string(std::strerror(errno)));
            }
            int alloc = posix_fallocate(mFd, 0, static_cast<off_t>(mTotalSize));
            while (alloc == EINTR)
            {
                alloc = posix_fallocate(mFd, 0, static_cast<off_t>(mTotalSize));
            }
            if (alloc != 0)
            {
                fail("ShmRing: posix_fallocate(" + std::to_string(mTotalSize)
                    + " bytes) failed: " + std::string(std::strerror(alloc)));
            }
        }
        else if (fstat(mFd, &st) != 0 || st.st_size < static_cast<off_t>(kHeaderBytes + kMinCap))
        {
            fail("ShmRing: invalid SHM segment");
        }
        else
        {
            mTotalSize = static_cast<size_t>(st.st_size);
        }
        void* const mapped = mmap(nullptr, mTotalSize, PROT_READ | PROT_WRITE, MAP_SHARED, mFd, 0);
        if (mapped == MAP_FAILED)
        {
            fail(
                "ShmRing: mmap(" + std::to_string(mTotalSize) + " bytes) failed: " + std::string(std::strerror(errno)));
        }
        mBase = static_cast<uint8_t*>(mapped);
        mData = mBase + kHeaderBytes;
        if (mIsWriter)
        {
            mHdr = new (mBase) ShmHeader{};
            mCap = mTotalSize - kHeaderBytes;
            mHdr->version = kShmVersion;
            mHdr->dataCap = mCap;
            mHdr->magic.store(kShmMagic, kRel);
        }
        else
        {
            mHdr = reinterpret_cast<ShmHeader*>(mBase);
            if (mHdr->magic.load(kAcq) != kShmMagic)
            {
                fail("ShmRing: invalid ring header");
            }
            uint32_t const hdrVersion = mHdr->version;
            mCap = static_cast<size_t>(mHdr->dataCap);
            if (hdrVersion != kShmVersion || mCap < kMinCap || mCap > mTotalSize - kHeaderBytes
                || (mCap & kAlignMask) != 0U)
            {
                fail("ShmRing: invalid ring header");
            }
        }
    }

    ~ShmRing()
    {
        closeRing(mCreated);
    }

    ShmRing(ShmRing const&) = delete;
    ShmRing& operator=(ShmRing const&) = delete;

    //! Unlink the named /dev/shm entry once from the owning process.
    void unlinkShm() noexcept
    {
        if (!mUnlinked && !mName.empty() && ::getpid() == mOwnerPid)
        {
            shm_unlink(mName.c_str());
            mUnlinked = true;
        }
    }

    //! Close the ring mapping and fd. In a forked child (`!isOwner`), detaches local resources
    //! immediately without waiting for inherited parent operations or modifying shared atomics.
    void closeRing(bool unlinkFlag) noexcept
    {
        closeRingImpl(unlinkFlag, true);
    }

    //! Push one framed payload into the ring, waiting up to `timeoutMs` for space with the GIL released.
    bool pushFrame(uint32_t wid, uint32_t kind, nb::handle dataObj, uint64_t seq, int timeoutMs)
    {
        Py_buffer view{};
        if (PyObject_GetBuffer(dataObj.ptr(), &view, PyBUF_SIMPLE) != 0)
        {
            throw nb::python_error();
        }
        std::unique_ptr<Py_buffer, decltype(&PyBuffer_Release)> guard(&view, &PyBuffer_Release);
        size_t const len = static_cast<size_t>(view.len);
        size_t const recBytes = (sizeof(RecordHdr) + len + kAlignMask) & ~kAlignMask;
        if (len > std::numeric_limits<uint32_t>::max() || recBytes + sizeof(RecordHdr) >= mCap)
        {
            throw std::invalid_argument("ShmRing frame (" + std::to_string(len) + " bytes) exceeds ring capacity ("
                + std::to_string(mCap) + " bytes)");
        }
        auto opGuard = enterOp();
        if (!mIsWriter || mClosing.load(kAcq) || mHdr == nullptr)
        {
            return false;
        }
        nb::gil_scoped_release nogil;
        auto closed = [this]() noexcept
        { return mClosing.load(kAcq) || mHdr->closed.load(kAcq) != 0U || mHdr->readerClosed.load(kAcq) != 0U; };
        uint64_t wp = mHdr->writePos.load(std::memory_order_relaxed);
        size_t off = static_cast<size_t>(wp % mCap), tailRem = mCap - off;
        auto const dl = timeoutMs >= 0 ? std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs)
                                       : std::chrono::steady_clock::time_point::max();
        auto waitSpace = [&](size_t need) noexcept
        {
            bool waiting = false, ok = false;
            for (int spins = 0; !closed(); ++spins)
            {
                ok = (mCap - (wp - mHdr->readPos.load(kAcq)) >= need);
                if (ok)
                {
                    break;
                }
                int waitMs = kMaxWaitSliceMs;
                if (timeoutMs >= 0)
                {
                    auto const remUs
                        = std::chrono::duration_cast<std::chrono::microseconds>(dl - std::chrono::steady_clock::now())
                              .count();
                    if (remUs <= 0)
                    {
                        break;
                    }
                    waitMs = static_cast<int>(std::min<int64_t>((remUs + kUsRoundUp) / kUsPerMs, kMaxWaitSliceMs));
                }
                if (spins <= kWaitSpinLimit)
                {
                    cpuRelax();
                    continue;
                }
                if (!waiting)
                {
                    mHdr->writerWaiting.store(1U, kSeq);
                    waiting = true;
                }
                uint32_t const s = mHdr->spaceSeq.load(kAcq);
                if (closed())
                {
                    break;
                }
                ok = (mCap - (wp - mHdr->readPos.load(kSeq)) >= need);
                if (ok)
                {
                    break;
                }
                futexOp(mHdr->spaceSeq, FUTEX_WAIT, s, waitMs);
            }
            if (waiting)
            {
                mHdr->writerWaiting.store(0U, kRel);
            }
            return ok;
        };
        auto publish = [this](uint64_t nextWp) noexcept
        {
            mHdr->writePos.store(nextWp, kSeq);
            if (mHdr->readerWaiting.load(kSeq) != 0U)
            {
                futexOp(mHdr->notifySeq, FUTEX_WAKE, 1U);
            }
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

    //! Pop up to `maxItems` frames (capped by `maxBytes`), waiting up to `timeoutMs` when empty.
    nb::list popBatch(int maxItems, int timeoutMs, size_t maxBytes)
    {
        nb::list res;
        auto opGuard = enterOp();
        if (mIsWriter || mClosing.load(kAcq) || mHdr == nullptr || maxItems <= 0)
        {
            return res;
        }
        uint64_t rp = mHdr->readPos.load(std::memory_order_relaxed), wp = mHdr->writePos.load(kAcq);
        if (rp == wp && !mClosing.load(kAcq) && mHdr->closed.load(kAcq) == 0U && timeoutMs > 0)
        {
            nb::gil_scoped_release nogil;
            mHdr->readerWaiting.store(1U, kSeq);
            uint32_t const seq = mHdr->notifySeq.load(kAcq);
            wp = mHdr->writePos.load(kSeq);
            if (rp == wp && !mClosing.load(kAcq) && mHdr->closed.load(kAcq) == 0U)
            {
                futexOp(mHdr->notifySeq, FUTEX_WAIT, seq, timeoutMs);
            }
            mHdr->readerWaiting.store(0U, kRel);
            wp = mHdr->writePos.load(kAcq);
        }
        uint64_t const startRp = rp;
        size_t poppedBytes = 0U;
        int popped = 0;
        bool corrupt = false;
        while (rp < wp && popped < maxItems && (popped == 0 || maxBytes == 0U || poppedBytes < maxBytes))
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
                : ((sizeof(RecordHdr) + size_t{rh.len} + kAlignMask) & ~kAlignMask);
            if (step == 0U || step > maxAvail)
            {
                corrupt = true;
                break;
            }
            if (rh.kind != kRecPadKind)
            {
                res.append(nb::make_tuple(rh.wid, rh.kind, rh.seq,
                    nb::bytes(reinterpret_cast<char const*>(mData + off + sizeof(RecordHdr)), rh.len)));
                poppedBytes += rh.len;
                ++popped;
            }
            rp += step;
        }
        if (rp != startRp)
        {
            mHdr->readPos.store(rp, kSeq);
            if (mHdr->writerWaiting.load(kSeq) != 0U)
            {
                futexOp(mHdr->spaceSeq, FUTEX_WAKE, 1U);
            }
        }
        if (corrupt)
        {
            throw std::runtime_error("ShmRing: corrupt record header");
        }
        return res;
    }

    //! Return the mapped shared-memory header pointer, or nullptr when closed.
    ShmHeader* hdr() const noexcept
    {
        return mHdr;
    }

private:
    using OpGuard = std::unique_ptr<std::atomic<int>, void (*)(std::atomic<int>*)>;

    void closeRingImpl(bool unlinkFlag, bool publishClose) noexcept
    {
        mClosing.store(true, kRel);
        bool const isOwner = (::getpid() == mOwnerPid);
        if (publishClose && mHdr != nullptr && isOwner)
        {
            futexOp(mHdr->notifySeq, FUTEX_WAKE, 1U);
            futexOp(mHdr->spaceSeq, FUTEX_WAKE, 1U);
        }
        if (isOwner && mActiveOps.load(kAcq) > 0)
        {
            std::optional<nb::gil_scoped_release> nogil;
            if (PyGILState_Check() != 0)
            {
                nogil.emplace();
            }
            while (mActiveOps.load(kAcq) > 0)
            {
                cpuRelax();
            }
        }
        if (publishClose && mHdr != nullptr && isOwner)
        {
            (mIsWriter ? mHdr->closed : mHdr->readerClosed).store(1U, kSeq);
            futexOp(mHdr->notifySeq, FUTEX_WAKE, 1U);
            futexOp(mHdr->spaceSeq, FUTEX_WAKE, 1U);
        }
        if (mBase != nullptr)
        {
            munmap(mBase, mTotalSize);
            mBase = nullptr;
            mData = nullptr;
            mHdr = nullptr;
        }
        if (mFd >= 0)
        {
            ::close(mFd);
            mFd = -1;
        }
        if (unlinkFlag && isOwner)
        {
            unlinkShm();
        }
    }

    OpGuard enterOp() noexcept
    {
        mActiveOps.fetch_add(1, kSeq);
        return OpGuard(&mActiveOps, [](std::atomic<int>* c) { c->fetch_sub(1, kRel); });
    }

    std::string mName;
    bool mIsWriter{false}, mCreated{false}, mUnlinked{false};
    pid_t mOwnerPid{0};
    size_t mTotalSize{0U}, mCap{0U};
    int mFd{-1};
    uint8_t* mBase{nullptr};
    uint8_t* mData{nullptr};
    ShmHeader* mHdr{nullptr};
    std::atomic<bool> mClosing{false};
    std::atomic<int> mActiveOps{0};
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
            nb::arg("seq") = uint64_t{0U}, nb::arg("timeout_ms") = kDefaultPushTimeoutMs)
        .def("pop_batch", &ShmRing::popBatch, nb::arg("max_items") = kDefaultPopMaxItems,
            nb::arg("timeout_ms") = kDefaultPopTimeoutMs, nb::arg("max_bytes") = kDefaultPopMaxBytes)
        .def("unlink_shm", &ShmRing::unlinkShm)
        .def("close", &ShmRing::closeRing, nb::arg("unlink_shm") = false)
        .def("is_writer_waiting",
            [](ShmRing const& s) { return s.hdr() != nullptr && s.hdr()->writerWaiting.load(kAcq) != 0U; })
        .def("is_reader_waiting",
            [](ShmRing const& s) { return s.hdr() != nullptr && s.hdr()->readerWaiting.load(kAcq) != 0U; })
        .def("is_writer_closed", [](ShmRing const& s) { return !s.hdr() || s.hdr()->closed.load(kAcq) != 0U; })
        .def("is_reader_closed", [](ShmRing const& s) { return !s.hdr() || s.hdr()->readerClosed.load(kAcq) != 0U; })
        .def("is_closed_and_empty",
            [](ShmRing const& s)
            {
                return !s.hdr()
                    || (s.hdr()->closed.load(kAcq) != 0U
                        && s.hdr()->readPos.load(kAcq) == s.hdr()->writePos.load(kAcq));
            })
        .def("faulted_mask", [](ShmRing const& s) { return s.hdr() ? s.hdr()->faultedMask.load(kAcq) : 0ULL; })
        .def("mark_lane_faulted",
            [](ShmRing& s, uint32_t w)
            {
                if (s.hdr() && w < kMaxLanes)
                {
                    s.hdr()->faultedMask.fetch_or(1ULL << w, kRel);
                }
            })
        .def("ack_lane",
            [](ShmRing& s, uint32_t w, uint64_t q)
            {
                if (s.hdr() && w < kMaxLanes)
                {
                    s.hdr()->laneAckSeq[w].store(q, kRel);
                }
            })
        .def("lane_ack_seq",
            [](ShmRing const& s, uint32_t w)
            { return (s.hdr() && w < kMaxLanes) ? s.hdr()->laneAckSeq[w].load(kAcq) : 0ULL; });
#else
    m.def(
        "ShmRing", [](std::string const&, size_t) { throw std::runtime_error("ShmRing is only supported on Linux"); });
#endif
}

} // namespace tensorrt_llm::nanobind::shm_ring
