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

// Pure-host C++17 nanobind bindings for Rank-0 executor offload and response-path acceleration:
//   1. Lock-free POSIX /dev/shm SPSC ring buffer (ShmRingWriter / ShmRingReader) using Linux
//      futexes and nb::gil_scoped_release for GIL-free handoff to an isolated ZMQ relay child.
//   2. RequestMetaTable: O(1) flat lookup table and fast CPython scanner (scan_packed_meta)
//      for PackedPostprocBucket passthrough in AwaitResponseHelper.
//   3. fast_accumulate_spec_stats: C++ CPython-API loop for PyExecutor._accumulate_spec_dec_stats.
//   4. fast_filter_in_prog_responses: C++ CPython-API filter for steady non-emitting requests.

#include "tensorrt_llm/nanobind/executor/r0HostAccel.h"

#include <Python.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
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

namespace tensorrt_llm::nanobind::r0_nogil
{
namespace
{

//! Lightweight move-only RAII wrapper for an owned PyObject* reference.
class PyRef
{
public:
    PyRef() noexcept = default;

    explicit PyRef(PyObject* ptr) noexcept
        : mPtr(ptr)
    {
    }

    ~PyRef() noexcept
    {
        Py_XDECREF(mPtr);
    }

    PyRef(PyRef const&) = delete;
    PyRef& operator=(PyRef const&) = delete;

    PyRef(PyRef&& other) noexcept
        : mPtr(std::exchange(other.mPtr, nullptr))
    {
    }

    PyRef& operator=(PyRef&& other) noexcept
    {
        if (this != &other)
        {
            Py_XDECREF(mPtr);
            mPtr = std::exchange(other.mPtr, nullptr);
        }
        return *this;
    }

    static PyRef newRef(PyObject* ptr) noexcept
    {
        Py_XINCREF(ptr);
        return PyRef(ptr);
    }

    [[nodiscard]] PyObject* get() const noexcept
    {
        return mPtr;
    }

    [[nodiscard]] PyObject* release() noexcept
    {
        return std::exchange(mPtr, nullptr);
    }

    explicit operator bool() const noexcept
    {
        return mPtr != nullptr;
    }

private:
    PyObject* mPtr{nullptr};
};

//! RAII guard for a CPython Py_buffer view.
class PyBufferGuard
{
public:
    PyBufferGuard() noexcept = default;

    ~PyBufferGuard() noexcept
    {
        if (mValid)
        {
            PyBuffer_Release(&mView);
        }
    }

    PyBufferGuard(PyBufferGuard const&) = delete;
    PyBufferGuard& operator=(PyBufferGuard const&) = delete;

    void acquire(PyObject* obj)
    {
        if (PyObject_GetBuffer(obj, &mView, PyBUF_SIMPLE) != 0)
        {
            throw nb::python_error();
        }
        mValid = true;
    }

    [[nodiscard]] char const* data() const noexcept
    {
        return static_cast<char const*>(mView.buf);
    }

    [[nodiscard]] size_t size() const noexcept
    {
        return mValid ? static_cast<size_t>(mView.len) : 0U;
    }

private:
    Py_buffer mView{};
    bool mValid{false};
};

[[noreturn]] void throwPythonError()
{
    if (!PyErr_Occurred())
    {
        PyErr_SetString(PyExc_RuntimeError, "r0_nogil: unexpected CPython API failure");
    }
    throw nb::python_error();
}

inline size_t align8(size_t n) noexcept
{
    return (n + 7U) & ~size_t{7U};
}

inline bool checkedAddSize(size_t a, size_t b, size_t& out) noexcept
{
    if (a > std::numeric_limits<size_t>::max() - b)
    {
        return false;
    }
    out = a + b;
    return true;
}

inline void cpuRelax() noexcept
{
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    asm volatile("pause" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

// ---------------------------------------------------------------------------
// 1. Lock-Free POSIX SHM SPSC Ring Buffer (GIL-free memcpy + Linux futex)
// ---------------------------------------------------------------------------

constexpr uint32_t kShmMagic = 0x54525348U; // "TRSH"
constexpr uint32_t kShmVersion = 2U;
constexpr uint32_t kRecPadKind = 0xFFFFFFFFU;
constexpr size_t kHeaderBytes = 4096U;
constexpr size_t kMinCapacityBytes = 1024U * 1024U;
constexpr int kSpinIterations = 200;
constexpr int kDefaultPushTimeoutMs = 5000;
constexpr int kFutexWaitSliceMs = 50;

struct alignas(64) ShmHeader
{
    uint32_t magic;
    uint32_t version;
    uint64_t dataCap;
    alignas(64) std::atomic<uint64_t> writePos;
    alignas(64) std::atomic<uint64_t> readPos;
    alignas(64) std::atomic<uint32_t> notifySeq;
    alignas(64) std::atomic<uint32_t> spaceSeq;
    alignas(64) std::atomic<uint32_t> writerWaiting;
    alignas(64) std::atomic<uint32_t> closed;
    alignas(64) std::atomic<uint32_t> readerClosed;
};

static_assert(sizeof(ShmHeader) <= kHeaderBytes, "ShmHeader must fit in kHeaderBytes");
static_assert(std::atomic<uint64_t>::is_always_lock_free, "uint64_t atomic must be lock-free for SHM");
static_assert(std::atomic<uint32_t>::is_always_lock_free, "uint32_t atomic must be lock-free for SHM");

struct RecordHdr
{
    uint32_t wid;
    uint32_t kind;
    uint32_t len1;
    uint32_t len2;
};

static_assert(sizeof(RecordHdr) == 16U, "RecordHdr must remain 16 bytes");

#if defined(__linux__)

inline void futexWakeOne(std::atomic<uint32_t>* addr) noexcept
{
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), FUTEX_WAKE, 1, nullptr, nullptr, 0);
}

inline void futexWaitTimeoutMs(std::atomic<uint32_t>* addr, uint32_t expected, int timeoutMs) noexcept
{
    struct timespec ts
    {
    };

    ts.tv_sec = timeoutMs / 1000;
    ts.tv_nsec = static_cast<long>(timeoutMs % 1000) * 1'000'000L;
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), FUTEX_WAIT, expected, &ts, nullptr, 0);
}

class ShmRingWriter
{
public:
    ShmRingWriter(std::string const& name, size_t capacityBytes)
        : mName(name)
    {
        if (name.empty() || name[0] != '/')
        {
            throw std::invalid_argument("ShmRingWriter name must start with '/'");
        }
        if (capacityBytes < kMinCapacityBytes)
        {
            throw std::invalid_argument("ShmRingWriter capacity must be >= 1 MiB");
        }
        size_t const alignedCap = align8(capacityBytes);
        if (!checkedAddSize(kHeaderBytes, alignedCap, mTotalSize))
        {
            throw std::invalid_argument("ShmRingWriter capacity overflow");
        }

        shm_unlink(mName.c_str());
        mFd = shm_open(mName.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
        if (mFd < 0)
        {
            throw std::runtime_error("shm_open(writer) failed: " + std::string(std::strerror(errno)));
        }
        if (ftruncate(mFd, static_cast<off_t>(mTotalSize)) != 0)
        {
            int const err = errno;
            ::close(mFd);
            mFd = -1;
            shm_unlink(mName.c_str());
            mUnlinked = true;
            throw std::runtime_error("ftruncate failed: " + std::string(std::strerror(err)));
        }
        void* const mapped = mmap(nullptr, mTotalSize, PROT_READ | PROT_WRITE, MAP_SHARED, mFd, 0);
        if (mapped == MAP_FAILED)
        {
            int const err = errno;
            ::close(mFd);
            mFd = -1;
            shm_unlink(mName.c_str());
            mUnlinked = true;
            throw std::runtime_error("mmap(writer) failed: " + std::string(std::strerror(err)));
        }

        mBase = static_cast<uint8_t*>(mapped);
        mHdr = reinterpret_cast<ShmHeader*>(mBase);
        mData = mBase + kHeaderBytes;
        mCap = mTotalSize - kHeaderBytes;

        mHdr->magic = kShmMagic;
        mHdr->version = kShmVersion;
        mHdr->dataCap = mCap;
        mHdr->writePos.store(0U, std::memory_order_relaxed);
        mHdr->readPos.store(0U, std::memory_order_relaxed);
        mHdr->notifySeq.store(0U, std::memory_order_relaxed);
        mHdr->spaceSeq.store(0U, std::memory_order_relaxed);
        mHdr->writerWaiting.store(0U, std::memory_order_relaxed);
        mHdr->readerClosed.store(0U, std::memory_order_relaxed);
        mHdr->closed.store(0U, std::memory_order_release);
    }

    ~ShmRingWriter()
    {
        closeRing(/*unlinkShm=*/true);
    }

    ShmRingWriter(ShmRingWriter const&) = delete;
    ShmRingWriter& operator=(ShmRingWriter const&) = delete;

    //! Remove the /dev/shm directory entry immediately while keeping active mappings valid.
    void unlinkShm() noexcept
    {
        if (!mUnlinked && !mName.empty())
        {
            shm_unlink(mName.c_str());
            mUnlinked = true;
        }
    }

    void closeRing(bool unlinkShmFlag) noexcept
    {
        if (mHdr != nullptr)
        {
            mHdr->closed.store(1U, std::memory_order_release);
            mHdr->notifySeq.fetch_add(1U, std::memory_order_release);
            futexWakeOne(&mHdr->notifySeq);
            munmap(mBase, mTotalSize);
            mBase = nullptr;
            mHdr = nullptr;
            mData = nullptr;
        }
        if (mFd >= 0)
        {
            ::close(mFd);
            mFd = -1;
        }
        if (unlinkShmFlag)
        {
            unlinkShm();
        }
    }

    bool pushFrame(uint32_t wid, uint32_t kind, nb::handle b1Obj, nb::handle b2Obj, int timeoutMs)
    {
        PyBufferGuard buf1;
        buf1.acquire(b1Obj.ptr());
        char const* const p1 = buf1.data();
        size_t const l1 = buf1.size();

        PyBufferGuard buf2;
        char const* p2 = nullptr;
        size_t l2 = 0U;
        if (b2Obj.ptr() != Py_None)
        {
            buf2.acquire(b2Obj.ptr());
            p2 = buf2.data();
            l2 = buf2.size();
        }

        if (l1 > std::numeric_limits<uint32_t>::max() || l2 > std::numeric_limits<uint32_t>::max())
        {
            return false;
        }
        size_t payloadBytes = 0U;
        size_t totalBytes = 0U;
        if (!checkedAddSize(l1, l2, payloadBytes) || !checkedAddSize(sizeof(RecordHdr), payloadBytes, totalBytes))
        {
            return false;
        }
        size_t const recBytes = align8(totalBytes);
        if (recBytes + sizeof(RecordHdr) >= mCap)
        {
            return false;
        }

        nb::gil_scoped_release nogil;
        return pushRawNoGil(wid, kind, p1, l1, p2, l2, recBytes, timeoutMs);
    }

    int pushPackedBatch(nb::handle itemsObj, int timeoutMs)
    {
        PyObject* const seq = itemsObj.ptr();
        Py_ssize_t n = 0;
        PyObject* const* elems = nullptr;
        if (PyList_CheckExact(seq))
        {
            n = PyList_GET_SIZE(seq);
            elems = reinterpret_cast<PyListObject*>(seq)->ob_item;
        }
        else if (PyTuple_CheckExact(seq))
        {
            n = PyTuple_GET_SIZE(seq);
            elems = reinterpret_cast<PyTupleObject*>(seq)->ob_item;
        }
        else
        {
            throw std::invalid_argument("push_packed_batch: items must be a list or tuple");
        }

        struct Slice
        {
            uint32_t wid;
            char const* ptr;
            size_t len;
        };

        std::vector<Slice> slices;
        slices.reserve(static_cast<size_t>(n));
        for (Py_ssize_t i = 0; i < n; ++i)
        {
            PyObject* const pair = elems[i];
            if (!PyTuple_CheckExact(pair) || PyTuple_GET_SIZE(pair) != 2)
            {
                throw std::invalid_argument("push_packed_batch: each item must be a (wid, bytes) 2-tuple");
            }
            unsigned long const widRaw = PyLong_AsUnsignedLong(PyTuple_GET_ITEM(pair, 0));
            if ((widRaw == static_cast<unsigned long>(-1) && PyErr_Occurred())
                || widRaw > std::numeric_limits<uint32_t>::max())
            {
                throwPythonError();
            }
            char* ptr = nullptr;
            Py_ssize_t len = 0;
            if (PyBytes_AsStringAndSize(PyTuple_GET_ITEM(pair, 1), &ptr, &len) != 0)
            {
                throwPythonError();
            }
            slices.push_back(Slice{static_cast<uint32_t>(widRaw), ptr, static_cast<size_t>(len)});
        }

        nb::gil_scoped_release nogil;
        int pushed = 0;
        for (auto const& s : slices)
        {
            if (s.len > std::numeric_limits<uint32_t>::max())
            {
                return pushed;
            }
            size_t const recBytes = align8(sizeof(RecordHdr) + s.len);
            if (recBytes + sizeof(RecordHdr) >= mCap)
            {
                return pushed;
            }
            if (!pushRawNoGil(s.wid, 0U, s.ptr, s.len, nullptr, 0U, recBytes, timeoutMs))
            {
                return pushed;
            }
            ++pushed;
        }
        return pushed;
    }

    [[nodiscard]] std::string name() const
    {
        return mName;
    }

    [[nodiscard]] uint64_t pendingBytes() const noexcept
    {
        if (mHdr == nullptr)
        {
            return 0U;
        }
        return mHdr->writePos.load(std::memory_order_acquire) - mHdr->readPos.load(std::memory_order_acquire);
    }

    [[nodiscard]] bool isReaderClosed() const noexcept
    {
        if (mHdr == nullptr)
        {
            return true;
        }
        return mHdr->readerClosed.load(std::memory_order_acquire) != 0U;
    }

private:
    bool waitForSpace(uint64_t wp, size_t need, int timeoutMs) noexcept
    {
        uint64_t rp = mHdr->readPos.load(std::memory_order_acquire);
        if (mCap - (wp - rp) >= need)
        {
            return true;
        }

        auto const deadline = timeoutMs > 0 ? std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs)
                                            : std::chrono::steady_clock::time_point::max();

        for (int spins = 0; spins < kSpinIterations; ++spins)
        {
            if (mHdr->closed.load(std::memory_order_acquire) != 0U
                || mHdr->readerClosed.load(std::memory_order_acquire) != 0U)
            {
                return false;
            }
            rp = mHdr->readPos.load(std::memory_order_acquire);
            if (mCap - (wp - rp) >= need)
            {
                return true;
            }
            cpuRelax();
        }

        mHdr->writerWaiting.store(1U, std::memory_order_seq_cst);
        while (true)
        {
            if (mHdr->closed.load(std::memory_order_acquire) != 0U
                || mHdr->readerClosed.load(std::memory_order_acquire) != 0U)
            {
                mHdr->writerWaiting.store(0U, std::memory_order_release);
                return false;
            }
            uint32_t const seq = mHdr->spaceSeq.load(std::memory_order_acquire);
            rp = mHdr->readPos.load(std::memory_order_seq_cst);
            if (mCap - (wp - rp) >= need)
            {
                mHdr->writerWaiting.store(0U, std::memory_order_release);
                return true;
            }
            int waitMs = kFutexWaitSliceMs;
            if (timeoutMs > 0)
            {
                auto const now = std::chrono::steady_clock::now();
                if (now >= deadline)
                {
                    mHdr->writerWaiting.store(0U, std::memory_order_release);
                    return false;
                }
                auto const remMs = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
                waitMs = static_cast<int>(std::min<int64_t>(std::max<int64_t>(remMs, 1), kFutexWaitSliceMs));
            }
            futexWaitTimeoutMs(&mHdr->spaceSeq, seq, waitMs);
        }
    }

    bool pushRawNoGil(uint32_t wid, uint32_t kind, char const* p1, size_t l1, char const* p2, size_t l2,
        size_t recBytes, int timeoutMs) noexcept
    {
        if (mHdr == nullptr || mHdr->closed.load(std::memory_order_acquire) != 0U
            || mHdr->readerClosed.load(std::memory_order_acquire) != 0U)
        {
            return false;
        }

        uint64_t wp = mHdr->writePos.load(std::memory_order_relaxed);
        size_t off = static_cast<size_t>(wp % mCap);
        size_t const tailRem = mCap - off;

        // Two-step wrap guarantees the ring never needs more than max(tailRem, recBytes) <= mCap free bytes.
        // Share a single timeout budget across both waits so wrapping never doubles timeoutMs.
        auto const startTime
            = (timeoutMs > 0) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        int remTimeoutMs = timeoutMs;
        if (tailRem < recBytes + sizeof(RecordHdr))
        {
            if (!waitForSpace(wp, tailRem, remTimeoutMs))
            {
                return false;
            }
            RecordHdr const pad{0U, kRecPadKind, static_cast<uint32_t>(tailRem), 0U};
            std::memcpy(mData + off, &pad, sizeof(RecordHdr));
            wp += tailRem;
            off = 0U;
            mHdr->writePos.store(wp, std::memory_order_release);
            mHdr->notifySeq.fetch_add(1U, std::memory_order_release);
            futexWakeOne(&mHdr->notifySeq);
            if (timeoutMs > 0)
            {
                auto const elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - startTime)
                                           .count();
                int64_t const left = static_cast<int64_t>(timeoutMs) - elapsedMs;
                remTimeoutMs = left > 0 ? static_cast<int>(left) : 0;
            }
        }

        if (!waitForSpace(wp, recBytes, remTimeoutMs))
        {
            return false;
        }

        RecordHdr const rh{wid, kind, static_cast<uint32_t>(l1), static_cast<uint32_t>(l2)};
        std::memcpy(mData + off, &rh, sizeof(RecordHdr));
        if (l1 > 0U)
        {
            std::memcpy(mData + off + sizeof(RecordHdr), p1, l1);
        }
        if (l2 > 0U)
        {
            std::memcpy(mData + off + sizeof(RecordHdr) + l1, p2, l2);
        }
        wp += recBytes;

        mHdr->writePos.store(wp, std::memory_order_release);
        mHdr->notifySeq.fetch_add(1U, std::memory_order_release);
        futexWakeOne(&mHdr->notifySeq);
        return true;
    }

    std::string mName;
    size_t mTotalSize{0U};
    size_t mCap{0U};
    int mFd{-1};
    uint8_t* mBase{nullptr};
    ShmHeader* mHdr{nullptr};
    uint8_t* mData{nullptr};
    bool mUnlinked{false};
};

class ShmRingReader
{
public:
    explicit ShmRingReader(std::string const& name)
        : mName(name)
    {
        mFd = shm_open(mName.c_str(), O_RDWR, 0600);
        if (mFd < 0)
        {
            throw std::runtime_error("shm_open(reader) failed: " + std::string(std::strerror(errno)));
        }

        struct stat st
        {
        };

        if (fstat(mFd, &st) != 0)
        {
            int const err = errno;
            ::close(mFd);
            mFd = -1;
            throw std::runtime_error("fstat failed: " + std::string(std::strerror(err)));
        }
        if (st.st_size < static_cast<off_t>(kHeaderBytes + kMinCapacityBytes))
        {
            ::close(mFd);
            mFd = -1;
            throw std::runtime_error("ShmRingReader: SHM segment smaller than minimum ring size");
        }
        mTotalSize = static_cast<size_t>(st.st_size);
        void* const mapped = mmap(nullptr, mTotalSize, PROT_READ | PROT_WRITE, MAP_SHARED, mFd, 0);
        if (mapped == MAP_FAILED)
        {
            int const err = errno;
            ::close(mFd);
            mFd = -1;
            throw std::runtime_error("mmap(reader) failed: " + std::string(std::strerror(err)));
        }
        mBase = static_cast<uint8_t*>(mapped);
        mHdr = reinterpret_cast<ShmHeader*>(mBase);
        if (mHdr->magic != kShmMagic || mHdr->version != kShmVersion || mHdr->dataCap < kMinCapacityBytes
            || mHdr->dataCap > mTotalSize - kHeaderBytes || (mHdr->dataCap & 7U) != 0U)
        {
            munmap(mBase, mTotalSize);
            ::close(mFd);
            mBase = nullptr;
            mHdr = nullptr;
            mFd = -1;
            throw std::runtime_error("ShmRingReader: invalid ring header");
        }
        mData = mBase + kHeaderBytes;
        mCap = static_cast<size_t>(mHdr->dataCap);
    }

    ~ShmRingReader()
    {
        closeRing();
    }

    ShmRingReader(ShmRingReader const&) = delete;
    ShmRingReader& operator=(ShmRingReader const&) = delete;

    void closeRing() noexcept
    {
        if (mHdr != nullptr)
        {
            mHdr->readerClosed.store(1U, std::memory_order_release);
            mHdr->spaceSeq.fetch_add(1U, std::memory_order_release);
            futexWakeOne(&mHdr->spaceSeq);
            munmap(mBase, mTotalSize);
            mBase = nullptr;
            mHdr = nullptr;
            mData = nullptr;
        }
        if (mFd >= 0)
        {
            ::close(mFd);
            mFd = -1;
        }
    }

    nb::list popBatch(int maxItems, int timeoutMs)
    {
        if (mHdr == nullptr || maxItems <= 0)
        {
            return nb::list();
        }

        struct RawRec
        {
            uint32_t wid;
            uint32_t kind;
            std::string b1;
            std::string b2;
            bool hasB2;
        };

        std::vector<RawRec> out;
        out.reserve(static_cast<size_t>(maxItems));
        bool corruptRecord = false;

        {
            nb::gil_scoped_release nogil;
            uint64_t rp = mHdr->readPos.load(std::memory_order_relaxed);
            uint64_t wp = mHdr->writePos.load(std::memory_order_acquire);
            if (rp == wp)
            {
                if (mHdr->closed.load(std::memory_order_acquire) == 0U && timeoutMs > 0)
                {
                    uint32_t const seq = mHdr->notifySeq.load(std::memory_order_acquire);
                    wp = mHdr->writePos.load(std::memory_order_acquire);
                    if (rp == wp && mHdr->closed.load(std::memory_order_acquire) == 0U)
                    {
                        futexWaitTimeoutMs(&mHdr->notifySeq, seq, timeoutMs);
                    }
                }
                wp = mHdr->writePos.load(std::memory_order_acquire);
            }

            uint64_t const startRp = rp;
            while (rp < wp && static_cast<int>(out.size()) < maxItems)
            {
                size_t const off = static_cast<size_t>(rp % mCap);
                if (mCap - off < sizeof(RecordHdr))
                {
                    corruptRecord = true;
                    break;
                }
                RecordHdr rh{};
                std::memcpy(&rh, mData + off, sizeof(RecordHdr));
                if (rh.kind == kRecPadKind)
                {
                    if (rh.len1 == 0U || rh.len1 > mCap - off)
                    {
                        corruptRecord = true;
                        break;
                    }
                    rp += rh.len1;
                    continue;
                }
                size_t payloadBytes = 0U;
                size_t totalBytes = 0U;
                if (!checkedAddSize(rh.len1, rh.len2, payloadBytes)
                    || !checkedAddSize(sizeof(RecordHdr), payloadBytes, totalBytes))
                {
                    corruptRecord = true;
                    break;
                }
                size_t const recBytes = align8(totalBytes);
                if (recBytes > mCap - off)
                {
                    corruptRecord = true;
                    break;
                }
                RawRec rec{};
                rec.wid = rh.wid;
                rec.kind = rh.kind;
                rec.b1.assign(reinterpret_cast<char const*>(mData + off + sizeof(RecordHdr)), rh.len1);
                rec.hasB2 = rh.len2 > 0U;
                if (rec.hasB2)
                {
                    rec.b2.assign(reinterpret_cast<char const*>(mData + off + sizeof(RecordHdr) + rh.len1), rh.len2);
                }
                out.push_back(std::move(rec));
                rp += recBytes;
            }
            if (rp != startRp)
            {
                mHdr->readPos.store(rp, std::memory_order_seq_cst);
                if (mHdr->writerWaiting.load(std::memory_order_seq_cst) != 0U)
                {
                    mHdr->spaceSeq.fetch_add(1U, std::memory_order_release);
                    futexWakeOne(&mHdr->spaceSeq);
                }
            }
        }

        if (corruptRecord)
        {
            throw std::runtime_error("ShmRingReader: encountered corrupt record header in SHM ring");
        }

        nb::list res;
        for (auto const& rec : out)
        {
            nb::bytes b1(rec.b1.data(), rec.b1.size());
            nb::object b2 = rec.hasB2 ? nb::object(nb::bytes(rec.b2.data(), rec.b2.size())) : nb::none();
            res.append(nb::make_tuple(rec.wid, rec.kind, b1, b2));
        }
        return res;
    }

    [[nodiscard]] bool isClosedAndEmpty() const noexcept
    {
        if (mHdr == nullptr)
        {
            return true;
        }
        return mHdr->closed.load(std::memory_order_acquire) != 0U
            && mHdr->readPos.load(std::memory_order_acquire) == mHdr->writePos.load(std::memory_order_acquire);
    }

private:
    std::string mName;
    size_t mTotalSize{0U};
    size_t mCap{0U};
    int mFd{-1};
    uint8_t* mBase{nullptr};
    ShmHeader* mHdr{nullptr};
    uint8_t* mData{nullptr};
};

#else

class ShmRingWriter
{
public:
    ShmRingWriter(std::string const&, size_t)
    {
        throw std::runtime_error("ShmRingWriter is only supported on Linux");
    }

    void unlinkShm() noexcept {}

    void closeRing(bool) noexcept {}

    bool pushFrame(uint32_t, uint32_t, nb::handle, nb::handle, int)
    {
        return false;
    }

    int pushPackedBatch(nb::handle, int)
    {
        return 0;
    }

    [[nodiscard]] std::string name() const
    {
        return {};
    }

    [[nodiscard]] uint64_t pendingBytes() const noexcept
    {
        return 0U;
    }

    [[nodiscard]] bool isReaderClosed() const noexcept
    {
        return true;
    }
};

class ShmRingReader
{
public:
    explicit ShmRingReader(std::string const&)
    {
        throw std::runtime_error("ShmRingReader is only supported on Linux");
    }

    void closeRing() noexcept {}

    nb::list popBatch(int, int)
    {
        return nb::list();
    }

    [[nodiscard]] bool isClosedAndEmpty() const noexcept
    {
        return true;
    }
};

#endif // defined(__linux__)

// ---------------------------------------------------------------------------
// 2. RequestMetaTable: O(1) Open-Addressed Flat Hash Table Scanner
// ---------------------------------------------------------------------------

constexpr uint8_t kBitPassthroughOk = 1U;
constexpr uint8_t kBitTransmitted = 2U;
constexpr uint8_t kBitRefused = 4U;
constexpr size_t kInitialFlatCapacity = 16384U; // Power of 2; grows automatically at 60% load.

class RequestMetaTable
{
public:
    RequestMetaTable()
    {
        mSlots.resize(kInitialFlatCapacity);
        mMask = kInitialFlatCapacity - 1U;
    }

    void registerCid(int64_t cid, bool passthroughOk, bool transmitted)
    {
        uint8_t const flags
            = static_cast<uint8_t>((passthroughOk ? kBitPassthroughOk : 0U) | (transmitted ? kBitTransmitted : 0U));
        ensureLoadFactor();
        size_t idx = hashCid(cid) & mMask;
        size_t firstTombstone = kNoSlot;
        while (true)
        {
            Slot& slot = mSlots[idx];
            if (slot.state == kEmpty)
            {
                size_t const dst = firstTombstone != kNoSlot ? firstTombstone : idx;
                if (firstTombstone != kNoSlot)
                {
                    --mTombstones;
                }
                mSlots[dst] = Slot{cid, kOccupied, flags};
                ++mSize;
                return;
            }
            if (slot.state == kOccupied && slot.key == cid)
            {
                slot.flags = static_cast<uint8_t>((slot.flags & kBitRefused) | flags);
                return;
            }
            if (slot.state == kTombstone && firstTombstone == kNoSlot)
            {
                firstTombstone = idx;
            }
            idx = (idx + 1U) & mMask;
        }
    }

    void markRefused(int64_t cid)
    {
        ensureLoadFactor();
        size_t idx = hashCid(cid) & mMask;
        size_t firstTombstone = kNoSlot;
        while (true)
        {
            Slot& slot = mSlots[idx];
            if (slot.state == kEmpty)
            {
                size_t const dst = firstTombstone != kNoSlot ? firstTombstone : idx;
                if (firstTombstone != kNoSlot)
                {
                    --mTombstones;
                }
                mSlots[dst] = Slot{cid, kOccupied, kBitRefused};
                ++mSize;
                return;
            }
            if (slot.state == kOccupied && slot.key == cid)
            {
                slot.flags |= kBitRefused;
                return;
            }
            if (slot.state == kTombstone && firstTombstone == kNoSlot)
            {
                firstTombstone = idx;
            }
            idx = (idx + 1U) & mMask;
        }
    }

    void markTransmitted(int64_t cid)
    {
        Slot* const slot = findSlot(cid);
        if (slot != nullptr)
        {
            slot->flags |= kBitTransmitted;
        }
    }

    void eraseCid(int64_t cid)
    {
        Slot* const slot = findSlot(cid);
        if (slot != nullptr)
        {
            slot->state = kTombstone;
            --mSize;
            ++mTombstones;
        }
    }

    [[nodiscard]] size_t size() const noexcept
    {
        return mSize;
    }

    nb::tuple scanPackedMeta(nb::handle metaObj)
    {
        PyObject* const seq = metaObj.ptr();
        Py_ssize_t n = 0;
        PyObject* const* items = nullptr;
        bool const isList = PyList_CheckExact(seq);
        if (isList)
        {
            n = PyList_GET_SIZE(seq);
            items = reinterpret_cast<PyListObject*>(seq)->ob_item;
        }
        else if (PyTuple_CheckExact(seq))
        {
            n = PyTuple_GET_SIZE(seq);
            items = reinterpret_cast<PyTupleObject*>(seq)->ob_item;
        }
        else
        {
            return nb::make_tuple(false, nb::list(), nb::list());
        }

        std::vector<int64_t> firstIdx;
        std::vector<Slot*> firstSlots;
        std::vector<std::pair<int64_t, Slot*>> finalEntries;
        firstIdx.reserve(16U);
        firstSlots.reserve(16U);
        finalEntries.reserve(32U);

        auto rollback = [&]()
        {
            for (Slot* const s : firstSlots)
            {
                s->flags &= static_cast<uint8_t>(~kBitTransmitted);
            }
            return nb::make_tuple(false, nb::list(), nb::list());
        };

        for (Py_ssize_t i = 0; i < n; ++i)
        {
            PyObject* const pair = items[i];
            if (!PyTuple_CheckExact(pair) || PyTuple_GET_SIZE(pair) != 2)
            {
                return rollback();
            }
            PyObject* const cidObj = PyTuple_GET_ITEM(pair, 0);
            PyObject* const finalObj = PyTuple_GET_ITEM(pair, 1);

            int64_t cid = 0;
            int isFinal = 0;
            if (PyLong_CheckExact(cidObj) && PyBool_Check(finalObj))
            {
                // Builtin int + bool cannot execute Python callbacks or mutate seq.
#if PY_VERSION_HEX >= 0x030C0000
                if (PyUnstable_Long_IsCompact(reinterpret_cast<PyLongObject*>(cidObj)))
                {
                    cid = static_cast<int64_t>(PyUnstable_Long_CompactValue(reinterpret_cast<PyLongObject*>(cidObj)));
                }
                else
#endif
                {
                    cid = static_cast<int64_t>(PyLong_AsLongLong(cidObj));
                    if (cid == -1 && PyErr_Occurred())
                    {
                        PyErr_Clear();
                        return rollback();
                    }
                }
                isFinal = finalObj == Py_True ? 1 : 0;
            }
            else
            {
                PyRef pairGuard = PyRef::newRef(pair);
                cid = static_cast<int64_t>(PyLong_AsLongLong(cidObj));
                if (cid == -1 && PyErr_Occurred())
                {
                    PyErr_Clear();
                    return rollback();
                }
                isFinal = PyObject_IsTrue(finalObj);
                if (isFinal < 0)
                {
                    PyErr_Clear();
                    return rollback();
                }
                if (isList)
                {
                    if (PyList_GET_SIZE(seq) != n)
                    {
                        return rollback();
                    }
                    items = reinterpret_cast<PyListObject*>(seq)->ob_item;
                }
            }

            Slot* const slot = findSlot(cid);
            if (slot == nullptr)
            {
                return rollback();
            }
            uint8_t const fl = slot->flags;
            if ((fl & kBitRefused) != 0U || (fl & kBitPassthroughOk) == 0U)
            {
                return rollback();
            }
            if ((fl & kBitTransmitted) == 0U)
            {
                slot->flags |= kBitTransmitted;
                firstIdx.push_back(static_cast<int64_t>(i));
                firstSlots.push_back(slot);
            }
            if (isFinal != 0)
            {
                finalEntries.emplace_back(cid, slot);
            }
        }

        for (auto const& [cid, slot] : finalEntries)
        {
            if (slot->state == kOccupied)
            {
                slot->state = kTombstone;
                --mSize;
                ++mTombstones;
            }
        }

        PyRef pyFirstIdx(PyList_New(static_cast<Py_ssize_t>(firstIdx.size())));
        PyRef pyFin(PyList_New(static_cast<Py_ssize_t>(finalEntries.size())));
        if (!pyFirstIdx || !pyFin)
        {
            throwPythonError();
        }
        for (size_t i = 0; i < firstIdx.size(); ++i)
        {
            PyObject* const val = PyLong_FromLongLong(static_cast<long long>(firstIdx[i]));
            if (val == nullptr)
            {
                throwPythonError();
            }
            PyList_SET_ITEM(pyFirstIdx.get(), static_cast<Py_ssize_t>(i), val);
        }
        for (size_t i = 0; i < finalEntries.size(); ++i)
        {
            PyObject* const val = PyLong_FromLongLong(static_cast<long long>(finalEntries[i].first));
            if (val == nullptr)
            {
                throwPythonError();
            }
            PyList_SET_ITEM(pyFin.get(), static_cast<Py_ssize_t>(i), val);
        }
        return nb::make_tuple(
            true, nb::steal<nb::object>(pyFirstIdx.release()), nb::steal<nb::object>(pyFin.release()));
    }

private:
    static constexpr uint8_t kEmpty = 0U;
    static constexpr uint8_t kOccupied = 1U;
    static constexpr uint8_t kTombstone = 2U;
    static constexpr size_t kNoSlot = std::numeric_limits<size_t>::max();

    struct Slot
    {
        int64_t key{0};
        uint8_t state{kEmpty};
        uint8_t flags{0U};
    };

    static inline size_t hashCid(int64_t cid) noexcept
    {
        // Preserve spatial locality across sequential per-frontend client_id counters while
        // mixing the top frontend-id bits so different frontends do not collide.
        uint64_t const u = static_cast<uint64_t>(cid);
        return static_cast<size_t>(u ^ ((u >> 48) * 2654435761ULL));
    }

    inline Slot* findSlot(int64_t cid) noexcept
    {
        size_t idx = hashCid(cid) & mMask;
        while (true)
        {
            Slot& slot = mSlots[idx];
            if (slot.state == kEmpty)
            {
                return nullptr;
            }
            if (slot.state == kOccupied && slot.key == cid)
            {
                return &slot;
            }
            idx = (idx + 1U) & mMask;
        }
    }

    void ensureLoadFactor()
    {
        size_t const cap = mSlots.size();
        if ((mSize + mTombstones + 1U) * 10U >= cap * 6U)
        {
            size_t const newCap = (mSize * 10U >= cap * 4U) ? (cap * 2U) : cap;
            rehash(newCap);
        }
    }

    void rehash(size_t newCap)
    {
        std::vector<Slot> next(newCap);
        size_t const nextMask = newCap - 1U;
        for (auto const& slot : mSlots)
        {
            if (slot.state != kOccupied)
            {
                continue;
            }
            size_t idx = hashCid(slot.key) & nextMask;
            while (next[idx].state == kOccupied)
            {
                idx = (idx + 1U) & nextMask;
            }
            next[idx] = slot;
        }
        mSlots = std::move(next);
        mMask = nextMask;
        mTombstones = 0U;
    }

    std::vector<Slot> mSlots;
    size_t mMask{0U};
    size_t mSize{0U};
    size_t mTombstones{0U};
};

// ---------------------------------------------------------------------------
// 3. Cached Interned PyObject* Keys & Executor Host Hot Loops
// ---------------------------------------------------------------------------

struct CachedKeys
{
    PyObject* pyNumDraftTokensVerified{nullptr};
    PyObject* pyNumAcceptedDraftTokens{nullptr};
    PyObject* pyTotalDraftTokens{nullptr};
    PyObject* pyTotalAcceptedDraftTokens{nullptr};
    PyObject* pyPerPosDrafted{nullptr};
    PyObject* pyPerPosAccepted{nullptr};
    PyObject* isAttentionDpDummy{nullptr};
    PyObject* pyKvTransferTimedOut{nullptr};
    PyObject* stateValue{nullptr};
    PyObject* returnPerfMetrics{nullptr};
    PyObject* streaming{nullptr};
    PyObject* isGenerationOnlyRequest{nullptr};
    PyObject* pyGenFirstEmitted{nullptr};
    PyObject* pyDecodingIter{nullptr};
    PyObject* zeroInt{nullptr};
    bool initialized{false};

    void ensureInit()
    {
        if (initialized)
        {
            return;
        }
        auto intern = [](char const* name) -> PyObject*
        {
            PyObject* obj = PyUnicode_InternFromString(name);
            if (obj == nullptr)
            {
                throwPythonError();
            }
            return obj;
        };
        pyNumDraftTokensVerified = intern("py_num_draft_tokens_verified");
        pyNumAcceptedDraftTokens = intern("py_num_accepted_draft_tokens");
        pyTotalDraftTokens = intern("py_total_draft_tokens");
        pyTotalAcceptedDraftTokens = intern("py_total_accepted_draft_tokens");
        pyPerPosDrafted = intern("py_per_pos_drafted");
        pyPerPosAccepted = intern("py_per_pos_accepted");
        isAttentionDpDummy = intern("is_attention_dp_dummy");
        pyKvTransferTimedOut = intern("py_kv_transfer_timed_out");
        stateValue = intern("state_value");
        returnPerfMetrics = intern("return_perf_metrics");
        streaming = intern("streaming");
        isGenerationOnlyRequest = intern("is_generation_only_request");
        pyGenFirstEmitted = intern("py_gen_first_emitted");
        pyDecodingIter = intern("py_decoding_iter");
        zeroInt = PyLong_FromLong(0);
        if (zeroInt == nullptr)
        {
            throwPythonError();
        }
        initialized = true;
    }
};

CachedKeys& getKeys()
{
    static CachedKeys sKeys;
    sKeys.ensureInit();
    return sKeys;
}

bool bumpPerPosList(PyObject* lst, Py_ssize_t count, PyObject* zeroInt)
{
    if (PyList_CheckExact(lst))
    {
        Py_ssize_t curN = PyList_GET_SIZE(lst);
        while (curN < count)
        {
            if (PyList_Append(lst, zeroInt) != 0)
            {
                return false;
            }
            ++curN;
        }
        for (Py_ssize_t pos = 0; pos < count; ++pos)
        {
            PyObject* const oldVal = PyList_GET_ITEM(lst, pos);
            long long const v = PyLong_AsLongLong(oldVal);
            if (v == -1 && PyErr_Occurred())
            {
                return false;
            }
            PyObject* const nextVal = PyLong_FromLongLong(v + 1);
            if (nextVal == nullptr)
            {
                return false;
            }
            if (PyList_SetItem(lst, pos, nextVal) != 0)
            {
                return false;
            }
        }
        return true;
    }

    Py_ssize_t const curN = PySequence_Size(lst);
    if (curN < 0)
    {
        return false;
    }
    if (count > curN)
    {
        PyRef zeros(PyList_New(count - curN));
        if (!zeros)
        {
            return false;
        }
        for (Py_ssize_t i = 0; i < count - curN; ++i)
        {
            Py_INCREF(zeroInt);
            PyList_SET_ITEM(zeros.get(), i, zeroInt);
        }
        PyRef res(PyObject_CallMethod(lst, "extend", "O", zeros.get()));
        if (!res)
        {
            return false;
        }
    }
    for (Py_ssize_t pos = 0; pos < count; ++pos)
    {
        PyRef oldVal(PySequence_GetItem(lst, pos));
        if (!oldVal)
        {
            return false;
        }
        long long const v = PyLong_AsLongLong(oldVal.get());
        if (v == -1 && PyErr_Occurred())
        {
            return false;
        }
        PyRef nextVal(PyLong_FromLongLong(v + 1));
        if (!nextVal || PySequence_SetItem(lst, pos, nextVal.get()) != 0)
        {
            return false;
        }
    }
    return true;
}

constexpr int kAccPlainCacheSize = 16;

struct AccPlainCache
{
    PyTypeObject* type[kAccPlainCacheSize]{};
    unsigned int tag[kAccPlainCacheSize]{};
    int count{0};
};

int accTypeIsPlain(PyTypeObject* tp, CachedKeys const& keys)
{
    static AccPlainCache sCache;
    bool const tagged = (tp->tp_flags & Py_TPFLAGS_VALID_VERSION_TAG) != 0;
    if (tagged)
    {
        for (int i = 0; i < sCache.count; ++i)
        {
            if (sCache.type[i] == tp && sCache.tag[i] == tp->tp_version_tag)
            {
                return 1;
            }
        }
    }
    if (tp->tp_getattro != PyObject_GenericGetAttr || tp->tp_setattro != PyObject_GenericSetAttr)
    {
        return 0;
    }
#if defined(Py_TPFLAGS_MANAGED_DICT)
    bool const hasManagedDict = (tp->tp_flags & Py_TPFLAGS_MANAGED_DICT) != 0;
#else
    bool const hasManagedDict = false;
#endif
    if (!hasManagedDict && tp->tp_dictoffset == 0)
    {
        return 0;
    }
    PyObject* const mro = tp->tp_mro;
    if (mro == nullptr || !PyTuple_Check(mro))
    {
        return 0;
    }
    PyObject* const checkedNames[6] = {
        keys.pyNumDraftTokensVerified,
        keys.pyNumAcceptedDraftTokens,
        keys.pyTotalDraftTokens,
        keys.pyTotalAcceptedDraftTokens,
        keys.pyPerPosDrafted,
        keys.pyPerPosAccepted,
    };
    Py_ssize_t const mroLen = PyTuple_GET_SIZE(mro);
    for (Py_ssize_t j = 0; j < mroLen; ++j)
    {
        PyObject* const base = PyTuple_GET_ITEM(mro, j);
        if (!PyType_Check(base))
        {
            continue;
        }
#if PY_VERSION_HEX >= 0x030C0000
        PyRef baseDict(PyType_GetDict(reinterpret_cast<PyTypeObject*>(base)));
#else
        PyRef baseDict = PyRef::newRef(reinterpret_cast<PyTypeObject*>(base)->tp_dict);
#endif
        if (!baseDict)
        {
            if (PyErr_Occurred())
            {
                return -1;
            }
            continue;
        }
        for (PyObject* const key : checkedNames)
        {
            PyObject* const hit = PyDict_GetItemWithError(baseDict.get(), key);
            if (hit != nullptr)
            {
                return 0;
            }
            if (PyErr_Occurred())
            {
                return -1;
            }
        }
    }
    if (tagged)
    {
        int const slot = sCache.count < kAccPlainCacheSize ? sCache.count++
                                                           : static_cast<int>(tp->tp_version_tag % kAccPlainCacheSize);
        sCache.type[slot] = tp;
        sCache.tag[slot] = tp->tp_version_tag;
    }
    return 1;
}

inline long long pyLongFast(PyObject* obj)
{
#if PY_VERSION_HEX >= 0x030C0000
    if (PyLong_CheckExact(obj) && PyUnstable_Long_IsCompact(reinterpret_cast<PyLongObject*>(obj)))
    {
        return static_cast<long long>(PyUnstable_Long_CompactValue(reinterpret_cast<PyLongObject*>(obj)));
    }
#endif
    return PyLong_AsLongLong(obj);
}

void fastAccumulateSpecStats(nb::handle requestsObj, int64_t maxDraftLen)
{
    auto const& keys = getKeys();
    PyObject* const seq = requestsObj.ptr();
    PyRef fastSeq;
    PyObject* iterSeq = seq;
    bool isList = PyList_CheckExact(seq);
    Py_ssize_t n = 0;

    if (isList)
    {
        n = PyList_GET_SIZE(seq);
    }
    else if (PyTuple_CheckExact(seq))
    {
        n = PyTuple_GET_SIZE(seq);
    }
    else
    {
        fastSeq = PyRef(PySequence_Fast(seq, "fast_accumulate_spec_stats: requests must be iterable"));
        if (!fastSeq)
        {
            throwPythonError();
        }
        iterSeq = fastSeq.get();
        isList = PyList_CheckExact(iterSeq);
        n = PySequence_Fast_GET_SIZE(iterSeq);
    }

    PyTypeObject* lastType = nullptr;
    int plain = 0;

    for (Py_ssize_t i = 0; i < n; ++i)
    {
        if (isList && i >= PyList_GET_SIZE(iterSeq))
        {
            PyErr_SetString(PyExc_RuntimeError, "fast_accumulate_spec_stats: requests list mutated during iteration");
            throwPythonError();
        }
        PyRef reqRef = PyRef::newRef(isList ? PyList_GET_ITEM(iterSeq, i) : PyTuple_GET_ITEM(iterSeq, i));
        PyObject* const req = reqRef.get();
        PyTypeObject* const tp = Py_TYPE(req);
        if (tp != lastType)
        {
            plain = accTypeIsPlain(tp, keys);
            if (plain < 0)
            {
                throwPythonError();
            }
            lastType = tp;
        }

        PyRef dictRef;
        PyObject* exactDict = nullptr;
        if (plain != 0)
        {
            dictRef = PyRef(PyObject_GenericGetDict(req, nullptr));
            if (!dictRef)
            {
                throwPythonError();
            }
            exactDict = PyDict_CheckExact(dictRef.get()) ? dictRef.get() : nullptr;
        }

        if (exactDict != nullptr)
        {
            PyObject* const dsObj = PyDict_GetItemWithError(exactDict, keys.pyNumDraftTokensVerified);
            if (dsObj != nullptr)
            {
                long long const draftedStep = pyLongFast(dsObj);
                if (draftedStep == -1 && PyErr_Occurred())
                {
                    throwPythonError();
                }
                if (draftedStep <= 0)
                {
                    continue;
                }

                PyObject* const accObj = PyDict_GetItemWithError(exactDict, keys.pyNumAcceptedDraftTokens);
                PyObject* const tdObj = PyDict_GetItemWithError(exactDict, keys.pyTotalDraftTokens);
                PyObject* const taObj = PyDict_GetItemWithError(exactDict, keys.pyTotalAcceptedDraftTokens);
                PyObject* const ppd = PyDict_GetItemWithError(exactDict, keys.pyPerPosDrafted);
                PyObject* const ppa = PyDict_GetItemWithError(exactDict, keys.pyPerPosAccepted);
                if (accObj != nullptr && tdObj != nullptr && taObj != nullptr && ppd != nullptr)
                {
                    long long const numAccepted = pyLongFast(accObj);
                    if (numAccepted == -1 && PyErr_Occurred())
                    {
                        throwPythonError();
                    }
                    if (numAccepted <= 0 || ppa != nullptr)
                    {
                        if (PyDict_SetItem(exactDict, keys.pyNumDraftTokensVerified, keys.zeroInt) != 0)
                        {
                            throwPythonError();
                        }
                        long long const td = pyLongFast(tdObj);
                        long long const ta = pyLongFast(taObj);
                        if (PyErr_Occurred())
                        {
                            throwPythonError();
                        }
                        long long const drafted = (maxDraftLen > 0 && draftedStep > static_cast<long long>(maxDraftLen))
                            ? static_cast<long long>(maxDraftLen)
                            : draftedStep;
                        PyRef newTd(PyLong_FromLongLong(td + drafted));
                        PyRef newTa(PyLong_FromLongLong(ta + numAccepted));
                        if (!newTd || !newTa || PyDict_SetItem(exactDict, keys.pyTotalDraftTokens, newTd.get()) != 0
                            || PyDict_SetItem(exactDict, keys.pyTotalAcceptedDraftTokens, newTa.get()) != 0)
                        {
                            throwPythonError();
                        }
                        if (!bumpPerPosList(ppd, static_cast<Py_ssize_t>(draftedStep), keys.zeroInt))
                        {
                            throwPythonError();
                        }
                        if (numAccepted > 0 && !bumpPerPosList(ppa, static_cast<Py_ssize_t>(numAccepted), keys.zeroInt))
                        {
                            throwPythonError();
                        }
                        continue;
                    }
                }
            }
            if (PyErr_Occurred())
            {
                throwPythonError();
            }
        }

        PyRef dsObj(PyObject_GetAttr(req, keys.pyNumDraftTokensVerified));
        if (!dsObj)
        {
            throwPythonError();
        }
        long long const draftedStep = PyLong_AsLongLong(dsObj.get());
        if (draftedStep == -1 && PyErr_Occurred())
        {
            throwPythonError();
        }
        if (draftedStep <= 0)
        {
            continue;
        }

        if (PyObject_SetAttr(req, keys.pyNumDraftTokensVerified, keys.zeroInt) != 0)
        {
            throwPythonError();
        }

        PyRef accObj(PyObject_GetAttr(req, keys.pyNumAcceptedDraftTokens));
        if (!accObj)
        {
            throwPythonError();
        }
        long long const numAccepted = PyLong_AsLongLong(accObj.get());
        if (numAccepted == -1 && PyErr_Occurred())
        {
            throwPythonError();
        }

        long long const drafted = (maxDraftLen > 0 && draftedStep > static_cast<long long>(maxDraftLen))
            ? static_cast<long long>(maxDraftLen)
            : draftedStep;

        PyRef tdObj(PyObject_GetAttr(req, keys.pyTotalDraftTokens));
        if (!tdObj)
        {
            throwPythonError();
        }
        long long const td = PyLong_AsLongLong(tdObj.get());
        if (td == -1 && PyErr_Occurred())
        {
            throwPythonError();
        }
        PyRef newTd(PyLong_FromLongLong(td + drafted));
        if (!newTd || PyObject_SetAttr(req, keys.pyTotalDraftTokens, newTd.get()) != 0)
        {
            throwPythonError();
        }

        PyRef taObj(PyObject_GetAttr(req, keys.pyTotalAcceptedDraftTokens));
        if (!taObj)
        {
            throwPythonError();
        }
        long long const ta = PyLong_AsLongLong(taObj.get());
        if (ta == -1 && PyErr_Occurred())
        {
            throwPythonError();
        }
        PyRef newTa(PyLong_FromLongLong(ta + numAccepted));
        if (!newTa || PyObject_SetAttr(req, keys.pyTotalAcceptedDraftTokens, newTa.get()) != 0)
        {
            throwPythonError();
        }

        PyRef ppd(PyObject_GetAttr(req, keys.pyPerPosDrafted));
        if (!ppd || !bumpPerPosList(ppd.get(), static_cast<Py_ssize_t>(draftedStep), keys.zeroInt))
        {
            throwPythonError();
        }
        if (numAccepted > 0)
        {
            PyRef ppa(PyObject_GetAttr(req, keys.pyPerPosAccepted));
            if (!ppa || !bumpPerPosList(ppa.get(), static_cast<Py_ssize_t>(numAccepted), keys.zeroInt))
            {
                throwPythonError();
            }
        }
    }
}

//! Split active_requests into (fast_active, slow_requests) for steady non-emitting in-progress requests.
nb::tuple fastFilterInProgResponses(
    nb::handle activeRequestsObj, int64_t genInProgVal, int64_t streamInterval, int64_t firstContentEmitIters)
{
    auto const& keys = getKeys();
    PyObject* const lst = activeRequestsObj.ptr();
    if (!PyList_CheckExact(lst))
    {
        throw std::invalid_argument("fast_filter_in_prog_responses: active_requests must be a list");
    }

    Py_ssize_t const n = PyList_GET_SIZE(lst);
    int64_t const minStreamIter = std::max<int64_t>(1, firstContentEmitIters);

    nb::list fastActive;
    nb::list slowReqs;
    PyObject* const fastPtr = fastActive.ptr();
    PyObject* const slowPtr = slowReqs.ptr();

    auto appendChecked = [](PyObject* target, PyObject* item)
    {
        if (PyList_Append(target, item) != 0)
        {
            throwPythonError();
        }
    };

    for (Py_ssize_t i = 0; i < n; ++i)
    {
        if (i >= PyList_GET_SIZE(lst))
        {
            PyErr_SetString(
                PyExc_RuntimeError, "fast_filter_in_prog_responses: active_requests list mutated during iteration");
            throwPythonError();
        }
        PyRef reqRef = PyRef::newRef(PyList_GET_ITEM(lst, i));
        PyObject* const req = reqRef.get();

        PyRef dummyObj(PyObject_GetAttr(req, keys.isAttentionDpDummy));
        if (!dummyObj)
        {
            PyErr_Clear();
            appendChecked(slowPtr, req);
            continue;
        }
        int const isDummy = PyObject_IsTrue(dummyObj.get());
        if (isDummy != 0)
        {
            if (isDummy < 0)
            {
                PyErr_Clear();
            }
            appendChecked(slowPtr, req);
            continue;
        }

        PyRef toObj(PyObject_GetAttr(req, keys.pyKvTransferTimedOut));
        if (!toObj)
        {
            PyErr_Clear();
            appendChecked(slowPtr, req);
            continue;
        }
        int const timedOut = PyObject_IsTrue(toObj.get());
        if (timedOut != 0)
        {
            if (timedOut < 0)
            {
                PyErr_Clear();
            }
            appendChecked(slowPtr, req);
            continue;
        }

        PyRef svObj(PyObject_GetAttr(req, keys.stateValue));
        if (!svObj)
        {
            PyErr_Clear();
            appendChecked(slowPtr, req);
            continue;
        }
        long long const sv = PyLong_AsLongLong(svObj.get());
        if ((sv == -1 && PyErr_Occurred()) || static_cast<int64_t>(sv) != genInProgVal)
        {
            PyErr_Clear();
            appendChecked(slowPtr, req);
            continue;
        }

        PyRef pmObj(PyObject_GetAttr(req, keys.returnPerfMetrics));
        if (!pmObj)
        {
            PyErr_Clear();
            appendChecked(slowPtr, req);
            continue;
        }
        int const retPm = PyObject_IsTrue(pmObj.get());
        if (retPm != 0)
        {
            if (retPm < 0)
            {
                PyErr_Clear();
            }
            appendChecked(slowPtr, req);
            continue;
        }

        PyRef stObj(PyObject_GetAttr(req, keys.streaming));
        if (!stObj)
        {
            PyErr_Clear();
            appendChecked(slowPtr, req);
            continue;
        }
        int const isStreaming = PyObject_IsTrue(stObj.get());
        if (isStreaming < 0)
        {
            PyErr_Clear();
            appendChecked(slowPtr, req);
            continue;
        }
        if (isStreaming == 0)
        {
            PyRef diObj(PyObject_GetAttr(req, keys.pyDecodingIter));
            if (!diObj)
            {
                PyErr_Clear();
                appendChecked(slowPtr, req);
                continue;
            }
            long long const dIter = PyLong_AsLongLong(diObj.get());
            if (dIter == -1 && PyErr_Occurred())
            {
                PyErr_Clear();
                appendChecked(slowPtr, req);
                continue;
            }
            if (static_cast<int64_t>(dIter) > minStreamIter)
            {
                appendChecked(fastPtr, req);
                continue;
            }
            appendChecked(slowPtr, req);
            continue;
        }

        if (streamInterval > 1)
        {
            PyRef genOnlyObj(PyObject_GetAttr(req, keys.isGenerationOnlyRequest));
            if (!genOnlyObj)
            {
                PyErr_Clear();
                appendChecked(slowPtr, req);
                continue;
            }
            int const isGenOnly = PyObject_IsTrue(genOnlyObj.get());
            if (isGenOnly < 0)
            {
                PyErr_Clear();
                appendChecked(slowPtr, req);
                continue;
            }
            bool firstEmittedOk = true;
            if (isGenOnly != 0)
            {
                PyRef feObj(PyObject_GetAttr(req, keys.pyGenFirstEmitted));
                if (!feObj)
                {
                    PyErr_Clear();
                    appendChecked(slowPtr, req);
                    continue;
                }
                int const fe = PyObject_IsTrue(feObj.get());
                if (fe <= 0)
                {
                    if (fe < 0)
                    {
                        PyErr_Clear();
                    }
                    firstEmittedOk = false;
                }
            }
            if (firstEmittedOk)
            {
                PyRef diObj(PyObject_GetAttr(req, keys.pyDecodingIter));
                if (!diObj)
                {
                    PyErr_Clear();
                    appendChecked(slowPtr, req);
                    continue;
                }
                long long const dIter = PyLong_AsLongLong(diObj.get());
                if (dIter == -1 && PyErr_Occurred())
                {
                    PyErr_Clear();
                    appendChecked(slowPtr, req);
                    continue;
                }
                if (static_cast<int64_t>(dIter) > minStreamIter && (static_cast<int64_t>(dIter) % streamInterval) != 0)
                {
                    appendChecked(fastPtr, req);
                    continue;
                }
            }
        }

        appendChecked(slowPtr, req);
    }

    return nb::make_tuple(fastActive, slowReqs);
}

} // namespace

void initBindings(nb::module_& m)
{
    getKeys();

    nb::class_<ShmRingWriter>(m, "ShmRingWriter")
        .def(nb::init<std::string const&, size_t>(), nb::arg("name"), nb::arg("capacity_bytes"))
        .def("push_frame", &ShmRingWriter::pushFrame, nb::arg("wid"), nb::arg("kind"), nb::arg("b1"),
            nb::arg("b2").none() = nb::none(), nb::arg("timeout_ms") = kDefaultPushTimeoutMs)
        .def("push_packed_batch", &ShmRingWriter::pushPackedBatch, nb::arg("items"),
            nb::arg("timeout_ms") = kDefaultPushTimeoutMs)
        .def("unlink_shm", &ShmRingWriter::unlinkShm)
        .def("close", &ShmRingWriter::closeRing, nb::arg("unlink_shm") = true)
        .def("name", &ShmRingWriter::name)
        .def("pending_bytes", &ShmRingWriter::pendingBytes)
        .def("is_reader_closed", &ShmRingWriter::isReaderClosed);

    nb::class_<ShmRingReader>(m, "ShmRingReader")
        .def(nb::init<std::string const&>(), nb::arg("name"))
        .def("pop_batch", &ShmRingReader::popBatch, nb::arg("max_items") = 64, nb::arg("timeout_ms") = 5)
        .def("is_closed_and_empty", &ShmRingReader::isClosedAndEmpty)
        .def("close", &ShmRingReader::closeRing);

    nb::class_<RequestMetaTable>(m, "RequestMetaTable")
        .def(nb::init<>())
        .def("register_cid", &RequestMetaTable::registerCid, nb::arg("cid"), nb::arg("passthrough_ok"),
            nb::arg("transmitted"))
        .def("mark_refused", &RequestMetaTable::markRefused, nb::arg("cid"))
        .def("mark_transmitted", &RequestMetaTable::markTransmitted, nb::arg("cid"))
        .def("erase_cid", &RequestMetaTable::eraseCid, nb::arg("cid"))
        .def("size", &RequestMetaTable::size)
        .def("scan_packed_meta", &RequestMetaTable::scanPackedMeta, nb::arg("meta"));

    m.def("fast_accumulate_spec_stats", &fastAccumulateSpecStats, nb::arg("requests"), nb::arg("max_draft_len"),
        "Accumulate speculative decoding acceptance statistics across requests.");

    m.def("fast_filter_in_prog_responses", &fastFilterInProgResponses, nb::arg("active_requests"),
        nb::arg("gen_in_prog_val"), nb::arg("stream_interval"), nb::arg("first_content_emit_iters") = 1,
        "Split steady non-emitting in-progress requests from requests needing full response handling.");
}

} // namespace tensorrt_llm::nanobind::r0_nogil
