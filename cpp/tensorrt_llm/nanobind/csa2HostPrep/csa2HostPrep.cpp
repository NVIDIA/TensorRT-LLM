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

// Native host helpers for CSA2 and forward metadata preparation: page-table mapping checks,
// steady-state mirror upload gathering, row-change task generation, launch buffer packing,
// per-sequence attention host lengths, unseeded Philox RNG offsets, MQA logits per-block KV
// split estimation, and interval page-mapping checks.
//
// Each helper reads plain integers, integer sequences, and contiguous CPU NumPy buffers, writes
// only caller-provided output buffers, and declines via its return status (0, -1, or None) on
// bounds, overlap, or overflow conditions so the Python path can decide. Typed ndarray parameters
// use noconvert() and raise TypeError on dtype/layout mismatch (handled by the Python wrappers).
// Integer arithmetic follows NumPy int64 / int32 semantics without signed-overflow UB.
//
// Helpers must hold the GIL because they access CPython objects (nb::handle, PyList/PyTuple,
// PyLong). Do not add gil_scoped_release.

#include "tensorrt_llm/nanobind/csa2HostPrep/csa2HostPrep.h"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <Python.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace tensorrt_llm::nanobind::csa2_host_prep
{
namespace
{

static_assert(sizeof(long long) == sizeof(int64_t), "Expected 64-bit long long");

constexpr size_t kInlineSmallCapacity = 256U;
constexpr size_t kInlineBatchCapacity = 1024U;
constexpr size_t kInlineSmCapacity = 256U;
constexpr int64_t kDirectLookupLimit = 4096;
constexpr int64_t kMaxNumSms = int64_t{1} << 20;
constexpr int64_t kCoordinateLimit = int64_t{1} << 40;
constexpr int64_t kLogitsBlockRows = 4;
constexpr int64_t kLogitsSplitKeys = 256;
constexpr int64_t kKeyAlign = 4;
constexpr int64_t kCompressorStateRatio = 2;
constexpr size_t kMetaStride = 3U;
constexpr size_t kTaskStride = 5U;
constexpr size_t kScratchRangeWidth = 2U;
constexpr size_t kWordsPerInt64 = 2U;

using I64Array = nb::ndarray<int64_t const, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I32Array = nb::ndarray<int32_t const, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using BoolArray = nb::ndarray<bool const, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I64Out = nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I32Out = nb::ndarray<int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I64Table = nb::ndarray<int64_t const, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using I32Table = nb::ndarray<int32_t const, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using ScratchRanges = nb::ndarray<int32_t const, nb::ndim<3>, nb::c_contig, nb::device::cpu>;
using HostTable = nb::ndarray<int32_t const, nb::ndim<4>, nb::c_contig, nb::device::cpu>;

inline bool checkedAddI64(int64_t a, int64_t b, int64_t& out)
{
    return !__builtin_add_overflow(a, b, &out);
}

inline bool checkedSubI64(int64_t a, int64_t b, int64_t& out)
{
    return !__builtin_sub_overflow(a, b, &out);
}

inline bool checkedMulI64(int64_t a, int64_t b, int64_t& out)
{
    return !__builtin_mul_overflow(a, b, &out);
}

inline bool checkedAddSize(size_t a, size_t b, size_t& out)
{
    return !__builtin_add_overflow(a, b, &out);
}

inline bool checkedMulSize(size_t a, size_t b, size_t& out)
{
    return !__builtin_mul_overflow(a, b, &out);
}

inline bool buffersOverlap(void const* a, size_t aBytes, void const* b, size_t bBytes)
{
    if (aBytes == 0U || bBytes == 0U)
    {
        return false;
    }
    uintptr_t const aStart = reinterpret_cast<uintptr_t>(a);
    uintptr_t const bStart = reinterpret_cast<uintptr_t>(b);
    return aStart < bStart + bBytes && bStart < aStart + aBytes;
}

// Check whether every column in [colBegin, colEnd) is mapped either in the base host row
// (col < effectiveLimit && page[col] != bad) or in the optional SWA scratch range.
inline bool hostPageRangeMapped(int32_t const* page, int64_t colBegin, int64_t colEnd, int64_t effectiveLimit,
    int64_t bad, bool rowHasScratch, int64_t scratchBegin, int64_t scratchEnd)
{
    if (colEnd > effectiveLimit)
    {
        int64_t const tailBegin = std::max(colBegin, effectiveLimit);
        if (!rowHasScratch || scratchBegin > tailBegin || colEnd > scratchEnd)
        {
            return false;
        }
    }
    int64_t const checkEnd = std::min(colEnd, effectiveLimit);
    if (colBegin >= checkEnd)
    {
        return true;
    }
    if (!rowHasScratch || scratchEnd <= colBegin || scratchBegin >= checkEnd)
    {
        for (int64_t c = colBegin; c < checkEnd; ++c)
        {
            if (page[c] == bad)
            {
                return false;
            }
        }
        return true;
    }
    for (int64_t c = colBegin; c < scratchBegin; ++c)
    {
        if (page[c] == bad)
        {
            return false;
        }
    }
    for (int64_t c = std::max(colBegin, scratchEnd); c < checkEnd; ++c)
    {
        if (page[c] == bad)
        {
            return false;
        }
    }
    return true;
}

inline bool fitsInt32(int64_t value)
{
    return value >= std::numeric_limits<int32_t>::min() && value <= std::numeric_limits<int32_t>::max();
}

// Two's-complement int32 addition matching NumPy / PyTorch int32 tensor arithmetic.
inline int32_t addInt32(int64_t a, int64_t b)
{
    return static_cast<int32_t>(static_cast<uint32_t>(a) + static_cast<uint32_t>(b));
}

// Floor division for positive divisor b > 0, matching Python / NumPy // without overflow.
inline int64_t floorDivPos(int64_t a, int64_t b)
{
    int64_t q = a / b;
    if (a % b < 0)
    {
        --q;
    }
    return q;
}

// Ceiling division for positive divisor b > 0, matching -(-a // b) without negating INT64_MIN.
inline int64_t ceilDivPos(int64_t a, int64_t b)
{
    int64_t q = a / b;
    if (a % b > 0)
    {
        ++q;
    }
    return q;
}

// Floor modulo for positive divisor b > 0, matching Python / NumPy % without overflow.
inline int64_t floorModPos(int64_t a, int64_t b)
{
    int64_t r = a % b;
    if (r < 0)
    {
        r += b;
    }
    return r;
}

inline bool extractInt64(PyObject* item, int64_t& out)
{
    int overflow = 0;
    long long const value = PyLong_AsLongLongAndOverflow(item, &overflow);
    if (overflow != 0 || (value == -1 && PyErr_Occurred() != nullptr))
    {
        PyErr_Clear();
        return false;
    }
    out = static_cast<int64_t>(value);
    return true;
}

// Zero-copy view for contiguous 1-D int64 arrays, or inline-backed buffer for int32 arrays and
// Python integer sequences. Avoids heap allocation for typical batch sizes and guarantees RAII
// lifetime management for temporary CPython sequence objects.
template <size_t kInlineCap>
class SmallInt64View
{
public:
    bool read(nb::handle obj)
    {
        PyObject* const ptr = obj.ptr();
        if (PyList_CheckExact(ptr))
        {
            Py_ssize_t const n = PyList_GET_SIZE(ptr);
            int64_t* const dst = allocate(static_cast<size_t>(n));
            for (Py_ssize_t i = 0; i < n; ++i)
            {
                PyObject* const item = PyList_GET_ITEM(ptr, i);
                if (!PyLong_CheckExact(item) && !PyBool_Check(item))
                {
                    // Non-builtin items may invoke __index__ and mutate the list; convert from
                    // an immutable tuple snapshot with owned references instead.
                    nb::object const snapshot = nb::steal(PyList_AsTuple(ptr));
                    if (!snapshot.is_valid())
                    {
                        PyErr_Clear();
                        return false;
                    }
                    return readTuple(snapshot.ptr());
                }
                if (!extractInt64(item, dst[static_cast<size_t>(i)]))
                {
                    return false;
                }
            }
            return true;
        }
        if (PyTuple_CheckExact(ptr))
        {
            return readTuple(ptr);
        }
        if (nb::try_cast<I64Array>(obj, mBorrowedI64, /*convert=*/false))
        {
            mData = mBorrowedI64.data();
            mSize = mBorrowedI64.shape(0);
            return true;
        }
        I32Array a32;
        if (nb::try_cast<I32Array>(obj, a32, /*convert=*/false))
        {
            size_t const n = a32.shape(0);
            int64_t* const dst = allocate(n);
            int32_t const* const src = a32.data();
            for (size_t i = 0; i < n; ++i)
            {
                dst[i] = static_cast<int64_t>(src[i]);
            }
            return true;
        }
        if (PyBytes_Check(ptr) || PyByteArray_Check(ptr) || PyUnicode_Check(ptr))
        {
            return false;
        }
        nb::object const snapshot = nb::steal(PySequence_Tuple(ptr));
        if (!snapshot.is_valid())
        {
            PyErr_Clear();
            return false;
        }
        return readTuple(snapshot.ptr());
    }

    [[nodiscard]] size_t size() const
    {
        return mSize;
    }

    [[nodiscard]] int64_t const* data() const
    {
        return mData;
    }

    [[nodiscard]] int64_t operator[](size_t index) const
    {
        return mData[index];
    }

private:
    bool readTuple(PyObject* tuple)
    {
        Py_ssize_t const n = PyTuple_GET_SIZE(tuple);
        int64_t* const dst = allocate(static_cast<size_t>(n));
        for (Py_ssize_t i = 0; i < n; ++i)
        {
            if (!extractInt64(PyTuple_GET_ITEM(tuple, i), dst[static_cast<size_t>(i)]))
            {
                return false;
            }
        }
        return true;
    }

    int64_t* allocate(size_t n)
    {
        mSize = n;
        if (n <= kInlineCap)
        {
            mData = mInline.data();
            return mInline.data();
        }
        mHeap.resize(n);
        mData = mHeap.data();
        return mHeap.data();
    }

    std::array<int64_t, kInlineCap> mInline{};
    std::vector<int64_t> mHeap;
    I64Array mBorrowedI64;
    int64_t const* mData = nullptr;
    size_t mSize = 0U;
};

// One-gather equivalent of CSA2TrtllmMetadata step-page checks (SWA write pages, GLOBAL output
// groups per compression ratio, ratio-2 compressor state rows, and host page-table lookups without
// SWA scratch ranges). Returns 1 when every page of every group's per-row interval is mapped, or 0
// when any page is unmapped or the Python path must decide.
int pageCheck(nb::handle startsObj, nb::handle lengthsObj, nb::handle floorsObj, nb::handle allocatedObj,
    nb::handle ownerStartsObj, nb::handle ownerEndsObj, I64Array ratiosArr, I64Array groupPoolsArr, I64Array groupOfArr,
    nb::handle batchRowsObj, HostTable host, int64_t pageCount, int64_t block, int64_t bad)
{
    SmallInt64View<kInlineSmallCapacity> starts, lengths, floors, allocated, ownerStarts, ownerEnds, batchRows;
    if (!starts.read(startsObj) || !lengths.read(lengthsObj) || !floors.read(floorsObj) || !allocated.read(allocatedObj)
        || !ownerStarts.read(ownerStartsObj) || !ownerEnds.read(ownerEndsObj) || !batchRows.read(batchRowsObj))
    {
        return 0;
    }
    size_t const n = lengths.size();
    if (starts.size() != n || floors.size() != n || allocated.size() != n || ownerStarts.size() != n
        || ownerEnds.size() != n || block <= 0)
    {
        return 0;
    }
    size_t const numRatios = ratiosArr.shape(0);
    int64_t const* const ratios = ratiosArr.data();
    bool hasRatioTwo = false;
    for (size_t g = 0; g < numRatios; ++g)
    {
        if (ratios[g] <= 0 || floorDivPos(block, ratios[g]) <= 0)
        {
            return 0;
        }
        hasRatioTwo = hasRatioTwo || ratios[g] == kCompressorStateRatio;
    }
    size_t const numGroups = 1U + numRatios + (hasRatioTwo ? 1U : 0U);
    size_t totalCells = 0U;
    if (!checkedMulSize(numGroups, n, totalCells))
    {
        return 0;
    }
    size_t const numEntries = groupPoolsArr.shape(0);
    if (groupOfArr.shape(0) != numEntries)
    {
        return 0;
    }

    // Per group and row: starting column and column count.
    std::vector<int64_t> lo(totalCells, 0);
    std::vector<int64_t> count(totalCells, 0);
    bool anyPages = false;
    for (size_t r = 0; r < n; ++r)
    {
        int64_t const s = starts[r];
        int64_t const len = lengths[r];
        int64_t const a = allocated[r];
        if (len < 0)
        {
            return 0;
        }
        int64_t avail = 0;
        if (!checkedSubI64(a, s, avail))
        {
            return 0;
        }
        int64_t const clipped = std::min(len, std::max<int64_t>(0, avail));
        bool const active = clipped > 0;
        int64_t const begin = floorDivPos(s, block);
        if (active)
        {
            int64_t lastPos = 0;
            int64_t end = 0;
            if (!checkedAddI64(s, clipped - 1, lastPos) || !checkedAddI64(floorDivPos(lastPos, block), 1, end))
            {
                return 0;
            }
            if (s < std::max<int64_t>(0, floors[r]) || end > pageCount)
            {
                return 0;
            }
            int64_t span = 0;
            if (!checkedSubI64(end, begin, span))
            {
                return 0;
            }
            lo[r] = begin;
            count[r] = span;
            anyPages = anyPages || span > 0;
        }
        else
        {
            lo[r] = begin;
            count[r] = 0;
        }

        int64_t const os = ownerStarts[r];
        int64_t const oe = ownerEnds[r];
        for (size_t g = 0; g < numRatios; ++g)
        {
            int64_t const ratio = ratios[g];
            int64_t const pageSize = floorDivPos(block, ratio);
            int64_t const groupStart = floorDivPos(os, ratio);
            int64_t const groupEnd = std::min(floorDivPos(oe, ratio), ceilDivPos(a, ratio));
            int64_t const first = floorDivPos(groupStart, pageSize);
            size_t const at = (1U + g) * n + r;
            lo[at] = first;
            if (groupEnd > groupStart)
            {
                int64_t endPage = 0;
                int64_t span = 0;
                if (!checkedAddI64(floorDivPos(groupEnd - 1, pageSize), 1, endPage)
                    || !checkedSubI64(endPage, first, span))
                {
                    return 0;
                }
                count[at] = span;
                anyPages = anyPages || span > 0;
            }
        }
        if (hasRatioTwo)
        {
            int64_t const stateFirst = floorDivPos(os - floorModPos(os, kCompressorStateRatio), block);
            size_t const at = (1U + numRatios) * n + r;
            lo[at] = stateFirst;
            if (oe > os)
            {
                int64_t const minEnd = std::min(oe, a);
                int64_t minEndMinusOne = 0;
                int64_t stateLastRaw = 0;
                int64_t diff = 0;
                if (!checkedSubI64(minEnd, 1, minEndMinusOne)
                    || !checkedAddI64(floorDivPos(minEndMinusOne, block), 1, stateLastRaw)
                    || !checkedSubI64(std::min(stateLastRaw, pageCount), stateFirst, diff))
                {
                    return 0;
                }
                int64_t const span = std::max<int64_t>(diff, 0);
                count[at] = span;
                anyPages = anyPages || span > 0;
            }
        }
    }

    if (!anyPages)
    {
        return 1;
    }
    // Host table layout: [numPools, capacity * maxBeamWidth, kvFactor, maxBlocksPerSeq].
    int64_t const pools = static_cast<int64_t>(host.shape(0));
    int64_t const rows = static_cast<int64_t>(host.shape(1));
    int64_t const kvFactor = static_cast<int64_t>(host.shape(2));
    int64_t const columns = static_cast<int64_t>(host.shape(3));
    int64_t const limit = std::min(pageCount, columns);
    if (limit <= 0 || kvFactor <= 0 || batchRows.size() < n)
    {
        return 0;
    }

    int32_t const* const table = host.data();
    int64_t const* const groupPools = groupPoolsArr.data();
    int64_t const* const groupOf = groupOfArr.data();
    size_t const rowStride = static_cast<size_t>(kvFactor) * static_cast<size_t>(columns);
    size_t const poolStride = static_cast<size_t>(rows) * rowStride;
    for (size_t e = 0; e < numEntries; ++e)
    {
        int64_t const group = groupOf[e];
        int64_t const pool = groupPools[e];
        if (group < 0 || static_cast<size_t>(group) >= numGroups || pool < 0 || pool >= pools)
        {
            return 0;
        }
        size_t const groupBase = static_cast<size_t>(group) * n;
        int32_t const* const poolBase = table + static_cast<size_t>(pool) * poolStride;
        for (size_t r = 0; r < n; ++r)
        {
            int64_t const c0 = lo[groupBase + r];
            int64_t const cn = count[groupBase + r];
            if (cn <= 0)
            {
                continue;
            }
            int64_t const row = batchRows[r];
            int64_t endCol = 0;
            if (row < 0 || row >= rows || c0 < 0 || !checkedAddI64(c0, cn, endCol))
            {
                return 0;
            }
            int32_t const* const base = poolBase + static_cast<size_t>(row) * rowStride;
            if (!hostPageRangeMapped(base, c0, endCol, limit, bad, false, 0, 0))
            {
                return 0;
            }
        }
    }
    return 1;
}

// Gather stale mirror rows of a batch (sorted unique, each taking its first batch occurrence),
// per-row upload indices (-1 when not refreshed), pool-major int32 page data, int32 (mirror row,
// live, offset) metadata, and refreshed (epoch, version, live) vectors. Returns (k, words) with
// k >= 0, (-1, 0) on fallback, or (-2, neededWords) when outData is too small.
nb::tuple mirrorUploads(I64Array rowsArr, I64Array epochsArr, I64Array versionsArr, I64Array liveArr,
    BoolArray staleArr, int64_t mirrorSize, I64Array poolsArr, HostTable host, I64Out outUploadRows,
    I64Out outRefreshed, I64Out outEpochs, I64Out outVersions, I64Out outLive, I32Out outMeta, I32Out outData)
{
    size_t const n = rowsArr.shape(0);
    auto const fallback = nb::make_tuple(-1, 0);
    size_t metaRequired = 0U;
    if (mirrorSize < 0 || !checkedMulSize(kMetaStride, n, metaRequired) || epochsArr.shape(0) != n
        || versionsArr.shape(0) != n || liveArr.shape(0) != n || staleArr.shape(0) != n || outUploadRows.shape(0) < n
        || outRefreshed.shape(0) < n || outEpochs.shape(0) < n || outVersions.shape(0) < n || outLive.shape(0) < n
        || outMeta.shape(0) < metaRequired)
    {
        return fallback;
    }
    if (n == 0U)
    {
        return nb::make_tuple(0, 0);
    }

    int64_t const* const rows = rowsArr.data();
    bool const* const stale = staleArr.data();
    int64_t maxRow = 0;
    size_t staleCount = 0U;
    for (size_t i = 0; i < n; ++i)
    {
        int64_t const row = rows[i];
        if (row < 0 || row >= mirrorSize)
        {
            return fallback;
        }
        if (row > maxRow)
        {
            maxRow = row;
        }
        if (stale[i])
        {
            ++staleCount;
        }
    }
    if (staleCount == 0U)
    {
        std::fill_n(outUploadRows.data(), n, int64_t{-1});
        return nb::make_tuple(0, 0);
    }

    // Sort stale (row, batchIndex) pairs to obtain unique mirror rows in ascending order while
    // retaining each row's earliest stale occurrence without allocating O(mirrorSize) memory.
    std::vector<std::pair<int64_t, size_t>> stalePairs;
    stalePairs.reserve(staleCount);
    for (size_t i = 0; i < n; ++i)
    {
        if (stale[i])
        {
            stalePairs.emplace_back(rows[i], i);
        }
    }
    std::sort(stalePairs.begin(), stalePairs.end());
    std::vector<std::pair<int64_t, size_t>> uniqueRefreshed;
    uniqueRefreshed.reserve(stalePairs.size());
    for (auto const& entry : stalePairs)
    {
        if (uniqueRefreshed.empty() || uniqueRefreshed.back().first != entry.first)
        {
            uniqueRefreshed.push_back(entry);
        }
    }
    size_t const k = uniqueRefreshed.size();

    size_t const numPools = poolsArr.shape(0);
    int64_t const* const pools = poolsArr.data();
    int64_t const hostPools = static_cast<int64_t>(host.shape(0));
    int64_t const hostRows = static_cast<int64_t>(host.shape(1));
    int64_t const kvFactor = static_cast<int64_t>(host.shape(2));
    int64_t const width = static_cast<int64_t>(host.shape(3));
    for (size_t p = 0; p < numPools; ++p)
    {
        if (pools[p] < 0 || pools[p] >= hostPools)
        {
            return fallback;
        }
    }

    int64_t const* const epochs = epochsArr.data();
    int64_t const* const versions = versionsArr.data();
    int64_t const* const live = liveArr.data();
    int64_t words = 0;
    for (size_t j = 0; j < k; ++j)
    {
        int64_t const row = uniqueRefreshed[j].first;
        size_t const index = uniqueRefreshed[j].second;
        int64_t const columns = live[index];
        if (columns < 0 || columns > width || row >= hostRows || !fitsInt32(row) || !fitsInt32(columns))
        {
            return fallback;
        }
        int64_t rowWords = 0;
        if (!checkedMulI64(columns, static_cast<int64_t>(numPools), rowWords) || !checkedAddI64(words, rowWords, words))
        {
            return fallback;
        }
    }
    if (!fitsInt32(words) || (words > 0 && kvFactor <= 0))
    {
        return fallback;
    }
    if (static_cast<int64_t>(outData.shape(0)) < words)
    {
        return nb::make_tuple(-2, words);
    }

    // Reject output buffers aliasing any input buffer read during writing.
    size_t const hostBytes = host.size() * sizeof(int32_t);
    size_t const poolsBytes = numPools * sizeof(int64_t);
    size_t const nI64Bytes = n * sizeof(int64_t);
    size_t const kI64Bytes = k * sizeof(int64_t);
    size_t const metaBytes = k * kMetaStride * sizeof(int32_t);
    size_t const dataBytes = static_cast<size_t>(words) * sizeof(int32_t);
    std::array<std::pair<void const*, size_t>, 6> const inRanges = {{
        {rows, nI64Bytes},
        {epochs, nI64Bytes},
        {versions, nI64Bytes},
        {live, nI64Bytes},
        {pools, poolsBytes},
        {host.data(), hostBytes},
    }};
    std::array<std::pair<void const*, size_t>, 7> const outRanges = {{
        {outUploadRows.data(), nI64Bytes},
        {outRefreshed.data(), kI64Bytes},
        {outEpochs.data(), kI64Bytes},
        {outVersions.data(), kI64Bytes},
        {outLive.data(), kI64Bytes},
        {outMeta.data(), metaBytes},
        {outData.data(), dataBytes},
    }};
    for (size_t oi = 0; oi < outRanges.size(); ++oi)
    {
        for (size_t oj = oi + 1; oj < outRanges.size(); ++oj)
        {
            if (buffersOverlap(outRanges[oi].first, outRanges[oi].second, outRanges[oj].first, outRanges[oj].second))
            {
                return fallback;
            }
        }
        for (auto const& inR : inRanges)
        {
            if (buffersOverlap(outRanges[oi].first, outRanges[oi].second, inR.first, inR.second))
            {
                return fallback;
            }
        }
    }

    int64_t* const uploadRows = outUploadRows.data();
    if (maxRow < kDirectLookupLimit)
    {
        std::array<int64_t, static_cast<size_t>(kDirectLookupLimit)> slot{};
        std::fill_n(slot.data(), static_cast<size_t>(maxRow + 1), int64_t{-1});
        for (size_t j = 0; j < k; ++j)
        {
            slot[static_cast<size_t>(uniqueRefreshed[j].first)] = static_cast<int64_t>(j);
        }
        for (size_t i = 0; i < n; ++i)
        {
            uploadRows[i] = slot[static_cast<size_t>(rows[i])];
        }
    }
    else
    {
        for (size_t i = 0; i < n; ++i)
        {
            int64_t const row = rows[i];
            auto const it = std::lower_bound(uniqueRefreshed.begin(), uniqueRefreshed.end(), row,
                [](std::pair<int64_t, size_t> const& entry, int64_t target) { return entry.first < target; });
            uploadRows[i] = (it != uniqueRefreshed.end() && it->first == row)
                ? static_cast<int64_t>(it - uniqueRefreshed.begin())
                : int64_t{-1};
        }
    }

    int32_t const* const table = host.data();
    int32_t* const data = outData.data();
    int32_t* const meta = outMeta.data();
    int64_t* const refreshedOut = outRefreshed.data();
    int64_t* const epochsOut = outEpochs.data();
    int64_t* const versionsOut = outVersions.data();
    int64_t* const liveOut = outLive.data();
    size_t const rowStride = static_cast<size_t>(kvFactor) * static_cast<size_t>(width);
    size_t const poolStride = static_cast<size_t>(hostRows) * rowStride;
    int64_t offset = 0;
    for (size_t j = 0; j < k; ++j)
    {
        int64_t const row = uniqueRefreshed[j].first;
        size_t const index = uniqueRefreshed[j].second;
        int64_t const columns = live[index];
        refreshedOut[j] = row;
        epochsOut[j] = epochs[index];
        versionsOut[j] = versions[index];
        liveOut[j] = columns;
        meta[kMetaStride * j] = static_cast<int32_t>(row);
        meta[kMetaStride * j + 1U] = static_cast<int32_t>(columns);
        meta[kMetaStride * j + 2U] = static_cast<int32_t>(offset);
        if (columns > 0)
        {
            int64_t at = offset;
            size_t const rowOffset = static_cast<size_t>(row) * rowStride;
            for (size_t p = 0; p < numPools; ++p)
            {
                int32_t const* const source = table + static_cast<size_t>(pools[p]) * poolStride + rowOffset;
                std::memcpy(data + at, source, static_cast<size_t>(columns) * sizeof(int32_t));
                at += columns;
            }
            offset = at;
        }
    }
    return nb::make_tuple(static_cast<int64_t>(k), words);
}

// Compute int32 [k, 5] copy/clear tasks (dstRow, mirrorRow, width, live, uploadIndex) for rows
// whose (epoch, version, live) changed or that must be cleared past the active batch. Returns k,
// or -1 with nothing written when the Python path must decide.
int64_t rowChangesTasks(I64Array recEpochArr, I64Array recVersionArr, I64Array recLiveArr, int64_t count,
    I64Array epochsArr, I64Array versionsArr, I64Array liveArr, I64Array mirrorRowsArr, I64Array uploadRowsArr,
    I32Out outTasks)
{
    size_t const total = recLiveArr.shape(0);
    size_t tasksRequired = 0U;
    if (count < 0 || !checkedMulSize(kTaskStride, total, tasksRequired))
    {
        return -1;
    }
    size_t const c = static_cast<size_t>(count);
    if (c > total || recEpochArr.shape(0) != total || recVersionArr.shape(0) != total || epochsArr.shape(0) != c
        || versionsArr.shape(0) != c || liveArr.shape(0) != c || mirrorRowsArr.shape(0) < c
        || uploadRowsArr.shape(0) < c || outTasks.shape(0) < tasksRequired)
    {
        return -1;
    }
    if (total > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
    {
        return -1;
    }

    int64_t const* const recEpoch = recEpochArr.data();
    int64_t const* const recVersion = recVersionArr.data();
    int64_t const* const recLive = recLiveArr.data();
    int64_t const* const epochs = epochsArr.data();
    int64_t const* const versions = versionsArr.data();
    int64_t const* const live = liveArr.data();
    int64_t const* const mirrorRows = mirrorRowsArr.data();
    int64_t const* const uploadRows = uploadRowsArr.data();

    // Decline atomically before writing if any task is needed while batch arrays are empty, or if
    // outTasks aliases any input array.
    size_t const outTaskBytes = tasksRequired * sizeof(int32_t);
    size_t const totalBytes = total * sizeof(int64_t);
    size_t const cBytes = c * sizeof(int64_t);
    void const* const outTaskPtr = outTasks.data();
    if (buffersOverlap(outTaskPtr, outTaskBytes, recEpoch, totalBytes)
        || buffersOverlap(outTaskPtr, outTaskBytes, recVersion, totalBytes)
        || buffersOverlap(outTaskPtr, outTaskBytes, recLive, totalBytes)
        || buffersOverlap(outTaskPtr, outTaskBytes, epochs, cBytes)
        || buffersOverlap(outTaskPtr, outTaskBytes, versions, cBytes)
        || buffersOverlap(outTaskPtr, outTaskBytes, live, cBytes)
        || buffersOverlap(outTaskPtr, outTaskBytes, mirrorRows, cBytes)
        || buffersOverlap(outTaskPtr, outTaskBytes, uploadRows, cBytes))
    {
        return -1;
    }
    bool const emptyBatchArrays = (c == 0U || mirrorRowsArr.shape(0) == 0U || uploadRowsArr.shape(0) == 0U);
    for (size_t r = 0; r < total; ++r)
    {
        if (r < c)
        {
            bool const changed = recEpoch[r] != epochs[r] || recVersion[r] != versions[r] || recLive[r] != live[r];
            if (!changed)
            {
                continue;
            }
            int64_t const widthVal = std::max(live[r], recLive[r]);
            if (emptyBatchArrays || !fitsInt32(mirrorRows[r]) || !fitsInt32(widthVal) || !fitsInt32(live[r])
                || !fitsInt32(uploadRows[r]))
            {
                return -1;
            }
        }
        else if (recLive[r] > 0)
        {
            if (emptyBatchArrays || !fitsInt32(recLive[r]))
            {
                return -1;
            }
        }
    }

    int32_t* const tasks = outTasks.data();
    int64_t k = 0;
    for (size_t r = 0; r < total; ++r)
    {
        bool const inBatch = r < c;
        bool const changed = inBatch
            ? (recEpoch[r] != epochs[r] || recVersion[r] != versions[r] || recLive[r] != live[r])
            : (recLive[r] > 0);
        if (!changed)
        {
            continue;
        }
        int64_t const newLive = inBatch ? live[r] : int64_t{0};
        int32_t* const task = tasks + static_cast<size_t>(k) * kTaskStride;
        task[0] = static_cast<int32_t>(r);
        task[1] = static_cast<int32_t>(inBatch ? mirrorRows[r] : int64_t{0});
        task[2] = static_cast<int32_t>(std::max(newLive, recLive[r]));
        task[3] = static_cast<int32_t>(newLive);
        task[4] = static_cast<int32_t>(inBatch ? uploadRows[r] : int64_t{-1});
        ++k;
    }
    return k;
}

// Pack the fused page-table launch descriptor buffer (int64 header, reordered int64 table
// descriptors, int32 lanes, tasks, optional uploads and data) at caller-supplied word offsets.
// Validates all section bounds and permutation indices before writing. Returns 1, or 0 on mismatch.
int packLaunch(I32Out out, I64Array header, I64Table tables, I64Array order, I32Table lanes, I32Table tasks,
    nb::handle uploadsObj, nb::handle dataObj, int64_t tablesAt, int64_t lanesAt, int64_t tasksAt, int64_t uploadsAt,
    int64_t dataAt, int64_t words)
{
    if (tablesAt < 0 || lanesAt < 0 || tasksAt < 0 || uploadsAt < 0 || dataAt < 0 || words < 0)
    {
        return 0;
    }
    size_t const wordsU = static_cast<size_t>(words);
    if (out.shape(0) < wordsU)
    {
        return 0;
    }

    size_t const tableCount = tables.shape(0);
    size_t const tableWidth = tableCount > 0U ? tables.shape(1) : 0U;
    size_t const lanesRows = lanes.shape(0);
    size_t const lanesCols = lanesRows > 0U ? lanes.shape(1) : 0U;
    size_t const tasksRows = tasks.shape(0);
    size_t const tasksCols = tasksRows > 0U ? tasks.shape(1) : 0U;

    size_t headerWords = 0U;
    size_t tableElems = 0U;
    size_t tableWords = 0U;
    size_t lanesWords = 0U;
    size_t tasksWords = 0U;
    if (!checkedMulSize(header.shape(0), kWordsPerInt64, headerWords)
        || !checkedMulSize(tableCount, tableWidth, tableElems)
        || !checkedMulSize(tableElems, kWordsPerInt64, tableWords) || !checkedMulSize(lanesRows, lanesCols, lanesWords)
        || !checkedMulSize(tasksRows, tasksCols, tasksWords))
    {
        return 0;
    }

    size_t const tablesAtU = static_cast<size_t>(tablesAt);
    size_t const lanesAtU = static_cast<size_t>(lanesAt);
    size_t const tasksAtU = static_cast<size_t>(tasksAt);
    size_t const uploadsAtU = static_cast<size_t>(uploadsAt);
    size_t const dataAtU = static_cast<size_t>(dataAt);
    if (headerWords != tablesAtU || (order.shape(0) != 0U && order.shape(0) != tableCount))
    {
        return 0;
    }

    I32Table uploads;
    I32Array data;
    size_t uploadsWords = 0U;
    size_t dataWords = 0U;
    bool const hasUploads = !uploadsObj.is_none();
    if (hasUploads)
    {
        if (!nb::try_cast<I32Table>(uploadsObj, uploads, /*convert=*/false)
            || !nb::try_cast<I32Array>(dataObj, data, /*convert=*/false))
        {
            return 0;
        }
        size_t const uploadsRows = uploads.shape(0);
        size_t const uploadsCols = uploadsRows > 0U ? uploads.shape(1) : 0U;
        if (!checkedMulSize(uploadsRows, uploadsCols, uploadsWords))
        {
            return 0;
        }
        dataWords = data.shape(0);
    }
    else if (!dataObj.is_none())
    {
        return 0;
    }

    size_t tablesEnd = 0U;
    size_t lanesEnd = 0U;
    size_t tasksEnd = 0U;
    size_t uploadsEnd = 0U;
    size_t dataEnd = 0U;
    if (!checkedAddSize(tablesAtU, tableWords, tablesEnd) || tablesEnd > lanesAtU
        || !checkedAddSize(lanesAtU, lanesWords, lanesEnd) || lanesEnd > tasksAtU
        || !checkedAddSize(tasksAtU, tasksWords, tasksEnd) || tasksEnd > uploadsAtU
        || !checkedAddSize(uploadsAtU, uploadsWords, uploadsEnd) || uploadsEnd > dataAtU
        || !checkedAddSize(dataAtU, dataWords, dataEnd) || dataEnd > wordsU)
    {
        return 0;
    }

    // Reject output buffer overlapping any input buffer (prevents memcpy UB and read corruption).
    int32_t* const packed = out.data();
    size_t const outBytes = wordsU * sizeof(int32_t);
    if (buffersOverlap(packed, outBytes, header.data(), headerWords * sizeof(int32_t))
        || buffersOverlap(packed, outBytes, tables.data(), tableWords * sizeof(int32_t))
        || buffersOverlap(packed, outBytes, order.data(), order.shape(0) * sizeof(int64_t))
        || buffersOverlap(packed, outBytes, lanes.data(), lanesWords * sizeof(int32_t))
        || buffersOverlap(packed, outBytes, tasks.data(), tasksWords * sizeof(int32_t))
        || (hasUploads
            && (buffersOverlap(packed, outBytes, uploads.data(), uploadsWords * sizeof(int32_t))
                || buffersOverlap(packed, outBytes, data.data(), dataWords * sizeof(int32_t)))))
    {
        return 0;
    }

    bool const hasOrder = order.shape(0) != 0U;
    if (hasOrder)
    {
        int64_t const* const orderData = order.data();
        for (size_t t = 0; t < tableCount; ++t)
        {
            if (orderData[t] < 0 || static_cast<size_t>(orderData[t]) >= tableCount)
            {
                return 0;
            }
        }
    }

    if (headerWords > 0U)
    {
        std::memcpy(packed, header.data(), headerWords * sizeof(int32_t));
    }
    if (tableWords > 0U)
    {
        int32_t* const tableDst = packed + tablesAtU;
        int64_t const* const tableSrc = tables.data();
        size_t const rowBytes = tableWidth * sizeof(int64_t);
        size_t const rowWords = tableWidth * kWordsPerInt64;
        if (hasOrder)
        {
            int64_t const* const orderData = order.data();
            for (size_t t = 0; t < tableCount; ++t)
            {
                size_t const from = static_cast<size_t>(orderData[t]);
                std::memcpy(tableDst + t * rowWords, tableSrc + from * tableWidth, rowBytes);
            }
        }
        else
        {
            std::memcpy(tableDst, tableSrc, tableWords * sizeof(int32_t));
        }
    }
    if (lanesWords > 0U)
    {
        std::memcpy(packed + lanesAtU, lanes.data(), lanesWords * sizeof(int32_t));
    }
    if (tasksWords > 0U)
    {
        std::memcpy(packed + tasksAtU, tasks.data(), tasksWords * sizeof(int32_t));
    }
    if (hasUploads)
    {
        if (uploadsWords > 0U)
        {
            std::memcpy(packed + uploadsAtU, uploads.data(), uploadsWords * sizeof(int32_t));
        }
        if (dataWords > 0U)
        {
            std::memcpy(packed + dataAtU, data.data(), dataWords * sizeof(int32_t));
        }
    }
    return 1;
}

// Populate per-sequence host lengths for TrtllmAttentionMetadata.prepare: prompt[:n],
// kv[:n] = cached + seqLensKv, hostKv[:n] = kv + extra (int32 wrapping), context/generation kv
// sums in outTotals[0..1], and request types (0 for contexts, 1 for generations). Returns
// max(hostKv[:n]), or None with nothing written when any precondition fails.
nb::object hostLengths(nb::handle promptObj, nb::handle cachedObj, I32Array seqLensKv, int64_t numContexts,
    int64_t extra, I32Out outPrompt, I32Out outKv, I32Out outHostKv, I32Out outTotals, I32Out outRequestTypes)
{
    SmallInt64View<kInlineBatchCapacity> prompt;
    SmallInt64View<kInlineBatchCapacity> cached;
    if (!prompt.read(promptObj) || !cached.read(cachedObj))
    {
        return nb::none();
    }
    size_t const n = prompt.size();
    if (n == 0U || cached.size() != n || seqLensKv.shape(0) != n || numContexts < 0
        || static_cast<size_t>(numContexts) > n || outPrompt.shape(0) < n || outKv.shape(0) < n
        || outHostKv.shape(0) < n || outTotals.shape(0) < 2U || outRequestTypes.shape(0) < n || !fitsInt32(extra))
    {
        return nb::none();
    }

    size_t const ctxCount = static_cast<size_t>(numContexts);
    int64_t const* const promptData = prompt.data();
    int64_t const* const cachedData = cached.data();
    int32_t const* const seq = seqLensKv.data();

    int64_t ctxTotal = 0;
    for (size_t i = 0; i < ctxCount; ++i)
    {
        if (!fitsInt32(promptData[i]) || !fitsInt32(cachedData[i]))
        {
            return nb::none();
        }
        ctxTotal += addInt32(cachedData[i], seq[i]);
    }
    int64_t genTotal = 0;
    for (size_t i = ctxCount; i < n; ++i)
    {
        if (!fitsInt32(promptData[i]) || !fitsInt32(cachedData[i]))
        {
            return nb::none();
        }
        genTotal += addInt32(cachedData[i], seq[i]);
    }
    if (!fitsInt32(ctxTotal) || !fitsInt32(genTotal))
    {
        return nb::none();
    }

    int32_t* const promptOut = outPrompt.data();
    int32_t* const kvOut = outKv.data();
    int32_t* const hostKvOut = outHostKv.data();
    int32_t* const typesOut = outRequestTypes.data();
    int32_t* const totalsOut = outTotals.data();
    size_t const nI32Bytes = n * sizeof(int32_t);
    size_t const nI64Bytes = n * sizeof(int64_t);
    size_t const totalsBytes = 2U * sizeof(int32_t);
    std::array<std::pair<void const*, size_t>, 3> const inRanges = {{
        {promptData, nI64Bytes},
        {cachedData, nI64Bytes},
        {seq, nI32Bytes},
    }};
    std::array<std::pair<void const*, size_t>, 5> const outRanges = {{
        {promptOut, nI32Bytes},
        {kvOut, nI32Bytes},
        {hostKvOut, nI32Bytes},
        {typesOut, nI32Bytes},
        {totalsOut, totalsBytes},
    }};
    for (size_t oi = 0; oi < outRanges.size(); ++oi)
    {
        for (size_t oj = oi + 1; oj < outRanges.size(); ++oj)
        {
            if (buffersOverlap(outRanges[oi].first, outRanges[oi].second, outRanges[oj].first, outRanges[oj].second))
            {
                return nb::none();
            }
        }
        for (auto const& inR : inRanges)
        {
            if (buffersOverlap(outRanges[oi].first, outRanges[oi].second, inR.first, inR.second))
            {
                return nb::none();
            }
        }
    }
    int32_t maxHostKv = std::numeric_limits<int32_t>::min();
    for (size_t i = 0; i < ctxCount; ++i)
    {
        int32_t const kv = addInt32(cachedData[i], seq[i]);
        int32_t const hostKv = addInt32(kv, extra);
        promptOut[i] = static_cast<int32_t>(promptData[i]);
        kvOut[i] = kv;
        hostKvOut[i] = hostKv;
        typesOut[i] = 0;
        maxHostKv = std::max(maxHostKv, hostKv);
    }
    for (size_t i = ctxCount; i < n; ++i)
    {
        int32_t const kv = addInt32(cachedData[i], seq[i]);
        int32_t const hostKv = addInt32(kv, extra);
        promptOut[i] = static_cast<int32_t>(promptData[i]);
        kvOut[i] = kv;
        hostKvOut[i] = hostKv;
        typesOut[i] = 1;
        maxHostKv = std::max(maxHostKv, hostKv);
    }
    outTotals.data()[0] = static_cast<int32_t>(ctxTotal);
    outTotals.data()[1] = static_cast<int32_t>(genTotal);
    return nb::int_(maxHostKv);
}

// Write unseeded Philox offsets for one batch into the host mirror of joint request/per-row offset
// storage: mirror[i] = base + (step + i) * window, and per-row offsets starting at mirror[rows]
// advance by span within each request. Uses int64 two's-complement wraparound matching NumPy.
// Returns rows + totalRows, or None with nothing written on invalid inputs.
nb::object rngOffsets(
    nb::handle numTokensObj, I64Out mirror, int64_t rows, int64_t base, int64_t step, int64_t window, int64_t span)
{
    SmallInt64View<kInlineBatchCapacity> counts;
    if (!counts.read(numTokensObj) || rows < 0)
    {
        return nb::none();
    }
    size_t const n = counts.size();
    size_t const size = mirror.shape(0);
    size_t const rowsU = static_cast<size_t>(rows);
    if (n > rowsU || rowsU > size)
    {
        return nb::none();
    }
    size_t total = 0U;
    size_t const remainingCap = size - rowsU;
    int64_t const* const countData = counts.data();
    for (size_t i = 0; i < n; ++i)
    {
        int64_t const count = countData[i];
        if (count < 0 || static_cast<uint64_t>(count) > remainingCap - total)
        {
            return nb::none();
        }
        total += static_cast<size_t>(count);
    }
    if (n == 0U)
    {
        return nb::int_(rows);
    }

    int64_t* const out = mirror.data();
    if (buffersOverlap(countData, n * sizeof(int64_t), out, (rowsU + total) * sizeof(int64_t)))
    {
        return nb::none();
    }
    int64_t* flat = out + rowsU;
    uint64_t const baseU = static_cast<uint64_t>(base);
    uint64_t const stepU = static_cast<uint64_t>(step);
    uint64_t const windowU = static_cast<uint64_t>(window);
    uint64_t const spanU = static_cast<uint64_t>(span);
    for (size_t i = 0; i < n; ++i)
    {
        uint64_t const offset = baseU + (stepU + static_cast<uint64_t>(i)) * windowU;
        out[i] = static_cast<int64_t>(offset);
        int64_t const count = countData[i];
        uint64_t rowOffset = offset;
        for (int64_t r = 0; r < count; ++r)
        {
            *flat++ = static_cast<int64_t>(rowOffset);
            rowOffset += spanU;
        }
    }
    return nb::int_(rows + static_cast<int64_t>(total));
}

// Per-4-row-block KV split estimator for packed prefill MQA logits launches distributed round-robin
// across numSms SMs. Returns (busiestSmSplits, totalSplits) as Python integers, or None when any
// input is invalid or out of safe arithmetic range.
nb::object logitsBlockSplits(
    nb::handle rowsObj, nb::handle positionsObj, nb::handle widthsObj, int64_t ratio, int64_t numSms)
{
    SmallInt64View<kInlineSmallCapacity> rows;
    SmallInt64View<kInlineSmallCapacity> positions;
    SmallInt64View<kInlineSmallCapacity> widths;
    if (!rows.read(rowsObj) || !positions.read(positionsObj) || !widths.read(widthsObj))
    {
        return nb::none();
    }
    size_t const n = rows.size();
    if (n == 0U || positions.size() != n || widths.size() != n || ratio <= 0 || numSms <= 0 || numSms > kMaxNumSms)
    {
        return nb::none();
    }

    std::array<int64_t, kInlineSmallCapacity> rowStartsInline{};
    std::array<int64_t, kInlineSmallCapacity> keyOffsetsInline{};
    std::vector<int64_t> rowStartsHeap;
    std::vector<int64_t> keyOffsetsHeap;
    int64_t* rowStarts = rowStartsInline.data();
    int64_t* keyOffsets = keyOffsetsInline.data();
    if (n > kInlineSmallCapacity)
    {
        rowStartsHeap.resize(n);
        keyOffsetsHeap.resize(n);
        rowStarts = rowStartsHeap.data();
        keyOffsets = keyOffsetsHeap.data();
    }

    int64_t count = 0;
    int64_t keys = 0;
    for (size_t i = 0; i < n; ++i)
    {
        int64_t const r = rows[i];
        int64_t const pos = positions[i];
        int64_t const w = widths[i];
        if (r < 0 || r > kCoordinateLimit - count || pos < -kCoordinateLimit || pos > kCoordinateLimit
            || w < -kCoordinateLimit || w > kCoordinateLimit)
        {
            return nb::none();
        }
        rowStarts[i] = count;
        keyOffsets[i] = keys;
        count += r;
        keys += w;
        if (keys < -kCoordinateLimit || keys > kCoordinateLimit)
        {
            return nb::none();
        }
    }
    if (count <= 0)
    {
        return nb::none();
    }

    int64_t const nblocks = (count + kLogitsBlockRows - 1) / kLogitsBlockRows;
    size_t const numSmsU = static_cast<size_t>(numSms);
    size_t const activeSms = std::min(numSmsU, static_cast<size_t>(nblocks));
    std::array<int64_t, kInlineSmCapacity> perSmInline{};
    std::vector<int64_t> perSmHeap;
    int64_t* perSm = perSmInline.data();
    if (activeSms > kInlineSmCapacity)
    {
        perSmHeap.assign(activeSms, 0);
        perSm = perSmHeap.data();
    }
    else
    {
        std::fill_n(perSm, activeSms, int64_t{0});
    }

    int64_t total = 0;
    size_t firstPiece = 0U;
    size_t lastPiece = 0U;
    size_t sm = 0U;
    for (int64_t b = 0; b < nblocks; ++b)
    {
        int64_t const first = b * kLogitsBlockRows;
        int64_t const last = std::min(first + kLogitsBlockRows - 1, count - 1);
        int64_t begin = 0;
        int64_t end = 0;
        if (n == 1U)
        {
            end = std::min(widths[0], floorDivPos(positions[0] + last + 1, ratio));
        }
        else
        {
            while (firstPiece + 1U < n && rowStarts[firstPiece + 1U] <= first)
            {
                ++firstPiece;
            }
            if (lastPiece < firstPiece)
            {
                lastPiece = firstPiece;
            }
            while (lastPiece + 1U < n && rowStarts[lastPiece + 1U] <= last)
            {
                ++lastPiece;
            }
            begin = floorDivPos(keyOffsets[firstPiece], kKeyAlign) * kKeyAlign;
            int64_t const visibleLast = floorDivPos(positions[lastPiece] + (last - rowStarts[lastPiece]) + 1, ratio);
            end = keyOffsets[lastPiece] + std::min(widths[lastPiece], visibleLast);
        }
        int64_t const splits = end > begin ? (end - begin + kLogitsSplitKeys - 1) / kLogitsSplitKeys : int64_t{0};
        if (!checkedAddI64(perSm[sm], splits, perSm[sm]) || !checkedAddI64(total, splits, total))
        {
            return nb::none();
        }
        if (++sm == numSmsU)
        {
            sm = 0U;
        }
    }

    int64_t busiest = 0;
    for (size_t s = 0; s < activeSms; ++s)
    {
        busiest = std::max(busiest, perSm[s]);
    }
    return nb::make_tuple(nb::int_(busiest), nb::int_(total));
}

// Verify that every page in intervals [begin[i], begin[i] + counts[i]) for batch rows rowIds[i] is
// mapped in every pool of hostPools (either in host[pool, batchRows[row], 0, col] != bad with
// col < limit, or within the optional SWA scratch range scratch[scratchPools[k], row]). Returns 1
// when every page is mapped, or 0 when any page is unmapped or the Python path must decide.
int intervalsMapped(HostTable host, nb::handle hostPoolsObj, nb::handle scratchPoolsObj, nb::handle batchRowsObj,
    nb::handle rowIdsObj, nb::handle beginObj, nb::handle countsObj, int64_t limit, int64_t bad, nb::handle scratchObj)
{
    SmallInt64View<kInlineSmallCapacity> hostPools, scratchPools, batchRows, rowIds, begin, counts;
    if (!hostPools.read(hostPoolsObj) || !scratchPools.read(scratchPoolsObj) || !batchRows.read(batchRowsObj)
        || !rowIds.read(rowIdsObj) || !begin.read(beginObj) || !counts.read(countsObj))
    {
        return 0;
    }
    size_t const n = rowIds.size();
    if (begin.size() != n || counts.size() != n || scratchPools.size() != hostPools.size())
    {
        return 0;
    }
    ScratchRanges scratch;
    bool const hasScratch = !scratchObj.is_none();
    if (hasScratch
        && (!nb::try_cast<ScratchRanges>(scratchObj, scratch, /*convert=*/false)
            || scratch.shape(2) != kScratchRangeWidth))
    {
        return 0;
    }

    bool any = false;
    for (size_t i = 0; i < n; ++i)
    {
        if (counts[i] < 0)
        {
            return 0;
        }
        any = any || counts[i] > 0;
    }
    if (!any)
    {
        return 1;
    }
    // Host table layout: [numPools, capacity * maxBeamWidth, kvFactor, maxBlocksPerSeq].
    int64_t const pools = static_cast<int64_t>(host.shape(0));
    int64_t const rows = static_cast<int64_t>(host.shape(1));
    int64_t const kvFactor = static_cast<int64_t>(host.shape(2));
    int64_t const columns = static_cast<int64_t>(host.shape(3));
    int64_t const effectiveLimit = std::min(limit, columns);
    if (effectiveLimit <= 0 || kvFactor <= 0)
    {
        return 0;
    }

    int32_t const* const data = host.data();
    size_t const rowStride = static_cast<size_t>(kvFactor) * static_cast<size_t>(columns);
    size_t const poolStride = static_cast<size_t>(rows) * rowStride;
    int64_t const scratchPoolsCount = hasScratch ? static_cast<int64_t>(scratch.shape(0)) : 0;
    int64_t const scratchRowsCount = hasScratch ? static_cast<int64_t>(scratch.shape(1)) : 0;
    int32_t const* const scratchData = hasScratch ? scratch.data() : nullptr;

    for (size_t k = 0; k < hostPools.size(); ++k)
    {
        int64_t const pool = hostPools[k];
        int64_t const scratchPool = scratchPools[k];
        if (pool < 0 || pool >= pools || (hasScratch && (scratchPool < 0 || scratchPool >= scratchPoolsCount)))
        {
            return 0;
        }
        int32_t const* const poolBase = data + static_cast<size_t>(pool) * poolStride;
        int32_t const* const scratchPoolBase = hasScratch ? scratchData
                + static_cast<size_t>(scratchPool) * static_cast<size_t>(scratchRowsCount) * kScratchRangeWidth
                                                          : nullptr;
        for (size_t i = 0; i < n; ++i)
        {
            if (counts[i] == 0)
            {
                continue;
            }
            int64_t const row = rowIds[i];
            if (row < 0 || static_cast<size_t>(row) >= batchRows.size())
            {
                return 0;
            }
            int64_t const hostRow = batchRows[static_cast<size_t>(row)];
            int64_t const colBegin = begin[i];
            int64_t colEnd = 0;
            if (hostRow < 0 || hostRow >= rows || colBegin < 0 || !checkedAddI64(colBegin, counts[i], colEnd))
            {
                return 0;
            }

            int64_t scratchBegin = 0;
            int64_t scratchEnd = 0;
            bool rowHasScratch = false;
            if (hasScratch)
            {
                if (row >= scratchRowsCount)
                {
                    return 0;
                }
                int32_t const* const range = scratchPoolBase + static_cast<size_t>(row) * kScratchRangeWidth;
                scratchBegin = static_cast<int64_t>(range[0]);
                scratchEnd = static_cast<int64_t>(range[1]);
                rowHasScratch = scratchBegin < scratchEnd;
            }

            int32_t const* const page = poolBase + static_cast<size_t>(hostRow) * rowStride;
            if (!hostPageRangeMapped(
                    page, colBegin, colEnd, effectiveLimit, bad, rowHasScratch, scratchBegin, scratchEnd))
            {
                return 0;
            }
        }
    }
    return 1;
}

} // namespace

void initBindings(nb::module_& m)
{
    // Typed nb::ndarray parameters use noconvert() so mismatched dtypes or non-contiguous layouts
    // raise TypeError (caught by Python wrappers) instead of silently copying. Sequence parameters
    // typed as nb::handle accept Python sequences or contiguous int32/int64 arrays via SmallInt64View.
    m.def("page_check", &pageCheck, nb::arg("starts"), nb::arg("lengths"), nb::arg("floors"), nb::arg("allocated"),
        nb::arg("owner_starts"), nb::arg("owner_ends"), nb::arg("ratios").noconvert(),
        nb::arg("group_pools").noconvert(), nb::arg("group_of").noconvert(), nb::arg("batch_rows"),
        nb::arg("host").noconvert(), nb::arg("page_count"), nb::arg("block"), nb::arg("bad"));
    m.def("mirror_uploads", &mirrorUploads, nb::arg("rows").noconvert(), nb::arg("epochs").noconvert(),
        nb::arg("versions").noconvert(), nb::arg("live").noconvert(), nb::arg("stale").noconvert(),
        nb::arg("mirror_size"), nb::arg("pools").noconvert(), nb::arg("host").noconvert(),
        nb::arg("out_upload_rows").noconvert(), nb::arg("out_refreshed").noconvert(), nb::arg("out_epochs").noconvert(),
        nb::arg("out_versions").noconvert(), nb::arg("out_live").noconvert(), nb::arg("out_meta").noconvert(),
        nb::arg("out_data").noconvert());
    m.def("row_changes_tasks", &rowChangesTasks, nb::arg("record_epoch").noconvert(),
        nb::arg("record_version").noconvert(), nb::arg("record_live").noconvert(), nb::arg("count"),
        nb::arg("epochs").noconvert(), nb::arg("versions").noconvert(), nb::arg("live").noconvert(),
        nb::arg("mirror_rows").noconvert(), nb::arg("upload_rows").noconvert(), nb::arg("out_tasks").noconvert());
    m.def("pack_launch", &packLaunch, nb::arg("out").noconvert(), nb::arg("header").noconvert(),
        nb::arg("tables").noconvert(), nb::arg("order").noconvert(), nb::arg("lanes").noconvert(),
        nb::arg("tasks").noconvert(), nb::arg("uploads").none(), nb::arg("data").none(), nb::arg("tables_at"),
        nb::arg("lanes_at"), nb::arg("tasks_at"), nb::arg("uploads_at"), nb::arg("data_at"), nb::arg("words"));
    m.def("host_lengths", &hostLengths, nb::arg("prompt_lens"), nb::arg("cached"), nb::arg("seq_lens_kv").noconvert(),
        nb::arg("num_contexts"), nb::arg("extra"), nb::arg("out_prompt").noconvert(), nb::arg("out_kv").noconvert(),
        nb::arg("out_host_kv").noconvert(), nb::arg("out_totals").noconvert(),
        nb::arg("out_request_types").noconvert());
    m.def("rng_offsets", &rngOffsets, nb::arg("num_tokens"), nb::arg("mirror").noconvert(), nb::arg("rows"),
        nb::arg("base"), nb::arg("step"), nb::arg("window"), nb::arg("span"));
    m.def("logits_block_splits", &logitsBlockSplits, nb::arg("rows"), nb::arg("positions"), nb::arg("widths"),
        nb::arg("ratio"), nb::arg("num_sms"));
    m.def("intervals_mapped", &intervalsMapped, nb::arg("host").noconvert(), nb::arg("host_pools"),
        nb::arg("scratch_pools"), nb::arg("batch_rows"), nb::arg("row_ids"), nb::arg("begin"), nb::arg("counts"),
        nb::arg("limit"), nb::arg("bad"), nb::arg("scratch").none());
}

} // namespace tensorrt_llm::nanobind::csa2_host_prep
