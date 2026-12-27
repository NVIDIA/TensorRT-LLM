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

// Native host helpers for CSA2 page tables, context plans and forward metadata.
//
// Helpers decline unsupported inputs so the caller can use the Python implementation.
// Release the GIL only around loops that access native storage with live owners.

#include "tensorrt_llm/nanobind/csa2HostPrep/csa2HostPrep.h"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <Python.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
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
constexpr int64_t kCompressorStateRatio = 2;
constexpr size_t kScratchRangeWidth = 2U;
constexpr size_t kPageScanChunk = 64U;

using I64Array = nb::ndarray<int64_t const, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I32Array = nb::ndarray<int32_t const, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I32Out = nb::ndarray<int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using U64Array = nb::ndarray<uint64_t const, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using BoolOut = nb::ndarray<bool, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using ScratchRanges = nb::ndarray<int32_t const, nb::ndim<3>, nb::c_contig, nb::device::cpu>;
using HostTable = nb::ndarray<int32_t const, nb::ndim<4>, nb::c_contig, nb::device::cpu>;
using I64Matrix = nb::ndarray<int64_t const, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

template <typename T>
bool isAligned(T const* data)
{
    return reinterpret_cast<uintptr_t>(data) % alignof(T) == 0;
}

nb::ndarray<nb::numpy, int64_t, nb::ndim<2>, nb::c_contig> makeI64Matrix(size_t rows, size_t columns)
{
    auto data = std::make_unique_for_overwrite<int64_t[]>(rows * columns);
    auto* const ptr = data.get();
    nb::capsule const owner(ptr, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
    data.release();
    return {ptr, {rows, columns}, owner};
}

inline bool checkedAddI64(int64_t a, int64_t b, int64_t& out)
{
    return !__builtin_add_overflow(a, b, &out);
}

inline bool checkedSubI64(int64_t a, int64_t b, int64_t& out)
{
    return !__builtin_sub_overflow(a, b, &out);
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

//! Python integer floor division. The caller excludes zero and INT64_MIN / -1.
constexpr int64_t pyFloorDiv(int64_t numerator, int64_t denominator)
{
    auto const remainder = numerator % denominator;
    return numerator / denominator - (remainder != 0 && (remainder < 0) != (denominator < 0));
}

//! Keep the page checks in sync with CSA2TrtllmMetadata._steady_pages_moved.
//! Return 1 for a steady batch, 0 for a discontinuity, or -1 to defer to NumPy.
//! Only the caller-owned moved array is written, and only a return of 1 publishes it.
int decodePageChanges(I64Array starts, I64Array capacities, I64Array lengths, U64Array versions, I64Array oldStarts,
    I64Array oldCapacities, U64Array oldVersions, I64Array rows, int64_t block, int64_t window, int64_t maxSeqLen,
    BoolOut moved)
{
    auto const count = starts.shape(0);
    bool const remapped = rows.shape(0) != 0;
    if (block == 0 || window < 0 || maxSeqLen <= 0 || lengths.shape(0) != count || capacities.shape(0) != count
        || versions.shape(0) != count || oldStarts.shape(0) != count || oldCapacities.shape(0) != count
        || oldVersions.shape(0) != count || moved.shape(0) != count || (remapped && rows.shape(0) != count))
    {
        return -1;
    }
    auto const validInput = [&](auto const& input)
    { return isAligned(input.data()) && !buffersOverlap(input.data(), input.nbytes(), moved.data(), moved.nbytes()); };
    if (!validInput(starts) || !validInput(capacities) || !validInput(lengths) || !validInput(versions)
        || !validInput(oldStarts) || !validInput(oldCapacities) || !validInput(oldVersions) || !validInput(rows))
    {
        return -1;
    }

    nb::gil_scoped_release release;
    // Valid endpoints lie in [-1, maxSeqLen). With a nonnegative window, only
    // shifting by INT64_MAX from -1 could produce INT64_MIN.
    if (block == -1 && window == std::numeric_limits<int64_t>::max())
    {
        return -1;
    }
    auto const unsignedBlock = static_cast<uint64_t>(block);
    bool const powerOfTwo = block > 0 && std::has_single_bit(unsignedBlock);
    auto const shift = std::countr_zero(unsignedBlock);
    auto const page = [=](int64_t position) { return powerOfTwo ? position >> shift : pyFloorDiv(position, block); };
    for (size_t index = 0; index < count; ++index)
    {
        auto const start = starts(index);
        auto const length = lengths(index);
        auto const capacity = capacities(index);
        if (start < 0 || length < 0 || start > maxSeqLen || length > maxSeqLen - start || capacity < 0
            || capacity > maxSeqLen)
        {
            return -1;
        }
        int64_t const oldRow = remapped ? rows(index) : static_cast<int64_t>(index);
        if (oldRow == -1)
        {
            moved(index) = true;
            continue;
        }
        if (oldRow < 0 || static_cast<uint64_t>(oldRow) >= count)
        {
            return -1;
        }
        auto const oldStart = oldStarts(oldRow);
        auto const oldCapacity = oldCapacities(oldRow);
        if (oldStart < 0 || oldStart > maxSeqLen || oldCapacity < 0 || oldCapacity > maxSeqLen)
        {
            return -1;
        }
        auto const advance = start - oldStart;
        if (advance < 0 || advance > length)
        {
            return 0;
        }
        auto const last = start + length - 1;
        auto const oldLast = last - advance;
        moved(index) = versions(index) != oldVersions(oldRow) || page(last) != page(oldLast)
            || page(last - window) != page(oldLast - window) || page(capacity - 1) != page(oldCapacity - 1);
    }
    return 1;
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

// One-gather equivalent of CSA2 step-page checks (SWA write pages, GLOBAL output groups per
// compression ratio, ratio-2 compressor state rows, and host page-table lookups without SWA
// scratch ranges). Mirrors CSA2TrtllmMetadata._swa_write_intervals and _check_owner_pages
// (keep interval/clipping/floor/compressor-state rules in lockstep). Returns 1 when every page of
// every group's per-row interval is mapped, or 0 when any page is unmapped or Python must decide.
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
    totalsOut[0] = static_cast<int32_t>(ctxTotal);
    totalsOut[1] = static_cast<int32_t>(genTotal);
    return nb::int_(maxHostKv);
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

// Pack [first query rows | SWA offsets | main offsets] for the SWA-only plan and each owner.
nb::object sharedTables(I64Array lengths, I64Matrix counts, int64_t window)
{
    size_t const requests = lengths.shape(0);
    size_t const owners = counts.shape(0);
    if (counts.shape(1) != requests || window <= 0 || !isAligned(lengths.data()) || !isAligned(counts.data())
        || requests > (std::numeric_limits<size_t>::max() - 2) / 3)
    {
        return nb::none();
    }
    size_t const columns = 3 * requests + 2;
    if (owners >= std::numeric_limits<size_t>::max() / sizeof(int64_t) / columns)
    {
        return nb::none();
    }

    auto packed = makeI64Matrix(owners + 1, columns);
    int64_t* const first = packed.data();
    int64_t* const swa = first + requests;
    int64_t* const main = swa + requests + 1;
    std::vector<int64_t> totals(owners + 1, 0);
    bool const valid = [&]
    {
        nb::gil_scoped_release release;
        int64_t queries = 0;
        swa[0] = 1;
        for (size_t i = 0; i < requests; ++i)
        {
            int64_t const length = lengths(i);
            first[i] = length == 0 ? 0 : queries;
            swa[i + 1] = swa[i];
            int64_t span;
            if (length < 0 || !checkedAddI64(queries, length, queries)
                || (length != 0
                    && (!checkedAddI64(length, window - 1, span) || !checkedAddI64(swa[i], span, swa[i + 1]))))
            {
                return false;
            }
        }
        int64_t const swaEnd = swa[requests];
        std::fill_n(main, requests + 1, swaEnd);
        for (size_t owner = 0; owner < owners; ++owner)
        {
            int64_t* const row = first + (owner + 1) * columns;
            std::copy_n(first, 2 * requests + 1, row);
            int64_t* const offsets = row + 2 * requests + 1;
            offsets[0] = swaEnd;
            for (size_t i = 0; i < requests; ++i)
            {
                int64_t const count = lengths(i) == 0 ? 0 : counts(owner, i);
                if (count < 0 || !checkedAddI64(offsets[i], count, offsets[i + 1]))
                {
                    return false;
                }
            }
            totals[owner + 1] = offsets[requests] - swaEnd;
        }
        return true;
    }();
    if (!valid)
    {
        return nb::none();
    }
    nb::list mainRows;
    for (int64_t const total : totals)
    {
        mainRows.append(nb::int_(total));
    }
    return nb::make_tuple(packed, swa[requests] - 1, mainRows);
}

nb::object batchLastPages(HostTable host, I32Array hostPoolOf, I32Array pools, I32Array rows, I64Array inverse,
    int64_t width, int32_t bad, nb::handle scratchObj)
{
    size_t const count = rows.shape(0);
    size_t const poolCount = pools.shape(0);
    size_t const specs = inverse.shape(0);
    if (width <= 0 || host.shape(2) == 0 || host.shape(3) == 0 || !isAligned(host.data())
        || !isAligned(hostPoolOf.data()) || !isAligned(pools.data()) || !isAligned(rows.data())
        || !isAligned(inverse.data())
        || (count != 0 && std::max(poolCount, specs) > std::numeric_limits<size_t>::max() / sizeof(int64_t) / count))
    {
        return nb::none();
    }
    ScratchRanges scratch;
    bool const hasScratch = !scratchObj.is_none();
    if (hasScratch
        && (!nb::try_cast<ScratchRanges>(scratchObj, scratch, /*convert=*/false)
            || scratch.shape(2) != kScratchRangeWidth || scratch.shape(1) < count || !isAligned(scratch.data())))
    {
        return nb::none();
    }
    // Snapshot the indices used for pointer arithmetic before releasing the GIL.
    std::vector<std::pair<size_t, size_t>> poolIds;
    poolIds.reserve(poolCount);
    for (size_t i = 0; i < poolCount; ++i)
    {
        int32_t const pool = pools(i);
        if (pool < 0 || static_cast<size_t>(pool) >= hostPoolOf.shape(0)
            || (hasScratch && static_cast<size_t>(pool) >= scratch.shape(0)))
        {
            return nb::none();
        }
        int32_t const hostPool = hostPoolOf(pool);
        if (hostPool < 0 || static_cast<size_t>(hostPool) >= host.shape(0))
        {
            return nb::none();
        }
        poolIds.emplace_back(pool, hostPool);
    }
    std::vector<size_t> specToPool;
    specToPool.reserve(specs);
    for (size_t i = 0; i < specs; ++i)
    {
        int64_t const pool = inverse(i);
        if (pool < 0 || static_cast<size_t>(pool) >= poolCount)
        {
            return nb::none();
        }
        specToPool.push_back(static_cast<size_t>(pool));
    }
    std::vector<size_t> rowIds;
    rowIds.reserve(count);
    for (size_t i = 0; i < count; ++i)
    {
        int32_t const row = rows(i);
        if (row < 0 || static_cast<size_t>(row) >= host.shape(1))
        {
            return nb::none();
        }
        rowIds.push_back(static_cast<size_t>(row));
    }

    auto last = makeI64Matrix(specs, count);
    size_t const limit = std::min(static_cast<size_t>(width), host.shape(3));
    size_t const rowStride = host.shape(2) * host.shape(3);
    size_t const poolStride = host.shape(1) * rowStride;
    int32_t const* const table = host.data();
    if (count != 0 && specs != 0)
    {
        auto unique = std::make_unique_for_overwrite<int64_t[]>(poolCount * count);
        std::array<int32_t, kPageScanChunk> unmapped;
        unmapped.fill(bad);
        nb::gil_scoped_release release;
        for (size_t p = 0; p < poolCount; ++p)
        {
            auto const& [pool, hostPool] = poolIds[p];
            for (size_t row = 0; row < count; ++row)
            {
                size_t scratchLast = 0;
                if (hasScratch)
                {
                    int64_t const begin = scratch(pool, row, 0);
                    int64_t const end = scratch(pool, row, 1);
                    if (begin < end && begin < width)
                    {
                        scratchLast = static_cast<size_t>(std::max<int64_t>(0, std::min(end, width)));
                    }
                }
                int32_t const* const page = table + hostPool * poolStride + rowIds[row] * rowStride;
                size_t column = limit;
                if (column > scratchLast && page[column - 1] == bad)
                {
                    --column;
                    // Skip runs of unmapped pages in bulk before searching the final chunk.
                    while (column - scratchLast >= unmapped.size()
                        && std::equal(unmapped.begin(), unmapped.end(), page + column - unmapped.size()))
                    {
                        column -= unmapped.size();
                    }
                    while (column > scratchLast && page[column - 1] == bad)
                    {
                        --column;
                    }
                }
                unique[p * count + row] = std::max(column, scratchLast);
            }
        }
        for (size_t spec = 0; spec < specs; ++spec)
        {
            std::copy_n(unique.get() + specToPool[spec] * count, count, last.data() + spec * count);
        }
    }
    return last.cast();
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
    m.def("host_lengths", &hostLengths, nb::arg("prompt_lens"), nb::arg("cached"), nb::arg("seq_lens_kv").noconvert(),
        nb::arg("num_contexts"), nb::arg("extra"), nb::arg("out_prompt").noconvert(), nb::arg("out_kv").noconvert(),
        nb::arg("out_host_kv").noconvert(), nb::arg("out_totals").noconvert(),
        nb::arg("out_request_types").noconvert());
    m.def("intervals_mapped", &intervalsMapped, nb::arg("host").noconvert(), nb::arg("host_pools"),
        nb::arg("scratch_pools"), nb::arg("batch_rows"), nb::arg("row_ids"), nb::arg("begin"), nb::arg("counts"),
        nb::arg("limit"), nb::arg("bad"), nb::arg("scratch").none());
    m.def("shared_tables", &sharedTables, nb::arg("lengths").noconvert(), nb::arg("counts").noconvert(),
        nb::arg("window"));
    m.def("batch_last_pages", &batchLastPages, nb::arg("host").noconvert(), nb::arg("host_pool_of").noconvert(),
        nb::arg("pools").noconvert(), nb::arg("rows").noconvert(), nb::arg("inverse").noconvert(), nb::arg("width"),
        nb::arg("bad"), nb::arg("scratch").none());
    m.def("decode_page_changes", &decodePageChanges, nb::arg("starts").noconvert(), nb::arg("capacities").noconvert(),
        nb::arg("lengths").noconvert(), nb::arg("versions").noconvert(), nb::arg("old_starts").noconvert(),
        nb::arg("old_capacities").noconvert(), nb::arg("old_versions").noconvert(), nb::arg("rows").noconvert(),
        nb::arg("block"), nb::arg("window"), nb::arg("max_seq_len"), nb::arg("moved").noconvert());
}

} // namespace tensorrt_llm::nanobind::csa2_host_prep
