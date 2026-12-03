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

// Native host loops for the one-model speculative sampler.
//
// All helpers operate with the GIL held and use CPython C-API calls wrapped in C++17 RAII
// handles to match Python semantics identically while eliminating per-request interpreter
// overhead. Direct instance __dict__ reads/writes are enabled only for "plain" types verified
// once per CPython type version tag (default attribute accessors, instance __dict__, and no
// class attribute/descriptor/slot shadowing any tracked field across the MRO).

#include "tensorrt_llm/nanobind/specHost/specHost.h"

#include <Python.h>
#include <nanobind/nanobind.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

namespace nb = nanobind;

namespace tensorrt_llm::nanobind::spec_host
{
namespace
{

#if defined(__GNUC__) || defined(__clang__)
#define TRTLLM_ALWAYS_INLINE __attribute__((always_inline)) inline
#else
#define TRTLLM_ALWAYS_INLINE inline
#endif

constexpr int kSpecHostAbiVersion = 4;
constexpr char const* kSpecHostAbiTag = "trtllm-spec-host-abi4";
constexpr int kPlainCacheSize = 16;
constexpr int64_t kSafeAddBound = int64_t{1} << 60;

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

    void reset(PyObject* ptr = nullptr) noexcept
    {
        Py_XDECREF(mPtr);
        mPtr = ptr;
    }

    explicit operator bool() const noexcept
    {
        return mPtr != nullptr;
    }

private:
    PyObject* mPtr{nullptr};
};

[[noreturn]] void throwPythonError()
{
    if (!PyErr_Occurred())
    {
        PyErr_SetString(PyExc_RuntimeError, "spec_host: unexpected CPython API failure");
    }
    throw nb::python_error();
}

enum FieldIndex : size_t
{
    kFieldSeqSlot = 0,
    kFieldMaxNewTokens,
    kFieldOrigPromptLen,
    kFieldStopWordsList,
    kFieldEndId,
    kFieldNumAccepted,
    kFieldRewindLen,
    kFieldDraftTokens,
    kFieldDecodingIter,
    kFieldNumVerified,
    kFieldTotalDraft,
    kFieldTotalAccepted,
    kFieldPerPosDrafted,
    kFieldPerPosAccepted,
    kFieldCount,
};

enum ScanFieldIndex : size_t
{
    kScanSeqSlot = 0,
    kScanDraftTokens,
    kScanEffectiveLen,
    kScanVerifyLen,
    kScanReturnContextLogits,
    kScanReturnGenerationLogits,
    kScanAdditionalOutputs,
    kScanFieldCount,
};

struct InternedNames
{
    PyObject* state{nullptr};
    PyObject* getNumTokens{nullptr};
    PyObject* addNewToken{nullptr};
    PyObject* finishBy{nullptr};
    PyObject* pyDraftTokensEffectiveLen{nullptr};
    PyObject* pyVerifyLen{nullptr};
    PyObject* pyReturnContextLogits{nullptr};
    PyObject* pyReturnGenerationLogits{nullptr};
    PyObject* pyAdditionalOutputs{nullptr};
    std::array<PyObject*, kFieldCount> field{};
    std::array<PyObject*, kScanFieldCount> scanField{};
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

        state = intern("state");
        getNumTokens = intern("get_num_tokens");
        addNewToken = intern("add_new_token");
        finishBy = intern("finish_by");
        pyDraftTokensEffectiveLen = intern("py_draft_tokens_effective_len");
        pyVerifyLen = intern("py_verify_len");
        pyReturnContextLogits = intern("py_return_context_logits");
        pyReturnGenerationLogits = intern("py_return_generation_logits");
        pyAdditionalOutputs = intern("py_additional_outputs");

        constexpr std::array<char const*, kFieldCount> kFieldNames = {
            "py_seq_slot",
            "py_max_new_tokens",
            "py_orig_prompt_len",
            "py_stop_words_list",
            "py_end_id",
            "py_num_accepted_draft_tokens",
            "py_rewind_len",
            "py_draft_tokens",
            "py_decoding_iter",
            "py_num_draft_tokens_verified",
            "py_total_draft_tokens",
            "py_total_accepted_draft_tokens",
            "py_per_pos_drafted",
            "py_per_pos_accepted",
        };
        for (size_t i = 0; i < kFieldCount; ++i)
        {
            field[i] = intern(kFieldNames[i]);
        }

        scanField[kScanSeqSlot] = field[kFieldSeqSlot];
        scanField[kScanDraftTokens] = field[kFieldDraftTokens];
        scanField[kScanEffectiveLen] = pyDraftTokensEffectiveLen;
        scanField[kScanVerifyLen] = pyVerifyLen;
        scanField[kScanReturnContextLogits] = pyReturnContextLogits;
        scanField[kScanReturnGenerationLogits] = pyReturnGenerationLogits;
        scanField[kScanAdditionalOutputs] = pyAdditionalOutputs;
        initialized = true;
    }
};

InternedNames& getNames()
{
    static InternedNames sNames;
    sNames.ensureInit();
    return sNames;
}

struct PlainCache
{
    std::array<PyTypeObject*, kPlainCacheSize> type{};
    std::array<unsigned int, kPlainCacheSize> tag{};
    int count{0};
};

struct SpecHostState
{
    PlainCache plainUpdate{};
    PlainCache plainScan{};
    uint64_t declines{0};
    uint64_t nativeCalls{0};
    uint64_t scan2Calls{0};
    uint64_t scan2Matched{0};
    uint64_t scan2Generic{0};
};

SpecHostState& getState()
{
    static SpecHostState sState;
    return sState;
}

//! Returns 1 if `tp` is plain for `names`, 0 if not plain (setting `reason`), or -1 on Python error.
int typeIsPlainUncached(PyTypeObject* tp, PyObject* const* names, size_t nNames, char const** reason)
{
    if (tp->tp_getattro != PyObject_GenericGetAttr)
    {
        *reason = "type overrides attribute lookup (__getattribute__ / __getattr__)";
        return 0;
    }
    if (tp->tp_setattro != PyObject_GenericSetAttr)
    {
        *reason = "type overrides __setattr__";
        return 0;
    }
#if defined(Py_TPFLAGS_MANAGED_DICT)
    bool const hasManagedDict = (tp->tp_flags & Py_TPFLAGS_MANAGED_DICT) != 0;
#else
    bool const hasManagedDict = false;
#endif
    if (!hasManagedDict && tp->tp_dictoffset == 0)
    {
        *reason = "instances have no __dict__";
        return 0;
    }
    PyObject* const mro = tp->tp_mro;
    if (mro == nullptr || !PyTuple_Check(mro))
    {
        *reason = "type has no MRO";
        return 0;
    }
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
        for (size_t k = 0; k < nNames; ++k)
        {
            PyObject* const hit = PyDict_GetItemWithError(baseDict.get(), names[k]);
            if (hit != nullptr)
            {
                *reason
                    = "a class in the MRO defines one of the fields (property / slot / descriptor / class "
                      "attribute)";
                return 0;
            }
            if (PyErr_Occurred())
            {
                return -1;
            }
        }
    }
    return 1;
}

int typeIsPlainFor(PyTypeObject* tp, PyObject* const* names, size_t nNames, PlainCache& cache, char const** reason)
{
    bool const tagged = (tp->tp_flags & Py_TPFLAGS_VALID_VERSION_TAG) != 0;
    if (tagged)
    {
        for (int i = 0; i < cache.count; ++i)
        {
            if (cache.type[i] == tp && cache.tag[i] == tp->tp_version_tag)
            {
                return 1;
            }
        }
    }
    int const plain = typeIsPlainUncached(tp, names, nNames, reason);
    if (plain == 1 && tagged)
    {
        int const slot
            = cache.count < kPlainCacheSize ? cache.count++ : static_cast<int>(tp->tp_version_tag % kPlainCacheSize);
        cache.type[slot] = tp;
        cache.tag[slot] = tp->tp_version_tag;
    }
    return plain;
}

int typeIsPlainUpdate(PyTypeObject* tp, char const** reason)
{
    auto const& names = getNames();
    return typeIsPlainFor(tp, names.field.data(), kFieldCount, getState().plainUpdate, reason);
}

int typeIsPlainScan(PyTypeObject* tp, char const** reason)
{
    auto const& names = getNames();
    return typeIsPlainFor(tp, names.scanField.data(), kScanFieldCount, getState().plainScan, reason);
}

PyRef attrGet(PyObject* obj, PyObject* exactDict, PyObject* key)
{
    if (exactDict != nullptr)
    {
        PyObject* const val = PyDict_GetItemWithError(exactDict, key);
        if (val != nullptr)
        {
            return PyRef::newRef(val);
        }
        if (PyErr_Occurred())
        {
            return PyRef();
        }
    }
    return PyRef(PyObject_GetAttr(obj, key));
}

int fieldSet(PyObject* obj, PyObject* exactDict, PyObject* key, PyObject* val)
{
    if (exactDict != nullptr)
    {
        return PyDict_SetItem(exactDict, key, val);
    }
    return PyObject_SetAttr(obj, key, val);
}

int fieldSetI64(PyObject* obj, PyObject* exactDict, PyObject* key, int64_t value)
{
    PyRef val(PyLong_FromLongLong(static_cast<long long>(value)));
    if (!val)
    {
        return -1;
    }
    return fieldSet(obj, exactDict, key, val.get());
}

PyRef addDelta(PyObject* x, int64_t delta)
{
    if (PyLong_CheckExact(x))
    {
        int overflow = 0;
        long long const val = PyLong_AsLongLongAndOverflow(x, &overflow);
        if (overflow == 0 && !(val == -1 && PyErr_Occurred()) && val < kSafeAddBound && val > -kSafeAddBound)
        {
            return PyRef(PyLong_FromLongLong(val + static_cast<long long>(delta)));
        }
        if (PyErr_Occurred())
        {
            return PyRef();
        }
    }
    PyRef deltaObj(PyLong_FromLongLong(static_cast<long long>(delta)));
    if (!deltaObj)
    {
        return PyRef();
    }
    return PyRef(PyNumber_InPlaceAdd(x, deltaObj.get()));
}

int fieldAdd(PyObject* obj, PyObject* exactDict, PyObject* key, int64_t delta)
{
    PyRef cur = attrGet(obj, exactDict, key);
    if (!cur)
    {
        return -1;
    }
    PyRef next = addDelta(cur.get(), delta);
    if (!next)
    {
        return -1;
    }
    return fieldSet(obj, exactDict, key, next.get());
}

int fieldAddOut(PyObject* obj, PyObject* exactDict, PyObject* key, int64_t delta, int64_t& out)
{
    PyRef cur = attrGet(obj, exactDict, key);
    if (!cur)
    {
        return -1;
    }
    PyRef next = addDelta(cur.get(), delta);
    if (!next)
    {
        return -1;
    }
    long long const val = PyLong_AsLongLong(next.get());
    if (val == -1 && PyErr_Occurred())
    {
        return -1;
    }
    out = static_cast<int64_t>(val);
    return fieldSet(obj, exactDict, key, next.get());
}

int fieldGetI64(PyObject* obj, PyObject* exactDict, PyObject* key, int64_t& out)
{
    if (exactDict != nullptr)
    {
        PyObject* const borrowed = PyDict_GetItemWithError(exactDict, key);
        if (borrowed != nullptr)
        {
            if (PyLong_CheckExact(borrowed))
            {
#if PY_VERSION_HEX >= 0x030C0000
                if (PyUnstable_Long_IsCompact(reinterpret_cast<PyLongObject*>(borrowed)))
                {
                    out = static_cast<int64_t>(PyUnstable_Long_CompactValue(reinterpret_cast<PyLongObject*>(borrowed)));
                    return 0;
                }
#endif
                long long const raw = PyLong_AsLongLong(borrowed);
                if (raw == -1 && PyErr_Occurred())
                {
                    return -1;
                }
                out = static_cast<int64_t>(raw);
                return 0;
            }
            if (!PyLong_Check(borrowed))
            {
                PyErr_Format(PyExc_TypeError, "spec_host: %U is not an int", key);
                return -1;
            }
            long long const raw = PyLong_AsLongLong(borrowed);
            if (raw == -1 && PyErr_Occurred())
            {
                return -1;
            }
            out = static_cast<int64_t>(raw);
            return 0;
        }
        if (PyErr_Occurred())
        {
            return -1;
        }
    }
    PyRef val(PyObject_GetAttr(obj, key));
    if (!val)
    {
        return -1;
    }
    if (!PyLong_Check(val.get()))
    {
        PyErr_Format(PyExc_TypeError, "spec_host: %U is not an int", key);
        return -1;
    }
    long long const raw = PyLong_AsLongLong(val.get());
    if (raw == -1 && PyErr_Occurred())
    {
        return -1;
    }
    out = static_cast<int64_t>(raw);
    return 0;
}

int bumpPrefix(PyObject* lst, Py_ssize_t count)
{
    if (PyList_CheckExact(lst))
    {
        Py_ssize_t const n = PyList_GET_SIZE(lst);
        for (Py_ssize_t i = n; i < count; ++i)
        {
            PyRef zero(PyLong_FromLong(0));
            if (!zero || PyList_Append(lst, zero.get()) < 0)
            {
                return -1;
            }
        }
        for (Py_ssize_t pos = 0; pos < count; ++pos)
        {
            PyObject* const item = PyList_GET_ITEM(lst, pos);
            PyRef next = addDelta(item, 1);
            if (!next)
            {
                return -1;
            }
            if (PyList_SetItem(lst, pos, next.release()) < 0)
            {
                return -1;
            }
        }
        return 0;
    }

    Py_ssize_t const n = PySequence_Size(lst);
    if (n < 0)
    {
        return -1;
    }
    if (count > n)
    {
        PyRef zeros(PyList_New(count - n));
        if (!zeros)
        {
            return -1;
        }
        for (Py_ssize_t i = 0; i < count - n; ++i)
        {
            PyObject* const zero = PyLong_FromLong(0);
            if (zero == nullptr)
            {
                return -1;
            }
            PyList_SET_ITEM(zeros.get(), i, zero);
        }
        PyRef res(PyObject_CallMethod(lst, "extend", "O", zeros.get()));
        if (!res)
        {
            return -1;
        }
    }
    for (Py_ssize_t pos = 0; pos < count; ++pos)
    {
        PyRef item(PySequence_GetItem(lst, pos));
        if (!item)
        {
            return -1;
        }
        PyRef next = addDelta(item.get(), 1);
        if (!next)
        {
            return -1;
        }
        if (PySequence_SetItem(lst, pos, next.get()) < 0)
        {
            return -1;
        }
    }
    return 0;
}

int callMethod2(PyObject* obj, PyObject* name, PyObject* arg1, PyObject* arg2)
{
    PyObject* args[3] = {obj, arg1, arg2};
    PyRef res(PyObject_VectorcallMethod(name, args, 3U | PY_VECTORCALL_ARGUMENTS_OFFSET, nullptr));
    return res ? 0 : -1;
}

int appendI64(PyObject* lst, int64_t value)
{
    PyRef val(PyLong_FromLongLong(static_cast<long long>(value)));
    if (!val)
    {
        return -1;
    }
    return PyList_Append(lst, val.get());
}

struct SlotRows
{
    bool enabled{false};
    int64_t nRows{0};
    int64_t kMax{0};
    int32_t* accepted{nullptr};
    int32_t* rewind{nullptr};
    int32_t* draftLen{nullptr};
    int32_t* drafts{nullptr};
    int32_t* decodingIter{nullptr};
    int64_t* seen{nullptr};
};

struct FusedUpdateContext
{
    int32_t const* newTokens{nullptr};
    int32_t const* lens{nullptr};
    int32_t const* drafts{nullptr};
    int64_t numSlots{0};
    int64_t pathLen{0};
    int64_t draftWidth{0};
    int64_t runtimeDraftLen{0};
    int64_t draftKeep{0};
    PyObject* draftLens{nullptr};
    PyObject* foldMaxObj{nullptr};
    int64_t foldMax{0};
    int64_t maxSeqLen{0};
    int64_t maxAcceptedPathLen{0};
    PyObject* complete{nullptr};
    PyObject* endReason{nullptr};
    PyObject* lengthReason{nullptr};
    PyObject* stopWordsFn{nullptr};
    PyObject* foldFn{nullptr};
    PyObject* queueReqs{nullptr};
    PyObject* queueCounts{nullptr};
    PyObject* queueTokens{nullptr};
    PyTypeObject* nativeType{nullptr};
    PyObject* beamObj{nullptr};
    SlotRows rows{};
};

int updateOneRequest(PyObject* req, PyObject* exactDict, Py_ssize_t idx, FusedUpdateContext const& ctx)
{
    auto const& names = getNames();
    bool const fold = ctx.foldMaxObj != Py_None;

    PyRef st(PyObject_GetAttr(req, names.state));
    if (!st)
    {
        return -1;
    }
    int const isComplete = st.get() == ctx.complete ? 1 : PyObject_RichCompareBool(st.get(), ctx.complete, Py_EQ);
    if (isComplete < 0)
    {
        return -1;
    }
    if (isComplete != 0)
    {
        if (fold)
        {
            PyRef res(PyObject_CallFunctionObjArgs(ctx.foldFn, req, ctx.foldMaxObj, nullptr));
            if (!res)
            {
                return -1;
            }
        }
        return 0;
    }

    PyRef slotObj = attrGet(req, exactDict, names.field[kFieldSeqSlot]);
    if (!slotObj)
    {
        return -1;
    }
    if (slotObj.get() == Py_None)
    {
        PyErr_SetNone(PyExc_AssertionError);
        return -1;
    }
    int64_t seqSlot = static_cast<int64_t>(PyLong_AsLongLong(slotObj.get()));
    if (seqSlot == -1 && PyErr_Occurred())
    {
        return -1;
    }
    if (seqSlot < 0)
    {
        seqSlot += ctx.numSlots;
    }
    if (seqSlot < 0 || seqSlot >= ctx.numSlots)
    {
        PyErr_SetString(PyExc_IndexError, "list index out of range");
        return -1;
    }

    int64_t const numNewTokens = static_cast<int64_t>(ctx.lens[seqSlot]);
    if (numNewTokens > ctx.maxAcceptedPathLen)
    {
        PyErr_Format(PyExc_AssertionError, "accepted %lld tokens in one step, but new_tokens is sized for %lld",
            static_cast<long long>(numNewTokens), static_cast<long long>(ctx.maxAcceptedPathLen));
        return -1;
    }
    if (numNewTokens > ctx.pathLen)
    {
        PyErr_Format(PyExc_ValueError, "spec_host: accepted %lld tokens exceeds path_len %lld",
            static_cast<long long>(numNewTokens), static_cast<long long>(ctx.pathLen));
        return -1;
    }

    PyObject* ntArgs[2] = {req, ctx.beamObj};
    PyRef numTokensObj(
        PyObject_VectorcallMethod(names.getNumTokens, ntArgs, 2U | PY_VECTORCALL_ARGUMENTS_OFFSET, nullptr));
    if (!numTokensObj)
    {
        return -1;
    }
    int64_t const numTokens = static_cast<int64_t>(PyLong_AsLongLong(numTokensObj.get()));
    if (numTokens == -1 && PyErr_Occurred())
    {
        return -1;
    }

    bool const mirror = ctx.rows.enabled && seqSlot != ctx.rows.nRows - 1;
    if (mirror && seqSlot >= ctx.rows.nRows - 1)
    {
        PyErr_Format(PyExc_RuntimeError, "spec_host: seq slot %lld outside the SlotState rows (%lld)",
            static_cast<long long>(seqSlot), static_cast<long long>(ctx.rows.nRows));
        return -1;
    }

    int64_t seenAfter = numTokens;
    int64_t maxNewTokens = 0;
    int64_t origPromptLen = 0;
    if (fieldGetI64(req, exactDict, names.field[kFieldMaxNewTokens], maxNewTokens) < 0
        || fieldGetI64(req, exactDict, names.field[kFieldOrigPromptLen], origPromptLen) < 0)
    {
        return -1;
    }
    int64_t const roomA = maxNewTokens - (numTokens - origPromptLen);
    int64_t const roomB = ctx.maxSeqLen - numTokens;
    int64_t const room = std::min(roomA, roomB);

    PyRef stopWords = attrGet(req, exactDict, names.field[kFieldStopWordsList]);
    if (!stopWords)
    {
        return -1;
    }
    int const hasStopWords = PyObject_IsTrue(stopWords.get());
    if (hasStopWords < 0)
    {
        return -1;
    }

    if (hasStopWords != 0)
    {
        PyRef toks(PyList_New(static_cast<Py_ssize_t>(ctx.pathLen)));
        if (!toks)
        {
            return -1;
        }
        for (int64_t i = 0; i < ctx.pathLen; ++i)
        {
            PyObject* const tok = PyLong_FromLong(ctx.newTokens[i * ctx.numSlots + seqSlot]);
            if (tok == nullptr)
            {
                return -1;
            }
            PyList_SET_ITEM(toks.get(), static_cast<Py_ssize_t>(i), tok);
        }
        PyRef numNewObj(PyLong_FromLongLong(static_cast<long long>(numNewTokens)));
        PyRef roomObj(PyLong_FromLongLong(static_cast<long long>(room)));
        if (!numNewObj || !roomObj)
        {
            return -1;
        }
        PyRef res(
            PyObject_CallFunctionObjArgs(ctx.stopWordsFn, req, toks.get(), numNewObj.get(), roomObj.get(), nullptr));
        if (!res)
        {
            return -1;
        }
        if (mirror)
        {
            PyRef again(
                PyObject_VectorcallMethod(names.getNumTokens, ntArgs, 2U | PY_VECTORCALL_ARGUMENTS_OFFSET, nullptr));
            if (!again)
            {
                return -1;
            }
            seenAfter = static_cast<int64_t>(PyLong_AsLongLong(again.get()));
            if (seenAfter == -1 && PyErr_Occurred())
            {
                return -1;
            }
        }
    }
    else if (numNewTokens > 0)
    {
        int64_t stopAt = numNewTokens;
        PyObject* reason = nullptr;
        PyRef endObj = attrGet(req, exactDict, names.field[kFieldEndId]);
        if (!endObj)
        {
            return -1;
        }
        if (endObj.get() != Py_None)
        {
            if (PyLong_CheckExact(endObj.get()))
            {
                int overflow = 0;
                long long const endId = PyLong_AsLongLongAndOverflow(endObj.get(), &overflow);
                if (endId == -1 && PyErr_Occurred())
                {
                    return -1;
                }
                if (overflow == 0)
                {
                    for (int64_t i = 0; i < ctx.pathLen && i < stopAt; ++i)
                    {
                        if (static_cast<long long>(ctx.newTokens[i * ctx.numSlots + seqSlot]) == endId)
                        {
                            stopAt = i;
                            reason = ctx.endReason;
                            break;
                        }
                    }
                }
            }
            else
            {
                for (int64_t i = 0; i < ctx.pathLen && i < stopAt; ++i)
                {
                    PyRef tok(PyLong_FromLong(ctx.newTokens[i * ctx.numSlots + seqSlot]));
                    if (!tok)
                    {
                        return -1;
                    }
                    int const eq = PyObject_RichCompareBool(tok.get(), endObj.get(), Py_EQ);
                    if (eq < 0)
                    {
                        return -1;
                    }
                    if (eq != 0)
                    {
                        stopAt = i;
                        reason = ctx.endReason;
                        break;
                    }
                }
            }
        }

        int64_t const lengthAt = room > 0 ? room - 1 : 0;
        if (lengthAt < stopAt)
        {
            stopAt = lengthAt;
            reason = ctx.lengthReason;
        }
        int64_t const numAdded = reason == nullptr ? numNewTokens : stopAt + 1;
        seenAfter = numTokens + numAdded;

        if (ctx.queueReqs != nullptr && PyObject_TypeCheck(req, ctx.nativeType))
        {
            if (PyList_Append(ctx.queueReqs, req) < 0 || appendI64(ctx.queueCounts, numAdded) < 0)
            {
                return -1;
            }
            for (int64_t i = 0; i < numAdded; ++i)
            {
                if (appendI64(ctx.queueTokens, ctx.newTokens[i * ctx.numSlots + seqSlot]) < 0)
                {
                    return -1;
                }
            }
        }
        else
        {
            for (int64_t i = 0; i < numAdded; ++i)
            {
                PyRef tok(PyLong_FromLong(ctx.newTokens[i * ctx.numSlots + seqSlot]));
                if (!tok)
                {
                    return -1;
                }
                if (callMethod2(req, names.addNewToken, tok.get(), ctx.beamObj) < 0)
                {
                    return -1;
                }
            }
        }
        if (reason != nullptr && callMethod2(req, names.finishBy, reason, ctx.beamObj) < 0)
        {
            return -1;
        }
    }

    int64_t const numAccepted = numNewTokens - 1;
    if (fieldSetI64(req, exactDict, names.field[kFieldNumAccepted], numAccepted) < 0)
    {
        return -1;
    }

    int64_t draftedLen = 0;
    if (ctx.draftLens != Py_None)
    {
        PyRef dl(PySequence_GetItem(ctx.draftLens, idx));
        if (!dl)
        {
            return -1;
        }
        draftedLen = static_cast<int64_t>(PyLong_AsLongLong(dl.get()));
        if (draftedLen == -1 && PyErr_Occurred())
        {
            return -1;
        }
    }
    int64_t const verified = std::min(draftedLen, ctx.runtimeDraftLen);
    if (fieldSetI64(req, exactDict, names.field[kFieldRewindLen], ctx.runtimeDraftLen - numAccepted) < 0)
    {
        return -1;
    }

    PyRef draftList(PyList_New(static_cast<Py_ssize_t>(ctx.draftKeep)));
    if (!draftList)
    {
        return -1;
    }
    for (int64_t j = 0; j < ctx.draftKeep; ++j)
    {
        PyObject* const tok = PyLong_FromLong(ctx.drafts[seqSlot * ctx.draftWidth + j]);
        if (tok == nullptr)
        {
            return -1;
        }
        PyList_SET_ITEM(draftList.get(), static_cast<Py_ssize_t>(j), tok);
    }
    if (fieldSet(req, exactDict, names.field[kFieldDraftTokens], draftList.get()) < 0)
    {
        return -1;
    }

    int64_t decodingIter = 0;
    if (fieldAddOut(req, exactDict, names.field[kFieldDecodingIter], 1, decodingIter) < 0)
    {
        return -1;
    }

    if (mirror)
    {
        ctx.rows.accepted[seqSlot] = static_cast<int32_t>(numAccepted);
        ctx.rows.rewind[seqSlot] = static_cast<int32_t>(ctx.runtimeDraftLen - numAccepted);
        ctx.rows.draftLen[seqSlot] = static_cast<int32_t>(ctx.draftKeep);
        int32_t* const row = ctx.rows.drafts + seqSlot * ctx.rows.kMax;
        for (int64_t j = 0; j < ctx.rows.kMax; ++j)
        {
            row[j] = j < ctx.draftKeep ? ctx.drafts[seqSlot * ctx.draftWidth + j] : 0;
        }
        ctx.rows.decodingIter[seqSlot] = static_cast<int32_t>(decodingIter);
        ctx.rows.seen[seqSlot] = seenAfter;
    }

    if (!fold)
    {
        return fieldSetI64(req, exactDict, names.field[kFieldNumVerified], verified);
    }

    if (fieldSetI64(req, exactDict, names.field[kFieldNumVerified], 0) < 0)
    {
        return -1;
    }
    if (verified <= 0)
    {
        return 0;
    }
    int64_t const drafted = ctx.foldMax > 0 ? std::min(verified, ctx.foldMax) : verified;
    if (fieldAdd(req, exactDict, names.field[kFieldTotalDraft], drafted) < 0
        || fieldAdd(req, exactDict, names.field[kFieldTotalAccepted], numAccepted) < 0)
    {
        return -1;
    }
    PyRef ppd = attrGet(req, exactDict, names.field[kFieldPerPosDrafted]);
    if (!ppd || bumpPrefix(ppd.get(), static_cast<Py_ssize_t>(verified)) < 0)
    {
        return -1;
    }
    if (numAccepted > 0)
    {
        PyRef ppa = attrGet(req, exactDict, names.field[kFieldPerPosAccepted]);
        if (!ppa || bumpPrefix(ppa.get(), static_cast<Py_ssize_t>(numAccepted)) < 0)
        {
            return -1;
        }
    }
    return 0;
}

nb::tuple fusedUpdate(nb::handle requestsObj, uintptr_t newTokensAddr, uintptr_t lensAddr, uintptr_t draftsAddr,
    int64_t numSlots, int64_t pathLen, int64_t draftWidth, int64_t runtimeDraftLen, nb::handle draftLensObj,
    nb::handle foldMaxObj, int64_t maxSeqLen, int64_t maxAcceptedPathLen, nb::handle completeObj,
    nb::handle endReasonObj, nb::handle lengthReasonObj, nb::handle stopWordsFnObj, nb::handle foldFnObj,
    nb::handle queueObj, nb::handle nativeTypeObj, nb::handle beamObj, nb::handle rowsObj)
{
    PyObject* const requests = requestsObj.ptr();
    if (!PyList_CheckExact(requests))
    {
        PyErr_SetString(PyExc_TypeError, "fused_update: requests must be a list");
        throwPythonError();
    }
    if (!PyType_Check(nativeTypeObj.ptr()))
    {
        PyErr_SetString(PyExc_TypeError, "fused_update: native_type must be a type");
        throwPythonError();
    }

    int64_t const draftKeep = std::min(runtimeDraftLen, draftWidth);
    auto const* const nt = reinterpret_cast<int32_t const*>(newTokensAddr);
    auto const* const lens = reinterpret_cast<int32_t const*>(lensAddr);
    auto const* const drafts = reinterpret_cast<int32_t const*>(draftsAddr);
    if (nt == nullptr || lens == nullptr || (draftKeep > 0 && drafts == nullptr) || numSlots <= 0 || pathLen <= 0
        || draftWidth < 0 || runtimeDraftLen < 0)
    {
        PyErr_SetString(PyExc_ValueError, "fused_update: bad buffer description");
        throwPythonError();
    }

    int64_t foldMax = 0;
    if (foldMaxObj.ptr() != Py_None)
    {
        foldMax = static_cast<int64_t>(PyLong_AsLongLong(foldMaxObj.ptr()));
        if (foldMax == -1 && PyErr_Occurred())
        {
            throwPythonError();
        }
    }

    FusedUpdateContext ctx{};
    ctx.newTokens = nt;
    ctx.lens = lens;
    ctx.drafts = drafts;
    ctx.numSlots = numSlots;
    ctx.pathLen = pathLen;
    ctx.draftWidth = draftWidth;
    ctx.runtimeDraftLen = runtimeDraftLen;
    ctx.draftKeep = draftKeep;
    ctx.draftLens = draftLensObj.ptr();
    ctx.foldMaxObj = foldMaxObj.ptr();
    ctx.foldMax = foldMax;
    ctx.maxSeqLen = maxSeqLen;
    ctx.maxAcceptedPathLen = maxAcceptedPathLen;
    ctx.complete = completeObj.ptr();
    ctx.endReason = endReasonObj.ptr();
    ctx.lengthReason = lengthReasonObj.ptr();
    ctx.stopWordsFn = stopWordsFnObj.ptr();
    ctx.foldFn = foldFnObj.ptr();
    ctx.nativeType = reinterpret_cast<PyTypeObject*>(nativeTypeObj.ptr());
    ctx.beamObj = beamObj.ptr();

    PyObject* const queue = queueObj.ptr();
    if (queue != Py_None)
    {
        if (!PyTuple_Check(queue) || PyTuple_GET_SIZE(queue) != 3 || !PyList_Check(PyTuple_GET_ITEM(queue, 0))
            || !PyList_Check(PyTuple_GET_ITEM(queue, 1)) || !PyList_Check(PyTuple_GET_ITEM(queue, 2)))
        {
            PyErr_SetString(PyExc_TypeError, "fused_update: queue must be None or a tuple of three lists");
            throwPythonError();
        }
        ctx.queueReqs = PyTuple_GET_ITEM(queue, 0);
        ctx.queueCounts = PyTuple_GET_ITEM(queue, 1);
        ctx.queueTokens = PyTuple_GET_ITEM(queue, 2);
    }

    PyObject* const rowsArg = rowsObj.ptr();
    if (rowsArg != Py_None)
    {
        if (!PyTuple_Check(rowsArg) || PyTuple_GET_SIZE(rowsArg) != 8)
        {
            PyErr_SetString(PyExc_TypeError, "fused_update: rows must be None or an 8-tuple");
            throwPythonError();
        }
        ctx.rows.enabled = true;
        ctx.rows.nRows = static_cast<int64_t>(PyLong_AsLongLong(PyTuple_GET_ITEM(rowsArg, 0)));
        ctx.rows.kMax = static_cast<int64_t>(PyLong_AsLongLong(PyTuple_GET_ITEM(rowsArg, 1)));
        ctx.rows.accepted = static_cast<int32_t*>(PyLong_AsVoidPtr(PyTuple_GET_ITEM(rowsArg, 2)));
        ctx.rows.rewind = static_cast<int32_t*>(PyLong_AsVoidPtr(PyTuple_GET_ITEM(rowsArg, 3)));
        ctx.rows.draftLen = static_cast<int32_t*>(PyLong_AsVoidPtr(PyTuple_GET_ITEM(rowsArg, 4)));
        ctx.rows.drafts = static_cast<int32_t*>(PyLong_AsVoidPtr(PyTuple_GET_ITEM(rowsArg, 5)));
        ctx.rows.decodingIter = static_cast<int32_t*>(PyLong_AsVoidPtr(PyTuple_GET_ITEM(rowsArg, 6)));
        ctx.rows.seen = static_cast<int64_t*>(PyLong_AsVoidPtr(PyTuple_GET_ITEM(rowsArg, 7)));
        if (PyErr_Occurred())
        {
            throwPythonError();
        }
        if (ctx.rows.nRows < 1 || ctx.rows.kMax < 0 || ctx.rows.accepted == nullptr || ctx.rows.rewind == nullptr
            || ctx.rows.draftLen == nullptr || ctx.rows.drafts == nullptr || ctx.rows.decodingIter == nullptr
            || ctx.rows.seen == nullptr)
        {
            PyErr_SetString(PyExc_ValueError, "fused_update: bad SlotState rows");
            throwPythonError();
        }
    }

    auto& state = getState();
    if (ctx.rows.enabled && draftKeep > ctx.rows.kMax)
    {
        ++state.declines;
        return nb::make_tuple(false, nb::str("the draft width exceeds the SlotState rows"));
    }

    Py_ssize_t const n = PyList_GET_SIZE(requests);
    if (ctx.draftLens != Py_None)
    {
        Py_ssize_t const draftLensSize = PySequence_Size(ctx.draftLens);
        if (draftLensSize < 0)
        {
            throwPythonError();
        }
        if (draftLensSize < n)
        {
            PyErr_SetString(PyExc_IndexError, "fused_update: draft_lens shorter than requests");
            throwPythonError();
        }
    }

    // Pre-validate every request type before mutating any state.
    PyTypeObject* lastType = nullptr;
    for (Py_ssize_t i = 0; i < n; ++i)
    {
        PyTypeObject* const tp = Py_TYPE(PyList_GET_ITEM(requests, i));
        if (tp == lastType)
        {
            continue;
        }
        char const* reason = nullptr;
        int const plain = typeIsPlainUpdate(tp, &reason);
        if (plain < 0)
        {
            throwPythonError();
        }
        if (plain == 0)
        {
            ++state.declines;
            return nb::make_tuple(false, nb::str(reason != nullptr ? reason : "not plain"));
        }
        lastType = tp;
    }

    ++state.nativeCalls;
    for (Py_ssize_t idx = 0; idx < n; ++idx)
    {
        if (idx >= PyList_GET_SIZE(requests))
        {
            PyErr_SetString(PyExc_RuntimeError, "fused_update: requests list mutated during iteration");
            throwPythonError();
        }
        PyRef req = PyRef::newRef(PyList_GET_ITEM(requests, idx));
        PyRef dict(PyObject_GenericGetDict(req.get(), nullptr));
        if (!dict)
        {
            throwPythonError();
        }
        PyObject* const exactDict = PyDict_CheckExact(dict.get()) ? dict.get() : nullptr;
        if (updateOneRequest(req.get(), exactDict, idx, ctx) < 0)
        {
            throwPythonError();
        }
    }
    return nb::make_tuple(true, nb::str(""));
}

int lookupOptionalAttr(PyObject* obj, PyObject* name, PyObject** out)
{
#if PY_VERSION_HEX >= 0x030D0000
    return PyObject_GetOptionalAttr(obj, name, out);
#else
    return _PyObject_LookupAttr(obj, name, out);
#endif
}

nb::tuple scanSampleImpl(
    PyObject* requests, PyObject* rows, int64_t count, bool useInstanceDict, bool checkVerifyLen, bool checkOutputs)
{
    if (!PyList_CheckExact(requests))
    {
        PyErr_SetString(PyExc_TypeError, "scan_sample: requests must be a list");
        throwPythonError();
    }

    auto const& names = getNames();
    auto& state = getState();
    Py_ssize_t const n = PyList_GET_SIZE(requests);

    bool matched = false;
    if (useInstanceDict)
    {
        ++state.scan2Calls;
        if (rows != Py_None && PyList_CheckExact(rows) && count == static_cast<int64_t>(n)
            && PyList_GET_SIZE(rows) >= n)
        {
            matched = true;
            for (Py_ssize_t i = 0; i < n; ++i)
            {
                if (PyList_GET_ITEM(rows, i) != PyList_GET_ITEM(requests, i))
                {
                    matched = false;
                    break;
                }
            }
        }
        if (matched)
        {
            ++state.scan2Matched;
        }
    }

    PyRef lens(PyList_New(n));
    PyRef slots(matched ? nullptr : PyTuple_New(n));
    if (!lens || (!matched && !slots))
    {
        throwPythonError();
    }

    bool anyVerify = false;
    bool anyLogits = false;
    bool anyAdditional = false;
    PyTypeObject* lastType = nullptr;
    int plain = 0;

    for (Py_ssize_t i = 0; i < n; ++i)
    {
        if (i >= PyList_GET_SIZE(requests))
        {
            PyErr_SetString(PyExc_RuntimeError, "scan_sample: requests list mutated during iteration");
            throwPythonError();
        }
        PyRef req = PyRef::newRef(PyList_GET_ITEM(requests, i));
        PyRef dict;
        PyObject* exactDict = nullptr;

        if (useInstanceDict)
        {
            PyTypeObject* const tp = Py_TYPE(req.get());
            if (tp != lastType)
            {
                char const* reason = nullptr;
                plain = typeIsPlainScan(tp, &reason);
                if (plain < 0)
                {
                    throwPythonError();
                }
                if (plain == 0)
                {
                    ++state.scan2Generic;
                }
                lastType = tp;
            }
            if (plain != 0)
            {
                dict.reset(PyObject_GenericGetDict(req.get(), nullptr));
                if (!dict)
                {
                    throwPythonError();
                }
                exactDict = PyDict_CheckExact(dict.get()) ? dict.get() : nullptr;
            }
        }

        if (exactDict != nullptr)
        {
            PyObject* const borrowedEff = PyDict_GetItemWithError(exactDict, names.scanField[kScanEffectiveLen]);
            PyObject* const borrowedDraft = PyDict_GetItemWithError(exactDict, names.scanField[kScanDraftTokens]);
            if (borrowedEff != nullptr && borrowedDraft != nullptr && !PyErr_Occurred()
                && (borrowedDraft == Py_None || PyList_CheckExact(borrowedDraft))
                && (borrowedEff == Py_None || PyLong_CheckExact(borrowedEff)))
            {
                Py_ssize_t const draftLen = borrowedDraft == Py_None ? 0 : PyList_GET_SIZE(borrowedDraft);
                PyObject* chosen = nullptr;
                if (borrowedEff == Py_None)
                {
                    chosen = PyLong_FromSsize_t(draftLen);
                }
                else
                {
                    long long effVal = 0;
                    int overflow = 0;
#if PY_VERSION_HEX >= 0x030C0000
                    if (PyUnstable_Long_IsCompact(reinterpret_cast<PyLongObject*>(borrowedEff)))
                    {
                        effVal = static_cast<long long>(
                            PyUnstable_Long_CompactValue(reinterpret_cast<PyLongObject*>(borrowedEff)));
                    }
                    else
#endif
                    {
                        effVal = PyLong_AsLongLongAndOverflow(borrowedEff, &overflow);
                    }
                    if (overflow == 0 && !(effVal == -1 && PyErr_Occurred()))
                    {
                        if (static_cast<long long>(draftLen) < effVal)
                        {
                            chosen = PyLong_FromSsize_t(draftLen);
                        }
                        else
                        {
                            Py_INCREF(borrowedEff);
                            chosen = borrowedEff;
                        }
                    }
                    else if (overflow != 0)
                    {
                        if (overflow > 0)
                        {
                            chosen = PyLong_FromSsize_t(draftLen);
                        }
                        else
                        {
                            Py_INCREF(borrowedEff);
                            chosen = borrowedEff;
                        }
                    }
                    else
                    {
                        throwPythonError();
                    }
                }
                if (chosen == nullptr)
                {
                    throwPythonError();
                }
                PyList_SET_ITEM(lens.get(), i, chosen);

                if (!matched)
                {
                    PyObject* const borrowedSlot = PyDict_GetItemWithError(exactDict, names.scanField[kScanSeqSlot]);
                    if (borrowedSlot != nullptr)
                    {
                        Py_INCREF(borrowedSlot);
                        PyTuple_SET_ITEM(slots.get(), i, borrowedSlot);
                    }
                    else
                    {
                        if (PyErr_Occurred())
                        {
                            throwPythonError();
                        }
                        PyRef slot(PyObject_GetAttr(req.get(), names.scanField[kScanSeqSlot]));
                        if (!slot)
                        {
                            throwPythonError();
                        }
                        PyTuple_SET_ITEM(slots.get(), i, slot.release());
                    }
                }

                if (checkVerifyLen && !anyVerify)
                {
                    PyObject* const val = PyDict_GetItemWithError(exactDict, names.scanField[kScanVerifyLen]);
                    if (val == nullptr && PyErr_Occurred())
                    {
                        throwPythonError();
                    }
                    anyVerify = val != nullptr && val != Py_None;
                }

                if (checkOutputs && !anyLogits)
                {
                    PyObject* const c = PyDict_GetItemWithError(exactDict, names.scanField[kScanReturnContextLogits]);
                    PyObject* const g
                        = PyDict_GetItemWithError(exactDict, names.scanField[kScanReturnGenerationLogits]);
                    if (c != nullptr && g != nullptr && PyBool_Check(c) && PyBool_Check(g))
                    {
                        anyLogits = (c == Py_True) || (g == Py_True);
                    }
                    else
                    {
                        if (PyErr_Occurred())
                        {
                            throwPythonError();
                        }
                        PyRef ctxLogits = attrGet(req.get(), exactDict, names.scanField[kScanReturnContextLogits]);
                        if (!ctxLogits)
                        {
                            throwPythonError();
                        }
                        int truthy = PyObject_IsTrue(ctxLogits.get());
                        if (truthy == 0)
                        {
                            PyRef genLogits
                                = attrGet(req.get(), exactDict, names.scanField[kScanReturnGenerationLogits]);
                            if (!genLogits)
                            {
                                throwPythonError();
                            }
                            truthy = PyObject_IsTrue(genLogits.get());
                        }
                        if (truthy < 0)
                        {
                            throwPythonError();
                        }
                        anyLogits = truthy != 0;
                    }
                }

                if (checkOutputs && !anyAdditional)
                {
                    PyObject* const ao = PyDict_GetItemWithError(exactDict, names.scanField[kScanAdditionalOutputs]);
                    if (ao != nullptr)
                    {
                        anyAdditional = ao != Py_None;
                    }
                    else
                    {
                        if (PyErr_Occurred())
                        {
                            throwPythonError();
                        }
                        PyRef addOut(PyObject_GetAttr(req.get(), names.scanField[kScanAdditionalOutputs]));
                        if (!addOut)
                        {
                            throwPythonError();
                        }
                        anyAdditional = addOut.get() != Py_None;
                    }
                }
                continue;
            }
            if (PyErr_Occurred())
            {
                throwPythonError();
            }
        }

        PyRef eff = attrGet(req.get(), exactDict, names.scanField[kScanEffectiveLen]);
        if (!eff)
        {
            throwPythonError();
        }
        PyRef draftObj = attrGet(req.get(), exactDict, names.scanField[kScanDraftTokens]);
        if (!draftObj)
        {
            throwPythonError();
        }
        Py_ssize_t draftLen = 0;
        if (draftObj.get() != Py_None)
        {
            draftLen = PyObject_Length(draftObj.get());
            if (draftLen < 0)
            {
                throwPythonError();
            }
        }
        PyRef lenObj(PyLong_FromSsize_t(draftLen));
        if (!lenObj)
        {
            throwPythonError();
        }

        PyRef chosenLen;
        if (eff.get() == Py_None)
        {
            chosenLen = std::move(lenObj);
        }
        else
        {
            int const lt = PyObject_RichCompareBool(lenObj.get(), eff.get(), Py_LT);
            if (lt < 0)
            {
                throwPythonError();
            }
            chosenLen = (lt != 0) ? std::move(lenObj) : std::move(eff);
        }
        PyList_SET_ITEM(lens.get(), i, chosenLen.release());

        if (!matched)
        {
            PyRef slot = attrGet(req.get(), exactDict, names.scanField[kScanSeqSlot]);
            if (!slot)
            {
                throwPythonError();
            }
            PyTuple_SET_ITEM(slots.get(), i, slot.release());
        }

        if (checkVerifyLen && !anyVerify)
        {
            if (exactDict != nullptr)
            {
                PyObject* const val = PyDict_GetItemWithError(exactDict, names.scanField[kScanVerifyLen]);
                if (val == nullptr && PyErr_Occurred())
                {
                    throwPythonError();
                }
                anyVerify = val != nullptr && val != Py_None;
            }
            else
            {
                PyObject* rawVal = nullptr;
                if (lookupOptionalAttr(req.get(), names.scanField[kScanVerifyLen], &rawVal) < 0)
                {
                    throwPythonError();
                }
                PyRef val(rawVal);
                if (val && val.get() != Py_None)
                {
                    anyVerify = true;
                }
            }
        }

        if (checkOutputs && !anyLogits)
        {
            PyRef ctxLogits = attrGet(req.get(), exactDict, names.scanField[kScanReturnContextLogits]);
            if (!ctxLogits)
            {
                throwPythonError();
            }
            int truthy = PyObject_IsTrue(ctxLogits.get());
            if (truthy == 0)
            {
                PyRef genLogits = attrGet(req.get(), exactDict, names.scanField[kScanReturnGenerationLogits]);
                if (!genLogits)
                {
                    throwPythonError();
                }
                truthy = PyObject_IsTrue(genLogits.get());
            }
            if (truthy < 0)
            {
                throwPythonError();
            }
            anyLogits = truthy != 0;
        }

        if (checkOutputs && !anyAdditional)
        {
            PyRef addOut = attrGet(req.get(), exactDict, names.scanField[kScanAdditionalOutputs]);
            if (!addOut)
            {
                throwPythonError();
            }
            anyAdditional = addOut.get() != Py_None;
        }
    }

    nb::object slotsObj = matched ? nb::none() : nb::steal<nb::object>(slots.release());
    return nb::make_tuple(nb::steal<nb::object>(lens.release()), slotsObj, anyVerify, anyLogits, anyAdditional);
}

nb::tuple scanSample(nb::handle requests)
{
    return scanSampleImpl(requests.ptr(), Py_None, 0, false, true, true);
}

nb::tuple scanSample2(nb::handle requests, nb::handle rows, int64_t count, bool checkVerifyLen, bool checkOutputs)
{
    return scanSampleImpl(requests.ptr(), rows.ptr(), count, true, checkVerifyLen, checkOutputs);
}

int64_t packSlots(nb::handle requestsObj, int64_t count, uintptr_t destAddr)
{
    PyObject* const requests = requestsObj.ptr();
    auto* const dest = reinterpret_cast<int64_t*>(destAddr);
    if (!PyList_CheckExact(requests) || count < 0 || PyList_GET_SIZE(requests) < static_cast<Py_ssize_t>(count)
        || dest == nullptr)
    {
        return -1;
    }

    auto const& names = getNames();
    PyTypeObject* lastType = nullptr;
    int plain = 0;

    for (Py_ssize_t i = 0; i < static_cast<Py_ssize_t>(count); ++i)
    {
        if (i >= PyList_GET_SIZE(requests))
        {
            return -1;
        }
        PyRef req = PyRef::newRef(PyList_GET_ITEM(requests, i));
        PyTypeObject* const tp = Py_TYPE(req.get());
        if (tp != lastType)
        {
            char const* reason = nullptr;
            plain = typeIsPlainScan(tp, &reason);
            if (plain < 0)
            {
                throwPythonError();
            }
            lastType = tp;
        }

        PyRef dict;
        PyObject* exactDict = nullptr;
        if (plain != 0)
        {
            dict.reset(PyObject_GenericGetDict(req.get(), nullptr));
            if (!dict)
            {
                throwPythonError();
            }
            exactDict = PyDict_CheckExact(dict.get()) ? dict.get() : nullptr;
        }

        PyRef val = attrGet(req.get(), exactDict, names.scanField[kScanSeqSlot]);
        if (!val)
        {
            throwPythonError();
        }
        if (!PyLong_CheckExact(val.get()))
        {
            return -1;
        }
        long long const slot = PyLong_AsLongLong(val.get());
        if (slot == -1 && PyErr_Occurred())
        {
            throwPythonError();
        }
        dest[i] = static_cast<int64_t>(slot);
    }
    return count;
}

TRTLLM_ALWAYS_INLINE bool itemToInt32(PyObject* item, int32_t& out) noexcept
{
    if (!PyLong_CheckExact(item))
    {
        return false;
    }
    long long val = 0;
#if PY_VERSION_HEX >= 0x030C0000
    if (PyUnstable_Long_IsCompact(reinterpret_cast<PyLongObject*>(item)))
    {
        val = static_cast<long long>(PyUnstable_Long_CompactValue(reinterpret_cast<PyLongObject*>(item)));
    }
    else
#endif
    {
        int overflow = 0;
        val = PyLong_AsLongLongAndOverflow(item, &overflow);
        if (overflow != 0 || (val == -1 && PyErr_Occurred()))
        {
            PyErr_Clear();
            return false;
        }
    }
    if (val < std::numeric_limits<int32_t>::min() || val > std::numeric_limits<int32_t>::max())
    {
        return false;
    }
    out = static_cast<int32_t>(val);
    return true;
}

Py_ssize_t packInt32(nb::handle listsObj, uintptr_t destAddr, Py_ssize_t total)
{
    PyObject* const lists = listsObj.ptr();
    if (!PyTuple_Check(lists))
    {
        PyErr_SetString(PyExc_TypeError, "pack_int32(lists: tuple, dest_addr: int, total: int)");
        throwPythonError();
    }
    if (total < 0)
    {
        return -1;
    }
    auto* const dest = reinterpret_cast<int32_t*>(destAddr);
    Py_ssize_t const nLists = PyTuple_GET_SIZE(lists);
    Py_ssize_t sum = 0;

    for (Py_ssize_t k = 0; k < nLists; ++k)
    {
        PyObject* const lst = PyTuple_GET_ITEM(lists, k);
        if (!PyList_CheckExact(lst))
        {
            if (dest != nullptr)
            {
                PyErr_SetString(PyExc_RuntimeError, "pack_int32: a container changed between check and fill");
                throwPythonError();
            }
            return -1;
        }
        Py_ssize_t const sz = PyList_GET_SIZE(lst);
        if (sz > std::numeric_limits<Py_ssize_t>::max() - sum)
        {
            return -1;
        }
        sum += sz;
    }

    if (sum != total)
    {
        if (dest != nullptr)
        {
            PyErr_SetString(PyExc_RuntimeError, "pack_int32: lengths changed between check and fill");
            throwPythonError();
        }
        return -1;
    }

    if (dest == nullptr)
    {
        for (Py_ssize_t k = 0; k < nLists; ++k)
        {
            PyObject* const lst = PyTuple_GET_ITEM(lists, k);
            Py_ssize_t const n = PyList_GET_SIZE(lst);
            PyObject* const* const items = reinterpret_cast<PyListObject*>(lst)->ob_item;
            for (Py_ssize_t i = 0; i < n; ++i)
            {
                int32_t val = 0;
                if (!itemToInt32(items[i], val))
                {
                    return -1;
                }
            }
        }
        return total;
    }

    Py_ssize_t at = 0;
    for (Py_ssize_t k = 0; k < nLists; ++k)
    {
        PyObject* const lst = PyTuple_GET_ITEM(lists, k);
        Py_ssize_t const n = PyList_GET_SIZE(lst);
        PyObject* const* const items = reinterpret_cast<PyListObject*>(lst)->ob_item;
        for (Py_ssize_t i = 0; i < n; ++i)
        {
            int32_t val = 0;
            if (!itemToInt32(items[i], val))
            {
                PyErr_SetString(PyExc_RuntimeError, "pack_int32: an item changed between check and fill");
                throwPythonError();
            }
            dest[at++] = val;
        }
    }
    return total;
}

nb::tuple typeCheck(nb::handle tpObj)
{
    if (!PyType_Check(tpObj.ptr()))
    {
        PyErr_SetString(PyExc_TypeError, "type_check: expected a type");
        throwPythonError();
    }
    char const* reason = nullptr;
    int const plain = typeIsPlainUpdate(reinterpret_cast<PyTypeObject*>(tpObj.ptr()), &reason);
    if (plain < 0)
    {
        throwPythonError();
    }
    return nb::make_tuple(plain != 0, nb::str(plain != 0 ? "" : (reason != nullptr ? reason : "not plain")));
}

nb::dict counters()
{
    auto const& state = getState();
    nb::dict out;
    out["native_calls"] = state.nativeCalls;
    out["declines"] = state.declines;
    out["scan2_calls"] = state.scan2Calls;
    out["scan2_matched"] = state.scan2Matched;
    out["scan2_generic_types"] = state.scan2Generic;
    return out;
}

} // namespace

void initBindings(nb::module_& m)
{
    getNames();

    m.attr("ABI_VERSION") = nb::int_(kSpecHostAbiVersion);
    m.attr("ABI_TAG") = nb::str(kSpecHostAbiTag);

    m.def("fused_update", &fusedUpdate, nb::arg("requests"), nb::arg("new_tokens_addr"), nb::arg("lens_addr"),
        nb::arg("drafts_addr"), nb::arg("num_slots"), nb::arg("path_len"), nb::arg("draft_width"),
        nb::arg("runtime_draft_len"), nb::arg("draft_lens").none(), nb::arg("fold_max").none(), nb::arg("max_seq_len"),
        nb::arg("max_accepted_path_len"), nb::arg("complete"), nb::arg("end_reason"), nb::arg("length_reason"),
        nb::arg("stop_words_fn").none(), nb::arg("fold_fn").none(), nb::arg("queue").none(), nb::arg("native_type"),
        nb::arg("beam_idx"), nb::arg("rows").none() = nb::none(),
        "Update speculative sampler requests in one native pass; returns (done, decline_reason).");

    m.def("scan_sample", &scanSample, nb::arg("requests"), "One-pass request scan for speculative sampling launch.");

    m.def("scan_sample2", &scanSample2, nb::arg("requests"), nb::arg("rows").none() = nb::none(), nb::arg("count") = 0,
        nb::arg("check_verify_len") = true, nb::arg("check_outputs") = true,
        "Request scan with direct instance-dict reads and optional staged-slot match.");

    m.def("pack_slots", &packSlots, nb::arg("requests"), nb::arg("count"), nb::arg("dest_addr"),
        "Write py_seq_slot of the first count requests as int64 to dest_addr.");

    m.def("pack_int32", &packInt32, nb::arg("lists"), nb::arg("dest_addr"), nb::arg("total"),
        "Check (dest_addr == 0) or write the int32 concatenation of exact int lists.");

    m.def("type_check", &typeCheck, nb::arg("tp"), "Return (plain, reason) from the fused_update plain-type check.");

    m.def("counters", &counters, "Return per-process native call and decline counters.");
}

} // namespace tensorrt_llm::nanobind::spec_host
