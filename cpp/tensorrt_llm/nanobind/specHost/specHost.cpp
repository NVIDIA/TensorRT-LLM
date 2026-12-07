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

// Native C++17 host loops for one-model speculative sampling and PyExecutor bookkeeping.
// Direct instance __dict__ access is gated on a per-type-version-tag "plain" check.

#include "tensorrt_llm/nanobind/specHost/specHost.h"

#include <Python.h>
#include <nanobind/nanobind.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace nb = nanobind;

namespace tensorrt_llm::nanobind::spec_host
{
namespace
{

constexpr int kSpecHostAbiVersion = 1;
constexpr char const* kSpecHostAbiTag = "trtllm-spec-host-v1";
constexpr int kPlainCacheSize = 16;
constexpr int64_t kSafeAddBound = int64_t{1} << 60;

[[noreturn]] void throwPyErr()
{
    if (!PyErr_Occurred())
    {
        PyErr_SetString(PyExc_RuntimeError, "spec_host: unexpected CPython API failure");
    }
    throw nb::python_error();
}

nb::object checkRef(PyObject* ptr)
{
    if (ptr == nullptr)
    {
        throwPyErr();
    }
    return nb::steal<nb::object>(ptr);
}

void checkOk(int rc)
{
    if (rc < 0)
    {
        throwPyErr();
    }
}

void raiseIf(bool cond, PyObject* exc, char const* msg)
{
    if (cond)
    {
        PyErr_SetString(exc, msg);
        throwPyErr();
    }
}

struct InternedNames
{
    std::array<PyObject*, 9> common{};
    std::array<PyObject*, 10> upd{};
    std::array<PyObject*, 4> scan{};
    std::array<PyObject*, 6> acc{};
    std::array<PyObject*, 4> filt{};
    PyObject* zeroInt{nullptr};
};

InternedNames const& getNames()
{
    static InternedNames const sNames = []()
    {
        auto intern = [](auto const& src, auto& dst)
        {
            for (size_t i = 0; i < src.size(); ++i)
            {
                dst[i] = checkRef(PyUnicode_InternFromString(src[i])).release().ptr();
            }
        };
        InternedNames r{};
        intern(std::array{"state", "get_num_tokens", "add_new_token", "finish_by", "state_value", "is_finished",
                   "streaming", "is_generation_only_request", "return_perf_metrics"},
            r.common);
        intern(std::array{"py_seq_slot", "py_max_new_tokens", "py_orig_prompt_len", "py_stop_words_list", "py_end_id",
                   "py_num_accepted_draft_tokens", "py_rewind_len", "py_draft_tokens", "py_decoding_iter",
                   "py_num_draft_tokens_verified"},
            r.upd);
        intern(std::array{"py_seq_slot", "py_draft_tokens", "py_draft_tokens_effective_len", "py_verify_len"}, r.scan);
        intern(std::array{"py_num_draft_tokens_verified", "py_num_accepted_draft_tokens", "py_total_draft_tokens",
                   "py_total_accepted_draft_tokens", "py_per_pos_drafted", "py_per_pos_accepted"},
            r.acc);
        intern(
            std::array{"is_attention_dp_dummy", "py_kv_transfer_timed_out", "py_decoding_iter", "py_gen_first_emitted"},
            r.filt);
        r.zeroInt = checkRef(PyLong_FromLong(0)).release().ptr();
        return r;
    }();
    return sNames;
}

struct SpecHostState
{
    struct PlainCache
    {
        std::array<PyTypeObject*, kPlainCacheSize> type{};
        std::array<unsigned int, kPlainCacheSize> tag{};
        int count{0};
    };

    PlainCache plainUpdate{}, plainScan{}, plainAcc{}, plainFilter{};
    uint64_t nativeCalls{0}, declines{0}, scan2Calls{0}, scan2Generic{0};
    uint64_t accumulateCalls{0}, filterCalls{0}, filterGeneric{0};
};

SpecHostState& getState()
{
    static SpecHostState sState;
    return sState;
}

bool typeIsPlainFor(
    PyTypeObject* tp, PyObject* const* names, size_t nNames, SpecHostState::PlainCache& cache, char const** reason)
{
    bool const tagged = (tp->tp_flags & Py_TPFLAGS_VALID_VERSION_TAG) != 0 && tp->tp_version_tag != 0;
    int existingSlot = -1;
    for (int i = 0; tagged && i < cache.count; ++i)
    {
        if (cache.type[i] == tp && cache.tag[i] == tp->tp_version_tag)
        {
            return true;
        }
        if (cache.type[i] == tp)
        {
            existingSlot = i;
        }
    }
#if defined(Py_TPFLAGS_MANAGED_DICT)
    bool const hasDict = (tp->tp_flags & Py_TPFLAGS_MANAGED_DICT) != 0 || tp->tp_dictoffset != 0;
#else
    bool const hasDict = tp->tp_dictoffset != 0;
#endif
    char const* const fail = tp->tp_getattro != PyObject_GenericGetAttr
        ? "type overrides attribute lookup (__getattribute__ / __getattr__)"
        : tp->tp_setattro != PyObject_GenericSetAttr            ? "type overrides __setattr__"
        : !hasDict                                              ? "instances have no __dict__"
        : (tp->tp_mro == nullptr || !PyTuple_Check(tp->tp_mro)) ? "type has no MRO"
                                                                : nullptr;
    if (fail != nullptr)
    {
        *reason = fail;
        return false;
    }
    for (Py_ssize_t j = 0, mroLen = PyTuple_GET_SIZE(tp->tp_mro); j < mroLen; ++j)
    {
        PyObject* const base = PyTuple_GET_ITEM(tp->tp_mro, j);
        if (!PyType_Check(base))
        {
            continue;
        }
#if PY_VERSION_HEX >= 0x030C0000
        nb::object baseDict = nb::steal<nb::object>(PyType_GetDict(reinterpret_cast<PyTypeObject*>(base)));
#else
        nb::object baseDict = nb::borrow<nb::object>(reinterpret_cast<PyTypeObject*>(base)->tp_dict);
#endif
        checkOk(!baseDict.is_valid() && PyErr_Occurred() ? -1 : 0);
        for (size_t k = 0; baseDict.is_valid() && k < nNames; ++k)
        {
            if (PyDict_GetItemWithError(baseDict.ptr(), names[k]) != nullptr)
            {
                *reason = "a class in the MRO defines one of the fields (property / slot / descriptor / class attr)";
                return false;
            }
            checkOk(PyErr_Occurred() ? -1 : 0);
        }
    }
    if (tagged)
    {
        int const slot = existingSlot >= 0  ? existingSlot
            : cache.count < kPlainCacheSize ? cache.count++
                                            : static_cast<int>(tp->tp_version_tag % kPlainCacheSize);
        cache.type[slot] = tp;
        cache.tag[slot] = tp->tp_version_tag;
    }
    return true;
}

PyObject* resolveExactDict(PyObject* req, PyTypeObject*& lastType, bool& plain, PyObject* const* fields, size_t nFields,
    SpecHostState::PlainCache& cache, nb::object& dictOwner, uint64_t* genericCounter = nullptr)
{
    if (PyTypeObject* const tp = Py_TYPE(req); tp != lastType)
    {
        char const* reason = nullptr;
        plain = typeIsPlainFor(tp, fields, nFields, cache, &reason);
        if (!plain && genericCounter != nullptr)
        {
            ++(*genericCounter);
        }
        lastType = tp;
    }
    if (!plain)
    {
        return nullptr;
    }
    dictOwner = checkRef(PyObject_GenericGetDict(req, nullptr));
    return PyDict_CheckExact(dictOwner.ptr()) ? dictOwner.ptr() : nullptr;
}

bool tryPyLongToI64(PyObject* obj, int64_t& out)
{
    bool const exact = PyLong_CheckExact(obj);
#if PY_VERSION_HEX >= 0x030C0000
    if (exact && PyUnstable_Long_IsCompact(reinterpret_cast<PyLongObject*>(obj)))
    {
        out = static_cast<int64_t>(PyUnstable_Long_CompactValue(reinterpret_cast<PyLongObject*>(obj)));
        return true;
    }
#endif
    nb::object keep = exact ? nb::object() : nb::borrow<nb::object>(obj);
    long long const raw = PyLong_AsLongLong(obj);
    if (raw == -1 && PyErr_Occurred())
    {
        return false;
    }
    out = static_cast<int64_t>(raw);
    return true;
}

int64_t pyLongToI64(PyObject* obj)
{
    int64_t out = 0;
    checkOk(tryPyLongToI64(obj, out) ? 0 : -1);
    return out;
}

PyObject* lookupField(PyObject* obj, PyObject* exactDict, PyObject* key, nb::object& owner, bool clearOnErr = false)
{
    if (PyObject* const val = exactDict != nullptr ? PyDict_GetItemWithError(exactDict, key) : nullptr; val != nullptr)
    {
        return val;
    }
    if (!PyErr_Occurred())
    {
        if (PyObject* const raw = PyObject_GetAttr(obj, key); raw != nullptr)
        {
            owner = nb::steal<nb::object>(raw);
            return raw;
        }
    }
    checkOk(clearOnErr ? (PyErr_Clear(), 0) : -1);
    return nullptr;
}

void fieldSet(PyObject* obj, PyObject* exactDict, PyObject* key, PyObject* val)
{
    checkOk(exactDict != nullptr ? PyDict_SetItem(exactDict, key, val) : PyObject_SetAttr(obj, key, val));
}

nb::object addDelta(PyObject* x, int64_t delta)
{
    if (PyLong_CheckExact(x) && delta < kSafeAddBound && delta > -kSafeAddBound)
    {
        if (int64_t val = 0; tryPyLongToI64(x, val) && val < kSafeAddBound && val > -kSafeAddBound)
        {
            return checkRef(PyLong_FromLongLong(static_cast<long long>(val + delta)));
        }
        PyErr_Clear();
    }
    nb::object keep = nb::borrow<nb::object>(x);
    return checkRef(PyNumber_InPlaceAdd(x, checkRef(PyLong_FromLongLong(static_cast<long long>(delta))).ptr()));
}

void bumpPrefix(PyObject* lst, Py_ssize_t count, PyObject* zeroInt)
{
    nb::object lstRef = nb::borrow<nb::object>(lst);
    bool const exact = PyList_CheckExact(lst);
    Py_ssize_t const n = exact ? PyList_GET_SIZE(lst) : PySequence_Size(lst);
    checkOk(n < 0 ? -1 : 0);
    for (Py_ssize_t i = n; i < count; ++i)
    {
        exact ? checkOk(PyList_Append(lst, zeroInt))
              : (void) checkRef(PyObject_CallMethod(lst, "append", "O", zeroInt));
    }
    for (Py_ssize_t pos = 0; pos < count; ++pos)
    {
        raiseIf(exact && pos >= PyList_GET_SIZE(lst), PyExc_RuntimeError, "spec_host: list mutated during iteration");
        checkOk(exact ? PyList_SetItem(lst, pos, addDelta(PyList_GET_ITEM(lst, pos), 1).release().ptr())
                      : PySequence_SetItem(lst, pos, addDelta(checkRef(PySequence_GetItem(lst, pos)).ptr(), 1).ptr()));
    }
}

nb::object makeInt32List(int32_t const* base, int64_t stride, int64_t count)
{
    nb::object out = checkRef(PyList_New(static_cast<Py_ssize_t>(count)));
    for (int64_t i = 0; i < count; ++i)
    {
        PyList_SET_ITEM(
            out.ptr(), static_cast<Py_ssize_t>(i), checkRef(PyLong_FromLong(base[i * stride])).release().ptr());
    }
    return out;
}

struct FusedUpdateContext
{
    int32_t const *newTokens, *lens, *drafts;
    int64_t numSlots, pathLen, draftWidth, runtimeDraftLen, draftKeep;
    PyObject* draftLens;
    int64_t maxSeqLen, maxAcceptedPathLen;
    PyObject *complete, *endReason, *lengthReason, *stopWordsFn, *beamObj;
};

int64_t findEndTokenIndex(FusedUpdateContext const& ctx, int64_t seqSlot, int64_t limit, PyObject* endObj)
{
    int64_t endId = 0;
    bool const exactInt = endObj != Py_None && PyLong_CheckExact(endObj);
    if (endObj == Py_None || (exactInt && !tryPyLongToI64(endObj, endId)))
    {
        PyErr_Clear();
        return limit;
    }
    nb::object endRef = exactInt ? nb::object() : nb::borrow<nb::object>(endObj);
    for (int64_t i = 0; i < limit; ++i)
    {
        int32_t const tok = ctx.newTokens[i * ctx.numSlots + seqSlot];
        int const eq = exactInt ? (static_cast<int64_t>(tok) == endId ? 1 : 0)
                                : PyObject_RichCompareBool(checkRef(PyLong_FromLong(tok)).ptr(), endObj, Py_EQ);
        checkOk(eq);
        if (eq != 0)
        {
            return i;
        }
    }
    return limit;
}

void updateOneRequest(PyObject* req, PyObject* exactDict, Py_ssize_t idx, FusedUpdateContext const& ctx)
{
    auto const& c = getNames().common;
    auto const& u = getNames().upd;
    auto call2 = [&](PyObject* name, PyObject* a1, PyObject* a2)
    {
        PyObject* args[3] = {req, a1, a2};
        checkRef(PyObject_VectorcallMethod(name, args, 3U | PY_VECTORCALL_ARGUMENTS_OFFSET, nullptr));
    };
    nb::object st = checkRef(PyObject_GetAttr(req, c[0]));
    int const isComplete = st.ptr() == ctx.complete ? 1 : PyObject_RichCompareBool(st.ptr(), ctx.complete, Py_EQ);
    checkOk(isComplete);
    if (isComplete != 0)
    {
        return;
    }

    nb::object slotOwner, maxNewOwn, promptOwn, stopOwner, endOwner, iterOwn;
    PyObject* const slotObj = lookupField(req, exactDict, u[0], slotOwner);
    raiseIf(slotObj == Py_None, PyExc_AssertionError, "seq_slot must not be None");
    int64_t seqSlot = pyLongToI64(slotObj);
    seqSlot += seqSlot < 0 ? ctx.numSlots : 0;
    raiseIf(seqSlot < 0 || seqSlot >= ctx.numSlots, PyExc_IndexError, "list index out of range");

    int64_t const numNewTokens = static_cast<int64_t>(ctx.lens[seqSlot]);
    if (numNewTokens < 0 || numNewTokens > ctx.maxAcceptedPathLen || numNewTokens > ctx.pathLen)
    {
        bool const overMax = numNewTokens > ctx.maxAcceptedPathLen;
        PyErr_Format(numNewTokens < 0 ? PyExc_ValueError : (overMax ? PyExc_AssertionError : PyExc_ValueError),
            numNewTokens < 0 ? "spec_host: negative new_tokens_lens %lld"
                : overMax    ? "accepted %lld tokens in one step, but new_tokens is sized for %lld"
                             : "spec_host: accepted %lld tokens exceeds path_len %lld",
            static_cast<long long>(numNewTokens),
            static_cast<long long>(overMax ? ctx.maxAcceptedPathLen : ctx.pathLen));
        throwPyErr();
    }

    PyObject* ntArgs[2] = {req, ctx.beamObj};
    int64_t const numTokens = pyLongToI64(
        checkRef(PyObject_VectorcallMethod(c[1], ntArgs, 2U | PY_VECTORCALL_ARGUMENTS_OFFSET, nullptr)).ptr());
    int64_t const room = std::min(pyLongToI64(lookupField(req, exactDict, u[1], maxNewOwn))
            - (numTokens - pyLongToI64(lookupField(req, exactDict, u[2], promptOwn))),
        ctx.maxSeqLen - numTokens);
    PyObject* const swObj = lookupField(req, exactDict, u[3], stopOwner);
    int const hasStopWords = (swObj == Py_None || (PyList_CheckExact(swObj) && PyList_GET_SIZE(swObj) == 0))
        ? 0
        : PyObject_IsTrue(nb::borrow<nb::object>(swObj).ptr());
    checkOk(hasStopWords);

    if (numNewTokens > 0 && hasStopWords != 0)
    {
        nb::object toks = makeInt32List(ctx.newTokens + seqSlot, ctx.numSlots, numNewTokens);
        checkRef(PyObject_CallFunctionObjArgs(ctx.stopWordsFn, req, toks.ptr(),
            checkRef(PyLong_FromLongLong(static_cast<long long>(numNewTokens))).ptr(),
            checkRef(PyLong_FromLongLong(static_cast<long long>(room))).ptr(), ctx.beamObj, nullptr));
    }
    else if (numNewTokens > 0)
    {
        int64_t const scanLim = std::min(numNewTokens, std::max<int64_t>(room, 1));
        int64_t stopAt = findEndTokenIndex(ctx, seqSlot, scanLim, lookupField(req, exactDict, u[4], endOwner));
        PyObject* reason = stopAt < scanLim ? ctx.endReason : nullptr;
        int64_t const lengthAt = room > 0 ? room - 1 : 0;
        if (lengthAt < numNewTokens && (reason == nullptr || lengthAt < stopAt))
        {
            stopAt = lengthAt;
            reason = ctx.lengthReason;
        }
        for (int64_t i = 0, numAdded = reason == nullptr ? numNewTokens : stopAt + 1; i < numAdded; ++i)
        {
            call2(c[2], checkRef(PyLong_FromLong(ctx.newTokens[i * ctx.numSlots + seqSlot])).ptr(), ctx.beamObj);
        }
        if (reason != nullptr)
        {
            call2(c[3], reason, ctx.beamObj);
        }
    }

    int64_t const numAccepted = numNewTokens - 1;
    int64_t draftedLen = 0;
    if (ctx.draftLens != Py_None)
    {
        bool const exactDl = PyList_CheckExact(ctx.draftLens);
        raiseIf(exactDl && idx >= PyList_GET_SIZE(ctx.draftLens), PyExc_IndexError, "fused_update: draft_lens mutated");
        draftedLen = pyLongToI64(
            exactDl ? PyList_GET_ITEM(ctx.draftLens, idx) : checkRef(PySequence_GetItem(ctx.draftLens, idx)).ptr());
    }
    for (auto const& [key, v] :
        std::array{std::pair{u[5], numAccepted}, std::pair{u[9], std::min(draftedLen, ctx.runtimeDraftLen)},
            std::pair{u[6], ctx.runtimeDraftLen - numAccepted}})
    {
        fieldSet(req, exactDict, key, checkRef(PyLong_FromLongLong(static_cast<long long>(v))).ptr());
    }
    fieldSet(req, exactDict, u[7],
        (ctx.draftKeep > 0 ? makeInt32List(ctx.drafts + seqSlot * ctx.draftWidth, 1, ctx.draftKeep)
                           : checkRef(PyList_New(0)))
            .ptr());
    fieldSet(req, exactDict, u[8], addDelta(lookupField(req, exactDict, u[8], iterOwn), 1).ptr());
}

nb::tuple fusedUpdate(nb::handle requestsObj, uintptr_t newTokensAddr, uintptr_t lensAddr, uintptr_t draftsAddr,
    int64_t numSlots, int64_t pathLen, int64_t draftWidth, int64_t runtimeDraftLen, nb::handle draftLensObj,
    int64_t maxSeqLen, int64_t maxAcceptedPathLen, nb::handle completeObj, nb::handle endReasonObj,
    nb::handle lengthReasonObj, nb::handle stopWordsFnObj, nb::handle beamObj)
{
    PyObject* const requests = requestsObj.ptr();
    raiseIf(!PyList_CheckExact(requests), PyExc_TypeError, "fused_update: requests must be a list");
    int64_t const draftKeep = std::min(runtimeDraftLen, draftWidth);
    auto const* const nt = reinterpret_cast<int32_t const*>(newTokensAddr);
    auto const* const lens = reinterpret_cast<int32_t const*>(lensAddr);
    auto const* const drafts = reinterpret_cast<int32_t const*>(draftsAddr);
    raiseIf(nt == nullptr || lens == nullptr || (draftKeep > 0 && drafts == nullptr) || numSlots <= 0 || pathLen <= 0
            || draftWidth < 0 || runtimeDraftLen < 0 || maxAcceptedPathLen <= 0,
        PyExc_ValueError, "fused_update: bad buffer description");

    FusedUpdateContext const ctx{nt, lens, drafts, numSlots, pathLen, draftWidth, runtimeDraftLen, draftKeep,
        draftLensObj.ptr(), maxSeqLen, maxAcceptedPathLen, completeObj.ptr(), endReasonObj.ptr(), lengthReasonObj.ptr(),
        stopWordsFnObj.ptr(), beamObj.ptr()};
    Py_ssize_t const n = PyList_GET_SIZE(requests);
    if (ctx.draftLens != Py_None)
    {
        Py_ssize_t const draftLensSize = PySequence_Size(ctx.draftLens);
        checkOk(draftLensSize < 0 ? -1 : 0);
        raiseIf(draftLensSize < n, PyExc_IndexError, "fused_update: draft_lens shorter than requests");
    }

    auto const& u = getNames().upd;
    auto& state = getState();
    PyTypeObject* lastType = nullptr;
    for (Py_ssize_t i = 0; i < n; ++i)
    {
        PyTypeObject* const tp = Py_TYPE(PyList_GET_ITEM(requests, i));
        char const* reason = nullptr;
        if (tp != lastType && !typeIsPlainFor(tp, u.data(), u.size(), state.plainUpdate, &reason))
        {
            ++state.declines;
            return nb::make_tuple(false, nb::str(reason != nullptr ? reason : "not plain"));
        }
        lastType = tp;
    }

    ++state.nativeCalls;
    for (Py_ssize_t idx = 0; idx < n; ++idx)
    {
        raiseIf(idx >= PyList_GET_SIZE(requests), PyExc_RuntimeError,
            "fused_update: requests list mutated during iteration");
        nb::object req = nb::borrow<nb::object>(PyList_GET_ITEM(requests, idx));
        nb::object dict = checkRef(PyObject_GenericGetDict(req.ptr(), nullptr));
        updateOneRequest(req.ptr(), PyDict_CheckExact(dict.ptr()) ? dict.ptr() : nullptr, idx, ctx);
    }
    return nb::make_tuple(true, nb::str(""));
}

nb::object computeEffectiveDraftLen(PyObject* eff, PyObject* draftObj)
{
    bool const fastDraft = draftObj == Py_None || PyList_CheckExact(draftObj);
    nb::object effRef
        = (fastDraft && (eff == Py_None || PyLong_CheckExact(eff))) ? nb::object() : nb::borrow<nb::object>(eff);
    nb::object draftRef = fastDraft ? nb::object() : nb::borrow<nb::object>(draftObj);
    Py_ssize_t const draftLen = draftObj == Py_None
        ? 0
        : (PyList_CheckExact(draftObj) ? PyList_GET_SIZE(draftObj) : PyObject_Length(draftObj));
    checkOk(draftLen < 0 ? -1 : 0);
    if (eff == Py_None)
    {
        return checkRef(PyLong_FromSsize_t(draftLen));
    }
    int64_t effVal = 0;
    if (PyLong_CheckExact(eff) && tryPyLongToI64(eff, effVal))
    {
        return static_cast<int64_t>(draftLen) < effVal ? checkRef(PyLong_FromSsize_t(draftLen))
                                                       : nb::borrow<nb::object>(eff);
    }
    PyErr_Clear();
    nb::object lenObj = checkRef(PyLong_FromSsize_t(draftLen));
    int const lt = PyObject_RichCompareBool(lenObj.ptr(), eff, Py_LT);
    checkOk(lt);
    return lt != 0 ? std::move(lenObj) : nb::borrow<nb::object>(eff);
}

nb::tuple scanSample2(nb::handle requestsObj, bool checkVerifyLen)
{
    PyObject* const requests = requestsObj.ptr();
    raiseIf(!PyList_CheckExact(requests), PyExc_TypeError, "scan_sample2: requests must be a list");
    auto const& s = getNames().scan;
    auto& state = getState();
    ++state.scan2Calls;
    Py_ssize_t const n = PyList_GET_SIZE(requests);
    nb::object lens = checkRef(PyList_New(n)), slots = checkRef(PyList_New(n));
    bool anyVerify = false, plain = false;
    PyTypeObject* lastType = nullptr;
    for (Py_ssize_t i = 0; i < n; ++i)
    {
        raiseIf(
            i >= PyList_GET_SIZE(requests), PyExc_RuntimeError, "scan_sample2: requests list mutated during iteration");
        nb::object req = nb::borrow<nb::object>(PyList_GET_ITEM(requests, i));
        nb::object dictOwner, effOwner, draftOwner, slotOwner;
        PyObject* const exactDict = resolveExactDict(
            req.ptr(), lastType, plain, s.data(), s.size(), state.plainScan, dictOwner, &state.scan2Generic);
        PyObject* const eff = lookupField(req.ptr(), exactDict, s[2], effOwner);
        PyObject* const draftObj = lookupField(req.ptr(), exactDict, s[1], draftOwner);
        PyObject* const slotObj = lookupField(req.ptr(), exactDict, s[0], slotOwner);
        PyList_SET_ITEM(slots.ptr(), i,
            (slotOwner.is_valid() ? std::move(slotOwner) : nb::borrow<nb::object>(slotObj)).release().ptr());
        PyList_SET_ITEM(lens.ptr(), i, computeEffectiveDraftLen(eff, draftObj).release().ptr());
        if (checkVerifyLen && !anyVerify)
        {
            PyObject* raw = nullptr;
            if (exactDict != nullptr)
            {
                raw = PyDict_GetItemWithError(exactDict, s[3]);
                checkOk((raw == nullptr && PyErr_Occurred()) ? -1 : 0);
                anyVerify = raw != nullptr && raw != Py_None;
            }
            else
            {
#if PY_VERSION_HEX >= 0x030D0000
                checkOk(PyObject_GetOptionalAttr(req.ptr(), s[3], &raw));
#else
                checkOk(_PyObject_LookupAttr(req.ptr(), s[3], &raw));
#endif
                anyVerify = nb::steal<nb::object>(raw).ptr() != nullptr && raw != Py_None;
            }
        }
    }
    return nb::make_tuple(std::move(lens), std::move(slots), anyVerify);
}

void fastAccumulateSpecStats(nb::handle requestsObj, int64_t maxDraftLen)
{
    auto const& names = getNames();
    auto const& a = names.acc;
    auto& state = getState();
    ++state.accumulateCalls;
    nb::object fastSeq
        = checkRef(PySequence_Fast(requestsObj.ptr(), "fast_accumulate_spec_stats: requests must be iterable"));
    bool const isList = PyList_Check(fastSeq.ptr());
    PyTypeObject* lastType = nullptr;
    bool plain = false;
    for (Py_ssize_t i = 0, n = PySequence_Fast_GET_SIZE(fastSeq.ptr()); i < n; ++i)
    {
        raiseIf(isList && i >= PyList_GET_SIZE(fastSeq.ptr()), PyExc_RuntimeError,
            "fast_accumulate_spec_stats: requests list mutated during iteration");
        nb::object req = nb::borrow<nb::object>(PySequence_Fast_ITEMS(fastSeq.ptr())[i]);
        nb::object dictOwner, vOwn, aOwn, ppdOwner, ppaOwner;
        PyObject* const exactDict
            = resolveExactDict(req.ptr(), lastType, plain, a.data(), a.size(), state.plainAcc, dictOwner);
        int64_t const draftedStep = pyLongToI64(lookupField(req.ptr(), exactDict, a[0], vOwn));
        if (draftedStep <= 0)
        {
            continue;
        }
        fieldSet(req.ptr(), exactDict, a[0], names.zeroInt);
        int64_t const numAccepted = pyLongToI64(lookupField(req.ptr(), exactDict, a[1], aOwn));
        int64_t const drafted = (maxDraftLen > 0 && draftedStep > maxDraftLen) ? maxDraftLen : draftedStep;
        for (auto const& [key, delta] : std::array{std::pair{a[2], drafted}, std::pair{a[3], numAccepted}})
        {
            nb::object curOwn;
            fieldSet(req.ptr(), exactDict, key, addDelta(lookupField(req.ptr(), exactDict, key, curOwn), delta).ptr());
        }
        bumpPrefix(
            lookupField(req.ptr(), exactDict, a[4], ppdOwner), static_cast<Py_ssize_t>(draftedStep), names.zeroInt);
        if (numAccepted > 0)
        {
            bumpPrefix(
                lookupField(req.ptr(), exactDict, a[5], ppaOwner), static_cast<Py_ssize_t>(numAccepted), names.zeroInt);
        }
    }
}

bool isSteadyNonEmitting(
    PyObject* req, PyObject* exactDict, int64_t genInProgVal, int64_t streamInterval, int64_t minStreamIter)
{
    auto const& c = getNames().common;
    auto const& f = getNames().filt;
    auto flag = [&](PyObject* dict, PyObject* key) -> int
    {
        nb::object own;
        PyObject* const t = lookupField(req, dict, key, own, /*clearOnErr=*/true);
        int const r = t == Py_False ? 0
            : t == Py_True          ? 1
            : t != nullptr          ? PyObject_IsTrue(nb::borrow<nb::object>(t).ptr())
                                    : -1;
        return r < 0 ? (PyErr_Clear(), -1) : r;
    };
    auto i64 = [&](PyObject* dict, PyObject* key, int64_t& out) -> bool
    {
        nb::object own;
        PyObject* const t = lookupField(req, dict, key, own, /*clearOnErr=*/true);
        return (t != nullptr && PyLong_CheckExact(t) && tryPyLongToI64(t, out)) ? true : (PyErr_Clear(), false);
    };
    int64_t dIter = 0, sv = 0;
    if (flag(exactDict, f[0]) != 0 || flag(exactDict, f[1]) != 0 || !i64(exactDict, f[2], dIter)
        || dIter <= minStreamIter || flag(nullptr, c[8]) != 0 || !i64(nullptr, c[4], sv) || sv != genInProgVal
        || flag(nullptr, c[5]) != 0)
    {
        return false;
    }
    int const isStreaming = flag(nullptr, c[6]);
    if (isStreaming == 0)
    {
        return true;
    }
    if (isStreaming <= 0 || streamInterval <= 1 || (dIter % streamInterval) == 0)
    {
        return false;
    }
    int const isGenOnly = flag(nullptr, c[7]);
    return isGenOnly == 0 || (isGenOnly > 0 && flag(exactDict, f[3]) > 0);
}

nb::tuple fastFilterInProgResponses(
    nb::handle activeRequestsObj, int64_t genInProgVal, int64_t streamInterval, int64_t firstContentEmitIters)
{
    auto const& f = getNames().filt;
    auto& state = getState();
    ++state.filterCalls;
    PyObject* const lst = activeRequestsObj.ptr();
    raiseIf(!PyList_CheckExact(lst), PyExc_TypeError, "fast_filter_in_prog_responses: active_requests must be a list");
    int64_t const minStreamIter = std::max<int64_t>(1, firstContentEmitIters);
    nb::list fastRequests, slowIndices;
    PyTypeObject* lastType = nullptr;
    bool plain = false;
    for (Py_ssize_t i = 0, n = PyList_GET_SIZE(lst); i < n; ++i)
    {
        raiseIf(i >= PyList_GET_SIZE(lst), PyExc_RuntimeError,
            "fast_filter_in_prog_responses: active_requests list mutated during iteration");
        nb::object req = nb::borrow<nb::object>(PyList_GET_ITEM(lst, i));
        nb::object dictOwner;
        PyObject* const exactDict = streamInterval > 0 ? resolveExactDict(req.ptr(), lastType, plain, f.data(),
                                        f.size(), state.plainFilter, dictOwner, &state.filterGeneric)
                                                       : nullptr;
        bool const fast = streamInterval > 0
            && isSteadyNonEmitting(req.ptr(), exactDict, genInProgVal, streamInterval, minStreamIter);
        checkOk(fast ? PyList_Append(fastRequests.ptr(), req.ptr())
                     : PyList_Append(slowIndices.ptr(), checkRef(PyLong_FromSsize_t(i)).ptr()));
    }
    return nb::make_tuple(fastRequests, slowIndices);
}

} // namespace

void initBindings(nb::module_& m)
{
    getNames();
    m.attr("ABI_VERSION") = nb::int_(kSpecHostAbiVersion);
    m.attr("ABI_TAG") = nb::str(kSpecHostAbiTag);
    m.def("fused_update", &fusedUpdate, nb::arg("requests"), nb::arg("new_tokens_addr"), nb::arg("lens_addr"),
        nb::arg("drafts_addr"), nb::arg("num_slots"), nb::arg("path_len"), nb::arg("draft_width"),
        nb::arg("runtime_draft_len"), nb::arg("draft_lens").none(), nb::arg("max_seq_len"),
        nb::arg("max_accepted_path_len"), nb::arg("complete"), nb::arg("end_reason"), nb::arg("length_reason"),
        nb::arg("stop_words_fn").none(), nb::arg("beam_idx"));
    m.def("scan_sample2", &scanSample2, nb::arg("requests"), nb::arg("check_verify_len") = true);
    m.def("fast_accumulate_spec_stats", &fastAccumulateSpecStats, nb::arg("requests"), nb::arg("max_draft_len"));
    m.def("fast_filter_in_prog_responses", &fastFilterInProgResponses, nb::arg("active_requests"),
        nb::arg("gen_in_prog_val"), nb::arg("stream_interval"), nb::arg("first_content_emit_iters") = 1);
    m.def(
        "type_check",
        [](nb::handle tpObj)
        {
            raiseIf(!PyType_Check(tpObj.ptr()), PyExc_TypeError, "type_check: expected a type");
            auto const& u = getNames().upd;
            char const* reason = nullptr;
            bool const plain = typeIsPlainFor(
                reinterpret_cast<PyTypeObject*>(tpObj.ptr()), u.data(), u.size(), getState().plainUpdate, &reason);
            return nb::make_tuple(plain, nb::str(plain ? "" : (reason != nullptr ? reason : "not plain")));
        },
        nb::arg("tp"));
    m.def("counters",
        []()
        {
            auto const& s = getState();
            nb::dict out;
            for (auto const& [k, v] : std::array{std::pair{"native_calls", s.nativeCalls},
                     std::pair{"declines", s.declines}, std::pair{"scan2_calls", s.scan2Calls},
                     std::pair{"scan2_generic_types", s.scan2Generic}, std::pair{"accumulate_calls", s.accumulateCalls},
                     std::pair{"filter_calls", s.filterCalls}, std::pair{"filter_generic_types", s.filterGeneric}})
            {
                out[k] = v;
            }
            return out;
        });
}

} // namespace tensorrt_llm::nanobind::spec_host
