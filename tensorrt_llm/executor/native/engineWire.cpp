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

// Native codec of the trtllm.engine.v1 wire. It mirrors
// tensorrt_llm/contracts/engine/v1/wire_codec.py (encode_frame / decode_frame)
// byte for byte, and parses or builds the ClientMessage / ServerMessage envelopes.
// Every function reads its Python arguments while holding the GIL, then releases
// the GIL for column packing, validation, protobuf parsing and serialization.

#include "engineWire.h"

#include "engine/v1/output.pb.h"
#include "engine/v1/request.pb.h"
#include "engine/v1/session.pb.h"

#include <google/protobuf/runtime_version.h>

#include <nanobind/nanobind.h>

#include <Python.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <istream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#if !defined(TRTLLM_ENGINE_WIRE_STANDALONE_MODULE)
#include "tensorrt_llm/executor/serialization.h"
#endif

static_assert(std::endian::native == std::endian::little,
    "engineWire packs little-endian columns with memcpy and needs a little-endian target");

namespace nb = ::nanobind;
namespace pbv1 = ::trtllm::engine::v1;

namespace tensorrt_llm::nanobind::engine_wire
{
namespace
{

// RowFlag bits and sentinels of common.proto / output.proto, as in wire_codec.py.
constexpr uint32_t kRowFlagFirstRow = 1;
constexpr uint32_t kRowFlagSeqFinal = 2;
constexpr uint32_t kRowFlagRequestDone = 4;
constexpr uint32_t kRowFlagHasExtra = 8;
constexpr uint32_t kRowFlagHasLogprobs = 16;
constexpr uint32_t kRowFlagOmitFirstLogprob = 32;
constexpr int32_t kNoStopIndex = -1;
constexpr uint32_t kNoReplaceFrom = 0xFFFFFFFFU;
constexpr uint32_t kNoExtraIndex = 0xFFFFFFFFU;
// Maximum valid FinishReason enum value defined by common.proto (0..7);
// FINISH_REASON_ERROR (6) and FINISH_REASON_CONTEXT_DONE (7) require the full Python path.
constexpr uint8_t kFinishReasonError = 6U;
constexpr uint8_t kFinishReasonContextDone = 7U;
constexpr uint8_t kMaxKnownFinishReason = 7U;

// Field numbers of the repeated message fields of Frame that are appended to the
// serialized columns, and of the payloads of ClientMessage / ServerMessage.
constexpr uint32_t kFrameExtrasField = 40;
constexpr uint32_t kFrameAcksField = 50;
constexpr uint32_t kFrameIterationStatsField = 51;
constexpr uint32_t kFrameLoraSetChangedField = 52;
constexpr uint32_t kServerMessageFrameField = 2;
constexpr uint32_t kClientMessageSubmitBatchField = 2;
constexpr uint32_t kSubmitBatchRequestsField = 1;
constexpr uint32_t kSubmitBatchConsumedFrameSeqField = 2;

// Maximum protobuf length-delimited header for a low field number (1-byte tag + 10-byte varint).
constexpr size_t kMaxLengthDelimitedHeaderBytes = 11;

//! Raised as a Python ValueError: malformed wire bytes or inconsistent columns.
class WireError : public std::invalid_argument
{
public:
    using std::invalid_argument::invalid_argument;
};

[[noreturn]] void throwPythonError()
{
    throw nb::python_error();
}

[[noreturn]] void raise(PyObject* type, std::string const& message)
{
    PyErr_SetString(type, message.c_str());
    throwPythonError();
}

// ---------------------------------------------------------------------------
// Varint / tag helpers for the raw parts of the wire
// ---------------------------------------------------------------------------

void appendVarint(std::string& out, uint64_t value)
{
    while (value >= 0x80)
    {
        out.push_back(static_cast<char>((value & 0x7F) | 0x80));
        value >>= 7;
    }
    out.push_back(static_cast<char>(value));
}

void appendLengthDelimited(std::string& out, uint32_t field, std::string_view payload)
{
    appendVarint(out, (static_cast<uint64_t>(field) << 3) | 2U);
    appendVarint(out, payload.size());
    out.append(payload.data(), payload.size());
}

template <typename T>
std::string packColumn(std::vector<T> const& values)
{
    std::string out;
    if (!values.empty())
    {
        out.resize(values.size() * sizeof(T));
        std::memcpy(out.data(), values.data(), out.size());
    }
    return out;
}

uint32_t checkedUint32(uint64_t value, char const* what)
{
    if (value > std::numeric_limits<uint32_t>::max())
    {
        throw std::overflow_error(std::string(what) + " exceeds uint32_t range");
    }
    return static_cast<uint32_t>(value);
}

// ---------------------------------------------------------------------------
// Python value extraction (GIL held). The conversions follow the array module
// type codes wire_codec.py packs with: integers go through __index__ and raise
// OverflowError when out of range, floats go through PyFloat_AsDouble.
// ---------------------------------------------------------------------------

class Ref
{
public:
    Ref() = default;

    explicit Ref(PyObject* obj)
        : mObj(obj)
    {
    }

    Ref(Ref const&) = delete;
    Ref& operator=(Ref const&) = delete;

    Ref(Ref&& other) noexcept
        : mObj(other.mObj)
    {
        other.mObj = nullptr;
    }

    Ref& operator=(Ref&& other) noexcept
    {
        if (this != &other)
        {
            Py_XDECREF(mObj);
            mObj = other.mObj;
            other.mObj = nullptr;
        }
        return *this;
    }

    ~Ref()
    {
        Py_XDECREF(mObj);
    }

    PyObject* get() const
    {
        return mObj;
    }

    PyObject* checked() const
    {
        if (mObj == nullptr)
        {
            throwPythonError();
        }
        return mObj;
    }

    PyObject* release()
    {
        PyObject* obj = mObj;
        mObj = nullptr;
        return obj;
    }

private:
    PyObject* mObj{nullptr};
};

int64_t toInt64(PyObject* obj, int64_t lo, int64_t hi, char const* what)
{
    PyObject* longObj = obj;
    Ref index;
    if (!PyLong_CheckExact(obj))
    {
        index = Ref(PyNumber_Index(obj));
        longObj = index.checked();
    }
    int overflow = 0;
    long long value = PyLong_AsLongLongAndOverflow(longObj, &overflow);
    if (value == -1 && PyErr_Occurred())
    {
        throwPythonError();
    }
    if (overflow != 0 || value < lo || value > hi)
    {
        raise(PyExc_OverflowError, std::string(what) + " is out of range");
    }
    return value;
}

uint64_t toUint64(PyObject* obj, char const* what)
{
    PyObject* longObj = obj;
    Ref index;
    if (!PyLong_CheckExact(obj))
    {
        index = Ref(PyNumber_Index(obj));
        longObj = index.checked();
    }
    unsigned long long value = PyLong_AsUnsignedLongLong(longObj);
    if (value == static_cast<unsigned long long>(-1) && PyErr_Occurred())
    {
        if (PyErr_ExceptionMatches(PyExc_OverflowError))
        {
            PyErr_Clear();
            raise(PyExc_OverflowError, std::string(what) + " is out of range");
        }
        throwPythonError();
    }
    return value;
}

uint32_t toUint32(PyObject* obj, char const* what)
{
    return static_cast<uint32_t>(toInt64(obj, 0, std::numeric_limits<uint32_t>::max(), what));
}

int32_t toInt32(PyObject* obj, char const* what)
{
    return static_cast<int32_t>(
        toInt64(obj, std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max(), what));
}

double toDouble(PyObject* obj)
{
    if (PyFloat_CheckExact(obj))
    {
        return PyFloat_AS_DOUBLE(obj);
    }
    double value = PyFloat_AsDouble(obj);
    if (value == -1.0 && PyErr_Occurred())
    {
        throwPythonError();
    }
    return value;
}

//! float(obj): what wire_codec.py applies to cum_logprob and top-k logprobs.
double toPyFloat(PyObject* obj)
{
    if (PyFloat_CheckExact(obj))
    {
        return PyFloat_AS_DOUBLE(obj);
    }
    Ref asFloat(PyNumber_Float(obj));
    return PyFloat_AS_DOUBLE(asFloat.checked());
}

//! int(obj): what wire_codec.py applies to top-k token ids.
int32_t toPyIntInt32(PyObject* obj, char const* what)
{
    if (PyLong_CheckExact(obj))
    {
        return toInt32(obj, what);
    }
    Ref asInt(PyNumber_Long(obj));
    return toInt32(asInt.checked(), what);
}

Ref getAttr(PyObject* obj, PyObject* name)
{
    Ref value(PyObject_GetAttr(obj, name));
    value.checked();
    return value;
}

//! An immutable exact-tuple snapshot of any iterable. Exact tuples are reused
//! in place; lists and other iterables are copied into a tuple so Python
//! callbacks (__index__, __float__, SerializeToString, etc.) invoked during
//! iteration cannot resize the underlying buffer and invalidate item pointers.
Ref fastSequence(PyObject* obj, char const* what)
{
    if (PyTuple_CheckExact(obj))
    {
        return Ref(Py_NewRef(obj));
    }
    Ref seq(PySequence_Tuple(obj));
    if (seq.get() == nullptr)
    {
        if (PyErr_ExceptionMatches(PyExc_TypeError))
        {
            PyErr_SetString(PyExc_TypeError, what);
        }
        throwPythonError();
    }
    return seq;
}

//! Interned attribute names read from FrameRow-like objects.
struct Names
{
    PyObject* handle;
    PyObject* tokens;
    PyObject* finish;
    PyObject* rowFlags;
    PyObject* seq;
    PyObject* stopIndex;
    PyObject* replaceFrom;
    PyObject* cumLogprob;
    PyObject* decodingIter;
    PyObject* cachedTokens;
    PyObject* lpSampled;
    PyObject* lpRank;
    PyObject* lpTopk;
    PyObject* extra;
    PyObject* avgDecodedTokensPerIter;
    PyObject* descriptor;
    PyObject* fullName;
    PyObject* serializeToString;

    static Names const& get()
    {
        // Created once with the GIL held and kept for the life of the process.
        static Names const names = []
        {
            Names n{};
            auto intern = [](char const* s)
            {
                PyObject* o = PyUnicode_InternFromString(s);
                if (o == nullptr)
                {
                    throwPythonError();
                }
                return o;
            };
            n.handle = intern("handle");
            n.tokens = intern("tokens");
            n.finish = intern("finish");
            n.rowFlags = intern("row_flags");
            n.seq = intern("seq");
            n.stopIndex = intern("stop_index");
            n.replaceFrom = intern("replace_from");
            n.cumLogprob = intern("cum_logprob");
            n.decodingIter = intern("decoding_iter");
            n.cachedTokens = intern("cached_tokens");
            n.lpSampled = intern("lp_sampled");
            n.lpRank = intern("lp_rank");
            n.lpTopk = intern("lp_topk");
            n.extra = intern("extra");
            n.avgDecodedTokensPerIter = intern("avg_decoded_tokens_per_iter");
            n.descriptor = intern("DESCRIPTOR");
            n.fullName = intern("full_name");
            n.serializeToString = intern("SerializeToString");
            return n;
        }();
        return names;
    }
};

//! Serialized bytes of a protobuf message of type \p fullName. Accepts bytes-like
//! objects (bytes, bytearray, memoryview) as already serialized when \p allowBytes;
//! any other object must be a message of that type (TypeError otherwise, as the
//! Python repeated-field setters raise).
std::string serializeMessage(PyObject* msg, char const* fullName, bool allowBytes, bool* fromBytes = nullptr)
{
    if (fromBytes != nullptr)
    {
        *fromBytes = false;
    }
    if (allowBytes)
    {
        if (PyBytes_Check(msg))
        {
            if (fromBytes != nullptr)
            {
                *fromBytes = true;
            }
            return std::string(PyBytes_AS_STRING(msg), static_cast<size_t>(PyBytes_GET_SIZE(msg)));
        }
        if (PyByteArray_Check(msg))
        {
            if (fromBytes != nullptr)
            {
                *fromBytes = true;
            }
            size_t const size = static_cast<size_t>(PyByteArray_GET_SIZE(msg));
            return size > 0 ? std::string(PyByteArray_AS_STRING(msg), size) : std::string();
        }
        if (PyMemoryView_Check(msg))
        {
            Py_buffer view{};
            if (PyObject_GetBuffer(msg, &view, PyBUF_FULL_RO) < 0)
            {
                throwPythonError();
            }

            struct BufferGuard
            {
                Py_buffer* view;

                ~BufferGuard()
                {
                    PyBuffer_Release(view);
                }
            } guard{&view};

            if (fromBytes != nullptr)
            {
                *fromBytes = true;
            }
            if (view.len <= 0)
            {
                return {};
            }
            std::string out(static_cast<size_t>(view.len), '\0');
            if (PyBuffer_ToContiguous(out.data(), &view, view.len, 'C') < 0)
            {
                throwPythonError();
            }
            return out;
        }
    }
    Names const& names = Names::get();
    Ref descriptor(PyObject_GetAttr(reinterpret_cast<PyObject*>(Py_TYPE(msg)), names.descriptor));
    if (descriptor.get() == nullptr)
    {
        PyErr_Clear();
        raise(PyExc_TypeError, std::string("expected a ") + fullName + " message, got " + Py_TYPE(msg)->tp_name);
    }
    Ref name = getAttr(descriptor.get(), names.fullName);
    char const* actual = PyUnicode_Check(name.get()) ? PyUnicode_AsUTF8(name.get()) : nullptr;
    if (actual == nullptr || std::strcmp(actual, fullName) != 0)
    {
        PyErr_Clear();
        raise(PyExc_TypeError, std::string("expected a ") + fullName + " message, got " + Py_TYPE(msg)->tp_name);
    }
    Ref raw(PyObject_CallMethodNoArgs(msg, names.serializeToString));
    raw.checked();
    if (!PyBytes_Check(raw.get()))
    {
        raise(PyExc_TypeError, "SerializeToString() did not return bytes");
    }
    return std::string(PyBytes_AS_STRING(raw.get()), static_cast<size_t>(PyBytes_GET_SIZE(raw.get())));
}

std::vector<std::string> serializeMessages(
    PyObject* seqObj, char const* fullName, bool allowBytes, std::vector<uint8_t>* fromBytes = nullptr)
{
    std::vector<std::string> out;
    if (seqObj == nullptr || seqObj == Py_None)
    {
        return out;
    }
    Ref seq = fastSequence(seqObj, "expected a sequence of messages");
    Py_ssize_t const count = PyTuple_GET_SIZE(seq.get());
    out.reserve(static_cast<size_t>(count));
    for (Py_ssize_t i = 0; i < count; ++i)
    {
        bool isBytes = false;
        out.push_back(serializeMessage(PyTuple_GET_ITEM(seq.get(), i), fullName, allowBytes, &isBytes));
        if (fromBytes != nullptr)
        {
            fromBytes->push_back(isBytes);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Frame encode
// ---------------------------------------------------------------------------

//! Everything encode_frame reads from Python, gathered with the GIL held.
struct EncodeInput
{
    uint64_t frameSeq{0};
    uint64_t iterFirst{0};
    uint64_t iterLast{0};
    uint64_t emitTimeNs{0};
    size_t nRows{0};

    std::vector<uint64_t> handle;
    std::vector<uint32_t> seq;
    std::vector<uint32_t> tokenOffsets;
    std::vector<int32_t> tokens;
    std::vector<uint8_t> finish;
    std::vector<uint16_t> rowFlags;
    std::vector<int32_t> stopIndex;
    std::vector<uint32_t> replaceFrom;
    std::vector<double> cumLogprob;
    std::vector<uint32_t> decodingIter;
    std::vector<uint32_t> cachedTokens;
    std::vector<float> avgDecodedTokensPerIter;
    std::vector<uint32_t> extraIndex;
    std::vector<std::string> extras;
    std::vector<uint8_t> extraFromBytes;

    bool needSeq{false};
    bool needStopIndex{false};
    bool needReplaceFrom{false};
    bool needCumLogprob{false};
    bool needDecodingIter{false};
    bool needCachedTokens{false};
    bool needAvgDecodedTokensPerIter{false};
    bool needLpSampled{false};
    bool needLpRank{false};
    bool needLpTopk{false};

    // Per-row presence of the logprob lists and their values, concatenated over
    // the rows that carry them. Rows without them are filled in at packing time.
    std::vector<uint8_t> hasLpSampled;
    std::vector<uint8_t> hasLpRank;
    std::vector<uint8_t> hasLpTopk;
    std::vector<float> lpSampledValues;
    std::vector<uint32_t> lpRankValues;
    std::vector<uint32_t> lpTopkCounts;
    std::vector<int32_t> lpTopkIds;
    std::vector<float> lpTopkLogprobs;

    std::vector<std::string> acks;
    std::vector<std::string> iterationStats;
    std::vector<std::string> loraSetChanged;
    std::vector<uint8_t> acksFromBytes;
    std::vector<uint8_t> iterationStatsFromBytes;
    std::vector<uint8_t> loraSetChangedFromBytes;
};

//! Bytes given in place of a message must parse as that message. Runs without the GIL.
template <typename Message>
void checkParses(std::vector<std::string> const& items, std::vector<uint8_t> const& fromBytes, char const* what)
{
    for (size_t i = 0; i < items.size(); ++i)
    {
        if (fromBytes[i])
        {
            Message message;
            if (!message.ParseFromString(items[i]))
            {
                throw WireError(std::string(what) + " bytes do not parse");
            }
        }
    }
}

void readRow(EncodeInput& in, PyObject* row, Names const& names)
{
    in.handle.push_back(toUint64(getAttr(row, names.handle).get(), "handle"));

    Ref tokensObj = getAttr(row, names.tokens);
    Ref tokens = fastSequence(tokensObj.get(), "FrameRow.tokens must be a sequence");
    Py_ssize_t const nt = PyTuple_GET_SIZE(tokens.get());
    if (in.tokens.size() > std::numeric_limits<uint32_t>::max()
        || static_cast<uint64_t>(nt) > std::numeric_limits<uint32_t>::max() - static_cast<uint64_t>(in.tokens.size()))
    {
        throw std::overflow_error("token_offsets exceeds uint32_t range");
    }
    for (Py_ssize_t t = 0; t < nt; ++t)
    {
        in.tokens.push_back(toInt32(PyTuple_GET_ITEM(tokens.get(), t), "token"));
    }
    in.tokenOffsets.push_back(checkedUint32(in.tokens.size(), "token_offsets"));

    in.finish.push_back(static_cast<uint8_t>(toInt64(getAttr(row, names.finish).get(), 0, 255, "finish")));

    Ref extra = getAttr(row, names.extra);
    int64_t flags = toInt64(getAttr(row, names.rowFlags).get(), std::numeric_limits<int64_t>::min(),
        std::numeric_limits<int64_t>::max(), "row_flags");
    if (extra.get() != Py_None)
    {
        flags |= kRowFlagHasExtra;
        if (in.extras.size() >= kNoExtraIndex)
        {
            throw std::overflow_error("extra_index exceeds uint32_t range");
        }
        in.extraIndex.push_back(static_cast<uint32_t>(in.extras.size()));
        bool fromBytes = false;
        in.extras.push_back(serializeMessage(extra.get(), "trtllm.engine.v1.RowExtra", true, &fromBytes));
        in.extraFromBytes.push_back(fromBytes);
    }
    else
    {
        flags &= ~static_cast<int64_t>(kRowFlagHasExtra);
        in.extraIndex.push_back(kNoExtraIndex);
    }

    uint32_t const seq = toUint32(getAttr(row, names.seq).get(), "seq");
    in.needSeq |= seq != 0;
    in.seq.push_back(seq);

    int32_t const stopIndex = toInt32(getAttr(row, names.stopIndex).get(), "stop_index");
    in.needStopIndex |= stopIndex != kNoStopIndex;
    in.stopIndex.push_back(stopIndex);

    uint32_t const replaceFrom = toUint32(getAttr(row, names.replaceFrom).get(), "replace_from");
    in.needReplaceFrom |= replaceFrom != kNoReplaceFrom;
    in.replaceFrom.push_back(replaceFrom);

    Ref cum = getAttr(row, names.cumLogprob);
    if (cum.get() == Py_None)
    {
        in.cumLogprob.push_back(std::numeric_limits<double>::quiet_NaN());
    }
    else
    {
        in.needCumLogprob = true;
        in.cumLogprob.push_back(toPyFloat(cum.get()));
    }

    uint32_t const decodingIter = toUint32(getAttr(row, names.decodingIter).get(), "decoding_iter");
    in.needDecodingIter |= decodingIter != 0;
    in.decodingIter.push_back(decodingIter);

    uint32_t const cachedTokens = toUint32(getAttr(row, names.cachedTokens).get(), "cached_tokens");
    in.needCachedTokens |= cachedTokens != 0;
    in.cachedTokens.push_back(cachedTokens);

    Ref avgDecObj(PyObject_GetAttr(row, names.avgDecodedTokensPerIter));
    if (avgDecObj.get() == nullptr)
    {
        if (PyErr_ExceptionMatches(PyExc_AttributeError))
        {
            PyErr_Clear();
            in.avgDecodedTokensPerIter.push_back(std::numeric_limits<float>::quiet_NaN());
        }
        else
        {
            throwPythonError();
        }
    }
    else if (avgDecObj.get() == Py_None)
    {
        in.avgDecodedTokensPerIter.push_back(std::numeric_limits<float>::quiet_NaN());
    }
    else
    {
        in.needAvgDecodedTokensPerIter = true;
        in.avgDecodedTokensPerIter.push_back(static_cast<float>(toPyFloat(avgDecObj.get())));
    }

    auto checkLength = [nt](Py_ssize_t got, char const* what)
    {
        if (got != nt)
        {
            raise(PyExc_ValueError,
                std::string(what) + " length " + std::to_string(got) + " != tokens " + std::to_string(nt));
        }
    };

    Ref lpSampledObj = getAttr(row, names.lpSampled);
    bool const rowHasLpSampled = lpSampledObj.get() != Py_None;
    in.hasLpSampled.push_back(rowHasLpSampled ? 1 : 0);
    if (rowHasLpSampled)
    {
        flags |= kRowFlagHasLogprobs;
        in.needLpSampled = true;
        Ref values = fastSequence(lpSampledObj.get(), "FrameRow.lp_sampled must be a sequence");
        checkLength(PyTuple_GET_SIZE(values.get()), "lp_sampled");
        for (Py_ssize_t t = 0; t < nt; ++t)
        {
            in.lpSampledValues.push_back(static_cast<float>(toDouble(PyTuple_GET_ITEM(values.get(), t))));
        }
    }
    else
    {
        flags &= ~static_cast<int64_t>(kRowFlagHasLogprobs);
    }
    if (flags < 0 || flags > std::numeric_limits<uint16_t>::max())
    {
        raise(PyExc_OverflowError, "row_flags is out of range");
    }
    in.rowFlags.push_back(static_cast<uint16_t>(flags));

    Ref lpRankObj = getAttr(row, names.lpRank);
    in.hasLpRank.push_back(lpRankObj.get() != Py_None);
    if (lpRankObj.get() != Py_None)
    {
        in.needLpRank = true;
        Ref values = fastSequence(lpRankObj.get(), "FrameRow.lp_rank must be a sequence");
        checkLength(PyTuple_GET_SIZE(values.get()), "lp_rank");
        for (Py_ssize_t t = 0; t < nt; ++t)
        {
            in.lpRankValues.push_back(toUint32(PyTuple_GET_ITEM(values.get(), t), "lp_rank"));
        }
    }

    Ref lpTopkObj = getAttr(row, names.lpTopk);
    in.hasLpTopk.push_back(lpTopkObj.get() != Py_None);
    if (lpTopkObj.get() != Py_None)
    {
        in.needLpTopk = true;
        Ref perToken = fastSequence(lpTopkObj.get(), "FrameRow.lp_topk must be a sequence");
        checkLength(PyTuple_GET_SIZE(perToken.get()), "lp_topk");
        for (Py_ssize_t t = 0; t < nt; ++t)
        {
            Ref cands = fastSequence(PyTuple_GET_ITEM(perToken.get(), t), "FrameRow.lp_topk entries must be sequences");
            Py_ssize_t const nc = PyTuple_GET_SIZE(cands.get());
            for (Py_ssize_t c = 0; c < nc; ++c)
            {
                Ref pair = fastSequence(
                    PyTuple_GET_ITEM(cands.get(), c), "lp_topk candidates must be (token_id, logprob) pairs");
                if (PyTuple_GET_SIZE(pair.get()) != 2)
                {
                    raise(PyExc_ValueError, "lp_topk candidates must be (token_id, logprob) pairs");
                }
                in.lpTopkIds.push_back(toPyIntInt32(PyTuple_GET_ITEM(pair.get(), 0), "lp_topk token id"));
                in.lpTopkLogprobs.push_back(static_cast<float>(toPyFloat(PyTuple_GET_ITEM(pair.get(), 1))));
            }
            in.lpTopkCounts.push_back(checkedUint32(static_cast<uint64_t>(nc), "lp_topk count"));
        }
    }
}

//! Packs the columns and serializes the Frame (or ServerMessage{frame}). Runs
//! without the GIL.
std::string packFrame(EncodeInput const& in, bool serverMessage)
{
    pbv1::Frame frame;
    frame.set_frame_seq(in.frameSeq);
    frame.set_iter_first(in.iterFirst);
    frame.set_iter_last(in.iterLast != 0 ? in.iterLast : in.iterFirst);
    frame.set_emit_time_ns(in.emitTimeNs);
    frame.set_n_rows(checkedUint32(in.nRows, "n_rows"));

    size_t const n = in.nRows;
    if (n > 0)
    {
        frame.set_handle(packColumn(in.handle));
        if (in.needSeq)
        {
            frame.set_seq(packColumn(in.seq));
        }
        frame.set_token_offsets(packColumn(in.tokenOffsets));
        if (!in.tokens.empty())
        {
            frame.set_tokens(packColumn(in.tokens));
        }
        frame.set_finish(packColumn(in.finish));
        frame.set_row_flags(packColumn(in.rowFlags));
        if (in.needStopIndex)
        {
            frame.set_stop_index(packColumn(in.stopIndex));
        }
        if (in.needReplaceFrom)
        {
            frame.set_replace_from(packColumn(in.replaceFrom));
        }
        if (in.needCumLogprob)
        {
            frame.set_cum_logprob(packColumn(in.cumLogprob));
        }
        if (in.needDecodingIter)
        {
            frame.set_decoding_iter(packColumn(in.decodingIter));
        }
        if (in.needCachedTokens)
        {
            frame.set_cached_tokens(packColumn(in.cachedTokens));
        }
        if (!in.extras.empty())
        {
            frame.set_extra_index(packColumn(in.extraIndex));
        }
        if (in.needAvgDecodedTokensPerIter)
        {
            frame.set_avg_decoded_tokens_per_iter(packColumn(in.avgDecodedTokensPerIter));
        }

        size_t const totalTokens = in.tokens.size();
        if (totalTokens > 0)
        {
            if (in.needLpSampled)
            {
                std::vector<float> column;
                column.reserve(totalTokens);
                size_t cursor = 0;
                for (size_t i = 0; i < n; ++i)
                {
                    size_t const nt = in.tokenOffsets[i + 1] - in.tokenOffsets[i];
                    if (in.hasLpSampled[i])
                    {
                        column.insert(column.end(), in.lpSampledValues.begin() + cursor,
                            in.lpSampledValues.begin() + cursor + nt);
                        cursor += nt;
                    }
                    else
                    {
                        column.insert(column.end(), nt, std::numeric_limits<float>::quiet_NaN());
                    }
                }
                frame.set_lp_sampled(packColumn(column));
            }
            if (in.needLpRank)
            {
                std::vector<uint32_t> column;
                column.reserve(totalTokens);
                size_t cursor = 0;
                for (size_t i = 0; i < n; ++i)
                {
                    size_t const nt = in.tokenOffsets[i + 1] - in.tokenOffsets[i];
                    if (in.hasLpRank[i])
                    {
                        column.insert(
                            column.end(), in.lpRankValues.begin() + cursor, in.lpRankValues.begin() + cursor + nt);
                        cursor += nt;
                    }
                    else
                    {
                        column.insert(column.end(), nt, 0U);
                    }
                }
                frame.set_lp_rank(packColumn(column));
            }
            if (in.needLpTopk)
            {
                std::vector<uint32_t> offsets;
                offsets.reserve(totalTokens + 1);
                offsets.push_back(0);
                uint64_t total = 0;
                size_t cursor = 0;
                for (size_t i = 0; i < n; ++i)
                {
                    size_t const nt = in.tokenOffsets[i + 1] - in.tokenOffsets[i];
                    for (size_t t = 0; t < nt; ++t)
                    {
                        if (in.hasLpTopk[i])
                        {
                            total += static_cast<uint64_t>(in.lpTopkCounts[cursor++]);
                        }
                        offsets.push_back(checkedUint32(total, "lp_topk_offsets"));
                    }
                }
                frame.set_lp_topk_offsets(packColumn(offsets));
                if (!in.lpTopkIds.empty())
                {
                    frame.set_lp_topk_ids(packColumn(in.lpTopkIds));
                    frame.set_lp_topk_logprobs(packColumn(in.lpTopkLogprobs));
                }
            }
        }
    }

    // Every column has a field number below 40, so appending the repeated message
    // fields in field-number order gives the same bytes as serializing them in place.
    std::string body;
    if (!frame.SerializeToString(&body))
    {
        throw WireError("failed to serialize Frame");
    }
    for (auto const& extra : in.extras)
    {
        appendLengthDelimited(body, kFrameExtrasField, extra);
    }
    for (auto const& ack : in.acks)
    {
        appendLengthDelimited(body, kFrameAcksField, ack);
    }
    for (auto const& stats : in.iterationStats)
    {
        appendLengthDelimited(body, kFrameIterationStatsField, stats);
    }
    for (auto const& lora : in.loraSetChanged)
    {
        appendLengthDelimited(body, kFrameLoraSetChangedField, lora);
    }
    if (!serverMessage)
    {
        return body;
    }
    std::string out;
    out.reserve(body.size() + kMaxLengthDelimitedHeaderBytes);
    appendLengthDelimited(out, kServerMessageFrameField, body);
    return out;
}

nb::bytes toBytes(std::string const& s)
{
    return nb::bytes(s.data(), s.size());
}

nb::bytes encodeFrame(nb::handle rows, uint64_t frameSeq, uint64_t iterFirst, uint64_t iterLast, uint64_t emitTimeNs,
    nb::handle acks, nb::handle iterationStats, nb::handle loraSetChanged, bool serverMessage)
{
    Names const& names = Names::get();
    EncodeInput in;
    in.frameSeq = frameSeq;
    in.iterFirst = iterFirst;
    in.iterLast = iterLast;
    in.emitTimeNs = emitTimeNs;
    in.acks = serializeMessages(acks.ptr(), "trtllm.engine.v1.SubmitAck", true, &in.acksFromBytes);
    in.iterationStats
        = serializeMessages(iterationStats.ptr(), "trtllm.engine.v1.IterationStats", true, &in.iterationStatsFromBytes);
    in.loraSetChanged
        = serializeMessages(loraSetChanged.ptr(), "trtllm.engine.v1.LoraSetChanged", true, &in.loraSetChangedFromBytes);

    Ref seq = fastSequence(rows.ptr(), "rows must be a sequence");
    Py_ssize_t const n = PyTuple_GET_SIZE(seq.get());
    in.nRows = static_cast<size_t>(n);
    static_cast<void>(checkedUint32(in.nRows, "n_rows"));
    in.tokenOffsets.reserve(in.nRows + 1);
    in.tokenOffsets.push_back(0);
    for (Py_ssize_t i = 0; i < n; ++i)
    {
        readRow(in, PyTuple_GET_ITEM(seq.get(), i), names);
    }

    std::string out;
    {
        nb::gil_scoped_release release;
        checkParses<pbv1::RowExtra>(in.extras, in.extraFromBytes, "RowExtra");
        checkParses<pbv1::SubmitAck>(in.acks, in.acksFromBytes, "SubmitAck");
        checkParses<pbv1::IterationStats>(in.iterationStats, in.iterationStatsFromBytes, "IterationStats");
        checkParses<pbv1::LoraSetChanged>(in.loraSetChanged, in.loraSetChangedFromBytes, "LoraSetChanged");
        out = packFrame(in, serverMessage);
    }
    return toBytes(out);
}

// ---------------------------------------------------------------------------
// Frame decode
// ---------------------------------------------------------------------------

//! A Frame unpacked and validated without the GIL.
struct DecodedFrame
{
    uint64_t frameSeq{0};
    uint64_t iterFirst{0};
    uint64_t iterLast{0};
    uint64_t emitTimeNs{0};
    uint32_t nRows{0};

    std::vector<uint64_t> handle;
    std::vector<uint32_t> seq;
    std::vector<uint32_t> tokenOffsets;
    std::vector<int32_t> tokens;
    std::vector<uint8_t> finish;
    std::vector<uint16_t> rowFlags;
    std::vector<int32_t> stopIndex;
    std::vector<uint32_t> replaceFrom;
    bool hasCumLogprob{false};
    std::vector<double> cumLogprob;
    std::vector<uint32_t> decodingIter;
    std::vector<uint32_t> cachedTokens;
    bool hasExtraIndex{false};
    std::vector<uint32_t> extraIndex;
    bool hasAvgDecodedTokensPerIter{false};
    std::vector<float> avgDecodedTokensPerIter;
    // Serialized RowExtra per row; empty when the row has none.
    std::vector<std::optional<std::string>> rowExtras;

    bool hasLpSampled{false};
    std::vector<float> lpSampled;
    bool hasLpRank{false};
    std::vector<uint32_t> lpRank;
    bool hasLpTopk{false};
    std::vector<uint32_t> lpTopkOffsets;
    std::vector<int32_t> lpTopkIds;
    std::vector<float> lpTopkLogprobs;

    std::vector<std::string> acks;
    std::vector<std::string> iterationStats;
    std::vector<std::string> loraSetChanged;
};

template <typename T>
void unpackColumn(std::string const& raw, uint64_t count, char const* name, std::vector<T>& out)
{
    uint64_t const expected = count * sizeof(T);
    if (raw.size() != expected)
    {
        throw WireError(std::string("Frame column '") + name + "' byte length " + std::to_string(raw.size())
            + " != expected " + std::to_string(expected) + " (count=" + std::to_string(count)
            + ", itemsize=" + std::to_string(sizeof(T)) + ")");
    }
    out.resize(count);
    if (count > 0)
    {
        std::memcpy(out.data(), raw.data(), raw.size());
    }
}

template <typename T>
void unpackOrFill(std::string const& raw, uint64_t count, char const* name, T fill, std::vector<T>& out)
{
    if (raw.empty())
    {
        out.assign(count, fill);
    }
    else
    {
        unpackColumn(raw, count, name, out);
    }
}

//! Mirrors wire_codec.decode_frame: the same columns are validated in the same order.
void unpackFrame(pbv1::Frame const& frame, DecodedFrame& out)
{
    out.frameSeq = frame.frame_seq();
    out.iterFirst = frame.iter_first();
    out.iterLast = frame.iter_last();
    out.emitTimeNs = frame.emit_time_ns();
    out.nRows = frame.n_rows();
    for (auto const& ack : frame.acks())
    {
        out.acks.push_back(ack.SerializeAsString());
    }
    for (auto const& stats : frame.iteration_stats())
    {
        out.iterationStats.push_back(stats.SerializeAsString());
    }
    for (auto const& lora : frame.lora_set_changed())
    {
        out.loraSetChanged.push_back(lora.SerializeAsString());
    }

    uint64_t const n = out.nRows;
    if (n == 0)
    {
        if (frame.extras_size() > 0)
        {
            throw WireError(
                "Frame has unreferenced extras: referenced 0 != len(extras) " + std::to_string(frame.extras_size()));
        }
        return;
    }
    unpackColumn(frame.handle(), n, "handle", out.handle);
    unpackOrFill<uint32_t>(frame.seq(), n, "seq", 0, out.seq);
    unpackColumn(frame.token_offsets(), n + 1, "token_offsets", out.tokenOffsets);
    if (out.tokenOffsets[0] != 0)
    {
        throw WireError("token_offsets[0]=" + std::to_string(out.tokenOffsets[0]) + " != 0");
    }
    for (uint64_t i = 0; i < n; ++i)
    {
        if (out.tokenOffsets[i] > out.tokenOffsets[i + 1])
        {
            throw WireError("token_offsets not monotonic at " + std::to_string(i) + ": "
                + std::to_string(out.tokenOffsets[i]) + " > " + std::to_string(out.tokenOffsets[i + 1]));
        }
    }
    uint64_t const totalTokens = out.tokenOffsets[n];
    if (totalTokens > 0)
    {
        unpackColumn(frame.tokens(), totalTokens, "tokens", out.tokens);
    }
    else if (!frame.tokens().empty())
    {
        throw WireError(
            "tokens column non-empty (" + std::to_string(frame.tokens().size()) + "B) when total_tokens==0");
    }
    unpackColumn(frame.finish(), n, "finish", out.finish);
    unpackColumn(frame.row_flags(), n, "row_flags", out.rowFlags);
    unpackOrFill<int32_t>(frame.stop_index(), n, "stop_index", kNoStopIndex, out.stopIndex);
    unpackOrFill<uint32_t>(frame.replace_from(), n, "replace_from", kNoReplaceFrom, out.replaceFrom);
    if (!frame.cum_logprob().empty())
    {
        out.hasCumLogprob = true;
        unpackColumn(frame.cum_logprob(), n, "cum_logprob", out.cumLogprob);
    }
    unpackOrFill<uint32_t>(frame.decoding_iter(), n, "decoding_iter", 0, out.decodingIter);
    unpackOrFill<uint32_t>(frame.cached_tokens(), n, "cached_tokens", 0, out.cachedTokens);
    if (!frame.extra_index().empty())
    {
        out.hasExtraIndex = true;
        unpackColumn(frame.extra_index(), n, "extra_index", out.extraIndex);
    }
    if (!frame.avg_decoded_tokens_per_iter().empty())
    {
        out.hasAvgDecodedTokensPerIter = true;
        unpackColumn(
            frame.avg_decoded_tokens_per_iter(), n, "avg_decoded_tokens_per_iter", out.avgDecodedTokensPerIter);
    }

    if (!frame.lp_sampled().empty() && totalTokens > 0)
    {
        out.hasLpSampled = true;
        unpackColumn(frame.lp_sampled(), totalTokens, "lp_sampled", out.lpSampled);
    }
    if (!frame.lp_rank().empty() && totalTokens > 0)
    {
        out.hasLpRank = true;
        unpackColumn(frame.lp_rank(), totalTokens, "lp_rank", out.lpRank);
    }
    if (!frame.lp_topk_offsets().empty() && totalTokens > 0)
    {
        out.hasLpTopk = true;
        unpackColumn(frame.lp_topk_offsets(), totalTokens + 1, "lp_topk_offsets", out.lpTopkOffsets);
        if (out.lpTopkOffsets[0] != 0)
        {
            throw WireError("lp_topk_offsets[0]=" + std::to_string(out.lpTopkOffsets[0]) + " != 0");
        }
        for (uint64_t i = 0; i < totalTokens; ++i)
        {
            if (out.lpTopkOffsets[i] > out.lpTopkOffsets[i + 1])
            {
                throw WireError("lp_topk_offsets not monotonic at " + std::to_string(i));
            }
        }
        uint64_t const totalCands = out.lpTopkOffsets[totalTokens];
        unpackColumn(frame.lp_topk_ids(), totalCands, "lp_topk_ids", out.lpTopkIds);
        unpackColumn(frame.lp_topk_logprobs(), totalCands, "lp_topk_logprobs", out.lpTopkLogprobs);
    }

    auto const numExtras = static_cast<uint64_t>(frame.extras_size());
    std::vector<uint8_t> seenExtras(numExtras, 0);
    uint64_t seenExtrasCount = 0;
    out.rowExtras.resize(n);
    for (uint64_t i = 0; i < n; ++i)
    {
        if ((out.rowFlags[i] & kRowFlagHasExtra) != 0)
        {
            if (!out.hasExtraIndex)
            {
                throw WireError("Row " + std::to_string(i) + " sets HAS_EXTRA but extra_index column is absent");
            }
            uint32_t const index = out.extraIndex[i];
            if (index >= numExtras)
            {
                throw WireError("Row " + std::to_string(i) + " extra_index " + std::to_string(index)
                    + " >= len(extras) " + std::to_string(numExtras));
            }
            if (seenExtras[index] != 0)
            {
                throw WireError("Row " + std::to_string(i) + " duplicates extra_index " + std::to_string(index));
            }
            seenExtras[index] = 1;
            ++seenExtrasCount;
            out.rowExtras[i] = frame.extras(static_cast<int>(index)).SerializeAsString();
        }
        uint32_t const t0 = out.tokenOffsets[i];
        uint32_t const t1 = out.tokenOffsets[i + 1];
        if ((out.rowFlags[i] & kRowFlagHasLogprobs) != 0 && t1 > t0 && !out.hasLpSampled)
        {
            throw WireError("Row " + std::to_string(i) + " sets HAS_LOGPROBS with " + std::to_string(t1 - t0)
                + " tokens but lp_sampled column is absent");
        }
    }
    if (seenExtrasCount != numExtras)
    {
        throw WireError("Frame has unreferenced extras: referenced " + std::to_string(seenExtrasCount)
            + " != len(extras) " + std::to_string(numExtras));
    }
}

PyObject* newLong(int64_t v)
{
    PyObject* o = PyLong_FromLongLong(v);
    if (o == nullptr)
    {
        throwPythonError();
    }
    return o;
}

PyObject* newULong(uint64_t v)
{
    PyObject* o = PyLong_FromUnsignedLongLong(v);
    if (o == nullptr)
    {
        throwPythonError();
    }
    return o;
}

PyObject* newFloat(double v)
{
    PyObject* o = PyFloat_FromDouble(v);
    if (o == nullptr)
    {
        throwPythonError();
    }
    return o;
}

PyObject* newBytes(std::string const& s)
{
    PyObject* o = PyBytes_FromStringAndSize(s.data(), static_cast<Py_ssize_t>(s.size()));
    if (o == nullptr)
    {
        throwPythonError();
    }
    return o;
}

template <typename T, typename Make>
PyObject* newList(T const* values, size_t count, Make make)
{
    Ref list(PyList_New(static_cast<Py_ssize_t>(count)));
    list.checked();
    for (size_t i = 0; i < count; ++i)
    {
        PyList_SET_ITEM(list.get(), static_cast<Py_ssize_t>(i), make(values[i]));
    }
    return list.release();
}

PyObject* newBytesList(std::vector<std::string> const& items)
{
    return newList(items.data(), items.size(), [](std::string const& s) { return newBytes(s); });
}

//! The fields of one row, in FrameRow's field order.
constexpr int kRowFields = 15;

void buildRowFields(DecodedFrame const& d, size_t i, Ref (&fields)[kRowFields])
{
    uint32_t const t0 = d.tokenOffsets[i];
    uint32_t const t1 = d.tokenOffsets[i + 1];
    auto const asLong = [](auto v) { return newLong(static_cast<int64_t>(v)); };
    auto const asFloat = [](float v) { return newFloat(static_cast<double>(v)); };

    fields[0] = Ref(newULong(d.handle[i]));
    fields[1] = Ref(newList(d.tokens.data() + t0, t1 - t0, asLong));
    fields[2] = Ref(newLong(d.finish[i]));
    fields[3] = Ref(newLong(d.rowFlags[i]));
    fields[4] = Ref(newLong(d.seq[i]));
    fields[5] = Ref(newLong(d.stopIndex[i]));
    fields[6] = Ref(newLong(d.replaceFrom[i]));
    if (d.hasCumLogprob && !std::isnan(d.cumLogprob[i]))
    {
        fields[7] = Ref(newFloat(d.cumLogprob[i]));
    }
    else
    {
        fields[7] = Ref(Py_NewRef(Py_None));
    }
    fields[8] = Ref(newLong(d.decodingIter[i]));
    fields[9] = Ref(newLong(d.cachedTokens[i]));

    bool const hasLogprobs = (d.rowFlags[i] & kRowFlagHasLogprobs) != 0;
    bool const emitLogprobs = hasLogprobs && t1 > t0;
    fields[10] = emitLogprobs ? Ref(newList(d.lpSampled.data() + t0, t1 - t0, asFloat)) : Ref(Py_NewRef(Py_None));
    fields[11]
        = (emitLogprobs && d.hasLpRank) ? Ref(newList(d.lpRank.data() + t0, t1 - t0, asLong)) : Ref(Py_NewRef(Py_None));

    PyObject* topk = nullptr;
    if (emitLogprobs && d.hasLpTopk)
    {
        Ref perToken(PyList_New(t1 - t0));
        perToken.checked();
        for (uint32_t t = t0; t < t1; ++t)
        {
            uint32_t const c0 = d.lpTopkOffsets[t];
            uint32_t const c1 = d.lpTopkOffsets[t + 1];
            Ref cands(PyList_New(c1 - c0));
            cands.checked();
            for (uint32_t c = c0; c < c1; ++c)
            {
                Ref id(newLong(d.lpTopkIds[c]));
                Ref lp(newFloat(static_cast<double>(d.lpTopkLogprobs[c])));
                PyObject* pair = PyTuple_Pack(2, id.get(), lp.get());
                if (pair == nullptr)
                {
                    throwPythonError();
                }
                PyList_SET_ITEM(cands.get(), c - c0, pair);
            }
            PyList_SET_ITEM(perToken.get(), t - t0, cands.release());
        }
        topk = perToken.release();
    }
    fields[12] = topk != nullptr ? Ref(topk) : Ref(Py_NewRef(Py_None));
    fields[13] = d.rowExtras[i] ? Ref(newBytes(*d.rowExtras[i])) : Ref(Py_NewRef(Py_None));
    if (d.hasAvgDecodedTokensPerIter && !std::isnan(d.avgDecodedTokensPerIter[i]))
    {
        fields[14] = Ref(newFloat(static_cast<double>(d.avgDecodedTokensPerIter[i])));
    }
    else
    {
        fields[14] = Ref(Py_NewRef(Py_None));
    }
}

//! (header, rows): header is (frame_seq, iter_first, iter_last, emit_time_ns, n_rows,
//! acks, iteration_stats, lora_set_changed) with the repeated messages as serialized
//! bytes; each row is a tuple in FrameRow field order, or an instance of \p rowType
//! (created without calling __init__, its fields set as attributes) when given.
nb::object buildDecoded(DecodedFrame const& d, nb::handle rowType)
{
    Names const& names = Names::get();
    PyObject* const fieldNames[kRowFields] = {names.handle, names.tokens, names.finish, names.rowFlags, names.seq,
        names.stopIndex, names.replaceFrom, names.cumLogprob, names.decodingIter, names.cachedTokens, names.lpSampled,
        names.lpRank, names.lpTopk, names.extra, names.avgDecodedTokensPerIter};

    PyTypeObject* type = nullptr;
    Ref emptyArgs;
    if (rowType.is_valid() && !rowType.is_none())
    {
        if (!PyType_Check(rowType.ptr()))
        {
            raise(PyExc_TypeError, "row_type must be a class");
        }
        type = reinterpret_cast<PyTypeObject*>(rowType.ptr());
        if (type->tp_new == nullptr)
        {
            raise(PyExc_TypeError, "row_type cannot be instantiated");
        }
        emptyArgs = Ref(PyTuple_New(0));
        emptyArgs.checked();
    }

    size_t const n = d.nRows;
    Ref rows(PyList_New(static_cast<Py_ssize_t>(n)));
    rows.checked();
    for (size_t i = 0; i < n; ++i)
    {
        Ref fields[kRowFields];
        buildRowFields(d, i, fields);
        PyObject* row = nullptr;
        if (type != nullptr)
        {
            Ref obj(type->tp_new(type, emptyArgs.get(), nullptr));
            obj.checked();
            for (int f = 0; f < kRowFields; ++f)
            {
                if (PyObject_SetAttr(obj.get(), fieldNames[f], fields[f].get()) < 0)
                {
                    throwPythonError();
                }
            }
            row = obj.release();
        }
        else
        {
            Ref tuple(PyTuple_New(kRowFields));
            tuple.checked();
            for (int f = 0; f < kRowFields; ++f)
            {
                PyTuple_SET_ITEM(tuple.get(), f, fields[f].release());
            }
            row = tuple.release();
        }
        PyList_SET_ITEM(rows.get(), static_cast<Py_ssize_t>(i), row);
    }

    Ref header(PyTuple_New(8));
    header.checked();
    PyTuple_SET_ITEM(header.get(), 0, newULong(d.frameSeq));
    PyTuple_SET_ITEM(header.get(), 1, newULong(d.iterFirst));
    PyTuple_SET_ITEM(header.get(), 2, newULong(d.iterLast));
    PyTuple_SET_ITEM(header.get(), 3, newULong(d.emitTimeNs));
    PyTuple_SET_ITEM(header.get(), 4, newULong(d.nRows));
    PyTuple_SET_ITEM(header.get(), 5, newBytesList(d.acks));
    PyTuple_SET_ITEM(header.get(), 6, newBytesList(d.iterationStats));
    PyTuple_SET_ITEM(header.get(), 7, newBytesList(d.loraSetChanged));

    PyObject* result = PyTuple_Pack(2, header.get(), rows.get());
    if (result == nullptr)
    {
        throwPythonError();
    }
    return nb::steal(result);
}

//! Holds a read-only view of a Python bytes-like argument for the duration of a call.
//! Immutable ``bytes`` objects are borrowed zero-copy; other buffer exporters (such as writable
//! ``bytearray`` or ``memoryview``) are copied into owned storage while the GIL is held so
//! releasing the GIL during protobuf parsing cannot race with concurrent Python mutations.
class BytesArg
{
public:
    explicit BytesArg(nb::handle data)
    {
        if (PyBytes_Check(data.ptr()))
        {
            mData = {PyBytes_AS_STRING(data.ptr()), static_cast<size_t>(PyBytes_GET_SIZE(data.ptr()))};
            return;
        }
        Py_buffer view{};
        if (PyObject_GetBuffer(data.ptr(), &view, PyBUF_C_CONTIGUOUS) < 0)
        {
            throwPythonError();
        }

        struct BufferGuard
        {
            Py_buffer* view;

            ~BufferGuard()
            {
                PyBuffer_Release(view);
            }
        } guard{&view};

        if (view.len > 0)
        {
            mOwned.assign(static_cast<char const*>(view.buf), static_cast<size_t>(view.len));
        }
        mData = mOwned;
    }

    BytesArg(BytesArg const&) = delete;
    BytesArg& operator=(BytesArg const&) = delete;

    std::string_view data() const
    {
        return mData;
    }

private:
    std::string mOwned;
    std::string_view mData;
};

template <typename Message>
void parseOrThrow(Message& message, std::string_view data, char const* what)
{
    if (data.size() > static_cast<size_t>(std::numeric_limits<int>::max())
        || !message.ParseFromArray(data.data(), static_cast<int>(data.size())))
    {
        throw WireError(std::string("malformed ") + what);
    }
}

nb::object decodeFrame(nb::handle data, nb::handle rowType)
{
    BytesArg arg(data);
    DecodedFrame decoded;
    {
        nb::gil_scoped_release release;
        pbv1::Frame frame;
        parseOrThrow(frame, arg.data(), "Frame");
        unpackFrame(frame, decoded);
    }
    return buildDecoded(decoded, rowType);
}

char const* serverPayloadName(pbv1::ServerMessage::PayloadCase c)
{
    switch (c)
    {
    case pbv1::ServerMessage::kAccepted: return "accepted";
    case pbv1::ServerMessage::kFrame: return "frame";
    case pbv1::ServerMessage::kSubmitAck: return "submit_ack";
    case pbv1::ServerMessage::kNotice: return "notice";
    case pbv1::ServerMessage::kIterationStats: return "iteration_stats";
    case pbv1::ServerMessage::kLoraSetChanged: return "lora_set_changed";
    case pbv1::ServerMessage::PAYLOAD_NOT_SET: return nullptr;
    }
    return nullptr;
}

//! (kind, payload): kind names the ServerMessage oneof (None when unset); a frame
//! payload is decoded as by decode_frame, any other payload is its serialized bytes.
nb::object parseServerMessage(nb::handle data, nb::handle rowType)
{
    BytesArg arg(data);
    DecodedFrame decoded;
    std::string payload;
    pbv1::ServerMessage::PayloadCase payloadCase{};
    {
        nb::gil_scoped_release release;
        pbv1::ServerMessage message;
        parseOrThrow(message, arg.data(), "ServerMessage");
        payloadCase = message.payload_case();
        switch (payloadCase)
        {
        case pbv1::ServerMessage::kFrame: unpackFrame(message.frame(), decoded); break;
        case pbv1::ServerMessage::kAccepted: payload = message.accepted().SerializeAsString(); break;
        case pbv1::ServerMessage::kSubmitAck: payload = message.submit_ack().SerializeAsString(); break;
        case pbv1::ServerMessage::kNotice: payload = message.notice().SerializeAsString(); break;
        case pbv1::ServerMessage::kIterationStats: payload = message.iteration_stats().SerializeAsString(); break;
        case pbv1::ServerMessage::kLoraSetChanged: payload = message.lora_set_changed().SerializeAsString(); break;
        case pbv1::ServerMessage::PAYLOAD_NOT_SET: break;
        }
    }
    char const* kind = serverPayloadName(payloadCase);
    if (kind == nullptr)
    {
        return nb::make_tuple(nb::none(), nb::none());
    }
    if (payloadCase == pbv1::ServerMessage::kFrame)
    {
        return nb::make_tuple(nb::str(kind), buildDecoded(decoded, rowType));
    }
    return nb::make_tuple(nb::str(kind), toBytes(payload));
}

// ---------------------------------------------------------------------------
// ClientMessage envelopes
// ---------------------------------------------------------------------------

//! Parses and validates a ClientMessage. Returns, by payload:
//!   ("submit_batch", consumed_frame_seq, [serialized Request, ...])
//!   ("cancel_batch", consumed_frame_seq, all, all_reason, [(handle, reason), ...])
//!   ("progress", consumed_frame_seq)
//!   ("open", serialized SessionOpen)
//!   (None,) when no payload is set.
nb::object parseClientMessage(nb::handle data)
{
    BytesArg arg(data);
    pbv1::ClientMessage message;
    std::vector<std::string> requests;
    {
        nb::gil_scoped_release release;
        parseOrThrow(message, arg.data(), "ClientMessage");
        if (message.payload_case() == pbv1::ClientMessage::kSubmitBatch)
        {
            auto const& batch = message.submit_batch();
            requests.reserve(static_cast<size_t>(batch.requests_size()));
            for (auto const& request : batch.requests())
            {
                requests.push_back(request.SerializeAsString());
            }
        }
    }
    switch (message.payload_case())
    {
    case pbv1::ClientMessage::kSubmitBatch:
    {
        Ref list(newBytesList(requests));
        return nb::make_tuple(
            nb::str("submit_batch"), message.submit_batch().consumed_frame_seq(), nb::steal(list.release()));
    }
    case pbv1::ClientMessage::kCancelBatch:
    {
        auto const& batch = message.cancel_batch();
        nb::list cancels;
        for (auto const& item : batch.cancels())
        {
            cancels.append(nb::make_tuple(item.handle(), static_cast<int>(item.reason())));
        }
        return nb::make_tuple(nb::str("cancel_batch"), batch.consumed_frame_seq(), batch.all(),
            static_cast<int>(batch.all_reason()), cancels);
    }
    case pbv1::ClientMessage::kProgress:
        return nb::make_tuple(nb::str("progress"), message.progress().consumed_frame_seq());
    case pbv1::ClientMessage::kOpen:
        return nb::make_tuple(nb::str("open"), toBytes(message.open().SerializeAsString()));
    case pbv1::ClientMessage::PAYLOAD_NOT_SET: break;
    }
    return nb::make_tuple(nb::none());
}

//! ClientMessage{submit_batch: SubmitBatch{requests, consumed_frame_seq}} as bytes.
//! Each request is a Request message or its serialized bytes (which must parse).
nb::bytes encodeSubmitBatch(nb::handle requests, uint64_t consumedFrameSeq)
{
    std::vector<uint8_t> fromBytes;
    std::vector<std::string> payloads = serializeMessages(requests.ptr(), "trtllm.engine.v1.Request", true, &fromBytes);
    std::string out;
    {
        nb::gil_scoped_release release;
        checkParses<pbv1::Request>(payloads, fromBytes, "Request");
        std::string batch;
        for (auto const& payload : payloads)
        {
            appendLengthDelimited(batch, kSubmitBatchRequestsField, payload);
        }
        if (consumedFrameSeq != 0)
        {
            appendVarint(batch, static_cast<uint64_t>(kSubmitBatchConsumedFrameSeqField) << 3);
            appendVarint(batch, consumedFrameSeq);
        }
        appendLengthDelimited(out, kClientMessageSubmitBatchField, batch);
    }
    return toBytes(out);
}

//! ClientMessage{cancel_batch: CancelBatch{...}} as bytes; \p cancels holds
//! (handle, reason) pairs.
nb::bytes encodeCancelBatch(nb::handle cancels, bool all, int32_t allReason, uint64_t consumedFrameSeq)
{
    pbv1::ClientMessage message;
    auto* batch = message.mutable_cancel_batch();
    Ref seq = fastSequence(cancels.ptr(), "cancels must be a sequence of (handle, reason) pairs");
    Py_ssize_t const n = PyTuple_GET_SIZE(seq.get());
    for (Py_ssize_t i = 0; i < n; ++i)
    {
        Ref pair = fastSequence(PyTuple_GET_ITEM(seq.get(), i), "cancels must be a sequence of (handle, reason) pairs");
        if (PyTuple_GET_SIZE(pair.get()) != 2)
        {
            raise(PyExc_ValueError, "cancels must be a sequence of (handle, reason) pairs");
        }
        auto* item = batch->add_cancels();
        item->set_handle(toUint64(PyTuple_GET_ITEM(pair.get(), 0), "handle"));
        item->set_reason(static_cast<pbv1::CancelReason>(toInt32(PyTuple_GET_ITEM(pair.get(), 1), "reason")));
    }
    batch->set_all(all);
    batch->set_all_reason(static_cast<pbv1::CancelReason>(allReason));
    batch->set_consumed_frame_seq(consumedFrameSeq);
    std::string out;
    {
        nb::gil_scoped_release release;
        if (!message.SerializeToString(&out))
        {
            throw WireError("failed to serialize ClientMessage");
        }
    }
    return toBytes(out);
}

// ---------------------------------------------------------------------------
// Fast-path native step-response encode / decode
//
// Directly bridges Python LlmResponse / ZmqStepResponse objects and serialized
// ServerMessage{frame} bytes without allocating intermediate FrameRow objects
// or round-tripping through Python protobuf messages.
// ---------------------------------------------------------------------------

struct StepNames
{
    // Response / Result read attributes
    PyObject* clientId;
    PyObject* requestId;
    PyObject* errorMsg;
    PyObject* result;
    PyObject* privateResponse;
    PyObject* privateResult;
    PyObject* privatePyResult;
    PyObject* privateLogProbs;
    PyObject* privateContextLogits;
    PyObject* privateGenerationLogits;
    PyObject* privateFirstGenLogProbs;
    PyObject* privateMmEmbeddings;
    PyObject* privateMropePosIds;
    PyObject* privateMropePosDeltas;
    PyObject* privateAddCtxOutputs;
    PyObject* privateAddGenOutputs;
    PyObject* privateEncoderOutput;
    PyObject* ctxPromptLogprobRows;
    PyObject* ctxPromptLastLogprobs;
    PyObject* isFinal;
    PyObject* isRequestDone;
    PyObject* isSequenceFinal;
    PyObject* sequenceIndex;
    PyObject* outputTokenIds;
    PyObject* finishReasons;
    PyObject* cumLogProbs;
    PyObject* logProbs;
    PyObject* stopIndex;
    PyObject* replaceFrom;
    PyObject* rowFlags;
    PyObject* decodingIter;
    PyObject* cachedTokens;
    PyObject* avgDecodedTokensPerIter;
    PyObject* perPosDrafted;
    PyObject* perPosAccepted;
    PyObject* specDecTotals;
    PyObject* ctxComputedTokens;
    PyObject* ctxFirstBegin;
    PyObject* ctxNumChunks;
    PyObject* ctxUsage;
    PyObject* remoteTailStart;
    PyObject* timeBreakdownMetrics;
    PyObject* requestPerfMetrics;
    PyObject* contextPhaseParams;
    PyObject* signedHandoff;
    PyObject* logprob;
    PyObject* rank;
    PyObject* name;
    PyObject* value;
    PyObject* samplingParams;
    PyObject* useBeamSearch;
    PyObject* logprobsSimpleFormat;
    PyObject* frameSeq;
    PyObject* errorInfo;
    PyObject* hasError;
    PyObject* promptLogprobs;
    PyObject* contextLogits;
    PyObject* generationLogits;
    PyObject* firstGenLogProbs;
    PyObject* firstGenLogits;
    PyObject* mropePosIds;
    PyObject* mropePosDeltas;
    PyObject* encoderOutput;
    PyObject* routedExperts;
    PyObject* addCtxOutputs;
    PyObject* addGenOutputs;
    PyObject* expandedPromptTokens;
    PyObject* streamingTensorRanges;
    PyObject* mmEmbeddingHandles;
    PyObject* mropePosIdsHandle;
    PyObject* mropePosDeltasHandle;

    static StepNames const& get()
    {
        static StepNames const s = []
        {
            StepNames n{};
            auto intern = [](char const* str)
            {
                PyObject* o = PyUnicode_InternFromString(str);
                if (o == nullptr)
                {
                    throwPythonError();
                }
                return o;
            };
            n.clientId = intern("client_id");
            n.requestId = intern("request_id");
            n.errorMsg = intern("error_msg");
            n.result = intern("result");
            n.privateResponse = intern("_response");
            n.privateResult = intern("_result");
            n.privatePyResult = intern("_py_result");
            n.privateLogProbs = intern("_log_probs");
            n.privateContextLogits = intern("_context_logits");
            n.privateGenerationLogits = intern("_generation_logits");
            n.privateFirstGenLogProbs = intern("_first_gen_log_probs");
            n.privateMmEmbeddings = intern("_mm_embeddings");
            n.privateMropePosIds = intern("_mrope_position_ids");
            n.privateMropePosDeltas = intern("_mrope_position_deltas");
            n.privateAddCtxOutputs = intern("_additional_context_outputs");
            n.privateAddGenOutputs = intern("_additional_generation_outputs");
            n.privateEncoderOutput = intern("_encoder_output");
            n.ctxPromptLogprobRows = intern("context_prompt_logprob_rows");
            n.ctxPromptLastLogprobs = intern("context_prompt_last_logprobs");
            n.isFinal = intern("is_final");
            n.isRequestDone = intern("is_request_done");
            n.isSequenceFinal = intern("is_sequence_final");
            n.sequenceIndex = intern("sequence_index");
            n.outputTokenIds = intern("output_token_ids");
            n.finishReasons = intern("finish_reasons");
            n.cumLogProbs = intern("cum_log_probs");
            n.logProbs = intern("log_probs");
            n.stopIndex = intern("stop_index");
            n.replaceFrom = intern("replace_from");
            n.rowFlags = intern("row_flags");
            n.decodingIter = intern("decoding_iter");
            n.cachedTokens = intern("cached_tokens");
            n.avgDecodedTokensPerIter = intern("avg_decoded_tokens_per_iter");
            n.perPosDrafted = intern("per_pos_drafted");
            n.perPosAccepted = intern("per_pos_accepted");
            n.specDecTotals = intern("spec_dec_totals");
            n.ctxComputedTokens = intern("ctx_computed_tokens");
            n.ctxFirstBegin = intern("ctx_first_begin");
            n.ctxNumChunks = intern("ctx_num_chunks");
            n.ctxUsage = intern("ctx_usage");
            n.remoteTailStart = intern("remote_tail_start");
            n.timeBreakdownMetrics = intern("time_breakdown_metrics");
            n.requestPerfMetrics = intern("request_perf_metrics");
            n.contextPhaseParams = intern("context_phase_params");
            n.signedHandoff = intern("signed_handoff");
            n.logprob = intern("logprob");
            n.rank = intern("rank");
            n.name = intern("name");
            n.value = intern("value");
            n.samplingParams = intern("sampling_params");
            n.useBeamSearch = intern("use_beam_search");
            n.logprobsSimpleFormat = intern("logprobs_simple_format");
            n.frameSeq = intern("frame_seq");
            n.errorInfo = intern("error_info");
            n.hasError = intern("has_error");
            n.promptLogprobs = intern("prompt_logprobs");
            n.contextLogits = intern("context_logits");
            n.generationLogits = intern("generation_logits");
            n.firstGenLogProbs = intern("first_gen_log_probs");
            n.firstGenLogits = intern("first_gen_logits");
            n.mropePosIds = intern("mrope_position_ids");
            n.mropePosDeltas = intern("mrope_position_deltas");
            n.encoderOutput = intern("encoder_output");
            n.routedExperts = intern("routed_experts");
            n.addCtxOutputs = intern("additional_context_outputs");
            n.addGenOutputs = intern("additional_generation_outputs");
            n.expandedPromptTokens = intern("expanded_prompt_tokens");
            n.streamingTensorRanges = intern("streaming_tensor_ranges");
            n.mmEmbeddingHandles = intern("mm_embedding_handles");
            n.mropePosIdsHandle = intern("mrope_position_ids_handle");
            n.mropePosDeltasHandle = intern("mrope_position_deltas_handle");
            return n;
        }();
        return s;
    }
};

//! Read an optional attribute; returns nullptr (without error set) when absent.
//! Checks instance ``__dict__`` first to avoid invoking custom ``__getattr__``
//! (such as ``LlmResult.__getattr__``) or throwing/clearing AttributeError on
//! missing cold attributes.
Ref getAttrOpt(PyObject* obj, PyObject* attrName)
{
    PyObject** dictPtr = _PyObject_GetDictPtr(obj);
    if (dictPtr != nullptr && *dictPtr != nullptr && PyDict_CheckExact(*dictPtr))
    {
        PyObject* val = PyDict_GetItemWithError(*dictPtr, attrName);
        if (val != nullptr)
        {
            return Ref(Py_NewRef(val));
        }
        if (PyErr_Occurred())
        {
            throwPythonError();
        }
        // Only fall back to PyObject_GetAttr when the type defines a descriptor/method
        // (e.g. property or class attribute), not when __getattr__ would just fail.
        if (_PyType_Lookup(Py_TYPE(obj), attrName) == nullptr)
        {
            return Ref();
        }
    }
    PyObject* val = PyObject_GetAttr(obj, attrName);
    if (val == nullptr)
    {
        if (PyErr_ExceptionMatches(PyExc_AttributeError))
        {
            PyErr_Clear();
            return Ref();
        }
        throwPythonError();
    }
    return Ref(val);
}

//! Borrowed instance-__dict__ lookup (returns nullptr when missing or no exact dict).
//! Caller must ensure the type does not override the attribute with a data descriptor.
PyObject* dictGetBorrowed(PyObject* dict, PyObject* attrName)
{
    if (dict == nullptr)
    {
        return nullptr;
    }
    PyObject* val = PyDict_GetItemWithError(dict, attrName);
    if (val == nullptr && PyErr_Occurred())
    {
        throwPythonError();
    }
    return val;
}

bool pyTruthy(PyObject* obj)
{
    int const r = PyObject_IsTrue(obj);
    if (r < 0)
    {
        throwPythonError();
    }
    return r != 0;
}

struct DecodedCppResultFast
{
    bool isFinal{false};
    std::vector<std::vector<int32_t>> outputTokenIds;
    std::vector<uint8_t> finishReasons;
    int32_t decodingIter{0};
    float avgDecodedTokensPerIter{0.0F};
    int32_t sequenceIndex{0};
    bool isSequenceFinal{false};
};

#if !defined(TRTLLM_ENGINE_WIRE_STANDALONE_MODULE)

//! Zero-copy read-only streambuf over a caller-owned byte buffer.
class ReadOnlyMemBuf : public std::streambuf
{
public:
    ReadOnlyMemBuf(char const* data, size_t size)
    {
        // std::streambuf::setg takes non-const char* pointers even though the
        // get-area is only ever read through std::istream.
        auto* begin = const_cast<char*>(data);
        setg(begin, begin, begin + size);
    }

    [[nodiscard]] size_t remaining() const noexcept
    {
        return static_cast<size_t>(egptr() - gptr());
    }
};

//! Deserializes C++ bindings.executor.Result bytes via the canonical
//! tensorrt_llm::executor::Serialization::deserializeResult() implementation.
//! Returns false when ContextPhaseParams or RequestPerfMetrics is present or
//! when the input buffer is malformed/truncated/has trailing bytes.
bool parseSerializedCppResultFast(char const* data, size_t size, DecodedCppResultFast& out)
{
    constexpr size_t kMaxFastBeams = 1024U;
    constexpr size_t kMaxFastTokens = 1U << 24;
    constexpr int32_t kMaxFinishReason = 255;

    if (data == nullptr || size == 0)
    {
        return false;
    }

    try
    {
        ReadOnlyMemBuf buf(data, size);
        std::istream is(&buf);
        is.exceptions(std::ios::failbit | std::ios::badbit | std::ios::eofbit);
        tensorrt_llm::executor::Result res = tensorrt_llm::executor::Serialization::deserializeResult(is);
        if (buf.remaining() != 0)
        {
            return false;
        }
        if (res.contextPhaseParams.has_value() || res.requestPerfMetrics.has_value())
        {
            return false;
        }
        if (res.outputTokenIds.empty() || res.outputTokenIds.size() > kMaxFastBeams)
        {
            return false;
        }
        for (auto const& beam : res.outputTokenIds)
        {
            if (beam.size() > kMaxFastTokens)
            {
                return false;
            }
        }
        if (res.finishReasons.empty() || res.finishReasons.size() > kMaxFastBeams)
        {
            return false;
        }

        out.isFinal = res.isFinal;
        out.outputTokenIds = std::move(res.outputTokenIds);
        out.finishReasons.resize(res.finishReasons.size());
        for (size_t i = 0; i < res.finishReasons.size(); ++i)
        {
            auto const fr = static_cast<int32_t>(res.finishReasons[i]);
            if (fr < 0 || fr > kMaxFinishReason)
            {
                return false;
            }
            out.finishReasons[i] = static_cast<uint8_t>(fr);
        }
        out.decodingIter = res.decodingIter;
        out.avgDecodedTokensPerIter = res.avgDecodedTokensPerIter;
        out.sequenceIndex = res.sequenceIndex;
        out.isSequenceFinal = res.isSequenceFinal;
        return true;
    }
    catch (...)
    {
        return false;
    }
}

#else

//! Standalone CPU-only test fallback (when libtensorrt_llm.so is not linked).
//! Minimal cursor over tensorrt_llm::executor::Serialization::serialize(Result) bytes.
struct RawResultReader
{
    char const* cur;
    char const* end;

    bool readBytes(void* dst, size_t len)
    {
        if (static_cast<size_t>(end - cur) < len)
        {
            return false;
        }
        std::memcpy(dst, cur, len);
        cur += len;
        return true;
    }

    template <typename T>
    bool readPod(T& out)
    {
        return readBytes(&out, sizeof(T));
    }
};

//! Standalone-only parser for serialized C++ bindings.executor.Result bytes when
//! neither ContextPhaseParams nor RequestPerfMetrics is present.
bool parseSerializedCppResultFast(char const* data, size_t size, DecodedCppResultFast& out)
{
    constexpr size_t kMaxFastBeams = 1024U;
    constexpr size_t kMaxFastTokens = 1U << 24;
    constexpr int32_t kMaxFinishReason = 255;

    RawResultReader r{data, data + size};
    if (!r.readPod(out.isFinal))
    {
        return false;
    }
    size_t nBeams = 0;
    if (!r.readPod(nBeams) || nBeams == 0 || nBeams > kMaxFastBeams)
    {
        return false;
    }
    out.outputTokenIds.resize(nBeams);
    for (size_t b = 0; b < nBeams; ++b)
    {
        size_t nToks = 0;
        if (!r.readPod(nToks) || nToks > kMaxFastTokens)
        {
            return false;
        }
        out.outputTokenIds[b].resize(nToks);
        if (nToks > 0 && !r.readBytes(out.outputTokenIds[b].data(), nToks * sizeof(int32_t)))
        {
            return false;
        }
    }
    size_t nReasons = 0;
    if (!r.readPod(nReasons) || nReasons == 0 || nReasons > kMaxFastBeams)
    {
        return false;
    }
    out.finishReasons.resize(nReasons);
    for (size_t i = 0; i < nReasons; ++i)
    {
        // C++ tensorrt_llm::executor::FinishReason has underlying type int (4 bytes).
        int32_t fr = 0;
        if (!r.readPod(fr) || fr < 0 || fr > kMaxFinishReason)
        {
            return false;
        }
        out.finishReasons[i] = static_cast<uint8_t>(fr);
    }
    bool hasContextPhaseParams = false;
    if (!r.readPod(hasContextPhaseParams) || hasContextPhaseParams)
    {
        return false;
    }
    if (!r.readPod(out.decodingIter) || !r.readPod(out.avgDecodedTokensPerIter) || !r.readPod(out.sequenceIndex)
        || !r.readPod(out.isSequenceFinal))
    {
        return false;
    }
    bool hasRequestPerfMetrics = false;
    if (!r.readPod(hasRequestPerfMetrics) || hasRequestPerfMetrics)
    {
        return false;
    }
    return r.cur == r.end;
}

#endif // !defined(TRTLLM_ENGINE_WIRE_STANDALONE_MODULE)

//! Split one Python {token_id: Logprob} dict into (sampled_lp, sampled_rank, topk_cands),
//! matching codec._split_logprob_entry(). Returns false on unsupported entry types.
bool extractDictLogprobEntry(PyObject* dictObj, int32_t targetTid, StepNames const& sn, float& sampledLp,
    uint32_t& sampledRank, std::vector<std::pair<int32_t, float>>& candsOut)
{
    if (!PyDict_Check(dictObj))
    {
        return false;
    }
    Py_ssize_t const nItems = PyDict_Size(dictObj);
    if (nItems == 0)
    {
        sampledLp = std::numeric_limits<float>::quiet_NaN();
        sampledRank = 0;
        candsOut.clear();
        return true;
    }

    struct RawEntry
    {
        int32_t tid;
        float lp;
        uint32_t rank;
    };

    std::vector<RawEntry> raw;
    raw.reserve(static_cast<size_t>(nItems));

    bool foundTarget = false;
    float chosenLp = std::numeric_limits<float>::quiet_NaN();
    uint32_t chosenRank = 0;
    uint32_t nonTargetCount = 0;
    bool anyPositiveRank = false;

    PyObject* key = nullptr;
    PyObject* val = nullptr;
    Py_ssize_t pos = 0;
    while (PyDict_Next(dictObj, &pos, &key, &val))
    {
        int32_t const cid = toPyIntInt32(key, "logprob token id");
        float lpVal = 0.0F;
        uint32_t rkVal = 0;
        if (PyFloat_Check(val) || PyLong_Check(val))
        {
            lpVal = static_cast<float>(toDouble(val));
        }
        else
        {
            PyObject** vDictPtr = _PyObject_GetDictPtr(val);
            PyObject* vDict
                = (vDictPtr != nullptr && *vDictPtr != nullptr && PyDict_CheckExact(*vDictPtr)) ? *vDictPtr : nullptr;
            Ref lpAttr;
            PyObject* lpPtr = vDict != nullptr ? dictGetBorrowed(vDict, sn.logprob) : nullptr;
            if (lpPtr == nullptr)
            {
                lpAttr = getAttrOpt(val, sn.logprob);
                lpPtr = lpAttr.get();
                if (lpPtr == nullptr)
                {
                    return false;
                }
            }
            lpVal = static_cast<float>(toDouble(lpPtr));

            Ref rkAttr;
            PyObject* rkPtr = vDict != nullptr ? dictGetBorrowed(vDict, sn.rank) : nullptr;
            if (rkPtr == nullptr)
            {
                rkAttr = getAttrOpt(val, sn.rank);
                rkPtr = rkAttr.get();
            }
            if (rkPtr != nullptr && rkPtr != Py_None)
            {
                int64_t const rk = toInt64(rkPtr, 0, std::numeric_limits<uint32_t>::max(), "rank");
                rkVal = static_cast<uint32_t>(rk);
            }
        }
        if (rkVal > 0)
        {
            anyPositiveRank = true;
        }
        if (cid == targetTid)
        {
            foundTarget = true;
            chosenLp = lpVal;
            chosenRank = rkVal;
        }
        else
        {
            ++nonTargetCount;
        }
        raw.push_back(RawEntry{cid, lpVal, rkVal});
    }

    if (!foundTarget)
    {
        // Fall back to Python for out-of-target-id heuristic matching.
        return false;
    }

    sampledLp = chosenLp;
    sampledRank = chosenRank;
    candsOut.clear();

    // k = 0 single-entry dict carrying only target token with rank > 0.
    if (raw.size() == 1 && raw[0].tid == targetTid && chosenRank != 0)
    {
        return true;
    }

    // Separate in-top-k candidates from an appended out-of-top-k target token.
    bool targetOutsideTopk = chosenRank > 0 && chosenRank > nonTargetCount + 1;
    if (!targetOutsideTopk && nonTargetCount > 0)
    {
        std::vector<uint32_t> nonTargetRanks;
        nonTargetRanks.reserve(nonTargetCount);
        uint32_t maxNonTarget = 0;
        for (auto const& e : raw)
        {
            if (e.tid != targetTid && e.rank > 0)
            {
                nonTargetRanks.push_back(e.rank);
                maxNonTarget = std::max(maxNonTarget, e.rank);
            }
        }
        if (nonTargetRanks.size() == nonTargetCount)
        {
            if (chosenRank > nonTargetCount && maxNonTarget <= nonTargetCount)
            {
                targetOutsideTopk = true;
            }
            else
            {
                std::sort(nonTargetRanks.begin(), nonTargetRanks.end());
                bool contiguous = true;
                for (uint32_t k = 0; k < nonTargetCount; ++k)
                {
                    if (nonTargetRanks[k] != k + 1)
                    {
                        contiguous = false;
                        break;
                    }
                }
                if (contiguous)
                {
                    targetOutsideTopk = true;
                }
            }
        }
    }

    std::vector<RawEntry> filtered;
    filtered.reserve(raw.size());
    for (auto const& e : raw)
    {
        if (targetOutsideTopk && e.tid == targetTid)
        {
            continue;
        }
        filtered.push_back(e);
    }
    if (anyPositiveRank && filtered.size() > 1)
    {
        uint32_t const fallbackOrder
            = checkedUint32(static_cast<uint64_t>(filtered.size()) + 1U, "logprob candidate count");
        std::stable_sort(filtered.begin(), filtered.end(),
            [fallbackOrder](RawEntry const& a, RawEntry const& b)
            {
                uint32_t const ka = a.rank > 0 ? a.rank : fallbackOrder;
                uint32_t const kb = b.rank > 0 ? b.rank : fallbackOrder;
                return ka < kb;
            });
    }
    candsOut.reserve(filtered.size());
    for (auto const& e : filtered)
    {
        candsOut.emplace_back(e.tid, e.lp);
    }
    return true;
}

//! Fast-path encoder for a batch of homogeneous non-extra responses (plain decode / beam steps,
//! with or without logprobs / cum_log_probs, and with serialized C++ LlmResult._result bytes).
//! Returns serialized ServerMessage{frame} bytes (or Frame bytes if !serverMessage) when EVERY
//! response in the batch is eligible for the fast path; returns None if any response requires
//! RowExtra (error, first-row PromptInfo, SEQ_FINAL FinalInfo, handoff, tensors, perf or
//! speculative-decoding step_metrics, unsuppressed ctx chunk stats, ResponseWrapper, or
//! unsupported types) so the Python encoder handles it. When \p suppressCtxChunksCids is provided,
//! responses whose client_id is contained in it skip the non-final ctx chunk stats bail check.
nb::object encodeStepFast(nb::handle responses, uint64_t frameSeq, uint64_t iterFirst, uint64_t iterLast,
    uint64_t emitTimeNs, bool serverMessage, nb::object suppressCtxChunksCids = nb::none())
{
    StepNames const& sn = StepNames::get();
    Ref seq = fastSequence(responses.ptr(), "responses must be a sequence");
    Py_ssize_t const nResp = PyTuple_GET_SIZE(seq.get());
    PyObject* const suppressPtr = suppressCtxChunksCids.is_none() ? nullptr : suppressCtxChunksCids.ptr();
    bool const suppressIsSet = suppressPtr != nullptr && PyAnySet_Check(suppressPtr);

    EncodeInput in;
    in.frameSeq = frameSeq;
    in.iterFirst = iterFirst;
    in.iterLast = iterLast;
    in.emitTimeNs = emitTimeNs;
    // Reserve column buffers upfront so steady-state decode batches do not reallocate.
    size_t const reserveRows = static_cast<size_t>(nResp);
    in.handle.reserve(reserveRows);
    in.seq.reserve(reserveRows);
    in.tokens.reserve(reserveRows);
    in.tokenOffsets.reserve(reserveRows + 1);
    in.tokenOffsets.push_back(0);
    in.finish.reserve(reserveRows);
    in.rowFlags.reserve(reserveRows);
    in.stopIndex.reserve(reserveRows);
    in.replaceFrom.reserve(reserveRows);
    in.extraIndex.reserve(reserveRows);
    in.decodingIter.reserve(reserveRows);
    in.cachedTokens.reserve(reserveRows);
    in.avgDecodedTokensPerIter.reserve(reserveRows);
    in.cumLogprob.reserve(reserveRows);
    in.hasLpSampled.reserve(reserveRows);
    in.hasLpRank.reserve(reserveRows);
    in.hasLpTopk.reserve(reserveRows);

    std::vector<std::pair<int32_t, float>> tmpCands;
    DecodedCppResultFast cppRes;

    auto hasNonNoneAttr = [](PyObject* obj, PyObject* attr) -> bool
    {
        Ref v = getAttrOpt(obj, attr);
        return v.get() != nullptr && v.get() != Py_None;
    };
    auto hasTruthyAttr = [](PyObject* obj, PyObject* attr) -> bool
    {
        Ref v = getAttrOpt(obj, attr);
        return v.get() != nullptr && v.get() != Py_None && pyTruthy(v.get());
    };
    auto dictHasNonNone = [](PyObject* dict, PyObject* attr) -> bool
    {
        PyObject* v = dictGetBorrowed(dict, attr);
        return v != nullptr && v != Py_None;
    };
    auto dictHasTruthy = [](PyObject* dict, PyObject* attr) -> bool
    {
        PyObject* v = dictGetBorrowed(dict, attr);
        return v != nullptr && v != Py_None && (v == Py_True || (v != Py_False && pyTruthy(v)));
    };
    auto mappingHasNonEmptyValues = [](PyObject* obj) -> bool
    {
        if (obj == nullptr || obj == Py_None)
        {
            return false;
        }
        if (!PyDict_Check(obj))
        {
            return pyTruthy(obj);
        }
        if (PyDict_Size(obj) == 0)
        {
            return false;
        }
        PyObject* k = nullptr;
        PyObject* v = nullptr;
        Py_ssize_t pos = 0;
        while (PyDict_Next(obj, &pos, &k, &v))
        {
            if (v != nullptr && v != Py_None && pyTruthy(v))
            {
                return true;
            }
        }
        return false;
    };
    auto hasCtxChunkStats = [&sn](PyObject* res, PyObject* resDict) -> bool
    {
        auto readAttr = [res, resDict](PyObject* attr, Ref& owned) -> PyObject*
        {
            if (resDict != nullptr)
            {
                return dictGetBorrowed(resDict, attr);
            }
            owned = getAttrOpt(res, attr);
            return owned.get();
        };
        auto intAttrAtLeast = [&readAttr](PyObject* attr, long long threshold) -> bool
        {
            Ref owned;
            PyObject* v = readAttr(attr, owned);
            if (v == nullptr || v == Py_None)
            {
                return false;
            }
            if (PyBool_Check(v) || !PyLong_Check(v))
            {
                return true;
            }
            int overflow = 0;
            long long const num = PyLong_AsLongLongAndOverflow(v, &overflow);
            if (num == -1 && PyErr_Occurred())
            {
                PyErr_Clear();
                return true;
            }
            if (overflow != 0)
            {
                return overflow > 0;
            }
            return num >= threshold;
        };
        return intAttrAtLeast(sn.ctxNumChunks, 1) || intAttrAtLeast(sn.ctxComputedTokens, 1)
            || intAttrAtLeast(sn.ctxFirstBegin, 0);
    };
    auto hasActiveSpecDecStats = [&sn](PyObject* res, PyObject* resDict) -> bool
    {
        auto readAttr = [res, resDict](PyObject* attr, Ref& owned) -> PyObject*
        {
            if (resDict != nullptr)
            {
                return dictGetBorrowed(resDict, attr);
            }
            owned = getAttrOpt(res, attr);
            return owned.get();
        };
        auto seqHasNonZero = [](PyObject* obj) -> bool
        {
            if (obj == nullptr || obj == Py_None)
            {
                return false;
            }
            if (PyList_CheckExact(obj))
            {
                Py_ssize_t const n = PyList_GET_SIZE(obj);
                for (Py_ssize_t idx = 0; idx < n; ++idx)
                {
                    PyObject* item = PyList_GET_ITEM(obj, idx);
                    if (PyLong_Check(item))
                    {
                        int overflow = 0;
                        long long const val = PyLong_AsLongLongAndOverflow(item, &overflow);
                        if (val == -1 && PyErr_Occurred())
                        {
                            PyErr_Clear();
                            return true;
                        }
                        if (overflow != 0 || val != 0)
                        {
                            return true;
                        }
                    }
                    else
                    {
                        return true;
                    }
                }
                return false;
            }
            if (PyTuple_CheckExact(obj))
            {
                Py_ssize_t const n = PyTuple_GET_SIZE(obj);
                for (Py_ssize_t idx = 0; idx < n; ++idx)
                {
                    PyObject* item = PyTuple_GET_ITEM(obj, idx);
                    if (PyLong_Check(item))
                    {
                        int overflow = 0;
                        long long const val = PyLong_AsLongLongAndOverflow(item, &overflow);
                        if (val == -1 && PyErr_Occurred())
                        {
                            PyErr_Clear();
                            return true;
                        }
                        if (overflow != 0 || val != 0)
                        {
                            return true;
                        }
                    }
                    else
                    {
                        return true;
                    }
                }
                return false;
            }
            return true;
        };
        Ref draftedOwned;
        if (seqHasNonZero(readAttr(sn.perPosDrafted, draftedOwned)))
        {
            return true;
        }
        Ref acceptedOwned;
        if (seqHasNonZero(readAttr(sn.perPosAccepted, acceptedOwned)))
        {
            return true;
        }
        Ref totalsOwned;
        PyObject* totals = readAttr(sn.specDecTotals, totalsOwned);
        if (totals != nullptr && totals != Py_None)
        {
            if (!PyTuple_CheckExact(totals) && !PyList_CheckExact(totals))
            {
                return true;
            }
            Py_ssize_t const n = PyTuple_CheckExact(totals) ? PyTuple_GET_SIZE(totals) : PyList_GET_SIZE(totals);
            if (n >= 2)
            {
                for (Py_ssize_t idx = 0; idx < 2; ++idx)
                {
                    PyObject* item
                        = PyTuple_CheckExact(totals) ? PyTuple_GET_ITEM(totals, idx) : PyList_GET_ITEM(totals, idx);
                    if (!PyLong_Check(item))
                    {
                        return true;
                    }
                    int overflow = 0;
                    long long const val = PyLong_AsLongLongAndOverflow(item, &overflow);
                    if (val == -1 && PyErr_Occurred())
                    {
                        PyErr_Clear();
                        return true;
                    }
                    if (overflow != 0 || val != 0)
                    {
                        return true;
                    }
                }
            }
        }
        return false;
    };
    auto isCtxChunksSuppressed = [suppressPtr, suppressIsSet](PyObject* cidObj, uint64_t handleVal) -> bool
    {
        if (suppressPtr == nullptr)
        {
            return false;
        }
        Ref handleObj;
        PyObject* key = cidObj;
        if (!PyLong_CheckExact(cidObj))
        {
            handleObj = Ref(newULong(handleVal));
            key = handleObj.get();
        }
        int const ret = suppressIsSet ? PySet_Contains(suppressPtr, key) : PySequence_Contains(suppressPtr, key);
        if (ret < 0)
        {
            throwPythonError();
        }
        return ret != 0;
    };

    for (Py_ssize_t i = 0; i < nResp; ++i)
    {
        PyObject* rsp = PyTuple_GET_ITEM(seq.get(), i);
        // Fast path for standard instance-dict responses (LlmResponse, ZmqStepResponse, etc.):
        // avoids creating bound method objects or raising/clearing AttributeError per row.
        PyObject** rspDictPtr = _PyObject_GetDictPtr(rsp);
        PyObject* rspDict = (rspDictPtr != nullptr && *rspDictPtr != nullptr && PyDict_CheckExact(*rspDictPtr))
            ? *rspDictPtr
            : nullptr;

        if (rspDict != nullptr && dictGetBorrowed(rspDict, sn.privateResponse) != nullptr)
        {
            return nb::none();
        }
        if (rspDict == nullptr && PyObject_HasAttr(rsp, sn.privateResponse))
        {
            return nb::none();
        }
        PyObject* errBorrowed = rspDict != nullptr ? dictGetBorrowed(rspDict, sn.errorMsg) : nullptr;
        if (errBorrowed != nullptr)
        {
            if (errBorrowed != Py_None)
            {
                return nb::none();
            }
        }
        else
        {
            // Check has_error() BEFORE reading error_msg: C++ bindings.executor.Response
            // throws TllmException (RuntimeError) from getErrorMsg() when has_error() is false.
            Ref hasErrMethod = getAttrOpt(rsp, sn.hasError);
            if (hasErrMethod.get() != nullptr && PyCallable_Check(hasErrMethod.get()))
            {
                Ref isErr(PyObject_CallNoArgs(hasErrMethod.get()));
                isErr.checked();
                if (pyTruthy(isErr.get()))
                {
                    return nb::none();
                }
            }
            else
            {
                Ref errObj = getAttrOpt(rsp, sn.errorMsg);
                if (errObj.get() != nullptr && errObj.get() != Py_None)
                {
                    return nb::none();
                }
            }
        }
        Ref cidOwned;
        PyObject* cidPtr = rspDict != nullptr ? dictGetBorrowed(rspDict, sn.clientId) : nullptr;
        if (cidPtr == nullptr)
        {
            cidOwned = getAttrOpt(rsp, sn.clientId);
            cidPtr = cidOwned.get();
        }
        if (cidPtr == nullptr || cidPtr == Py_None)
        {
            return nb::none();
        }
        uint64_t const handle = toUint64(cidPtr, "client_id");

        Ref resOwned;
        PyObject* res = rspDict != nullptr ? dictGetBorrowed(rspDict, sn.result) : nullptr;
        if (res == nullptr)
        {
            resOwned = getAttrOpt(rsp, sn.result);
            res = resOwned.get();
        }
        if (res == nullptr || res == Py_None)
        {
            return nb::none();
        }

        // Check instance dict of result directly when available (LlmResult stores all
        // attributes directly in __dict__ and defines custom __getattr__).
        PyObject** resDictPtr = _PyObject_GetDictPtr(res);
        PyObject* resDict = (resDictPtr != nullptr && *resDictPtr != nullptr && PyDict_CheckExact(*resDictPtr))
            ? *resDictPtr
            : nullptr;

        PyObject* rawResultPtr = resDict != nullptr ? dictGetBorrowed(resDict, sn.privateResult) : nullptr;
        PyObject* pyResultPtr = resDict != nullptr ? dictGetBorrowed(resDict, sn.privatePyResult) : nullptr;
        Ref rawResultOwned;
        Ref pyResultOwned;
        if (resDict == nullptr)
        {
            rawResultOwned = getAttrOpt(res, sn.privateResult);
            rawResultPtr = rawResultOwned.get();
            pyResultOwned = getAttrOpt(res, sn.privatePyResult);
            pyResultPtr = pyResultOwned.get();
        }
        bool const isSerializedLlmResult = rawResultPtr != nullptr && PyBytes_Check(rawResultPtr)
            && pyResultPtr != nullptr && pyResultPtr != Py_None;

        uint16_t explicitFlags = 0;
        Ref logProbsSeq;
        Ref cumLogProbsSeq;
        int32_t stopIdx = kNoStopIndex;
        uint32_t replaceFrom = kNoReplaceFrom;
        uint32_t decodingIter = 0;
        uint32_t baseSeq = 0;
        uint32_t cachedTokens = 0;
        std::optional<float> avgDecodedTokensPerIter;
        bool useCppTokens = false;

        if (isSerializedLlmResult)
        {
            // Fast dict-backed checks for PyExecutor LlmResult + PyResult:
            // skips LlmResult.__getattr__ completely.
            PyObject* isFinalPtr = resDict != nullptr ? dictGetBorrowed(resDict, sn.isFinal) : nullptr;
            if (isFinalPtr != nullptr)
            {
                if (isFinalPtr == Py_True || (isFinalPtr != Py_False && pyTruthy(isFinalPtr)))
                {
                    return nb::none();
                }
            }
            else if (hasTruthyAttr(res, sn.isFinal))
            {
                return nb::none();
            }

            if (resDict != nullptr)
            {
                if (dictHasNonNone(resDict, sn.ctxUsage) || dictHasNonNone(resDict, sn.remoteTailStart)
                    || dictHasNonNone(resDict, sn.timeBreakdownMetrics) || dictHasNonNone(resDict, sn.routedExperts)
                    || dictHasNonNone(resDict, sn.signedHandoff) || dictHasNonNone(resDict, sn.expandedPromptTokens)
                    || dictHasNonNone(resDict, sn.promptLogprobs) || dictHasNonNone(resDict, sn.contextPhaseParams)
                    || dictHasNonNone(resDict, sn.contextLogits) || dictHasNonNone(resDict, sn.generationLogits)
                    || dictHasNonNone(resDict, sn.firstGenLogProbs) || dictHasNonNone(resDict, sn.firstGenLogits)
                    || dictHasNonNone(resDict, sn.mropePosIds) || dictHasNonNone(resDict, sn.mropePosDeltas)
                    || dictHasNonNone(resDict, sn.logProbs) || dictHasNonNone(resDict, sn.cumLogProbs)
                    || dictHasNonNone(resDict, sn.encoderOutput) || dictHasNonNone(resDict, sn.addCtxOutputs)
                    || dictHasNonNone(resDict, sn.addGenOutputs) || dictHasNonNone(resDict, sn.requestPerfMetrics)
                    || hasActiveSpecDecStats(res, resDict) || dictHasTruthy(resDict, sn.streamingTensorRanges)
                    || dictHasTruthy(resDict, sn.mmEmbeddingHandles) || dictHasTruthy(resDict, sn.mropePosIdsHandle)
                    || dictHasTruthy(resDict, sn.mropePosDeltasHandle) || dictHasTruthy(resDict, sn.isRequestDone)
                    || (!isCtxChunksSuppressed(cidPtr, handle) && hasCtxChunkStats(res, resDict)))
                {
                    return nb::none();
                }
                PyObject* rfPtr = dictGetBorrowed(resDict, sn.rowFlags);
                if (rfPtr != nullptr && rfPtr != Py_None)
                {
                    int64_t const rf = toInt64(rfPtr, 0, std::numeric_limits<uint16_t>::max(), "row_flags");
                    explicitFlags = static_cast<uint16_t>(rf);
                    if ((explicitFlags & (kRowFlagFirstRow | kRowFlagSeqFinal | kRowFlagHasExtra)) != 0)
                    {
                        return nb::none();
                    }
                }
                PyObject* stopPtr = dictGetBorrowed(resDict, sn.stopIndex);
                if (stopPtr != nullptr && stopPtr != Py_None)
                {
                    stopIdx = toPyIntInt32(stopPtr, "stop_index");
                }
                PyObject* replPtr = dictGetBorrowed(resDict, sn.replaceFrom);
                if (replPtr != nullptr && replPtr != Py_None)
                {
                    replaceFrom = toUint32(replPtr, "replace_from");
                }
                PyObject* cachedPtr = dictGetBorrowed(resDict, sn.cachedTokens);
                if (cachedPtr != nullptr && cachedPtr != Py_None)
                {
                    cachedTokens = toUint32(cachedPtr, "cached_tokens");
                }
                PyObject* avgDecPtr = dictGetBorrowed(resDict, sn.avgDecodedTokensPerIter);
                if (avgDecPtr != nullptr && avgDecPtr != Py_None)
                {
                    avgDecodedTokensPerIter = static_cast<float>(toPyFloat(avgDecPtr));
                }
            }
            else
            {
                if (hasNonNoneAttr(res, sn.ctxUsage) || hasNonNoneAttr(res, sn.remoteTailStart)
                    || hasNonNoneAttr(res, sn.timeBreakdownMetrics) || hasNonNoneAttr(res, sn.routedExperts)
                    || hasNonNoneAttr(res, sn.signedHandoff) || hasNonNoneAttr(res, sn.expandedPromptTokens)
                    || hasNonNoneAttr(res, sn.promptLogprobs) || hasNonNoneAttr(res, sn.contextPhaseParams)
                    || hasNonNoneAttr(res, sn.contextLogits) || hasNonNoneAttr(res, sn.generationLogits)
                    || hasNonNoneAttr(res, sn.firstGenLogProbs) || hasNonNoneAttr(res, sn.firstGenLogits)
                    || hasNonNoneAttr(res, sn.mropePosIds) || hasNonNoneAttr(res, sn.mropePosDeltas)
                    || hasNonNoneAttr(res, sn.encoderOutput) || hasNonNoneAttr(res, sn.addCtxOutputs)
                    || hasNonNoneAttr(res, sn.addGenOutputs) || hasNonNoneAttr(res, sn.requestPerfMetrics)
                    || hasActiveSpecDecStats(res, nullptr) || hasTruthyAttr(res, sn.streamingTensorRanges)
                    || hasTruthyAttr(res, sn.mmEmbeddingHandles) || hasTruthyAttr(res, sn.mropePosIdsHandle)
                    || hasTruthyAttr(res, sn.mropePosDeltasHandle) || hasTruthyAttr(res, sn.isRequestDone)
                    || (!isCtxChunksSuppressed(cidPtr, handle) && hasCtxChunkStats(res, nullptr)))
                {
                    return nb::none();
                }
                Ref rfObj = getAttrOpt(res, sn.rowFlags);
                if (rfObj.get() != nullptr && rfObj.get() != Py_None)
                {
                    int64_t const rf = toInt64(rfObj.get(), 0, std::numeric_limits<uint16_t>::max(), "row_flags");
                    explicitFlags = static_cast<uint16_t>(rf);
                    if ((explicitFlags & (kRowFlagFirstRow | kRowFlagSeqFinal | kRowFlagHasExtra)) != 0)
                    {
                        return nb::none();
                    }
                }
                Ref stopObj = getAttrOpt(res, sn.stopIndex);
                if (stopObj.get() != nullptr && stopObj.get() != Py_None)
                {
                    stopIdx = toPyIntInt32(stopObj.get(), "stop_index");
                }
                Ref replObj = getAttrOpt(res, sn.replaceFrom);
                if (replObj.get() != nullptr && replObj.get() != Py_None)
                {
                    replaceFrom = toUint32(replObj.get(), "replace_from");
                }
                Ref cachedObj = getAttrOpt(res, sn.cachedTokens);
                if (cachedObj.get() != nullptr && cachedObj.get() != Py_None)
                {
                    cachedTokens = toUint32(cachedObj.get(), "cached_tokens");
                }
                Ref avgDecObj = getAttrOpt(res, sn.avgDecodedTokensPerIter);
                if (avgDecObj.get() != nullptr && avgDecObj.get() != Py_None)
                {
                    avgDecodedTokensPerIter = static_cast<float>(toPyFloat(avgDecObj.get()));
                }
            }

            PyObject* pyRes = pyResultPtr;
            PyObject** pyResDictPtr = _PyObject_GetDictPtr(pyRes);
            PyObject* pyResDict
                = (pyResDictPtr != nullptr && *pyResDictPtr != nullptr && PyDict_CheckExact(*pyResDictPtr))
                ? *pyResDictPtr
                : nullptr;
            if (pyResDict != nullptr)
            {
                if (dictHasNonNone(pyResDict, sn.privateContextLogits)
                    || dictHasNonNone(pyResDict, sn.privateGenerationLogits)
                    || dictHasNonNone(pyResDict, sn.privateFirstGenLogProbs)
                    || dictHasNonNone(pyResDict, sn.privateMmEmbeddings)
                    || dictHasNonNone(pyResDict, sn.privateMropePosIds)
                    || dictHasNonNone(pyResDict, sn.privateMropePosDeltas)
                    || mappingHasNonEmptyValues(dictGetBorrowed(pyResDict, sn.privateAddCtxOutputs))
                    || mappingHasNonEmptyValues(dictGetBorrowed(pyResDict, sn.privateAddGenOutputs))
                    || dictHasNonNone(pyResDict, sn.privateEncoderOutput)
                    || dictHasNonNone(pyResDict, sn.ctxPromptLogprobRows)
                    || dictHasNonNone(pyResDict, sn.ctxPromptLastLogprobs))
                {
                    return nb::none();
                }
            }
            else
            {
                Ref addCtx = getAttrOpt(pyRes, sn.privateAddCtxOutputs);
                Ref addGen = getAttrOpt(pyRes, sn.privateAddGenOutputs);
                if (hasNonNoneAttr(pyRes, sn.privateContextLogits) || hasNonNoneAttr(pyRes, sn.privateGenerationLogits)
                    || hasNonNoneAttr(pyRes, sn.privateFirstGenLogProbs)
                    || hasNonNoneAttr(pyRes, sn.privateMmEmbeddings) || hasNonNoneAttr(pyRes, sn.privateMropePosIds)
                    || hasNonNoneAttr(pyRes, sn.privateMropePosDeltas) || mappingHasNonEmptyValues(addCtx.get())
                    || mappingHasNonEmptyValues(addGen.get()) || hasNonNoneAttr(pyRes, sn.privateEncoderOutput)
                    || hasNonNoneAttr(pyRes, sn.ctxPromptLogprobRows)
                    || hasNonNoneAttr(pyRes, sn.ctxPromptLastLogprobs))
                {
                    return nb::none();
                }
            }

            if (!parseSerializedCppResultFast(
                    PyBytes_AS_STRING(rawResultPtr), static_cast<size_t>(PyBytes_GET_SIZE(rawResultPtr)), cppRes))
            {
                return nb::none();
            }
            if (cppRes.isFinal || cppRes.isSequenceFinal)
            {
                return nb::none();
            }
            for (uint8_t fr : cppRes.finishReasons)
            {
                if (fr != 0)
                {
                    return nb::none();
                }
            }
            PyObject* lpStoragePtr = pyResDict != nullptr ? dictGetBorrowed(pyResDict, sn.privateLogProbs) : nullptr;
            Ref lpStorageOwned;
            if (pyResDict == nullptr)
            {
                lpStorageOwned = getAttrOpt(pyRes, sn.privateLogProbs);
                lpStoragePtr = lpStorageOwned.get();
            }
            if (lpStoragePtr != nullptr && lpStoragePtr != Py_None && pyTruthy(lpStoragePtr))
            {
                PyObject** lpsDictPtr = _PyObject_GetDictPtr(lpStoragePtr);
                PyObject* lpsDict = (lpsDictPtr != nullptr && *lpsDictPtr != nullptr && PyDict_CheckExact(*lpsDictPtr))
                    ? *lpsDictPtr
                    : nullptr;
                if (lpsDict != nullptr)
                {
                    PyObject* lpVal = dictGetBorrowed(lpsDict, sn.logProbs);
                    PyObject* clpVal = dictGetBorrowed(lpsDict, sn.cumLogProbs);
                    if (lpVal != nullptr)
                    {
                        logProbsSeq = Ref(Py_NewRef(lpVal));
                    }
                    if (clpVal != nullptr)
                    {
                        cumLogProbsSeq = Ref(Py_NewRef(clpVal));
                    }
                }
                else
                {
                    logProbsSeq = getAttrOpt(lpStoragePtr, sn.logProbs);
                    cumLogProbsSeq = getAttrOpt(lpStoragePtr, sn.cumLogProbs);
                }
            }
            if (cppRes.decodingIter < 0 || cppRes.sequenceIndex < 0)
            {
                return nb::none();
            }
            decodingIter = static_cast<uint32_t>(cppRes.decodingIter);
            baseSeq = static_cast<uint32_t>(cppRes.sequenceIndex);
            if (!avgDecodedTokensPerIter.has_value())
            {
                // C++ bindings.executor.Result always has float avg_decoded_tokens_per_iter;
                // match Python codec._build_frame_rows after res.deserialize().
                avgDecodedTokensPerIter = cppRes.avgDecodedTokensPerIter;
            }
            useCppTokens = true;
        }
        else
        {
            // Quick bail on final responses (require FinalInfo RowExtra) or special flags/extras.
            Ref isFinalObj = getAttrOpt(res, sn.isFinal);
            if (isFinalObj.get() != nullptr && pyTruthy(isFinalObj.get()))
            {
                return nb::none();
            }
            Ref isSeqFinalObj = getAttrOpt(res, sn.isSequenceFinal);
            if (isSeqFinalObj.get() != nullptr && pyTruthy(isSeqFinalObj.get()))
            {
                return nb::none();
            }
            Ref isReqDoneObj = getAttrOpt(res, sn.isRequestDone);
            if (isReqDoneObj.get() != nullptr && pyTruthy(isReqDoneObj.get()))
            {
                return nb::none();
            }
            Ref rowFlagsObj = getAttrOpt(res, sn.rowFlags);
            if (rowFlagsObj.get() != nullptr && rowFlagsObj.get() != Py_None)
            {
                int64_t const rf = toInt64(rowFlagsObj.get(), 0, std::numeric_limits<uint16_t>::max(), "row_flags");
                explicitFlags = static_cast<uint16_t>(rf);
                if ((explicitFlags & (kRowFlagFirstRow | kRowFlagSeqFinal | kRowFlagHasExtra)) != 0)
                {
                    return nb::none();
                }
            }
            // Bail if any cold/extra/disagg/step_metrics field is populated on a Python result object.
            if (hasNonNoneAttr(res, sn.contextPhaseParams) || hasNonNoneAttr(res, sn.signedHandoff)
                || hasNonNoneAttr(res, sn.promptLogprobs) || hasNonNoneAttr(res, sn.contextLogits)
                || hasNonNoneAttr(res, sn.generationLogits) || hasNonNoneAttr(res, sn.firstGenLogProbs)
                || hasNonNoneAttr(res, sn.firstGenLogits) || hasNonNoneAttr(res, sn.mropePosIds)
                || hasNonNoneAttr(res, sn.mropePosDeltas) || hasNonNoneAttr(res, sn.ctxPromptLogprobRows)
                || hasNonNoneAttr(res, sn.ctxPromptLastLogprobs) || hasNonNoneAttr(res, sn.encoderOutput)
                || hasNonNoneAttr(res, sn.routedExperts) || hasNonNoneAttr(res, sn.addCtxOutputs)
                || hasNonNoneAttr(res, sn.addGenOutputs) || hasNonNoneAttr(res, sn.expandedPromptTokens)
                || hasNonNoneAttr(res, sn.requestPerfMetrics) || hasNonNoneAttr(res, sn.timeBreakdownMetrics)
                || hasActiveSpecDecStats(res, nullptr) || hasNonNoneAttr(res, sn.ctxUsage)
                || hasNonNoneAttr(res, sn.remoteTailStart)
                || (!isCtxChunksSuppressed(cidPtr, handle) && hasCtxChunkStats(res, nullptr))
                || hasTruthyAttr(res, sn.streamingTensorRanges) || hasTruthyAttr(res, sn.mmEmbeddingHandles)
                || hasTruthyAttr(res, sn.mropePosIdsHandle) || hasTruthyAttr(res, sn.mropePosDeltasHandle))
            {
                return nb::none();
            }
            Ref frSeqObj = getAttrOpt(res, sn.finishReasons);
            if (frSeqObj.get() != nullptr && frSeqObj.get() != Py_None)
            {
                Ref frFast = fastSequence(frSeqObj.get(), "finish_reasons must be a sequence");
                Py_ssize_t const nFr = PyTuple_GET_SIZE(frFast.get());
                for (Py_ssize_t f = 0; f < nFr; ++f)
                {
                    PyObject* frItem = PyTuple_GET_ITEM(frFast.get(), f);
                    if (PyLong_Check(frItem))
                    {
                        if (PyLong_AsLong(frItem) != 0 || PyErr_Occurred())
                        {
                            PyErr_Clear();
                            return nb::none();
                        }
                    }
                    else
                    {
                        Ref frName = getAttrOpt(frItem, sn.name);
                        if (frName.get() == nullptr || !PyUnicode_Check(frName.get()))
                        {
                            return nb::none();
                        }
                        char const* frUtf8 = PyUnicode_AsUTF8(frName.get());
                        if (frUtf8 == nullptr)
                        {
                            PyErr_Clear();
                            return nb::none();
                        }
                        if (std::strcmp(frUtf8, "NOT_FINISHED") != 0)
                        {
                            return nb::none();
                        }
                    }
                }
            }
            Ref seqIdxObj = getAttrOpt(res, sn.sequenceIndex);
            if (seqIdxObj.get() != nullptr && seqIdxObj.get() != Py_None)
            {
                baseSeq = toUint32(seqIdxObj.get(), "sequence_index");
            }
            Ref stopObj = getAttrOpt(res, sn.stopIndex);
            if (stopObj.get() != nullptr && stopObj.get() != Py_None)
            {
                stopIdx = toPyIntInt32(stopObj.get(), "stop_index");
            }
            Ref replObj = getAttrOpt(res, sn.replaceFrom);
            if (replObj.get() != nullptr && replObj.get() != Py_None)
            {
                replaceFrom = toUint32(replObj.get(), "replace_from");
            }
            Ref decIterObj = getAttrOpt(res, sn.decodingIter);
            if (decIterObj.get() != nullptr && decIterObj.get() != Py_None)
            {
                decodingIter = toUint32(decIterObj.get(), "decoding_iter");
            }
            Ref cachedObj = getAttrOpt(res, sn.cachedTokens);
            if (cachedObj.get() != nullptr && cachedObj.get() != Py_None)
            {
                cachedTokens = toUint32(cachedObj.get(), "cached_tokens");
            }
            Ref avgDecObj = getAttrOpt(res, sn.avgDecodedTokensPerIter);
            if (avgDecObj.get() != nullptr && avgDecObj.get() != Py_None)
            {
                avgDecodedTokensPerIter = static_cast<float>(toPyFloat(avgDecObj.get()));
            }
            logProbsSeq = getAttrOpt(res, sn.logProbs);
            cumLogProbsSeq = getAttrOpt(res, sn.cumLogProbs);
        }

        Py_ssize_t lpBeams = 0;
        Ref lpFast;
        if (logProbsSeq.get() != nullptr && logProbsSeq.get() != Py_None)
        {
            lpFast = fastSequence(logProbsSeq.get(), "log_probs must be a sequence");
            lpBeams = PyTuple_GET_SIZE(lpFast.get());
        }
        Py_ssize_t clpBeams = 0;
        Ref clpFast;
        if (cumLogProbsSeq.get() != nullptr && cumLogProbsSeq.get() != Py_None)
        {
            clpFast = fastSequence(cumLogProbsSeq.get(), "cum_log_probs must be a sequence");
            clpBeams = PyTuple_GET_SIZE(clpFast.get());
        }

        // Read output_token_ids for Branch B.
        Ref pyOutToksFast;
        size_t numSeqs = 0;
        if (useCppTokens)
        {
            numSeqs = cppRes.outputTokenIds.size();
        }
        else
        {
            Ref outToksObj = getAttrOpt(res, sn.outputTokenIds);
            if (outToksObj.get() == nullptr || outToksObj.get() == Py_None)
            {
                return nb::none();
            }
            pyOutToksFast = fastSequence(outToksObj.get(), "output_token_ids must be a sequence");
            Py_ssize_t const nBeams = PyTuple_GET_SIZE(pyOutToksFast.get());
            if (nBeams <= 0)
            {
                return nb::none();
            }
            numSeqs = static_cast<size_t>(nBeams);
        }

        std::vector<int32_t> pyTokBuf;
        for (size_t sIdx = 0; sIdx < numSeqs; ++sIdx)
        {
            uint32_t const seqNum = numSeqs > 1 ? checkedUint32(sIdx, "seq") : baseSeq;
            int32_t const* tokPtr = nullptr;
            size_t nt = 0;
            if (useCppTokens)
            {
                auto const& toks = cppRes.outputTokenIds[sIdx];
                tokPtr = toks.data();
                nt = toks.size();
            }
            else
            {
                Ref beamToks = fastSequence(PyTuple_GET_ITEM(pyOutToksFast.get(), static_cast<Py_ssize_t>(sIdx)),
                    "output_token_ids row must be a sequence");
                nt = static_cast<size_t>(PyTuple_GET_SIZE(beamToks.get()));
                pyTokBuf.resize(nt);
                for (size_t t = 0; t < nt; ++t)
                {
                    pyTokBuf[t] = toPyIntInt32(PyTuple_GET_ITEM(beamToks.get(), static_cast<Py_ssize_t>(t)), "token");
                }
                tokPtr = pyTokBuf.data();
            }

            if (in.tokens.size() > std::numeric_limits<uint32_t>::max()
                || static_cast<uint64_t>(nt)
                    > std::numeric_limits<uint32_t>::max() - static_cast<uint64_t>(in.tokens.size()))
            {
                throw std::overflow_error("token_offsets exceeds uint32_t range");
            }

            in.handle.push_back(handle);
            in.seq.push_back(seqNum);
            in.needSeq |= seqNum != 0;
            in.tokens.insert(in.tokens.end(), tokPtr, tokPtr + nt);
            in.tokenOffsets.push_back(checkedUint32(in.tokens.size(), "token_offsets"));
            in.finish.push_back(0U);
            in.stopIndex.push_back(stopIdx);
            in.needStopIndex |= stopIdx != kNoStopIndex;
            in.replaceFrom.push_back(replaceFrom);
            in.needReplaceFrom |= replaceFrom != kNoReplaceFrom;
            in.extraIndex.push_back(kNoExtraIndex);
            in.decodingIter.push_back(decodingIter);
            in.needDecodingIter |= decodingIter != 0;
            in.cachedTokens.push_back(cachedTokens);
            in.needCachedTokens |= cachedTokens != 0;
            if (avgDecodedTokensPerIter.has_value())
            {
                in.needAvgDecodedTokensPerIter = true;
                in.avgDecodedTokensPerIter.push_back(*avgDecodedTokensPerIter);
            }
            else
            {
                in.avgDecodedTokensPerIter.push_back(std::numeric_limits<float>::quiet_NaN());
            }

            if (clpFast.get() != nullptr && static_cast<Py_ssize_t>(sIdx) < clpBeams)
            {
                PyObject* clpItem = PyTuple_GET_ITEM(clpFast.get(), static_cast<Py_ssize_t>(sIdx));
                if (clpItem != Py_None)
                {
                    in.needCumLogprob = true;
                    in.cumLogprob.push_back(toPyFloat(clpItem));
                }
                else
                {
                    in.cumLogprob.push_back(std::numeric_limits<double>::quiet_NaN());
                }
            }
            else
            {
                in.cumLogprob.push_back(std::numeric_limits<double>::quiet_NaN());
            }

            uint16_t rowFlagsVal = static_cast<uint16_t>(explicitFlags & ~static_cast<uint16_t>(kRowFlagHasLogprobs));
            bool rowHasSampled = false;
            bool rowHasRank = false;
            bool rowHasTopk = false;
            if (lpFast.get() != nullptr && static_cast<Py_ssize_t>(sIdx) < lpBeams && nt > 0)
            {
                PyObject* lpBeamItem = PyTuple_GET_ITEM(lpFast.get(), static_cast<Py_ssize_t>(sIdx));
                if (lpBeamItem != Py_None)
                {
                    Ref rowLpFast = fastSequence(lpBeamItem, "log_probs row must be a sequence");
                    size_t const lpLen = static_cast<size_t>(PyTuple_GET_SIZE(rowLpFast.get()));
                    bool const omitFirst = (lpLen + 1U == nt);
                    if (lpLen != nt && !omitFirst)
                    {
                        return nb::none();
                    }
                    rowHasSampled = true;
                    in.needLpSampled = true;
                    rowFlagsVal |= static_cast<uint16_t>(kRowFlagHasLogprobs);
                    if (omitFirst)
                    {
                        rowFlagsVal |= static_cast<uint16_t>(kRowFlagOmitFirstLogprob);
                    }

                    size_t const rankStart = in.lpRankValues.size();
                    size_t const topkCountStart = in.lpTopkCounts.size();
                    size_t const topkIdsStart = in.lpTopkIds.size();
                    if (omitFirst)
                    {
                        // Pad slot 0 with ordinary quiet NaN aligned with token 0;
                        // ROW_FLAG_OMIT_FIRST_LOGPROB signals omission to the decoder.
                        in.lpSampledValues.push_back(std::numeric_limits<float>::quiet_NaN());
                        in.lpRankValues.push_back(0U);
                        in.lpTopkCounts.push_back(0U);
                    }
                    size_t const tokOffset = omitFirst ? 1U : 0U;
                    for (size_t eIdx = 0; eIdx < lpLen; ++eIdx)
                    {
                        PyObject* entry = PyTuple_GET_ITEM(rowLpFast.get(), static_cast<Py_ssize_t>(eIdx));
                        if (PyFloat_Check(entry) || PyLong_Check(entry))
                        {
                            in.lpSampledValues.push_back(static_cast<float>(toDouble(entry)));
                            in.lpRankValues.push_back(0U);
                            in.lpTopkCounts.push_back(0U);
                        }
                        else if (PyDict_Check(entry))
                        {
                            float sLp = 0.0F;
                            uint32_t sRk = 0;
                            if (!extractDictLogprobEntry(entry, tokPtr[tokOffset + eIdx], sn, sLp, sRk, tmpCands))
                            {
                                return nb::none();
                            }
                            in.lpSampledValues.push_back(sLp);
                            in.lpRankValues.push_back(sRk);
                            if (sRk != 0)
                            {
                                rowHasRank = true;
                            }
                            in.lpTopkCounts.push_back(checkedUint32(tmpCands.size(), "lp_topk count"));
                            if (!tmpCands.empty())
                            {
                                rowHasTopk = true;
                                for (auto const& kv : tmpCands)
                                {
                                    in.lpTopkIds.push_back(kv.first);
                                    in.lpTopkLogprobs.push_back(kv.second);
                                }
                            }
                        }
                        else
                        {
                            return nb::none();
                        }
                    }
                    if (rowHasRank)
                    {
                        in.needLpRank = true;
                    }
                    else
                    {
                        in.lpRankValues.resize(rankStart);
                    }
                    if (rowHasTopk)
                    {
                        in.needLpTopk = true;
                    }
                    else
                    {
                        in.lpTopkCounts.resize(topkCountStart);
                        in.lpTopkIds.resize(topkIdsStart);
                        in.lpTopkLogprobs.resize(topkIdsStart);
                    }
                }
            }
            in.rowFlags.push_back(rowFlagsVal);
            in.hasLpSampled.push_back(rowHasSampled ? 1 : 0);
            in.hasLpRank.push_back(rowHasRank ? 1 : 0);
            in.hasLpTopk.push_back(rowHasTopk ? 1 : 0);
            ++in.nRows;
            static_cast<void>(checkedUint32(in.nRows, "n_rows"));
        }
    }

    std::string out;
    {
        nb::gil_scoped_release release;
        out = packFrame(in, serverMessage);
    }
    return toBytes(out);
}

//! Fast-path proxy decoder for ServerMessage{frame} bytes without RowExtra or piggybacked
//! frame messages (acks, iteration_stats, lora_set_changed). Directly unpacks the protobuf
//! Frame without the GIL and constructs (frame_seq, responses) where each response is an
//! instance of \p responseType holding a \p resultType (with __slots__), Logprob instances
//! built via tp_new, and multi-beam rows coalesced in C++. Returns None if the message is not
//! a "frame", carries piggybacked acks/iteration_stats/lora_set_changed, or if ANY row carries
//! a RowExtra or FINISH_REASON_ERROR / FINISH_REASON_CONTEXT_DONE / unknown finish code,
//! letting the full Python path handle it.
nb::object decodeStepServerMessageFast(nb::handle data, nb::handle resultsMap, nb::handle responseType,
    nb::handle resultType, nb::tuple finishReasons, nb::handle logprobType)
{
    BytesArg arg(data);
    size_t const nFinishReasons = finishReasons.size();
    DecodedFrame d;
    bool eligible = false;
    {
        nb::gil_scoped_release release;
        pbv1::ServerMessage message;
        parseOrThrow(message, arg.data(), "ServerMessage");
        if (message.payload_case() == pbv1::ServerMessage::kFrame)
        {
            auto const& frame = message.frame();
            if (frame.acks_size() == 0 && frame.iteration_stats_size() == 0 && frame.lora_set_changed_size() == 0
                && frame.extras_size() == 0 && frame.extra_index().empty())
            {
                unpackFrame(frame, d);
                eligible = true;
                for (size_t i = 0; i < d.nRows; ++i)
                {
                    if (d.finish[i] > kMaxKnownFinishReason || d.finish[i] == kFinishReasonError
                        || d.finish[i] == kFinishReasonContextDone || d.finish[i] >= nFinishReasons
                        || (d.rowFlags[i] & kRowFlagHasExtra) != 0)
                    {
                        eligible = false;
                        break;
                    }
                }
            }
        }
    }
    if (!eligible)
    {
        return nb::none();
    }

    StepNames const& sn = StepNames::get();
    if (!PyType_Check(responseType.ptr()) || !PyType_Check(resultType.ptr()) || !PyType_Check(logprobType.ptr()))
    {
        raise(PyExc_TypeError, "response_type, result_type, and logprob_type must be classes");
    }
    PyTypeObject* const rspT = reinterpret_cast<PyTypeObject*>(responseType.ptr());
    PyTypeObject* const resT = reinterpret_cast<PyTypeObject*>(resultType.ptr());
    PyTypeObject* const lpT = reinterpret_cast<PyTypeObject*>(logprobType.ptr());
    if (rspT->tp_new == nullptr || resT->tp_new == nullptr || lpT->tp_new == nullptr)
    {
        raise(PyExc_TypeError, "response_type, result_type, and logprob_type must be instantiable classes");
    }
    bool const hasResultsMap = resultsMap.is_valid() && !resultsMap.is_none();
    if (hasResultsMap && !PyDict_Check(resultsMap.ptr()))
    {
        return nb::none();
    }
    Ref emptyArgs(PyTuple_New(0));
    emptyArgs.checked();
    Ref frameSeqObj(newULong(d.frameSeq));

    auto setAttr = [](PyObject* obj, PyObject* attr, PyObject* val)
    {
        if (PyObject_SetAttr(obj, attr, val) < 0)
        {
            throwPythonError();
        }
    };

    auto makeLogprob = [&](float val, PyObject* rkObj) -> PyObject*
    {
        Ref obj(lpT->tp_new(lpT, emptyArgs.get(), nullptr));
        obj.checked();
        Ref fl(newFloat(static_cast<double>(val)));
        setAttr(obj.get(), sn.logprob, fl.get());
        setAttr(obj.get(), sn.rank, rkObj);
        return obj.release();
    };

    // Helper: lookup sampling_params for a client handle.
    auto lookupSamplingParams = [&](PyObject* cidObj) -> Ref
    {
        if (!hasResultsMap)
        {
            return Ref();
        }
        PyObject* genRes = PyDict_GetItemWithError(resultsMap.ptr(), cidObj);
        if (genRes == nullptr)
        {
            if (PyErr_Occurred())
            {
                throwPythonError();
            }
            return Ref();
        }
        return getAttrOpt(genRes, sn.samplingParams);
    };

    auto isBeamRow = [&](Ref const& spObj, uint32_t replaceFrom) -> bool
    {
        if (spObj.get() != nullptr && spObj.get() != Py_None)
        {
            Ref ubs = getAttrOpt(spObj.get(), sn.useBeamSearch);
            if (ubs.get() != nullptr)
            {
                return pyTruthy(ubs.get());
            }
        }
        return replaceFrom != kNoReplaceFrom;
    };

    auto buildRowLogprobs = [&](size_t rowIdx, bool simpleFormat) -> PyObject*
    {
        uint32_t const t0 = d.tokenOffsets[rowIdx];
        uint32_t const t1 = d.tokenOffsets[rowIdx + 1];
        if ((d.rowFlags[rowIdx] & kRowFlagHasLogprobs) == 0 || !d.hasLpSampled || t1 <= t0)
        {
            return nullptr;
        }
        // Strip slot 0 padding inserted when disaggregated generation_only omits logprobs
        // for token 0 (len(lp_seq) == len(tokens) - 1), signaled by ROW_FLAG_OMIT_FIRST_LOGPROB.
        uint32_t startT = t0;
        if ((d.rowFlags[rowIdx] & kRowFlagOmitFirstLogprob) != 0)
        {
            startT = t0 + 1;
        }
        Ref perTok(PyList_New(static_cast<Py_ssize_t>(t1 - startT)));
        perTok.checked();
        for (uint32_t t = startT; t < t1; ++t)
        {
            float const sampledLp = d.lpSampled[t];
            int32_t const tokId = d.tokens[t];
            uint32_t const c0 = d.hasLpTopk ? d.lpTopkOffsets[t] : 0U;
            uint32_t const c1 = d.hasLpTopk ? d.lpTopkOffsets[t + 1] : 0U;
            if (simpleFormat)
            {
                float outLp = sampledLp;
                if (c1 > c0)
                {
                    for (uint32_t c = c0; c < c1; ++c)
                    {
                        if (d.lpTopkIds[c] == tokId)
                        {
                            outLp = d.lpTopkLogprobs[c];
                        }
                    }
                }
                PyList_SET_ITEM(
                    perTok.get(), static_cast<Py_ssize_t>(t - startT), newFloat(static_cast<double>(outLp)));
                continue;
            }
            uint32_t const rk = d.hasLpRank ? d.lpRank[t] : 0U;
            if (c1 > c0 || rk != 0)
            {
                float targetLp = sampledLp;
                for (uint32_t c = c0; c < c1; ++c)
                {
                    if (d.lpTopkIds[c] == tokId)
                    {
                        targetLp = d.lpTopkLogprobs[c];
                    }
                }
                Ref dict(PyDict_New());
                dict.checked();
                // Preserve native sampler invariant: sampled token is always the first dict key.
                {
                    Ref keyObj(newLong(tokId));
                    Ref rkObj(rk != 0 ? newLong(rk) : Py_NewRef(Py_None));
                    Ref lpObj(makeLogprob(targetLp, rkObj.get()));
                    if (PyDict_SetItem(dict.get(), keyObj.get(), lpObj.get()) < 0)
                    {
                        throwPythonError();
                    }
                }
                for (uint32_t c = c0; c < c1; ++c)
                {
                    int32_t const cid = d.lpTopkIds[c];
                    if (cid == tokId)
                    {
                        continue;
                    }
                    Ref keyObj(newLong(cid));
                    Ref rkObj(newLong(c - c0 + 1));
                    Ref lpObj(makeLogprob(d.lpTopkLogprobs[c], rkObj.get()));
                    if (PyDict_SetItem(dict.get(), keyObj.get(), lpObj.get()) < 0)
                    {
                        throwPythonError();
                    }
                }
                PyList_SET_ITEM(perTok.get(), static_cast<Py_ssize_t>(t - startT), dict.release());
            }
            else
            {
                PyList_SET_ITEM(
                    perTok.get(), static_cast<Py_ssize_t>(t - startT), newFloat(static_cast<double>(sampledLp)));
            }
        }
        return perTok.release();
    };

    size_t const n = d.nRows;
    Ref outList(PyList_New(0));
    outList.checked();

    // Map handle -> active beam-group response result for this handle, plus its beam metadata,
    // so multi-beam coalescing mirrors proxy_decode_raw_frame and bails to Python on any
    // mismatched optional column presence or duplicate-sequence multi-iteration rows.
    constexpr uint32_t kInlineSeqBits = 64U;

    struct HandleAnchor
    {
        PyObject* resPtr{nullptr};
        uint64_t seenSeqMask{0U};
        std::vector<uint32_t> seenSeqOverflow;
        uint32_t lastSeq{0U};
        uint32_t cachedTokens{0U};
        uint32_t decodingIter{0U};
        uint16_t rowFlags{0U};
        int32_t stopIndex{kNoStopIndex};
        uint32_t replaceFrom{kNoReplaceFrom};
        bool isBeam{false};
        bool hasClp{false};
        bool hasLp{false};
        bool hasAvgDecoded{false};

        [[nodiscard]] bool hasSeq(uint32_t s) const
        {
            if (s < kInlineSeqBits)
            {
                return (seenSeqMask & (uint64_t{1} << s)) != 0U;
            }
            return std::find(seenSeqOverflow.begin(), seenSeqOverflow.end(), s) != seenSeqOverflow.end();
        }

        void addSeq(uint32_t s)
        {
            if (s < kInlineSeqBits)
            {
                seenSeqMask |= (uint64_t{1} << s);
            }
            else if (std::find(seenSeqOverflow.begin(), seenSeqOverflow.end(), s) == seenSeqOverflow.end())
            {
                seenSeqOverflow.push_back(s);
            }
        }
    };

    std::unordered_map<uint64_t, HandleAnchor> handleAnchors;

    auto const asLong = [](int32_t v) { return newLong(v); };

    for (size_t i = 0; i < n; ++i)
    {
        uint64_t const handle = d.handle[i];
        Ref cidObj(newULong(handle));
        Ref spObj = lookupSamplingParams(cidObj.get());
        bool const beam = isBeamRow(spObj, d.replaceFrom[i]);
        bool simpleLp = false;
        if (spObj.get() != nullptr && spObj.get() != Py_None)
        {
            Ref sFmt = getAttrOpt(spObj.get(), sn.logprobsSimpleFormat);
            if (sFmt.get() != nullptr)
            {
                simpleLp = pyTruthy(sFmt.get());
            }
        }

        uint32_t const t0 = d.tokenOffsets[i];
        uint32_t const t1 = d.tokenOffsets[i + 1];
        Ref rowToks(newList(d.tokens.data() + t0, t1 - t0, asLong));
        PyObject* frObj = finishReasons[d.finish[i]].ptr();
        bool const reqDone = (d.rowFlags[i] & kRowFlagRequestDone) != 0;
        bool const hasClp = d.hasCumLogprob && !std::isnan(d.cumLogprob[i]);
        bool const hasAvgDecoded = d.hasAvgDecodedTokensPerIter && !std::isnan(d.avgDecodedTokensPerIter[i]);
        Ref rowLp(buildRowLogprobs(i, simpleLp));
        bool const hasLp = rowLp.get() != nullptr;

        auto const anchorIt = handleAnchors.find(handle);
        if (anchorIt != handleAnchors.end())
        {
            HandleAnchor& anchor = anchorIt->second;
            if (beam || anchor.isBeam)
            {
                if (anchor.hasSeq(d.seq[i]) || d.seq[i] < anchor.lastSeq)
                {
                    // Multiple rows for the same beam sequence or out-of-order beam rows in one frame;
                    // bail to Python so sorting and ordering match the reference decoder.
                    return nb::none();
                }
                // If optional per-beam columns disagree across beams, fall back to Python
                // rather than misaligning beam indices in cum_log_probs / log_probs.
                if (anchor.hasClp != hasClp || anchor.hasLp != hasLp)
                {
                    return nb::none();
                }
                PyObject* prevRes = anchor.resPtr;
                Ref prevToks = getAttr(prevRes, sn.outputTokenIds);
                if (PyList_Append(prevToks.get(), rowToks.get()) < 0)
                {
                    throwPythonError();
                }
                Ref prevFrs = getAttr(prevRes, sn.finishReasons);
                if (PyList_Append(prevFrs.get(), frObj) < 0)
                {
                    throwPythonError();
                }
                if (hasClp)
                {
                    Ref prevClps = getAttr(prevRes, sn.cumLogProbs);
                    Ref clpVal(newFloat(d.cumLogprob[i]));
                    if (PyList_Append(prevClps.get(), clpVal.get()) < 0)
                    {
                        throwPythonError();
                    }
                }
                if (hasLp)
                {
                    Ref prevLps = getAttr(prevRes, sn.logProbs);
                    if (PyList_Append(prevLps.get(), rowLp.get()) < 0)
                    {
                        throwPythonError();
                    }
                }
                if (reqDone)
                {
                    setAttr(prevRes, sn.isRequestDone, Py_True);
                    setAttr(prevRes, sn.isFinal, Py_True);
                }
                if (d.cachedTokens[i] > anchor.cachedTokens)
                {
                    anchor.cachedTokens = d.cachedTokens[i];
                    Ref cachedObj(newULong(anchor.cachedTokens));
                    setAttr(prevRes, sn.cachedTokens, cachedObj.get());
                }
                if (d.decodingIter[i] > anchor.decodingIter)
                {
                    anchor.decodingIter = d.decodingIter[i];
                    Ref decIterObj(newULong(anchor.decodingIter));
                    setAttr(prevRes, sn.decodingIter, decIterObj.get());
                }
                uint16_t const mergedFlags = static_cast<uint16_t>(anchor.rowFlags | d.rowFlags[i]);
                if (mergedFlags != anchor.rowFlags)
                {
                    anchor.rowFlags = mergedFlags;
                    Ref rFlagsObj(newLong(anchor.rowFlags));
                    setAttr(prevRes, sn.rowFlags, rFlagsObj.get());
                }
                if (anchor.stopIndex == kNoStopIndex && d.stopIndex[i] != kNoStopIndex)
                {
                    anchor.stopIndex = d.stopIndex[i];
                    Ref stopIdxObj(newLong(anchor.stopIndex));
                    setAttr(prevRes, sn.stopIndex, stopIdxObj.get());
                }
                if (anchor.replaceFrom == kNoReplaceFrom && d.replaceFrom[i] != kNoReplaceFrom)
                {
                    anchor.replaceFrom = d.replaceFrom[i];
                    Ref replFromObj(newULong(anchor.replaceFrom));
                    setAttr(prevRes, sn.replaceFrom, replFromObj.get());
                }
                if (!anchor.hasAvgDecoded && hasAvgDecoded)
                {
                    anchor.hasAvgDecoded = true;
                    Ref avgDecObj(newFloat(static_cast<double>(d.avgDecodedTokensPerIter[i])));
                    setAttr(prevRes, sn.avgDecodedTokensPerIter, avgDecObj.get());
                }
                anchor.addSeq(d.seq[i]);
                anchor.lastSeq = d.seq[i];
                anchor.isBeam = true;
                continue;
            }
        }

        // Allocate lightweight ZmqStepResult + ZmqStepResponse directly via tp_new.
        Ref resObj(resT->tp_new(resT, emptyArgs.get(), nullptr));
        resObj.checked();
        PyObject* const resPtr = resObj.get();
        PyObject* const doneBool = reqDone ? Py_True : Py_False;
        setAttr(resPtr, sn.isFinal, doneBool);
        setAttr(resPtr, sn.isRequestDone, doneBool);
        Ref seqObj(newLong(d.seq[i]));
        setAttr(resPtr, sn.sequenceIndex, seqObj.get());

        Ref tokOuter(PyList_New(1));
        tokOuter.checked();
        PyList_SET_ITEM(tokOuter.get(), 0, rowToks.release());
        setAttr(resPtr, sn.outputTokenIds, tokOuter.get());

        if (hasClp)
        {
            Ref clpOuter(PyList_New(1));
            clpOuter.checked();
            PyList_SET_ITEM(clpOuter.get(), 0, newFloat(d.cumLogprob[i]));
            setAttr(resPtr, sn.cumLogProbs, clpOuter.get());
        }
        else
        {
            setAttr(resPtr, sn.cumLogProbs, Py_None);
        }

        if (rowLp.get() != nullptr)
        {
            Ref lpOuter(PyList_New(1));
            lpOuter.checked();
            PyList_SET_ITEM(lpOuter.get(), 0, rowLp.release());
            setAttr(resPtr, sn.logProbs, lpOuter.get());
        }
        else
        {
            setAttr(resPtr, sn.logProbs, Py_None);
        }

        Ref frOuter(PyList_New(1));
        frOuter.checked();
        PyList_SET_ITEM(frOuter.get(), 0, Py_NewRef(frObj));
        setAttr(resPtr, sn.finishReasons, frOuter.get());

        Ref stopIdxObj(newLong(d.stopIndex[i]));
        setAttr(resPtr, sn.stopIndex, stopIdxObj.get());
        Ref replFromObj(newULong(d.replaceFrom[i]));
        setAttr(resPtr, sn.replaceFrom, replFromObj.get());
        Ref rFlagsObj(newLong(d.rowFlags[i]));
        setAttr(resPtr, sn.rowFlags, rFlagsObj.get());
        Ref cachedObj(newULong(d.cachedTokens[i]));
        setAttr(resPtr, sn.cachedTokens, cachedObj.get());
        Ref decIterObj(newULong(d.decodingIter[i]));
        setAttr(resPtr, sn.decodingIter, decIterObj.get());
        if (hasAvgDecoded)
        {
            Ref avgDecObj(newFloat(static_cast<double>(d.avgDecodedTokensPerIter[i])));
            setAttr(resPtr, sn.avgDecodedTokensPerIter, avgDecObj.get());
        }
        else
        {
            setAttr(resPtr, sn.avgDecodedTokensPerIter, Py_None);
        }

        Ref rspObj(rspT->tp_new(rspT, emptyArgs.get(), nullptr));
        rspObj.checked();
        PyObject* const rspPtr = rspObj.get();
        setAttr(rspPtr, sn.clientId, cidObj.get());
        setAttr(rspPtr, sn.requestId, cidObj.get());
        setAttr(rspPtr, sn.result, resPtr);
        setAttr(rspPtr, sn.errorMsg, Py_None);
        setAttr(rspPtr, sn.errorInfo, Py_None);
        setAttr(rspPtr, sn.frameSeq, frameSeqObj.get());

        if (beam)
        {
            HandleAnchor newAnchor;
            newAnchor.resPtr = resPtr;
            newAnchor.addSeq(d.seq[i]);
            newAnchor.lastSeq = d.seq[i];
            newAnchor.cachedTokens = d.cachedTokens[i];
            newAnchor.decodingIter = d.decodingIter[i];
            newAnchor.rowFlags = d.rowFlags[i];
            newAnchor.stopIndex = d.stopIndex[i];
            newAnchor.replaceFrom = d.replaceFrom[i];
            newAnchor.isBeam = true;
            newAnchor.hasClp = hasClp;
            newAnchor.hasLp = hasLp;
            newAnchor.hasAvgDecoded = hasAvgDecoded;
            handleAnchors.insert_or_assign(handle, std::move(newAnchor));
        }
        else if (anchorIt != handleAnchors.end())
        {
            handleAnchors.erase(anchorIt);
        }
        if (PyList_Append(outList.get(), rspPtr) < 0)
        {
            throwPythonError();
        }
    }

    PyObject* ret = PyTuple_Pack(2, frameSeqObj.get(), outList.get());
    if (ret == nullptr)
    {
        throwPythonError();
    }
    return nb::steal(ret);
}

} // namespace

void initBindings(nb::module_& m)
{
    m.attr("PROTOBUF_VERSION") = PROTOBUF_VERSION;
    m.attr("SUPPORTS_SUPPRESS_CTX_CHUNKS") = true;

    m.def("encode_frame", &encodeFrame, nb::arg("rows"), nb::kw_only(), nb::arg("frame_seq"), nb::arg("iter_first") = 0,
        nb::arg("iter_last") = 0, nb::arg("emit_time_ns") = 0, nb::arg("acks") = nb::none(),
        nb::arg("iteration_stats") = nb::none(), nb::arg("lora_set_changed") = nb::none(),
        nb::arg("server_message") = false,
        "Encode FrameRow-like objects into serialized Frame bytes, or ServerMessage{frame} bytes "
        "when server_message is true. Byte-identical to wire_codec.encode_frame(...).SerializeToString(). "
        "RowExtra, SubmitAck, IterationStats and LoraSetChanged may be given as messages or serialized bytes.");
    m.def("decode_frame", &decodeFrame, nb::arg("data"), nb::arg("row_type") = nb::none(),
        "Decode serialized Frame bytes into (header, rows) with the validation of wire_codec.decode_frame. "
        "Raises ValueError on malformed bytes or inconsistent columns.");
    m.def("parse_server_message", &parseServerMessage, nb::arg("data"), nb::arg("row_type") = nb::none(),
        "Parse ServerMessage bytes into (kind, payload); a frame payload is decoded as by decode_frame.");
    m.def("parse_client_message", &parseClientMessage, nb::arg("data"),
        "Parse and validate ClientMessage bytes; see the module documentation for the returned tuples.");
    m.def("encode_submit_batch", &encodeSubmitBatch, nb::arg("requests"), nb::kw_only(),
        nb::arg("consumed_frame_seq") = 0, "Serialize ClientMessage{submit_batch} from Request messages or bytes.");
    m.def("encode_cancel_batch", &encodeCancelBatch, nb::arg("cancels"), nb::kw_only(), nb::arg("all") = false,
        nb::arg("all_reason") = 0, nb::arg("consumed_frame_seq") = 0,
        "Serialize ClientMessage{cancel_batch} from (handle, reason) pairs.");
    m.def("encode_step_fast", &encodeStepFast, nb::arg("responses"), nb::kw_only(), nb::arg("frame_seq"),
        nb::arg("iter_first") = 0, nb::arg("iter_last") = 0, nb::arg("emit_time_ns") = 0,
        nb::arg("server_message") = true, nb::arg("suppress_ctx_chunks_cids") = nb::none(),
        "Fast-path native encoder for plain step responses into ServerMessage{frame} bytes; returns None when "
        "any response requires RowExtra or full Python encoding. When suppress_ctx_chunks_cids is given, "
        "non-final responses whose client_id is in it skip the ctx chunk stats bail check.");
    m.def("decode_step_server_message_fast", &decodeStepServerMessageFast, nb::arg("data"),
        nb::arg("results_map") = nb::none(), nb::kw_only(), nb::arg("response_type"), nb::arg("result_type"),
        nb::arg("finish_reasons"), nb::arg("logprob_type"),
        "Fast-path native decoder for ServerMessage{frame} bytes without RowExtra; returns (frame_seq, responses) "
        "or None when full Python decoding is required.");
}

} // namespace tensorrt_llm::nanobind::engine_wire

#if defined(TRTLLM_ENGINE_WIRE_STANDALONE_MODULE)
// A module of its own, for building and testing the codec without the bindings
// module: import engine_wire_standalone.
NB_MODULE(engine_wire_standalone, m)
{
    tensorrt_llm::nanobind::engine_wire::initBindings(m);
}
#endif
