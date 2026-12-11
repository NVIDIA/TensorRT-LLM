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

// KV round trip return path: native engines that move a parked request's prompt KV from the generation (GEN) side
// straight into the context (CTX) destination pages without the Python interpreter lock. The GEN copy engine
// stores through the CTX pools' fabric imports; nothing runs on the CTX GPU.
//
// One engine thread per role owns its ZeroMQ sockets and every per-flow state machine (the GEN one also its copy
// stream). Python
// only enqueues work (submit / plan / answer / abort) and drains completion queues; every exported call returns
// after a bounded amount of work under one mutex and never waits on the GPU or the network.
//
// A flow is (request, GEN rank, CTX rank). Wire messages between the two engines (frames: type, payload; the
// CTX ROUTER adds the GEN identity in front):
//   KV_ROUND_TRIP_RETURN_PATH_READY       GEN -> CTX  opaque payload built by Python (core READY format + flow id tail)
//   KV_ROUND_TRIP_RETURN_PATH_GRANT       CTX -> GEN  the copy plan (source runs, sizes, destinations) or an answer
//   only KV_ROUND_TRIP_RETURN_PATH_CREDIT      CTX -> GEN  copy runs [r0, r1) to their destinations (one credit per
//   flow, every run) KV_ROUND_TRIP_RETURN_PATH_CHUNK_DONE  GEN -> CTX  every copy of one credit completed (or failed)
//   KV_ROUND_TRIP_RETURN_PATH_ACK         CTX -> GEN  final answer of the flow: the GEN pages are no longer needed
//   KV_ROUND_TRIP_RETURN_PATH_CANCEL      CTX -> GEN  the CTX gives the flow up; the GEN copies nothing more and fences
//   KV_ROUND_TRIP_RETURN_PATH_ABORT       GEN -> CTX  fence: nothing the GEN issued for the flow can still be in flight
//   KV_ROUND_TRIP_RETURN_PATH_PING        GEN -> CTX  heartbeat: GEN instance, rank and epoch, session of the pair,
//   flows in flight KV_ROUND_TRIP_RETURN_PATH_PONG        CTX -> GEN  heartbeat answer: CTX epoch, the session, whether
//   the CTX ended the session KV_ROUND_TRIP_RETURN_PATH_GEN_GONE    GEN -> CTX  graceful exit of the GEN rank: the CTX
//   drops its session at once KV_ROUND_TRIP_RETURN_PATH_CTX_GONE    CTX -> GEN  graceful exit of the CTX process: the
//   GEN drops the peer (un-copied returns)
//
// Exit: the GEN engine gives its pending copies, then its copy stream, at most stopWaitS (queried, never a
// blocking driver wait), fences what is not in doubt, says GEN_GONE and closes its sockets with a linger; it
// reports whether it drained, and only then may Python unmap the imported pools (an engine that did not drain
// keeps its watchdog armed and is never freed). The CTX engine says CTX_GONE, cancels every live flow and waits
// at most drainS for the flows with a credit out, then closes its socket with a linger.
//
// Every message after READY carries the CTX epoch the GEN imported (the GEN side) or the CTX's own epoch (the
// CTX side); a message whose epoch is not the one the receiver expects is ignored, and a plan from a CTX whose
// epoch is not the imported one is refused, so no copy is ever translated through the imports of another CTX
// process.
//
// Liveness: each GEN peer pings its CTX every heartbeat period. A side that hears nothing from the other for
// the dead period, or hears a new epoch, declares the peer dead (an event for Python). A pair's session is never
// resumed: a CTX that declared a GEN session dead answers its later pings with the session ended, and a GEN
// that reconnects starts a new session, which makes the CTX drop everything of the old one. A dead peer only
// stops returns: a CTX destination it may still write is reused under the transport's reuse bound, never at the
// verdict.
//
// Completion is truthful: a CHUNK_DONE with status 0 or 1 is sent only once nothing the credit issued can still
// land (an event after every driver call, or a wait for the whole stream). When neither can be had, status 2 (in
// doubt) leaves the credit unlanded on the CTX, so its destination waits for the orphan timer, and the GEN
// engine stops (fail-stop): it issues no further copy and answers every later credit failed.
//
// Lifetime (no synchronized clocks, only durations): a GEN flow issues no copy later than the write window W
// after its READY left, and a copy outstanding longer than the copy bound C after its issue (or one whose
// end cannot be proven) makes a watchdog thread kill the process. Every store of a flow therefore ends
// before t_s + W + C. The CTX retires a credit that no writer reported (or reported in doubt) only after its
// orphan timer, which Python sets to at least W + C plus a margin: since the CTX planned the credit after it
// received the READY, nothing of the credit can land after that, and the destination is reused at once then.
//
// Every C ABI function catches what its body throws and reports it through return_path_last_error; an engine thread
// that throws stops the same way.
//
// Build: plain C++17 against the CUDA driver API, no device code. The CMake target tensorrt_llm_kv_round_trip_return
// builds it with -DRETURN_PATH_WITH_CUDA (libcuda for the copy engine) and the wheel installs it as
// tensorrt_llm/libs/libtensorrt_llm_kv_round_trip_return.so, the only file the Python loader
// (kv_round_trip/return_path_native.py) opens. Without RETURN_PATH_WITH_CUDA the copies are memcpy: the host build of
// the CPU tests of the protocol, which those tests compile themselves; -DRETURN_PATH_TESTING adds their fault hooks.
// libzmq is opened with dlopen at engine creation.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <dlfcn.h>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#ifdef RETURN_PATH_WITH_CUDA
#include <cuda.h>
#endif

namespace
{

using Clock = std::chrono::steady_clock;

double nowS()
{
    return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

//! A non-zero random 64-bit id (epochs, sessions): unique across processes and calls in practice.
uint64_t randomId()
{
    static std::atomic<uint64_t> counter{0};
    std::random_device rd;
    uint64_t x = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd())
        ^ static_cast<uint64_t>(Clock::now().time_since_epoch().count())
        ^ (counter.fetch_add(1) * 0x9E3779B97F4A7C15ULL);
    // splitmix64 finalizer
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return x != 0 ? x : 1;
}

// ------------------------------------------------------------------------------------------------------------
// libzmq, resolved at run time so the engine links against the library the process already loaded.
// ------------------------------------------------------------------------------------------------------------

struct ZmqPollItem
{
    void* socket;
    int fd;
    short events;
    short revents;
};

struct alignas(8) ZmqMsg
{
    unsigned char d[64];
};

constexpr int kZmqDealer = 5;
constexpr int kZmqRouter = 6;
constexpr int kZmqSndMore = 2;
constexpr int kZmqDontWait = 1;
constexpr int kZmqPollIn = 1;
constexpr int kZmqRoutingId = 5;
constexpr int kZmqLinger = 17;
constexpr int kZmqLastEndpoint = 32;
constexpr int kZmqSndHwm = 23;
constexpr int kZmqRcvHwm = 24;
constexpr int kZmqRouterMandatory = 33;

struct Zmq
{
    void* lib = nullptr;
    void* (*ctxNew)() = nullptr;
    int (*ctxTerm)(void*) = nullptr;
    void* (*socket)(void*, int) = nullptr;
    int (*close)(void*) = nullptr;
    int (*setsockopt)(void*, int, void const*, size_t) = nullptr;
    int (*getsockopt)(void*, int, void*, size_t*) = nullptr;
    int (*bind)(void*, char const*) = nullptr;
    int (*connect)(void*, char const*) = nullptr;
    int (*send)(void*, void const*, size_t, int) = nullptr;
    int (*msgInit)(void*) = nullptr;
    int (*msgRecv)(void*, void*, int) = nullptr;
    void* (*msgData)(void*) = nullptr;
    size_t (*msgSize)(void*) = nullptr;
    int (*msgClose)(void*) = nullptr;
    int (*msgMore)(void*) = nullptr;
    int (*poll)(ZmqPollItem*, int, long) = nullptr;

    bool load(char const* path, std::string& err)
    {
        lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (lib == nullptr)
        {
            char const* e = dlerror();
            err = e ? e : "dlopen failed";
            return false;
        }
        bool ok = true;
        auto get = [&](auto& fn, char const* name)
        {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(lib, name));
            if (fn == nullptr)
            {
                ok = false;
                err = std::string("missing ") + name;
            }
        };
        get(ctxNew, "zmq_ctx_new");
        get(ctxTerm, "zmq_ctx_term");
        get(socket, "zmq_socket");
        get(close, "zmq_close");
        get(setsockopt, "zmq_setsockopt");
        get(getsockopt, "zmq_getsockopt");
        get(bind, "zmq_bind");
        get(connect, "zmq_connect");
        get(send, "zmq_send");
        get(msgInit, "zmq_msg_init");
        get(msgRecv, "zmq_msg_recv");
        get(msgData, "zmq_msg_data");
        get(msgSize, "zmq_msg_size");
        get(msgClose, "zmq_msg_close");
        get(msgMore, "zmq_msg_more");
        get(poll, "zmq_poll");
        return ok;
    }

    // Receives one multipart message without blocking; false when nothing is queued.
    bool recvAll(void* sock, std::vector<std::string>& frames) const
    {
        frames.clear();
        while (true)
        {
            ZmqMsg m;
            msgInit(&m);
            int rc = msgRecv(&m, sock, frames.empty() ? kZmqDontWait : 0);
            if (rc < 0)
            {
                msgClose(&m);
                return !frames.empty();
            }
            frames.emplace_back(static_cast<char const*>(msgData(&m)), msgSize(&m));
            int more = msgMore(&m);
            msgClose(&m);
            if (!more)
            {
                return true;
            }
        }
    }

    bool sendFrames(void* sock, std::initializer_list<std::string const*> frames) const
    {
        size_t i = 0;
        size_t n = frames.size();
        for (auto const* f : frames)
        {
            int flags = (++i < n) ? kZmqSndMore : 0;
            if (send(sock, f->data(), f->size(), flags) < 0)
            {
                return false;
            }
        }
        return true;
    }
};

// ------------------------------------------------------------------------------------------------------------
// Little-endian packing.
// ------------------------------------------------------------------------------------------------------------

struct Writer
{
    std::string s;

    template <typename T>
    Writer& put(T v)
    {
        s.append(reinterpret_cast<char const*>(&v), sizeof(T));
        return *this;
    }

    Writer& putArray(uint64_t const* p, size_t n)
    {
        s.append(reinterpret_cast<char const*>(p), n * sizeof(uint64_t));
        return *this;
    }

    //! A string of at most 65535 bytes, length first (uint16).
    Writer& putString(std::string const& v)
    {
        size_t n = std::min<size_t>(v.size(), 0xFFFF);
        put<uint16_t>(static_cast<uint16_t>(n));
        s.append(v.data(), n);
        return *this;
    }
};

struct Reader
{
    std::string const& s;
    size_t pos = 0;
    bool ok = true;

    explicit Reader(std::string const& str)
        : s(str)
    {
    }

    template <typename T>
    T get()
    {
        T v{};
        if (pos + sizeof(T) > s.size())
        {
            ok = false;
            return v;
        }
        std::memcpy(&v, s.data() + pos, sizeof(T));
        pos += sizeof(T);
        return v;
    }

    bool getArray(std::vector<uint64_t>& out, size_t n)
    {
        if (pos + n * sizeof(uint64_t) > s.size())
        {
            ok = false;
            return false;
        }
        out.resize(n);
        std::memcpy(out.data(), s.data() + pos, n * sizeof(uint64_t));
        pos += n * sizeof(uint64_t);
        return true;
    }

    std::string getString()
    {
        size_t n = get<uint16_t>();
        if (!ok || pos + n > s.size())
        {
            ok = false;
            return {};
        }
        std::string v = s.substr(pos, n);
        pos += n;
        return v;
    }
};

constexpr uint8_t kWireVersion = 2;
std::string const kMsgReady = "KV_ROUND_TRIP_RETURN_PATH_READY";
std::string const kMsgGrant = "KV_ROUND_TRIP_RETURN_PATH_GRANT";
std::string const kMsgCredit = "KV_ROUND_TRIP_RETURN_PATH_CREDIT";
std::string const kMsgChunkDone = "KV_ROUND_TRIP_RETURN_PATH_CHUNK_DONE";
std::string const kMsgAck = "KV_ROUND_TRIP_RETURN_PATH_ACK";
std::string const kMsgCancel = "KV_ROUND_TRIP_RETURN_PATH_CANCEL";
std::string const kMsgAbort = "KV_ROUND_TRIP_RETURN_PATH_ABORT";
std::string const kMsgPing = "KV_ROUND_TRIP_RETURN_PATH_PING";
std::string const kMsgPong = "KV_ROUND_TRIP_RETURN_PATH_PONG";
// Graceful exit: the GEN rank (GEN epoch, session, rank, instance) or the CTX process (CTX epoch) is leaving.
std::string const kMsgGenGone = "KV_ROUND_TRIP_RETURN_PATH_GEN_GONE";
std::string const kMsgCtxGone = "KV_ROUND_TRIP_RETURN_PATH_CTX_GONE";

// A socket closed at a graceful exit keeps its queued messages (the fences, the GONE) this long.
constexpr int kExitLingerMs = 1000;

// PONG flags.
constexpr uint8_t kPongSessionEnded = 1; // the CTX declared this session dead earlier: it is never resumed

// Why a GEN engine declared its CTX peer dead (peer events), and why a CTX engine dropped a GEN session.
constexpr int kPeerSilent = 1;   // nothing heard for the dead period
constexpr int kPeerRestart = 2;  // the other side answers with a new epoch (a new process)
constexpr int kPeerSession = 3;  // GEN: the CTX ended the session; CTX: the GEN started a new session
constexpr int kPeerReplaced = 5; // GEN: Python connected the CTX rank again (new info), retiring this peer
constexpr int kPeerGone
    = 6; // the other side said it is leaving (KV_ROUND_TRIP_RETURN_PATH_GEN_GONE / KV_ROUND_TRIP_RETURN_PATH_CTX_GONE)

// GEN peer event kinds.
constexpr int kPeerEventDead = 1;     // the peer is dead: no new return reaches it
constexpr int kPeerEventReleased = 2; // ... and nothing of it is in flight: its imports may be unmapped

// Answers (records.Answer values).
[[maybe_unused]] constexpr int kAnswerNone = 0;
constexpr int kAnswerDone = 1;
constexpr int kAnswerDropped = 2;

// GRANT mode byte: every plan is direct (each run carries its CTX destination).
constexpr uint8_t kModeDirect = 1;

// CTX group detail codes reported with a status.
constexpr int kDetailOk = 0;
constexpr int kDetailCopyFailed = 1;
constexpr int kDetailAborted = 2;
// A credit retired by the orphan timer (no writer report, or one in doubt): past the lifetime bound, so nothing of
// it can still land. A group with any unfenced flow reports this detail, whatever its other flows report.
constexpr int kDetailUnfenced = 3;
// 4 is unused.
constexpr int kDetailPlan = 5; // no plan could be built for a flow (meta or plan failure)
// The CTX engine thread failed, and no credit of the request can still land (none was sent, or every one was
// retired by CHUNK_DONE or a fence).
constexpr int kDetailEngine = 6;

// CHUNK_DONE status.
constexpr uint8_t kChunkOk = 0;      // every copy of the credit completed
constexpr uint8_t kChunkFailed = 1;  // the credit failed, and nothing of it can still land
constexpr uint8_t kChunkInDoubt = 2; // the credit failed, and some of its copies may still land

// ------------------------------------------------------------------------------------------------------------
// Errors and test-only fault hooks.
// ------------------------------------------------------------------------------------------------------------

std::mutex gErrMu;
std::string gLastError;

void setLastError(std::string const& msg) noexcept
{
    try
    {
        std::lock_guard<std::mutex> g(gErrMu);
        gLastError = msg;
    }
    catch (...)
    {
        // Nothing more can be reported.
    }
}

// Places where the host test build can throw on request (return_path_test_set_fault kThrowAt).
constexpr int kFaultAbi = 1;    // the next guarded C ABI call
constexpr int kFaultGenRun = 2; // the GEN engine thread's loop
constexpr int kFaultCtxRun = 3; // the CTX engine thread's loop

// Control messages the host test build can drop on send (return_path_test_set_fault kind 8, a mask of these).
constexpr int kDropPing = 1;
constexpr int kDropPong = 2;
constexpr int kDropGenGone = 4;
constexpr int kDropCtxGone = 8;

#ifdef RETURN_PATH_TESTING

// Copier faults of the host build. Counters count calls made since the last reset.
struct FaultHooks
{
    std::atomic<int> dropMessages{0}; // kDrop* mask of control messages not sent (a partition of the pair)
    std::atomic<int> failBatchAt{-1}; // the n-th batch call from now fails (0: the next one), -1: none
    std::atomic<int> failRecord{0};   // every event record fails
    std::atomic<int> failSync{0};     // every stream wait fails
    std::atomic<int> queryError{0};   // every event query fails
    std::atomic<int> holdEvents{0};   // events recorded while set stay pending until it is cleared
    std::atomic<int> throwAt{0};      // a kFault* place that throws once
    std::atomic<int> fenceInDoubt{0}; // the GEN fences flows with a credit in doubt too (tests the CTX guard)
    std::atomic<int> holdPlans{0};    // the CTX planner keeps each plan it took (still pending) until cleared
    std::atomic<uint64_t> batchCalls{0};
    std::atomic<uint64_t> recordCalls{0};
    std::atomic<uint64_t> syncCalls{0};
    std::atomic<uint64_t> fencesSent{0};

    void reset()
    {
        dropMessages = 0;
        failBatchAt = -1;
        failRecord = 0;
        failSync = 0;
        queryError = 0;
        holdEvents = 0;
        throwAt = 0;
        fenceInDoubt = 0;
        holdPlans = 0;
        batchCalls = 0;
        recordCalls = 0;
        syncCalls = 0;
        fencesSent = 0;
    }
};

FaultHooks gFault;

void faultPoint(int where)
{
    int expected = where;
    if (gFault.throwAt.compare_exchange_strong(expected, 0))
    {
        throw std::runtime_error("injected fault");
    }
}

bool messageDropped(int kind)
{
    return (gFault.dropMessages.load() & kind) != 0;
}

bool plansHeld()
{
    return gFault.holdPlans.load() != 0;
}

#else

inline bool plansHeld()
{
    return false;
}

inline void faultPoint(int) {}

inline bool messageDropped(int)
{
    return false;
}

#endif // RETURN_PATH_TESTING

//! A flow with a credit in doubt is never fenced (a store of the credit may still land). The host test build
//! can lift this on the GEN side to check that the CTX ignores such a fence.
inline bool fenceAllowed(bool inDoubt)
{
#ifdef RETURN_PATH_TESTING
    if (gFault.fenceInDoubt.load() != 0)
    {
        return true;
    }
#endif
    return !inDoubt;
}

// ------------------------------------------------------------------------------------------------------------
// Copy back-ends. A copy returns a token whose event is recorded on the copy stream after every driver call the
// copy made, so the token completes only once nothing of the copy can still run, whether the calls succeeded or
// not. Without an event the copy waits for the whole stream before it reports.
// ------------------------------------------------------------------------------------------------------------

// copy() results other than a token.
constexpr int64_t kCopyFailed = -1;  // failed, and nothing of it can still run
constexpr int64_t kCopyInDoubt = -2; // failed, and some of it may still run (no event and no stream wait)

// query() results.
constexpr int kQueryDone = 1;
constexpr int kQueryPending = 0;
constexpr int kQueryFailed = -1;  // complete, and at least one call failed
constexpr int kQueryInDoubt = -2; // the event cannot be queried: nothing proves the copy stopped

struct CopyStats
{
    uint64_t calls = 0;
    uint64_t descriptors = 0;
    uint64_t bytes = 0;
    uint64_t syncs = 0;
    double submitS = 0.0;
};

class Copier
{
public:
    virtual ~Copier() = default;

    virtual bool init(std::string& err) = 0;

    virtual uintptr_t streamHandle() const
    {
        return 0;
    }

    //! Engine thread only. Copies dst[i] <- src[i] of sizes[i] for i in [begin, end), at most ceBatch descriptors
    //! per driver call, and stops at the first failed call. No driver call starts after ``deadline`` (the flow's
    //! write window): the copy then stops there and fails (``windowStopped``). Returns a token, kCopyFailed or
    //! kCopyInDoubt.
    int64_t copy(std::vector<uint64_t> const& dst, std::vector<uint64_t> const& src, std::vector<uint64_t> const& sizes,
        size_t begin, size_t end, double deadline, bool& windowStopped)
    {
        double t0 = nowS();
        bool ok = true;
        windowStopped = false;
        for (size_t i = begin; i < end && ok; i += static_cast<size_t>(mCeBatch))
        {
            if (nowS() > deadline)
            {
                windowStopped = true;
                ok = false;
                break;
            }
            size_t n = std::min(static_cast<size_t>(mCeBatch), end - i);
            ok = issue(dst.data() + i, src.data() + i, sizes.data() + i, n);
            stats.calls += 1;
        }
        for (size_t i = begin; i < end; ++i)
        {
            stats.bytes += sizes[i];
        }
        stats.descriptors += end - begin;
        // A failed call may have enqueued part of its descriptors (the batch API reports no index), so the
        // event follows a failed copy too.
        int64_t tok = finish(!ok);
        stats.submitS += nowS() - t0;
        return tok;
    }

    //! kQueryDone, kQueryPending, kQueryFailed or kQueryInDoubt.
    int query(int64_t token)
    {
        auto it = mTokens.find(token);
        if (it == mTokens.end())
        {
            return kQueryInDoubt;
        }
        int q = queryEvent(it->second.ev);
        if (q == 0)
        {
            return kQueryPending;
        }
        if (q < 0)
        {
            return kQueryInDoubt;
        }
        return it->second.failed ? kQueryFailed : kQueryDone;
    }

    void release(int64_t token)
    {
        auto it = mTokens.find(token);
        if (it == mTokens.end())
        {
            return;
        }
        destroyEvent(it->second.ev);
        mTokens.erase(it);
    }

    //! Waits until everything enqueued on the copy stream completed; false when the wait itself failed.
    bool drain()
    {
        stats.syncs += 1;
        return syncStream();
    }

    //! Waits at most waitS for everything enqueued on the copy stream to complete, without blocking in the
    //! driver (the stream is queried); false when it did not complete in time or the query failed.
    bool waitIdle(double waitS)
    {
        stats.syncs += 1;
        auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(std::max(0.0, waitS));
        while (true)
        {
            int q = queryStream();
            if (q != 0)
            {
                return q == 1;
            }
            if (std::chrono::steady_clock::now() >= end)
            {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    //! Any one thread once the engine thread no longer uses the copier (the watchdog after an exit that did not
    //! drain): 1 the copy stream is idle, 0 work is still pending, -1 the query failed. Never blocks.
    int probeIdle()
    {
        return queryStream();
    }

    CopyStats stats;

protected:
    explicit Copier(int ceBatch)
        : mCeBatch(std::max(1, ceBatch))
    {
    }

    //! One driver call of n descriptors; false when it failed.
    virtual bool issue(uint64_t const* dst, uint64_t const* src, uint64_t const* sizes, size_t n) = 0;
    //! Records an event after everything enqueued so far; false when no event could be recorded.
    virtual bool recordEvent(uintptr_t& ev) = 0;
    //! 1 complete, 0 pending, -1 the query failed.
    virtual int queryEvent(uintptr_t ev) = 0;
    virtual void destroyEvent(uintptr_t ev) = 0;
    virtual bool syncStream() = 0;
    //! 1 the stream is idle, 0 work is still pending, -1 the query failed.
    virtual int queryStream() = 0;

    //! The token of work just enqueued (failed or not), or a result without a token.
    int64_t finish(bool failed)
    {
        uintptr_t ev = 0;
        if (recordEvent(ev))
        {
            int64_t id = mNext++;
            mTokens.emplace(id, Token{ev, failed});
            return id;
        }
        // No event: only a wait for the whole stream tells when the calls made so far stopped. The copy is
        // reported failed even when every call succeeded.
        return drain() ? kCopyFailed : kCopyInDoubt;
    }

    void destroyTokens()
    {
        for (auto& kv : mTokens)
        {
            destroyEvent(kv.second.ev);
        }
        mTokens.clear();
    }

    int mCeBatch;

private:
    struct Token
    {
        uintptr_t ev;
        bool failed;
    };

    int64_t mNext = 0;
    std::unordered_map<int64_t, Token> mTokens;
};

class HostCopier : public Copier
{
public:
    explicit HostCopier(int ceBatch)
        : Copier(ceBatch)
    {
    }

    bool init(std::string&) override
    {
        return true;
    }

protected:
    bool issue(uint64_t const* dst, uint64_t const* src, uint64_t const* sizes, size_t n) override
    {
#ifdef RETURN_PATH_TESTING
        gFault.batchCalls++;
        int at = gFault.failBatchAt.load();
        if (at >= 0)
        {
            gFault.failBatchAt.store(at - 1);
            if (at == 0)
            {
                return false;
            }
        }
#endif
        for (size_t i = 0; i < n; ++i)
        {
            std::memcpy(reinterpret_cast<void*>(dst[i]), reinterpret_cast<void const*>(src[i]), sizes[i]);
        }
        return true;
    }

    bool recordEvent(uintptr_t& ev) override
    {
        ev = 0;
#ifdef RETURN_PATH_TESTING
        gFault.recordCalls++;
        if (gFault.failRecord.load() != 0)
        {
            return false;
        }
        ev = gFault.holdEvents.load() != 0 ? 1 : 0;
#endif
        return true;
    }

    int queryEvent([[maybe_unused]] uintptr_t ev) override
    {
#ifdef RETURN_PATH_TESTING
        if (gFault.queryError.load() != 0)
        {
            return -1;
        }
        if (ev == 1 && gFault.holdEvents.load() != 0)
        {
            return 0;
        }
#endif
        return 1;
    }

    void destroyEvent(uintptr_t) override {}

    bool syncStream() override
    {
#ifdef RETURN_PATH_TESTING
        gFault.syncCalls++;
        if (gFault.failSync.load() != 0)
        {
            return false;
        }
#endif
        return true;
    }

    int queryStream() override
    {
#ifdef RETURN_PATH_TESTING
        gFault.syncCalls++;
        if (gFault.failSync.load() != 0)
        {
            return -1;
        }
        if (gFault.holdEvents.load() != 0)
        {
            return 0; // a held event stands for a copy the stream has not finished
        }
#endif
        return 1;
    }
};

#ifdef RETURN_PATH_WITH_CUDA

// cuMemcpyBatchAsync without the failIdx argument (CUDA 13 driver API).
using MemcpyBatchFn
    = CUresult (*)(CUdeviceptr*, CUdeviceptr*, size_t*, size_t, CUmemcpyAttributes*, size_t*, size_t, CUstream);

class CudaCopier : public Copier
{
public:
    CudaCopier(int device, int ceBatch, int streamPriority)
        : Copier(ceBatch)
        , mDevice(device)
        , mPriority(streamPriority)
    {
    }

    ~CudaCopier() override
    {
        if (mCtx != nullptr)
        {
            cuCtxSetCurrent(mCtx);
            if (mStream != nullptr)
            {
                // Nothing enqueued on the stream may still run once its events and the stream are destroyed. A
                // failed wait cannot be reported from here.
                cuStreamSynchronize(mStream);
            }
            destroyTokens();
            if (mStream != nullptr)
            {
                cuStreamDestroy(mStream);
            }
            cuDevicePrimaryCtxRelease(mDev);
        }
    }

    bool init(std::string& err) override
    {
        if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&mDev, mDevice) != CUDA_SUCCESS
            || cuDevicePrimaryCtxRetain(&mCtx, mDev) != CUDA_SUCCESS || cuCtxSetCurrent(mCtx) != CUDA_SUCCESS)
        {
            err = "cannot make the device's primary context current";
            mCtx = nullptr;
            return false;
        }
        int lo = 0;
        int hi = 0;
        cuCtxGetStreamPriorityRange(&lo, &hi);
        int prio = mPriority > 0 ? lo : (mPriority < 0 ? hi : lo);
        if (cuStreamCreateWithPriority(&mStream, CU_STREAM_NON_BLOCKING, prio) != CUDA_SUCCESS)
        {
            err = "cuStreamCreateWithPriority failed";
            return false;
        }
        void* fn = nullptr;
        CUdriverProcAddressQueryResult q;
        if (cuGetProcAddress("cuMemcpyBatchAsync", &fn, 13000, CU_GET_PROC_ADDRESS_DEFAULT, &q) == CUDA_SUCCESS
            && fn != nullptr && q == CU_GET_PROC_ADDRESS_SUCCESS)
        {
            mBatch = reinterpret_cast<MemcpyBatchFn>(fn);
        }
        return true;
    }

    uintptr_t streamHandle() const override
    {
        return reinterpret_cast<uintptr_t>(mStream);
    }

protected:
    bool issue(uint64_t const* dst, uint64_t const* src, uint64_t const* sizes, size_t n) override
    {
        if (mBatch != nullptr)
        {
            CUmemcpyAttributes attr;
            std::memset(&attr, 0, sizeof(attr));
            attr.srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
            size_t attrIdx = 0;
            // The driver takes non-const arrays; the inputs are not modified.
            return mBatch(reinterpret_cast<CUdeviceptr*>(const_cast<uint64_t*>(dst)),
                       reinterpret_cast<CUdeviceptr*>(const_cast<uint64_t*>(src)),
                       reinterpret_cast<size_t*>(const_cast<uint64_t*>(sizes)), n, &attr, &attrIdx, 1, mStream)
                == CUDA_SUCCESS;
        }
        for (size_t i = 0; i < n; ++i)
        {
            if (cuMemcpyAsync(dst[i], src[i], sizes[i], mStream) != CUDA_SUCCESS)
            {
                return false;
            }
        }
        return true;
    }

    bool recordEvent(uintptr_t& ev) override
    {
        CUevent e = nullptr;
        if (cuEventCreate(&e, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS)
        {
            return false;
        }
        if (cuEventRecord(e, mStream) != CUDA_SUCCESS)
        {
            cuEventDestroy(e);
            return false;
        }
        ev = reinterpret_cast<uintptr_t>(e);
        return true;
    }

    int queryEvent(uintptr_t ev) override
    {
        CUresult r = cuEventQuery(reinterpret_cast<CUevent>(ev));
        if (r == CUDA_SUCCESS)
        {
            return 1;
        }
        return r == CUDA_ERROR_NOT_READY ? 0 : -1;
    }

    void destroyEvent(uintptr_t ev) override
    {
        if (ev != 0)
        {
            cuEventDestroy(reinterpret_cast<CUevent>(ev));
        }
    }

    bool syncStream() override
    {
        return cuStreamSynchronize(mStream) == CUDA_SUCCESS;
    }

    int queryStream() override
    {
        // Also called from the watchdog thread (probeIdle), where the context is not current yet.
        if (cuCtxSetCurrent(mCtx) != CUDA_SUCCESS)
        {
            return -1;
        }
        CUresult r = cuStreamQuery(mStream);
        if (r == CUDA_SUCCESS)
        {
            return 1;
        }
        return r == CUDA_ERROR_NOT_READY ? 0 : -1;
    }

private:
    int mDevice;
    int mPriority;
    CUdevice mDev = 0;
    CUcontext mCtx = nullptr;
    CUstream mStream = nullptr;
    MemcpyBatchFn mBatch = nullptr;
};

#endif // RETURN_PATH_WITH_CUDA

std::unique_ptr<Copier> makeCopier([[maybe_unused]] int device, int ceBatch, [[maybe_unused]] int streamPriority)
{
#ifdef RETURN_PATH_WITH_CUDA
    if (device >= 0)
    {
        return std::make_unique<CudaCopier>(device, ceBatch, streamPriority);
    }
#endif
    return std::make_unique<HostCopier>(ceBatch);
}

// ------------------------------------------------------------------------------------------------------------
// Address translation: CTX virtual addresses -> addresses this process can store to (imported fabric maps).
// ------------------------------------------------------------------------------------------------------------

struct RangeMap
{
    std::vector<uint64_t> base;
    std::vector<uint64_t> end;
    std::vector<uint64_t> local;

    void set(size_t n, uint64_t const* b, uint64_t const* s, uint64_t const* l)
    {
        std::vector<size_t> order(n);
        for (size_t i = 0; i < n; ++i)
        {
            order[i] = i;
        }
        std::sort(order.begin(), order.end(), [&](size_t x, size_t y) { return b[x] < b[y]; });
        base.clear();
        end.clear();
        local.clear();
        for (size_t i : order)
        {
            base.push_back(b[i]);
            end.push_back(b[i] + s[i]);
            local.push_back(l[i]);
        }
    }

    // Returns false when [addr, addr + size) is not inside one mapped range.
    bool translate(uint64_t addr, uint64_t size, uint64_t& out) const
    {
        auto it = std::upper_bound(base.begin(), base.end(), addr);
        if (it == base.begin())
        {
            return false;
        }
        size_t i = static_cast<size_t>(it - base.begin()) - 1;
        if (addr + size > end[i])
        {
            return false;
        }
        out = local[i] + (addr - base[i]);
        return true;
    }

    bool contains(uint64_t addr, uint64_t size) const
    {
        uint64_t unused = 0;
        return translate(addr, size, unused);
    }
};

// ------------------------------------------------------------------------------------------------------------
// Latency samples (microseconds) for the summary readout.
// ------------------------------------------------------------------------------------------------------------

struct Samples
{
    std::deque<double> v;

    void add(double x)
    {
        v.push_back(x);
        if (v.size() > 8192)
        {
            v.pop_front();
        }
    }
};

// ============================================================================================================
// GEN engine
// ============================================================================================================

struct GenConfig
{
    int device = -1;
    int ceBatch = 256;
    int streamPriority = 1; // > 0: lowest priority
    int pollUs = 100;
    int idleMs = 1;
    // Liveness: the GEN instance and rank the pings name, the heartbeat period and the silence after which a
    // CTX peer is dead.
    std::string instance;
    int rank = 0;
    double heartbeatS = 1.0;
    double peerDeadS = 10.0;
    // Lifetime: no copy of a flow is issued later than windowS after its READY left (W), and a copy still
    // outstanding copyBoundS after its issue (C) kills the process.
    double windowS = 4.0;
    double copyBoundS = 30.0;
    // Exit: the copies still pending, and then the copy stream, are waited for this long before the engine
    // reports whether it drained (Python unmaps the imported pools only when it did).
    double stopWaitS = 10.0;
};

struct GenPeerState
{
    void* sock = nullptr;
    std::string endpoint;
    RangeMap remote;       // CTX VA -> local VA
    uint64_t ctxEpoch = 0; // the epoch of the CTX process whose pools were imported
    uint64_t session = 0;  // this pair's session (new for every connect)
    double lastPing = 0.0;
    double lastPong = 0.0; // the connect time until the first PONG
    bool dead = false;
    int deadReason = 0;
};

struct GenFlow
{
    uint64_t rid = 0;
    uint64_t flow = 0;
    int peer = -1;
    bool planned = false;
    bool aborted = false;   // the core's deadline passed: no answer to the core from this flow
    bool cancelled = false; // the CTX gave the flow up
    bool fenced = false;    // ABORT (fence) sent
    bool finished = false;
    bool failed = false;
    bool inDoubt = false;  // a credit was reported in doubt: no fence is ever sent for the flow
    bool peerDead = false; // its CTX peer is dead: answered DROPPED once nothing of it is pending, no fence
    int pending = 0;
    std::vector<uint64_t> src;
    std::vector<uint64_t> size;
    std::vector<uint64_t> dst; // CTX virtual addresses
    double tSubmit = 0.0;
    double tGrant = 0.0;
    double tFirstCopy = 0.0;
    double copyBusyS = 0.0;
    uint64_t bytes = 0;
};

struct GenPending
{
    uint64_t flowKey;
    uint32_t seq;
    int64_t token;
    double t0;
};

struct GenCompletion
{
    uint64_t rid;
    int peer;
    int answer;
};

struct GenPeerEvent
{
    int peer;
    int kind;   // kPeerEvent*
    int reason; // kPeer*
};

class GenEngine
{
public:
    GenEngine(GenConfig cfg, Zmq const& zmq)
        : mCfg(cfg)
        , mZmq(zmq)
    {
    }

    ~GenEngine()
    {
        // Only a drained engine, or one whose start failed, is destroyed: its threads are joined here.
        stop();
        if (mWatch.joinable())
        {
            mWatchStop.store(true);
            mWatch.join();
        }
        if (mZctx != nullptr)
        {
            mZmq.ctxTerm(mZctx);
            mZctx = nullptr;
        }
    }

    bool start(std::string& err)
    {
        mZctx = mZmq.ctxNew();
        if (mZctx == nullptr)
        {
            err = "zmq_ctx_new failed";
            return false;
        }
        mThread = std::thread(
            [this]()
            {
                std::string e;
                bool ok = false;
                try
                {
                    mCopier = makeCopier(mCfg.device, mCfg.ceBatch, mCfg.streamPriority);
                    ok = mCopier->init(e);
                }
                catch (std::exception const& x)
                {
                    e = x.what();
                }
                catch (...)
                {
                    e = "unknown exception";
                }
                {
                    std::lock_guard<std::mutex> g(mStartMu);
                    mStartOk = ok;
                    mStartErr = e;
                    mStarted = true;
                    mStartCv.notify_all();
                }
                if (ok)
                {
                    mWatch = std::thread([this]() { watch(); });
                    try
                    {
                        run();
                    }
                    catch (std::exception const& x)
                    {
                        abandon(x.what());
                    }
                    catch (...)
                    {
                        abandon("unknown exception");
                    }
                }
                bool drained;
                {
                    std::lock_guard<std::mutex> g(mMu);
                    drained = mDrained;
                }
                if (ok && !drained)
                {
                    // A copy may still run on the stream, and the copier's destructor would wait for it without a
                    // bound: the copier stays with the engine, which is left alive (return_path_gen_destroy), and the
                    // watchdog takes it over to disarm once the stream is idle.
                    mLeftCopier.store(mCopier.get());
                }
                else
                {
                    mCopier.reset();
                }
            });
        std::unique_lock<std::mutex> lk(mStartMu);
        mStartCv.wait(lk, [&] { return mStarted; });
        if (!mStartOk)
        {
            err = mStartErr;
            lk.unlock();
            mThread.join();
            return false;
        }
        return true;
    }

    //! Stops the engine thread (its exit drain runs first) and returns whether it drained. Only then is the
    //! watchdog stopped and the ZMQ context terminated: an engine that did not drain keeps its watchdog armed,
    //! so the process stays bounded by issue + C, and must not be destroyed (``return_path_gen_destroy`` leaves it).
    bool stop()
    {
        if (mThread.joinable())
        {
            mStop.store(true);
            mThread.join();
        }
        bool drained;
        {
            std::lock_guard<std::mutex> g(mMu);
            drained = mDrained;
        }
        if (!drained)
        {
            return false;
        }
        if (mWatch.joinable())
        {
            mWatchStop.store(true);
            mWatch.join();
        }
        if (mZctx != nullptr)
        {
            mZmq.ctxTerm(mZctx);
            mZctx = nullptr;
        }
        return true;
    }

    int addPeer(std::string const& endpoint, std::string const& identity, size_t n, uint64_t const* b,
        uint64_t const* s, uint64_t const* l, uint64_t ctxEpoch)
    {
        std::lock_guard<std::mutex> g(mMu);
        int id = mNextPeer++;
        Cmd c;
        c.kind = Cmd::kAddPeer;
        c.peer = id;
        c.rid = ctxEpoch;
        c.text = endpoint;
        c.ident = identity;
        c.a.assign(b, b + n);
        c.b.assign(s, s + n);
        c.c.assign(l, l + n);
        mCmds.push_back(std::move(c));
        return id;
    }

    //! The CTX rank was connected again (new info): the old peer is dead from now on (no new return reaches
    //! it) and is released once nothing of it is in flight.
    void retirePeer(int peer)
    {
        std::lock_guard<std::mutex> g(mMu);
        Cmd c;
        c.kind = Cmd::kRetirePeer;
        c.peer = peer;
        mCmds.push_back(std::move(c));
    }

    //! Peer events (dead, released) since the last call.
    int peerEvents(int32_t* peers, int32_t* kinds, int32_t* reasons, int maxN)
    {
        std::lock_guard<std::mutex> g(mMu);
        int n = 0;
        while (n < maxN && !mPeerEvents.empty())
        {
            peers[n] = mPeerEvents.front().peer;
            kinds[n] = mPeerEvents.front().kind;
            reasons[n] = mPeerEvents.front().reason;
            mPeerEvents.pop_front();
            ++n;
        }
        return n;
    }

    void setSourceBounds(size_t n, uint64_t const* b, uint64_t const* s)
    {
        std::lock_guard<std::mutex> g(mMu);
        Cmd c;
        c.kind = Cmd::kSrcBounds;
        c.a.assign(b, b + n);
        c.b.assign(s, s + n);
        mCmds.push_back(std::move(c));
    }

    void submit(uint64_t rid, int peer, uint64_t flow, char const* payload, size_t len)
    {
        std::lock_guard<std::mutex> g(mMu);
        if (mFailed)
        {
            // A stopped engine copies nothing: the return is dropped at once.
            mDone.push_back({rid, peer, kAnswerDropped});
            mDoneCv.notify_all();
            return;
        }
        Cmd c;
        c.kind = Cmd::kSubmit;
        c.rid = rid;
        c.peer = peer;
        c.flow = flow;
        c.text.assign(payload, len);
        mCmds.push_back(std::move(c));
        mInflightRids.insert(rid);
    }

    void abort(uint64_t rid)
    {
        std::lock_guard<std::mutex> g(mMu);
        Cmd c;
        c.kind = Cmd::kAbort;
        c.rid = rid;
        mCmds.push_back(std::move(c));
    }

    bool inflight(uint64_t rid)
    {
        std::lock_guard<std::mutex> g(mMu);
        return mInflightRids.count(rid) > 0;
    }

    //! False once the engine stopped after a failure (fail-stop or a thrown error); the reason is the last error.
    bool alive()
    {
        std::lock_guard<std::mutex> g(mMu);
        return !mFailed;
    }

    int poll(uint64_t* rids, int32_t* peers, int32_t* answers, int maxN)
    {
        std::lock_guard<std::mutex> g(mMu);
        int n = 0;
        while (n < maxN && !mDone.empty())
        {
            rids[n] = mDone.front().rid;
            peers[n] = mDone.front().peer;
            answers[n] = mDone.front().answer;
            mDone.pop_front();
            ++n;
        }
        return n;
    }

    // Blocks (without the caller's interpreter lock) until a completion is queued or the timeout passes.
    int wait(int timeoutMs)
    {
        std::unique_lock<std::mutex> lk(mMu);
        mDoneCv.wait_for(lk, std::chrono::milliseconds(timeoutMs),
            [&] { return !mDone.empty() || !mPeerEvents.empty() || mStop.load() || mWake; });
        mWake = false;
        return static_cast<int>(mDone.size());
    }

    void wake()
    {
        std::lock_guard<std::mutex> g(mMu);
        mWake = true;
        mDoneCv.notify_all();
    }

    // stats layout (doubles): flows, flows_done, bytes, copy_calls, descriptors, submit_s, chunks, grants_answer_only,
    // src_rejects, copy_failures, peers, pending_tokens, copy_busy_s, in_doubt, failed, stream_syncs, peers_dead,
    // peers_released, stale_epoch, dead_peer_drops, late_credits, window_stops, ack_while_pending,
    // exit_pending_left, exit_drained
    int stats(double* out, int maxN)
    {
        std::lock_guard<std::mutex> g(mMu);
        double v[] = {static_cast<double>(mStat.flows), static_cast<double>(mStat.flowsDone),
            static_cast<double>(mCopyStats.bytes), static_cast<double>(mCopyStats.calls),
            static_cast<double>(mCopyStats.descriptors), mCopyStats.submitS, static_cast<double>(mStat.chunks),
            static_cast<double>(mStat.answerOnly), static_cast<double>(mStat.srcRejects),
            static_cast<double>(mStat.copyFailures), static_cast<double>(mNextPeer),
            static_cast<double>(mStat.pendingTokens), mStat.copyBusyS, static_cast<double>(mStat.inDoubt),
            mFailed ? 1.0 : 0.0, static_cast<double>(mCopyStats.syncs), static_cast<double>(mStat.peersDead),
            static_cast<double>(mStat.peersReleased), static_cast<double>(mStat.staleEpoch),
            static_cast<double>(mStat.deadPeerDrops), static_cast<double>(mStat.lateCredits),
            static_cast<double>(mStat.windowStops), static_cast<double>(mStat.ackWhilePending),
            static_cast<double>(mStat.exitPendingLeft), static_cast<double>(mStat.exitDrained)};
        int n = std::min<int>(maxN, static_cast<int>(sizeof(v) / sizeof(v[0])));
        std::memcpy(out, v, sizeof(double) * static_cast<size_t>(n));
        return n;
    }

    // kind 0: READY -> ACK latency, 1: GRANT -> last copy completion, 2: copy busy time per flow (us)
    int samples(int kind, double* out, int maxN)
    {
        std::lock_guard<std::mutex> g(mMu);
        Samples const& s = kind == 0 ? mLatReadyAck : (kind == 1 ? mLatGrantCopy : mCopyBusy);
        int n = 0;
        for (auto it = s.v.rbegin(); it != s.v.rend() && n < maxN; ++it)
        {
            out[n++] = *it;
        }
        return n;
    }

    uintptr_t streamHandle() const
    {
        return mStreamHandle.load();
    }

private:
    struct Cmd
    {
        enum Kind
        {
            kAddPeer,
            kRetirePeer,
            kSrcBounds,
            kSubmit,
            kAbort
        } kind;

        int peer = -1;
        uint64_t rid = 0;
        uint64_t flow = 0;
        std::string text;
        std::string ident;
        std::vector<uint64_t> a;
        std::vector<uint64_t> b;
        std::vector<uint64_t> c;
    };

    static uint64_t key(int peer, uint64_t flow)
    {
        return (static_cast<uint64_t>(static_cast<uint32_t>(peer)) << 48) ^ flow;
    }

    void complete(GenFlow& f, int answer)
    {
        if (f.finished)
        {
            return;
        }
        f.finished = true;
        double now = nowS();
        std::lock_guard<std::mutex> g(mMu);
        mStat.flowsDone++;
        if (!f.aborted)
        {
            mDone.push_back({f.rid, f.peer, answer});
            mDoneCv.notify_all();
        }
        if (answer == kAnswerDone)
        {
            mLatReadyAck.add((now - f.tSubmit) * 1e6);
            mCopyBusy.add(f.copyBusyS * 1e6);
        }
    }

    void refreshInflight()
    {
        std::set<uint64_t> live;
        for (auto const& kv : mFlows)
        {
            live.insert(kv.second.rid);
        }
        std::lock_guard<std::mutex> g(mMu);
        // A submitted rid whose READY the engine thread has not sent yet stays in flight.
        for (auto const& c : mCmds)
        {
            if (c.kind == Cmd::kSubmit)
            {
                live.insert(c.rid);
            }
        }
        mInflightRids.swap(live);
    }

    void send(int peer, std::string const& type, std::string const& payload)
    {
        auto it = mPeers.find(peer);
        if (it == mPeers.end())
        {
            return;
        }
        mZmq.sendFrames(it->second.sock, {&type, &payload});
    }

    //! The CTX epoch this engine imported for ``peer`` (0 for an unknown peer).
    uint64_t peerEpoch(int peer) const
    {
        auto it = mPeers.find(peer);
        return it == mPeers.end() ? 0 : it->second.ctxEpoch;
    }

    void sendChunkDone(int peer, uint64_t rid, uint64_t flow, uint32_t seq, uint8_t status)
    {
        Writer w;
        w.put<uint8_t>(kWireVersion)
            .put<uint64_t>(peerEpoch(peer))
            .put<uint64_t>(rid)
            .put<uint64_t>(flow)
            .put<uint32_t>(seq)
            .put<uint8_t>(status);
        send(peer, kMsgChunkDone, w.s);
    }

    void sendChunkDone(GenFlow const& f, uint32_t seq, uint8_t status)
    {
        sendChunkDone(f.peer, f.rid, f.flow, seq, status);
    }

    void sendFence(GenFlow& f)
    {
        if (f.fenced)
        {
            return;
        }
        Writer w;
        w.put<uint8_t>(kWireVersion).put<uint64_t>(peerEpoch(f.peer)).put<uint64_t>(f.rid).put<uint64_t>(f.flow);
        send(f.peer, kMsgAbort, w.s);
        f.fenced = true;
#ifdef RETURN_PATH_TESTING
        gFault.fencesSent++;
#endif
    }

    void drainCommands()
    {
        std::deque<Cmd> cmds;
        {
            std::lock_guard<std::mutex> g(mMu);
            cmds.swap(mCmds);
        }
        for (auto& c : cmds)
        {
            switch (c.kind)
            {
            case Cmd::kAddPeer:
            {
                GenPeerState p;
                p.endpoint = c.text;
                p.sock = mZmq.socket(mZctx, kZmqDealer);
                int zero = 0;
                int hwm = 0;
                mZmq.setsockopt(p.sock, kZmqLinger, &zero, sizeof(zero));
                mZmq.setsockopt(p.sock, kZmqSndHwm, &hwm, sizeof(hwm));
                mZmq.setsockopt(p.sock, kZmqRcvHwm, &hwm, sizeof(hwm));
                mZmq.setsockopt(p.sock, kZmqRoutingId, c.ident.data(), c.ident.size());
                mZmq.connect(p.sock, c.text.c_str());
                p.remote.set(c.a.size(), c.a.data(), c.b.data(), c.c.data());
                p.ctxEpoch = c.rid;
                p.session = randomId();
                p.lastPong = nowS();
                mPeers[c.peer] = std::move(p);
                sendPing(c.peer, mPeers[c.peer]);
                break;
            }
            case Cmd::kRetirePeer: peerDead(c.peer, kPeerReplaced); break;
            case Cmd::kSrcBounds: mSrc.set(c.a.size(), c.a.data(), c.b.data(), c.a.data()); break;
            case Cmd::kSubmit:
            {
                GenFlow f;
                f.rid = c.rid;
                f.flow = c.flow;
                f.peer = c.peer;
                // t_s: stamped before the READY leaves, so every age check of the flow measures from a time
                // that precedes the CTX's receipt of it.
                f.tSubmit = nowS();
                auto pit = mPeers.find(c.peer);
                if (pit == mPeers.end() || pit->second.dead)
                {
                    if (pit != mPeers.end())
                    {
                        std::lock_guard<std::mutex> g(mMu);
                        mStat.deadPeerDrops++;
                    }
                    f.peerDead = true;
                    mFlows[key(c.peer, c.flow)] = f;
                    complete(mFlows[key(c.peer, c.flow)], kAnswerDropped);
                    break;
                }
                mFlows[key(c.peer, c.flow)] = f;
                {
                    std::lock_guard<std::mutex> g(mMu);
                    mStat.flows++;
                }
                send(c.peer, kMsgReady, c.text);
                break;
            }
            case Cmd::kAbort:
                for (auto& kv : mFlows)
                {
                    if (kv.second.rid == c.rid)
                    {
                        kv.second.aborted = true;
                    }
                }
                break;
            }
        }
    }

    //! Whether a message from ``peer`` names the CTX epoch this engine imported (counted when not).
    bool epochMatches(int peer, uint64_t epoch)
    {
        if (epoch == peerEpoch(peer))
        {
            return true;
        }
        std::lock_guard<std::mutex> g(mMu);
        mStat.staleEpoch++;
        return false;
    }

    void onGrant(int peer, std::string const& payload)
    {
        Reader r(payload);
        uint8_t ver = r.get<uint8_t>();
        uint64_t epoch = r.get<uint64_t>();
        uint64_t rid = r.get<uint64_t>();
        uint64_t flow = r.get<uint64_t>();
        r.get<int32_t>(); // ctx rank
        uint8_t status = r.get<uint8_t>();
        uint8_t answer = r.get<uint8_t>();
        uint8_t mode = r.get<uint8_t>();
        uint32_t n = r.get<uint32_t>();
        auto it = mFlows.find(key(peer, flow));
        if (!r.ok || ver != kWireVersion || it == mFlows.end() || it->second.rid != rid)
        {
            return;
        }
        GenFlow& f = it->second;
        if (status != 0)
        {
            // An answer only (no plan, no copy): it ends the flow whichever CTX process sent it.
            {
                std::lock_guard<std::mutex> g(mMu);
                mStat.answerOnly++;
            }
            complete(f, answer);
            return;
        }
        if (!epochMatches(peer, epoch))
        {
            // A plan from a CTX process other than the one whose pools were imported: never copied.
            f.failed = true;
            f.cancelled = true;
            return;
        }
        f.tGrant = nowS();
        r.getArray(f.src, n);
        r.getArray(f.size, n);
        r.getArray(f.dst, n);
        if (!r.ok || mode != kModeDirect)
        {
            f.failed = true;
            f.cancelled = true;
            return;
        }
        uint64_t bytes = 0;
        for (uint32_t i = 0; i < n; ++i)
        {
            bytes += f.size[i];
            if (!mSrc.base.empty() && !mSrc.contains(f.src[i], f.size[i]))
            {
                // A source outside this rank's pool: never read it. The flow fails at its credit.
                f.failed = true;
                std::lock_guard<std::mutex> g(mMu);
                mStat.srcRejects++;
            }
        }
        f.bytes = bytes;
        f.planned = true;
    }

    void onCredit(int peer, std::string const& payload)
    {
        Reader r(payload);
        uint8_t ver = r.get<uint8_t>();
        uint64_t epoch = r.get<uint64_t>();
        uint64_t rid = r.get<uint64_t>();
        uint64_t flow = r.get<uint64_t>();
        uint32_t seq = r.get<uint32_t>();
        uint32_t r0 = r.get<uint32_t>();
        uint32_t r1 = r.get<uint32_t>();
        r.get<uint64_t>(); // destination base: unused (every run carries its own destination)
        if (!r.ok || ver != kWireVersion)
        {
            return;
        }
        auto it = mFlows.find(key(peer, flow));
        if (it == mFlows.end() || it->second.rid != rid)
        {
            // Every credit is answered, so the CTX can retire it: no copy is issued for an unknown flow.
            sendChunkDone(peer, rid, flow, seq, kChunkFailed);
            return;
        }
        GenFlow& f = it->second;
        auto pit = mPeers.find(peer);
        bool peerDown = pit == mPeers.end() || pit->second.dead;
        if (!epochMatches(peer, epoch))
        {
            f.failed = true; // a credit of another CTX process: never copied
        }
        // The watchdog's stamp goes up before the window check, so a thread stopped anywhere between the check
        // and the driver call is still bounded by issue + C.
        double tIssue = nowS();
        armIssue(tIssue);
        double deadline = f.tSubmit + mCfg.windowS;
        if (tIssue > deadline && !f.failed)
        {
            // Past the flow's write window nothing is issued, whatever the core did: the CTX bounds its
            // reuse of the destination by this window.
            f.failed = true;
            std::lock_guard<std::mutex> g(mMu);
            mStat.lateCredits++;
        }
        if (mFailedLocal || peerDown || f.aborted || f.cancelled || !f.planned || f.failed || r1 > f.src.size()
            || r0 > r1)
        {
            f.failed = true;
            refreshIssue();
            sendChunkDone(f, seq, kChunkFailed);
            return;
        }
        auto& pr = mPeers[peer];
        mDst.resize(r1 - r0);
        mSrcBuf.assign(f.src.begin() + r0, f.src.begin() + r1);
        mSizeBuf.assign(f.size.begin() + r0, f.size.begin() + r1);
        bool ok = true;
        for (uint32_t i = r0; i < r1 && ok; ++i)
        {
            ok = pr.remote.translate(f.dst[i], f.size[i], mDst[i - r0]);
        }
        if (!ok)
        {
            f.failed = true;
            refreshIssue();
            sendChunkDone(f, seq, kChunkFailed);
            return;
        }
        if (f.tFirstCopy == 0.0)
        {
            f.tFirstCopy = nowS();
        }
        bool windowStopped = false;
        int64_t tok = mCopier->copy(mDst, mSrcBuf, mSizeBuf, 0, mDst.size(), deadline, windowStopped);
        {
            std::lock_guard<std::mutex> g(mMu);
            mCopyStats = mCopier->stats;
            mStat.chunks++;
            mStat.windowStops += windowStopped ? 1 : 0;
        }
        if (tok < 0)
        {
            f.failed = true;
            {
                std::lock_guard<std::mutex> g(mMu);
                mStat.copyFailures++;
            }
            if (tok == kCopyInDoubt)
            {
                markDoubt(tIssue);
                reportInDoubt(f, seq);
                failStop("GEN copy: no event and the stream wait failed");
                return;
            }
            refreshIssue();
            sendChunkDone(f, seq, kChunkFailed); // the stream wait proved that nothing of it still runs
            return;
        }
        f.pending++;
        mPending.push_back({key(peer, flow), seq, tok, tIssue});
    }

    void onAck(int peer, std::string const& payload)
    {
        Reader r(payload);
        uint8_t ver = r.get<uint8_t>();
        uint64_t epoch = r.get<uint64_t>();
        uint64_t rid = r.get<uint64_t>();
        uint64_t flow = r.get<uint64_t>();
        uint8_t answer = r.get<uint8_t>();
        auto it = mFlows.find(key(peer, flow));
        if (!r.ok || ver != kWireVersion || it == mFlows.end() || it->second.rid != rid || !epochMatches(peer, epoch))
        {
            return;
        }
        GenFlow& f = it->second;
        // An ACK follows the CHUNK_DONE of every credit, so nothing of this flow is pending here.
        if (f.pending == 0)
        {
            if (f.tGrant > 0.0)
            {
                std::lock_guard<std::mutex> g(mMu);
                mLatGrantCopy.add((nowS() - f.tGrant) * 1e6);
            }
            complete(f, answer);
        }
        else
        {
            // Never seen: an ACK follows the CHUNK_DONE of every credit, which follows the copy's completion.
            f.cancelled = true;
            std::lock_guard<std::mutex> g(mMu);
            mStat.ackWhilePending++;
        }
    }

    void onCancel(int peer, std::string const& payload)
    {
        Reader r(payload);
        uint8_t ver = r.get<uint8_t>();
        uint64_t epoch = r.get<uint64_t>();
        uint64_t rid = r.get<uint64_t>();
        uint64_t flow = r.get<uint64_t>();
        auto it = mFlows.find(key(peer, flow));
        if (!r.ok || ver != kWireVersion || it == mFlows.end() || it->second.rid != rid || !epochMatches(peer, epoch))
        {
            return;
        }
        it->second.cancelled = true;
    }

    void pollPending()
    {
        for (size_t i = 0; i < mPending.size();)
        {
            int q = mCopier->query(mPending[i].token);
            if (q == kQueryPending)
            {
                ++i;
                continue;
            }
            if (q == kQueryInDoubt)
            {
                // Usually a sticky context error: no pending copy on the stream can be proven stopped.
                failStop("GEN copy: an event query failed");
                return;
            }
            GenPending p = mPending[i];
            mPending[i] = mPending.back();
            mPending.pop_back();
            mCopier->release(p.token);
            auto it = mFlows.find(p.flowKey);
            if (it == mFlows.end())
            {
                continue;
            }
            GenFlow& f = it->second;
            f.copyBusyS += nowS() - p.t0;
            {
                std::lock_guard<std::mutex> g(mMu);
                mStat.copyBusyS += nowS() - p.t0;
            }
            bool bad = q == kQueryFailed;
            if (bad)
            {
                f.failed = true;
                std::lock_guard<std::mutex> g(mMu);
                mStat.copyFailures++;
            }
            f.pending--;
            sendChunkDone(f, p.seq, bad ? kChunkFailed : kChunkOk);
        }
        refreshIssue();
        std::lock_guard<std::mutex> g(mMu);
        mStat.pendingTokens = mPending.size();
    }

    // ---- the copy bound ----

    //! Engine thread, before a driver call: the oldest outstanding issue is at most ``t``.
    void armIssue(double t)
    {
        if (mIssueStamp.load() == 0.0)
        {
            mIssueStamp.store(t);
        }
    }

    //! Engine thread: the oldest outstanding issue is that of the oldest pending copy (none: 0).
    void refreshIssue()
    {
        double oldest = 0.0;
        for (auto const& p : mPending)
        {
            oldest = oldest == 0.0 ? p.t0 : std::min(oldest, p.t0);
        }
        mIssueStamp.store(oldest);
    }

    //! A copy issued at ``t`` whose end cannot be proven: it stays on the watchdog until the engine is
    //! destroyed.
    void markDoubt(double t)
    {
        double d = mDoubtStamp.load();
        if (d == 0.0 || t < d)
        {
            mDoubtStamp.store(t);
        }
    }

    //! The watchdog thread: a copy outstanding (or in doubt) for longer than the copy bound ends the process,
    //! whatever the engine thread is doing (blocked in the driver included). The CTX reuses a destination
    //! without proof only after a bound that covers the write window plus this one. After an exit that did not
    //! drain, the watchdog owns the copier the engine thread left, and disarms once its stream is idle (every
    //! copy ended, in doubt or not); the imports stay mapped all the same.
    void watch()
    {
        double tick = std::min(0.05, std::max(0.001, mCfg.copyBoundS / 20.0));
        while (!mWatchStop.load())
        {
            Copier* left = mLeftCopier.load();
            if (left != nullptr && left->probeIdle() == 1)
            {
                mIssueStamp.store(0.0);
                mDoubtStamp.store(0.0);
                mLeftCopier.store(nullptr);
            }
            double s = mIssueStamp.load();
            double d = mDoubtStamp.load();
            double oldest = s == 0.0 ? d : (d == 0.0 ? s : std::min(s, d));
            if (oldest > 0.0 && nowS() - oldest > mCfg.copyBoundS)
            {
                endProcess(nowS() - oldest);
            }
            std::this_thread::sleep_for(std::chrono::duration<double>(tick));
        }
    }

    //! SIGKILL (no core dump, no handlers, no CUDA teardown wait in this process), then _exit if it returned.
    [[noreturn]] void endProcess(double age) noexcept
    {
        std::fprintf(stderr,
            "[kv-round-trip-return] FATAL: GEN rank %d: a return copy has been outstanding for %.1f s (bound %.1f s); "
            "ending the "
            "process so that no late store can land in a context destination that is reused\n",
            mCfg.rank, age, mCfg.copyBoundS);
        std::fflush(stderr);
        ::kill(::getpid(), SIGKILL);
        ::_exit(137);
    }

    void settle()
    {
        for (auto it = mFlows.begin(); it != mFlows.end();)
        {
            GenFlow& f = it->second;
            if ((f.aborted || f.cancelled) && f.pending == 0 && !f.finished)
            {
                // Every copy issued for the flow has completed: fence the CTX, then answer (in this order). A flow
                // with a credit in doubt is never fenced; the CTX keeps its destination until its own timer.
                // A dead peer gets no fence (nothing would receive it).
                if (!f.peerDead && fenceAllowed(f.inDoubt))
                {
                    sendFence(f);
                }
                complete(f, kAnswerDropped);
            }
            if (f.finished && f.pending == 0)
            {
                it = mFlows.erase(it);
            }
            else
            {
                ++it;
            }
        }
        releaseDeadPeers();
        refreshInflight();
    }

    // ---- liveness ----

    void sendPing(int id, GenPeerState& p)
    {
        p.lastPing = nowS();
        if (messageDropped(kDropPing))
        {
            return;
        }
        uint32_t open = 0;
        for (auto const& kv : mFlows)
        {
            open += kv.second.peer == id && !kv.second.finished ? 1 : 0;
        }
        Writer w;
        w.put<uint8_t>(kWireVersion)
            .put<uint64_t>(mEpoch)
            .put<uint64_t>(p.session)
            .put<uint64_t>(p.ctxEpoch)
            .put<uint32_t>(open)
            .put<int32_t>(mCfg.rank)
            .putString(mCfg.instance);
        mZmq.sendFrames(p.sock, {&kMsgPing, &w.s});
    }

    //! Pings every live peer once per heartbeat period, and declares dead a peer silent for the dead period.
    void heartbeat()
    {
        double now = nowS();
        std::vector<int> silent;
        for (auto& kv : mPeers)
        {
            GenPeerState& p = kv.second;
            if (p.dead)
            {
                continue;
            }
            if (now - p.lastPong > mCfg.peerDeadS)
            {
                silent.push_back(kv.first);
                continue;
            }
            if (now - p.lastPing >= mCfg.heartbeatS)
            {
                sendPing(kv.first, p);
            }
        }
        for (int id : silent)
        {
            peerDead(id, kPeerSilent);
        }
    }

    void onPong(int peer, std::string const& payload)
    {
        Reader r(payload);
        uint8_t ver = r.get<uint8_t>();
        uint64_t ctxEpoch = r.get<uint64_t>();
        uint64_t session = r.get<uint64_t>();
        uint8_t flags = r.get<uint8_t>();
        auto it = mPeers.find(peer);
        if (!r.ok || ver != kWireVersion || it == mPeers.end() || it->second.dead || session != it->second.session)
        {
            return;
        }
        it->second.lastPong = nowS();
        if (ctxEpoch != it->second.ctxEpoch)
        {
            // Another CTX process answers at this endpoint: the imported pools are not its pools.
            peerDead(peer, kPeerRestart);
        }
        else if (flags & kPongSessionEnded)
        {
            peerDead(peer, kPeerSession);
        }
    }

    //! The peer is dead: no new flow reaches it, a flow that issued nothing is answered DROPPED now, and one
    //! with copies pending is answered once they completed (the copy is never cut short: its stores land in the
    //! dead process's pages, which the imports keep alive). The peer is released once nothing of it remains.
    void peerDead(int peer, int reason)
    {
        auto it = mPeers.find(peer);
        if (it == mPeers.end() || it->second.dead)
        {
            return;
        }
        it->second.dead = true;
        it->second.deadReason = reason;
        for (auto& kv : mFlows)
        {
            GenFlow& f = kv.second;
            if (f.peer != peer || f.finished)
            {
                continue;
            }
            f.peerDead = true;
            f.cancelled = true;
            if (f.pending == 0)
            {
                complete(f, kAnswerDropped);
            }
        }
        std::lock_guard<std::mutex> g(mMu);
        mStat.peersDead++;
        mPeerEvents.push_back({peer, kPeerEventDead, reason});
        mDoneCv.notify_all();
    }

    //! Closes the socket of every dead peer that has no flow left and reports it released: Python may unmap its
    //! imports from then on (nothing of this engine translates through them any more). Nothing is released
    //! while a copy is in doubt: it may still store through any import (a flow's in-doubt credit no longer
    //! counts as pending), and a freed range may be mapped again for a new CTX process. Such an engine has
    //! failed; its exit drain decides about the imports, as for a live peer.
    void releaseDeadPeers()
    {
        if (mDoubtStamp.load() != 0.0)
        {
            return;
        }
        for (auto it = mPeers.begin(); it != mPeers.end();)
        {
            if (!it->second.dead)
            {
                ++it;
                continue;
            }
            int id = it->first;
            bool busy = false;
            for (auto const& kv : mFlows)
            {
                if (kv.second.peer == id)
                {
                    busy = true;
                    break;
                }
            }
            if (busy)
            {
                ++it;
                continue;
            }
            mZmq.close(it->second.sock);
            int reason = it->second.deadReason;
            it = mPeers.erase(it);
            std::lock_guard<std::mutex> g(mMu);
            mStat.peersReleased++;
            mPeerEvents.push_back({id, kPeerEventReleased, reason});
            mDoneCv.notify_all();
        }
    }

    void run()
    {
        mStreamHandle.store(mCopier->streamHandle());
        std::vector<std::string> frames;
        std::vector<ZmqPollItem> items;
        std::vector<int> ids;
        while (!mStop.load())
        {
            faultPoint(kFaultGenRun);
            drainCommands();
            heartbeat();
            items.clear();
            ids.clear();
            for (auto& kv : mPeers)
            {
                items.push_back({kv.second.sock, 0, kZmqPollIn, 0});
                ids.push_back(kv.first);
            }
            long timeoutMs = mPending.empty() ? mCfg.idleMs : 0;
            if (items.empty())
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(mCfg.idleMs));
            }
            else
            {
                int rc = mZmq.poll(items.data(), static_cast<int>(items.size()), timeoutMs);
                if (rc > 0)
                {
                    for (size_t i = 0; i < items.size(); ++i)
                    {
                        if (!(items[i].revents & kZmqPollIn))
                        {
                            continue;
                        }
                        while (mZmq.recvAll(items[i].socket, frames))
                        {
                            if (frames.size() < 2)
                            {
                                continue;
                            }
                            if (frames[0] == kMsgGrant)
                            {
                                onGrant(ids[i], frames[1]);
                            }
                            else if (frames[0] == kMsgCredit)
                            {
                                onCredit(ids[i], frames[1]);
                            }
                            else if (frames[0] == kMsgAck)
                            {
                                onAck(ids[i], frames[1]);
                            }
                            else if (frames[0] == kMsgCancel)
                            {
                                onCancel(ids[i], frames[1]);
                            }
                            else if (frames[0] == kMsgPong)
                            {
                                onPong(ids[i], frames[1]);
                            }
                            else if (frames[0] == kMsgCtxGone)
                            {
                                onCtxGone(ids[i], frames[1]);
                            }
                        }
                    }
                }
            }
            if (!mPending.empty())
            {
                pollPending();
            }
            if (!mPending.empty())
            {
                std::this_thread::sleep_for(std::chrono::microseconds(mCfg.pollUs));
            }
            settle();
        }
        exitDrain();
    }

    //! The engine thread's exit (Python aborted the flows and waited for them first): the copies still pending
    //! get stopWaitS to complete; the flows with nothing in doubt are fenced; every live peer is told this GEN
    //! rank is gone; the sockets keep those messages for kExitLingerMs; and the copy stream is waited for with
    //! what is left of stopWaitS. ``drained`` says whether nothing of this engine can still read GEN pages or
    //! write CTX pages, so that Python may unmap the imported pools. When it did not drain, the watchdog stays
    //! armed (stop() leaves it running) and still bounds the process by issue + C.
    void exitDrain()
    {
        double t0 = nowS();
        while (!mPending.empty() && nowS() - t0 < mCfg.stopWaitS)
        {
            pollPending();
            if (!mPending.empty())
            {
                std::this_thread::sleep_for(std::chrono::microseconds(mCfg.pollUs));
            }
        }
        bool pendingLeft = !mPending.empty();
        for (auto& kv : mFlows)
        {
            if (kv.second.pending == 0 && fenceAllowed(kv.second.inDoubt))
            {
                sendFence(kv.second);
            }
        }
        for (auto& kv : mPeers)
        {
            if (!kv.second.dead)
            {
                sendGenGone(kv.second);
            }
        }
        int linger = kExitLingerMs;
        for (auto& kv : mPeers)
        {
            mZmq.setsockopt(kv.second.sock, kZmqLinger, &linger, sizeof(linger));
            mZmq.close(kv.second.sock);
        }
        mPeers.clear();
        bool idle = !pendingLeft && mCopier->waitIdle(mCfg.stopWaitS - (nowS() - t0));
        if (idle)
        {
            // The stream is idle: no copy of this engine (in doubt or not) can still run.
            mIssueStamp.store(0.0);
            mDoubtStamp.store(0.0);
        }
        std::lock_guard<std::mutex> g(mMu);
        mStat.exitPendingLeft = mPending.size();
        mStat.exitDrained = idle ? 1 : 0;
        mDrained = idle;
    }

    void sendGenGone(GenPeerState& p)
    {
        if (messageDropped(kDropGenGone))
        {
            return;
        }
        Writer w;
        w.put<uint8_t>(kWireVersion)
            .put<uint64_t>(mEpoch)
            .put<uint64_t>(p.session)
            .put<int32_t>(mCfg.rank)
            .putString(mCfg.instance);
        mZmq.sendFrames(p.sock, {&kMsgGenGone, &w.s});
    }

    //! The CTX process said it is leaving: the peer is dead (its un-copied returns are dropped; a copy already
    //! issued completes and is still reported to it).
    void onCtxGone(int peer, std::string const& payload)
    {
        Reader r(payload);
        uint8_t ver = r.get<uint8_t>();
        uint64_t ctxEpoch = r.get<uint64_t>();
        auto it = mPeers.find(peer);
        if (!r.ok || ver != kWireVersion || it == mPeers.end() || ctxEpoch != it->second.ctxEpoch)
        {
            return;
        }
        peerDead(peer, kPeerGone);
    }

    void reportInDoubt(GenFlow& f, uint32_t seq)
    {
        f.failed = true;
        f.inDoubt = true;
        {
            std::lock_guard<std::mutex> g(mMu);
            mStat.inDoubt++;
        }
        sendChunkDone(f, seq, kChunkInDoubt);
    }

    //! Marks the engine stopped: Python submits nothing more, and a later submit is dropped at once.
    void markFailed(std::string const& reason)
    {
        mFailedLocal = true;
        std::lock_guard<std::mutex> g(mMu);
        if (!mFailed)
        {
            mFailed = true;
            setLastError(reason);
        }
    }

    //! Fail-stop after a copy whose end cannot be proven: every pending credit is reported in doubt, nothing
    //! more is issued, and every later credit is answered failed without a copy. The thread keeps serving the
    //! protocol so that the flows finish.
    void failStop(std::string const& reason)
    {
        markFailed(reason);
        std::vector<GenPending> pending;
        pending.swap(mPending);
        for (auto const& p : pending)
        {
            markDoubt(p.t0);
            mCopier->release(p.token);
            auto it = mFlows.find(p.flowKey);
            if (it == mFlows.end())
            {
                continue;
            }
            GenFlow& f = it->second;
            f.pending--;
            reportInDoubt(f, p.seq);
        }
        std::lock_guard<std::mutex> g(mMu);
        mStat.pendingTokens = 0;
    }

    //! The engine thread threw: wait for the copy stream, report every pending credit (failed when the wait
    //! proved its end, else in doubt), fence the flows with nothing in doubt, answer every flow DROPPED, and
    //! leave. Never throws.
    void abandon(std::string const& reason) noexcept
    {
        try
        {
            markFailed("GEN engine thread: " + reason);
            bool drained = mCopier != nullptr && mCopier->drain();
            std::vector<GenPending> pending;
            pending.swap(mPending);
            for (auto const& p : pending)
            {
                auto it = mFlows.find(p.flowKey);
                if (it == mFlows.end())
                {
                    continue;
                }
                GenFlow& f = it->second;
                f.failed = true;
                f.pending--;
                if (drained)
                {
                    sendChunkDone(f, p.seq, kChunkFailed);
                }
                else
                {
                    markDoubt(p.t0);
                    reportInDoubt(f, p.seq);
                }
            }
            for (auto& kv : mFlows)
            {
                if (!kv.second.inDoubt && kv.second.pending == 0)
                {
                    sendFence(kv.second);
                }
                complete(kv.second, kAnswerDropped);
            }
            for (auto& kv : mPeers)
            {
                mZmq.close(kv.second.sock);
            }
            mPeers.clear();
            if (drained)
            {
                // The stream wait proved every copy ended: nothing is outstanding for the watchdog.
                mIssueStamp.store(0.0);
                mDoubtStamp.store(0.0);
            }
        }
        catch (...)
        {
            // Best effort: the flows still end through the core's deadline.
        }
        try
        {
            std::lock_guard<std::mutex> g(mMu);
            mDrained = mIssueStamp.load() == 0.0 && mDoubtStamp.load() == 0.0;
            for (auto const& c : mCmds)
            {
                if (c.kind == Cmd::kSubmit)
                {
                    mDone.push_back({c.rid, c.peer, kAnswerDropped});
                }
            }
            mCmds.clear();
            mInflightRids.clear();
            mDoneCv.notify_all();
        }
        catch (...)
        {
            // As above.
        }
    }

    GenConfig mCfg;
    Zmq const& mZmq;
    void* mZctx = nullptr;
    std::thread mThread;
    std::atomic<bool> mStop{false};
    std::atomic<uintptr_t> mStreamHandle{0};
    std::unique_ptr<Copier> mCopier;
    // The copier the engine thread left after an exit that did not drain (the watchdog's from then on).
    std::atomic<Copier*> mLeftCopier{nullptr};
    // The copy-bound watchdog: its thread, and the issue times it bounds (0: none), written by the engine thread.
    std::thread mWatch;
    std::atomic<bool> mWatchStop{false};
    std::atomic<double> mIssueStamp{0.0}; // the oldest outstanding issue (a driver call or a pending copy)
    std::atomic<double> mDoubtStamp{0.0}; // the oldest copy whose end could not be proven
    std::mutex mStartMu;
    std::condition_variable mStartCv;
    bool mStarted = false;
    bool mStartOk = false;
    std::string mStartErr;

    // engine thread only
    std::map<int, GenPeerState> mPeers;
    std::unordered_map<uint64_t, GenFlow> mFlows;
    std::vector<GenPending> mPending;
    RangeMap mSrc;
    std::vector<uint64_t> mDst;
    std::vector<uint64_t> mSrcBuf;
    std::vector<uint64_t> mSizeBuf;
    bool mFailedLocal = false; // the engine thread's copy of mFailed

    // shared, under mMu
    std::mutex mMu;
    std::condition_variable mDoneCv;
    std::deque<Cmd> mCmds;
    std::deque<GenCompletion> mDone;
    std::deque<GenPeerEvent> mPeerEvents;
    std::set<uint64_t> mInflightRids;
    bool mWake = false;
    bool mFailed = false;               // the engine stopped after a failure (read by Python through alive())
    int mNextPeer = 0;
    uint64_t const mEpoch = randomId(); // this GEN engine's instance epoch (the pings name it)
    CopyStats mCopyStats;

    struct
    {
        uint64_t flows = 0;
        uint64_t flowsDone = 0;
        uint64_t chunks = 0;
        uint64_t answerOnly = 0;
        uint64_t srcRejects = 0;
        uint64_t copyFailures = 0;
        uint64_t pendingTokens = 0;
        double copyBusyS = 0.0;
        uint64_t inDoubt = 0;
        uint64_t peersDead = 0;
        uint64_t peersReleased = 0;
        uint64_t staleEpoch = 0;
        uint64_t deadPeerDrops = 0;
        uint64_t lateCredits = 0;
        uint64_t windowStops = 0;
        uint64_t ackWhilePending = 0;
        uint64_t exitPendingLeft = 0; // copies still pending when the exit wait ended
        uint64_t exitDrained = 0;     // 1: the exit drained (nothing of this engine can still run)
    } mStat;

    bool mDrained = false; // under mMu, set by exitDrain

    Samples mLatReadyAck;
    Samples mLatGrantCopy;
    Samples mCopyBusy;
};

// ------------------------------------------------------------------------------------------------------------
// Copy plan of one flow from the fragment pairs (GEN src, CTX dst, size): fragments sorted by source and merged
// into runs that are contiguous on both sides; each run is one copy descriptor.
// ------------------------------------------------------------------------------------------------------------

struct FlowPlan
{
    std::vector<uint64_t> runSrc, runSize, runDst;
};

// Returns false (and builds nothing) when a size is zero or two fragments overlap on the source side, or, with
// checkDst, on the destination side.
bool buildPlan(bool checkDst, size_t n, uint64_t const* src, uint64_t const* dst, uint64_t const* size, FlowPlan& out)
{
    // Fragments arrive grouped (a block's fragments are adjacent and mostly source-contiguous), so sort the
    // source-contiguous segments of the input instead of every fragment.
    std::vector<uint32_t> segStart;
    for (size_t i = 0; i < n; ++i)
    {
        if (size[i] == 0)
        {
            return false;
        }
        if (i == 0 || src[i - 1] + size[i - 1] != src[i])
        {
            segStart.push_back(static_cast<uint32_t>(i));
        }
    }
    size_t nSeg = segStart.size();
    std::vector<uint32_t> segOrd(nSeg);
    for (size_t k = 0; k < nSeg; ++k)
    {
        segOrd[k] = static_cast<uint32_t>(k);
    }
    std::sort(
        segOrd.begin(), segOrd.end(), [&](uint32_t x, uint32_t y) { return src[segStart[x]] < src[segStart[y]]; });
    std::vector<uint32_t> ord;
    ord.reserve(n);
    for (uint32_t k : segOrd)
    {
        size_t e = k + 1 < nSeg ? segStart[k + 1] : n;
        for (size_t i = segStart[k]; i < e; ++i)
        {
            ord.push_back(static_cast<uint32_t>(i));
        }
    }
    for (size_t k = 1; k < n; ++k)
    {
        if (src[ord[k - 1]] + size[ord[k - 1]] > src[ord[k]])
        {
            return false;
        }
    }
    if (checkDst)
    {
        std::vector<std::pair<uint64_t, uint64_t>> d(n);
        for (size_t i = 0; i < n; ++i)
        {
            d[i] = {dst[i], size[i]};
        }
        std::sort(d.begin(), d.end());
        for (size_t k = 1; k < n; ++k)
        {
            if (d[k - 1].first + d[k - 1].second > d[k].first)
            {
                return false;
            }
        }
    }
    out = FlowPlan{};
    for (size_t k = 0; k < n; ++k)
    {
        uint32_t i = ord[k];
        bool next
            = k > 0 && src[ord[k - 1]] + size[ord[k - 1]] == src[i] && dst[ord[k - 1]] + size[ord[k - 1]] == dst[i];
        if (next)
        {
            out.runSize.back() += size[i];
        }
        else
        {
            out.runSrc.push_back(src[i]);
            out.runDst.push_back(dst[i]);
            out.runSize.push_back(size[i]);
        }
    }
    return true;
}

// ============================================================================================================
// CTX engine. It copies nothing itself: it grants each flow one credit for all of its runs, which the GEN copy
// engine writes straight into the destination pages, and reports a request once every flow of it is final.
// ============================================================================================================

struct CtxConfig
{
    double orphanS = 120.0;
    int pollUs = 100;
    int idleMs = 1;
    uint64_t epoch = 0;      // this CTX process's epoch (its info names it; every message carries it)
    double peerDeadS = 10.0; // a GEN session silent this long is dead
    double drainS = 5.0;     // exit: live flows are cancelled and waited for this long (W + 1 s)
};

//! One GEN rank's heartbeat session with this CTX rank.
struct GenSession
{
    uint64_t genEpoch = 0;
    uint64_t session = 0;
    double lastSeen = 0.0;
    bool dead = false;
    uint32_t inflight = 0; // the GEN's open flows to this rank at its last ping
    std::string ident; // the GEN's routing identity at its last ping (KV_ROUND_TRIP_RETURN_PATH_CTX_GONE goes there)
};

struct CtxPeerEvent
{
    std::string instance;
    int rank;
    int reason; // kPeer*
};

struct CtxFlow
{
    std::string ident;
    uint64_t rid = 0;
    uint64_t flow = 0;
    std::vector<uint64_t> src;
    std::vector<uint64_t> size;
    std::vector<uint64_t> dst;
    bool credited = false; // the flow's one credit was sent
    bool landed = false;   // ... and the writer reported it (or fenced the flow, or the orphan timer retired it)
    bool inDoubt = false;  // the writer reported it in doubt: only the orphan timer retires it
    double tCredit = 0.0;
    bool cancelled = false;
    bool failed = false;
    bool fenced = false;
    bool unfenced = false;
    bool acked = false;
    bool final = false;
    int detail = kDetailOk;
    double tPlan = 0.0;
};

struct CtxGroup
{
    int expected = 1;
    bool aborted = false;           // the request was aborted: writers still missing are not waited for
    std::vector<std::string> flows; // flow keys
};

struct CtxEvent
{
    std::string ident;
    std::string payload;
};

struct CtxResult
{
    uint64_t rid;
    int status; // 1 DONE, 2 FAILED
    int detail;
};

class CtxEngine
{
public:
    CtxEngine(CtxConfig cfg, Zmq const& zmq)
        : mCfg(cfg)
        , mZmq(zmq)
    {
    }

    ~CtxEngine()
    {
        stop();
    }

    bool start(std::string const& bindEndpoint, std::string& err)
    {
        mZctx = mZmq.ctxNew();
        if (mZctx == nullptr)
        {
            err = "zmq_ctx_new failed";
            return false;
        }
        mSock = mZmq.socket(mZctx, kZmqRouter);
        int zero = 0;
        int one = 1;
        mZmq.setsockopt(mSock, kZmqLinger, &zero, sizeof(zero));
        mZmq.setsockopt(mSock, kZmqSndHwm, &zero, sizeof(zero));
        mZmq.setsockopt(mSock, kZmqRcvHwm, &zero, sizeof(zero));
        mZmq.setsockopt(mSock, kZmqRouterMandatory, &one, sizeof(one));
        if (mZmq.bind(mSock, bindEndpoint.c_str()) != 0)
        {
            err = "zmq_bind failed for " + bindEndpoint;
            return false;
        }
        char buf[256];
        size_t len = sizeof(buf);
        mZmq.getsockopt(mSock, kZmqLastEndpoint, buf, &len);
        mEndpoint.assign(buf, len > 0 && buf[len - 1] == '\0' ? len - 1 : len);
        mPlanThread = std::thread([this]() { planLoop(); });
        mThread = std::thread(
            [this]()
            {
                try
                {
                    run();
                }
                catch (std::exception const& x)
                {
                    abandon(x.what());
                }
                catch (...)
                {
                    abandon("unknown exception");
                }
            });
        return true;
    }

    void stop()
    {
        if (mPlanThread.joinable())
        {
            {
                std::lock_guard<std::mutex> g(mPlanMu);
                mPlanStop = true;
            }
            mPlanCv.notify_all();
            mPlanThread.join();
        }
        if (mThread.joinable())
        {
            mStop.store(true);
            mEventCv.notify_all();
            mThread.join();
        }
        if (mSock != nullptr)
        {
            mZmq.close(mSock);
            mSock = nullptr;
        }
        if (mZctx != nullptr)
        {
            mZmq.ctxTerm(mZctx);
            mZctx = nullptr;
        }
    }

    std::string const& endpoint() const
    {
        return mEndpoint;
    }

    // 1: event copied out; 0: timeout; < 0: -(bytes needed) when a buffer is too small (event kept).
    int nextEvent(
        int timeoutMs, char* ident, size_t identCap, size_t* identLen, char* payload, size_t cap, size_t* payloadLen)
    {
        std::unique_lock<std::mutex> lk(mMu);
        mEventCv.wait_for(lk, std::chrono::milliseconds(timeoutMs),
            [&] { return !mEvents.empty() || !mPeerEvents.empty() || mStop.load() || mWake; });
        mWake = false;
        if (mEvents.empty())
        {
            return 0;
        }
        CtxEvent& e = mEvents.front();
        if (e.ident.size() > identCap || e.payload.size() > cap)
        {
            return -static_cast<int>(std::max(e.ident.size(), e.payload.size()));
        }
        std::memcpy(ident, e.ident.data(), e.ident.size());
        *identLen = e.ident.size();
        std::memcpy(payload, e.payload.data(), e.payload.size());
        *payloadLen = e.payload.size();
        mEvents.pop_front();
        return 1;
    }

    // Copies the fragment pairs and returns at once; the planner thread builds the plan and enqueues it, or
    // answers DROPPED for an invalid map.
    void planAsync(std::string const& ident, uint64_t rid, uint64_t flow, int ctxRank, int expected, bool checkDst,
        size_t n, uint64_t const* src, uint64_t const* dst, uint64_t const* size)
    {
        PlanJob j;
        j.ident = ident;
        j.rid = rid;
        j.flow = flow;
        j.ctxRank = ctxRank;
        j.expected = expected;
        j.checkDst = checkDst;
        j.src.assign(src, src + n);
        j.dst.assign(dst, dst + n);
        j.size.assign(size, size + n);
        {
            std::lock_guard<std::mutex> g(mMu);
            if (mFailed)
            {
                return; // nothing is granted any more; Python gives the destination back
            }
            mInflightRids.insert(rid);
            mPlanning[rid]++;
        }
        {
            std::lock_guard<std::mutex> g(mPlanMu);
            mPlanQ.push_back(std::move(j));
        }
        mPlanCv.notify_one();
    }

    void answer(std::string const& ident, uint64_t rid, uint64_t flow, int ctxRank, int answer)
    {
        Cmd c;
        c.kind = Cmd::kAnswer;
        c.ident = ident;
        c.rid = rid;
        c.flow = flow;
        c.ctxRank = ctxRank;
        c.answer = answer;
        std::lock_guard<std::mutex> g(mMu);
        mCmds.push_back(std::move(c));
    }

    //! A flow that gets no plan: answer DROPPED to its writer and count it as a failed flow of its request, so the
    //! request is reported FAILED (with its destination) once its other flows are final.
    void planFail(std::string const& ident, uint64_t rid, uint64_t flow, int ctxRank, int expected)
    {
        Cmd c;
        c.kind = Cmd::kPlanFail;
        c.ident = ident;
        c.rid = rid;
        c.flow = flow;
        c.ctxRank = ctxRank;
        c.expected = expected;
        c.answer = kAnswerDropped;
        std::lock_guard<std::mutex> g(mMu);
        mCmds.push_back(std::move(c));
    }

    void wake()
    {
        std::lock_guard<std::mutex> g(mMu);
        mWake = true;
        mEventCv.notify_all();
    }

    void abortRid(uint64_t rid)
    {
        Cmd c;
        c.kind = Cmd::kAbort;
        c.rid = rid;
        std::lock_guard<std::mutex> g(mMu);
        mCmds.push_back(std::move(c));
    }

    //! Graceful exit: every GEN session is told this CTX process is leaving (once), so that it drops the
    //! returns it has not copied yet.
    void announceGone()
    {
        Cmd c;
        c.kind = Cmd::kGone;
        std::lock_guard<std::mutex> g(mMu);
        mCmds.push_back(std::move(c));
    }

    bool inflight(uint64_t rid)
    {
        std::lock_guard<std::mutex> g(mMu);
        return mInflightRids.count(rid) > 0;
    }

    //! False once the engine thread stopped after a thrown error; the reason is the last error.
    bool alive()
    {
        std::lock_guard<std::mutex> g(mMu);
        return !mFailed;
    }

    int poll(uint64_t* rids, int32_t* status, int32_t* detail, int maxN)
    {
        std::lock_guard<std::mutex> g(mMu);
        int n = 0;
        while (n < maxN && !mResults.empty())
        {
            rids[n] = mResults.front().rid;
            status[n] = mResults.front().status;
            detail[n] = mResults.front().detail;
            mResults.pop_front();
            ++n;
        }
        return n;
    }

    //! One GEN session event (dropped GEN rank): 1 copied out, 0 none, < 0 -(bytes needed) (event kept).
    int nextPeerEvent(char* instance, size_t cap, size_t* len, int32_t* rank, int32_t* reason)
    {
        std::lock_guard<std::mutex> g(mMu);
        if (mPeerEvents.empty())
        {
            return 0;
        }
        CtxPeerEvent const& e = mPeerEvents.front();
        if (e.instance.size() > cap)
        {
            return -static_cast<int>(e.instance.size());
        }
        std::memcpy(instance, e.instance.data(), e.instance.size());
        *len = e.instance.size();
        *rank = e.rank;
        *reason = e.reason;
        mPeerEvents.pop_front();
        return 1;
    }

    // stats layout (doubles): flows, groups_done, groups_failed, credits, orphans, events_pending, plans,
    // plan_invalid, in_doubt, failed, held_after_failure, gen_sessions, sessions_dropped, stale_epoch,
    // gen_inflight_max, late_plans, gen_gone, exit_live_flows, aborted_plans
    int stats(double* out, int maxN)
    {
        std::lock_guard<std::mutex> g(mMu);
        double v[] = {static_cast<double>(mStat.flows), static_cast<double>(mStat.groupsDone),
            static_cast<double>(mStat.groupsFailed), static_cast<double>(mStat.credits),
            static_cast<double>(mStat.orphans), static_cast<double>(mEvents.size()), static_cast<double>(mStat.plans),
            static_cast<double>(mStat.planInvalid), static_cast<double>(mStat.inDoubt), mFailed ? 1.0 : 0.0,
            static_cast<double>(mStat.heldAfterFailure), static_cast<double>(mStat.sessions),
            static_cast<double>(mStat.sessionsDropped), static_cast<double>(mStat.staleEpoch),
            static_cast<double>(mStat.genInflightMax), static_cast<double>(mStat.latePlans),
            static_cast<double>(mStat.genGone), static_cast<double>(mStat.exitLiveFlows),
            static_cast<double>(mStat.abortedPlans)};
        int n = std::min<int>(maxN, static_cast<int>(sizeof(v) / sizeof(v[0])));
        std::memcpy(out, v, sizeof(double) * static_cast<size_t>(n));
        return n;
    }

    // kind 0: plan -> group DONE (us)
    int samples(int kind, double* out, int maxN)
    {
        std::lock_guard<std::mutex> g(mMu);
        int n = 0;
        if (kind != 0)
        {
            return 0;
        }
        for (auto it = mLatPlanDone.v.rbegin(); it != mLatPlanDone.v.rend() && n < maxN; ++it)
        {
            out[n++] = *it;
        }
        return n;
    }

private:
    struct Cmd
    {
        enum Kind
        {
            kPlan,
            kAnswer,
            kAbort,
            kPlanFail,
            kGone
        } kind;

        std::string ident;
        uint64_t rid = 0;
        uint64_t flow = 0;
        int ctxRank = 0;
        int expected = 1;
        int answer = 0;
        std::vector<uint64_t> src, size, dst;
    };

    struct PlanJob
    {
        std::string ident;
        uint64_t rid = 0;
        uint64_t flow = 0;
        int ctxRank = 0;
        int expected = 1;
        bool checkDst = false;
        std::vector<uint64_t> src, dst, size;
    };

    //! Enqueues a built plan for the engine thread (planner thread).
    void plan(PlanJob const& j, FlowPlan&& pl)
    {
        Cmd c;
        c.kind = Cmd::kPlan;
        c.ident = j.ident;
        c.rid = j.rid;
        c.flow = j.flow;
        c.ctxRank = j.ctxRank;
        c.expected = j.expected;
        c.src = std::move(pl.runSrc);
        c.size = std::move(pl.runSize);
        c.dst = std::move(pl.runDst);
        std::lock_guard<std::mutex> g(mMu);
        mCmds.push_back(std::move(c));
    }

    void planLoop()
    {
        while (true)
        {
            PlanJob j;
            {
                std::unique_lock<std::mutex> lk(mPlanMu);
                mPlanCv.wait(lk, [&] { return mPlanStop || !mPlanQ.empty(); });
                if (mPlanQ.empty())
                {
                    return;
                }
                j = std::move(mPlanQ.front());
                mPlanQ.pop_front();
            }
            while (plansHeld())
            {
                {
                    std::lock_guard<std::mutex> lk(mPlanMu);
                    if (mPlanStop)
                    {
                        break;
                    }
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            FlowPlan pl;
            bool ok = false;
            try
            {
                ok = buildPlan(j.checkDst, j.src.size(), j.src.data(), j.dst.data(), j.size.data(), pl);
                if (ok)
                {
                    plan(j, std::move(pl));
                }
                else
                {
                    planFail(j.ident, j.rid, j.flow, j.ctxRank, j.expected);
                }
            }
            catch (std::exception const& x)
            {
                // No plan is enqueued (plan() builds the command before it enqueues): the flow fails like an
                // invalid map.
                setLastError(std::string("CTX planner: ") + x.what());
                ok = false;
                try
                {
                    planFail(j.ident, j.rid, j.flow, j.ctxRank, j.expected);
                }
                catch (...)
                {
                    // Out of memory twice: the flow's writer times out on its own deadline.
                }
            }
            std::lock_guard<std::mutex> g(mMu);
            if (ok)
            {
                mStat.plans++;
            }
            else
            {
                mStat.planInvalid++;
            }
            if (--mPlanning[j.rid] <= 0)
            {
                mPlanning.erase(j.rid);
            }
        }
    }

    static std::string flowKey(std::string const& ident, uint64_t flow)
    {
        std::string k = ident;
        k.push_back('\0');
        k.append(reinterpret_cast<char const*>(&flow), sizeof(flow));
        return k;
    }

    void sendTo(std::string const& ident, std::string const& type, std::string const& payload)
    {
        mZmq.sendFrames(mSock, {&ident, &type, &payload});
    }

    void sendAck(CtxFlow& f, int answer)
    {
        if (f.acked)
        {
            return;
        }
        Writer w;
        w.put<uint8_t>(kWireVersion)
            .put<uint64_t>(mCfg.epoch)
            .put<uint64_t>(f.rid)
            .put<uint64_t>(f.flow)
            .put<uint8_t>(static_cast<uint8_t>(answer));
        sendTo(f.ident, kMsgAck, w.s);
        f.acked = true;
    }

    void sendCancel(CtxFlow& f)
    {
        Writer w;
        w.put<uint8_t>(kWireVersion).put<uint64_t>(mCfg.epoch).put<uint64_t>(f.rid).put<uint64_t>(f.flow);
        sendTo(f.ident, kMsgCancel, w.s);
    }

    void drainCommands()
    {
        std::deque<Cmd> cmds;
        {
            std::lock_guard<std::mutex> g(mMu);
            cmds.swap(mCmds);
        }
        double now = nowS();
        for (auto& c : cmds)
        {
            bool isPlan = c.kind == Cmd::kPlan || c.kind == Cmd::kPlanFail;
            bool late = isPlan && mFinalized.count(c.rid) > 0;
            bool abortedRid = isPlan && !late && mAborted.count(c.rid) > 0;
            if (late)
            {
                // The request was already reported, so its destination may be in use again: this writer gets
                // DROPPED and nothing is granted. The destination the plan came with is reported back at once
                // (FAILED, detail plan): no writer was ever granted it.
                c.kind = Cmd::kAnswer;
                c.answer = kAnswerDropped;
                std::lock_guard<std::mutex> g(mMu);
                mStat.latePlans++;
                mResults.push_back({c.rid, 2, kDetailPlan});
            }
            else if (abortedRid && c.kind == Cmd::kPlan)
            {
                // The request was aborted before this writer's plan reached the engine thread: nothing is
                // granted, and the flow joins its group as failed, so the group reports at once.
                c.kind = Cmd::kPlanFail;
                c.answer = kAnswerDropped;
                std::lock_guard<std::mutex> g(mMu);
                mStat.abortedPlans++;
            }
            if (c.kind == Cmd::kAnswer || c.kind == Cmd::kPlanFail)
            {
                Writer w;
                w.put<uint8_t>(kWireVersion)
                    .put<uint64_t>(mCfg.epoch)
                    .put<uint64_t>(c.rid)
                    .put<uint64_t>(c.flow)
                    .put<int32_t>(c.ctxRank)
                    .put<uint8_t>(1)
                    .put<uint8_t>(static_cast<uint8_t>(c.answer))
                    .put<uint8_t>(0)
                    .put<uint32_t>(0);
                sendTo(c.ident, kMsgGrant, w.s);
                if (c.kind == Cmd::kPlanFail && !late)
                {
                    std::string k = flowKey(c.ident, c.flow);
                    if (mFlows.count(k) == 0)
                    {
                        // Final and failed at once: nothing of it was granted, so no writer can store for it.
                        CtxFlow f;
                        f.ident = c.ident;
                        f.rid = c.rid;
                        f.flow = c.flow;
                        f.failed = true;
                        f.acked = true;
                        f.final = true;
                        f.detail = abortedRid ? kDetailAborted : kDetailPlan;
                        f.tPlan = now;
                        CtxGroup& grp = mGroups[c.rid];
                        grp.expected = std::max(grp.expected, std::max(1, c.expected));
                        grp.aborted = grp.aborted || abortedRid;
                        grp.flows.push_back(k);
                        mFlows.emplace(k, std::move(f));
                    }
                }
                continue;
            }
            if (c.kind == Cmd::kGone)
            {
                sendCtxGone();
                continue;
            }
            if (c.kind == Cmd::kAbort)
            {
                noteAborted(c.rid);
                auto git = mGroups.find(c.rid);
                if (git == mGroups.end())
                {
                    continue;
                }
                // A writer that has not planned yet never will be waited for: the group finalizes once its
                // present flows are final (and no plan of it is still being built).
                git->second.aborted = true;
                for (auto const& k : git->second.flows)
                {
                    auto fit = mFlows.find(k);
                    if (fit != mFlows.end() && !fit->second.final && !fit->second.cancelled)
                    {
                        fit->second.cancelled = true;
                        fit->second.detail = kDetailAborted;
                        sendCancel(fit->second);
                    }
                }
                continue;
            }
            std::string k = flowKey(c.ident, c.flow);
            if (mFlows.count(k) > 0)
            {
                continue; // a duplicate plan of a flow already served
            }
            CtxFlow f;
            f.ident = c.ident;
            f.rid = c.rid;
            f.flow = c.flow;
            f.src = std::move(c.src);
            f.size = std::move(c.size);
            f.dst = std::move(c.dst);
            f.tPlan = now;
            Writer w;
            w.put<uint8_t>(kWireVersion)
                .put<uint64_t>(mCfg.epoch)
                .put<uint64_t>(f.rid)
                .put<uint64_t>(f.flow)
                .put<int32_t>(c.ctxRank)
                .put<uint8_t>(0)
                .put<uint8_t>(0)
                .put<uint8_t>(kModeDirect)
                .put<uint32_t>(static_cast<uint32_t>(f.src.size()));
            w.putArray(f.src.data(), f.src.size());
            w.putArray(f.size.data(), f.size.size());
            w.putArray(f.dst.data(), f.dst.size());
            sendTo(f.ident, kMsgGrant, w.s);
            CtxGroup& grp = mGroups[c.rid];
            grp.expected = std::max(1, c.expected);
            grp.flows.push_back(k);
            mOrder.push_back(k);
            mFlows.emplace(k, std::move(f));
            std::lock_guard<std::mutex> g(mMu);
            mStat.flows++;
        }
    }

    // Sends each newly planned flow its one credit (every run), in plan order.
    void issueCredits()
    {
        double now = nowS();
        while (!mOrder.empty())
        {
            auto it = mFlows.find(mOrder.front());
            mOrder.pop_front();
            if (it == mFlows.end())
            {
                continue;
            }
            CtxFlow& f = it->second;
            if (f.cancelled || f.failed || f.final || f.credited)
            {
                continue;
            }
            f.credited = true;
            f.tCredit = now;
            if (f.src.empty())
            {
                f.landed = true; // nothing to copy
                continue;
            }
            Writer w;
            w.put<uint8_t>(kWireVersion)
                .put<uint64_t>(mCfg.epoch)
                .put<uint64_t>(f.rid)
                .put<uint64_t>(f.flow)
                .put<uint32_t>(0) // seq
                .put<uint32_t>(0)
                .put<uint32_t>(static_cast<uint32_t>(f.src.size()))
                .put<uint64_t>(0); // destination base (unused: every run carries its own destination)
            sendTo(f.ident, kMsgCredit, w.s);
            std::lock_guard<std::mutex> g(mMu);
            mStat.credits++;
        }
    }

    void onChunkDone(std::string const& ident, std::string const& payload)
    {
        Reader r(payload);
        uint8_t ver = r.get<uint8_t>();
        uint64_t epoch = r.get<uint64_t>();
        uint64_t rid = r.get<uint64_t>();
        uint64_t flow = r.get<uint64_t>();
        uint32_t seq = r.get<uint32_t>();
        uint8_t status = r.get<uint8_t>();
        auto it = mFlows.find(flowKey(ident, flow));
        if (!r.ok || ver != kWireVersion || it == mFlows.end() || it->second.rid != rid || !ownEpoch(epoch))
        {
            return;
        }
        CtxFlow& f = it->second;
        if (seq != 0 || !f.credited || f.landed || f.inDoubt)
        {
            return;
        }
        if (status == kChunkInDoubt)
        {
            // Some copies of the credit may still land: it stays unlanded, so its destination is reported only by
            // the orphan timer (detail unfenced), after the lifetime bound.
            f.inDoubt = true;
            f.failed = true;
            f.detail = kDetailCopyFailed;
            std::lock_guard<std::mutex> g(mMu);
            mStat.inDoubt++;
            return;
        }
        f.landed = true;
        if (status != kChunkOk)
        {
            f.failed = true;
            f.detail = kDetailCopyFailed;
        }
    }

    void onFence(std::string const& ident, std::string const& payload)
    {
        Reader r(payload);
        uint8_t ver = r.get<uint8_t>();
        uint64_t epoch = r.get<uint64_t>();
        uint64_t rid = r.get<uint64_t>();
        uint64_t flow = r.get<uint64_t>();
        auto it = mFlows.find(flowKey(ident, flow));
        if (!r.ok || ver != kWireVersion || it == mFlows.end() || it->second.rid != rid || !ownEpoch(epoch))
        {
            return;
        }
        CtxFlow& f = it->second;
        f.fenced = true;
        if (!f.cancelled)
        {
            f.cancelled = true;
            f.detail = kDetailAborted;
        }
        if (f.credited && !f.inDoubt)
        {
            f.landed = true; // nothing the GEN issued can still land
        }
    }

    //! Whether a message names this CTX process's epoch (counted when not: it was meant for another process).
    bool ownEpoch(uint64_t epoch)
    {
        if (epoch == mCfg.epoch)
        {
            return true;
        }
        std::lock_guard<std::mutex> g(mMu);
        mStat.staleEpoch++;
        return false;
    }

    void dropSession(std::pair<std::string, int> const& key, int reason)
    {
        std::lock_guard<std::mutex> g(mMu);
        mStat.sessionsDropped++;
        mPeerEvents.push_back({key.first, key.second, reason});
        mEventCv.notify_all();
    }

    //! A GEN rank's heartbeat. A new epoch or a new session of a known GEN rank drops everything of the old
    //! session; a session this CTX declared dead stays dead (its pings are answered with the session ended).
    void onPing(std::string const& ident, std::string const& payload)
    {
        Reader r(payload);
        uint8_t ver = r.get<uint8_t>();
        uint64_t genEpoch = r.get<uint64_t>();
        uint64_t session = r.get<uint64_t>();
        r.get<uint64_t>(); // the CTX epoch the GEN imported: it compares the PONG's epoch itself
        uint32_t inflight = r.get<uint32_t>();
        int32_t rank = r.get<int32_t>();
        std::string instance = r.getString();
        if (!r.ok || ver != kWireVersion)
        {
            return;
        }
        auto key = std::make_pair(instance, static_cast<int>(rank));
        double now = nowS();
        if (mEndedSessions.count(session) > 0)
        {
            // A session replaced by a newer one of the same GEN rank: it stays ended (two processes that claim
            // one rank never take turns).
            replyPong(ident, session, true);
            return;
        }
        auto it = mSessions.find(key);
        if (it != mSessions.end() && (it->second.genEpoch != genEpoch || it->second.session != session))
        {
            if (!it->second.dead)
            {
                dropSession(key, it->second.genEpoch != genEpoch ? kPeerRestart : kPeerSession);
            }
            endSession(it->second.session);
            mSessions.erase(it);
            it = mSessions.end();
        }
        if (it == mSessions.end())
        {
            GenSession gs;
            gs.genEpoch = genEpoch;
            gs.session = session;
            it = mSessions.emplace(key, gs).first;
            std::lock_guard<std::mutex> g(mMu);
            mStat.sessions++;
        }
        GenSession& gs = it->second;
        gs.ident = ident;
        if (!gs.dead)
        {
            gs.lastSeen = now;
            gs.inflight = inflight;
            std::lock_guard<std::mutex> g(mMu);
            mStat.genInflightMax = std::max<uint64_t>(mStat.genInflightMax, inflight);
        }
        replyPong(ident, session, gs.dead);
    }

    void replyPong(std::string const& ident, uint64_t session, bool ended)
    {
        if (messageDropped(kDropPong))
        {
            return;
        }
        Writer w;
        w.put<uint8_t>(kWireVersion)
            .put<uint64_t>(mCfg.epoch)
            .put<uint64_t>(session)
            .put<uint8_t>(ended ? kPongSessionEnded : 0);
        sendTo(ident, kMsgPong, w.s);
    }

    //! A GEN rank said it is leaving: its session is dropped (reason gone) and stays ended.
    void onGenGone(std::string const& payload)
    {
        Reader r(payload);
        uint8_t ver = r.get<uint8_t>();
        uint64_t genEpoch = r.get<uint64_t>();
        uint64_t session = r.get<uint64_t>();
        int32_t rank = r.get<int32_t>();
        std::string instance = r.getString();
        if (!r.ok || ver != kWireVersion)
        {
            return;
        }
        auto key = std::make_pair(instance, static_cast<int>(rank));
        auto it = mSessions.find(key);
        if (it == mSessions.end() || it->second.genEpoch != genEpoch || it->second.session != session)
        {
            return;
        }
        if (!it->second.dead)
        {
            it->second.dead = true;
            dropSession(key, kPeerGone);
        }
        endSession(session);
        std::lock_guard<std::mutex> g(mMu);
        mStat.genGone++;
    }

    void sendCtxGone()
    {
        if (mGoneSent)
        {
            return;
        }
        mGoneSent = true;
        for (auto const& kv : mSessions)
        {
            if (kv.second.dead || kv.second.ident.empty() || messageDropped(kDropCtxGone))
            {
                continue;
            }
            Writer w;
            w.put<uint8_t>(kWireVersion).put<uint64_t>(mCfg.epoch);
            sendTo(kv.second.ident, kMsgCtxGone, w.s);
        }
    }

    //! Remembers a replaced session as ended (bounded: the oldest are forgotten first).
    void endSession(uint64_t session)
    {
        if (mEndedSessions.insert(session).second)
        {
            mEndedOrder.push_back(session);
            while (mEndedOrder.size() > 4096)
            {
                mEndedSessions.erase(mEndedOrder.front());
                mEndedOrder.pop_front();
            }
        }
    }

    //! A GEN session silent for the dead period is dead (once).
    void checkSessions()
    {
        double now = nowS();
        for (auto& kv : mSessions)
        {
            if (!kv.second.dead && now - kv.second.lastSeen > mCfg.peerDeadS)
            {
                kv.second.dead = true;
                dropSession(kv.first, kPeerSilent);
            }
        }
    }

    // Retires credits (orphan timer included) and finalizes flows and groups.
    void progress()
    {
        double now = nowS();
        for (auto& kv : mFlows)
        {
            CtxFlow& f = kv.second;
            if (f.final)
            {
                continue;
            }
            if (f.credited && !f.landed && now - f.tCredit > mCfg.orphanS)
            {
                // A writer that never reported, or reported in doubt: the destination is reported unfenced.
                f.landed = true;
                f.unfenced = true;
                f.failed = true;
                f.detail = kDetailUnfenced;
                std::lock_guard<std::mutex> g(mMu);
                mStat.orphans++;
            }
            bool open = f.credited && !f.landed;
            if (!f.cancelled && !f.failed && f.credited && f.landed)
            {
                f.final = true;
                sendAck(f, kAnswerDone);
                continue;
            }
            if ((f.cancelled || f.failed) && !open)
            {
                // The credit is retired (CHUNK_DONE, fence or orphan timer) or was never sent: no GEN copy can land.
                f.final = true;
                sendAck(f, kAnswerDropped);
            }
        }
        finalizeGroups(now);
    }

    void finalizeGroups(double now)
    {
        std::set<uint64_t> live;
        std::set<uint64_t> planning; // rids with a plan still being built or queued: their group waits for it
        {
            std::lock_guard<std::mutex> lk(mMu);
            for (auto const& c : mCmds)
            {
                if (c.kind == Cmd::kPlan || c.kind == Cmd::kPlanFail)
                {
                    planning.insert(c.rid);
                }
            }
            for (auto const& kv : mPlanning)
            {
                planning.insert(kv.first);
            }
        }
        for (auto git = mGroups.begin(); git != mGroups.end();)
        {
            CtxGroup& g = git->second;
            if (planning.count(git->first) > 0)
            {
                // A writer of the request is being planned: reporting now would hand its destination back
                // while that writer may still be granted it.
                live.insert(git->first);
                ++git;
                continue;
            }
            int nFinal = 0;
            bool anyFailed = false;
            bool anyUnfenced = false;
            int detail = kDetailOk;
            for (auto const& k : g.flows)
            {
                auto it = mFlows.find(k);
                if (it == mFlows.end())
                {
                    continue;
                }
                if (it->second.final)
                {
                    ++nFinal;
                }
                if (it->second.failed || it->second.cancelled)
                {
                    anyFailed = true;
                    anyUnfenced = anyUnfenced || it->second.unfenced;
                    detail = std::max(detail, it->second.detail);
                }
            }
            if (anyUnfenced)
            {
                // The orphan timer retired a flow: the report says so, whatever a sibling flow reported.
                detail = kDetailUnfenced;
            }
            if (g.aborted && !anyFailed)
            {
                anyFailed = true;
                detail = std::max(detail, kDetailAborted);
            }
            bool allPresentFinal = nFinal == static_cast<int>(g.flows.size());
            if (allPresentFinal && (nFinal >= g.expected || anyFailed))
            {
                noteFinalized(git->first);
                double tPlan = 0.0;
                for (auto const& k : g.flows)
                {
                    auto it = mFlows.find(k);
                    if (it != mFlows.end())
                    {
                        tPlan = tPlan == 0.0 ? it->second.tPlan : std::min(tPlan, it->second.tPlan);
                        mFlows.erase(it);
                    }
                }
                std::lock_guard<std::mutex> lk(mMu);
                mResults.push_back({git->first, anyFailed ? 2 : 1, anyFailed ? detail : kDetailOk});
                if (anyFailed)
                {
                    mStat.groupsFailed++;
                }
                else
                {
                    mStat.groupsDone++;
                    mLatPlanDone.add((now - tPlan) * 1e6);
                }
                git = mGroups.erase(git);
                continue;
            }
            live.insert(git->first);
            ++git;
        }
        std::lock_guard<std::mutex> lk(mMu);
        // A rid planned by Python but not yet seen by the engine thread stays in flight.
        for (auto const& c : mCmds)
        {
            if (c.kind == Cmd::kPlan)
            {
                live.insert(c.rid);
            }
        }
        for (auto const& kv : mPlanning)
        {
            live.insert(kv.first);
        }
        mInflightRids.swap(live);
    }

    //! An aborted request: a plan of it that reaches the engine thread later is not granted (bounded memory,
    //! oldest forgotten first).
    void noteAborted(uint64_t rid)
    {
        if (mAborted.insert(rid).second)
        {
            mAbortedOrder.push_back(rid);
            while (mAbortedOrder.size() > 65536)
            {
                mAborted.erase(mAbortedOrder.front());
                mAbortedOrder.pop_front();
            }
        }
    }

    //! A reported request: a later plan of it is refused (bounded memory, oldest forgotten first).
    void noteFinalized(uint64_t rid)
    {
        if (mFinalized.insert(rid).second)
        {
            mFinalizedOrder.push_back(rid);
            while (mFinalizedOrder.size() > 65536)
            {
                mFinalized.erase(mFinalizedOrder.front());
                mFinalizedOrder.pop_front();
            }
        }
    }

    void run()
    {
        std::vector<std::string> frames;
        while (!mStop.load())
        {
            faultPoint(kFaultCtxRun);
            drainCommands();
            issueCredits();
            ZmqPollItem item{mSock, 0, kZmqPollIn, 0};
            int rc = mZmq.poll(&item, 1, mCfg.idleMs);
            if (rc > 0 && (item.revents & kZmqPollIn))
            {
                while (mZmq.recvAll(mSock, frames))
                {
                    if (frames.size() < 3)
                    {
                        continue;
                    }
                    std::string const& ident = frames[0];
                    std::string const& type = frames[1];
                    if (type == kMsgReady)
                    {
                        std::lock_guard<std::mutex> g(mMu);
                        mEvents.push_back({ident, frames[2]});
                        mEventCv.notify_all();
                    }
                    else if (type == kMsgChunkDone)
                    {
                        onChunkDone(ident, frames[2]);
                    }
                    else if (type == kMsgAbort)
                    {
                        onFence(ident, frames[2]);
                    }
                    else if (type == kMsgPing)
                    {
                        onPing(ident, frames[2]);
                    }
                    else if (type == kMsgGenGone)
                    {
                        onGenGone(frames[2]);
                    }
                }
            }
            checkSessions();
            progress();
        }
        exitDrain();
    }

    //! The engine thread's exit: every GEN session is told this process is leaving, every live flow is
    //! cancelled, and the flows with a credit out are waited for (their CHUNK_DONE / fences) for at most drainS;
    //! then the socket keeps what is queued for kExitLingerMs. ``exit_live_flows`` counts the flows still open.
    void exitDrain()
    {
        sendCtxGone();
        for (auto& kv : mFlows)
        {
            if (!kv.second.final && !kv.second.cancelled)
            {
                kv.second.cancelled = true;
                kv.second.detail = kDetailAborted;
                sendCancel(kv.second);
            }
        }
        auto open = [&]()
        {
            uint64_t n = 0;
            for (auto const& kv : mFlows)
            {
                n += !kv.second.final && kv.second.credited && !kv.second.landed ? 1 : 0;
            }
            return n;
        };
        std::vector<std::string> frames;
        double t0 = nowS();
        while (open() > 0 && nowS() - t0 < mCfg.drainS)
        {
            ZmqPollItem item{mSock, 0, kZmqPollIn, 0};
            int rc = mZmq.poll(&item, 1, mCfg.idleMs);
            if (rc > 0 && (item.revents & kZmqPollIn))
            {
                while (mZmq.recvAll(mSock, frames))
                {
                    if (frames.size() < 3)
                    {
                        continue;
                    }
                    if (frames[1] == kMsgChunkDone)
                    {
                        onChunkDone(frames[0], frames[2]);
                    }
                    else if (frames[1] == kMsgAbort)
                    {
                        onFence(frames[0], frames[2]);
                    }
                }
            }
            progress();
        }
        uint64_t left = open();
        if (mSock != nullptr)
        {
            int linger = kExitLingerMs;
            mZmq.setsockopt(mSock, kZmqLinger, &linger, sizeof(linger));
        }
        std::lock_guard<std::mutex> g(mMu);
        mStat.exitLiveFlows = left;
    }

    //! The engine thread threw. Requests none of whose flows has a credit a writer may still store for (nothing
    //! granted, or every credit landed) are reported FAILED (detail engine), so their destinations go back; the
    //! others stay held. Live flows are cancelled. Never throws.
    void abandon(std::string const& reason) noexcept
    {
        try
        {
            {
                std::lock_guard<std::mutex> g(mMu);
                mFailed = true;
            }
            setLastError("CTX engine thread: " + reason);
            std::set<uint64_t> held;
            for (auto& kv : mGroups)
            {
                bool quiet = true;
                for (auto const& k : kv.second.flows)
                {
                    auto it = mFlows.find(k);
                    if (it == mFlows.end())
                    {
                        continue;
                    }
                    CtxFlow& f = it->second;
                    if (f.credited && !f.landed)
                    {
                        quiet = false;
                    }
                    if (!f.final)
                    {
                        sendCancel(f);
                    }
                }
                if (!quiet)
                {
                    held.insert(kv.first);
                }
            }
            std::lock_guard<std::mutex> g(mMu);
            for (auto const& kv : mGroups)
            {
                if (held.count(kv.first) == 0)
                {
                    mResults.push_back({kv.first, 2, kDetailEngine});
                    mStat.groupsFailed++;
                }
            }
            mStat.heldAfterFailure = held.size();
            mCmds.clear();
            mInflightRids.swap(held);
            mEventCv.notify_all();
        }
        catch (...)
        {
            // Best effort: the destinations stay held.
        }
    }

    CtxConfig mCfg;
    Zmq const& mZmq;
    void* mZctx = nullptr;
    void* mSock = nullptr;
    std::string mEndpoint;
    std::thread mThread;
    std::atomic<bool> mStop{false};

    // engine thread only
    std::unordered_map<std::string, CtxFlow> mFlows;
    std::deque<std::string> mOrder;                              // planned flows whose credit is not sent yet
    std::map<uint64_t, CtxGroup> mGroups;
    std::map<std::pair<std::string, int>, GenSession> mSessions; // (GEN instance, rank) -> heartbeat session
    std::set<uint64_t> mEndedSessions;                           // replaced sessions: answered "ended"
    std::deque<uint64_t> mEndedOrder;
    std::set<uint64_t> mFinalized;                               // reported requests (no later plan of them is granted)
    std::deque<uint64_t> mFinalizedOrder;
    std::set<uint64_t> mAborted;                                 // aborted requests (no later plan of them is granted)
    std::deque<uint64_t> mAbortedOrder;

    // shared, under mMu
    std::mutex mMu;
    std::condition_variable mEventCv;
    std::deque<Cmd> mCmds;
    std::deque<CtxEvent> mEvents;
    std::deque<CtxPeerEvent> mPeerEvents;
    std::deque<CtxResult> mResults;
    std::set<uint64_t> mInflightRids;
    std::map<uint64_t, int> mPlanning;
    bool mWake = false;
    bool mFailed = false; // the engine thread stopped after a thrown error

    std::thread mPlanThread;
    std::mutex mPlanMu;
    std::condition_variable mPlanCv;
    std::deque<PlanJob> mPlanQ;
    bool mPlanStop = false;

    struct
    {
        uint64_t flows = 0;
        uint64_t groupsDone = 0;
        uint64_t groupsFailed = 0;
        uint64_t credits = 0;
        uint64_t orphans = 0;
        uint64_t plans = 0;
        uint64_t planInvalid = 0;
        uint64_t inDoubt = 0;
        uint64_t heldAfterFailure = 0;
        uint64_t sessions = 0;
        uint64_t sessionsDropped = 0;
        uint64_t staleEpoch = 0;
        uint64_t genInflightMax = 0;
        uint64_t latePlans = 0;
        uint64_t abortedPlans = 0;
        uint64_t genGone = 0;       // GEN ranks that said they are leaving
        uint64_t exitLiveFlows = 0; // flows with a credit still unreported when the exit wait ended
    } mStat;

    bool mGoneSent = false; // engine thread only

    Samples mLatPlanDone;
};

Zmq gZmq;
std::mutex gZmqMu;
bool gZmqLoaded = false;

bool ensureZmq(char const* path)
{
    std::lock_guard<std::mutex> g(gZmqMu);
    if (gZmqLoaded)
    {
        return true;
    }
    std::string err;
    if (!gZmq.load(path, err))
    {
        setLastError(err);
        return false;
    }
    gZmqLoaded = true;
    return true;
}

//! Runs one C ABI call: whatever it throws is reported through return_path_last_error and `onError` is returned.
template <typename R, typename F>
R guarded(char const* fn, R onError, F&& body) noexcept
{
    try
    {
        faultPoint(kFaultAbi);
        return body();
    }
    catch (std::exception const& e)
    {
        setLastError(std::string(fn) + ": " + e.what());
    }
    catch (...)
    {
        setLastError(std::string(fn) + ": unknown exception");
    }
    return onError;
}

//! A call without a result: 0, or -1 once it threw.
template <typename F>
int guardedCall(char const* fn, F&& body) noexcept
{
    return guarded(fn, -1,
        [&]()
        {
            body();
            return 0;
        });
}

} // namespace

// ============================================================================================================
// C ABI (ctypes). Every call returns quickly; none waits on the GPU or the network except the explicit waits.
// No call throws: a failure returns nullptr or -1 (0 for the queries) and return_path_last_error says why.
// ============================================================================================================

extern "C"
{

    int return_path_version() noexcept
    {
        return 5;
    }

    int return_path_with_cuda() noexcept
    {
#ifdef RETURN_PATH_WITH_CUDA
        return 1;
#else
        return 0;
#endif
    }

    int return_path_last_error(char* buf, size_t cap) noexcept
    {
        std::lock_guard<std::mutex> g(gErrMu);
        size_t n = std::min(cap > 0 ? cap - 1 : 0, gLastError.size());
        std::memcpy(buf, gLastError.data(), n);
        if (cap > 0)
        {
            buf[n] = '\0';
        }
        return static_cast<int>(n);
    }

    // ---- GEN ----

    void* return_path_gen_create(char const* zmqLib, int device, int ceBatch, int streamPriority, int pollUs,
        char const* instance, int rank, double heartbeatS, double peerDeadS, double windowS, double copyBoundS,
        double stopWaitS) noexcept
    {
        return guarded("return_path_gen_create", static_cast<void*>(nullptr),
            [&]() -> void*
            {
                if (!ensureZmq(zmqLib))
                {
                    return nullptr;
                }
                GenConfig cfg;
                cfg.device = device;
                cfg.ceBatch = ceBatch;
                cfg.streamPriority = streamPriority;
                cfg.pollUs = std::max(10, pollUs);
                cfg.instance = instance != nullptr ? instance : "";
                cfg.rank = rank;
                cfg.heartbeatS = heartbeatS;
                cfg.peerDeadS = peerDeadS;
                cfg.windowS = windowS;
                cfg.copyBoundS = copyBoundS;
                cfg.stopWaitS = stopWaitS;
                auto e = std::make_unique<GenEngine>(cfg, gZmq);
                std::string err;
                if (!e->start(err))
                {
                    setLastError(err);
                    return nullptr;
                }
                return e.release();
            });
    }

    // 1: the engine drained at its exit (Python may unmap the imported pools); 0: it did not (a copy may still
    // run: the imports stay mapped and the watchdog stays armed); -1 error.
    int return_path_gen_stop(void* h) noexcept
    {
        return guarded("return_path_gen_stop", -1, [&]() { return static_cast<GenEngine*>(h)->stop() ? 1 : 0; });
    }

    // An engine that did not drain is left alive on purpose (its watchdog still bounds the process).
    void return_path_gen_destroy(void* h) noexcept
    {
        guardedCall("return_path_gen_destroy",
            [&]()
            {
                auto* e = static_cast<GenEngine*>(h);
                if (e->stop())
                {
                    delete e;
                }
            });
    }

    // ctxEpoch: the epoch of the CTX process whose pools these ranges import (its info names it).
    int return_path_gen_add_peer(void* h, char const* endpoint, char const* identity, size_t identLen, size_t n,
        uint64_t const* remoteBase, uint64_t const* remoteSize, uint64_t const* localBase, uint64_t ctxEpoch) noexcept
    {
        return guarded("return_path_gen_add_peer", -1,
            [&]()
            {
                return static_cast<GenEngine*>(h)->addPeer(
                    endpoint, std::string(identity, identLen), n, remoteBase, remoteSize, localBase, ctxEpoch);
            });
    }

    int return_path_gen_retire_peer(void* h, int peer) noexcept
    {
        return guardedCall("return_path_gen_retire_peer", [&]() { static_cast<GenEngine*>(h)->retirePeer(peer); });
    }

    int return_path_gen_peer_events(void* h, int32_t* peers, int32_t* kinds, int32_t* reasons, int maxN) noexcept
    {
        return guarded("return_path_gen_peer_events", -1,
            [&]() { return static_cast<GenEngine*>(h)->peerEvents(peers, kinds, reasons, maxN); });
    }

    int return_path_gen_set_source_bounds(void* h, size_t n, uint64_t const* base, uint64_t const* size) noexcept
    {
        return guardedCall(
            "return_path_gen_set_source_bounds", [&]() { static_cast<GenEngine*>(h)->setSourceBounds(n, base, size); });
    }

    int return_path_gen_submit(void* h, uint64_t rid, int peer, uint64_t flow, char const* payload, size_t len) noexcept
    {
        return guardedCall(
            "return_path_gen_submit", [&]() { static_cast<GenEngine*>(h)->submit(rid, peer, flow, payload, len); });
    }

    int return_path_gen_abort(void* h, uint64_t rid) noexcept
    {
        return guardedCall("return_path_gen_abort", [&]() { static_cast<GenEngine*>(h)->abort(rid); });
    }

    int return_path_gen_inflight(void* h, uint64_t rid) noexcept
    {
        // A failed query answers "in flight": the caller then keeps the pages rather than reusing them.
        return guarded(
            "return_path_gen_inflight", 1, [&]() { return static_cast<GenEngine*>(h)->inflight(rid) ? 1 : 0; });
    }

    int return_path_gen_alive(void* h) noexcept
    {
        return guarded("return_path_gen_alive", 0, [&]() { return static_cast<GenEngine*>(h)->alive() ? 1 : 0; });
    }

    int return_path_gen_poll(void* h, uint64_t* rids, int32_t* peers, int32_t* answers, int maxN) noexcept
    {
        return guarded(
            "return_path_gen_poll", -1, [&]() { return static_cast<GenEngine*>(h)->poll(rids, peers, answers, maxN); });
    }

    int return_path_gen_wait(void* h, int timeoutMs) noexcept
    {
        return guarded("return_path_gen_wait", -1, [&]() { return static_cast<GenEngine*>(h)->wait(timeoutMs); });
    }

    int return_path_gen_wake(void* h) noexcept
    {
        return guardedCall("return_path_gen_wake", [&]() { static_cast<GenEngine*>(h)->wake(); });
    }

    int return_path_gen_stats(void* h, double* out, int maxN) noexcept
    {
        return guarded("return_path_gen_stats", -1, [&]() { return static_cast<GenEngine*>(h)->stats(out, maxN); });
    }

    int return_path_gen_samples(void* h, int kind, double* out, int maxN) noexcept
    {
        return guarded(
            "return_path_gen_samples", -1, [&]() { return static_cast<GenEngine*>(h)->samples(kind, out, maxN); });
    }

    uintptr_t return_path_gen_stream(void* h) noexcept
    {
        return guarded("return_path_gen_stream", static_cast<uintptr_t>(0),
            [&]() { return static_cast<GenEngine*>(h)->streamHandle(); });
    }

    // ---- CTX ----

    void* return_path_ctx_create(char const* zmqLib, char const* bindEndpoint, double orphanS, int pollUs,
        uint64_t epoch, double peerDeadS, double drainS) noexcept
    {
        return guarded("return_path_ctx_create", static_cast<void*>(nullptr),
            [&]() -> void*
            {
                if (!ensureZmq(zmqLib))
                {
                    return nullptr;
                }
                CtxConfig cfg;
                cfg.orphanS = orphanS;
                cfg.pollUs = std::max(10, pollUs);
                cfg.epoch = epoch;
                cfg.peerDeadS = peerDeadS;
                cfg.drainS = drainS;
                auto e = std::make_unique<CtxEngine>(cfg, gZmq);
                std::string err;
                if (!e->start(bindEndpoint, err))
                {
                    setLastError(err);
                    return nullptr;
                }
                return e.release();
            });
    }

    void return_path_ctx_destroy(void* h) noexcept
    {
        guardedCall("return_path_ctx_destroy", [&]() { delete static_cast<CtxEngine*>(h); });
    }

    int return_path_ctx_endpoint(void* h, char* buf, size_t cap) noexcept
    {
        return guarded("return_path_ctx_endpoint", -1,
            [&]()
            {
                std::string const& ep = static_cast<CtxEngine*>(h)->endpoint();
                size_t n = std::min(cap > 0 ? cap - 1 : 0, ep.size());
                std::memcpy(buf, ep.data(), n);
                if (cap > 0)
                {
                    buf[n] = '\0';
                }
                return static_cast<int>(n);
            });
    }

    int return_path_ctx_next_event(void* h, int timeoutMs, char* ident, size_t identCap, size_t* identLen,
        char* payload, size_t cap, size_t* payloadLen) noexcept
    {
        // 0 (no event) on a failure: an event is never lost to it, since nextEvent copies before it dequeues.
        return guarded("return_path_ctx_next_event", 0,
            [&]() {
                return static_cast<CtxEngine*>(h)->nextEvent(
                    timeoutMs, ident, identCap, identLen, payload, cap, payloadLen);
            });
    }

    // Hands the fragment pairs (GEN src, CTX dst, size) of one flow to the engine's planner thread; with checkDst
    // the plan also refuses overlapping destinations.
    int return_path_ctx_plan_async(void* h, char const* ident, size_t identLen, uint64_t rid, uint64_t flow,
        int ctxRank, int expected, int checkDst, size_t n, uint64_t const* src, uint64_t const* dst,
        uint64_t const* size) noexcept
    {
        return guardedCall("return_path_ctx_plan_async",
            [&]()
            {
                static_cast<CtxEngine*>(h)->planAsync(
                    std::string(ident, identLen), rid, flow, ctxRank, expected, checkDst != 0, n, src, dst, size);
            });
    }

    // One dropped GEN session: 1 copied out, 0 none, < 0 -(bytes needed for the instance name).
    int return_path_ctx_next_peer_event(
        void* h, char* instance, size_t cap, size_t* len, int32_t* rank, int32_t* reason) noexcept
    {
        return guarded("return_path_ctx_next_peer_event", 0,
            [&]() { return static_cast<CtxEngine*>(h)->nextPeerEvent(instance, cap, len, rank, reason); });
    }

    int return_path_ctx_plan_fail(
        void* h, char const* ident, size_t identLen, uint64_t rid, uint64_t flow, int ctxRank, int expected) noexcept
    {
        return guardedCall("return_path_ctx_plan_fail",
            [&]()
            { static_cast<CtxEngine*>(h)->planFail(std::string(ident, identLen), rid, flow, ctxRank, expected); });
    }

    int return_path_ctx_answer(
        void* h, char const* ident, size_t identLen, uint64_t rid, uint64_t flow, int ctxRank, int answer) noexcept
    {
        return guardedCall("return_path_ctx_answer",
            [&]() { static_cast<CtxEngine*>(h)->answer(std::string(ident, identLen), rid, flow, ctxRank, answer); });
    }

    int return_path_ctx_abort(void* h, uint64_t rid) noexcept
    {
        return guardedCall("return_path_ctx_abort", [&]() { static_cast<CtxEngine*>(h)->abortRid(rid); });
    }

    // Stops the engine (its exit drain runs first); its stats stay readable until return_path_ctx_destroy.
    int return_path_ctx_stop(void* h) noexcept
    {
        return guardedCall("return_path_ctx_stop", [&]() { static_cast<CtxEngine*>(h)->stop(); });
    }

    int return_path_ctx_announce_gone(void* h) noexcept
    {
        return guardedCall("return_path_ctx_announce_gone", [&]() { static_cast<CtxEngine*>(h)->announceGone(); });
    }

    int return_path_ctx_inflight(void* h, uint64_t rid) noexcept
    {
        // A failed query answers "in flight": the caller then keeps the destination rather than reusing it.
        return guarded(
            "return_path_ctx_inflight", 1, [&]() { return static_cast<CtxEngine*>(h)->inflight(rid) ? 1 : 0; });
    }

    int return_path_ctx_alive(void* h) noexcept
    {
        return guarded("return_path_ctx_alive", 0, [&]() { return static_cast<CtxEngine*>(h)->alive() ? 1 : 0; });
    }

    int return_path_ctx_poll(void* h, uint64_t* rids, int32_t* status, int32_t* detail, int maxN) noexcept
    {
        return guarded(
            "return_path_ctx_poll", -1, [&]() { return static_cast<CtxEngine*>(h)->poll(rids, status, detail, maxN); });
    }

    int return_path_ctx_wake(void* h) noexcept
    {
        return guardedCall("return_path_ctx_wake", [&]() { static_cast<CtxEngine*>(h)->wake(); });
    }

    int return_path_ctx_stats(void* h, double* out, int maxN) noexcept
    {
        return guarded("return_path_ctx_stats", -1, [&]() { return static_cast<CtxEngine*>(h)->stats(out, maxN); });
    }

    int return_path_ctx_samples(void* h, int kind, double* out, int maxN) noexcept
    {
        return guarded(
            "return_path_ctx_samples", -1, [&]() { return static_cast<CtxEngine*>(h)->samples(kind, out, maxN); });
    }

#ifdef RETURN_PATH_TESTING

    // ---- test hooks (host test build only) ----

    // kind: 0 reset every fault and counter, 1 fail the value-th batch call from now, 2 fail event records,
    // 3 fail stream waits, 4 fail event queries, 5 hold events recorded from now (0 releases them), 6 throw once
    // at place `value` (kFault*), 7 let the GEN fence flows with a credit in doubt, 8 drop the control messages of
    // mask `value` on send (kDrop*), 9 hold every plan the CTX planner takes (still pending) until cleared.
    int return_path_test_set_fault(int kind, int64_t value) noexcept
    {
        switch (kind)
        {
        case 0: gFault.reset(); return 0;
        case 1: gFault.failBatchAt = static_cast<int>(value); return 0;
        case 2: gFault.failRecord = static_cast<int>(value); return 0;
        case 3: gFault.failSync = static_cast<int>(value); return 0;
        case 4: gFault.queryError = static_cast<int>(value); return 0;
        case 5: gFault.holdEvents = static_cast<int>(value); return 0;
        case 6: gFault.throwAt = static_cast<int>(value); return 0;
        case 7: gFault.fenceInDoubt = static_cast<int>(value); return 0;
        case 8: gFault.dropMessages = static_cast<int>(value); return 0;
        case 9: gFault.holdPlans = static_cast<int>(value); return 0;
        default: return -1;
        }
    }

    // kind: 1 batch calls, 2 event records, 3 stream waits, 4 fences the GEN sent.
    int64_t return_path_test_counter(int kind) noexcept
    {
        switch (kind)
        {
        case 1: return static_cast<int64_t>(gFault.batchCalls.load());
        case 2: return static_cast<int64_t>(gFault.recordCalls.load());
        case 3: return static_cast<int64_t>(gFault.syncCalls.load());
        case 4: return static_cast<int64_t>(gFault.fencesSent.load());
        default: return -1;
        }
    }

#endif // RETURN_PATH_TESTING

} // extern "C"
