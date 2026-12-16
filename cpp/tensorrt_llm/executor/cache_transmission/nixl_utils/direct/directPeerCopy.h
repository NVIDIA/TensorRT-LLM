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

#pragma once

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/directPeerCopyStats.h"
#include "tensorrt_llm/executor/transferAgent.h"

#include <chrono>
#include <memory>
#include <string>

namespace tensorrt_llm::executor::kv_cache::direct
{

//! Marks one NIXL remote load of the agent while it lives (see DirectPeerCopy::remoteLoadScope()).
class RemoteLoadScope
{
public:
    virtual ~RemoteLoadScope() = default;
};

//! The direct peer copy transport of one NixlTransferAgent. It exports the registered VRAM of this agent and maps the
//! VRAM that peers export. It serves eligible writes with an SM kernel or the copy engine. All methods are
//! thread-safe.
class DirectPeerCopy
{
public:
    //! Probe the device and start the background import / unmap thread. Returns nullptr, after one WARNING that
    //! names the reason, when the device or driver cannot serve direct copies. The agent then behaves exactly as
    //! without direct peer copy.
    [[nodiscard]] static std::unique_ptr<DirectPeerCopy> create(
        DirectPeerCopyConfig const& config, std::string agentName, int deviceId);

    virtual ~DirectPeerCopy() = default;

    //! Local memory was registered with the agent. VRAM regions become valid copy sources, and peers get the
    //! export of them. Other memory types are ignored.
    virtual void onRegisterMemory(RegisterDescs const& descs) = 0;

    //! Local memory will be deregistered: stop using it as a copy source and wait, bounded, for the in-flight copies
    //! that read it. Returns false when that wait timed out.
    virtual bool onDeregisterMemory(RegisterDescs const& descs) = 0;

    //! Opaque export of the registered VRAM of this agent, carried by AgentDesc. Empty when nothing is exportable.
    [[nodiscard]] virtual std::string localExport() const = 0;

    //! A peer's AgentDesc was loaded. Regions whose export changed or disappeared are retired before this returns,
    //! so no request submitted after it uses them. New or changed regions are imported in the background.
    virtual void onLoadRemoteAgent(std::string const& peer, std::string const& peerExport) = 0;

    //! The peer left or will be loaded again: retire all of its mappings before returning. The next load of the peer
    //! imports every region again, also the regions whose export did not change.
    virtual void onInvalidateRemoteAgent(std::string const& peer) = 0;

    //! The agent holds the returned scope around each of its own NIXL remote loads. NIXL imports peer memory with the
    //! same driver calls as the background import. The driver serializes these calls. Thus the background import
    //! pauses between chunks while a scope lives.
    [[nodiscard]] virtual std::unique_ptr<RemoteLoadScope> remoteLoadScope() = 0;

    //! Serve `request` directly. nullptr means that nothing was enqueued: the caller must use bounce / NIXL, and the
    //! reason is counted. A non-null status means that the copy is enqueued and the status owns its completion. The
    //! caller must never also submit the request elsewhere.
    [[nodiscard]] virtual std::unique_ptr<TransferStatus> trySubmit(TransferRequest const& request) = 0;

    //! Stop direct peer copy for good and stop serving the POSIX_FD handles of this agent. Then wait up to `timeout`
    //! for the copies in flight; unmap nothing. Later requests use bounce or NIXL. Call it once, at shutdown, before
    //! the local KV memory is freed. Returns true when every copy is proven complete.
    virtual bool quiesce(std::chrono::milliseconds timeout) = 0;

    //! Stop accepting submissions, wait up to `timeout` for the copies in flight, then unmap everything. Returns
    //! true when every copy is proven complete. On false, nothing that a copy can still touch is released.
    virtual bool shutdown(std::chrono::milliseconds timeout) = 0;

    //! True when quiesce() or shutdown() proved every copy complete and no shutdown() failed to prove it.
    [[nodiscard]] virtual bool isQuiesced() const = 0;

    [[nodiscard]] virtual DirectPeerCopyStats stats() const = 0;

    //! Test observability hook: true when every region that `peer` exports is mapped.
    [[nodiscard]] virtual bool peerReady(std::string const& peer) const = 0;
};

} // namespace tensorrt_llm::executor::kv_cache::direct
