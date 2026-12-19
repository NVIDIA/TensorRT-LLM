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

#include "kv_cache_manager_v2/blockRadixTree.h"
#include "kv_cache_manager_v2/common.h"
#include "kv_cache_manager_v2/exceptions.h"
#include "kv_cache_manager_v2/page.h"
#include "kv_cache_manager_v2/storageManager.h"
#include "kv_cache_manager_v2/utils/math.h"

#include "sha256.h"

#include "tensorrt_llm/common/assert.h"
#include <algorithm>
#include <cassert>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <variant>

// Token hashing reinterprets TokenIdExt bytes as a raw little-endian stream (both
// the per-element and the bulk paths), so a normal token's 4 bytes equal its
// integer id. Guard the assumption at compile time (std::endian is C++20; C++17 here).
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__)
#error "kv_cache_manager_v2 block hashing requires a little-endian target"
#endif

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

// ---------------------------------------------------------------------------
// ReuseScope
// ---------------------------------------------------------------------------

// Serialized layout of a ReuseScope, consumed by Hasher::update(ReuseScope).
// A presence mask, followed by an optional little-endian uint64 LoRA id and
// an optional salt encoded as its uint64 byte length followed by its bytes.
// An absent salt and an empty string have different presence masks.
template <typename Emit>
static void emitReuseScopeBytes(ReuseScope const& scope, Emit&& emit)
{
    uint8_t mask = 0;
    if (scope.loraId.has_value())
    {
        mask |= 1U << 0;
    }
    if (scope.salt.has_value())
    {
        mask |= 1U << 1;
    }
    emit(&mask, sizeof(mask));
    if (scope.loraId.has_value())
    {
        std::uint64_t const value = *scope.loraId;
        emit(reinterpret_cast<uint8_t const*>(&value), sizeof(value));
    }
    if (scope.salt.has_value())
    {
        std::uint64_t const length = scope.salt->size();
        emit(reinterpret_cast<uint8_t const*>(&length), sizeof(length));
        emit(reinterpret_cast<uint8_t const*>(scope.salt->data()), scope.salt->size());
    }
}

// ---------------------------------------------------------------------------
// Hasher
// ---------------------------------------------------------------------------

namespace
{
// Select the best available SHA-256 back-end (x86 SHA-NI, ARMv8 crypto, SSE4,
// AVX2) once, falling back to a portable scalar transform. CSHA256 dispatches
// through function pointers that SHA256AutoDetect() installs; the magic-static
// guarantees this runs exactly once and is thread-safe.
void ensureSha256Detected()
{
    static std::string const impl = SHA256AutoDetect();
    (void) impl;
}
} // namespace

Hasher::Hasher()
{
    ensureSha256Detected();
}

Hasher::Hasher(ReuseScope const& seed)
{
    ensureSha256Detected();
    update(seed);
}

Hasher& Hasher::update(ReuseScope const& scope)
{
    // Feed the serialized ReuseScope straight into the hash state without any
    // intermediate heap buffer.
    emitReuseScopeBytes(scope, [this](uint8_t const* data, size_t count) { mState.Write(data, count); });
    return *this;
}

Hasher& Hasher::update(TokenId token)
{
    static_assert(sizeof(TokenId) == sizeof(TokenIdExt));
    assert(TokenIdExt(token).tokenId() == token);
    mState.Write(reinterpret_cast<unsigned char const*>(&token), sizeof(token));
    return *this;
}

Hasher& Hasher::update(Digest const& digest)
{
    mState.Write(reinterpret_cast<unsigned char const*>(digest.data()), digest.size());
    return *this;
}

Hasher& Hasher::update(std::vector<uint8_t> const& bytes)
{
    mState.Write(bytes.data(), bytes.size());
    return *this;
}

Hasher& Hasher::update(TokenIdExt const& tokenExt)
{
    if (tokenExt.isDigest())
    {
        return update(tokenExt.digest());
    }
    return update(tokenExt.tokenId());
}

Hasher& Hasher::update(TokenIdExt const* tokens, size_t count, bool knownNoDigest)
{
    TokenIdExt const* const end = tokens + count;

    // Bulk-write a contiguous run of normal tokens [begin, stop) as one raw
    // little-endian uint32 block — the whole point of the 4-byte layout. A single
    // Write of k tokens is byte-identical to k per-token writes.
    auto const writeNormalRun = [this](TokenIdExt const* begin, TokenIdExt const* stop)
    {
        if (begin != stop)
        {
            mState.Write(
                reinterpret_cast<unsigned char const*>(begin), static_cast<size_t>(stop - begin) * sizeof(TokenIdExt));
        }
    };

    if (knownNoDigest)
    {
        TLLM_CHECK_DEBUG(std::none_of(tokens, end, [](TokenIdExt const& t) { return t.isDigest(); }));
        writeNormalRun(tokens, end);
        return *this;
    }

    // Unknown/digest-bearing: bulk-write each maximal run of normal tokens and
    // hash each (rare, multi-modal) digest on its own. All-normal collapses to a
    // single Write.
    for (TokenIdExt const* pos = tokens; pos != end;)
    {
        TokenIdExt const* const digestIt = std::find_if(pos, end, [](TokenIdExt const& t) { return t.isDigest(); });
        writeNormalRun(pos, digestIt);
        if (digestIt == end)
        {
            break;
        }
        update(digestIt->digest()); // 32 digest bytes
        pos = digestIt + 1;
    }
    return *this;
}

BlockKey Hasher::digest() const
{
    // Finalize into a 32-byte key. CSHA256::Finalize consumes the state, so we
    // finalize a copy to keep this method const and allow further updates.
    BlockKey out;
    CSHA256 copy = mState;
    copy.Finalize(reinterpret_cast<unsigned char*>(out.data()));
    return out;
}

// ---------------------------------------------------------------------------
// genMultimodalCacheKeyTokens
// ---------------------------------------------------------------------------

std::vector<TokenIdExt> genMultimodalCacheKeyTokens(int idOffset, std::vector<uint8_t> const& multiModalDataDigest,
    int numTokens, int tokenOffset, std::optional<std::string> uuid)
{
    TLLM_CHECK(numTokens > 0);
    TLLM_CHECK(tokenOffset >= 0);
    TLLM_CHECK(multiModalDataDigest.size() == kDIGEST_LEN);
    std::vector<TokenIdExt> result;
    result.reserve(static_cast<size_t>(numTokens));
    for (int i = 0; i < numTokens; ++i)
    {
        if (tokenOffset + i == 0)
        {
            Digest digest;
            std::memcpy(digest.data(), multiModalDataDigest.data(), kDIGEST_LEN);
            result.emplace_back(digest, std::move(uuid));
        }
        else
        {
            result.emplace_back(TokenId{idOffset + tokenOffset + i});
        }
    }
    return result;
}

// ---------------------------------------------------------------------------
// RootBlock
// ---------------------------------------------------------------------------

BlockKey RootBlock::makeKey(ReuseScope const& reuseScope)
{
    return Hasher(reuseScope).digest();
}

RootBlock::RootBlock(ReuseScope reuseScope_, BlockRadixTree* treePtr)
    : NodeBase(makeKey(reuseScope_), treePtr->eventSink().get())
    , reuseScope(std::move(reuseScope_))
    , tree(treePtr)
{
}

int RootBlock::tokensPerBlock() const noexcept
{
    return tree->tokensPerBlock();
}

// ---------------------------------------------------------------------------
// NodeBase
// ---------------------------------------------------------------------------

NodeBase::~NodeBase()
{
    // Detach children before next is destroyed (implicit member destruction).
    // This ensures that when a child's ~Block() runs, it sees prev == nullptr
    // and skips parent cleanup — avoiding virtual calls on a mid-destruction parent.
    for (auto& [k, child] : next)
    {
        child->prev = nullptr;
        child->root = nullptr;
    }
}

SharedPtr<Block> NodeBase::detachNext(BlockKey const& blockKey)
{
    auto it = next.find(blockKey);
    if (it == next.end())
    {
        return nullptr;
    }

    auto block = it->second;
    TLLM_CHECK_DEBUG(block->next.empty()); // Subtrees are detached leaf-first by removeSubtree().
    if (block->root != nullptr && block->root->tree != nullptr)
    {
        block->root->tree->unindexBlock(*block);
    }
    block->prev = nullptr;
    block->root = nullptr;
    next.erase(it);
    if (eventSink)
    {
        eventSink->addRemovedBlock(block->key);
    }
    if (type() == Type::kROOT_BLOCK && next.empty())
    {
        auto* root = static_cast<RootBlock*>(this);
        root->tree->proposeToEraseEmptyRoot(root->key);
    }
    return block;
}

// ---------------------------------------------------------------------------
// Block
// ---------------------------------------------------------------------------

namespace
{

// Takes raw (ptr, size) so it works uniformly over any TokenIdExt buffer
// (the query vector and the std::vector<TokenIdExt> that backs Block::tokens).
bool isPrefix(TokenIdExt const* prefix, size_t prefixLen, TokenIdExt const* full, size_t fullLen)
{
    if (prefixLen > fullLen)
    {
        return false;
    }
    for (size_t i = 0; i < prefixLen; ++i)
    {
        if (prefix[i] != full[i])
        {
            return false;
        }
    }
    return true;
}

} // anonymous namespace

BlockKey Block::makeKey(BlockKey const& prevKey, TokenIdExt const* tokens, size_t count, bool knownNoDigest)
{
    Hasher h;
    h.update(prevKey);
    h.update(tokens, count, knownNoDigest);
    return h.digest();
}

Block::Block(BlockKey k, std::vector<TokenIdExt> toks, NodeBase* prevNode)
    : NodeBase(k, prevNode->eventSink)
    , tokens(std::move(toks))
    , prev(prevNode)
    , root(prevNode->type() == Type::kROOT_BLOCK ? static_cast<RootBlock*>(prevNode)
                                                 : static_cast<Block*>(prevNode)->root)
    , storage(prevNode->numLifeCycles(), nullptr) // tree-wide count, derived from prev
    , mOrdinal(prevNode->ordinal() + 1)
{
    // key is a caller-supplied second source of truth (precomputed for the
    // pre-construction dedup lookup). Verify it matches what we'd derive from
    // prev + tokens so the two can never silently drift. Debug-only and fully
    // compiled out in release: this re-hashes (exactly the recomputation the param
    // exists to avoid). knownNoDigest=false lets makeKey's update() scan for digests
    // itself — correct regardless of content, so no separate scan is needed here.
    TLLM_CHECK_DEBUG(k == Block::makeKey(prevNode->key, tokens.data(), tokens.size(), /*knownNoDigest=*/false));

    if (eventSink != nullptr && eventSink->needsTokenDigestContext())
    {
        if (prevNode->type() == Type::kBLOCK)
        {
            mLastMmItemContext = static_cast<Block const*>(prevNode)->getLastMmItemContext();
        }
        for (auto iter = tokens.rbegin(); iter != tokens.rend(); ++iter)
        {
            if (iter->isDigest() && !iter->mmItemContext().promptEmbed)
            {
                mLastMmItemContext = iter->sharedMmItemContext();
                break;
            }
        }
    }
}

// Delegates to the tree, mirroring Python's RootBlock.num_life_cycles. Defined
// out-of-line so BlockRadixTree is complete at the point of use.
LifeCycleId RootBlock::numLifeCycles() const noexcept
{
    return tree->numLifeCycles();
}

int Block::tokensPerBlock() const noexcept
{
    TLLM_CHECK_DEBUG_WITH_INFO(prev, "Block must have a prev");
    // Mirrors Python: prev.tokens_per_block if isinstance(prev, RootBlock) else len(prev.tokens)
    if (prev->type() == Type::kROOT_BLOCK)
        return prev->tokensPerBlock();
    return static_cast<int>(static_cast<Block const*>(prev)->tokens.size());
}

void Block::releasePages()
{
    // Mirrors Python Block._release_pages(): for each stored page, if alive and
    // DROPPABLE and scheduled for eviction, exclude from eviction. Also null out
    // the page's back-pointer so that CommittedPage::~CommittedPage() doesn't
    // attempt cleanup through this Block. Idempotent — storage is empty afterwards.
    for (LifeCycleId lcIdx{0}; lcIdx < storage.size(); ++lcIdx)
    {
        auto const page = storage[lcIdx];
        if (page != nullptr)
        {
            TLLM_CHECK_DEBUG(page->block == this);
            unlinkPage(lcIdx);
            if (page->status() == PageStatus::DROPPABLE && page->scheduledForEviction())
            {
                page->manager->excludeFromEviction(*page);
            }
        }
    }
}

Block::~Block()
{
    KVCM2_POISON_ON_EXCEPT([this]() { releasePages(); });
}

bool Block::isOrphan() const noexcept
{
    KVCM2_CHECK_FATAL_DEBUG((prev == nullptr) == (root == nullptr));
    KVCM2_CHECK_FATAL_DEBUG(prev == nullptr || (prev->next.count(key) == 1 && prev->next.at(key).get() == this));
    return prev == nullptr;
}

int Block::partialMatchThisNode(TokenIdExt const* otherTokens, size_t otherCount) const
{
    int count = 0;
    for (size_t i = 0; i < std::min(tokens.size(), otherCount); ++i)
    {
        if (tokens[i] != otherTokens[i])
            break;
        ++count;
    }
    return count;
}

int Block::pageCoverage(LifeCycleId lcIdx) const
{
    auto const* page = getPage(lcIdx);
    return page != nullptr ? page->numTokensInBlock : 0;
}

bool Block::holdsPage(CommittedPage const& page) const
{
    return getPage(page.lifeCycle) == &page;
}

bool Block::canReplacePage(LifeCycleId lcIdx, int numTokensInBlock) const
{
    auto const* existing = getPage(lcIdx);
    return existing == nullptr || existing->numTokensInBlock < numTokensInBlock;
}

void Block::replacePage(LifeCycleId lcIdx, CommittedPage* page)
{
    TLLM_CHECK_DEBUG(canReplacePage(lcIdx, page->numTokensInBlock));
    // Unlink first: excludeFromEviction() below may drop the eviction list's last
    // reference and destroy the page, so the slot must already be empty.
    auto* existing = unlinkPage(lcIdx);
    if (existing != nullptr && existing->scheduledForEviction())
    {
        existing->manager->excludeFromEviction(*existing);
        existing = nullptr; // May be dangling now, set to nullptr
    }
    page->block = this;
    storage.at(lcIdx) = page;
}

void Block::adoptPagesFrom(Block& other)
{
    TLLM_CHECK_DEBUG(other.ordinal() == ordinal());
    for (LifeCycleId lcIdx{0}; lcIdx < storage.size(); ++lcIdx)
    {
        auto* page = other.getPage(lcIdx);
        if (page == nullptr || !canReplacePage(lcIdx, page->numTokensInBlock))
        {
            continue;
        }
        // Clear the source slot directly rather than via unlinkPage(), which would
        // null the back-pointer replacePage() is about to overwrite.
        other.storage.at(lcIdx) = nullptr;
        replacePage(lcIdx, page);
    }
}

CommittedPage* Block::unlinkPage(LifeCycleId lcIdx, CommittedPage* expectedPage)
{
    auto& slot = storage.at(lcIdx);
    CommittedPage* page = slot;
    if (page == nullptr)
        return nullptr;
    if (expectedPage != nullptr && page != expectedPage)
        return nullptr;
    page->block = nullptr;
    slot = nullptr;
    return page;
}

bool Block::unlinkRemovesSubtree(Block const& block, LifeCycle const& lc)
{
    // Reuse cleanup only applies to attention lifecycles.
    // SSM lifecycles are allowed in the tree but don't trigger subtree eviction.
    auto const* const alc = std::get_if<AttnLifeCycle>(&lc);
    // A full-attention block or a sink block of a REQUIRED or SINK_REQUIRED_ONLY lifecycle.
    return alc && (requiresPrefixCoverage(*alc) || alc->reusePolicy == ReusePolicy::SINK_REQUIRED_ONLY)
        && (!alc->windowSize.has_value() || block.ordinal() < BlockOrdinal{alc->numSinkBlocks});
}

std::vector<SharedPtr<Block>> Block::clearStaleBlocksAfterPageUnlink(
    Block& block, LifeCycleId lcIdx, LifeCycle const& lc)
{
    std::vector<SharedPtr<Block>> detachedBlocks;
    TLLM_CHECK_DEBUG(block.storage.at(lcIdx) == nullptr);
    if (block.isOrphan())
    {
        return detachedBlocks;
    }

    NodeBase* pruneStart = &block;

    // Mirrors Python: pages = remove_subtree(self)
    if (unlinkRemovesSubtree(block, lc))
    {
        pruneStart = block.prev;
        detachedBlocks.push_back(removeSubtree(block));
    }
    else if (block.eventSink)
    {
        block.eventSink->addRemovedLifeCycle(block.key, lcIdx);
    }

    // Prune empty tail nodes up the chain.
    // Save prev, key, and type before erasing, because the erase may destroy
    // curr when its last shared_ptr is dropped.
    Block* curr
        = pruneStart && pruneStart->type() == NodeBase::Type::kBLOCK ? static_cast<Block*>(pruneStart) : nullptr;
    while (curr && curr->next.empty()
        && std::all_of(curr->storage.begin(), curr->storage.end(), [](auto p) { return p == nullptr; }))
    {
        NodeBase* prevNode = curr->prev;
        BlockKey const currKey = curr->key;
        bool const prevIsBlock = prevNode && prevNode->type() == NodeBase::Type::kBLOCK;
        if (prevNode)
        {
            auto detached = prevNode->detachNext(currKey); // may destroy curr
            TLLM_CHECK_DEBUG(detached && detached.get() == curr);
            detachedBlocks.push_back(std::move(detached));
        }
        // Walk up only through Block nodes; stop at RootBlock.
        curr = prevIsBlock ? static_cast<Block*>(prevNode) : nullptr;
    }
    return detachedBlocks;
}

SharedPtr<Block> getExistingBlock(NodeBase* prev, BlockKey const& key, TokenIdExt const* tokens, size_t numTokens)
{
    TLLM_CHECK_DEBUG_WITH_INFO(prev, "prev must not be null");

    // Only a full block may be a parent; that is also why returning a covering sibling
    // below is safe, since only partial blocks can be covered and never become parents.
    TLLM_CHECK_DEBUG_WITH_INFO(
        prev->type() != NodeBase::Type::kBLOCK || static_cast<Block*>(prev)->isFull(), "prev must be a full block");

    auto& prevNext = prev->next;

    // Exact match. On the re-attach path this is another request having re-committed the
    // same prefix while we were detached; its key is identical, so the chain stays valid.
    auto it = prevNext.find(key);
    if (it != prevNext.end())
    {
        return it->second;
    }

    // Covered by a longer sibling: reuse it rather than insert a redundant shorter node.
    // A short page on a longer block is well defined -- CommittedPage::numTokensInBlock
    // records the span and canReplacePage() will not supersede a wider page.
    if (static_cast<int>(numTokens) < prev->tokensPerBlock())
    {
        for (auto const& [k, sibling] : prevNext)
        {
            if (sibling->tokens.size() >= numTokens
                && isPrefix(tokens, numTokens, sibling->tokens.data(), sibling->tokens.size()))
            {
                return sibling;
            }
        }
    }

    return nullptr;
}

void attachBlock(NodeBase* prev, SharedPtr<Block> const& block)
{
    TLLM_CHECK_DEBUG_WITH_INFO(prev, "prev must not be null");
    TLLM_CHECK_DEBUG(block);
    // Precondition: nothing in the tree supersedes this block, so we cannot shadow a sibling.
    TLLM_CHECK_DEBUG(getExistingBlock(prev, block->key, block->tokens.data(), block->tokens.size()) == nullptr);

    auto& prevNext = prev->next;
    auto const& tokens = block->tokens;

    // A later turn may extend a partial endpoint to this longer block, replacing the
    // partial sibling. That turn may not have a committable SWA page for this block:
    // commitMinSnapshot releases out-of-window pages, while SWA scratch reuse uses
    // temporary shared storage that is not preserved. Adopt the partial sibling's pages
    // to keep the shorter endpoint reusable, retaining each page's recorded token count
    // (see CommittedPage::numTokensInBlock).
    std::vector<BlockKey> toRemove;
    for (auto const& [k, sibling] : prevNext)
    {
        if (sibling->tokens.size() < tokens.size()
            && isPrefix(sibling->tokens.data(), sibling->tokens.size(), tokens.data(), tokens.size()))
        {
            TLLM_CHECK_DEBUG(!sibling->isFull() && sibling->key == k && sibling->next.empty());
            toRemove.push_back(k);
        }
    }
    // Two covered siblings would be prefixes of each other; the insertion logic
    // would already have replaced the shorter one.
    TLLM_CHECK_DEBUG(toRemove.size() <= 1);

    // Redundant for a freshly constructed block; the re-attach path needs it to restore
    // the link the prune walk cleared.
    block->prev = prev;
    block->root
        = prev->type() == NodeBase::Type::kROOT_BLOCK ? static_cast<RootBlock*>(prev) : static_cast<Block*>(prev)->root;
    TLLM_CHECK_DEBUG(block->root != nullptr);
    // Keep the parent attached while covered children are replaced. Index first so an allocation
    // failure in mBlockIndex leaves the tree unmodified; inserting the replacement before detaching
    // prevents detachNext() from pruning an emptied RootBlock out of the tree.
    bool const indexed = block->root != nullptr && block->root->tree != nullptr;
    if (indexed)
    {
        block->root->tree->indexBlock(*block);
    }
    try
    {
        prevNext[block->key] = block;
    }
    catch (...)
    {
        if (indexed)
        {
            block->root->tree->unindexBlock(*block);
        }
        throw;
    }

    for (auto const& k : toRemove)
    {
        auto erasedBlock = prev->detachNext(k);
        TLLM_CHECK_DEBUG(erasedBlock);
        block->adoptPagesFrom(*erasedBlock);
        TLLM_CHECK_DEBUG_WITH_INFO(erasedBlock->isOrphan(), "erased sibling must be orphan after removal");
    }
}

SharedPtr<Block> addOrGetExistingBlock(NodeBase* prev, std::vector<TokenIdExt> tokens, bool knownNoDigest, bool* isNew)
{
    TLLM_CHECK_DEBUG_WITH_INFO(prev, "prev must not be null");

    BlockKey const newKey = Block::makeKey(prev->key, tokens.data(), tokens.size(), knownNoDigest);

    // Query first so a block we would discard is never built. Must precede the move below.
    if (auto existing = getExistingBlock(prev, newKey, tokens.data(), tokens.size()))
    {
        if (isNew)
            *isNew = false;
        return existing;
    }

    // ordinal, tokensPerBlock, and numLifeCycles are all derived from prev.
    // Block stores the tokens as a plain vector (moved in).
    auto block = makeShared<Block>(newKey, std::move(tokens), prev);
    attachBlock(prev, block);
    if (isNew)
        *isNew = true;
    return block;
}

SharedPtr<Block> attachOrGetExistingBlock(NodeBase* prev, SharedPtr<Block> block, bool* attached)
{
    TLLM_CHECK_DEBUG(block);

    if (auto existing = getExistingBlock(prev, block->key, block->tokens.data(), block->tokens.size()))
    {
        // Someone else installed an equivalent block while we held ours (on the re-attach
        // path, another request re-committed this prefix during our orphan window). Hand
        // over any pages the winner lacks rather than dropping them: ours are still valid
        // for the same tokens, and adoptPagesFrom() keeps whichever page covers more.
        if (existing != block && existing->ordinal() == block->ordinal())
        {
            existing->adoptPagesFrom(*block);
        }
        if (attached)
            *attached = false;
        return existing;
    }

    attachBlock(prev, block);
    if (attached)
        *attached = true;
    return block;
}

// ---------------------------------------------------------------------------
// removeSubtree
// ---------------------------------------------------------------------------

SharedPtr<Block> removeSubtree(Block& root)
{
    Block* current = &root;
    SharedPtr<Block> detachedRoot;

    // Post-order traversal using prev/next links — O(1) extra space.
    // Descend to leaves first, remove on the way back up.
    while (true)
    {
        // Descend: if the current block has children, go to the first child.
        if (!current->next.empty())
        {
            current = current->next.begin()->second.get();
        }
        else
        {
            // Remove this block from its parent's next map and null prev to detach it.
            NodeBase* parent = current->prev;
            BlockKey const currentKey = current->key;
            auto detached = parent->detachNext(currentKey);
            TLLM_CHECK_DEBUG(detached && detached.get() == current);
            (void) detached;

            if (current == &root)
            {
                detachedRoot = std::move(detached);
                break;
            }

            TLLM_CHECK_DEBUG(parent->type() == NodeBase::Type::kBLOCK);
            current = static_cast<Block*>(parent);
        }
    }
    TLLM_CHECK_DEBUG(detachedRoot);
    return detachedRoot;
}

// ---------------------------------------------------------------------------
// BlockRadixTree
// ---------------------------------------------------------------------------

BlockRadixTree::BlockRadixTree(
    LifeCycleRegistry const& lifeCycles, int tokensPerBlock, std::shared_ptr<EventSink> eventSink)
    : mLifeCycles(lifeCycles)
    , mTokensPerBlock(tokensPerBlock)
    , mEventSink(std::move(eventSink))
{
}

BlockRadixTree::~BlockRadixTree()
{
    // Detach blocks leaf-first in O(1) extra space. Dropping mRoots directly would instead
    // destroy each chain recursively, one frame per block.
    KVCM2_POISON_ON_EXCEPT([this]() { clear(); });
}

LifeCycleId BlockRadixTree::numLifeCycles() const noexcept
{
    return mLifeCycles.size();
}

Block* BlockRadixTree::findBlock(BlockKey const& key) const noexcept
{
    auto const it = mBlockIndex.find(key);
    return it != mBlockIndex.end() ? it->second : nullptr;
}

void BlockRadixTree::indexBlock(Block& block)
{
    mBlockIndex[block.key] = &block;
}

void BlockRadixTree::unindexBlock(Block const& block) noexcept
{
    auto const it = mBlockIndex.find(block.key);
    if (it != mBlockIndex.end() && it->second == &block)
    {
        mBlockIndex.erase(it);
    }
}

void BlockRadixTree::drainPendingRootErases() const
{
    if (mPendingRootErases.empty())
    {
        return;
    }
    // Move to local to allow re-entrancy (proposeToEraseEmptyRoot during erase).
    std::vector<BlockKey> pending;
    pending.swap(mPendingRootErases);
    auto& roots = const_cast<std::unordered_map<BlockKey, SharedPtr<RootBlock>>&>(mRoots);
    for (auto const& key : pending)
    {
        auto it = roots.find(key);
        // Only erase if the root exists and is still childless.
        if (it != roots.end() && it->second->next.empty())
        {
            roots.erase(it);
        }
    }
}

RootBlock& BlockRadixTree::addOrGetExisting(ReuseScope const& reuseScope)
{
    drainPendingRootErases();

    BlockKey key = RootBlock::makeKey(reuseScope);
    auto it = mRoots.find(key);
    if (it != mRoots.end())
    {
        return *it->second;
    }

    auto rb = makeShared<RootBlock>(reuseScope, this);
    auto [newIt, inserted] = mRoots.emplace(key, std::move(rb));
    return *newIt->second;
}

// Among all child nodes, find the one whose tokens have the longest leading match.
// Returns (block, numMatchedTokens) or (nullptr, 0) if no match.
// Mirrors Python's find_best_partial_match_in_next_nodes().
std::pair<Block*, int> findBestPartialMatchInNextNodes(
    std::unordered_map<BlockKey, SharedPtr<Block>> const& nextMap, TokenIdExt const* tokens, size_t tokenCount)
{
    // Skip heuristic: too many children would be slow to iterate.
    if (nextMap.size() >= 32)
        return {nullptr, 0};
    Block* best = nullptr;
    int bestMatch = 0;
    for (auto const& [k, child] : nextMap)
    {
        int m = child->partialMatchThisNode(tokens, tokenCount);
        if (m > bestMatch)
        {
            bestMatch = m;
            best = child.get();
        }
    }
    return {best, bestMatch};
}

namespace
{

int numMatchedTokens(std::vector<BlockRadixTree::MatchResult> const& matched, int tokensPerBlock)
{
    if (matched.empty())
    {
        return 0;
    }
    return tokensPerBlock * (static_cast<int>(matched.size()) - 1) + matched.back().numMatchedTokens;
}

} // anonymous namespace

namespace
{

//! Up to this many children, a digest-free walk compares tokens instead of hashing the next block.
constexpr size_t kTokenScanMaxChildren = 8;

//! The child of `next` whose tokens are exactly tokens[0, count), if any.
Block* findChildByTokens(
    std::unordered_map<BlockKey, SharedPtr<Block>> const& next, TokenIdExt const* tokens, size_t count)
{
    for (auto const& entry : next)
    {
        Block* child = entry.second.get();
        if (child->tokens.size() == count && std::memcmp(child->tokens.data(), tokens, count * sizeof(TokenIdExt)) == 0)
        {
            return child;
        }
    }
    return nullptr;
}

} // namespace

std::vector<BlockRadixTree::MatchResult> BlockRadixTree::matchTokenPath(ReuseScope const& reuseScope, TokenSpan tokens,
    bool knownNoDigest, bool enablePartialMatch,
    TypedVec<LifeCycleId, std::vector<HalfOpenRange<int>>>* optionalEndpointRanges) const
{
    // Read-only: probeReuse() runs this under a shared lock, so probes may overlap. A root still
    // awaiting erasure is childless, so it yields no match.
    std::vector<MatchResult> results;

    struct OptionalMatchState
    {
        LifeCycleId group;
        AttnLifeCycle const* attention;
        int lastMissing = -1;
        bool missingSink = false;
    };

    std::vector<OptionalMatchState> optionalStates;
    if (optionalEndpointRanges)
    {
        for (auto const& [group, attention] : mLifeCycles.attentionLifeCycles())
        {
            if (attention->reusePolicy == ReusePolicy::OPTIONAL && attention->windowSize)
                optionalStates.push_back({group, attention});
        }
        if (!optionalStates.empty())
            optionalEndpointRanges->resize(mLifeCycles.size());
    }
    auto appendRange = [](std::vector<HalfOpenRange<int>>& ranges, int beg, int end)
    {
        // The forward walk emits half-open ranges in increasing endpoint order.
        if (!ranges.empty() && beg <= ranges.back().end)
        {
            ranges.back().end = std::max(ranges.back().end, end);
        }
        else
        {
            ranges.emplace_back(beg, end);
        }
    };
    auto appendMatch = [&](Block* block, int count)
    {
        int const ordinal = static_cast<int>(results.size());
        results.push_back({block, count});
        int const start = ordinal * mTokensPerBlock;
        for (auto& state : optionalStates)
        {
            int const coverage = block->pageCoverage(state.group);
            // Every endpoint in [first, last] has the required preceding pages
            // and a covered tail. Keep the range until REQUIRED pruning selects P.
            int const first = std::max(start + 1,
                state.lastMissing < 0 ? 1
                                      : (state.lastMissing + 1) * mTokensPerBlock + *state.attention->windowSize - 1);
            int const last = start + std::min(count, coverage);
            auto& ranges = (*optionalEndpointRanges)[state.group];
            if (!state.missingSink && first <= last)
            {
                appendRange(ranges, first, last + 1);
            }
            if (coverage < mTokensPerBlock)
            {
                state.lastMissing = ordinal;
                state.missingSink = state.missingSink || ordinal < state.attention->numSinkBlocks;
                // A window of one needs no historical tail at a block boundary.
                int const end = start + count;
                if (count == mTokensPerBlock && !state.missingSink
                    && state.lastMissing < state.attention->getStaleRange(end, mTokensPerBlock).end.value())
                {
                    appendRange(ranges, end, end + 1);
                }
            }
        }
    };

    BlockKey const rootKey = RootBlock::makeKey(reuseScope);
    auto rootIt = mRoots.find(rootKey);
    if (rootIt == mRoots.end())
        return results;

    RootBlock const& root = *rootIt->second;
    NodeBase const* current = &root;
    // Token range of the first unmatched block, captured on miss for the partial pass.
    HalfOpenRange<size_t> missedRange;
    bool missed = false;

    // A child's key is makeKey(parent key, child tokens), so the child holding the next block's tokens
    // is the one a keyed lookup would find. Digest-bearing tokens name content held elsewhere and hash.
    size_t const tpb = static_cast<size_t>(mTokensPerBlock);
    size_t const numTokens = static_cast<size_t>(tokens.size());
    for (size_t beg = 0; beg < numTokens; beg += tpb)
    {
        size_t const end = std::min(beg + tpb, numTokens);
        auto const& next = current->next;
        Block* block = nullptr;
        if (knownNoDigest && next.size() <= kTokenScanMaxChildren)
        {
            block = findChildByTokens(next, tokens.begin() + beg, end - beg);
        }
        else
        {
            auto const key = Block::makeKey(current->key, tokens.begin() + beg, end - beg, knownNoDigest);
            auto blockIt = next.find(key);
            if (blockIt != next.end())
            {
                block = blockIt->second.get();
            }
        }
        if (block == nullptr)
        {
            missedRange = {beg, end};
            missed = true;
            break;
        }
        appendMatch(block, static_cast<int>(end - beg));
        current = block;
    }

    // Partial match in children of current node.
    if (missed && enablePartialMatch)
    {
        auto [best, bestMatch]
            = findBestPartialMatchInNextNodes(current->next, tokens.begin() + missedRange.beg, missedRange.length());
        if (best)
            appendMatch(best, bestMatch);
    }

    return results;
}

namespace
{
// Drop `backoff` tokens off the tail of a match, dropping whole blocks while the backoff
// outruns them. Only the tail shrinks, so pruneMatch's "leading entries are full blocks"
// invariant still holds.
void backOffMatch(std::vector<BlockRadixTree::MatchResult>& matched, int backoff)
{
    while (backoff > 0 && !matched.empty())
    {
        auto& last = matched.back();
        if (last.numMatchedTokens > backoff)
        {
            last.numMatchedTokens -= backoff;
            return;
        }
        backoff -= last.numMatchedTokens;
        matched.pop_back();
    }
}
} // namespace

std::vector<BlockRadixTree::MatchResult> BlockRadixTree::pruneMatch(
    std::vector<MatchResult> matched, std::optional<LifeCycleId> ssmLcId, int alignment) const
{
    // All blocks except the last must be fully matched (mirrors Python: matched[:-1]).
    TLLM_CHECK_DEBUG(matched.size() <= 1
        || std::all_of(matched.begin(), matched.end() - 1,
            [this](auto const& m) { return m.numMatchedTokens == mTokensPerBlock; }));

    auto attnLcs = mLifeCycles.attentionLifeCycles();

    // Fixed-point loop: SSM may select an earlier exact snapshot, while attention may
    // shorten the match to the coverage of a required page. Every retry strictly
    // shortens the match, so the loop terminates.
    while (!matched.empty())
    {
        // Align before validating pages, since shortening the match can activate
        // stale SWA pages. Snapshot and coverage trims loop back through here.
        if (alignment > 1)
        {
            int const remainder = numMatchedTokens(matched, mTokensPerBlock) % alignment;
            backOffMatch(matched, remainder);
            if (matched.empty())
            {
                break;
            }
        }
        // Check SSM snapshot availability first: truncating to the last reusable SSM
        // snapshot changes the matched length that all the attention checks use.
        if (ssmLcId.has_value())
        {
            int ssmTrunc = 0;
            int ssmMatchLen = 0;
            for (int i = static_cast<int>(matched.size()) - 1; i >= 0; --i)
            {
                auto const& entry = matched[static_cast<size_t>(i)];
                // An SSM page holds the recurrent state after exactly this many tokens,
                // so reuse must stop there instead of anywhere inside the block.
                int const snapshotLen = entry.block->pageCoverage(*ssmLcId);
                if (snapshotLen > 0 && entry.numMatchedTokens >= snapshotLen)
                {
                    ssmTrunc = i + 1;
                    ssmMatchLen = snapshotLen;
                    break;
                }
            }
            matched.resize(static_cast<size_t>(ssmTrunc));
            if (matched.empty())
            {
                break;
            }
            matched.back().numMatchedTokens = ssmMatchLen;
            if (alignment > 1 && numMatchedTokens(matched, mTokensPerBlock) % alignment != 0)
            {
                continue;
            }
        }

        // Only pages that are active at this candidate endpoint constrain attention
        // reuse. Full attention requires every block. SWA requires sink blocks and the
        // trailing window, but not the stale blocks between them. In particular, at an
        // exact block boundary with windowSize=1, every historical block is stale.
        int const numTok = numMatchedTokens(matched, mTokensPerBlock);
        bool shortened = false;
        for (auto [lcId, attn] : attnLcs)
        {
            if (!requiresPrefixCoverage(*attn) && attn->reusePolicy != ReusePolicy::SINK_REQUIRED_ONLY)
            {
                continue;
            }
            auto const staleRange = attn->getStaleRange(numTok, mTokensPerBlock);
            int const staleBeg = staleRange.beg.value();
            int const staleEnd = staleRange.end.value();
            int const numMatchedBlocks = static_cast<int>(matched.size());
            bool const sinksOnly = attn->reusePolicy == ReusePolicy::SINK_REQUIRED_ONLY;
            for (int i = 0; i < numMatchedBlocks; ++i)
            {
                // Mirrors Python's chain(range(stale.beg), range(stale.end, len(matched))).
                // SINK_REQUIRED_ONLY checks only range(stale.beg), its sinks; its window is OPTIONAL.
                if ((staleBeg <= i && i < staleEnd) || (sinksOnly && i >= staleBeg))
                {
                    continue;
                }
                int const numMatched = matched[static_cast<size_t>(i)].numMatchedTokens;
                int const coverage = matched[static_cast<size_t>(i)].block->pageCoverage(lcId);
                if (coverage >= numMatched)
                {
                    continue;
                }
                if (coverage > 0)
                {
                    matched.resize(static_cast<size_t>(i) + 1);
                    matched.back().numMatchedTokens = coverage;
                }
                else
                {
                    matched.resize(static_cast<size_t>(i));
                }
                shortened = true;
                break;
            }
            if (shortened)
            {
                break;
            }
        }
        if (!shortened)
        {
            break;
        }
    }

    return matched;
}

BlockRadixTree::ReuseMatch BlockRadixTree::match(ReuseScope const& reuseScope, TokenSpan tokens, bool knownNoDigest,
    bool enablePartialMatch, int backoff, bool collectOptionalMatches, int alignment) const
{
    TLLM_CHECK_WITH_INFO(alignment > 0 && mTokensPerBlock % alignment == 0,
        "match: alignment %d must be positive and divide tokens_per_block %d", alignment, mTokensPerBlock);
    ReuseMatch result{};
    TypedVec<LifeCycleId, std::vector<HalfOpenRange<int>>> optionalEndpointRanges;
    auto rawMatched = matchTokenPath(reuseScope, tokens, knownNoDigest, enablePartialMatch,
        collectOptionalMatches ? &optionalEndpointRanges : nullptr);
    // Content-divergence depth is measured before page or recurrent-snapshot pruning.
    int const numReusableTokensBeforePruning = numMatchedTokens(rawMatched, mTokensPerBlock);
    auto const ssmLcId = mLifeCycles.requiredSsmLifeCycleId();
    // Page requirements depend on the final endpoint. Back off before pruning
    // so SWA coverage and recurrent snapshots are validated at that endpoint.
    if (backoff > 0)
    {
        backOffMatch(rawMatched, backoff);
    }
    // Diagnostic only: re-prune ignoring recurrent-snapshot availability to get
    // the prefix the attention pages alone support. Only hybrid models pay for
    // the second pass; without an SSM life cycle the two results are identical.
    std::optional<int> numReusableTokensBeforeHybridPruning;
    if (ssmLcId.has_value())
    {
        numReusableTokensBeforeHybridPruning
            = numMatchedTokens(pruneMatch(rawMatched, std::nullopt, alignment), mTokensPerBlock);
    }
    // Diagnostic only: the same pruning without alignment, to report the reuse it gives up.
    std::optional<int> numReusableTokensBeforeAlignment;
    if (alignment > 1)
    {
        numReusableTokensBeforeAlignment = numMatchedTokens(pruneMatch(rawMatched, ssmLcId, 1), mTokensPerBlock);
    }
    auto matched = pruneMatch(std::move(rawMatched), ssmLcId, alignment);
    result.numTokens = numMatchedTokens(matched, mTokensPerBlock);
    result.numReusableTokensBeforeAlignment = numReusableTokensBeforeAlignment.value_or(result.numTokens);
    result.numLookupTokens = static_cast<int>(tokens.size());
    result.numReusableTokensBeforeHybridPruning = numReusableTokensBeforeHybridPruning.value_or(result.numTokens);
    result.numReusableTokensBeforePruning = numReusableTokensBeforePruning;
    // REQUIRED coverage, backoff or alignment can shorten the path inside a page. Clip the
    // already validated ranges without another page-coverage search.
    result.optionalEndpointRanges.resize(optionalEndpointRanges.size());
    for (LifeCycleId lc{0}; lc < optionalEndpointRanges.size(); ++lc)
    {
        for (auto const& range : optionalEndpointRanges[lc])
        {
            if (range.beg > result.numTokens)
                break;
            result.optionalEndpointRanges[lc].emplace_back(range.beg, std::min(range.end, result.numTokens + 1));
        }
    }
    result.blocks.reserve(BlockOrdinal{static_cast<int>(matched.size())});
    for (auto const& match : matched)
    {
        result.blocks.push_back(match.block);
    }
    return result;
}

void BlockRadixTree::clear()
{
    // detachNext() may call proposeToEraseEmptyRoot, but won't modify mRoots directly.
    for (auto& [rootKey, root] : mRoots)
    {
        while (!root->next.empty())
        {
            removeSubtree(*root->next.begin()->second);
        }
    }
    TLLM_CHECK_DEBUG(mRoots.size() == mPendingRootErases.size());
    TLLM_CHECK_DEBUG(mBlockIndex.empty());
    mRoots.clear();
    mBlockIndex.clear();
    mPendingRootErases.clear();
    if (mEventSink)
    {
        mEventSink->addAllBlocksCleared();
    }
}

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
