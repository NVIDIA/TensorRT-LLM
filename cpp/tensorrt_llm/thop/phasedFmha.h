/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include "tensorrt_llm/common/attentionWorkspace.h"
#include "tensorrt_llm/common/cublasMMWrapper.h"
#include "tensorrt_llm/kernels/contextFusedMultiHeadAttention/fmhaRunner.h"
#include "tensorrt_llm/kernels/decoderMaskedMultiheadAttention/decoderXQARunner.h"
#include "tensorrt_llm/kernels/trtllmGenKernels/fmha/fmhaRunner.h"
#include "tensorrt_llm/thop/attentionOp.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <tuple>
#include <type_traits>

TRTLLM_NAMESPACE_BEGIN

namespace torch_ext
{

class MHA;
class MLA;

/// C++ counterpart of the Python PhasedFmha: one kernel library serving one or both phases
/// of an attention variant (`MHA` or `MLA`).
///
/// Each library also provides `static bool isAvailable(AttentionBase const& key)`, which
/// reads only the key and the device and decides whether the variant lists the library at
/// all. Python selects among enabled libraries via `FmhaManager`; the direct C++ entry points
/// walk `fmhas()` in priority order and pick the first library whose `isSupported` is true
/// (with `hasPerfGain` breaking ties against a later supported library).
template <typename AttentionVariant>
class PhasedFmha
{
public:
    explicit PhasedFmha(AttentionVariant const& attention)
        : mAttention(attention)
    {
    }

    virtual ~PhasedFmha() = default;

    PhasedFmha(PhasedFmha const&) = delete;
    PhasedFmha(PhasedFmha&&) = delete;
    PhasedFmha& operator=(PhasedFmha const&) = delete;
    PhasedFmha& operator=(PhasedFmha&&) = delete;

    /// Per call: whether this library serves this phase for these parameters. Reads `p`,
    /// `isGen`, the key members of `mAttention`, and whether the phase's runner accepted
    /// the configuration at init.
    [[nodiscard]] virtual bool isSupported(FmhaParams const& p, bool isGen) const = 0;

    /// Whether this library is preferred over a later library that also serves the call.
    [[nodiscard]] virtual bool hasPerfGain(FmhaParams const& /*p*/) const
    {
        return true;
    }

    /// Ensures this library's runner for the phase has been initialized.
    void ensureInitialized(AttentionVariant const& op, bool isGen)
    {
        if (!isGen && !mContextInitialized)
        {
            initContext(op);
            mContextInitialized = true;
        }
        if (isGen && !mGenerationInitialized)
        {
            initGeneration(op);
            mGenerationInitialized = true;
        }
    }

    /// Once per phase, before the first launch and outside CUDA graph capture. Builds the
    /// phase's runner and records whether it accepts the configuration. A library that
    /// does not serve a phase keeps the default.
    virtual void initContext(AttentionVariant const& op) {}

    virtual void initGeneration(AttentionVariant const& op) {}

    /// Workspace bytes this library needs for the phase; 0 for a phase it does not serve.
    [[nodiscard]] virtual std::size_t getWorkspaceSize(
        AttentionVariant const& op, FmhaParams const& p, bool isGen) const
        = 0;

    /// Called only after `isSupported(p, isGen)` returned true for the same phase.
    virtual void runContext(AttentionVariant const& op, FmhaParams const& p, cudaStream_t stream)
    {
        TLLM_THROW("This FMHA library does not serve the context phase.");
    }

    virtual void runGeneration(AttentionVariant const& op, FmhaParams const& p, cudaStream_t stream)
    {
        TLLM_THROW("This FMHA library does not serve the generation phase.");
    }

protected:
    /// The op that owns this library: its key members and op state.
    AttentionVariant const& mAttention;

private:
    bool mContextInitialized = false;
    bool mGenerationInitialized = false;
};

/// trtllm-gen kernels for both phases: the context FMHA, the GQA/MQA generation kernels and
/// the MLA generation kernels.
template <typename AttentionVariant>
class TrtllmGenFmha final : public PhasedFmha<AttentionVariant>
{
public:
    explicit TrtllmGenFmha(AttentionVariant const& attention)
        : PhasedFmha<AttentionVariant>(attention)
    {
    }

    [[nodiscard]] static bool isAvailable(AttentionBase const& key);
    /// Whether a trtllm-gen context kernel exists for \p fixedParams.
    [[nodiscard]] static bool isContextSupported(kernels::MHARunnerFixedParams const& fixedParams);
    /// Bytes of the multi-CTA KV scratch: the partial softmax statistics and partial outputs
    /// of one 256-row block per SM.
    [[nodiscard]] static std::size_t getMultiCtasKvScratchSize(std::size_t headDimV, int multiProcessorCount) noexcept;

    /// Whether init built a runner for the phase of this configuration.
    [[nodiscard]] bool hasKernels(bool isGen) const
    {
        return isGen ? mGenerationRunner != nullptr : mContextRunner != nullptr;
    }

    [[nodiscard]] bool isSupported(FmhaParams const& p, bool isGen) const override;
    void initContext(AttentionVariant const& op) override;
    void initGeneration(AttentionVariant const& op) override;
    [[nodiscard]] std::size_t getWorkspaceSize(
        AttentionVariant const& op, FmhaParams const& p, bool isGen) const override;
    void runContext(AttentionVariant const& op, FmhaParams const& p, cudaStream_t stream) override;
    void runGeneration(AttentionVariant const& op, FmhaParams const& p, cudaStream_t stream) override;

private:
    template <typename T>
    void runGenerationImpl(AttentionVariant const& op, FmhaParams const& p, cudaStream_t stream);
    [[nodiscard]] kernels::TllmGenFmhaRunnerParams makeContextParams(
        kernels::MHARunnerParams const& runnerParams) const;
    [[nodiscard]] kernels::TllmGenFmhaRunnerParams preparedContextParams(
        FmhaParams const& p, cudaStream_t stream) const requires std::is_same_v<AttentionVariant, MHA>;
    void launchGeneration(
        FmhaParams const& p, kernels::TllmGenFmhaRunnerParams& runnerParams, kernels::TllmGenFmhaRunner& runner);

    kernels::MHARunnerFixedParams mContextParams{};
    std::unique_ptr<kernels::TllmGenFmhaRunner> mContextRunner;
    /// The preprocessing kernel emits FP8 queries for FP8 and NVFP4 caches.
    kernels::Data_type mGenerationQDataType{};
    std::unique_ptr<kernels::TllmGenFmhaRunner> mGenerationRunner;
    /// Prepared BF16 queries can use the FP8 cache without quantizing the query.
    std::unique_ptr<kernels::TllmGenFmhaRunner> mBf16QueryFp8KvRunner;
};

/// fmha_v2 kernels: the context FMHA, and the MLA generation kernels over the paged latent cache.
template <typename AttentionVariant>
class FmhaV2Fmha final : public PhasedFmha<AttentionVariant>
{
public:
    explicit FmhaV2Fmha(AttentionVariant const& attention)
        : PhasedFmha<AttentionVariant>(attention)
    {
    }

    [[nodiscard]] static bool isAvailable(AttentionBase const& key);
    /// Whether an fmha_v2 context kernel exists for \p fixedParams.
    [[nodiscard]] static bool isContextSupported(kernels::MHARunnerFixedParams fixedParams);

    /// Whether init built a runner for the phase of this configuration.
    [[nodiscard]] bool hasKernels(bool isGen) const
    {
        return isGen ? mGenerationRunner != nullptr : mContextRunner != nullptr;
    }

    [[nodiscard]] bool isSupported(FmhaParams const& p, bool isGen) const override;
    void initContext(AttentionVariant const& op) override;
    void initGeneration(AttentionVariant const& op) override;
    [[nodiscard]] std::size_t getWorkspaceSize(
        AttentionVariant const& op, FmhaParams const& p, bool isGen) const override;
    void runContext(AttentionVariant const& op, FmhaParams const& p, cudaStream_t stream) override;
    void runGeneration(AttentionVariant const& op, FmhaParams const& p, cudaStream_t stream) override;

private:
    template <typename T>
    void runGenerationImpl(AttentionVariant const& op, FmhaParams const& p, cudaStream_t stream);

    std::unique_ptr<kernels::FusedMHARunnerV2> mContextRunner;
    std::unique_ptr<kernels::FusedMHARunnerV2> mGenerationRunner;
};

/// XQA generation kernels.
template <typename AttentionVariant>
class XqaFmha final : public PhasedFmha<AttentionVariant>
{
public:
    explicit XqaFmha(AttentionVariant const& attention)
        : PhasedFmha<AttentionVariant>(attention)
    {
    }

    [[nodiscard]] static bool isAvailable(AttentionBase const& key);

    /// Whether init built a runner for the phase of this configuration.
    [[nodiscard]] bool hasKernels(bool isGen) const
    {
        return isGen && mRunner != nullptr;
    }

    /// Whether the XQA kernels serve this call, without weighing them against MMHA.
    [[nodiscard]] bool isSupported(FmhaParams const& p, bool isGen) const override;
    /// Whether XQA is expected to outrun MMHA for this generation call's batch and history.
    [[nodiscard]] bool hasPerfGain(FmhaParams const& p) const override;
    void initGeneration(AttentionVariant const& op) override;
    /// Generation bytes of the XQA kernels, sized from the batch bound (sum of beam widths),
    /// num_gen_tokens and the block-table width.
    [[nodiscard]] std::size_t getWorkspaceSize(
        AttentionVariant const& op, FmhaParams const& p, bool isGen) const override;
    void runGeneration(AttentionVariant const& op, FmhaParams const& p, cudaStream_t stream) override;
    /// Compiles the XQA kernels this generation call would use, whichever library then runs it.
    /// Skipped while a stream is capturing; a launch still checks it.
    void prepareGeneration(AttentionVariant const& op, FmhaParams const& p) const;

private:
    /// The XQA parameters of this call; false when T has no XQA kernels.
    template <typename T>
    bool fillParams(
        AttentionVariant const& op, FmhaParams const& p, kernels::XQAParams& xqaParams, bool forConfigurePlugin) const;
    template <typename T>
    void runGenerationImpl(AttentionVariant const& op, FmhaParams const& p, cudaStream_t stream);
    /// Compiles the XQA kernels for a new execution mode or a wider beam than any prepared so far.
    template <typename T>
    void prepare(AttentionVariant const& op, FmhaParams const& p) const;

    std::unique_ptr<kernels::DecoderXQARunner> mRunner;
    using PrepareProfile = std::tuple<bool, bool, bool, std::int64_t, bool>;
    mutable std::map<PrepareProfile, std::int64_t> mPreparedBeamWidths;
};

/// FlashMLA generation kernels (SM90, 64-token pages, 576-wide latent heads).
class FlashMlaFmha final : public PhasedFmha<MLA>
{
public:
    explicit FlashMlaFmha(MLA const& attention)
        : PhasedFmha<MLA>(attention)
    {
    }

    [[nodiscard]] static bool isAvailable(AttentionBase const& key);
    /// The number of SM partitions the FlashMLA tile scheduler splits the work into.
    [[nodiscard]] static int getNumSmParts(int s_q, int numHeads, int numKvHeads, int multiProcessorCount);

    [[nodiscard]] bool isSupported(FmhaParams const& p, bool isGen) const override;
    [[nodiscard]] std::size_t getWorkspaceSize(MLA const& op, FmhaParams const& p, bool isGen) const override;
    void runGeneration(MLA const& op, FmhaParams const& p, cudaStream_t stream) override;

private:
    template <typename T>
    void runGenerationImpl(MLA const& op, FmhaParams const& p, cudaStream_t stream);
};

/// Masked multi-head attention: the generation fallback for every configuration XQA and
/// trtllm-gen decline.
class MmhaFmha final : public PhasedFmha<MHA>
{
public:
    explicit MmhaFmha(MHA const& attention)
        : PhasedFmha<MHA>(attention)
    {
    }

    [[nodiscard]] static bool isAvailable(AttentionBase const& key);

    /// Whether MMHA has kernels for the op's configuration: no speculative decoding, NVFP4 output or NVFP4 KV cache.
    [[nodiscard]] bool hasKernels() const;
    [[nodiscard]] bool isSupported(FmhaParams const& p, bool isGen) const override;
    void initGeneration(MHA const& op) override;
    [[nodiscard]] std::size_t getWorkspaceSize(MHA const& op, FmhaParams const& p, bool isGen) const override;
    void runGeneration(MHA const& op, FmhaParams const& p, cudaStream_t stream) override;

private:
    template <typename T>
    void runGenerationImpl(MHA const& op, FmhaParams const& p, cudaStream_t stream);
    [[nodiscard]] int getMaxNumSeqLenTile(MHA const& op, int batchBeamSize) const;

    static constexpr int kReservedMaxSeqLenTilePerSeq = 64;
    bool mForceMultiBlockWarned = false;
};

/// Unfused context attention over cuBLAS GEMMs and a masked softmax: the context fallback.
class UnfusedFmha final : public PhasedFmha<MHA>
{
public:
    explicit UnfusedFmha(MHA const& attention)
        : PhasedFmha<MHA>(attention)
    {
    }

    [[nodiscard]] static bool isAvailable(AttentionBase const& key);

    [[nodiscard]] bool isSupported(FmhaParams const& p, bool isGen) const override;
    void initContext(MHA const& op) override;
    [[nodiscard]] std::size_t getWorkspaceSize(MHA const& op, FmhaParams const& p, bool isGen) const override;
    void runContext(MHA const& op, FmhaParams const& p, cudaStream_t stream) override;

private:
    /// The op's fused context layout with the fused kernels' staging buffers replaced by the
    /// unfused path's: Q/K/V, QK and QKV staging, the attention mask and the padding offsets.
    [[nodiscard]] tensorrt_llm::common::op::AttentionContextWorkspaceLayout contextWorkspaceLayout(
        MHA const& op, FmhaParams const& p) const;
    template <typename T>
    void runContextImpl(MHA const& op, FmhaParams const& p, cudaStream_t stream);

    std::unique_ptr<tensorrt_llm::common::CublasMMWrapper> mCublasWrapper;
};

/// Bytes the XQA kernels need for \p maxNumTokens query tokens.
[[nodiscard]] std::size_t xqaKernelWorkspaceSize(
    int headSize, int numQHeads, int numKvHeads, bool isMLA, int maxNumTokens);
/// The alignment of the XQA kernel workspace.
[[nodiscard]] int xqaKernelWorkspaceAlignment(int headSize, int numQHeads, int numKvHeads);

// Host entry points exposed to Python via nanobind/thop/bindings.cpp.
[[nodiscard]] bool fallbackIsSupported(FmhaParams& p, bool isGen);
void fallbackRunContext(FmhaParams& p);
void fallbackRunGeneration(FmhaParams& p);

[[nodiscard]] bool trtllmGenIsSupported(FmhaParams& p, bool isGen);
void trtllmGenRunContext(FmhaParams& p);
void trtllmGenRunGeneration(FmhaParams& p);
void trtllmGenPrepareGenerationWorkspace(FmhaParams& p);

[[nodiscard]] bool fmhaV2IsSupported(FmhaParams& p, bool isGen);
void fmhaV2RunContext(FmhaParams& p);
void fmhaV2RunGeneration(FmhaParams& p);

/// The XQA entry points also serve an MHA generation call on MMHA when XQA has no perf gain for it or declines it.
[[nodiscard]] bool xqaIsSupported(FmhaParams& p, bool isGen);
void xqaRunGeneration(FmhaParams& p);

[[nodiscard]] bool flashMlaIsSupported(FmhaParams& p, bool isGen);
void flashMlaRunGeneration(FmhaParams& p);

[[nodiscard]] bool mmhaIsSupported(FmhaParams& p, bool isGen);
void mmhaRunGeneration(FmhaParams& p);

[[nodiscard]] bool unfusedIsSupported(FmhaParams& p, bool isGen);
void unfusedRunContext(FmhaParams& p);

extern template class TrtllmGenFmha<MHA>;
extern template class TrtllmGenFmha<MLA>;
extern template class FmhaV2Fmha<MHA>;
extern template class FmhaV2Fmha<MLA>;
extern template class XqaFmha<MHA>;
extern template class XqaFmha<MLA>;

} // namespace torch_ext

TRTLLM_NAMESPACE_END
