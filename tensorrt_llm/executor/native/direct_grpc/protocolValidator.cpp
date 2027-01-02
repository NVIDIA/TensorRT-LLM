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

#include "direct_grpc/protocolValidator.h"

#include <google/protobuf/message.h>
#include <google/protobuf/reflection.h>
#include <google/protobuf/unknown_field_set.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <unordered_set>
#include <utility>

namespace tensorrt_llm::executor::direct_grpc
{

namespace pbv1 = ::trtllm::engine::v1;

namespace
{

constexpr size_t kMaxRequestIdBytes = 128U;
constexpr size_t kMaxCacheSaltBytes = 256U;
constexpr size_t kDefaultMaxKvHintsBytes = 65536U;
constexpr size_t kMaxUnknownWalkDepth = 32U;
constexpr int32_t kNoStopTokenId = -1;
constexpr std::string_view kDisaggExtPrefix = "disagg.";
constexpr size_t kHmacSha256Bytes = 32U;
constexpr double kFloatRelTol = 1e-6;
constexpr double kFloatAbsTol = 1e-9;

bool floatApproxEqual(double a, double b) noexcept
{
    return std::fabs(a - b) <= std::max(kFloatAbsTol, kFloatRelTol * std::max(std::fabs(a), std::fabs(b)));
}

bool isStopTokenOutOfBounds(int32_t tokenId, uint32_t vocabSize) noexcept
{
    return tokenId < kNoStopTokenId || (tokenId >= 0 && vocabSize > 0U && static_cast<uint32_t>(tokenId) >= vocabSize);
}

ValidationError makeError(uint32_t index, uint64_t handle, pbv1::ErrorCode code, pbv1::RetryScope retryScope,
    std::string field, std::string message)
{
    return ValidationError{.index = index,
        .handle = handle,
        .code = code,
        .retryScope = retryScope,
        .field = std::move(field),
        .message = std::move(message)};
}

bool hasUnknownFieldsRecursive(google::protobuf::Message const& msg, std::string& pathOut, size_t depth = 0U)
{
    if (depth > kMaxUnknownWalkDepth)
    {
        pathOut = "<depth-limit>";
        return true;
    }
    auto const* refl = msg.GetReflection();
    if (refl == nullptr)
    {
        return false;
    }
    if (!refl->GetUnknownFields(msg).empty())
    {
        return true;
    }
    std::vector<google::protobuf::FieldDescriptor const*> fields;
    refl->ListFields(msg, &fields);
    for (auto const* fd : fields)
    {
        if (fd->cpp_type() != google::protobuf::FieldDescriptor::CPPTYPE_MESSAGE)
        {
            continue;
        }
        if (fd->is_repeated())
        {
            int const count = refl->FieldSize(msg, fd);
            for (int i = 0; i < count; ++i)
            {
                if (hasUnknownFieldsRecursive(refl->GetRepeatedMessage(msg, fd, i), pathOut, depth + 1U))
                {
                    pathOut = pathOut.empty() ? std::string(fd->name()) : std::string(fd->name()) + "." + pathOut;
                    return true;
                }
            }
        }
        else
        {
            if (hasUnknownFieldsRecursive(refl->GetMessage(msg, fd), pathOut, depth + 1U))
            {
                pathOut = pathOut.empty() ? std::string(fd->name()) : std::string(fd->name()) + "." + pathOut;
                return true;
            }
        }
    }
    return false;
}

constexpr size_t kMaxErrorEchoBytes = 64U;

std::string truncateForError(std::string_view raw)
{
    if (raw.size() <= kMaxErrorEchoBytes)
    {
        return std::string(raw);
    }
    return truncateUtf8(raw, kMaxErrorEchoBytes) + "...";
}

template <typename ScalarT, typename DomainProto>
std::optional<ValidationError> checkScalarDomain(
    uint32_t index, uint64_t handle, std::string_view fieldName, ScalarT value, DomainProto const& domain)
{
    if constexpr (std::is_floating_point_v<ScalarT>)
    {
        if (!std::isfinite(value))
        {
            return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE,
                std::string(fieldName), std::string(fieldName) + " must be finite");
        }
    }
    auto valuesMatch = [](ScalarT a, ScalarT b) noexcept -> bool
    {
        if constexpr (std::is_floating_point_v<ScalarT>)
        {
            return floatApproxEqual(a, b);
        }
        else
        {
            return a == b;
        }
    };
    switch (domain.kind())
    {
    case pbv1::PARAM_DOMAIN_KIND_UNSUPPORTED:
        return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE, std::string(fieldName),
            std::string(fieldName) + " is not supported by this engine");
    case pbv1::PARAM_DOMAIN_KIND_ANY: return std::nullopt;
    case pbv1::PARAM_DOMAIN_KIND_RANGE:
    {
        if (domain.has_min_value())
        {
            bool ok = (value >= domain.min_value());
            if constexpr (std::is_floating_point_v<ScalarT>)
            {
                ok = domain.min_exclusive() ? (value > domain.min_value()) : (value >= domain.min_value());
            }
            if (!ok)
            {
                return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE,
                    std::string(fieldName), std::string(fieldName) + " is below engine minimum");
            }
        }
        if (domain.has_max_value())
        {
            bool ok = (value <= domain.max_value());
            if constexpr (std::is_floating_point_v<ScalarT>)
            {
                ok = domain.max_exclusive() ? (value < domain.max_value()) : (value <= domain.max_value());
            }
            if (!ok)
            {
                return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE,
                    std::string(fieldName), std::string(fieldName) + " exceeds engine maximum");
            }
        }
        return std::nullopt;
    }
    case pbv1::PARAM_DOMAIN_KIND_VALUES:
    case pbv1::PARAM_DOMAIN_KIND_NO_EFFECT_ONLY:
    {
        for (auto const allowed : domain.values())
        {
            if (valuesMatch(value, static_cast<ScalarT>(allowed)))
            {
                return std::nullopt;
            }
        }
        if (domain.kind() == pbv1::PARAM_DOMAIN_KIND_NO_EFFECT_ONLY && domain.values().empty()
            && domain.has_default_value() && valuesMatch(value, static_cast<ScalarT>(domain.default_value())))
        {
            return std::nullopt;
        }
        return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE, std::string(fieldName),
            std::string(fieldName) + " value is not accepted by this engine");
    }
    default:
        return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE, std::string(fieldName),
            std::string(fieldName) + " has unknown ParamDomainKind");
    }
}

bool modelInputUsesV13(pbv1::ModelInput const& mi, std::string& fieldOut)
{
    switch (mi.value_case())
    {
    case pbv1::ModelInput::kExternalTensor: fieldOut = "mm.model_inputs.external_tensor"; return true;
    case pbv1::ModelInput::kEmbeddingIndex: fieldOut = "mm.model_inputs.embedding_index"; return true;
    case pbv1::ModelInput::kBytesValue: fieldOut = "mm.model_inputs.bytes_value"; return true;
    case pbv1::ModelInput::kSequence:
        for (auto const& elem : mi.sequence().values())
        {
            if (modelInputUsesV13(elem, fieldOut))
            {
                return true;
            }
        }
        return false;
    case pbv1::ModelInput::kMapping:
        for (auto const& entry : mi.mapping().entries())
        {
            if (modelInputUsesV13(entry, fieldOut))
            {
                return true;
            }
        }
        return false;
    default: return false;
    }
}

//! Enforce minor-version allowlist on incoming Request fields (never silently ignore effectiveMinor).
std::optional<ValidationError> checkMinorVersionAllowlist(
    pbv1::Request const& req, uint32_t index, uint64_t handle, uint32_t effectiveMinor)
{
    auto rejectMinor = [&](std::string field, uint32_t requiredMinor)
    {
        return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE, std::move(field),
            "Field requires protocol minor >= " + std::to_string(requiredMinor) + " (session effective minor is "
                + std::to_string(effectiveMinor) + ")");
    };

    if (effectiveMinor < 2U)
    {
        if (req.has_sampling())
        {
            if (req.sampling().has_watermarking())
            {
                return rejectMinor("sampling.watermarking", 2U);
            }
            if (!req.sampling().decoder_output_token_prefix().empty())
            {
                return rejectMinor("sampling.decoder_output_token_prefix", 2U);
            }
        }
        if (req.has_disagg() && req.disagg().prompt_tail_omitted_tokens() > 0U)
        {
            return rejectMinor("disagg.prompt_tail_omitted_tokens", 2U);
        }
    }

    if (effectiveMinor < 3U)
    {
        if (req.accepts_external_tensor_results())
        {
            return rejectMinor("accepts_external_tensor_results", 3U);
        }
        if (req.has_mm())
        {
            auto const& mm = req.mm();
            std::pair<bool, char const*> const mmV13Checks[] = {
                {!mm.embedding_items().empty(), "mm.embedding_items"},
                {mm.has_mrope_position_ids(), "mm.mrope_position_ids"},
                {mm.has_mrope_position_deltas(), "mm.mrope_position_deltas"},
                {mm.has_multimodal_input_layout(), "mm.multimodal_input_layout"},
                {!mm.multimodal_hashes().empty(), "mm.multimodal_hashes"},
                {!mm.disagg_embedding_handles().empty(), "mm.disagg_embedding_handles"},
                {mm.has_embedding_structure(), "mm.embedding_structure"},
                {mm.has_runtime(), "mm.runtime"},
                {mm.has_input_ids_start_offset(), "mm.input_ids_start_offset"},
                {mm.has_disagg_prompt_offsets(), "mm.disagg_prompt_offsets"},
                {mm.has_disagg_token_lengths(), "mm.disagg_token_lengths"},
                {mm.has_empty_disagg_embedding_handles(), "mm.has_empty_disagg_embedding_handles"},
                {mm.has_empty_multimodal_hashes(), "mm.has_empty_multimodal_hashes"},
            };
            for (auto const& [present, fieldName] : mmV13Checks)
            {
                if (present)
                {
                    return rejectMinor(fieldName, 3U);
                }
            }
            for (auto const& mi : mm.model_inputs())
            {
                std::string v13Field;
                if (modelInputUsesV13(mi, v13Field))
                {
                    return rejectMinor(std::move(v13Field), 3U);
                }
            }
        }
    }

    if (effectiveMinor < 4U && req.has_stop())
    {
        if (!req.stop().begin_suppress_token_ids().empty())
        {
            return rejectMinor("stop.begin_suppress_token_ids", 4U);
        }
        if (!req.stop().suppress_token_ids().empty())
        {
            return rejectMinor("stop.suppress_token_ids", 4U);
        }
    }

    if (effectiveMinor < 5U)
    {
        if (req.has_prompt_embeds())
        {
            return rejectMinor("prompt_embeds", 5U);
        }
        if (req.has_encoder_handoff())
        {
            return rejectMinor("encoder_handoff", 5U);
        }
        if (req.phase() == pbv1::PHASE_ENCODER_ONLY)
        {
            return rejectMinor("phase", 5U);
        }
        if (req.has_disagg() && req.disagg().has_extra())
        {
            return rejectMinor("disagg.extra", 5U);
        }
    }

    std::string unknownPath;
    if (hasUnknownFieldsRecursive(req, unknownPath))
    {
        return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE,
            unknownPath.empty() ? "request" : unknownPath,
            "Request contains unknown protobuf fields unsupported by protocol version 1."
                + std::to_string(effectiveMinor));
    }
    return std::nullopt;
}

std::optional<ValidationError> validateSampling(
    pbv1::Request const& req, pbv1::Capabilities const& caps, uint32_t index, uint64_t handle)
{
    if (!req.has_sampling())
    {
        return std::nullopt;
    }
    auto const& s = req.sampling();
    auto const& sc = caps.sampling();
    auto const& bc = caps.beam();
    uint32_t const numSeq = (s.num_sequences() == 0U) ? 1U : s.num_sequences();
    bool const isBeam = s.use_beam_search() || s.beam_width() > 1U || !s.beam_width_array().empty();

    if (numSeq > 1U)
    {
        uint32_t const maxSeq = (sc.max_num_sequences() == 0U) ? 1U : sc.max_num_sequences();
        if (numSeq > maxSeq)
        {
            return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE,
                "sampling.num_sequences", "num_sequences exceeds engine max_num_sequences");
        }
        if (isBeam)
        {
            return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE,
                "sampling.num_sequences", "num_sequences must be 1 when beam search is enabled");
        }
    }

    if (isBeam)
    {
        if (bc.max_beam_width() <= 1U)
        {
            return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE, "sampling.beam_width",
                "Beam search is not supported by this engine");
        }
        uint32_t const effBw = (s.beam_width() > 0U) ? s.beam_width() : 1U;
        if (s.beam_width() > bc.max_beam_width())
        {
            return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE, "sampling.beam_width",
                "beam_width exceeds engine max_beam_width");
        }
        if (bc.has_beam_width())
        {
            if (auto err = checkScalarDomain(index, handle, "sampling.beam_width", effBw, bc.beam_width()))
            {
                return err;
            }
        }
        if (!s.beam_width_array().empty())
        {
            if (!bc.width_array())
            {
                return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE,
                    "sampling.beam_width_array", "beam_width_array is not supported by this engine");
            }
            uint32_t prev = 0U;
            for (uint32_t const w : s.beam_width_array())
            {
                if (w == 0U || w > bc.max_beam_width() || w < prev)
                {
                    return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE,
                        "sampling.beam_width_array",
                        "beam_width_array must be positive, non-decreasing, and <= max_beam_width");
                }
                prev = w;
            }
        }
        if (s.has_num_return_beams())
        {
            uint32_t const limit = (s.beam_width() > 0U) ? s.beam_width() : bc.max_beam_width();
            if (s.num_return_beams() == 0U || s.num_return_beams() > limit)
            {
                return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE,
                    "sampling.num_return_beams", "num_return_beams must be in [1, beam_width]");
            }
        }
    }
    else if (s.has_num_return_beams())
    {
        return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE,
            "sampling.num_return_beams", "num_return_beams requires beam search");
    }

    if (s.has_temperature() && (!std::isfinite(s.temperature()) || s.temperature() < 0.0F))
    {
        return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE,
            "sampling.temperature", "temperature must be finite and >= 0");
    }
    if (s.has_top_p() && (!std::isfinite(s.top_p()) || s.top_p() <= 0.0F || s.top_p() > 1.0F))
    {
        return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE, "sampling.top_p",
            "top_p must be finite and in (0, 1]");
    }
    if (s.has_min_p() && (!std::isfinite(s.min_p()) || s.min_p() < 0.0F || s.min_p() > 1.0F))
    {
        return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE, "sampling.min_p",
            "min_p must be finite and in [0, 1]");
    }
    std::optional<ValidationError> domErr;
    auto checkIf = [&](bool present, std::string_view fieldName, auto value, auto const& domain) -> bool
    {
        if (present)
        {
            domErr = checkScalarDomain(index, handle, fieldName, value, domain);
        }
        return domErr.has_value();
    };
    if (checkIf(s.has_temperature(), "sampling.temperature", s.temperature(), sc.temperature())
        || checkIf(s.has_top_k(), "sampling.top_k", s.top_k(), sc.top_k())
        || checkIf(s.has_top_p(), "sampling.top_p", s.top_p(), sc.top_p())
        || checkIf(s.has_top_p_decay(), "sampling.top_p_decay", s.top_p_decay(), sc.top_p_decay())
        || checkIf(s.has_top_p_min(), "sampling.top_p_min", s.top_p_min(), sc.top_p_min())
        || checkIf(s.has_top_p_reset_ids(), "sampling.top_p_reset_ids", s.top_p_reset_ids(), sc.top_p_reset_ids())
        || checkIf(s.has_min_p(), "sampling.min_p", s.min_p(), sc.min_p())
        || checkIf(s.has_seed(), "sampling.seed", s.seed(), sc.seed())
        || checkIf(
            s.has_repetition_penalty(), "sampling.repetition_penalty", s.repetition_penalty(), sc.repetition_penalty())
        || checkIf(s.has_presence_penalty(), "sampling.presence_penalty", s.presence_penalty(), sc.presence_penalty())
        || checkIf(
            s.has_frequency_penalty(), "sampling.frequency_penalty", s.frequency_penalty(), sc.frequency_penalty())
        || checkIf(s.has_prompt_ignore_length(), "sampling.prompt_ignore_length", s.prompt_ignore_length(),
            sc.prompt_ignore_length())
        || checkIf(s.has_no_repeat_ngram_size(), "sampling.no_repeat_ngram_size", s.no_repeat_ngram_size(),
            sc.no_repeat_ngram_size())
        || checkIf(s.has_length_penalty(), "sampling.length_penalty", s.length_penalty(), bc.length_penalty())
        || checkIf(s.has_early_stopping(), "sampling.early_stopping", s.early_stopping(), bc.early_stopping())
        || checkIf(s.has_beam_search_diversity_rate(), "sampling.beam_search_diversity_rate",
            s.beam_search_diversity_rate(), bc.diversity_rate()))
    {
        return domErr;
    }
    if (!s.logit_bias().empty())
    {
        if (!sc.logit_bias().supported())
        {
            return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE, "sampling.logit_bias",
                "logit_bias is not supported by this engine");
        }
        if (sc.logit_bias().max_entries() > 0U
            && static_cast<uint32_t>(s.logit_bias().size()) > sc.logit_bias().max_entries())
        {
            return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE, "sampling.logit_bias",
                "logit_bias entry count exceeds engine max_entries");
        }
        std::unordered_set<int32_t> seenTokens;
        seenTokens.reserve(static_cast<size_t>(s.logit_bias().size()));
        uint32_t const vocabSize = caps.model().vocab_size();
        for (auto const& lb : s.logit_bias())
        {
            if (lb.token_id() < 0 || (vocabSize > 0U && static_cast<uint32_t>(lb.token_id()) >= vocabSize))
            {
                return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE,
                    "sampling.logit_bias", "logit_bias token_id out of vocab bounds");
            }
            if (!std::isfinite(lb.bias()))
            {
                return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE,
                    "sampling.logit_bias", "logit_bias value must be finite");
            }
            if (!seenTokens.insert(lb.token_id()).second)
            {
                return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE,
                    "sampling.logit_bias", "duplicate token_id in logit_bias");
            }
        }
    }
    if (s.logprobs_mode() != pbv1::LOGPROBS_MODE_UNSPECIFIED)
    {
        auto const& modes = caps.logprobs().modes();
        if (std::find(modes.begin(), modes.end(), s.logprobs_mode()) == modes.end())
        {
            return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE,
                "sampling.logprobs_mode", "logprobs_mode is not supported by this engine");
        }
    }
    return std::nullopt;
}

std::optional<ValidationError> validateStop(
    pbv1::Request const& req, pbv1::Capabilities const& caps, uint32_t index, uint64_t handle)
{
    if (!req.has_stop() || !req.stop().has_end_id())
    {
        return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE, "stop.end_id",
            "stop.end_id is required");
    }
    auto const& st = req.stop();
    auto const& sc = caps.stop();
    uint32_t const vocabSize = caps.model().vocab_size();
    if (isStopTokenOutOfBounds(st.end_id(), vocabSize))
    {
        return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE, "stop.end_id",
            "stop.end_id out of vocab bounds");
    }
    if (st.has_pad_id() && isStopTokenOutOfBounds(st.pad_id(), vocabSize))
    {
        return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE, "stop.pad_id",
            "stop.pad_id out of vocab bounds");
    }
    if (st.has_max_tokens() && st.max_tokens() == 0U)
    {
        return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE, "stop.max_tokens",
            "stop.max_tokens must be >= 1 when explicitly set");
    }
    if (st.has_min_tokens())
    {
        if (auto err = checkScalarDomain(index, handle, "stop.min_tokens", st.min_tokens(), sc.min_tokens()))
        {
            return err;
        }
        if (st.has_max_tokens() && st.min_tokens() > st.max_tokens())
        {
            return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE,
                "stop.min_tokens", "stop.min_tokens must not exceed stop.max_tokens");
        }
    }
    auto validateWordSeqs = [&](auto const& seqs, std::string_view fieldName, bool supported, uint32_t maxCount,
                                uint32_t maxLen) -> std::optional<ValidationError>
    {
        if (seqs.empty())
        {
            return std::nullopt;
        }
        if (!supported)
        {
            return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE,
                std::string(fieldName), std::string(fieldName) + " is not supported by this engine");
        }
        if (maxCount > 0U && static_cast<uint32_t>(seqs.size()) > maxCount)
        {
            return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE,
                std::string(fieldName), std::string(fieldName) + " count exceeds limit");
        }
        for (auto const& seq : seqs)
        {
            if (seq.tokens().empty())
            {
                return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE,
                    std::string(fieldName), std::string(fieldName) + " entry must not be empty");
            }
            if (maxLen > 0U && static_cast<uint32_t>(seq.tokens().size()) > maxLen)
            {
                return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE,
                    std::string(fieldName), std::string(fieldName) + " entry length exceeds limit");
            }
        }
        return std::nullopt;
    };
    if (auto err = validateWordSeqs(
            st.sequences(), "stop.sequences", sc.max_sequences() > 0U, sc.max_sequences(), sc.max_sequence_len()))
    {
        return err;
    }
    uint32_t const maxBad = sc.max_bad_sequences() > 0U ? sc.max_bad_sequences() : sc.max_sequences();
    uint32_t const maxBadLen = sc.max_bad_sequence_len() > 0U ? sc.max_bad_sequence_len() : sc.max_sequence_len();
    if (auto err = validateWordSeqs(st.bad_sequences(), "stop.bad_sequences", sc.bad_sequences(), maxBad, maxBadLen))
    {
        return err;
    }
    auto validateSuppressTokens
        = [&](auto const& tokenIds, std::string_view fieldName) -> std::optional<ValidationError>
    {
        if (static_cast<size_t>(tokenIds.size()) > kMaxSuppressTokenIds)
        {
            return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE,
                std::string(fieldName),
                std::string(fieldName) + " exceeds maximum length of " + std::to_string(kMaxSuppressTokenIds));
        }
        for (int32_t const tokenId : tokenIds)
        {
            if (tokenId < 0 || (vocabSize > 0U && static_cast<uint32_t>(tokenId) >= vocabSize))
            {
                return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE,
                    std::string(fieldName),
                    std::string(fieldName) + " contains invalid token ID " + std::to_string(tokenId));
            }
        }
        return std::nullopt;
    };
    if (auto err = validateSuppressTokens(st.begin_suppress_token_ids(), "stop.begin_suppress_token_ids"))
    {
        return err;
    }
    if (auto err = validateSuppressTokens(st.suppress_token_ids(), "stop.suppress_token_ids"))
    {
        return err;
    }
    return std::nullopt;
}

pbv1::TypedValueKind typedValueKindOf(pbv1::TypedValue const& val) noexcept
{
    switch (val.value_case())
    {
    case pbv1::TypedValue::kBoolValue: return pbv1::TYPED_VALUE_KIND_BOOL;
    case pbv1::TypedValue::kI64Value: return pbv1::TYPED_VALUE_KIND_I64;
    case pbv1::TypedValue::kF64Value: return pbv1::TYPED_VALUE_KIND_F64;
    case pbv1::TypedValue::kStringValue: return pbv1::TYPED_VALUE_KIND_STRING;
    case pbv1::TypedValue::kBytesValue: return pbv1::TYPED_VALUE_KIND_BYTES;
    case pbv1::TypedValue::kI64List: return pbv1::TYPED_VALUE_KIND_I64_LIST;
    case pbv1::TypedValue::kF64List: return pbv1::TYPED_VALUE_KIND_F64_LIST;
    case pbv1::TypedValue::kJson: return pbv1::TYPED_VALUE_KIND_JSON;
    default: return pbv1::TYPED_VALUE_KIND_UNSPECIFIED;
    }
}

std::optional<ValidationError> validateDisaggExtra(
    pbv1::TypedExtension const& ext, pbv1::Capabilities const& caps, uint32_t index, uint64_t handle)
{
    std::string_view const nsName = ext.ext_namespace();
    if (!nsName.starts_with(kDisaggExtPrefix) || nsName.size() <= kDisaggExtPrefix.size())
    {
        return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE, "disagg.extra",
            "DisaggParams.extra requires a non-empty 'disagg.*' namespace");
    }
    pbv1::ExtensionNamespaceSpec const* nsSpec = nullptr;
    if (caps.has_ext())
    {
        for (auto const& candidate : caps.ext().namespaces())
        {
            if (candidate.ext_namespace() == nsName)
            {
                nsSpec = &candidate;
                break;
            }
        }
    }
    if (nsSpec == nullptr)
    {
        return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE, "disagg.extra",
            "Unregistered disaggregated extension namespace");
    }
    if (caps.ext().max_bytes() > 0U && ext.ByteSizeLong() > caps.ext().max_bytes())
    {
        return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE, "disagg.extra",
            "DisaggParams.extra exceeds Capabilities.ext.max_bytes");
    }
    std::unordered_set<std::string_view> seenKeys;
    seenKeys.reserve(static_cast<size_t>(ext.entries_size()));
    for (auto const& entry : ext.entries())
    {
        if (!seenKeys.insert(entry.key()).second)
        {
            return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE,
                std::string(nsName) + "." + truncateForError(entry.key()), "Duplicate key in DisaggParams.extra");
        }
        pbv1::ExtensionKeySpec const* keySpec = nullptr;
        for (auto const& candidate : nsSpec->keys())
        {
            if (candidate.key() == entry.key())
            {
                keySpec = &candidate;
                break;
            }
        }
        pbv1::TypedValueKind const actualKind = typedValueKindOf(entry.value());
        if (keySpec == nullptr || actualKind == pbv1::TYPED_VALUE_KIND_UNSPECIFIED || keySpec->kind() != actualKind)
        {
            return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE,
                std::string(nsName) + "." + truncateForError(entry.key()),
                "Unregistered key or value kind in DisaggParams.extra");
        }
    }
    return std::nullopt;
}

std::optional<ValidationError> validateEncoderHandoff(
    pbv1::Request const& req, pbv1::Capabilities const& caps, uint32_t index, uint64_t handle)
{
    if (req.phase() != pbv1::PHASE_AGGREGATED && req.phase() != pbv1::PHASE_CONTEXT_ONLY)
    {
        return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE, "encoder_handoff",
            "Request.encoder_handoff is only valid for PHASE_AGGREGATED or PHASE_CONTEXT_ONLY");
    }
    if (!caps.has_disagg() || !caps.disagg().encoder_handoff_consumer())
    {
        return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE, "encoder_handoff",
            "encoder_handoff is not supported by this engine");
    }
    auto const& signedEnc = req.encoder_handoff();
    if (caps.disagg().max_handoff_bytes() > 0U && signedEnc.ByteSizeLong() > caps.disagg().max_handoff_bytes())
    {
        return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED_IN_DISAGG, pbv1::RETRY_SCOPE_NONE,
            "encoder_handoff", "SignedEncoderHandoff exceeds Capabilities.disagg.max_handoff_bytes");
    }
    if (!signedEnc.key_id().empty() && signedEnc.mac().empty())
    {
        return makeError(index, handle, pbv1::ERROR_CODE_HANDOFF_INVALID, pbv1::RETRY_SCOPE_NONE, "encoder_handoff",
            "SignedEncoderHandoff carries key_id with empty mac");
    }
    pbv1::IntegrityScheme const scheme
        = caps.disagg().has_integrity() ? caps.disagg().integrity().scheme() : pbv1::INTEGRITY_SCHEME_NONE;
    switch (scheme)
    {
    case pbv1::INTEGRITY_SCHEME_NONE:
        if (!signedEnc.mac().empty())
        {
            return makeError(index, handle, pbv1::ERROR_CODE_HANDOFF_INVALID, pbv1::RETRY_SCOPE_NONE, "encoder_handoff",
                "SignedEncoderHandoff must have empty mac when IntegrityScheme is NONE");
        }
        break;
    case pbv1::INTEGRITY_SCHEME_HMAC_SHA256:
    {
        if (signedEnc.mac().size() != kHmacSha256Bytes || signedEnc.key_id().empty())
        {
            return makeError(index, handle, pbv1::ERROR_CODE_HANDOFF_INVALID, pbv1::RETRY_SCOPE_NONE, "encoder_handoff",
                "SignedEncoderHandoff requires a 32-byte HMAC mac and non-empty key_id");
        }
        auto const& keyIds = caps.disagg().integrity().key_ids();
        if (!keyIds.empty() && std::find(keyIds.begin(), keyIds.end(), signedEnc.key_id()) == keyIds.end())
        {
            return makeError(index, handle, pbv1::ERROR_CODE_HANDOFF_INVALID, pbv1::RETRY_SCOPE_NONE, "encoder_handoff",
                "SignedEncoderHandoff key_id is not recognized by this engine");
        }
        break;
    }
    default:
        return makeError(index, handle, pbv1::ERROR_CODE_HANDOFF_INVALID, pbv1::RETRY_SCOPE_NONE, "encoder_handoff",
            "Unsupported IntegrityScheme for SignedEncoderHandoff");
    }
    return std::nullopt;
}

std::optional<ValidationError> validateOutputAndExtras(
    pbv1::Request const& req, pbv1::Capabilities const& caps, uint32_t index, uint64_t handle)
{
    if (req.has_output())
    {
        auto const& out = req.output();
        auto const& lc = caps.logprobs();
        if (out.has_logprobs() && (!lc.has_max_top_k() || out.logprobs() > lc.max_top_k()))
        {
            return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE, "output.logprobs",
                "output.logprobs exceeds engine max_top_k or is unsupported");
        }
        bool const wantRank = out.has_logprobs() ? (!out.has_logprob_rank() || out.logprob_rank())
                                                 : (out.has_logprob_rank() && out.logprob_rank());
        if (wantRank && !lc.rank())
        {
            return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE, "output.logprob_rank",
                "output.logprob_rank is not supported by this engine");
        }
        if (out.has_prompt_logprobs() && (!lc.prompt().supported() || out.prompt_logprobs() > lc.prompt().max_top_k()))
        {
            return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE,
                "output.prompt_logprobs", "output.prompt_logprobs is unsupported or exceeds max_top_k");
        }
        bool const wantPromptRank = out.has_prompt_logprobs()
            ? (out.has_prompt_logprob_rank() ? out.prompt_logprob_rank()
                                             : (!out.has_logprob_rank() || out.logprob_rank()))
            : (out.has_prompt_logprob_rank() && out.prompt_logprob_rank());
        if (wantPromptRank && !lc.rank())
        {
            return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE,
                "output.prompt_logprob_rank", "output.prompt_logprob_rank is not supported by this engine");
        }
        auto checkBoolCaps = [&](auto const& flags) -> std::optional<ValidationError>
        {
            for (auto const& [requested, supported, fieldName] : flags)
            {
                if (requested && !supported)
                {
                    return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE, fieldName,
                        std::string(fieldName) + " is not supported");
                }
            }
            return std::nullopt;
        };
        if (out.has_tensors())
        {
            auto const& t = out.tensors();
            auto const& oc = caps.outputs();
            std::tuple<bool, bool, char const*> const tensorCaps[] = {
                {t.context_logits(), oc.context_logits(), "output.tensors.context_logits"},
                {t.generation_logits(), oc.generation_logits(), "output.tensors.generation_logits"},
                {t.encoder_output(), oc.encoder_output(), "output.tensors.encoder_output"},
                {t.routed_experts(), oc.routed_experts(), "output.tensors.routed_experts"},
            };
            if (auto err = checkBoolCaps(tensorCaps))
            {
                return err;
            }
            auto hasAdditional = [&](std::string const& name, pbv1::AdditionalOutputAxis axis) -> bool
            {
                for (auto const& spec : oc.additional_names())
                {
                    if (spec.name() == name && spec.axis() == axis)
                    {
                        return true;
                    }
                }
                return false;
            };
            for (auto const& name : t.additional_context())
            {
                if (!hasAdditional(name, pbv1::ADDITIONAL_OUTPUT_AXIS_CONTEXT))
                {
                    return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE,
                        "output.tensors.additional_context",
                        "Unregistered additional_context output: " + truncateForError(name));
                }
            }
            for (auto const& name : t.additional_generation())
            {
                if (!hasAdditional(name, pbv1::ADDITIONAL_OUTPUT_AXIS_GENERATION))
                {
                    return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE,
                        "output.tensors.additional_generation",
                        "Unregistered additional_generation output: " + truncateForError(name));
                }
            }
        }
        if (out.has_metrics())
        {
            auto const& m = out.metrics();
            auto const& mc = caps.metrics();
            std::tuple<bool, bool, char const*> const metricCaps[] = {
                {m.perf(), mc.perf(), "output.metrics.perf"},
                {m.time_breakdown(), mc.time_breakdown(), "output.metrics.time_breakdown"},
                {m.decoding_stats(), mc.decoding_stats(), "output.metrics.decoding_stats"},
            };
            if (auto err = checkBoolCaps(metricCaps))
            {
                return err;
            }
        }
        if (out.return_expanded_prompt())
        {
            auto const& modes = caps.mm().modes();
            if (std::find(modes.begin(), modes.end(), pbv1::MULTIMODAL_MODE_MEDIA) == modes.end())
            {
                return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE,
                    "output.return_expanded_prompt", "return_expanded_prompt requires MEDIA multimodal mode");
            }
        }
    }

    if (req.has_guided() && req.guided().kind_case() != pbv1::GuidedDecoding::KIND_NOT_SET)
    {
        pbv1::GuidedDecodingKind needed = pbv1::GUIDED_DECODING_KIND_UNSPECIFIED;
        std::string fieldName = "guided";
        switch (req.guided().kind_case())
        {
        case pbv1::GuidedDecoding::kJsonSchema:
            needed = pbv1::GUIDED_DECODING_KIND_JSON_SCHEMA;
            fieldName = "guided.json_schema";
            break;
        case pbv1::GuidedDecoding::kJsonObject:
            needed = pbv1::GUIDED_DECODING_KIND_JSON_OBJECT;
            fieldName = "guided.json_object";
            if (!req.guided().json_object())
            {
                return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE, fieldName,
                    "guided.json_object must be true when set");
            }
            break;
        case pbv1::GuidedDecoding::kRegex:
            needed = pbv1::GUIDED_DECODING_KIND_REGEX;
            fieldName = "guided.regex";
            break;
        case pbv1::GuidedDecoding::kEbnfGrammar:
            needed = pbv1::GUIDED_DECODING_KIND_EBNF_GRAMMAR;
            fieldName = "guided.ebnf_grammar";
            break;
        case pbv1::GuidedDecoding::kStructuralTag:
            needed = pbv1::GUIDED_DECODING_KIND_STRUCTURAL_TAG;
            fieldName = "guided.structural_tag";
            break;
        case pbv1::GuidedDecoding::kChoice:
            needed = pbv1::GUIDED_DECODING_KIND_CHOICE;
            fieldName = "guided.choice";
            if (req.guided().choice().choices().empty())
            {
                return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE, fieldName,
                    "guided.choice must contain at least one choice");
            }
            break;
        default: break;
        }
        auto const& kinds = caps.guided().kinds();
        if (std::find(kinds.begin(), kinds.end(), needed) == kinds.end())
        {
            return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE, std::move(fieldName),
                "Guided decoding kind is not supported by this engine");
        }
    }

    if (!req.logits_processors().empty())
    {
        auto const& registered = caps.proc().registered_names();
        for (auto const& name : req.logits_processors())
        {
            if (std::find(registered.begin(), registered.end(), name) == registered.end())
            {
                return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE,
                    "logits_processors", "Unregistered logits processor: " + truncateForError(name));
            }
        }
    }

    if (req.has_lora())
    {
        auto const& lc = caps.lora();
        if (!lc.supported())
        {
            return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE, "lora",
                "LoRA is not supported by this engine");
        }
        if (req.lora().has_path() && !lc.path_loading())
        {
            return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE, "lora.path",
                "LoRA path loading on first use is not supported");
        }
        if (!req.lora().has_path())
        {
            bool found = false;
            for (auto const& loaded : lc.loaded())
            {
                if (loaded.adapter_id() == req.lora().adapter_id())
                {
                    found = true;
                    break;
                }
            }
            if (!found)
            {
                return makeError(index, handle, pbv1::ERROR_CODE_LORA_NOT_LOADED, pbv1::RETRY_SCOPE_NONE,
                    "lora.adapter_id", "Referenced LoRA adapter is not preloaded");
            }
        }
    }

    if (req.has_sched())
    {
        auto const& sh = req.sched();
        auto const& shc = caps.sched();
        if (sh.has_priority())
        {
            if (!std::isfinite(sh.priority()) || sh.priority() < 0.0F || sh.priority() > 1.0F)
            {
                return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE,
                    "sched.priority", "sched.priority must be finite and in [0, 1]");
            }
            if (!shc.priority().supported())
            {
                return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE, "sched.priority",
                    "sched.priority is not supported");
            }
        }
        if (sh.has_attention_dp_rank() || sh.has_attention_dp_relax())
        {
            if (!shc.dp_targeting())
            {
                return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE,
                    "sched.attention_dp_rank", "attention DP targeting is not supported");
            }
            uint32_t const dpSize = caps.parallel().attention_dp_size();
            if (sh.has_attention_dp_rank() && dpSize > 0U && sh.attention_dp_rank() >= dpSize)
            {
                return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE,
                    "sched.attention_dp_rank", "attention_dp_rank out of range");
            }
        }
        if (!sh.agent_hierarchy().empty() && !shc.agent_hierarchy())
        {
            return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE,
                "sched.agent_hierarchy", "agent_hierarchy is not supported");
        }
        if (sh.has_subagent_affinity_id() && !shc.subagent_affinity())
        {
            return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE,
                "sched.subagent_affinity_id", "subagent_affinity_id is not supported");
        }
        if (sh.has_conversation_id())
        {
            if (sh.conversation_id().empty())
            {
                return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE,
                    "sched.conversation_id", "conversation_id must not be empty");
            }
            if (!shc.conversation_id())
            {
                return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE,
                    "sched.conversation_id", "conversation_id is not supported");
            }
        }
    }

    if (req.has_queue_age_us() && !caps.sched().queue_age())
    {
        return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE, "queue_age_us",
            "queue_age_us is not supported");
    }

    if (req.has_kv())
    {
        auto const& kv = req.kv();
        auto const& kvc = caps.kv();
        if (kv.has_cache_salt())
        {
            if (!kvc.cache_salt())
            {
                return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE, "kv.cache_salt",
                    "kv.cache_salt is not supported");
            }
            if (kv.cache_salt().size() > kMaxCacheSaltBytes)
            {
                return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE,
                    "kv.cache_salt", "kv.cache_salt exceeds 256 bytes");
            }
        }
        if (kv.has_retention())
        {
            if (!kvc.retention())
            {
                return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE, "kv.retention",
                    "kv.retention is not supported");
            }
            auto const tm = kv.retention().transfer_mode();
            if (tm != pbv1::KV_TRANSFER_MODE_DRAM && tm != pbv1::KV_TRANSFER_MODE_GDS
                && tm != pbv1::KV_TRANSFER_MODE_POSIX_DEBUG_FALLBACK)
            {
                return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE,
                    "kv.retention.transfer_mode", "unsupported kv.retention.transfer_mode enum value");
            }
            if (kv.retention().decode_priority() > 100U)
            {
                return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE,
                    "kv.retention.decode_priority", "decode_priority must be in [0, 100]");
            }
            for (auto const& rng : kv.retention().ranges())
            {
                if (rng.priority() > 100U || (rng.has_token_end() && rng.token_end() < rng.token_start()))
                {
                    return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE,
                        "kv.retention.ranges", "invalid token retention range or priority");
                }
            }
        }
        if (kv.has_hints())
        {
            auto const& versions = kvc.hints().versions();
            if (versions.empty()
                || std::find(versions.begin(), versions.end(), kv.hints().protocol_version()) == versions.end())
            {
                return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE, "kv.hints",
                    "kv.hints protocol_version is not supported");
            }
            uint32_t const maxHintsBytes = kvc.hints().max_bytes() > 0U
                ? kvc.hints().max_bytes()
                : static_cast<uint32_t>(kDefaultMaxKvHintsBytes);
            if (kv.hints().ByteSizeLong() > maxHintsBytes)
            {
                return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE, "kv.hints",
                    "kv.hints exceeds max_bytes");
            }
        }
    }

    if (req.has_mm())
    {
        auto const& mm = req.mm();
        if (mm.mode() != pbv1::MULTIMODAL_MODE_NONE)
        {
            auto const& modes = caps.mm().modes();
            if (std::find(modes.begin(), modes.end(), mm.mode()) == modes.end())
            {
                return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE, "mm.mode",
                    "Multimodal mode is not supported by this engine");
            }
        }
        else if (mm.ByteSizeLong() > 0U)
        {
            return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE, "mm.mode",
                "Multimodal payload fields require a non-NONE mm.mode");
        }
    }

    if (req.has_prompt_embeds())
    {
        if (req.phase() == pbv1::PHASE_ENCODER_ONLY)
        {
            return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE, "prompt_embeds",
                "prompt_embeds is not valid for PHASE_ENCODER_ONLY");
        }
        if (!caps.has_model() || !caps.model().prompt_embeds())
        {
            return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE, "prompt_embeds",
                "prompt_embeds is not supported by this engine");
        }
        if (req.phase() != pbv1::PHASE_AGGREGATED && (!caps.has_disagg() || !caps.disagg().prompt_embeds_handoff()))
        {
            return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED_IN_DISAGG, pbv1::RETRY_SCOPE_NONE,
                "prompt_embeds", "prompt_embeds_handoff is not supported by this engine");
        }
    }

    if (req.has_encoder_handoff())
    {
        if (auto err = validateEncoderHandoff(req, caps, index, handle))
        {
            return err;
        }
    }

    if (req.has_disagg() && req.disagg().has_extra())
    {
        if (auto err = validateDisaggExtra(req.disagg().extra(), caps, index, handle))
        {
            return err;
        }
    }
    return std::nullopt;
}

} // namespace

NegotiatedVersion negotiateProtocolVersion(pbv1::ProtocolVersion const& clientVersion)
{
    if (clientVersion.major() != kDirectProtocolMajor)
    {
        return NegotiatedVersion{.ok = false,
            .major = kDirectProtocolMajor,
            .effectiveMinor = 0U,
            .errorMessage = "Unsupported protocol major version " + std::to_string(clientVersion.major())
                + "; expected " + std::to_string(kDirectProtocolMajor)};
    }
    return NegotiatedVersion{.ok = true,
        .major = kDirectProtocolMajor,
        .effectiveMinor = std::min(clientVersion.minor(), kDirectProtocolMinor),
        .errorMessage = {}};
}

pbv1::ErrorCode sanitizeErrorCodeForMinor(pbv1::ErrorCode code, uint32_t effectiveMinor) noexcept
{
    if (code == pbv1::ERROR_CODE_UNSPECIFIED)
    {
        return pbv1::ERROR_CODE_INTERNAL;
    }
    if (effectiveMinor < 2U && code == pbv1::ERROR_CODE_FAILED_PRECONDITION)
    {
        return pbv1::ERROR_CODE_INTERNAL;
    }
    return code;
}

pbv1::RetryScope retryScopeForPhase(pbv1::Phase phase, bool retryable) noexcept
{
    if (!retryable)
    {
        return pbv1::RETRY_SCOPE_NONE;
    }
    if (phase == pbv1::PHASE_CONTEXT_ONLY)
    {
        return pbv1::RETRY_SCOPE_NEW_DISAGG_ID;
    }
    if (phase == pbv1::PHASE_GENERATION_ONLY)
    {
        return pbv1::RETRY_SCOPE_FROM_PREFILL;
    }
    return pbv1::RETRY_SCOPE_SAME_REQUEST;
}

ProtocolValidator::ProtocolValidator(pbv1::Capabilities capabilities)
    : mCaps(std::move(capabilities))
{
}

void ProtocolValidator::setCapabilities(pbv1::Capabilities capabilities)
{
    mCaps = std::move(capabilities);
}

pbv1::Capabilities const& ProtocolValidator::capabilities() const noexcept
{
    return mCaps;
}

pbv1::Capabilities ProtocolValidator::filterCapabilitiesForMinor(uint32_t effectiveMinor) const
{
    pbv1::Capabilities filtered = mCaps;
    if (effectiveMinor < 3U && filtered.has_mm())
    {
        auto* mm = filtered.mutable_mm();
        google::protobuf::RepeatedPtrField<pbv1::ModelInputSpec> kept;
        for (auto const& spec : mm->model_input_names())
        {
            if (spec.kind() != pbv1::MODEL_INPUT_VALUE_KIND_EXTERNAL_TENSOR
                && spec.kind() != pbv1::MODEL_INPUT_VALUE_KIND_BYTES)
            {
                *kept.Add() = spec;
            }
        }
        mm->mutable_model_input_names()->Swap(&kept);
    }
    if (effectiveMinor < 5U)
    {
        if (filtered.has_model())
        {
            filtered.mutable_model()->set_prompt_embeds(false);
        }
        if (filtered.has_disagg())
        {
            auto* d = filtered.mutable_disagg();
            google::protobuf::RepeatedField<int> keptPhases;
            for (int const phase : d->phases())
            {
                if (phase != static_cast<int>(pbv1::PHASE_ENCODER_ONLY))
                {
                    keptPhases.Add(phase);
                }
            }
            d->mutable_phases()->Swap(&keptPhases);
            d->set_encoder_disagg(false);
            d->set_min_prompt_tail_tokens(0U);
            d->set_prompt_embeds_handoff(false);
            d->set_encoder_only(false);
            d->set_encoder_handoff_consumer(false);
            d->set_encoder_external_tensor_handles(false);
            d->set_encoder_encoded_media_ref(false);
            d->set_mrope_handoff(false);
            d->clear_extra();
        }
        if (filtered.has_ext())
        {
            auto* ext = filtered.mutable_ext();
            google::protobuf::RepeatedPtrField<pbv1::ExtensionNamespaceSpec> keptNs;
            for (auto const& ns : ext->namespaces())
            {
                if (!ns.ext_namespace().starts_with(kDisaggExtPrefix))
                {
                    *keptNs.Add() = ns;
                }
            }
            ext->mutable_namespaces()->Swap(&keptNs);
        }
    }
    return filtered;
}

std::optional<ValidationError> ProtocolValidator::validateRequest(pbv1::Request const& request, uint32_t index,
    uint32_t effectiveMinor, uint64_t maxRequestBytes, size_t serializedBytes) const
{
    uint64_t const handle = request.has_handle() ? request.handle() : 0U;
    size_t const reqBytes = (serializedBytes > 0U) ? serializedBytes : request.ByteSizeLong();
    if (maxRequestBytes > 0U && reqBytes > maxRequestBytes)
    {
        return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE, "",
            "Serialized request exceeds SessionLimits.max_request_bytes");
    }
    if (!request.has_handle())
    {
        return makeError(index, 0U, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE, "handle",
            "Request.handle is required (explicit presence; handle=0 is valid)");
    }
    if (auto err = checkMinorVersionAllowlist(request, index, handle, effectiveMinor))
    {
        return err;
    }
    if (request.request_id().size() > kMaxRequestIdBytes)
    {
        return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE, "request_id",
            "Request.request_id exceeds 128 bytes");
    }
    if (request.prompt_tokens().empty())
    {
        return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE, "prompt_tokens",
            "Request.prompt_tokens must not be empty");
    }
    uint32_t const vocabSize = mCaps.model().vocab_size();
    for (int32_t const tok : request.prompt_tokens())
    {
        if (tok < 0 || (vocabSize > 0U && static_cast<uint32_t>(tok) >= vocabSize))
        {
            return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE, "prompt_tokens",
                "Prompt token id out of vocab bounds");
        }
    }
    uint64_t const promptLen = static_cast<uint64_t>(request.prompt_tokens().size());
    uint32_t const maxSeqLen = mCaps.model().max_seq_len();
    if (maxSeqLen > 0U && promptLen >= maxSeqLen)
    {
        return makeError(index, handle, pbv1::ERROR_CODE_CONTEXT_TOO_LONG, pbv1::RETRY_SCOPE_NONE, "prompt_tokens",
            "Prompt length reaches or exceeds max_seq_len");
    }
    uint32_t const maxNumTokens = mCaps.model().max_num_tokens();
    if (maxNumTokens > 0U && !mCaps.model().chunked_prefill())
    {
        uint32_t const cpSize = (mCaps.parallel().cp() > 0U) ? mCaps.parallel().cp() : 1U;
        uint64_t const perRankTokens = (promptLen + cpSize - 1U) / cpSize;
        if (perRankTokens > maxNumTokens)
        {
            return makeError(index, handle, pbv1::ERROR_CODE_CONTEXT_TOO_LONG, pbv1::RETRY_SCOPE_NONE, "prompt_tokens",
                "Prompt length exceeds max_num_tokens without chunked prefill");
        }
    }
    if (!request.encoder_input_tokens().empty() && !mCaps.model().is_encoder_decoder())
    {
        return makeError(index, handle, pbv1::ERROR_CODE_UNSUPPORTED, pbv1::RETRY_SCOPE_NONE, "encoder_input_tokens",
            "encoder_input_tokens is only supported by encoder-decoder models");
    }

    pbv1::Phase const phase = request.phase();
    switch (phase)
    {
    case pbv1::PHASE_AGGREGATED:
        if (request.has_disagg())
        {
            return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE, "disagg",
                "Request.disagg must not be set for PHASE_AGGREGATED");
        }
        break;
    case pbv1::PHASE_ENCODER_ONLY:
    {
        auto const& phases = mCaps.disagg().phases();
        if (!mCaps.has_disagg() || !mCaps.disagg().encoder_only()
            || std::find(phases.begin(), phases.end(), phase) == phases.end())
        {
            return makeError(index, handle, pbv1::ERROR_CODE_PHASE_NOT_SUPPORTED, pbv1::RETRY_SCOPE_NONE, "phase",
                "Requested encoder disagg phase is not supported by this engine");
        }
        if (request.has_disagg() && request.disagg().has_handoff())
        {
            return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE, "disagg.handoff",
                "disagg.handoff must not be set for PHASE_ENCODER_ONLY");
        }
        break;
    }
    case pbv1::PHASE_CONTEXT_ONLY:
    case pbv1::PHASE_GENERATION_ONLY:
    {
        if (!mCaps.has_disagg() || mCaps.disagg().transfer_backend().empty())
        {
            return makeError(index, handle, pbv1::ERROR_CODE_DISAGG_UNAVAILABLE, pbv1::RETRY_SCOPE_NONE, "phase",
                "Disaggregated serving is not enabled on this engine");
        }
        auto const& phases = mCaps.disagg().phases();
        if (std::find(phases.begin(), phases.end(), phase) == phases.end())
        {
            return makeError(index, handle, pbv1::ERROR_CODE_PHASE_NOT_SUPPORTED, pbv1::RETRY_SCOPE_NONE, "phase",
                "Requested disagg phase is not supported by this engine");
        }
        break;
    }
    default:
        return makeError(index, handle, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE, "phase",
            "Unknown Request.phase enum value");
    }

    if (auto err = validateStop(request, mCaps, index, handle))
    {
        return err;
    }
    if (auto err = validateSampling(request, mCaps, index, handle))
    {
        return err;
    }
    if (auto err = validateOutputAndExtras(request, mCaps, index, handle))
    {
        return err;
    }
    return std::nullopt;
}

BatchValidationResult ProtocolValidator::validateSubmitBatch(
    pbv1::SubmitBatch const& batch, BatchAdmissionContext const& ctx) const
{
    BatchValidationResult out{};
    out.acceptedIndices.reserve(static_cast<size_t>(batch.requests().size()));
    HandleSet seenInBatch;
    seenInBatch.reserve(static_cast<size_t>(batch.requests().size()));
    size_t projectedInflight = ctx.currentInflight;

    for (int i = 0; i < batch.requests().size(); ++i)
    {
        uint32_t const idx = static_cast<uint32_t>(i);
        pbv1::Request const& req = batch.requests(i);
        uint64_t const handle = req.has_handle() ? req.handle() : 0U;
        pbv1::Phase const phase = req.phase();

        if (!req.has_handle())
        {
            out.rejections.push_back(makeError(idx, 0U, pbv1::ERROR_CODE_INVALID_ARGUMENT, pbv1::RETRY_SCOPE_NONE,
                "handle", "Request.handle is required (explicit presence; handle=0 is valid)"));
            continue;
        }
        if (!seenInBatch.insert(handle).second
            || (ctx.activeHandles != nullptr && ctx.activeHandles->find(handle) != ctx.activeHandles->end())
            || (ctx.doneHandles != nullptr && ctx.doneHandles->find(handle) != ctx.doneHandles->end()))
        {
            out.rejections.push_back(makeError(idx, handle, pbv1::ERROR_CODE_DUPLICATE_HANDLE, pbv1::RETRY_SCOPE_NONE,
                "handle", "Duplicate request handle within session or batch"));
            continue;
        }
        if (ctx.engineDead)
        {
            out.rejections.push_back(makeError(idx, handle, pbv1::ERROR_CODE_ENGINE_DEAD,
                retryScopeForPhase(phase, true), "", "Engine is dead and cannot accept requests"));
            continue;
        }
        if (ctx.draining)
        {
            out.rejections.push_back(makeError(idx, handle, pbv1::ERROR_CODE_DRAINING, retryScopeForPhase(phase, true),
                "", "Host is draining and accepts no new requests"));
            continue;
        }
        if (ctx.softOverloaded)
        {
            out.rejections.push_back(makeError(idx, handle, pbv1::ERROR_CODE_OVERLOADED,
                retryScopeForPhase(phase, true), "", "Session is above soft unconsumed-byte watermark"));
            continue;
        }
        if (ctx.maxInflightRequests > 0U && projectedInflight >= ctx.maxInflightRequests)
        {
            out.rejections.push_back(makeError(idx, handle, pbv1::ERROR_CODE_OVERLOADED,
                retryScopeForPhase(phase, true), "", "Session reached max_inflight_requests"));
            continue;
        }
        if (auto err = validateRequest(req, idx, ctx.effectiveMinor, ctx.maxRequestBytes))
        {
            out.rejections.push_back(std::move(*err));
            continue;
        }
        out.acceptedIndices.push_back(idx);
        ++projectedInflight;
    }
    return out;
}

void ProtocolValidator::populateSubmitAck(
    uint64_t batchSeq, BatchValidationResult const& result, uint32_t effectiveMinor, pbv1::SubmitAck& ackOut)
{
    ackOut.Clear();
    ackOut.set_batch_seq(batchSeq);
    for (auto const& rej : result.rejections)
    {
        auto* item = ackOut.add_rejected();
        item->set_index(rej.index);
        item->set_handle(rej.handle);
        auto* err = item->mutable_error();
        err->set_code(sanitizeErrorCodeForMinor(rej.code, effectiveMinor));
        err->set_retry_scope(rej.retryScope);
        if (!rej.field.empty())
        {
            err->set_field(rej.field);
        }
        err->set_message(rej.message);
        err->set_engine_fatal(rej.code == pbv1::ERROR_CODE_ENGINE_DEAD);
    }
}

} // namespace tensorrt_llm::executor::direct_grpc
