// C ABI around the image's TRTLLM-Gen NVFP4 MoE runner pieces (MoE::Runner, Routing::Runner), bound with ctypes by the
// target's a2a_stack fast path. JIT-built (host code only) by library.py next to this file against the image's own
// source-tree headers (include/, copied from the image's build tree with their sha256 in include/MANIFEST.sha256) and
// linked to the installed libtensorrt_llm.so, which exports both runners.
//
//   run      : MoE::Runner::run (FC1 + FC2, do_finalize false) with caller-supplied routing metadata -- the expert
//              kernels of torch.ops.trtllm.fp4_block_scale_moe_runner WITHOUT its routing kernel, with the same
//              MoERunnerArgs / MoEWorkspace fields that op fills (thop/moe/trtllmGen/fp4BlockScaleMoe.cpp) and the
//              same (tile, config) it would run for a non-fine-grained tactic;
//   routing  : Routing::Runner::run on precomputed top-k ids (the routing kernel that op runs; tests compare the
//              stack's routing metadata with it);
//   sizes / valid / fine_grained : the op's buffer sizes for a token count and config, config validity, and the
//              engine's fine-grained-sync switch (the op runs another runner when it is on).
// Port of the a2a_stack study's MoE glue, arguments in one struct.
#include "tensorrt_llm/kernels/moe/trtllmGen/runner.h"
#include "tensorrt_llm/kernels/quantization.h"
#include <cstdio>
#include <exception>
#include <vector>

// tensorrt_llm/common/envUtils.h's declaration (that header is not among the copied ones; the function is exported by
// libtensorrt_llm.so under this name).
TRTLLM_NAMESPACE_BEGIN

namespace common
{
bool getEnvUseFineGrainedSync();
} // namespace common

TRTLLM_NAMESPACE_END

#define EXPORT extern "C" __attribute__((visibility("default")))

namespace tk = tensorrt_llm::kernels::trtllmGenFp8BlockScaleMoe;
namespace btg = batchedGemm::trtllm::gen;

namespace
{

struct Ctx
{
    tk::MoE::Runner* moe;
    tk::Routing::Runner* routing;
    int tile;
    // ABI 2: FC2 alone (the second GEMM MoE::Runner::run launches) for a caller that ran FC1 itself, and the FC2
    // config of each MoE config (MoE::Runner pairs every passing FC1 config with every passing FC2 config, FC1
    // outer: MoE config c -> FC2 config gemm2Passing[c % gemm2Passing.size()]).
    tk::Gemm2::Runner* gemm2;
    std::vector<int64_t> gemm2Passing;
    size_t gemm1PassingCount;
};

// One call's arguments (ctypes mirror in library.py). Pointers may be null where the op passes nullopt.
struct RunArgs
{
    void* hidden_states;       // [T, H/2] e2m1x2
    void* hidden_states_scale; // [T * H/16] e4m3, linear layout
    void* topk_weights;        // [T, K] bf16 (the routing scales: the op's expert_weights pointer)
    void* topk_ids;            // [T, K] int32
    void* gemm1_weights;
    void* gemm1_weights_scale;
    void* gemm2_weights;
    void* gemm2_weights_scale;
    void* gemm1_bias;
    void* gemm1_alpha;
    void* gemm1_beta;
    void* gemm1_clamp_limit;
    void* gemm2_bias;
    void* output1_scales_scalar;
    void* output1_scales_gate_scalar;
    void* output2_scales_scalar;
    // routing metadata (written by the dispatch's META, or by the routing kernel)
    void* permuted_idx_size; // [1] int32 (also the total of padded tokens)
    void* expanded_idx_to_permuted_idx;
    void* permuted_idx_to_token_idx;
    void* cta_idx_xy_to_batch_idx;
    void* cta_idx_xy_to_mn_limit;
    void* num_non_exiting_ctas;
    // buffers
    void* gemm1_output;
    void* gemm1_output_scale;
    void* gemm2_output;
    void* bmm1_workspace;
    void* bmm2_workspace;
    int64_t config;
    int num_tokens, top_k, hidden_size, intermediate_size, num_experts, local_expert_offset, local_num_experts;
    int total_max_padded_tokens, device, pad_;
};

void fill(tk::MoE::MoERunnerArgs& args, int T, int K, int H, int I, int E, int loc_off, int nloc)
{
    // The op's settings for an e2m1 call without router logits / bias (fp4BlockScaleMoe.cpp).
    args.mDtypeElt = btg::Dtype::E2m1;
    args.mDtypeBias = btg::Dtype::Bfloat16;
    args.num_tokens = T;
    args.num_experts = E;
    args.hidden_size = H;
    args.top_k = K;
    args.n_group = 0;
    args.topk_group = 0;
    args.local_expert_offset = loc_off;
    args.local_num_experts = nloc;
    args.routed_scaling_factor = 1.0f;
    args.intermediate_size = I;
    args.do_finalize = false;
}

} // namespace

EXPORT int dep8_moe_prerouted_abi()
{
    return 2;
}

EXPORT int dep8_moe_prerouted_run_args_size()
{
    return (int) sizeof(RunArgs);
}

// The engine's fine-grained-sync switch, as fp4_block_scale_moe_runner reads it on every call.
EXPORT int dep8_moe_prerouted_fine_grained()
{
    return tensorrt_llm::common::getEnvUseFineGrainedSync() ? 1 : 0;
}

// A non-fine-grained runner of tile `tile` for `act_type` (the op's FP4BlockScaleMoeRunner::getRunner(tile, false)).
EXPORT void* dep8_moe_prerouted_create(int tile, int act_type)
{
    try
    {
        auto* c = new Ctx;
        c->moe = new tk::MoE::Runner(btg::Dtype::E2m1, btg::Dtype::E2m1, false, tile,
            static_cast<tensorrt_llm::kernels::ActType>(act_type), false);
        c->routing = new tk::Routing::Runner(tile);
        c->tile = tile;
        // The same FC2 runner MoE::Runner builds (runner.cu: MoE::Runner::Runner): E2m1 x E2m1 -> BF16, no DeepSeek
        // FP8, the tile, not fine-grained.
        c->gemm2 = new tk::Gemm2::Runner(btg::Dtype::E2m1, btg::Dtype::E2m1, btg::Dtype::Bfloat16, false, tile, false);
        c->gemm2Passing = c->gemm2->getPassingConfigIndices();
        tk::PermuteGemm1::Runner gemm1(btg::Dtype::E2m1, btg::Dtype::E2m1, false, tile,
            static_cast<tensorrt_llm::kernels::ActType>(act_type), false);
        c->gemm1PassingCount = gemm1.getPassingConfigIndices().size();
        return c;
    }
    catch (std::exception const& e)
    {
        fprintf(stderr, "dep8_moe_prerouted_create: %s\n", e.what());
        return nullptr;
    }
}

// out: [0] max padded tokens, [1] gemm1 rows, [2] gemm2 rows, [3] route-map count, [4] max CTAs, [5] gemm1 output
//      bytes, [6] gemm1 output-scale bytes, [7] gemm2 output bytes, [8] FC1 workspace bytes, [9] FC2 workspace bytes
EXPORT int dep8_moe_prerouted_sizes(
    void* ctx, int T, int K, int H, int I, int E, int loc_off, int nloc, int64_t config, int64_t* out)
{
    auto* c = static_cast<Ctx*>(ctx);
    try
    {
        int32_t const maxPad = tk::Routing::getMaxPermutedPaddedCount(T, K, nloc, c->tile);
        int32_t const g1 = tk::Routing::maybeGetMinTokenCount(maxPad, I, btg::dtypeGetNumBits(btg::Dtype::E2m1));
        int32_t const g2 = tk::Routing::maybeGetMinTokenCount(maxPad, H, btg::dtypeGetNumBits(btg::Dtype::Bfloat16));
        tk::MoE::MoERunnerArgs args;
        fill(args, T, K, H, I, E, loc_off, nloc);
        auto const ws = c->moe->getWorkspaceSizeInBytes(args, config);
        out[0] = maxPad;
        out[1] = g1;
        out[2] = g2;
        out[3] = tk::Routing::getRouteMapAllocCount(maxPad);
        out[4] = tk::Routing::getMaxNumCtasInBatchDim(T, K, nloc, c->tile);
        out[5] = (int64_t) g1 * (I / 2);
        out[6] = tensorrt_llm::computeSwizzledLayoutSFSize(g1, I / 16);
        out[7] = (int64_t) g2 * H * 2;
        out[8] = std::get<0>(ws);
        out[9] = std::get<1>(ws);
        return 0;
    }
    catch (std::exception const& e)
    {
        fprintf(stderr, "dep8_moe_prerouted_sizes: %s\n", e.what());
        return -1;
    }
}

// 1 if `config` is a valid config of this runner for the shape, 0 if not, -1 on error; *default_config = the
// runner's default valid config for the shape.
EXPORT int dep8_moe_prerouted_valid(
    void* ctx, int T, int K, int H, int I, int nloc, int64_t config, int64_t* default_config)
{
    auto* c = static_cast<Ctx*>(ctx);
    try
    {
        *default_config = c->moe->getDefaultValidConfigIndex(K, H, I, nloc, T);
        for (auto v : c->moe->getValidConfigIndices(K, H, I, nloc, T))
            if (v == config)
                return 1;
        return 0;
    }
    catch (std::exception const& e)
    {
        fprintf(stderr, "dep8_moe_prerouted_valid: %s\n", e.what());
        return -1;
    }
}

// FC1 + FC2 on the caller's routing metadata (MoE::Runner::run, do_finalize false), on `stream`.
EXPORT int dep8_moe_prerouted_run(void* ctx, RunArgs const* a, cudaStream_t stream)
{
    auto* c = static_cast<Ctx*>(ctx);
    try
    {
        tk::MoE::MoERunnerArgs args;
        fill(args, a->num_tokens, a->top_k, a->hidden_size, a->intermediate_size, a->num_experts,
            a->local_expert_offset, a->local_num_experts);
        args.hidden_states = a->hidden_states;
        args.hidden_states_scale = a->hidden_states_scale;
        args.topk_weights = a->topk_weights;
        args.topk_ids = static_cast<int32_t*>(a->topk_ids);
        args.gemm1_weights = a->gemm1_weights;
        args.gemm1_weights_scale = a->gemm1_weights_scale;
        args.gemm1_bias = static_cast<float*>(a->gemm1_bias);
        args.gemm1_alpha = static_cast<float*>(a->gemm1_alpha);
        args.gemm1_beta = static_cast<float*>(a->gemm1_beta);
        args.gemm1_clamp_limit = static_cast<float*>(a->gemm1_clamp_limit);
        args.gemm2_weights = a->gemm2_weights;
        args.gemm2_weights_scale = a->gemm2_weights_scale;
        args.gemm2_bias = static_cast<float*>(a->gemm2_bias);
        args.output1_scales_scalar = static_cast<float*>(a->output1_scales_scalar);
        args.output1_scales_gate_scalar = static_cast<float*>(a->output1_scales_gate_scalar);
        args.output2_scales_scalar = static_cast<float*>(a->output2_scales_scalar);
        args.output = nullptr;
        args.output_scale = nullptr;
        tk::MoE::MoEWorkspace ws;
        ws.total_num_padded_tokens = static_cast<int32_t*>(a->permuted_idx_size);
        ws.total_max_padded_tokens = a->total_max_padded_tokens;
        ws.routing_expert_indexes = nullptr;
        ws.permuted_idx_size = static_cast<int32_t*>(a->permuted_idx_size);
        ws.expanded_idx_to_permuted_idx = static_cast<int32_t*>(a->expanded_idx_to_permuted_idx);
        ws.permuted_idx_to_token_idx = static_cast<int32_t*>(a->permuted_idx_to_token_idx);
        ws.expert_weights = a->topk_weights;
        ws.cta_idx_xy_to_batch_idx = static_cast<int32_t*>(a->cta_idx_xy_to_batch_idx);
        ws.cta_idx_xy_to_mn_limit = static_cast<int32_t*>(a->cta_idx_xy_to_mn_limit);
        ws.num_non_exiting_ctas = static_cast<int32_t*>(a->num_non_exiting_ctas);
        ws.gemm1_output = a->gemm1_output;
        ws.gemm1_output_scale = static_cast<float*>(a->gemm1_output_scale);
        ws.gemm2_output = a->gemm2_output;
        ws.gemm2_output_scale = nullptr;
        ws.bmm1_workspace = a->bmm1_workspace;
        ws.bmm2_workspace = a->bmm2_workspace;
        c->moe->run(args, ws, a->device, stream, a->config);
        return 0;
    }
    catch (std::exception const& e)
    {
        fprintf(stderr, "dep8_moe_prerouted_run: %s\n", e.what());
        return -1;
    }
}

// ABI 2: the FC2 (gemm2) MoE::Runner::run launches for MoE config ``config``, alone, on FC1 output the caller wrote
// into ``gemm1_output`` / ``gemm1_output_scale`` (TRTLLM-Gen's layouts: [rows, I/2] e2m1x2 and the 128x4-swizzled e4m3
// block scales) -- the same kernel, arguments and workspace as the second launch of ``dep8_moe_prerouted_run``.
EXPORT int dep8_moe_prerouted_gemm2_config(void* ctx, int64_t config)
{
    auto* c = static_cast<Ctx*>(ctx);
    size_t const n2 = c->gemm2Passing.size();
    if (config < 0 || n2 == 0 || static_cast<size_t>(config) >= n2 * c->gemm1PassingCount)
        return -1;
    return static_cast<int>(c->gemm2Passing[static_cast<size_t>(config) % n2]);
}

EXPORT int dep8_moe_prerouted_run_gemm2(void* ctx, RunArgs const* a, cudaStream_t stream)
{
    auto* c = static_cast<Ctx*>(ctx);
    try
    {
        int const g2 = dep8_moe_prerouted_gemm2_config(ctx, a->config);
        if (g2 < 0)
        {
            fprintf(stderr, "dep8_moe_prerouted_run_gemm2: MoE config %ld has no FC2 config\n", (long) a->config);
            return -1;
        }
        c->gemm2->run(a->gemm1_output, a->gemm1_output_scale, a->gemm2_weights, a->gemm2_weights_scale,
            static_cast<float*>(a->output2_scales_scalar), static_cast<float*>(a->gemm2_bias), a->gemm2_output, nullptr,
            a->top_k, a->hidden_size, a->intermediate_size, a->local_num_experts, a->num_tokens,
            static_cast<int32_t*>(a->num_non_exiting_ctas), static_cast<int32_t*>(a->permuted_idx_size),
            static_cast<int32_t*>(a->cta_idx_xy_to_batch_idx), static_cast<int32_t*>(a->cta_idx_xy_to_mn_limit),
            a->bmm2_workspace, a->device, stream, g2, a->hidden_size, a->intermediate_size);
        return 0;
    }
    catch (std::exception const& e)
    {
        fprintf(stderr, "dep8_moe_prerouted_run_gemm2: %s\n", e.what());
        return -1;
    }
}

// TRTLLM-Gen routing on precomputed top-k ids and BF16 weights (as fp4_block_scale_moe_runner calls it with topk_ids /
// topk_weights): the reference routing metadata.
EXPORT int dep8_moe_prerouted_routing(void* ctx, int T, int K, int E, int loc_off, int nloc, int routing_method,
    int32_t* topk_ids, void* topk_weights, int32_t* expert_indexes, int32_t* histogram, int32_t* permuted_idx_size,
    int32_t* expanded_idx_to_permuted_idx, int32_t* permuted_idx_to_token_idx, int32_t* tokens_per_expert,
    int32_t* cta_idx_xy_to_batch_idx, int32_t* cta_idx_xy_to_mn_limit, int32_t* num_non_exiting_ctas,
    cudaStream_t stream)
{
    auto* c = static_cast<Ctx*>(ctx);
    try
    {
        c->routing->run(nullptr, nullptr, T, E, K, 0, 0, 0, loc_off, nloc, 1.0f, expert_indexes, histogram,
            permuted_idx_size, expanded_idx_to_permuted_idx, nullptr, permuted_idx_to_token_idx, topk_weights, topk_ids,
            tokens_per_expert, cta_idx_xy_to_batch_idx, cta_idx_xy_to_mn_limit, num_non_exiting_ctas, btg::Dtype::E2m1,
            false, false, static_cast<tk::Routing::RoutingMethodType>(routing_method), stream, btg::Dtype::Bfloat16,
            btg::Dtype::Bfloat16);
        return 0;
    }
    catch (std::exception const& e)
    {
        fprintf(stderr, "dep8_moe_prerouted_routing: %s\n", e.what());
        return -1;
    }
}
