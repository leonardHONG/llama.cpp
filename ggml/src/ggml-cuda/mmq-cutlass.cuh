#pragma once

#include "common-context.cuh"
#include "quantize-types.cuh"

#include <cstdlib>

#ifdef GGML_CUDA_CUTLASS
static inline bool ggml_cuda_cutlass_enabled() {
    static const bool enabled = []() {
        const char * env = getenv("GGML_CUDA_CUTLASS");
        return env == nullptr || std::atoi(env) != 0;
    }();
    return enabled;
}

bool ggml_cuda_mul_mat_cutlass(
        ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate,
        ggml_tensor * glu, ggml_tensor * dst_override = nullptr, const ggml_tensor * tmp = nullptr);
#endif
