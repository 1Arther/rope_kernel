#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

// Scalar / float2 通用 kernel 固定使用 256 threads/block。
constexpr int kGenericThreadsPerBlock = 256;

// 编译时可通过：
// -DROPE_TOKEN_HEADS_PER_BLOCK=4
// -DROPE_TOKEN_HEADS_PER_BLOCK=8
// -DROPE_TOKEN_HEADS_PER_BLOCK=16
// 覆盖 token-tiled 的 heads/block。
#ifndef ROPE_TOKEN_HEADS_PER_BLOCK
#define ROPE_TOKEN_HEADS_PER_BLOCK 4
#endif

// token-tiled 当前专门优化 D=128。
// D=128 -> 每个 head 有 128 / 2 = 64 个 RoPE pair。
constexpr int kTokenTiledD = 128;
constexpr int kTokenTiledPairs = kTokenTiledD / 2;

constexpr int kTokenTiledHeadsPerBlock =
    ROPE_TOKEN_HEADS_PER_BLOCK;

constexpr int kTokenTiledThreadsPerBlock =
    kTokenTiledPairs * kTokenTiledHeadsPerBlock;

static_assert(
    kTokenTiledHeadsPerBlock > 0,
    "ROPE_TOKEN_HEADS_PER_BLOCK 必须大于 0"
);

static_assert(
    kTokenTiledThreadsPerBlock <= 1024,
    "token-tiled block threads 超过 CUDA 最大限制 1024"
);

static_assert(
    kTokenTiledThreadsPerBlock % 32 == 0,
    "token-tiled block threads 必须是 warp size 的整数倍"
);

void check_rope_shape(
    int B,
    int S,
    int H,
    int D,
    int rotary_dim
) {
    if (B <= 0 || S <= 0 || H <= 0 || D <= 0) {
        throw std::invalid_argument(
            "B、S、H、D 必须为正数"
        );
    }

    if (D % 2 != 0) {
        throw std::invalid_argument(
            "D 必须是偶数"
        );
    }

    if (rotary_dim <= 0 || rotary_dim > D) {
        throw std::invalid_argument(
            "rotary_dim 必须满足 0 < rotary_dim <= D"
        );
    }

    if (rotary_dim % 2 != 0) {
        throw std::invalid_argument(
            "rotary_dim 必须是偶数"
        );
    }
}

void check_float2_alignment(
    const void* ptr,
    const char* pointer_name
) {
    if (ptr == nullptr) {
        throw std::invalid_argument(
            std::string(pointer_name) + " 不能为空"
        );
    }

    const std::uintptr_t address =
        reinterpret_cast<std::uintptr_t>(ptr);

    if (address % alignof(float2) != 0) {
        throw std::invalid_argument(
            std::string(pointer_name) +
            " 未满足 float2 对齐要求"
        );
    }
}

void check_token_tiled_supported(
    int B,
    int S,
    int H,
    int D,
    int rotary_dim
) {
    check_rope_shape(B, S, H, D, rotary_dim);

    if (D != kTokenTiledD) {
        throw std::invalid_argument(
            "token-tiled kernel 当前只支持 D=128"
        );
    }
}

inline std::size_t vector_offset(
    int b,
    int s,
    int h,
    int S,
    int H,
    int D
) {
    return (
        (static_cast<std::size_t>(b) * S + s) * H + h
    ) * D;
}

}  // namespace

// ======================================================
// CPU Reference：构建 cos / sin cache。
// cache 布局为 [S, rotary_dim / 2]。
// ======================================================

void build_rope_cache_cpu(
    float* cos_cache,
    float* sin_cache,
    int S,
    int rotary_dim,
    int position_offset,
    float theta
) {
    if (cos_cache == nullptr || sin_cache == nullptr) {
        throw std::invalid_argument(
            "cos_cache 和 sin_cache 不能为空"
        );
    }

    if (S <= 0 || rotary_dim <= 0 || rotary_dim % 2 != 0) {
        throw std::invalid_argument(
            "S 必须为正数，rotary_dim 必须为正偶数"
        );
    }

    if (position_offset < 0 || theta <= 0.0f) {
        throw std::invalid_argument(
            "position_offset 不能为负，theta 必须大于 0"
        );
    }

    const int pair_count = rotary_dim / 2;

    for (int s = 0; s < S; ++s) {
        const int position = position_offset + s;

        for (int pair = 0; pair < pair_count; ++pair) {
            const float exponent =
                -2.0f * static_cast<float>(pair) /
                static_cast<float>(rotary_dim);

            const float inv_freq = std::pow(theta, exponent);
            const float angle =
                static_cast<float>(position) * inv_freq;

            const std::size_t cache_offset =
                static_cast<std::size_t>(s) * pair_count + pair;

            cos_cache[cache_offset] = std::cos(angle);
            sin_cache[cache_offset] = std::sin(angle);
        }
    }
}

// ======================================================
// CPU Reference：单张量 interleaved RoPE。
// ======================================================

void rope_interleaved_cpu(
    const float* x,
    float* out,
    const float* cos_cache,
    const float* sin_cache,
    int B,
    int S,
    int H,
    int D,
    int rotary_dim
) {
    if (x == nullptr || out == nullptr ||
        cos_cache == nullptr || sin_cache == nullptr) {
        throw std::invalid_argument(
            "输入、输出、cos_cache、sin_cache 均不能为空"
        );
    }

    check_rope_shape(B, S, H, D, rotary_dim);

    const int rotary_pair_count = rotary_dim / 2;

    for (int b = 0; b < B; ++b) {
        for (int s = 0; s < S; ++s) {
            const float* token_cos =
                cos_cache +
                static_cast<std::size_t>(s) * rotary_pair_count;

            const float* token_sin =
                sin_cache +
                static_cast<std::size_t>(s) * rotary_pair_count;

            for (int h = 0; h < H; ++h) {
                const std::size_t offset =
                    vector_offset(b, s, h, S, H, D);

                const float* src = x + offset;
                float* dst = out + offset;

                for (int pair = 0; pair < rotary_pair_count; ++pair) {
                    const int d0 = pair * 2;
                    const int d1 = d0 + 1;

                    const float x0 = src[d0];
                    const float x1 = src[d1];

                    const float cos_value = token_cos[pair];
                    const float sin_value = token_sin[pair];

                    dst[d0] =
                        x0 * cos_value - x1 * sin_value;

                    dst[d1] =
                        x0 * sin_value + x1 * cos_value;
                }

                for (int d = rotary_dim; d < D; ++d) {
                    dst[d] = src[d];
                }
            }
        }
    }
}

// ======================================================
// CUDA Scalar Naive。
// 一个线程处理一个相邻 float pair。
// ======================================================

__global__ void rope_naive_kernel(
    const float* x,
    float* out,
    const float* cos_cache,
    const float* sin_cache,
    int B,
    int S,
    int H,
    int D,
    int rotary_dim
) {
    const std::size_t flat_pair_id =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x +
        threadIdx.x;

    const int pairs_per_head = D / 2;

    const std::size_t total_pairs =
        static_cast<std::size_t>(B) *
        S *
        H *
        pairs_per_head;

    if (flat_pair_id >= total_pairs) {
        return;
    }

    const int pair =
        static_cast<int>(flat_pair_id % pairs_per_head);

    const std::size_t head_vector_id =
        flat_pair_id / pairs_per_head;

    const int h =
        static_cast<int>(head_vector_id % H);

    const std::size_t token_id =
        head_vector_id / H;

    const int s =
        static_cast<int>(token_id % S);

    const int b =
        static_cast<int>(token_id / S);

    const std::size_t vector_base =
        (
            (static_cast<std::size_t>(b) * S + s) * H + h
        ) * D;

    const int d0 = pair * 2;
    const int d1 = d0 + 1;

    const float x0 = x[vector_base + d0];
    const float x1 = x[vector_base + d1];

    const int rotary_pair_count = rotary_dim / 2;

    if (pair < rotary_pair_count) {
        const std::size_t cache_offset =
            static_cast<std::size_t>(s) *
            rotary_pair_count +
            pair;

        const float cos_value = cos_cache[cache_offset];
        const float sin_value = sin_cache[cache_offset];

        out[vector_base + d0] =
            x0 * cos_value - x1 * sin_value;

        out[vector_base + d1] =
            x0 * sin_value + x1 * cos_value;
    } else {
        out[vector_base + d0] = x0;
        out[vector_base + d1] = x1;
    }
}

// ======================================================
// CUDA float2。
// 一个线程处理一个 float2 pair。
// ======================================================

__global__ void rope_float2_kernel(
    const float* x,
    float* out,
    const float* cos_cache,
    const float* sin_cache,
    int B,
    int S,
    int H,
    int D,
    int rotary_dim
) {
    const std::size_t flat_pair_id =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x +
        threadIdx.x;

    const int pairs_per_head = D / 2;

    const std::size_t total_pairs =
        static_cast<std::size_t>(B) *
        S *
        H *
        pairs_per_head;

    if (flat_pair_id >= total_pairs) {
        return;
    }

    const int pair =
        static_cast<int>(flat_pair_id % pairs_per_head);

    const std::size_t head_vector_id =
        flat_pair_id / pairs_per_head;

    const std::size_t token_id =
        head_vector_id / H;

    const int s =
        static_cast<int>(token_id % S);

    const float2* x2 =
        reinterpret_cast<const float2*>(x);

    float2* out2 =
        reinterpret_cast<float2*>(out);

    const float2 value = x2[flat_pair_id];

    const int rotary_pair_count = rotary_dim / 2;

    if (pair < rotary_pair_count) {
        const std::size_t cache_offset =
            static_cast<std::size_t>(s) *
            rotary_pair_count +
            pair;

        const float cos_value = cos_cache[cache_offset];
        const float sin_value = sin_cache[cache_offset];

        out2[flat_pair_id] = make_float2(
            value.x * cos_value - value.y * sin_value,
            value.x * sin_value + value.y * cos_value
        );
    } else {
        out2[flat_pair_id] = value;
    }
}

// ======================================================
// CUDA Token-Tiled + float2 + shared cos/sin。
//
// 专门优化 D=128：
// D=128 -> 每个 head 有 64 个 pair。
// 一个 block 负责一个 token 的若干个 head。
// heads/block 由 ROPE_TOKEN_HEADS_PER_BLOCK 决定：4 / 8 / 16。
// ======================================================

__global__ void rope_token_tiled_float2_kernel(
    const float* x,
    float* out,
    const float* cos_cache,
    const float* sin_cache,
    int B,
    int S,
    int H,
    int D,
    int rotary_dim
) {
    __shared__ float shared_cos[kTokenTiledPairs];
    __shared__ float shared_sin[kTokenTiledPairs];

    const int tid = threadIdx.x;

    const int rotary_pair_count = rotary_dim / 2;

    // 一个 token 的所有 head 被分为若干组。
    // 每组包含 kTokenTiledHeadsPerBlock 个 head。
    const int head_groups_per_token =
        (H + kTokenTiledHeadsPerBlock - 1) /
        kTokenTiledHeadsPerBlock;

    // block 对应：某个 token 的某一组 head。
    const std::size_t block_id =
        static_cast<std::size_t>(blockIdx.x);

    const int head_group =
        static_cast<int>(block_id % head_groups_per_token);

    const std::size_t token_linear_id =
        block_id / head_groups_per_token;

    const int s =
        static_cast<int>(token_linear_id % S);

    const int b =
        static_cast<int>(token_linear_id / S);

    // 每 64 个线程处理一个 head。
    // 4 heads/block -> tid 映射到 head 0~3。
    // 8 heads/block -> tid 映射到 head 0~7。
    // 16 heads/block -> tid 映射到 head 0~15。
    const int pair = tid % kTokenTiledPairs;

    const int head_in_group =
        tid / kTokenTiledPairs;

    const int h =
        head_group * kTokenTiledHeadsPerBlock +
        head_in_group;

    // 前 64 个线程加载当前 token 的 RoPE cache。
    // 所有 head 复用同一份 cos/sin。
    if (tid < kTokenTiledPairs) {
        if (tid < rotary_pair_count) {
            const std::size_t cache_offset =
                static_cast<std::size_t>(s) *
                rotary_pair_count +
                tid;

            shared_cos[tid] = cos_cache[cache_offset];
            shared_sin[tid] = sin_cache[cache_offset];
        } else {
            shared_cos[tid] = 1.0f;
            shared_sin[tid] = 0.0f;
        }
    }

    // 所有线程必须先完成 shared memory 初始化。
    __syncthreads();

    // H 不是 heads/block 整数倍时，最后一组部分线程无实际 head。
    if (h >= H) {
        return;
    }

    // float2 视角下的 [B, S, H, D/2] 扁平下标。
    const std::size_t flat_pair_id =
        (
            (
                static_cast<std::size_t>(b) * S + s
            ) * H + h
        ) * kTokenTiledPairs + pair;

    const float2* x2 =
        reinterpret_cast<const float2*>(x);

    float2* out2 =
        reinterpret_cast<float2*>(out);

    const float2 value = x2[flat_pair_id];

    if (pair < rotary_pair_count) {
        const float cos_value = shared_cos[pair];
        const float sin_value = shared_sin[pair];

        out2[flat_pair_id] = make_float2(
            value.x * cos_value - value.y * sin_value,
            value.x * sin_value + value.y * cos_value
        );
    } else {
        out2[flat_pair_id] = value;
    }
}

// ======================================================
// CUDA launcher：Scalar Naive。
// ======================================================

void rope_naive_launcher(
    const float* d_x,
    float* d_out,
    const float* d_cos_cache,
    const float* d_sin_cache,
    int B,
    int S,
    int H,
    int D,
    int rotary_dim
) {
    if (d_x == nullptr || d_out == nullptr ||
        d_cos_cache == nullptr || d_sin_cache == nullptr) {
        throw std::invalid_argument(
            "GPU 输入、输出、cos_cache、sin_cache 均不能为空"
        );
    }

    check_rope_shape(B, S, H, D, rotary_dim);

    const std::size_t total_pairs =
        static_cast<std::size_t>(B) *
        S *
        H *
        (D / 2);

    const std::size_t blocks_needed =
        (total_pairs + kGenericThreadsPerBlock - 1) /
        kGenericThreadsPerBlock;

    if (blocks_needed >
        static_cast<std::size_t>(
            std::numeric_limits<unsigned int>::max()
        )) {
        throw std::invalid_argument(
            "grid.x 超出当前 launcher 支持范围"
        );
    }

    rope_naive_kernel<<<
        static_cast<unsigned int>(blocks_needed),
        kGenericThreadsPerBlock
    >>>(
        d_x,
        d_out,
        d_cos_cache,
        d_sin_cache,
        B,
        S,
        H,
        D,
        rotary_dim
    );

    const cudaError_t launch_status = cudaGetLastError();

    if (launch_status != cudaSuccess) {
        throw std::runtime_error(
            cudaGetErrorString(launch_status)
        );
    }
}

// ======================================================
// CUDA launcher：float2。
// ======================================================

void rope_float2_launcher(
    const float* d_x,
    float* d_out,
    const float* d_cos_cache,
    const float* d_sin_cache,
    int B,
    int S,
    int H,
    int D,
    int rotary_dim
) {
    if (d_x == nullptr || d_out == nullptr ||
        d_cos_cache == nullptr || d_sin_cache == nullptr) {
        throw std::invalid_argument(
            "GPU 输入、输出、cos_cache、sin_cache 均不能为空"
        );
    }

    check_rope_shape(B, S, H, D, rotary_dim);

    check_float2_alignment(d_x, "d_x");
    check_float2_alignment(d_out, "d_out");

    const std::size_t total_pairs =
        static_cast<std::size_t>(B) *
        S *
        H *
        (D / 2);

    const std::size_t blocks_needed =
        (total_pairs + kGenericThreadsPerBlock - 1) /
        kGenericThreadsPerBlock;

    if (blocks_needed >
        static_cast<std::size_t>(
            std::numeric_limits<unsigned int>::max()
        )) {
        throw std::invalid_argument(
            "grid.x 超出当前 launcher 支持范围"
        );
    }

    rope_float2_kernel<<<
        static_cast<unsigned int>(blocks_needed),
        kGenericThreadsPerBlock
    >>>(
        d_x,
        d_out,
        d_cos_cache,
        d_sin_cache,
        B,
        S,
        H,
        D,
        rotary_dim
    );

    const cudaError_t launch_status = cudaGetLastError();

    if (launch_status != cudaSuccess) {
        throw std::runtime_error(
            cudaGetErrorString(launch_status)
        );
    }
}

// ======================================================
// CUDA launcher：token-tiled float2。
// ======================================================

void rope_token_tiled_float2_launcher(
    const float* d_x,
    float* d_out,
    const float* d_cos_cache,
    const float* d_sin_cache,
    int B,
    int S,
    int H,
    int D,
    int rotary_dim
) {
    if (d_x == nullptr || d_out == nullptr ||
        d_cos_cache == nullptr || d_sin_cache == nullptr) {
        throw std::invalid_argument(
            "GPU 输入、输出、cos_cache、sin_cache 均不能为空"
        );
    }

    check_token_tiled_supported(B, S, H, D, rotary_dim);

    check_float2_alignment(d_x, "d_x");
    check_float2_alignment(d_out, "d_out");

    const int head_groups_per_token =
        (H + kTokenTiledHeadsPerBlock - 1) /
        kTokenTiledHeadsPerBlock;

    const std::size_t blocks_needed =
        static_cast<std::size_t>(B) *
        S *
        head_groups_per_token;

    if (blocks_needed >
        static_cast<std::size_t>(
            std::numeric_limits<unsigned int>::max()
        )) {
        throw std::invalid_argument(
            "grid.x 超出当前 launcher 支持范围"
        );
    }

    rope_token_tiled_float2_kernel<<<
        static_cast<unsigned int>(blocks_needed),
        kTokenTiledThreadsPerBlock
    >>>(
        d_x,
        d_out,
        d_cos_cache,
        d_sin_cache,
        B,
        S,
        H,
        D,
        rotary_dim
    );

    const cudaError_t launch_status = cudaGetLastError();

    if (launch_status != cudaSuccess) {
        throw std::runtime_error(
            cudaGetErrorString(launch_status)
        );
    }
}