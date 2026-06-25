#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace {

constexpr int kThreadsPerBlock = 256;

// 一个 RoPE pair 对应两个 float，因此 D 和 rotary_dim 都必须为偶数。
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

// float2 路径要求输入和输出首地址至少 8-byte 对齐。
// 本项目通过 cudaMalloc 分配，天然满足该要求。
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

// [B, S, H, D] 连续布局下，返回 x[b][s][h][0] 的一维偏移。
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
        // 当前 token 在完整序列中的绝对位置。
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
// pair 方式为 (0,1)、(2,3)、(4,5)。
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

                    // 支持原地计算：先把两个输入读到寄存器，
                    // 再写回输出，避免 dst 与 src 重叠时覆盖 x1。
                    const float x0 = src[d0];
                    const float x1 = src[d1];

                    const float cos_value = token_cos[pair];
                    const float sin_value = token_sin[pair];

                    dst[d0] =
                        x0 * cos_value - x1 * sin_value;

                    dst[d1] =
                        x0 * sin_value + x1 * cos_value;
                }

                // partial RoPE：rotary_dim 之后的维度直接复制。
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

    // flat_pair_id -> [b, s, h, pair]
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

    // 支持输入输出指向同一块显存：先读取，再写回。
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
// 一个线程仍处理一个 pair，但将相邻两维显式表示为 float2。
//
// 原始 float 视图：
//   x[0], x[1], x[2], x[3], ...
//
// float2 视图：
//   x2[0] = (x[0], x[1])
//   x2[1] = (x[2], x[3])
//   ...
//
// flat_pair_id 与 float2 下标完全一致，因此不再需要
// vector_base + d0/d1 的地址重建。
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

    // cos/sin cache 只与 token position s、pair 有关，
    // 与 batch b、head h 无关。
    const int s =
        static_cast<int>(token_id % S);

    //float2
    const float2* x2 =
        reinterpret_cast<const float2*>(x);

    float2* out2 =
        reinterpret_cast<float2*>(out);

    // 一次读出相邻两个 float。
    const float2 value = x2[flat_pair_id];

    const int rotary_pair_count = rotary_dim / 2;

    if (pair < rotary_pair_count) {
        const std::size_t cache_offset =
            static_cast<std::size_t>(s) *
            rotary_pair_count +
            pair;

        const float cos_value = cos_cache[cache_offset];
        const float sin_value = sin_cache[cache_offset];

        // value.x 对应 x0，value.y 对应 x1。
        out2[flat_pair_id] = make_float2(
            value.x * cos_value - value.y * sin_value,
            value.x * sin_value + value.y * cos_value
        );
    } else {
        // partial RoPE 的尾部 pair 不旋转，直接写回。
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
        (total_pairs + kThreadsPerBlock - 1) /
        kThreadsPerBlock;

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
        kThreadsPerBlock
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

    // cudaMalloc 的首地址满足该要求；D 为偶数保证每个 head
    // 的起点和每个 pair 的起点仍保持 float2 对齐。
    check_float2_alignment(d_x, "d_x");
    check_float2_alignment(d_out, "d_out");

    const std::size_t total_pairs =
        static_cast<std::size_t>(B) *
        S *
        H *
        (D / 2);

    const std::size_t blocks_needed =
        (total_pairs + kThreadsPerBlock - 1) /
        kThreadsPerBlock;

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
        kThreadsPerBlock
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