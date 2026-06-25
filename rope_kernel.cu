#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace {

constexpr int kThreadsPerBlock = 256;

// 检查 [B, S, H, D] RoPE 的公共形状约束。
// 当前版本一个线程处理一对相邻维度，因此 D 和 rotary_dim 都必须是偶数。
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
            "D 必须是偶数，因为 RoPE 每次处理一对维度"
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

// [B, S, H, D] 连续布局下，一个 head 向量的起始位置。
// 固定 b、s、h 后，返回 x[b][s][h][0] 的一维偏移。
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
// cache 布局：
// cos_cache[S, rotary_dim / 2]
// sin_cache[S, rotary_dim / 2]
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
        // position 表示当前 token 在完整序列中的绝对位置。
        const int position = position_offset + s;

        for (int pair = 0; pair < pair_count; ++pair) {
            // pair=0 的频率最高，后面的 pair 频率逐渐降低。
            // 标准 RoPE 频率：
            // inv_freq = theta ^ (-2 * pair / rotary_dim)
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
// CPU Reference：对单个张量做 interleaved RoPE。
// 输入 / 输出布局：x[B, S, H, D]。
// 维度配对方式：(0,1)、(2,3)、(4,5)。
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
            // 同一个 token 位置的所有 head 都共享同一行 cos / sin。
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

                // 前 rotary_dim 维做二维旋转。
                for (int pair = 0; pair < rotary_pair_count; ++pair) {
                    const int d0 = pair * 2;
                    const int d1 = d0 + 1;

                    // 支持原地计算，因此必须先读完 x0、x1 再写回。
                    const float x0 = src[d0];
                    const float x1 = src[d1];

                    const float cos_value = token_cos[pair];
                    const float sin_value = token_sin[pair];

                    dst[d0] = x0 * cos_value - x1 * sin_value;
                    dst[d1] = x0 * sin_value + x1 * cos_value;
                }

                // rotary_dim 后面的尾部维度保持不变。
                for (int d = rotary_dim; d < D; ++d) {
                    dst[d] = src[d];
                }
            }
        }
    }
}

// ======================================================
// CPU Reference：同时处理 Q 与 K。
// QH 和 KVH 可以不同，用于支持 GQA / MQA。
// ======================================================

void rope_qk_interleaved_cpu(
    const float* q,
    const float* k,
    float* q_out,
    float* k_out,
    const float* cos_cache,
    const float* sin_cache,
    int B,
    int S,
    int QH,
    int KVH,
    int D,
    int rotary_dim
) {
    if (q == nullptr || k == nullptr ||
        q_out == nullptr || k_out == nullptr) {
        throw std::invalid_argument(
            "Q、K 及其输出指针不能为空"
        );
    }

    rope_interleaved_cpu(
        q,
        q_out,
        cos_cache,
        sin_cache,
        B,
        S,
        QH,
        D,
        rotary_dim
    );

    rope_interleaved_cpu(
        k,
        k_out,
        cos_cache,
        sin_cache,
        B,
        S,
        KVH,
        D,
        rotary_dim
    );
}

// ======================================================
// GPU Naive Kernel。
// 一个线程处理一个相邻维度对：
// (x[..., 0], x[..., 1])
// (x[..., 2], x[..., 3])
// ...
//
// total_pairs = B * S * H * (D / 2)
//
// rotary_dim 以内的 pair 做旋转；
// rotary_dim 以外的 pair 直接复制。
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
        static_cast<std::size_t>(B) * S * H * pairs_per_head;  //最大所需线程数

    if (flat_pair_id >= total_pairs) {
        return;
    }

    // flat_pair_id 对应：
    // [b, s, h, pair]
    const int pair =
        static_cast<int>(flat_pair_id % pairs_per_head);

    const std::size_t head_vector_id =
        flat_pair_id / pairs_per_head;  //相当于bsh

    const int h =
        static_cast<int>(head_vector_id % H);

    const std::size_t token_id =
        head_vector_id / H;  //相当于bs

    const int s =
        static_cast<int>(token_id % S);

    const int b =
        static_cast<int>(token_id / S);

    const std::size_t vector_base =
        (
            (static_cast<std::size_t>(b) * S + s) * H + h
        ) * D;  //BSH头部

    const int d0 = pair * 2;
    const int d1 = d0 + 1;

    const float x0 = x[vector_base + d0];
    const float x1 = x[vector_base + d1];

    const int rotary_pair_count = rotary_dim / 2;

    if (pair < rotary_pair_count) {
        // cos/sin 与 batch、head 无关，只由 token 位置 s 和 pair 决定。
        const std::size_t cache_offset =
            static_cast<std::size_t>(s) * rotary_pair_count + pair;

        const float cos_value = cos_cache[cache_offset];
        const float sin_value = sin_cache[cache_offset];

        out[vector_base + d0] =
            x0 * cos_value - x1 * sin_value;

        out[vector_base + d1] =
            x0 * sin_value + x1 * cos_value;
    } else {
        // 非旋转部分直接复制。
        out[vector_base + d0] = x0;
        out[vector_base + d1] = x1;
    }
}

// ======================================================
// GPU launcher。
// 当前只负责单张量 RoPE，Q/K fusion 放到下一版。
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
        static_cast<std::size_t>(B) * S * H * (D / 2);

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