#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

constexpr int kThreadsPerBlock = 256;

void check_rope_shape(
    int B,
    int S,
    int H,
    int D,
    int rotary_dim
) {
    if (B <= 0 || S <= 0 || H <= 0 || D <= 0) {
        throw std::invalid_argument("B、S、H、D 必须为正数");
    }

    if (D % 2 != 0) {
        throw std::invalid_argument("D 必须是偶数");
    }

    if (rotary_dim <= 0 || rotary_dim > D) {
        throw std::invalid_argument(
            "rotary_dim 必须满足 0 < rotary_dim <= D"
        );
    }

    if (rotary_dim % 2 != 0) {
        throw std::invalid_argument("rotary_dim 必须是偶数");
    }
}

void check_qk_shape(
    int B,
    int S,
    int QH,
    int KVH,
    int D,
    int rotary_dim
) {
    if (QH <= 0 || KVH <= 0) {
        throw std::invalid_argument("QH 和 KVH 必须为正数");
    }

    check_rope_shape(B, S, 1, D, rotary_dim);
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
// cache 布局：[S, rotary_dim / 2]。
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
// [新增] CUDA float2 单张量 RoPE。
// 一个线程处理一个 float2 pair。
// 用于 Separate float2 Q+K：Q、K 各启动一次该 kernel。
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

    // x/out 地址已由 flat_pair_id 完整确定；
    // cache 只需要当前 token 索引 s。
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
// CUDA Q/K Fused Scalar。
// 一个 launch 覆盖 Q 和 K。
// ======================================================

__global__ void rope_qk_fused_kernel(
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
    const std::size_t flat_work_id =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x +
        threadIdx.x;

    const int pairs_per_head = D / 2;

    const std::size_t q_pair_count =
        static_cast<std::size_t>(B) *
        S *
        QH *
        pairs_per_head;

    const std::size_t k_pair_count =
        static_cast<std::size_t>(B) *
        S *
        KVH *
        pairs_per_head;

    const std::size_t total_pair_count =
        q_pair_count + k_pair_count;

    if (flat_work_id >= total_pair_count) {
        return;
    }

    const bool process_q = flat_work_id < q_pair_count;

    const std::size_t local_pair_id =
        process_q
            ? flat_work_id
            : flat_work_id - q_pair_count;

    const int current_h_count =
        process_q ? QH : KVH;

    const float* current_x =
        process_q ? q : k;

    float* current_out =
        process_q ? q_out : k_out;

    const int pair =
        static_cast<int>(local_pair_id % pairs_per_head);

    const std::size_t head_vector_id =
        local_pair_id / pairs_per_head;

    const int h =
        static_cast<int>(head_vector_id % current_h_count);

    const std::size_t token_id =
        head_vector_id / current_h_count;

    const int s =
        static_cast<int>(token_id % S);

    const int b =
        static_cast<int>(token_id / S);

    const std::size_t vector_base =
        (
            (static_cast<std::size_t>(b) * S + s) *
            current_h_count +
            h
        ) * D;

    const int d0 = pair * 2;
    const int d1 = d0 + 1;

    const float x0 = current_x[vector_base + d0];
    const float x1 = current_x[vector_base + d1];

    const int rotary_pair_count = rotary_dim / 2;

    if (pair < rotary_pair_count) {
        const std::size_t cache_offset =
            static_cast<std::size_t>(s) *
            rotary_pair_count +
            pair;

        const float cos_value = cos_cache[cache_offset];
        const float sin_value = sin_cache[cache_offset];

        current_out[vector_base + d0] =
            x0 * cos_value - x1 * sin_value;

        current_out[vector_base + d1] =
            x0 * sin_value + x1 * cos_value;
    } else {
        current_out[vector_base + d0] = x0;
        current_out[vector_base + d1] = x1;
    }
}

// ======================================================
// CUDA Q/K Fused float2。
// 一个 launch 覆盖 Q 和 K。
// ======================================================

__global__ void rope_qk_fused_float2_kernel(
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
    const std::size_t flat_work_id =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x +
        threadIdx.x;

    const int pairs_per_head = D / 2;

    const std::size_t q_pair_count =
        static_cast<std::size_t>(B) *
        S *
        QH *
        pairs_per_head;

    const std::size_t k_pair_count =
        static_cast<std::size_t>(B) *
        S *
        KVH *
        pairs_per_head;

    const std::size_t total_pair_count =
        q_pair_count + k_pair_count;

    if (flat_work_id >= total_pair_count) {
        return;
    }

    const bool process_q = flat_work_id < q_pair_count;

    const std::size_t local_pair_id =
        process_q
            ? flat_work_id
            : flat_work_id - q_pair_count;

    const int current_h_count =
        process_q ? QH : KVH;

    const int pair =
        static_cast<int>(local_pair_id % pairs_per_head);

    const std::size_t head_vector_id =
        local_pair_id / pairs_per_head;

    const std::size_t token_id =
        head_vector_id / current_h_count;

    const int s =
        static_cast<int>(token_id % S);

    const float2* q2 =
        reinterpret_cast<const float2*>(q);

    const float2* k2 =
        reinterpret_cast<const float2*>(k);

    float2* q_out2 =
        reinterpret_cast<float2*>(q_out);

    float2* k_out2 =
        reinterpret_cast<float2*>(k_out);

    const float2 value =
        process_q
            ? q2[local_pair_id]
            : k2[local_pair_id];

    const int rotary_pair_count = rotary_dim / 2;

    if (pair < rotary_pair_count) {
        const std::size_t cache_offset =
            static_cast<std::size_t>(s) *
            rotary_pair_count +
            pair;

        const float cos_value = cos_cache[cache_offset];
        const float sin_value = sin_cache[cache_offset];

        const float2 rotated = make_float2(
            value.x * cos_value - value.y * sin_value,
            value.x * sin_value + value.y * cos_value
        );

        if (process_q) {
            q_out2[local_pair_id] = rotated;
        } else {
            k_out2[local_pair_id] = rotated;
        }
    } else {
        if (process_q) {
            q_out2[local_pair_id] = value;
        } else {
            k_out2[local_pair_id] = value;
        }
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
// [新增] CUDA launcher：单张量 float2。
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

// ======================================================
// CUDA launcher：Q/K Fused Scalar。
// ======================================================

void rope_qk_fused_launcher(
    const float* d_q,
    const float* d_k,
    float* d_q_out,
    float* d_k_out,
    const float* d_cos_cache,
    const float* d_sin_cache,
    int B,
    int S,
    int QH,
    int KVH,
    int D,
    int rotary_dim
) {
    if (d_q == nullptr || d_k == nullptr ||
        d_q_out == nullptr || d_k_out == nullptr ||
        d_cos_cache == nullptr || d_sin_cache == nullptr) {
        throw std::invalid_argument(
            "Q/K、输出、cos_cache、sin_cache 均不能为空"
        );
    }

    check_qk_shape(B, S, QH, KVH, D, rotary_dim);

    const std::size_t total_pairs =
        static_cast<std::size_t>(B) *
        S *
        (QH + KVH) *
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

    rope_qk_fused_kernel<<<
        static_cast<unsigned int>(blocks_needed),
        kThreadsPerBlock
    >>>(
        d_q,
        d_k,
        d_q_out,
        d_k_out,
        d_cos_cache,
        d_sin_cache,
        B,
        S,
        QH,
        KVH,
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
// CUDA launcher：Q/K Fused float2。
// ======================================================

void rope_qk_fused_float2_launcher(
    const float* d_q,
    const float* d_k,
    float* d_q_out,
    float* d_k_out,
    const float* d_cos_cache,
    const float* d_sin_cache,
    int B,
    int S,
    int QH,
    int KVH,
    int D,
    int rotary_dim
) {
    if (d_q == nullptr || d_k == nullptr ||
        d_q_out == nullptr || d_k_out == nullptr ||
        d_cos_cache == nullptr || d_sin_cache == nullptr) {
        throw std::invalid_argument(
            "Q/K、输出、cos_cache、sin_cache 均不能为空"
        );
    }

    check_qk_shape(B, S, QH, KVH, D, rotary_dim);

    check_float2_alignment(d_q, "d_q");
    check_float2_alignment(d_k, "d_k");
    check_float2_alignment(d_q_out, "d_q_out");
    check_float2_alignment(d_k_out, "d_k_out");

    const std::size_t total_pairs =
        static_cast<std::size_t>(B) *
        S *
        (QH + KVH) *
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

    rope_qk_fused_float2_kernel<<<
        static_cast<unsigned int>(blocks_needed),
        kThreadsPerBlock
    >>>(
        d_q,
        d_k,
        d_q_out,
        d_k_out,
        d_cos_cache,
        d_sin_cache,
        B,
        S,
        QH,
        KVH,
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