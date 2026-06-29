#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

void build_rope_cache_cpu(
    float* cos_cache,
    float* sin_cache,
    int S,
    int rotary_dim,
    int position_offset,
    float theta
);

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
);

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
);

// ======================================================
// [新增] Separate float2 所需 launcher。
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
);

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
);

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
);

#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        const cudaError_t status = (call);                                 \
        if (status != cudaSuccess) {                                       \
            throw std::runtime_error(                                      \
                std::string("CUDA error at ") + __FILE__ + ":" +          \
                std::to_string(__LINE__) + " -> " +                        \
                cudaGetErrorString(status)                                 \
            );                                                             \
        }                                                                  \
    } while (false)

namespace {

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count)
        : count_(count) {
        if (count_ == 0) {
            throw std::invalid_argument(
                "DeviceBuffer 大小必须大于 0"
            );
        }

        CUDA_CHECK(
            cudaMalloc(
                reinterpret_cast<void**>(&ptr_),
                count_ * sizeof(T)
            )
        );
    }

    ~DeviceBuffer() {
        if (ptr_ != nullptr) {
            cudaFree(ptr_);
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    T* get() {
        return ptr_;
    }

    const T* get() const {
        return ptr_;
    }

private:
    T* ptr_ = nullptr;
    std::size_t count_ = 0;
};

class CudaEvent {
public:
    CudaEvent() {
        CUDA_CHECK(cudaEventCreate(&event_));
    }

    ~CudaEvent() {
        if (event_ != nullptr) {
            cudaEventDestroy(event_);
        }
    }

    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;

    cudaEvent_t get() const {
        return event_;
    }

private:
    cudaEvent_t event_ = nullptr;
};

std::size_t vector_offset(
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

bool nearly_equal(
    float actual,
    float expected,
    float atol = 1e-4f,
    float rtol = 1e-5f
) {
    const float diff = std::fabs(actual - expected);

    const float scale = std::max(
        1.0f,
        std::max(std::fabs(actual), std::fabs(expected))
    );

    return diff <= atol + rtol * scale;
}

bool check_tensor_close(
    const std::string& test_name,
    const std::vector<float>& actual,
    const std::vector<float>& expected,
    float atol = 1e-4f,
    float rtol = 1e-5f
) {
    if (actual.size() != expected.size()) {
        std::cerr << test_name
                  << " failed: tensor size mismatch.\n";
        return false;
    }

    float max_abs_error = 0.0f;
    std::size_t max_error_index = 0;

    for (std::size_t i = 0; i < actual.size(); ++i) {
        const float abs_error =
            std::fabs(actual[i] - expected[i]);

        if (abs_error > max_abs_error) {
            max_abs_error = abs_error;
            max_error_index = i;
        }

        if (!nearly_equal(actual[i], expected[i], atol, rtol)) {
            std::cerr << test_name
                      << " failed at flat index " << i
                      << ": actual = " << actual[i]
                      << ", expected = " << expected[i]
                      << ", abs_error = " << abs_error
                      << "\n";
            return false;
        }
    }

    std::cout << test_name
              << " passed! max_abs_error = "
              << std::scientific
              << max_abs_error
              << " at index "
              << max_error_index
              << "\n";

    return true;
}

bool check_non_rotary_tail(
    const std::string& test_name,
    const std::vector<float>& input,
    const std::vector<float>& output,
    int B,
    int S,
    int H,
    int D,
    int rotary_dim
) {
    for (int b = 0; b < B; ++b) {
        for (int s = 0; s < S; ++s) {
            for (int h = 0; h < H; ++h) {
                const std::size_t offset =
                    vector_offset(b, s, h, S, H, D);

                for (int d = rotary_dim; d < D; ++d) {
                    if (!nearly_equal(
                            input[offset + d],
                            output[offset + d]
                        )) {
                        std::cerr << test_name
                                  << " failed at b=" << b
                                  << ", s=" << s
                                  << ", h=" << h
                                  << ", d=" << d
                                  << "\n";
                        return false;
                    }
                }
            }
        }
    }

    std::cout << test_name << " passed!\n";
    return true;
}

std::vector<float> make_test_tensor(
    int B,
    int S,
    int H,
    int D,
    float base
) {
    std::vector<float> tensor(
        static_cast<std::size_t>(B) * S * H * D
    );

    for (int b = 0; b < B; ++b) {
        for (int s = 0; s < S; ++s) {
            for (int h = 0; h < H; ++h) {
                const std::size_t offset =
                    vector_offset(b, s, h, S, H, D);

                for (int d = 0; d < D; ++d) {
                    tensor[offset + d] =
                        base +
                        0.1000f * static_cast<float>(b) +
                        0.0100f * static_cast<float>(s) +
                        0.0010f * static_cast<float>(h) +
                        0.0001f * static_cast<float>(d);
                }
            }
        }
    }

    return tensor;
}

// ======================================================
// [修改] 四组实验模式。
// ======================================================

enum class QKMode {
    SeparateScalar,
    SeparateFloat2,
    FusedScalar,
    FusedFloat2
};

const char* qk_mode_name(QKMode mode) {
    switch (mode) {
        case QKMode::SeparateScalar:
            return "Separate Scalar Q+K (2 launches)";
        case QKMode::SeparateFloat2:
            return "Separate float2 Q+K (2 launches)";
        case QKMode::FusedScalar:
            return "Fused Scalar Q+K (1 launch)";
        case QKMode::FusedFloat2:
            return "Fused float2 Q+K (1 launch)";
    }

    return "Unknown";
}

// ======================================================
// [修改] 统一 Q/K 调度入口。
// 新增 SeparateFloat2：Q、K 各调用一次 rope_float2_launcher。
// ======================================================

void launch_qk(
    QKMode mode,
    const float* d_q,
    const float* d_k,
    float* d_q_out,
    float* d_k_out,
    const float* d_cos,
    const float* d_sin,
    int B,
    int S,
    int QH,
    int KVH,
    int D,
    int rotary_dim
) {
    if (mode == QKMode::SeparateScalar) {
        rope_naive_launcher(
            d_q, d_q_out, d_cos, d_sin,
            B, S, QH, D, rotary_dim
        );

        rope_naive_launcher(
            d_k, d_k_out, d_cos, d_sin,
            B, S, KVH, D, rotary_dim
        );

        return;
    }

    // [新增] Q/K 分别用 float2 kernel，仍为两次 launch。
    if (mode == QKMode::SeparateFloat2) {
        rope_float2_launcher(
            d_q, d_q_out, d_cos, d_sin,
            B, S, QH, D, rotary_dim
        );

        rope_float2_launcher(
            d_k, d_k_out, d_cos, d_sin,
            B, S, KVH, D, rotary_dim
        );

        return;
    }

    if (mode == QKMode::FusedScalar) {
        rope_qk_fused_launcher(
            d_q, d_k, d_q_out, d_k_out,
            d_cos, d_sin,
            B, S, QH, KVH, D, rotary_dim
        );

        return;
    }

    rope_qk_fused_float2_launcher(
        d_q, d_k, d_q_out, d_k_out,
        d_cos, d_sin,
        B, S, QH, KVH, D, rotary_dim
    );
}

struct QKResult {
    std::vector<float> q;
    std::vector<float> k;
};

QKResult run_qk_gpu(
    QKMode mode,
    const std::vector<float>& q,
    const std::vector<float>& k,
    const std::vector<float>& cos_cache,
    const std::vector<float>& sin_cache,
    int B,
    int S,
    int QH,
    int KVH,
    int D,
    int rotary_dim
) {
    QKResult result{
        std::vector<float>(q.size()),
        std::vector<float>(k.size())
    };

    DeviceBuffer<float> d_q(q.size());
    DeviceBuffer<float> d_k(k.size());
    DeviceBuffer<float> d_q_out(q.size());
    DeviceBuffer<float> d_k_out(k.size());
    DeviceBuffer<float> d_cos(cos_cache.size());
    DeviceBuffer<float> d_sin(sin_cache.size());

    CUDA_CHECK(cudaMemcpy(
        d_q.get(), q.data(),
        q.size() * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        d_k.get(), k.data(),
        k.size() * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        d_cos.get(), cos_cache.data(),
        cos_cache.size() * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        d_sin.get(), sin_cache.data(),
        sin_cache.size() * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    launch_qk(
        mode,
        d_q.get(), d_k.get(),
        d_q_out.get(), d_k_out.get(),
        d_cos.get(), d_sin.get(),
        B, S, QH, KVH, D, rotary_dim
    );

    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(
        result.q.data(), d_q_out.get(),
        result.q.size() * sizeof(float),
        cudaMemcpyDeviceToHost
    ));

    CUDA_CHECK(cudaMemcpy(
        result.k.data(), d_k_out.get(),
        result.k.size() * sizeof(float),
        cudaMemcpyDeviceToHost
    ));

    return result;
}

float benchmark_qk_cuda_event(
    QKMode mode,
    const float* d_q,
    const float* d_k,
    float* d_q_out,
    float* d_k_out,
    const float* d_cos,
    const float* d_sin,
    int B,
    int S,
    int QH,
    int KVH,
    int D,
    int rotary_dim,
    int warmup,
    int repeat
) {
    for (int i = 0; i < warmup; ++i) {
        launch_qk(
            mode,
            d_q, d_k, d_q_out, d_k_out,
            d_cos, d_sin,
            B, S, QH, KVH, D, rotary_dim
        );
    }

    CUDA_CHECK(cudaDeviceSynchronize());

    CudaEvent start;
    CudaEvent stop;

    CUDA_CHECK(cudaEventRecord(start.get()));

    for (int i = 0; i < repeat; ++i) {
        launch_qk(
            mode,
            d_q, d_k, d_q_out, d_k_out,
            d_cos, d_sin,
            B, S, QH, KVH, D, rotary_dim
        );
    }

    CUDA_CHECK(cudaEventRecord(stop.get()));
    CUDA_CHECK(cudaEventSynchronize(stop.get()));

    float elapsed_ms = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(
        &elapsed_ms,
        start.get(),
        stop.get()
    ));

    return elapsed_ms / repeat;
}

// Decode 端到端同步延迟：CPU launch + driver submission +
// GPU execution + cudaDeviceSynchronize 等待。
float benchmark_qk_host_sync(
    QKMode mode,
    const float* d_q,
    const float* d_k,
    float* d_q_out,
    float* d_k_out,
    const float* d_cos,
    const float* d_sin,
    int B,
    int S,
    int QH,
    int KVH,
    int D,
    int rotary_dim,
    int warmup,
    int repeat
) {
    for (int i = 0; i < warmup; ++i) {
        launch_qk(
            mode,
            d_q, d_k, d_q_out, d_k_out,
            d_cos, d_sin,
            B, S, QH, KVH, D, rotary_dim
        );

        CUDA_CHECK(cudaDeviceSynchronize());
    }

    const auto start = std::chrono::steady_clock::now();

    for (int i = 0; i < repeat; ++i) {
        launch_qk(
            mode,
            d_q, d_k, d_q_out, d_k_out,
            d_cos, d_sin,
            B, S, QH, KVH, D, rotary_dim
        );

        CUDA_CHECK(cudaDeviceSynchronize());
    }

    const auto stop = std::chrono::steady_clock::now();

    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(
            stop - start
        ).count();

    return static_cast<float>(elapsed_ms / repeat);
}

bool test_cpu_manual_rotation() {
    std::cout << "\n========================================\n";
    std::cout << "Test 1: CPU Manual Rotation\n";
    std::cout << "========================================\n";

    constexpr int B = 1;
    constexpr int S = 2;
    constexpr int H = 1;
    constexpr int D = 6;
    constexpr int rotary_dim = 4;

    const std::vector<float> cos_cache = {
        1.0f, 1.0f,
        0.0f, 1.0f
    };

    const std::vector<float> sin_cache = {
        0.0f, 0.0f,
        1.0f, 0.0f
    };

    const std::vector<float> input = {
        1.0f, 2.0f, 3.0f, 4.0f, 100.0f, 200.0f,
        3.0f, 4.0f, 10.0f, 20.0f, 100.0f, 200.0f
    };

    const std::vector<float> expected = {
        1.0f, 2.0f, 3.0f, 4.0f, 100.0f, 200.0f,
        -4.0f, 3.0f, 10.0f, 20.0f, 100.0f, 200.0f
    };

    std::vector<float> output(input.size());

    rope_interleaved_cpu(
        input.data(), output.data(),
        cos_cache.data(), sin_cache.data(),
        B, S, H, D, rotary_dim
    );

    return check_tensor_close(
        "CPU manual rotation",
        output,
        expected,
        1e-6f,
        1e-6f
    );
}

bool test_qk_four_way_gqa() {
    std::cout << "\n========================================\n";
    std::cout << "Test 2: Q/K Four-Way GQA Correctness\n";
    std::cout << "========================================\n";

    constexpr int B = 2;
    constexpr int S = 3;
    constexpr int QH = 4;
    constexpr int KVH = 2;
    constexpr int D = 128;
    constexpr int rotary_dim = 96;
    constexpr int position_offset = 4;
    constexpr float theta = 10000.0f;

    const int pair_count = rotary_dim / 2;

    std::vector<float> cos_cache(S * pair_count);
    std::vector<float> sin_cache(S * pair_count);

    build_rope_cache_cpu(
        cos_cache.data(), sin_cache.data(),
        S, rotary_dim, position_offset, theta
    );

    const std::vector<float> q =
        make_test_tensor(B, S, QH, D, 1.0f);

    const std::vector<float> k =
        make_test_tensor(B, S, KVH, D, 10.0f);

    std::vector<float> q_cpu(q.size());
    std::vector<float> k_cpu(k.size());

    rope_interleaved_cpu(
        q.data(), q_cpu.data(),
        cos_cache.data(), sin_cache.data(),
        B, S, QH, D, rotary_dim
    );

    rope_interleaved_cpu(
        k.data(), k_cpu.data(),
        cos_cache.data(), sin_cache.data(),
        B, S, KVH, D, rotary_dim
    );

    const QKResult separate_scalar = run_qk_gpu(
        QKMode::SeparateScalar,
        q, k, cos_cache, sin_cache,
        B, S, QH, KVH, D, rotary_dim
    );

    const QKResult separate_float2 = run_qk_gpu(
        QKMode::SeparateFloat2,
        q, k, cos_cache, sin_cache,
        B, S, QH, KVH, D, rotary_dim
    );

    const QKResult fused_scalar = run_qk_gpu(
        QKMode::FusedScalar,
        q, k, cos_cache, sin_cache,
        B, S, QH, KVH, D, rotary_dim
    );

    const QKResult fused_float2 = run_qk_gpu(
        QKMode::FusedFloat2,
        q, k, cos_cache, sin_cache,
        B, S, QH, KVH, D, rotary_dim
    );

    bool all_ok = true;

    all_ok &= check_tensor_close(
        "Separate scalar Q vs CPU Q",
        separate_scalar.q, q_cpu
    );

    all_ok &= check_tensor_close(
        "Separate scalar K vs CPU K",
        separate_scalar.k, k_cpu
    );

    // [新增]
    all_ok &= check_tensor_close(
        "Separate float2 Q vs CPU Q",
        separate_float2.q, q_cpu
    );

    all_ok &= check_tensor_close(
        "Separate float2 K vs CPU K",
        separate_float2.k, k_cpu
    );

    all_ok &= check_tensor_close(
        "Fused scalar Q vs CPU Q",
        fused_scalar.q, q_cpu
    );

    all_ok &= check_tensor_close(
        "Fused scalar K vs CPU K",
        fused_scalar.k, k_cpu
    );

    all_ok &= check_tensor_close(
        "Fused float2 Q vs CPU Q",
        fused_float2.q, q_cpu
    );

    all_ok &= check_tensor_close(
        "Fused float2 K vs CPU K",
        fused_float2.k, k_cpu
    );

    all_ok &= check_tensor_close(
        "Separate float2 Q vs separate scalar Q",
        separate_float2.q, separate_scalar.q
    );

    all_ok &= check_tensor_close(
        "Separate float2 K vs separate scalar K",
        separate_float2.k, separate_scalar.k
    );

    all_ok &= check_tensor_close(
        "Fused float2 Q vs fused scalar Q",
        fused_float2.q, fused_scalar.q
    );

    all_ok &= check_tensor_close(
        "Fused float2 K vs fused scalar K",
        fused_float2.k, fused_scalar.k
    );

    all_ok &= check_non_rotary_tail(
        "Separate float2 Q non-rotary tail",
        q, separate_float2.q,
        B, S, QH, D, rotary_dim
    );

    all_ok &= check_non_rotary_tail(
        "Separate float2 K non-rotary tail",
        k, separate_float2.k,
        B, S, KVH, D, rotary_dim
    );

    all_ok &= check_non_rotary_tail(
        "Fused float2 Q non-rotary tail",
        q, fused_float2.q,
        B, S, QH, D, rotary_dim
    );

    all_ok &= check_non_rotary_tail(
        "Fused float2 K non-rotary tail",
        k, fused_float2.k,
        B, S, KVH, D, rotary_dim
    );

    return all_ok;
}

struct BenchmarkConfig {
    const char* name;
    int B;
    int S;
    int QH;
    int KVH;
    int D;
    int rotary_dim;
    int position_offset;
    int event_repeat;
    int host_sync_repeat;
};

void benchmark_qk_case(
    const BenchmarkConfig& config
) {
    constexpr float kTheta = 10000.0f;
    constexpr int kWarmup = 10;

    const int pair_count = config.rotary_dim / 2;

    const std::size_t q_element_count =
        static_cast<std::size_t>(config.B) *
        config.S *
        config.QH *
        config.D;

    const std::size_t k_element_count =
        static_cast<std::size_t>(config.B) *
        config.S *
        config.KVH *
        config.D;

    std::vector<float> cos_cache(
        static_cast<std::size_t>(config.S) * pair_count
    );

    std::vector<float> sin_cache(
        static_cast<std::size_t>(config.S) * pair_count
    );

    build_rope_cache_cpu(
        cos_cache.data(), sin_cache.data(),
        config.S,
        config.rotary_dim,
        config.position_offset,
        kTheta
    );

    const std::vector<float> q = make_test_tensor(
        config.B, config.S, config.QH, config.D, 1.0f
    );

    const std::vector<float> k = make_test_tensor(
        config.B, config.S, config.KVH, config.D, 10.0f
    );

    std::vector<float> q_cpu(q_element_count);
    std::vector<float> k_cpu(k_element_count);

    rope_interleaved_cpu(
        q.data(), q_cpu.data(),
        cos_cache.data(), sin_cache.data(),
        config.B, config.S, config.QH,
        config.D, config.rotary_dim
    );

    rope_interleaved_cpu(
        k.data(), k_cpu.data(),
        cos_cache.data(), sin_cache.data(),
        config.B, config.S, config.KVH,
        config.D, config.rotary_dim
    );

    DeviceBuffer<float> d_q(q_element_count);
    DeviceBuffer<float> d_k(k_element_count);
    DeviceBuffer<float> d_q_out(q_element_count);
    DeviceBuffer<float> d_k_out(k_element_count);
    DeviceBuffer<float> d_cos(cos_cache.size());
    DeviceBuffer<float> d_sin(sin_cache.size());

    CUDA_CHECK(cudaMemcpy(
        d_q.get(), q.data(),
        q.size() * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        d_k.get(), k.data(),
        k.size() * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        d_cos.get(), cos_cache.data(),
        cos_cache.size() * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        d_sin.get(), sin_cache.data(),
        sin_cache.size() * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    const QKMode modes[] = {
        QKMode::SeparateScalar,
        QKMode::SeparateFloat2,
        QKMode::FusedScalar,
        QKMode::FusedFloat2
    };

    std::vector<float> q_out(q_element_count);
    std::vector<float> k_out(k_element_count);

    for (QKMode mode : modes) {
        launch_qk(
            mode,
            d_q.get(), d_k.get(),
            d_q_out.get(), d_k_out.get(),
            d_cos.get(), d_sin.get(),
            config.B, config.S,
            config.QH, config.KVH,
            config.D, config.rotary_dim
        );

        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaMemcpy(
            q_out.data(), d_q_out.get(),
            q_out.size() * sizeof(float),
            cudaMemcpyDeviceToHost
        ));

        CUDA_CHECK(cudaMemcpy(
            k_out.data(), d_k_out.get(),
            k_out.size() * sizeof(float),
            cudaMemcpyDeviceToHost
        ));

        const std::string prefix =
            std::string("Benchmark correctness: ") +
            config.name + " / " + qk_mode_name(mode);

        if (!check_tensor_close(prefix + " Q", q_out, q_cpu) ||
            !check_tensor_close(prefix + " K", k_out, k_cpu)) {
            throw std::runtime_error(
                "benchmark 前正确性验证失败"
            );
        }
    }

    const float separate_scalar_event_ms = benchmark_qk_cuda_event(
        QKMode::SeparateScalar,
        d_q.get(), d_k.get(),
        d_q_out.get(), d_k_out.get(),
        d_cos.get(), d_sin.get(),
        config.B, config.S,
        config.QH, config.KVH,
        config.D, config.rotary_dim,
        kWarmup, config.event_repeat
    );

    const float separate_float2_event_ms = benchmark_qk_cuda_event(
        QKMode::SeparateFloat2,
        d_q.get(), d_k.get(),
        d_q_out.get(), d_k_out.get(),
        d_cos.get(), d_sin.get(),
        config.B, config.S,
        config.QH, config.KVH,
        config.D, config.rotary_dim,
        kWarmup, config.event_repeat
    );

    const float fused_scalar_event_ms = benchmark_qk_cuda_event(
        QKMode::FusedScalar,
        d_q.get(), d_k.get(),
        d_q_out.get(), d_k_out.get(),
        d_cos.get(), d_sin.get(),
        config.B, config.S,
        config.QH, config.KVH,
        config.D, config.rotary_dim,
        kWarmup, config.event_repeat
    );

    const float fused_float2_event_ms = benchmark_qk_cuda_event(
        QKMode::FusedFloat2,
        d_q.get(), d_k.get(),
        d_q_out.get(), d_k_out.get(),
        d_cos.get(), d_sin.get(),
        config.B, config.S,
        config.QH, config.KVH,
        config.D, config.rotary_dim,
        kWarmup, config.event_repeat
    );

    std::cout << "\n---- " << config.name << " ----\n";
    std::cout << "shape: B=" << config.B
              << ", S=" << config.S
              << ", QH=" << config.QH
              << ", KVH=" << config.KVH
              << ", D=" << config.D
              << ", rotary_dim=" << config.rotary_dim
              << "\n";

    std::cout << std::fixed << std::setprecision(3);

    std::cout << "CUDA Event Separate Scalar Q+K: "
              << separate_scalar_event_ms * 1000.0f
              << " us\n";

    std::cout << "CUDA Event Separate float2 Q+K: "
              << separate_float2_event_ms * 1000.0f
              << " us\n";

    std::cout << "CUDA Event Fused Scalar Q+K:   "
              << fused_scalar_event_ms * 1000.0f
              << " us\n";

    std::cout << "CUDA Event Fused float2 Q+K:   "
              << fused_float2_event_ms * 1000.0f
              << " us\n";

    std::cout << "Event Scalar / Separate float2: "
              << separate_scalar_event_ms / separate_float2_event_ms
              << "x\n";

    std::cout << "Event Separate Scalar / Fused Scalar: "
              << separate_scalar_event_ms / fused_scalar_event_ms
              << "x\n";

    std::cout << "Event Separate float2 / Fused float2: "
              << separate_float2_event_ms / fused_float2_event_ms
              << "x\n";

    std::cout << "Event Fused Scalar / Fused float2: "
              << fused_scalar_event_ms / fused_float2_event_ms
              << "x\n";

    std::cout << "Event Separate Scalar / Fused float2: "
              << separate_scalar_event_ms / fused_float2_event_ms
              << "x\n";

    // Decode 才测试同步端到端延迟。
    if (config.host_sync_repeat > 0) {
        const float separate_scalar_host_ms = benchmark_qk_host_sync(
            QKMode::SeparateScalar,
            d_q.get(), d_k.get(),
            d_q_out.get(), d_k_out.get(),
            d_cos.get(), d_sin.get(),
            config.B, config.S,
            config.QH, config.KVH,
            config.D, config.rotary_dim,
            kWarmup, config.host_sync_repeat
        );

        const float separate_float2_host_ms = benchmark_qk_host_sync(
            QKMode::SeparateFloat2,
            d_q.get(), d_k.get(),
            d_q_out.get(), d_k_out.get(),
            d_cos.get(), d_sin.get(),
            config.B, config.S,
            config.QH, config.KVH,
            config.D, config.rotary_dim,
            kWarmup, config.host_sync_repeat
        );

        const float fused_scalar_host_ms = benchmark_qk_host_sync(
            QKMode::FusedScalar,
            d_q.get(), d_k.get(),
            d_q_out.get(), d_k_out.get(),
            d_cos.get(), d_sin.get(),
            config.B, config.S,
            config.QH, config.KVH,
            config.D, config.rotary_dim,
            kWarmup, config.host_sync_repeat
        );

        const float fused_float2_host_ms = benchmark_qk_host_sync(
            QKMode::FusedFloat2,
            d_q.get(), d_k.get(),
            d_q_out.get(), d_k_out.get(),
            d_cos.get(), d_sin.get(),
            config.B, config.S,
            config.QH, config.KVH,
            config.D, config.rotary_dim,
            kWarmup, config.host_sync_repeat
        );

        std::cout << "\n";
        std::cout << "Host Sync Separate Scalar Q+K: "
                  << separate_scalar_host_ms * 1000.0f
                  << " us\n";

        std::cout << "Host Sync Separate float2 Q+K: "
                  << separate_float2_host_ms * 1000.0f
                  << " us\n";

        std::cout << "Host Sync Fused Scalar Q+K:   "
                  << fused_scalar_host_ms * 1000.0f
                  << " us\n";

        std::cout << "Host Sync Fused float2 Q+K:   "
                  << fused_float2_host_ms * 1000.0f
                  << " us\n";

        std::cout << "Host Scalar / Separate float2: "
                  << separate_scalar_host_ms / separate_float2_host_ms
                  << "x\n";

        std::cout << "Host Separate Scalar / Fused Scalar: "
                  << separate_scalar_host_ms / fused_scalar_host_ms
                  << "x\n";

        std::cout << "Host Separate float2 / Fused float2: "
                  << separate_float2_host_ms / fused_float2_host_ms
                  << "x\n";

        std::cout << "Host Fused Scalar / Fused float2: "
                  << fused_scalar_host_ms / fused_float2_host_ms
                  << "x\n";

        std::cout << "Host Separate Scalar / Fused float2: "
                  << separate_scalar_host_ms / fused_float2_host_ms
                  << "x\n";
    }
}

void run_qk_benchmarks() {
    std::cout << "\n========================================\n";
    std::cout << "Q/K RoPE Four-Way Ablation Benchmark\n";
    std::cout << "========================================\n";
    std::cout << "对比：Separate Scalar / Separate float2 / "
              << "Fused Scalar / Fused float2\n";
    std::cout << "不计：cache 构建、cudaMalloc、H2D、D2H\n";

    const BenchmarkConfig configs[] = {
        {
            "Decode",
            1, 1, 32, 8, 128, 128,
            1024,
            100000,
            10000
        },
        {
            "Prefill S=128",
            1, 128, 32, 8, 128, 128,
            0,
            10000,
            0
        },
        {
            "Prefill S=512",
            1, 512, 32, 8, 128, 128,
            0,
            3000,
            0
        },
        {
            "Prefill S=2048",
            1, 2048, 32, 8, 128, 128,
            0,
            800,
            0
        }
    };

    for (const BenchmarkConfig& config : configs) {
        benchmark_qk_case(config);
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        bool run_benchmark = false;

        if (argc == 2) {
            const std::string arg = argv[1];

            if (arg == "--bench") {
                run_benchmark = true;
            } else {
                std::cerr << "Usage: ./rope_test [--bench]\n";
                return EXIT_FAILURE;
            }
        } else if (argc > 2) {
            std::cerr << "Usage: ./rope_test [--bench]\n";
            return EXIT_FAILURE;
        }

        int device_count = 0;
        CUDA_CHECK(cudaGetDeviceCount(&device_count));

        if (device_count == 0) {
            std::cerr << "No CUDA device found.\n";
            return EXIT_FAILURE;
        }

        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

        std::cout << "CUDA Q/K RoPE Four-Way Ablation\n";
        std::cout << "GPU: " << prop.name << "\n";
        std::cout << "Layout: [B, S, H, D]\n";
        std::cout << "Pairing: interleaved "
                  << "(x[0],x[1]), (x[2],x[3]), ...\n";
        std::cout << "Baseline: Separate Scalar Q/K (2 launches)\n";
        std::cout << "Ablation: Separate float2 Q/K (2 launches)\n";
        std::cout << "Ablation: Fused Scalar Q/K (1 launch)\n";
        std::cout << "Ablation: Fused float2 Q/K (1 launch)\n";

        bool all_passed = true;

        all_passed &= test_cpu_manual_rotation();
        all_passed &= test_qk_four_way_gqa();

        std::cout << "\n========================================\n";

        if (!all_passed) {
            std::cerr << "RoPE correctness test failed.\n";
            return EXIT_FAILURE;
        }

        std::cout << "All four Q/K RoPE implementations passed!\n";

        if (run_benchmark) {
            run_qk_benchmarks();
        }

        return EXIT_SUCCESS;
    } catch (const std::exception& e) {
        std::cerr << "Exception: " << e.what() << "\n";
        return EXIT_FAILURE;
    }
}