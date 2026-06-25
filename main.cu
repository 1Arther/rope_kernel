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

// ======================================================
// rope_kernel.cu 中的 CPU Reference 与 CUDA Naive launcher。
// ======================================================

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

// 自动释放 cudaMalloc 的显存。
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

// 自动释放 CUDA Event。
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

// [B, S, H, D] 连续布局下，返回 x[b][s][h][0] 的一维偏移。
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
        std::max(
            std::fabs(actual),
            std::fabs(expected)
        )
    );

    return diff <= atol + rtol * scale;
}

// 对比两个张量，同时打印最大绝对误差。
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

// 构建确定性输入，便于检查 b / s / h / d 索引是否正确。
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

void print_vector(
    const std::string& name,
    const float* data,
    int D
) {
    std::cout << name << " = [";

    for (int d = 0; d < D; ++d) {
        std::cout << std::fixed
                  << std::setprecision(6)
                  << data[d];

        if (d + 1 < D) {
            std::cout << ", ";
        }
    }

    std::cout << "]\n";
}

// 检查 rotary_dim 后面的尾部维度没有发生变化。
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
                            output[offset + d],
                            input[offset + d]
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

// GPU 正确性运行：包含显存分配、拷贝与同步。
// 仅用于验证，不能用于性能计时。
std::vector<float> run_rope_gpu(
    const std::vector<float>& input,
    const std::vector<float>& cos_cache,
    const std::vector<float>& sin_cache,
    int B,
    int S,
    int H,
    int D,
    int rotary_dim
) {
    std::vector<float> output(input.size());

    DeviceBuffer<float> d_input(input.size());
    DeviceBuffer<float> d_output(output.size());
    DeviceBuffer<float> d_cos(cos_cache.size());
    DeviceBuffer<float> d_sin(sin_cache.size());

    CUDA_CHECK(
        cudaMemcpy(
            d_input.get(),
            input.data(),
            input.size() * sizeof(float),
            cudaMemcpyHostToDevice
        )
    );

    CUDA_CHECK(
        cudaMemcpy(
            d_cos.get(),
            cos_cache.data(),
            cos_cache.size() * sizeof(float),
            cudaMemcpyHostToDevice
        )
    );

    CUDA_CHECK(
        cudaMemcpy(
            d_sin.get(),
            sin_cache.data(),
            sin_cache.size() * sizeof(float),
            cudaMemcpyHostToDevice
        )
    );

    rope_naive_launcher(
        d_input.get(),
        d_output.get(),
        d_cos.get(),
        d_sin.get(),
        B,
        S,
        H,
        D,
        rotary_dim
    );

    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(
        cudaMemcpy(
            output.data(),
            d_output.get(),
            output.size() * sizeof(float),
            cudaMemcpyDeviceToHost
        )
    );

    return output;
}

// CPU benchmark：只计 rope_interleaved_cpu。
// cos/sin cache 已构建，不把 cache build 时间混进来。
float benchmark_rope_cpu(
    const std::vector<float>& input,
    const std::vector<float>& cos_cache,
    const std::vector<float>& sin_cache,
    int B,
    int S,
    int H,
    int D,
    int rotary_dim,
    int warmup,
    int repeat
) {
    std::vector<float> output(input.size());

    for (int i = 0; i < warmup; ++i) {
        rope_interleaved_cpu(
            input.data(),
            output.data(),
            cos_cache.data(),
            sin_cache.data(),
            B,
            S,
            H,
            D,
            rotary_dim
        );
    }

    const auto start = std::chrono::steady_clock::now();

    for (int i = 0; i < repeat; ++i) {
        rope_interleaved_cpu(
            input.data(),
            output.data(),
            cos_cache.data(),
            sin_cache.data(),
            B,
            S,
            H,
            D,
            rotary_dim
        );
    }

    const auto stop = std::chrono::steady_clock::now();

    // 防止极端编译优化下，最后一次输出被视为无用。
    volatile float sink = output[output.size() / 2];
    (void)sink;

    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(
            stop - start
        ).count();

    return static_cast<float>(elapsed_ms / repeat);
}

// CUDA benchmark：只计 rope_naive_kernel 执行时间。
// d_input / d_output / d_cos / d_sin 已经驻留 GPU，排除 malloc 与 H2D/D2H。
float benchmark_rope_cuda_naive(
    const float* d_input,
    float* d_output,
    const float* d_cos,
    const float* d_sin,
    int B,
    int S,
    int H,
    int D,
    int rotary_dim,
    int warmup,
    int repeat
) {
    for (int i = 0; i < warmup; ++i) {
        rope_naive_launcher(
            d_input,
            d_output,
            d_cos,
            d_sin,
            B,
            S,
            H,
            D,
            rotary_dim
        );
    }

    CUDA_CHECK(cudaDeviceSynchronize());

    CudaEvent start;
    CudaEvent stop;

    CUDA_CHECK(cudaEventRecord(start.get()));

    for (int i = 0; i < repeat; ++i) {
        rope_naive_launcher(
            d_input,
            d_output,
            d_cos,
            d_sin,
            B,
            S,
            H,
            D,
            rotary_dim
        );
    }

    CUDA_CHECK(cudaEventRecord(stop.get()));
    CUDA_CHECK(cudaEventSynchronize(stop.get()));

    float elapsed_ms = 0.0f;

    CUDA_CHECK(
        cudaEventElapsedTime(
            &elapsed_ms,
            start.get(),
            stop.get()
        )
    );

    return elapsed_ms / repeat;
}

struct BenchmarkConfig {
    const char* name;
    int B;
    int S;
    int H;
    int D;
    int rotary_dim;
    int position_offset;
    int cpu_repeat;
    int gpu_repeat;
};

// 对一个单独 Q 或 K 张量执行：CPU Reference vs CUDA Naive。
// 注意：这里不是 Q+K fusion benchmark；每次只处理一个 [B,S,H,D] 张量。
void benchmark_cpu_vs_cuda_naive_case(
    const BenchmarkConfig& config
) {
    const int pair_count = config.rotary_dim / 2;
    constexpr float kTheta = 10000.0f;
    constexpr int kWarmup = 10;

    const std::size_t element_count =
        static_cast<std::size_t>(config.B) *
        config.S *
        config.H *
        config.D;

    std::vector<float> cos_cache(
        static_cast<std::size_t>(config.S) * pair_count
    );

    std::vector<float> sin_cache(
        static_cast<std::size_t>(config.S) * pair_count
    );

    build_rope_cache_cpu(
        cos_cache.data(),
        sin_cache.data(),
        config.S,
        config.rotary_dim,
        config.position_offset,
        kTheta
    );

    const std::vector<float> input = make_test_tensor(
        config.B,
        config.S,
        config.H,
        config.D,
        0.5f
    );

    // 先生成 CPU 参考结果。
    std::vector<float> cpu_reference(element_count);

    rope_interleaved_cpu(
        input.data(),
        cpu_reference.data(),
        cos_cache.data(),
        sin_cache.data(),
        config.B,
        config.S,
        config.H,
        config.D,
        config.rotary_dim
    );

    // 显存分配、数据上传只发生一次，且不纳入 CUDA kernel 时间。
    DeviceBuffer<float> d_input(element_count);
    DeviceBuffer<float> d_output(element_count);
    DeviceBuffer<float> d_cos(cos_cache.size());
    DeviceBuffer<float> d_sin(sin_cache.size());

    CUDA_CHECK(
        cudaMemcpy(
            d_input.get(),
            input.data(),
            input.size() * sizeof(float),
            cudaMemcpyHostToDevice
        )
    );

    CUDA_CHECK(
        cudaMemcpy(
            d_cos.get(),
            cos_cache.data(),
            cos_cache.size() * sizeof(float),
            cudaMemcpyHostToDevice
        )
    );

    CUDA_CHECK(
        cudaMemcpy(
            d_sin.get(),
            sin_cache.data(),
            sin_cache.size() * sizeof(float),
            cudaMemcpyHostToDevice
        )
    );

    // 每个 benchmark shape 都先验证一次结果，避免出现“跑得快但算错”的情况。
    rope_naive_launcher(
        d_input.get(),
        d_output.get(),
        d_cos.get(),
        d_sin.get(),
        config.B,
        config.S,
        config.H,
        config.D,
        config.rotary_dim
    );

    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> gpu_output(element_count);

    CUDA_CHECK(
        cudaMemcpy(
            gpu_output.data(),
            d_output.get(),
            gpu_output.size() * sizeof(float),
            cudaMemcpyDeviceToHost
        )
    );

    const std::string correctness_name =
        std::string("Benchmark correctness: ") + config.name;

    if (!check_tensor_close(
            correctness_name,
            gpu_output,
            cpu_reference
        )) {
        throw std::runtime_error(
            "benchmark 前的 CPU/GPU 正确性验证失败"
        );
    }

    const float cpu_ms = benchmark_rope_cpu(
        input,
        cos_cache,
        sin_cache,
        config.B,
        config.S,
        config.H,
        config.D,
        config.rotary_dim,
        kWarmup,
        config.cpu_repeat
    );

    const float gpu_ms = benchmark_rope_cuda_naive(
        d_input.get(),
        d_output.get(),
        d_cos.get(),
        d_sin.get(),
        config.B,
        config.S,
        config.H,
        config.D,
        config.rotary_dim,
        kWarmup,
        config.gpu_repeat
    );

    const double speedup =
        static_cast<double>(cpu_ms) / gpu_ms;

    std::cout << "\n---- " << config.name << " ----\n";
    std::cout << "shape: B=" << config.B
              << ", S=" << config.S
              << ", H=" << config.H
              << ", D=" << config.D
              << ", rotary_dim=" << config.rotary_dim
              << "\n";

    std::cout << std::fixed << std::setprecision(6);

    std::cout << "CPU Reference: "
              << cpu_ms
              << " ms"
              << "  (repeat=" << config.cpu_repeat << ")\n";

    std::cout << "CUDA Naive:   "
              << gpu_ms
              << " ms"
              << "  (repeat=" << config.gpu_repeat << ")\n";

    std::cout << "CPU / CUDA speedup: "
              << speedup
              << "x\n";
}

void run_cpu_vs_cuda_naive_benchmarks() {
    std::cout << "\n========================================\n";
    std::cout << "CPU Reference vs CUDA Naive Benchmark\n";
    std::cout << "========================================\n";
    std::cout << "CPU: 单线程 rope_interleaved_cpu\n";
    std::cout << "GPU: 单个 rope_naive_kernel\n";
    std::cout << "不计：cache 构建、cudaMalloc、H2D、D2H\n";
    std::cout << "每次只处理一个 Q 或 K 张量，不包含 Q/K fusion\n";

    // 这些 shape 分别覆盖 decode 与不同长度的 prefill。
    // rotary_dim=D，确保 benchmark 中所有 pair 都执行旋转路径。
    const BenchmarkConfig configs[] = {
        {
            "Decode",
            1, 1, 32, 128, 128,
            1024,
            30000, 100000
        },
        {
            "Prefill S=128",
            1, 128, 32, 128, 128,
            0,
            300, 10000
        },
        {
            "Prefill S=512",
            1, 512, 32, 128, 128,
            0,
            80, 3000
        },
        {
            "Prefill S=2048",
            1, 2048, 32, 128, 128,
            0,
            20, 800
        }
    };

    for (const BenchmarkConfig& config : configs) {
        benchmark_cpu_vs_cuda_naive_case(config);
    }
}

// ======================================================
// 正确性测试。
// ======================================================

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

    std::vector<float> output(input.size(), 0.0f);

    rope_interleaved_cpu(
        input.data(),
        output.data(),
        cos_cache.data(),
        sin_cache.data(),
        B,
        S,
        H,
        D,
        rotary_dim
    );

    print_vector("token 0 input ", input.data(), D);
    print_vector("token 0 output", output.data(), D);
    print_vector("token 1 input ", input.data() + D, D);
    print_vector("token 1 output", output.data() + D, D);

    bool all_ok = true;

    all_ok &= check_tensor_close(
        "CPU manual rotation",
        output,
        expected,
        1e-6f,
        1e-6f
    );

    std::vector<float> inplace = input;

    rope_interleaved_cpu(
        inplace.data(),
        inplace.data(),
        cos_cache.data(),
        sin_cache.data(),
        B,
        S,
        H,
        D,
        rotary_dim
    );

    all_ok &= check_tensor_close(
        "CPU in-place rotation",
        inplace,
        expected,
        1e-6f,
        1e-6f
    );

    return all_ok;
}

bool test_rope_cache_position_offset() {
    std::cout << "\n========================================\n";
    std::cout << "Test 2: RoPE Cache Position Offset\n";
    std::cout << "========================================\n";

    constexpr int S = 8;
    constexpr int rotary_dim = 8;
    constexpr int pair_count = rotary_dim / 2;
    constexpr int target_position = 5;
    constexpr float theta = 10000.0f;

    std::vector<float> full_cos(S * pair_count);
    std::vector<float> full_sin(S * pair_count);

    build_rope_cache_cpu(
        full_cos.data(),
        full_sin.data(),
        S,
        rotary_dim,
        0,
        theta
    );

    for (int pair = 0; pair < pair_count; ++pair) {
        if (!nearly_equal(full_cos[pair], 1.0f) ||
            !nearly_equal(full_sin[pair], 0.0f)) {
            std::cerr << "Position 0 cache check failed.\n";
            return false;
        }
    }

    std::cout << "Position 0 cache check passed!\n";

    std::vector<float> decode_cos(pair_count);
    std::vector<float> decode_sin(pair_count);

    build_rope_cache_cpu(
        decode_cos.data(),
        decode_sin.data(),
        1,
        rotary_dim,
        target_position,
        theta
    );

    const std::vector<float> expected_cos(
        full_cos.begin() + target_position * pair_count,
        full_cos.begin() + (target_position + 1) * pair_count
    );

    const std::vector<float> expected_sin(
        full_sin.begin() + target_position * pair_count,
        full_sin.begin() + (target_position + 1) * pair_count
    );

    bool all_ok = true;

    all_ok &= check_tensor_close(
        "Position offset cos cache",
        decode_cos,
        expected_cos,
        1e-6f,
        1e-6f
    );

    all_ok &= check_tensor_close(
        "Position offset sin cache",
        decode_sin,
        expected_sin,
        1e-6f,
        1e-6f
    );

    return all_ok;
}

bool test_gpu_manual_rotation() {
    std::cout << "\n========================================\n";
    std::cout << "Test 3: GPU Manual Rotation\n";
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

    const std::vector<float> gpu_output = run_rope_gpu(
        input,
        cos_cache,
        sin_cache,
        B,
        S,
        H,
        D,
        rotary_dim
    );

    return check_tensor_close(
        "GPU manual rotation",
        gpu_output,
        expected,
        1e-6f,
        1e-6f
    );
}

bool test_gpu_qk_gqa() {
    std::cout << "\n========================================\n";
    std::cout << "Test 4: GPU Q/K GQA Correctness\n";
    std::cout << "========================================\n";

    constexpr int B = 2;
    constexpr int S = 3;
    constexpr int QH = 4;
    constexpr int KVH = 2;
    constexpr int D = 8;
    constexpr int rotary_dim = 6;
    constexpr int pair_count = rotary_dim / 2;
    constexpr int position_offset = 4;
    constexpr float theta = 10000.0f;

    std::vector<float> cos_cache(S * pair_count);
    std::vector<float> sin_cache(S * pair_count);

    build_rope_cache_cpu(
        cos_cache.data(),
        sin_cache.data(),
        S,
        rotary_dim,
        position_offset,
        theta
    );

    const std::vector<float> q =
        make_test_tensor(B, S, QH, D, 1.0f);

    const std::vector<float> k =
        make_test_tensor(B, S, KVH, D, 10.0f);

    std::vector<float> q_cpu(q.size());
    std::vector<float> k_cpu(k.size());

    rope_qk_interleaved_cpu(
        q.data(),
        k.data(),
        q_cpu.data(),
        k_cpu.data(),
        cos_cache.data(),
        sin_cache.data(),
        B,
        S,
        QH,
        KVH,
        D,
        rotary_dim
    );

    const std::vector<float> q_gpu = run_rope_gpu(
        q,
        cos_cache,
        sin_cache,
        B,
        S,
        QH,
        D,
        rotary_dim
    );

    const std::vector<float> k_gpu = run_rope_gpu(
        k,
        cos_cache,
        sin_cache,
        B,
        S,
        KVH,
        D,
        rotary_dim
    );

    bool all_ok = true;

    all_ok &= check_tensor_close(
        "GPU Q vs CPU Q",
        q_gpu,
        q_cpu
    );

    all_ok &= check_tensor_close(
        "GPU K vs CPU K",
        k_gpu,
        k_cpu
    );

    all_ok &= check_non_rotary_tail(
        "GPU Q non-rotary tail",
        q,
        q_gpu,
        B,
        S,
        QH,
        D,
        rotary_dim
    );

    all_ok &= check_non_rotary_tail(
        "GPU K non-rotary tail",
        k,
        k_gpu,
        B,
        S,
        KVH,
        D,
        rotary_dim
    );

    const std::size_t q_offset =
        vector_offset(0, 0, 0, S, QH, D);

    print_vector(
        "Q[0,0,0] input ",
        q.data() + q_offset,
        D
    );

    print_vector(
        "Q[0,0,0] GPU out",
        q_gpu.data() + q_offset,
        D
    );

    return all_ok;
}

bool test_gpu_prefill_shape() {
    std::cout << "\n========================================\n";
    std::cout << "Test 5: GPU Prefill Shape\n";
    std::cout << "========================================\n";

    constexpr int B = 1;
    constexpr int S = 2048;
    constexpr int H = 32;
    constexpr int D = 128;
    constexpr int rotary_dim = 128;
    constexpr int pair_count = rotary_dim / 2;
    constexpr float theta = 10000.0f;

    std::vector<float> cos_cache(S * pair_count);
    std::vector<float> sin_cache(S * pair_count);

    build_rope_cache_cpu(
        cos_cache.data(),
        sin_cache.data(),
        S,
        rotary_dim,
        0,
        theta
    );

    const std::vector<float> input =
        make_test_tensor(B, S, H, D, 0.5f);

    std::vector<float> cpu_output(input.size());

    rope_interleaved_cpu(
        input.data(),
        cpu_output.data(),
        cos_cache.data(),
        sin_cache.data(),
        B,
        S,
        H,
        D,
        rotary_dim
    );

    const std::vector<float> gpu_output = run_rope_gpu(
        input,
        cos_cache,
        sin_cache,
        B,
        S,
        H,
        D,
        rotary_dim
    );

    return check_tensor_close(
        "GPU prefill vs CPU",
        gpu_output,
        cpu_output,
        1e-4f,
        2e-5f
    );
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

        std::cout << "CUDA RoPE Kernel Test\n";
        std::cout << "GPU: " << prop.name << "\n";
        std::cout << "Layout: [B, S, H, D]\n";
        std::cout << "Pairing: interleaved "
                  << "(x[0],x[1]), (x[2],x[3]), ...\n";
        std::cout << "GPU baseline: FP32 naive, "
                  << "one thread per dimension pair\n";

        bool all_passed = true;

        all_passed &= test_cpu_manual_rotation();
        all_passed &= test_rope_cache_position_offset();
        all_passed &= test_gpu_manual_rotation();
        all_passed &= test_gpu_qk_gqa();
        all_passed &= test_gpu_prefill_shape();

        std::cout << "\n========================================\n";

        if (!all_passed) {
            std::cerr << "RoPE correctness test failed.\n";
            return EXIT_FAILURE;
        }

        std::cout << "All CPU and GPU RoPE tests passed!\n";

        if (run_benchmark) {
            run_cpu_vs_cuda_naive_benchmarks();
        }

        return EXIT_SUCCESS;
    } catch (const std::exception& e) {
        std::cerr << "Exception: " << e.what() << "\n";
        return EXIT_FAILURE;
    }
}

