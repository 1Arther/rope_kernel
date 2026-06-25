# CUDA RoPE Kernel

基于 C++ / CUDA 实现的 FP32 Rotary Positional Embedding（RoPE）算子优化项目。

当前分支：`feature/rope-float2`

本分支在 Scalar Naive baseline 的基础上，实现了显式 `float2` 向量化读写，并在 NVIDIA A40 上比较两种实现的正确性与性能。

## 1. 功能概览

当前实现包括：

* CPU Reference
* CUDA FP32 Scalar Naive kernel
* CUDA FP32 `float2` kernel
* CPU / Scalar / `float2` 数值对齐
* interleaved RoPE 布局
* partial RoPE
* `position_offset` 支持
* GQA / MQA 兼容形状
* Decode 与 Prefill benchmark

当前分支重点：

```text
Scalar Naive
vs
float2 vectorized RoPE
```

## 2. 算子定义

输入张量采用连续布局：

```text
X[B, S, H, D]
```

其中：

```text
B: batch size
S: sequence length
H: attention head 数
D: 单个 head 的维度
```

RoPE 将每个 head 内相邻两维视为一个二维 pair：

```text
(x[0], x[1])
(x[2], x[3])
(x[4], x[5])
...
```

对任意 pair `(x0, x1)`，旋转计算为：

```text
y0 = x0 * cos(angle) - x1 * sin(angle)
y1 = x0 * sin(angle) + x1 * cos(angle)
```

## 3. cos / sin Cache

预计算 cache 布局：

```text
cos_cache[S, rotary_dim / 2]
sin_cache[S, rotary_dim / 2]
```

其中一个 token 的绝对位置为：

```text
position = position_offset + s
```

因此可同时覆盖：

```text
Prefill:
position_offset = 0

Decode:
position_offset = 已存在 KV Cache 的 token 数
```

同一个 token 的所有 batch 和 head 共用该 token 的 cos / sin cache。

## 4. 实现说明

### 4.1 CPU Reference

CPU Reference 用于：

* 验证二维旋转公式
* 验证 cache 构建与 absolute position
* 验证 partial RoPE 尾部复制
* 作为 CUDA 输出的独立数值参考
* 验证 GQA 中 `QH != KVH` 的形状

CPU 版本支持原地计算：

```text
input == output
```

### 4.2 CUDA Scalar Naive

Scalar Naive 的线程粒度：

```text
一个线程处理一个相邻维度 pair
```

即：

```text
thread -> (x[..., 2 * pair], x[..., 2 * pair + 1])
```

单张量总任务数：

```text
B * S * H * (D / 2)
```

每个线程需要：

```text
1. 解码 flat thread id 得到 b、s、h、pair
2. 读取两个 float：x0、x1
3. 读取对应 cos / sin
4. 完成二维旋转
5. 写回两个 float
```

当前配置：

```text
FP32
256 threads/block
一个 kernel 处理一个 [B,S,H,D] 张量
```

### 4.3 CUDA float2

`float2` 版本将相邻两个 float 显式视为一个向量：

```text
float view:
x[0], x[1], x[2], x[3], ...

float2 view:
x2[0] = (x[0], x[1])
x2[1] = (x[2], x[3])
...
```

因此每个线程仍处理一个 RoPE pair，但读写方式变为：

```cpp
const float2 value = x2[flat_pair_id];
out2[flat_pair_id] = make_float2(y0, y1);
```

该实现要求：

```text
D 为偶数
rotary_dim 为偶数
输入与输出首地址满足 float2 的 8-byte 对齐
```

项目中对 `float2` 指针执行了运行时对齐检查。

## 5. 正确性验证

已覆盖：

```text
1. CPU 手动 90° 旋转
2. CPU 原地计算
3. position_offset / absolute position
4. Scalar GPU vs CPU
5. float2 GPU vs CPU
6. float2 GPU vs Scalar GPU
7. GQA: QH != KVH
8. partial RoPE 的非旋转尾部维度
9. Prefill:
   B=1, S=2048, H=32, D=128, rotary_dim=128
```

最近一次测试结果：

```text
Scalar Q vs CPU Q:           max_abs_error = 1.192093e-07
Scalar K vs CPU K:           max_abs_error = 9.536743e-07
float2 Q vs CPU Q:           max_abs_error = 1.192093e-07
float2 K vs CPU K:           max_abs_error = 9.536743e-07
float2 Q vs Scalar Q:        max_abs_error = 0
float2 K vs Scalar K:        max_abs_error = 0
float2 Prefill vs Scalar:    max_abs_error = 0
float2 Prefill vs CPU:       max_abs_error = 1.907349e-06
```

说明 `float2` 与 Scalar kernel 在测试范围内逐元素一致。

## 6. 编译与运行

测试环境：

```text
GPU: NVIDIA A40
Architecture: sm_86
```

编译：

```bash
nvcc -O3 -std=c++17 -arch=sm_86 main.cu rope_kernel.cu -o rope_test
```

仅运行正确性测试：

```bash
./rope_test
```

运行 benchmark：

```bash
./rope_test --bench
```

## 7. Benchmark 设置

计时方法：

```text
CPU: std::chrono
GPU: CUDA Event
```

计时包含：

```text
- CPU Reference 的 RoPE 计算
- CUDA kernel 执行时间
```

计时不包含：

```text
- cos / sin cache 构建
- cudaMalloc / cudaFree
- Host-to-Device 拷贝
- Device-to-Host 拷贝
```

GPU benchmark 中，输入、输出和 cos / sin cache 均已驻留显存。

## 8. Benchmark 结果

测试 shape：

```text
B=1
H=32
D=128
rotary_dim=128
```

| 场景               | CPU Reference | CUDA Scalar | CUDA float2 | Scalar / float2 |
| ---------------- | ------------: | ----------: | ----------: | --------------: |
| Decode `S=1`     |   0.002058 ms | 0.002905 ms | 0.002922 ms |          0.994x |
| Prefill `S=128`  |   0.267184 ms | 0.005065 ms | 0.004712 ms |          1.075x |
| Prefill `S=512`  |   1.029404 ms | 0.032972 ms | 0.033065 ms |          0.997x |
| Prefill `S=2048` |   5.158433 ms | 0.121460 ms | 0.121484 ms |          1.000x |

## 9. 结果分析

### Decode

Decode 时总工作量很小：

```text
B=1, S=1, H=32, D=128
```

kernel launch overhead 占主要部分，因此 Scalar 与 `float2` 延迟基本一致：

```text
Scalar: 2.905 us
float2: 2.922 us
```

### Prefill

在 `S=512` 与 `S=2048` 的长 Prefill 场景中，`float2` 与 Scalar 基本相同：

```text
S=512:  0.997x
S=2048: 1.000x
```

这说明仅把两个相邻 `float` 显式改写为 `float2`，没有减少：

```text
- 全局内存读写字节数
- cos / sin cache 读取
- pair 数量
- thread 数量
- block 数量
- kernel launch 次数
```

原 Scalar kernel 中，线程本就连续访问相邻的两个 float；NVCC 和硬件已经能较好地处理这种连续访问。因此，`float2` 没有在长 Prefill 中产生稳定收益。

`S=128` 的 `1.075x` 可视为小规模场景中的潜在收益，但在没有多轮重复统计前，不应将其表述为稳定的通用加速。

本分支的结论是：

```text
float2 实现数值正确；
但在 A40、FP32、D=128 的长 Prefill 测试中，
显式 float2 读写没有带来稳定性能提升。
```

## 10. 项目结构

```text
rope_kernel/
├── main.cu          # 正确性测试与 benchmark
├── rope_kernel.cu   # CPU Reference、Scalar CUDA、float2 CUDA
├── README.md
└── .gitignore
```

## 11. 当前限制

* 仅支持 FP32

* 仅支持 interleaved RoPE：

  ```text
  (x0, x1), (x2, x3), ...
  ```

* `float2` 依赖 8-byte 对齐

* 未实现 FP16 `half2`

* 未实现 BF16

* 未集成 PyTorch extension

* 未集成 Q/K launch fusion

* 未与 PyTorch、FlashInfer、vLLM 的实现对比

* 未进行 Nsight Compute / Nsight Systems profiling

## 12. 后续优化路线

```text
main
├── feature/rope-qk-fused
│   └── Q/K 两次 launch 合并为一次
├── feature/rope-float2
│   └── 显式 float2 向量化读写
├── feature/rope-profile
│   └── Nsight Compute / Systems 分析瓶颈
├── feature/rope-fp16
│   └── half2 / BF16
└── feature/rope-qk-fused-float2
    └── 组合 launch fusion 与向量化路径
```
